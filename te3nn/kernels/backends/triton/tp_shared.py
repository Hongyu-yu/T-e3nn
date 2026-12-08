"""Deterministic standalone contractions for unit-second-channel shared UVW.

For each path, choose the smaller angular projection and express the scalar
as sum((L @ W) * projection). The weight vector keeps its native layout. The
weight gradient contracts packed angular rows with a fixed split-K reduction.
"""

from functools import lru_cache
from typing import NamedTuple, Tuple
import weakref

import torch

from ...tp_ir import TPBlock
from . import codegen

_TARGETS = (2, 0, 1, 3)
_INPUTS = ((0, 1, 3), (2, 1, 3), (2, 0, 3), (2, 0, 1))
_WEIGHT_WORKSPACE_BYTES = 3 * 2**20
_CTA_LIVE_BYTES = {torch.float32: 80 * 1024, torch.float64: 160 * 1024}
# Both target RTX architectures permit 99 KiB dynamic shared memory per CTA.
_CTA_SHARED_BYTES = 99 * 1024
_MAX_SPARSE_TERMS = 512
_ELEMENT_SIZE = {torch.float32: 4, torch.float64: 8}


class _WeightTile(NamedTuple):
    channels: int
    reduction: int
    warps: int
    stages: int


class _Path(NamedTuple):
    left: int
    right: int
    l: TPBlock
    r: TPBlock
    y: TPBlock
    start: int
    count: int
    scale: float
    entries: Tuple[Tuple[int, int, int, float], ...]


def _path(path):
    x, y, g = path.in1, path.in2, path.out
    n = x.mul * g.mul
    cg_cost = len(path.cg_nonzeros)
    # Minimum total cost of the channel GEMM and sparse angular projection.
    left, right = (0, 2) if n * x.dim + g.mul * cg_cost <= n * g.dim + x.mul * cg_cost else (2, 0)
    l, r = (x, g) if left == 0 else (g, x)
    entries = path.cg_nonzeros
    if left == 2:
        entries = tuple((k, j, i, c) for i, j, k, c in entries)
    return _Path(left, right, l, r, y, path.weight_offset, path.weight_numel, path.path_weight, entries)


class _Plan:
    def __init__(self, ir, paths, dtype):
        self.ir = ir
        self.paths = paths
        self.dtype = dtype
        self.kernels = {}
        self.kernel_refs = set()
        weakref.finalize(self, codegen.release, self.kernel_refs)

    @torch.no_grad()
    def run(self, which, first, second, third, output=None):
        """Evaluate a partial into a private result, adding to it if supplied."""
        if first.dtype != self.dtype:
            raise ValueError("a shared UVW plan only accepts its prepared dtype")
        target = _TARGETS[which]
        operands = dict(zip(_INPUTS[which], (first, second, third)))
        n = first.shape[0]
        add = output is not None
        if not add:
            shape = (self.ir.weight_numel,) if target == 3 else (n, self.ir.dims[target])
            # The merged kernel initializes even the output blocks with no paths.
            allocate = first.new_empty if n and target in (0, 2) and first.dtype == torch.float32 else first.new_zeros
            output = allocate(shape)
        if not n:
            return output
        if target in (0, 2):
            if first.dtype == torch.float32:
                self._feature_group(target, operands, output, n, add)
            else:
                for path in self.paths:
                    self._feature(path, target, operands, output, n)
        elif target == 1:
            for path in self.paths:
                self._edge(path, operands, output, n)
        else:
            for batch, splits in _weight_batches(self.paths, n, self.dtype):
                self._weight_batch(batch, splits, operands, output, n)
        return output

    def _kernel(self, p, kind, generate):
        key = p.start, kind
        kernel = self.kernels.get(key)
        if kernel is None:
            name = f"te3nn_tp_shared_{kind}_{self.ir.key[:12]}_{p.start}"
            kernel = codegen._load_cached(
                ("standalone_shared_" + kind, f"{self.ir.key}:{p.start}", False),
                lambda: name,
                lambda: generate(name),
                owner=self.kernel_refs,
            )
            self.kernels[key] = kernel
        return kernel

    def _feature_group(self, target, operands, output, n, add):
        source, y, w = operands[2 - target], operands[1], operands[3]
        blocks = tuple(block for block in self.ir.blocks[target] if block.mul)
        batch_tile, channel_tile, reduction_tile = 16, 32, 16
        kernel = self._kernel(
            self.paths[0],
            f"group_feature_{target}",
            lambda name: _feature_group_source(name, self.paths, blocks, self.ir.dims, target),
        )
        grid = (_cdiv(n, batch_tile), len(blocks), _cdiv(max(block.mul for block in blocks), channel_tile))
        kernel[grid](
            source,
            y,
            w,
            output,
            n,
            *source.stride(),
            *y.stride(),
            w.stride(0),
            batch_tile,
            channel_tile,
            reduction_tile,
            add,
            num_warps=4,
        )

    def _feature(self, p, target, operands, output, n):
        source = operands[p.left if target == p.right else p.right]
        block = p.r if target == p.right else p.l
        y, w = operands[1], operands[3]
        args = (source, y, w, output, n, *source.stride(), *y.stride(), w.stride(0))
        if source.dtype == torch.float64 and max(p.l.dim, p.r.dim, p.y.dim) <= 7:
            # Preserve the proven FP64 schedule at small angular degree.
            generator = _feature_source
            kind = f"feature_{target}"
            batch_tile, output_tile, reduction_tile = 16, 16, 16
        else:
            generator = _folded_feature_source
            kind = f"folded_feature_{target}"
            batch_tile, output_tile, reduction_tile = _feature_tile(p)
        kernel = self._kernel(p, kind, lambda name: generator(name, p, self.ir.dims, target))
        grid = (_cdiv(n, batch_tile), _cdiv(block.mul, output_tile))
        kernel[grid](*args, batch_tile, output_tile, reduction_tile, num_warps=4)

    def _edge(self, p, operands, output, n):
        small = max(p.l.dim, p.r.dim, p.y.dim) <= 7 and p.r.mul <= 64
        generator = _edge_source if small else _tiled_edge_source
        kind = "edge" if small else "tiled_edge"
        kernel = self._kernel(p, kind, lambda name: generator(name, p, self.ir.dims))
        batch_tile = 8 if small else 4
        channel_tile = max(16, _pow2(p.r.mul)) if small else 16
        grid = (_cdiv(n, batch_tile),)
        left, right, w = operands[p.left], operands[p.right], operands[3]
        kernel[grid](
            left,
            right,
            w,
            output,
            n,
            *left.stride(),
            *right.stride(),
            w.stride(0),
            batch_tile,
            channel_tile,
            16,
            num_warps=4,
        )

    def _weight_batch(self, batch, splits, operands, output, n):
        _, width = _weight_geometry(batch)
        partial = output.new_empty((splits, width))
        channels, reduction, warps, stages = _weight_tile(batch, self.dtype)
        work = sum(_cdiv(p.l.mul, channels) * _cdiv(p.r.mul, channels) for p in batch)
        kernel = self._kernel(
            batch[0],
            f"weight_{len(batch)}_{channels}_{reduction}_{warps}_{stages}",
            lambda name: _weight_group_source(name, batch, channels),
        )
        reducer = self._kernel(batch[0], f"reduce_{len(batch)}", lambda name: _reduce_source(name, batch))
        x, y, g = operands[0], operands[1], operands[2]
        kernel[(work, splits)](
            x,
            y,
            g,
            partial,
            n,
            *x.stride(),
            *y.stride(),
            *g.stride(),
            channels,
            channels,
            reduction,
            splits,
            num_warps=warps,
            num_stages=stages,
        )
        reducer[(_cdiv(width, 64),)](partial, output, splits, _pow2(splits))

    @torch.no_grad()
    def backward(self, g, x, y, w):
        """Evaluate the first adjoints while sharing the feature transport."""
        from .tp_shared_backward import feature_gradients

        dx, dy = feature_gradients(self, g, x, y, w)
        return dx, dy, self.run(3, g, x, y)


def _feature_tile(path):
    # Keep at least 32 dot rows when possible, but reduce the batch tile for
    # larger angular bodies before widening the accumulator.
    angular = _pow2(path.l.dim)
    batch = max(1, 32 // angular)
    columns = 32 if angular <= 16 else 16
    return batch, columns, 16


def _group_tile(block, paths):
    rows = min([16] + [_feature_tile(p)[0] for p in paths])
    cols = min([32] + [_feature_tile(p)[1] for p in paths])
    # The persistent angular output tile spans all paths, including those
    # with a small dot's angular dimension but a wider output irrep.
    output_elements = _CTA_LIVE_BYTES[torch.float32] // (4 * _ELEMENT_SIZE[torch.float32])
    while rows * cols * block.dim > output_elements and rows > 1:
        rows //= 2
    while rows * cols * block.dim > output_elements and cols > 16:
        cols //= 2
    return rows, cols


def _path_fits(path, weight_tile, dtype):
    element_size = _ELEMENT_SIZE[dtype]
    batch, columns, reduction = _feature_tile(path)
    dot_rows = batch * _pow2(path.l.dim)
    left, right, edge = (len({row[axis] for row in path.entries}) for axis in (0, 2, 1))
    # Keep headroom for the merged feature tile's persistent accumulator.
    features = dot_rows * (columns + reduction * max(1, right) + edge) + left * batch * columns
    edge_grad = 4 * 16 * (left + right + edge) + 16 * 16
    channels, k, _, stages = weight_tile
    dot_operands = 2 * channels * k
    sparse_operands = k * (channels * right + edge)
    # Pipeline the two dot operands and reserve two further tiles for the
    # converted layouts. The path-local sparse projection inputs stay in the
    # current tile and do not accumulate across pipeline stages.
    weight_staging = element_size * ((stages + 2) * dot_operands + sparse_operands)
    weight_live = channels**2 + dot_operands + sparse_operands
    return (
        path.count * element_size <= _WEIGHT_WORKSPACE_BYTES
        and len(path.entries) <= _MAX_SPARSE_TERMS
        and element_size * max(features, edge_grad, weight_live) <= _CTA_LIVE_BYTES[dtype] // 4 * 3
        and weight_staging <= _CTA_SHARED_BYTES
    )


@lru_cache(maxsize=64)
def prepare(ir, dtype):
    """Return the shared UVW plan whose dtype-specific tiles fit the budget."""
    if (
        dtype not in _ELEMENT_SIZE
        or not ir.shared_weights
        or not ir.paths
        or any(path.mode != "uvw" or path.in2.mul != 1 for path in ir.paths)
    ):
        return None
    paths = tuple(_path(path) for path in ir.paths)
    weight_tile = _weight_tile(paths, dtype)
    return _Plan(ir, paths, dtype) if all(_path_fits(path, weight_tile, dtype) for path in paths) else None


def _cdiv(n, d):
    return (n + d - 1) // d


def _pow2(n):
    return 1 << (n - 1).bit_length()


def _literal(value, pointer):
    # An untyped floating literal can round to FP32 before FP64 promotion.
    return f"tl.full((), {value!r}, {pointer}.dtype.element_ty)"


def _load(ptr, offset, b, channel, dim, mask):
    return f"tl.load({ptr} + ({b}) * {ptr}0 + ({offset} + ({channel}) * {dim}) * {ptr}1, {mask}, 0.0)"


def _dot(a, b, out):
    return f"tl.dot({a}, {b}, {out}, input_precision='ieee', out_dtype={out}.dtype)"


def _output(contributions, dtype):
    return " + ".join(contributions) or f"tl.full((), 0.0, {dtype})"


def _lines(name, arguments):
    return ["import triton", "import triton.language as tl", "", "@triton.jit", f"def {name}({arguments}):"]


def _source(lines):
    return "\n".join(lines[:5] + ["    " + line for line in lines[5:]]) + "\n"


def _feature_source(name, p, dims, target):
    """Generate tiled strict-IEEE GEMM with CG inside the producer or epilogue."""
    left_to_right = target == p.right
    source, output = (p.l, p.r) if left_to_right else (p.r, p.l)
    d_out = dims[target]
    layout = p.r.mul if p.left == 0 else p.l.mul
    lines = _lines(name, "S, Y, W, OUT, N, S0, S1, Y0, Y1, W0, BT: tl.constexpr, MT: tl.constexpr, KT: tl.constexpr")
    lines += [
        "b = tl.program_id(0) * BT + tl.arange(0, BT)",
        "m = tl.program_id(1) * MT + tl.arange(0, MT)",
        f"out_mask = (b[:, None] < N) & (m[None, :] < {output.mul})",
    ]

    # For an angularly expanding path, compute only d_in GEMMs and project
    # their results. The opposite path projects the live input tile first.
    axis = source.dim if left_to_right else output.dim
    lines += [f"a{i} = tl.full((BT, MT), 0.0, S.dtype.element_ty)" for i in range(axis)]
    for j in range(p.y.dim):
        address = _load("Y", p.y.offset + j, "b", "0", 0, "b < N")
        lines.append(f"y{j} = {address}[:, None]")
    lines.append(f"for tile in range(tl.cdiv({source.mul}, KT)):")
    lines.append("    k = tile * KT + tl.arange(0, KT)")
    src_mask = f"(b[:, None] < N) & (k[None, :] < {source.mul})"
    for i in range(source.dim):
        address = _load("S", source.offset + i, "b[:, None]", "k[None, :]", source.dim, src_mask)
        lines.append(f"    s{i} = {address}")
    # Native weight stride is always the output multiplicity, even when the
    # scalar form uses a transpose or reverses the optimal angular direction.
    native = f"k[:, None] * {layout} + m[None, :]" if target == 2 else f"m[None, :] * {layout} + k[:, None]"
    lines.append(
        f"    w = tl.load(W + ({p.start} + {native}) * W0, (k[:, None] < {source.mul}) & (m[None, :] < {output.mul}), 0.0)"
    )
    for i in range(axis):
        if left_to_right:
            tile = f"s{i}"
        else:
            terms = [f"s{k} * y{j} * {_literal(c, 'S')}" for a, j, k, c in p.entries if a == i]
            if not terms:
                continue
            tile = _output(terms, "S.dtype.element_ty")
        lines.append(f"    a{i} = {_dot(tile, 'w', f'a{i}')}")

    for k in range(output.dim):
        if left_to_right:
            terms = [f"a{i} * y{j} * {_literal(c, 'S')}" for i, j, b, c in p.entries if b == k]
            if not terms:
                continue
            result = _output(terms, "S.dtype.element_ty")
        else:
            result = f"a{k}"
        lines.append(f"out = OUT + b[:, None] * {d_out} + {output.offset + k} + m[None, :] * {output.dim}")
        lines.append(f"tl.store(out, tl.load(out, out_mask, 0.0) + ({result}) * {_literal(p.scale, 'S')}, out_mask)")
    return _source(lines)


def _folded_feature_lines(p, target, *, block_index):
    """A path tile with the smaller angular dimension folded into the dot row."""
    left_to_right = target == p.right
    source, output = (p.l, p.r) if left_to_right else (p.r, p.l)
    layout = p.r.mul if p.left == 0 else p.l.mul
    native = f"k[:, None] * {layout} + m[None, :]" if target == 2 else f"m[None, :] * {layout} + k[:, None]"
    angular_tile = _pow2(p.l.dim)
    lines = [
        f"row = tl.arange(0, BT * {angular_tile})",
        f"angular = row % {angular_tile}",
        f"b = ({block_index} + row // {angular_tile}).to(tl.int64)",
        f"acc = tl.full((BT * {angular_tile}, MT), 0.0, S.dtype.element_ty)",
    ]
    if not left_to_right:
        for j in sorted({j for _, j, _, _ in p.entries}):
            address = _load("Y", p.y.offset + j, "b", "0", 0, "b < N")
            lines.append(f"y{j} = {address}[:, None]")
    lines += [f"for tile in range(tl.cdiv({source.mul}, KT)):", "    k = tile * KT + tl.arange(0, KT)"]
    src_mask = f"(b[:, None] < N) & (k[None, :] < {source.mul}) & (angular[:, None] < {p.l.dim})"
    if left_to_right:
        address = _load("S", f"{source.offset} + angular[:, None]", "b[:, None]", "k[None, :]", source.dim, src_mask)
        lines.append(f"    input_tile = {address}")
    else:
        for i in sorted({k for _, _, k, _ in p.entries}):
            address = _load("S", source.offset + i, "b[:, None]", "k[None, :]", source.dim, src_mask)
            lines.append(f"    s{i} = {address}")
        terms = [
            f"tl.where(angular[:, None] == {i}, s{k} * y{j} * {_literal(value, 'S')}, 0.0)" for i, j, k, value in p.entries
        ]
        lines.append(f"    input_tile = {_output(terms, 'S.dtype.element_ty')}")
    lines.append(
        f"    w = tl.load(W + ({p.start} + {native}) * W0, (k[:, None] < {source.mul}) & (m[None, :] < {output.mul}), 0.0)"
    )
    if p.entries:
        lines.append(f"    acc = {_dot('input_tile', 'w', 'acc')}")
    return lines


def _folded_feature_epilogue(p, target):
    """Read one angular result tile per component and generate its sparse CG sum."""
    left_to_right = target == p.right
    output = p.r if left_to_right else p.l
    angular_tile = _pow2(p.l.dim)
    lines = ["lane = tl.arange(0, BT)"]
    need = sorted({i for i, _, _, _ in p.entries}) if left_to_right else range(output.dim)
    for i in need:
        lines.append(f"select = tl.broadcast_to((lane * {angular_tile} + {i})[:, None], (BT, MT))")
        lines.append(f"a{i} = tl.gather(acc, select, axis=0)")
    if left_to_right:
        for j in sorted({j for _, j, _, _ in p.entries}):
            address = _load("Y", p.y.offset + j, "batch", "0", 0, "batch < N")
            lines.append(f"y{j} = {address}[:, None]")
    zero = "tl.full((BT, MT), 0.0, S.dtype.element_ty)"
    components = []
    for k in range(output.dim):
        if left_to_right:
            terms = [f"a{i} * y{j} * {_literal(value, 'S')}" for i, j, angle, value in p.entries if angle == k]
            components.append(" + ".join(terms) or zero)
        else:
            components.append(f"a{k}")
    return lines, components


def _folded_feature_source(name, p, dims, target):
    """An angular-folded path with bounded tiles for wide FP64 angular bodies."""
    lines = _lines(name, "S, Y, W, OUT, N, S0, S1, Y0, Y1, W0, BT: tl.constexpr, MT: tl.constexpr, KT: tl.constexpr")
    lines += ["start = tl.program_id(0) * BT", "m = tl.program_id(1) * MT + tl.arange(0, MT)"]
    lines += _folded_feature_lines(p, target, block_index="start")
    output = p.r if target == p.right else p.l
    lines.append("batch = (start + tl.arange(0, BT)).to(tl.int64)")
    epilogue, components = _folded_feature_epilogue(p, target)
    lines += epilogue
    mask = f"(batch[:, None] < N) & (m[None, :] < {output.mul})"
    for k, component in enumerate(components):
        lines.append(f"addr = OUT + batch[:, None] * {dims[target]} + {output.offset + k} + m[None, :] * {output.dim}")
        lines.append(f"tl.store(addr, tl.load(addr, {mask}, 0.0) + ({component}) * {_literal(p.scale, 'S')}, {mask})")
    return _source(lines)


def _feature_group_source(name, paths, blocks, dims, target):
    """One launch writes each output tile after all of its ordered paths."""
    arguments = "S, Y, W, N, S0, S1, Y0, Y1, W0, begin, m, BT: tl.constexpr, MT: tl.constexpr, KT: tl.constexpr"
    lines = ["import triton", "import triton.language as tl"]
    for i, p in enumerate(paths):
        body = _lines(f"{name}_path{i}", arguments)
        body += _folded_feature_lines(p, target, block_index="begin")
        body.append("batch = (begin + tl.arange(0, BT)).to(tl.int64)")
        epilogue, components = _folded_feature_epilogue(p, target)
        body += epilogue
        body.append(f"return {', '.join(components)}" + ("," if len(components) == 1 else ""))
        lines += ["", _source(body).split("\n", 2)[2]]

    body = _lines(
        name,
        "S, Y, W, OUT, N, S0, S1, Y0, Y1, W0, BT: tl.constexpr, MT: tl.constexpr, KT: tl.constexpr, ADD: tl.constexpr",
    )
    body += [
        "tile = tl.program_id(0)",
        "block = tl.program_id(1)",
        "channel = tl.program_id(2) * MT",
    ]
    for j, block in enumerate(blocks):
        block_paths = [(i, p) for i, p in enumerate(paths) if (p.r if target == p.right else p.l) == block]
        body.append(f"if block == {j} and channel < {block.mul}:")
        # Use the smallest path tile in the block so the shared epilogue and
        # each inlined dot stay within the estimated live-element budget.
        rows, cols = _group_tile(block, tuple(p for _, p in block_paths))
        body += [
            f"    for channel_tile in range(MT // {cols}):",
            f"        m = channel + channel_tile * {cols} + tl.arange(0, {cols})",
            f"        for sample_tile in range(BT // {rows}):",
            f"            begin = tile * BT + sample_tile * {rows}",
            f"            b = (begin + tl.arange(0, {rows})).to(tl.int64)",
            f"            valid = (b[:, None] < N) & (m[None, :] < {block.mul})",
        ]
        for k in range(block.dim):
            body += [
                f"            addr{k} = OUT + b[:, None] * {dims[target]} + {block.offset + k} + m[None, :] * {block.dim}",
                "            if ADD:",
                f"                out{k} = tl.load(addr{k}, valid, 0.0)",
                "            else:",
                f"                out{k} = tl.full(({rows}, {cols}), 0.0, S.dtype.element_ty)",
            ]
        for i, p in block_paths:
            components = ", ".join(f"v{k}" for k in range(block.dim))
            if block.dim == 1:
                components += ","
            body.append(
                f"            {components} = {name}_path{i}(S, Y, W, N, S0, S1, Y0, Y1, W0, begin, m, {rows}, {cols}, KT)"
            )
            for k in range(block.dim):
                body.append(f"            out{k} += v{k} * {_literal(p.scale, 'S')}")
        for k in range(block.dim):
            body.append(f"            tl.store(addr{k}, out{k}, valid, eviction_policy='evict_first')")
    lines += ["", _source(body).split("\n", 2)[2]]
    return "\n".join(lines)


def _edge_source(name, p, dims):
    """Own each output angular component; reduce R channels in a fixed tree."""
    native = f"k[:, None] * {p.r.mul} + r[None, :]" if p.left == 0 else f"r[None, :] * {p.l.mul} + k[:, None]"
    lines = _lines(name, "L, R, W, OUT, N, L0, L1, R0, R1, W0, BT: tl.constexpr, MT: tl.constexpr, KT: tl.constexpr")
    lines += [
        "b = tl.program_id(0) * BT + tl.arange(0, BT)",
        "r = tl.arange(0, MT)",
    ]
    lines += [f"a{i} = tl.full((BT, MT), 0.0, L.dtype.element_ty)" for i in range(p.l.dim)]
    lines += [f"for tile in range(tl.cdiv({p.l.mul}, KT)):", "    k = tile * KT + tl.arange(0, KT)"]
    lmask = f"(b[:, None] < N) & (k[None, :] < {p.l.mul})"
    wmask = f"(k[:, None] < {p.l.mul}) & (r[None, :] < {p.r.mul})"
    lines.append(f"    w = tl.load(W + ({p.start} + {native}) * W0, {wmask}, 0.0)")
    for i in range(p.l.dim):
        addr = _load("L", p.l.offset + i, "b[:, None]", "k[None, :]", p.l.dim, lmask)
        lines.append(f"    s{i} = {addr}")
        lines.append(f"    a{i} = {_dot(f's{i}', 'w', f'a{i}')}")
    rmask = f"(b[:, None] < N) & (r[None, :] < {p.r.mul})"
    for k in range(p.r.dim):
        addr = _load("R", p.r.offset + k, "b[:, None]", "r[None, :]", p.r.dim, rmask)
        lines.append(f"r{k} = {addr}")
    for j in range(p.y.dim):
        terms = [f"a{i} * r{k} * {_literal(c, 'L')}" for i, y, k, c in p.entries if y == j]
        if terms:
            lines.append(f"y{j} = tl.sum({_output(terms, 'L.dtype.element_ty')}, 1)")
            lines.append(f"addr = OUT + b * {dims[1]} + {p.y.offset + j}")
            lines.append(f"tl.store(addr, tl.load(addr, b < N, 0.0) + y{j} * {_literal(p.scale, 'L')}, b < N)")
    return _source(lines)


def _tiled_edge_source(name, p, dims):
    """Bound live accumulators for larger C paths by tiling the summed channels."""
    native = f"k[:, None] * {p.r.mul} + r[None, :]" if p.left == 0 else f"r[None, :] * {p.l.mul} + k[:, None]"
    lines = _lines(name, "L, R, W, OUT, N, L0, L1, R0, R1, W0, BT: tl.constexpr, MT: tl.constexpr, KT: tl.constexpr")
    lines += ["b = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)"]
    components = sorted({j for _, j, _, _ in p.entries})
    lines += [f"out{j} = tl.full((BT,), 0.0, L.dtype.element_ty)" for j in components]
    lines += [f"for channels in range(tl.cdiv({p.r.mul}, MT)):", "    r = channels * MT + tl.arange(0, MT)"]
    lines += [f"    a{i} = tl.full((BT, MT), 0.0, L.dtype.element_ty)" for i in range(p.l.dim)]
    lines += [f"    for tile in range(tl.cdiv({p.l.mul}, KT)):", "        k = tile * KT + tl.arange(0, KT)"]
    lmask = f"(b[:, None] < N) & (k[None, :] < {p.l.mul})"
    wmask = f"(k[:, None] < {p.l.mul}) & (r[None, :] < {p.r.mul})"
    lines.append(f"        w = tl.load(W + ({p.start} + {native}) * W0, {wmask}, 0.0)")
    for i in sorted({i for i, _, _, _ in p.entries}):
        addr = _load("L", p.l.offset + i, "b[:, None]", "k[None, :]", p.l.dim, lmask)
        lines.append(f"        s{i} = {addr}")
        lines.append(f"        a{i} = {_dot(f's{i}', 'w', f'a{i}')}")
    rmask = f"(b[:, None] < N) & (r[None, :] < {p.r.mul})"
    for k in sorted({k for _, _, k, _ in p.entries}):
        addr = _load("R", p.r.offset + k, "b[:, None]", "r[None, :]", p.r.dim, rmask)
        lines.append(f"    r{k} = {addr}")
    for j in components:
        terms = [f"a{i} * r{k} * {_literal(c, 'L')}" for i, y, k, c in p.entries if y == j]
        lines.append(f"    out{j} += tl.sum({_output(terms, 'L.dtype.element_ty')}, 1)")
    for j in components:
        lines.append(f"addr = OUT + b * {dims[1]} + {p.y.offset + j}")
        lines.append(f"tl.store(addr, tl.load(addr, b < N, 0.0) + out{j} * {_literal(p.scale, 'L')}, b < N)")
    return _source(lines)


def _weight_geometry(batch):
    start = batch[0].start
    return start, batch[-1].start + batch[-1].count - start


def _weight_tile(paths, dtype):
    min_width = max(min(path.l.mul, path.r.mul) for path in paths)
    if dtype == torch.float64:
        # FP64's larger operands exceed the RTX staging limit in the wide,
        # multistage schedule. Keep K fixed and use one buffer for this dtype.
        return _WeightTile(32 if min_width >= 32 else 16, 16, 4, 1)
    # A full 64x64 U64 output reuses the projection across all weight channels.
    if min_width >= 64:
        return _WeightTile(64, 16, 8, 3)
    if min_width >= 32:
        return _WeightTile(32, 32, 4, 3)
    return _WeightTile(16, 16, 4, 3)


def _weight_batches(paths, n, dtype):
    """Keep all 11 U64 lmax=2 paths in one bounded split workspace."""
    element_size = _ELEMENT_SIZE[dtype]
    batch = []
    width = 0
    for path in paths:
        if batch and (width + path.count) * 8 * element_size > _WEIGHT_WORKSPACE_BYTES:
            yield _weight_batch_config(batch, n, width, dtype)
            batch, width = [], 0
        batch.append(path)
        width += path.count
    if batch:
        yield _weight_batch_config(batch, n, width, dtype)


def _weight_batch_config(batch, n, width, dtype):
    max_splits = min(16, _WEIGHT_WORKSPACE_BYTES // (width * _ELEMENT_SIZE[dtype]))
    useful = _cdiv(n * max(p.l.dim for p in batch), _weight_tile(batch, dtype).reduction)
    return tuple(batch), min(max_splits, useful)


def _weight_lines(p, start, width, l_index, r_index, left, right):
    """Project an R tile once, then reuse it for all L channels of the dot."""
    lines = [
        f"l = ({l_index}) * BM + tl.arange(0, BM)",
        f"r = ({r_index}) * BN + tl.arange(0, BN)",
        f"tiles = tl.cdiv(N * {p.l.dim}, NSPLIT * BK)",
        f"acc = tl.full((BM, BN), 0.0, {left}.dtype.element_ty)",
        "for tile in range(split * tiles, (split + 1) * tiles):",
        "    row = (tile * BK + tl.arange(0, BK)).to(tl.int64)",
        f"    b = row // {p.l.dim}",
        f"    i = row % {p.l.dim}",
    ]
    lmask = f"(b[None, :] < N) & (l[:, None] < {p.l.mul})"
    rmask = f"(b[:, None] < N) & (r[None, :] < {p.r.mul})"
    lines.append(
        f"    left = tl.load({left} + b[None, :] * {left}0 + "
        f"({p.l.offset} + l[:, None] * {p.l.dim} + i[None, :]) * {left}1, {lmask}, 0.0)"
    )
    for j in sorted({j for _, j, _, _ in p.entries}):
        address = _load("Y", p.y.offset + j, "b", "0", 0, "b < N")
        lines.append(f"    y{j} = {address}[:, None]")
    for k in sorted({k for _, _, k, _ in p.entries}):
        address = _load(right, p.r.offset + k, "b[:, None]", "r[None, :]", p.r.dim, rmask)
        lines.append(f"    r{k} = {address}")
    terms = [f"tl.where(i[:, None] == {i}, y{j} * r{k} * {_literal(c, left)}, 0.0)" for i, j, k, c in p.entries]
    if terms:
        lines.append(f"    proj = {_output(terms, f'{left}.dtype.element_ty')}")
        lines.append(f"    acc = {_dot('left', 'proj', 'acc')}")
    native = f"l[:, None] * {p.r.mul} + r[None, :]" if p.left == 0 else f"r[None, :] * {p.l.mul} + l[:, None]"
    lines.append(f"weight = {p.start - start} + {native}")
    lines.append(f"tl.store(PART + split * {width} + weight, acc, (l[:, None] < {p.l.mul}) & (r[None, :] < {p.r.mul}))")
    return lines


def _weight_group_source(name, batch, channels):
    lines = _lines(
        name,
        "X, Y, G, PART, N, X0, X1, Y0, Y1, G0, G1, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, NSPLIT: tl.constexpr",
    )
    lines += ["work = tl.program_id(0)", "split = tl.program_id(1)"]
    start, width = _weight_geometry(batch)
    offset = 0
    for p in batch:
        nl, nr = _cdiv(p.l.mul, channels), _cdiv(p.r.mul, channels)
        lines.append(f"{'if' if offset == 0 else 'elif'} work < {offset + nl * nr}:")
        left, right = ("X", "G") if p.left == 0 else ("G", "X")
        l_index, r_index = f"(work - {offset}) // {nr}", f"(work - {offset}) % {nr}"
        lines += ["    " + line for line in _weight_lines(p, start, width, l_index, r_index, left, right)]
        offset += nl * nr
    return _source(lines)


def _reduce_source(name, batch):
    start, width = _weight_geometry(batch)
    lines = _lines(name, "PART, OUT, NSPLIT: tl.constexpr, SPLIT_TILE: tl.constexpr")
    lines += [
        "column = tl.program_id(0) * 64 + tl.arange(0, 64)",
        "split = tl.arange(0, SPLIT_TILE)",
        f"part = tl.load(PART + split[:, None] * {width} + column[None, :], "
        f"(split[:, None] < NSPLIT) & (column[None, :] < {width}), 0.0)",
        "value = tl.sum(part, 0)",
        "scale = tl.full((64,), 0.0, OUT.dtype.element_ty)",
    ]
    for p in batch:
        lo = p.start - start
        lines.append(f"scale = tl.where((column >= {lo}) & (column < {lo + p.count}), {_literal(p.scale, 'OUT')}, scale)")
    lines += [
        f"addr = OUT + {start} + column",
        f"out = tl.load(addr, column < {width}, 0.0) + value * scale",
        f"tl.store(addr, out, column < {width})",
    ]
    return _source(lines)
