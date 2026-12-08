"""Generate output-stationary kernels for a standalone, weighted tensor product.

Each CTA owns one disjoint output tile. Tile coordinates use only batch/channel
indices and the static e3nn offsets. The four kernels write the four partials of
the same multilinear scalar form, so every derivative can reuse this schedule.
"""

from typing import NamedTuple


class Unit(NamedTuple):
    """An output block, its producers, and a rough instruction-count estimate."""

    block: object
    paths: tuple
    cost: int


# The positions in a (x, y, g) triple and in the corresponding kernel argument list.
_TARGET = {"a": 2, "b": 0, "c": 1}
_INPUT = {"a": ("x", "y", None), "b": (None, "y", "g"), "c": ("x", None, "g"), "d": ("x", "y", "g")}
_PTR = {"a": {"x": "T1", "y": "T2"}, "b": {"g": "T1", "y": "T2"}, "c": {"g": "T1", "x": "T2"}}
_PTR["d"] = {"g": "T1", "x": "T2", "y": "T3"}
_DIAGONAL_KINDS = ("diagonal", "diagonal-interleave", "uvu-tiled", "uvu-compact")


def _blocks(path):
    return path.in1, path.in2, path.out


def _key(block):
    return block.offset, block.mul, block.dim


def packs(op, ir, kind, budget):
    """First-fit decreasing on static contraction size, preserving sums within each output tile."""
    if op == "d":
        units = [Unit(None, (p,), len(p.cg_nonzeros)) for p in ir.paths if p.weight_numel]
    else:
        axis = _TARGET[op]
        by_block = {}
        for p in ir.paths:
            if p.weight_numel:
                by_block.setdefault(_key(_blocks(p)[axis]), []).append(p)
        units = []
        for block in ir.blocks[axis]:
            if block.mul:
                paths = tuple(by_block.get(_key(block), ()))
                units.append(Unit(block, paths, block.dim + sum(len(p.cg_nonzeros) for p in paths)))
    if kind not in (*_DIAGONAL_KINDS, "weight", "weight-flat"):
        return tuple((unit,) for unit in units)
    # Similar widths ensure packing does not create excessive predicated tails.
    bins = []
    for unit in sorted(units, key=lambda item: item.cost, reverse=True):
        width = unit.block.mul if unit.block is not None else unit.paths[0].weight_numel
        for index, (used, bin_width, packed) in enumerate(bins):
            if used + unit.cost <= budget and bin_width == width:
                bins[index] = used + unit.cost, width, (*packed, unit)
                break
        else:
            bins.append((unit.cost, width, (unit,)))
    return tuple(packed for _, _, packed in bins)


class _Code:
    def __init__(self):
        self.lines = []
        self.level = 0
        self.ids = ("tl.program_id(0)", "tl.program_id(1)", "tl.program_id(2)")

    def line(self, text=""):
        self.lines.append("    " * self.level + text)

    def load(self, name, ptr, address, mask):
        self.line(f"{name} = tl.load({ptr} + {address}, {mask}, 0.0)")

    def store(self, address, value, mask, *, target="OUT", eviction=""):
        tail = f", eviction_policy={eviction!r}" if eviction else ""
        self.line("if ADD:")
        self.level += 1
        self.line(f"tl.store({target} + {address}, tl.load({target} + {address}, {mask}, 0.0) + ({value}), {mask}{tail})")
        self.level -= 1
        self.line("else:")
        self.level += 1
        self.line(f"tl.store({target} + {address}, {value}, {mask}{tail})")
        self.level -= 1


def _address(base, channel, block):
    return f"{base} + {block.offset} + ({channel}) * {block.dim}"


def _constant(value):
    return f"tl.full((), {float(value)!r}, T1.dtype.element_ty)"


def _expression(terms, dtype="T1.dtype.element_ty"):
    """Factor equal-magnitude CG coefficients so sign pairs share a multiply."""
    if not terms:
        return f"tl.full((), 0, {dtype})"
    by_abs = {}
    for a, b, c in terms:
        by_abs.setdefault(abs(c), []).append((a, b, c < 0.0))
    expr = []
    for c, signed in by_abs.items():
        parts = [f"({'-' if neg else ''}{a} * {b})" for a, b, neg in signed]
        expr.append(f"({' + '.join(parts)}) * {_constant(c)}")
    return " + ".join(expr)


def _project(out, path, op, prefix, shape=None):
    target = _TARGET.get(op)
    axis = 1 if op == "d" else target
    groups = [[] for _ in range(_blocks(path)[axis].dim)]
    names = _INPUT[op]
    for i, j, k, cg in path.cg_nonzeros:
        indices = (i, j, k)
        a, b = (f"{prefix}{name}{index}" for dim, (name, index) in enumerate(zip(names, indices)) if dim != axis)
        groups[indices[axis]].append((a, b, cg))
    if op == "d":
        # The same y component contributes to multiple CG terms. Contract x and g first
        # to keep it out of the per-term hot loop.
        terms = [f"{prefix}y{j} * ({_expression(group)})" for j, group in enumerate(groups) if group]
        zero = f"tl.full({shape}, 0, T1.dtype.element_ty)"
        out.line(f"{prefix}e0 = " + (" + ".join(terms) or zero))
        return
    for index, terms in enumerate(groups):
        # Reductions/dot need fixed-rank arrays even for all-zero angular rows.
        if not terms and shape:
            zero = f"tl.full({shape}, 0, T1.dtype.element_ty)"
            out.line(f"{prefix}e{index} = {zero}")
        else:
            out.line(f"{prefix}e{index} = {_expression(terms)}")


def _channels(path, op, target, inner):
    """Decode a contracted channel index following the native row-major weight shape."""
    x, y, g = _blocks(path)
    if op == "a":
        u, v = (target, inner) if path.mode == "uvu" else (f"({inner}) // {y.mul}", f"({inner}) % {y.mul}")
        return u, v, target
    if op == "b":
        v, w = (inner, target) if path.mode == "uvu" else (f"({inner}) // {g.mul}", f"({inner}) % {g.mul}")
        return target, v, w
    return (
        f"({inner}) // {g.mul}" if path.mode == "uvw" else inner,
        target,
        (f"({inner}) % {g.mul}" if path.mode == "uvw" else inner),
    )


def _inner(path, op):
    if path.mode == "uvu":
        return path.in1.mul if op == "c" else path.in2.mul
    return path.weight_numel // _blocks(path)[_TARGET[op]].mul


def _weight_address(path, channels):
    u, v, w = channels
    uv = f"(({u}) * {path.in2.mul} + ({v}))"
    value = uv if path.mode == "uvu" else f"{uv} * {path.out.mul} + ({w})"
    return f"{path.weight_offset} + {value}"


def _load_operands(out, path, op, prefix, channels, batch, mask):
    for axis, (name, block) in enumerate(zip(_INPUT[op], _blocks(path))):
        if name is None:
            continue
        base = f"{batch} * D{axis}"
        address = _address(base, channels[axis], block)
        for m in range(block.dim):
            out.load(f"{prefix}{name}{m}", _PTR[op][name], f"{address} + {m}", mask)


def _store_uvu_rows(out, values, base, width, *, target="OUT"):
    """Pack separate angular components into an aligned, contiguous row store."""
    dim = len(values)
    if dim == 1:
        out.store(
            f"{base} + u[None, :]", f"tl.broadcast_to({values[0]}, (BT, MT))", "valid", target=target, eviction="evict_first"
        )
        return
    angular = 1 << (dim - 1).bit_length()
    packed = values + [values[0]] * (angular - dim)
    while len(packed) > 1:
        mid = len(packed) // 2
        packed = [f"tl.join({a}, {b})" for a, b in zip(packed[:mid], packed[mid:])]
    out.line(f"packed = tl.reshape({packed[0]}, (BT, MT * {angular}))")
    out.line(f"component = tl.arange(0, MT * {angular})")
    if angular != dim:
        out.line(f"gather = tl.minimum(component // {dim} * {angular} + component % {dim}, MT * {angular} - 1)")
        out.line(f"packed = tl.gather(packed, tl.broadcast_to(gather[None, :], (BT, MT * {angular})), 1)")
    out.line(f"column = u_base * {dim} + component")
    mask = f"(b[:, None] < N) & (column[None, :] < {width * dim})"
    if angular != dim:
        mask += f" & (component[None, :] < MT * {dim})"
    out.store(f"{base} + column[None, :]", "packed", mask, target=target, eviction="evict_first")


def _load_uvu_rows(out, ptr, base, width, dim, names):
    """Vector-load aligned feature rows and recover component vectors in registers."""
    padded_dim = 1 << (dim - 1).bit_length()
    out.line(f"column = tl.arange(0, MT * {padded_dim})")
    out.line(f"offset = u_base * {dim} + column")
    mask = f"(b[:, None] < N) & (column[None, :] < MT * {dim}) & (offset[None, :] < {width * dim})"
    out.load("packed_input", ptr, f"{base} + offset[None, :]", mask)
    for m, name in enumerate(names):
        out.line(f"gather = tl.broadcast_to((tl.arange(0, MT) * {dim} + {m})[None, :], (BT, MT))")
        out.line(f"{name} = tl.gather(packed_input, gather, 1)")


def _diagonal(out, op, ir, unit, index, loaded, kind):
    """UVU A/B: one lane per (sample, coupled channel), reusing each operand load."""
    block, paths, _ = unit
    compact = kind == "uvu-compact"
    tiled = compact or kind == "uvu-tiled"
    batch, channel, tile = ("b[:, None]", "u[None, :]", "(BT, MT)") if tiled else ("b", "u", "(BT,)")
    if index == 0:
        if tiled:
            out.line("b = (tile * BT + tl.arange(0, BT)).to(tl.int64)")
            out.line(f"u_base = {out.ids[2]} * MT")
            out.line("u = u_base + tl.arange(0, MT)")
            out.line(f"valid = (b[:, None] < N) & (u[None, :] < {block.mul})")
        else:
            out.line("bu = tile * BT + tl.arange(0, BT)")
            out.line(f"b = (bu // {block.mul}).to(tl.int64)")
            out.line(f"u = bu % {block.mul}")
            out.line("valid = b < N")
        out.line(f"wb = 0 if SHARED else {batch} * NW")
    for m in range(block.dim):
        out.line(f"acc{m} = tl.full({tile}, 0, T1.dtype.element_ty)")
    for p, path in enumerate(paths):
        for v in range(path.in2.mul):
            channels = (channel, str(v), channel)
            prefix = f"p{index}_{p}_{v}_"
            for axis, (name, operand) in enumerate(zip(_INPUT[op], _blocks(path))):
                if name is None:
                    continue
                key = name, operand.offset, channels[axis]
                common = loaded.get(key)
                if common is None:
                    common = f"{prefix}{name}"
                    addr = _address(f"{batch} * D{axis}", channels[axis], operand)
                    ptr = _PTR[op][name]
                    if compact and axis == 0 and operand.dim > 1:
                        base = f"{batch} * D{axis} + {operand.offset}"
                        _load_uvu_rows(out, ptr, base, operand.mul, operand.dim, [f"{common}{m}" for m in range(operand.dim)])
                    else:
                        mask = "b[:, None] < N" if compact and axis == 1 else "valid"
                        for m in range(operand.dim):
                            out.load(f"{common}{m}", ptr, f"{addr} + {m}", mask)
                    loaded[key] = common
                for m in range(operand.dim):
                    out.line(f"{prefix}{name}{m} = {common}{m}")
            address = _weight_address(path, channels)
            out.load(f"{prefix}w", "T3", f"wb + {address}", "valid")
            _project(out, path, op, prefix)
            for m in range(block.dim):
                out.line(f"acc{m} += {prefix}e{m} * ({prefix}w * {_constant(path.path_weight)})")
    base = f"{batch} * D{_TARGET[op]} + {block.offset}"
    address = f"{base} + ({channel}) * {block.dim}"
    if tiled:
        _store_uvu_rows(out, [f"acc{m}" for m in range(block.dim)], base, block.mul)
    elif kind == "diagonal-interleave" and block.dim > 1:
        angular = 1 << (block.dim - 1).bit_length()
        out.line(f"m = tl.arange(0, {angular})")
        out.line("all_acc = acc0[:, None]")
        for m in range(1, block.dim):
            out.line(f"all_acc = tl.where(m[None, :] == {m}, acc{m}[:, None], all_acc)")
        out.line(f"offset = ({address})[:, None] + m[None, :]")
        out.store("offset", "all_acc", f"valid[:, None] & (m[None, :] < {block.dim})")
    else:
        for m in range(block.dim):
            out.store(f"{address} + {m}", f"acc{m}", "valid")


def _reduction(out, op, ir, unit, index, *, uvw_tiled=False):
    """Native-layout matrix-vector contractions, with one row per sample and a bounded reduction tile."""
    block, paths, _ = unit
    out.line("b = tile.to(tl.int64)")
    out.line(f"target = {out.ids[2]} * MT + tl.arange(0, MT)")
    out.line(f"valid = target < {block.mul}")
    out.line("wb = 0 if SHARED else b * NW")
    for m in range(block.dim):
        out.line(f"acc{m} = tl.full((MT,), 0, T1.dtype.element_ty)")
    for p, path in enumerate(paths):
        coalesced = op == "a" and path.mode == "uvw"
        n = _inner(path, op)
        prefix = f"p{index}_{p}_"
        out.line(f"for start in tl.range(0, tl.cdiv({n}, KT), loop_unroll_factor=1, num_stages=STAGES):")
        out.level += 1
        out.line("inner = start * KT + tl.arange(0, KT)")
        if coalesced:
            # The last index is contiguous in native UVW storage. The CG contraction depends on
            # the (u, v) pair but is shared over the entire tile of output multiplicities.
            channels = _channels(path, op, "target[None, :]", "inner[:, None]")
            mask = f"(inner[:, None] < {n}) & valid[None, :]"
            _load_operands(out, path, op, prefix, channels, "b", f"inner[:, None] < {n}")
            project_shape = "(KT, 1)"
        else:
            channels = _channels(path, op, "target[:, None]", "inner[None, :]")
            mask = f"valid[:, None] & (inner[None, :] < {n})"
            # UVW dX reuses the Y/G projection across the tile of input multiplicities.
            reuse_projection = uvw_tiled and op == "b" and path.mode == "uvw"
            project_mask = f"inner[None, :] < {n}" if reuse_projection else mask
            _load_operands(out, path, op, prefix, channels, "b", project_mask)
            project_shape = "(1, KT)" if reuse_projection else "(MT, KT)"
        addr = _weight_address(path, channels)
        out.load(f"{prefix}w", "T3", f"wb + {addr}", mask)
        _project(out, path, op, prefix, project_shape)
        for m in range(block.dim):
            value = f"{prefix}e{m} * {prefix}w"
            out.line(f"acc{m} += tl.sum({value}, {0 if coalesced else 1}) * {_constant(path.path_weight)}")
        out.level -= 1
    address = _address(f"b * D{_TARGET[op]}", "target", block)
    for m in range(block.dim):
        out.store(f"{address} + {m}", f"acc{m}", "valid")


def _uvw_native(out, op, ir, unit, index, *, uvw_tiled=False, uvw_register=False):
    """Keep contractions over the native contiguous W axis and reduce once per CTA."""
    block, paths, _ = unit
    coalesced = op == "a"
    shape = "(KT, MT)" if coalesced else "(MT, KT)"
    out.line("b = tile.to(tl.int64)")
    out.line(f"target = {out.ids[2]} * MT + tl.arange(0, MT)")
    out.line(f"valid = target < {block.mul}")
    out.line("wb = b * NW")
    out.line("lane = tl.arange(0, KT)")
    for m in range(block.dim):
        out.line(f"acc{m} = tl.full({shape}, 0, T1.dtype.element_ty)")
    for p, path in enumerate(paths):
        n = _inner(path, op)
        prefix = f"p{index}_{p}_"
        if uvw_register and path.out.dim < block.dim:
            _uvw_first_weight_first(out, path, prefix, block)
            continue
        # KT is at least 16 for this schedule. Remove even a single trip
        # through the pipeline when the whole contraction fits.
        if n <= 16:
            out.line("inner = lane")
        else:
            out.line(f"for start in tl.range(0, tl.cdiv({n}, KT), loop_unroll_factor=1, num_stages=STAGES):")
            out.level += 1
            out.line("inner = start * KT + lane")
        if coalesced:
            channels = _channels(path, op, "target[None, :]", "inner[:, None]")
            mask = f"(inner[:, None] < {n}) & valid[None, :]"
            _load_operands(out, path, op, prefix, channels, "b", f"inner[:, None] < {n}")
            project_shape = "(KT, 1)"
        else:
            channels = _channels(path, op, "target[:, None]", "inner[None, :]")
            mask = f"valid[:, None] & (inner[None, :] < {n})"
            project_mask = f"inner[None, :] < {n}" if uvw_tiled else mask
            _load_operands(out, path, op, prefix, channels, "b", project_mask)
            project_shape = "(1, KT)" if uvw_tiled else "(MT, KT)"
        addr = _weight_address(path, channels)
        if uvw_register:
            _load_uvw_weight(out, f"{prefix}w", addr, mask)
        else:
            out.load(f"{prefix}w", "T3", f"wb + {addr}", mask)
        _project(out, path, op, prefix, project_shape)
        if not uvw_register:
            out.line(f"{prefix}coef = {prefix}w * {_constant(path.path_weight)}")
        for m in range(block.dim):
            value = (
                f"{prefix}w * ({prefix}e{m} * {_constant(path.path_weight)})"
                if uvw_register
                else f"{prefix}e{m} * {prefix}coef"
            )
            out.line(f"acc{m} += {value}")
        if n > 16:
            out.level -= 1
    address = _address(f"b * D{_TARGET[op]}", "target", block)
    for m in range(block.dim):
        out.store(f"{address} + {m}", f"tl.sum(acc{m}, {0 if coalesced else 1})", "valid")


def _load_uvw_weight(out, name, address, mask):
    # Each external-weight row has a single consumer in this CTA. Retain the
    # feature tiles in cache while the per-sample weight matrix streams through.
    out.line(f"{name} = tl.load(T3 + wb + {address}, {mask}, 0.0, eviction_policy='evict_first')")


def _uvw_first_weight_first(out, path, prefix, block):
    """Contract G and contiguous W rows before CG when the G fragment is smaller."""
    x, y, g = _blocks(path)
    for m in range(g.dim):
        out.line(f"{prefix}sum{m} = tl.full((MT, KT), 0, T1.dtype.element_ty)")
    out.line(f"for start in range(tl.cdiv({g.mul}, KT)):")
    out.level += 1
    out.line("inner = start * KT + lane")
    g_addr = _address("b * D2", "inner[None, :]", g)
    for m in range(g.dim):
        out.load(f"{prefix}g{m}", "T1", f"{g_addr} + {m}", f"inner[None, :] < {g.mul}")
    w_addr = _weight_address(path, ("target[:, None]", "0", "inner[None, :]"))
    _load_uvw_weight(out, "weight", w_addr, f"valid[:, None] & (inner[None, :] < {g.mul})")
    for m in range(g.dim):
        out.line(f"{prefix}sum{m} = tl.fma({prefix}g{m}, weight, {prefix}sum{m})")
    out.level -= 1
    for m in range(g.dim):
        out.line(f"{prefix}g{m} = tl.sum({prefix}sum{m}, 1)")
    y_addr = _address("b * D1", "0", y)
    for m in range(y.dim):
        out.load(f"{prefix}y{m}", "T2", f"{y_addr} + {m}", "b < N")
    _project(out, path, "b", prefix, "(MT,)")
    for m in range(block.dim):
        # Insert the already-contracted contribution in K lane zero so the
        # output owner can combine both path orientations before its final sum.
        scale = _constant(path.path_weight)
        out.line(f"acc{m} += tl.where(lane[None, :] == 0, {prefix}e{m}[:, None] * {scale}, 0.0)")


def _uvw_register_forward(out, op, ir, unit, index):
    """Own a W tile per warp and keep its complete output fragment in registers."""
    block, paths, _ = unit
    out.line("b = (tile * BT + tl.arange(0, BT)).to(tl.int64)[:, None]")
    out.line(f"w = ({out.ids[2]} * MT + tl.arange(0, MT))[None, :]")
    out.line(f"valid = (b < N) & (w < {block.mul})")
    out.line("wb = b * NW")
    out.line("k_lane = tl.arange(0, KT)[None, :]")
    for m in range(block.dim):
        out.line(f"acc{m} = tl.full((BT, MT), 0, T1.dtype.element_ty)")
    for p, path in enumerate(paths):
        prefix = f"p{index}_{p}_"
        # With a single V channel, contracting weights with X before CG is
        # cheaper when the input has fewer angular components than the output.
        weight_first = path.in1.dim < block.dim
        for m in range(path.in2.dim):
            out.load(f"{prefix}y{m}", "T2", f"b * D1 + {path.in2.offset + m}", "b < N")
        if weight_first:
            for m in range(path.in1.dim):
                out.line(f"{prefix}sum{m} = tl.full((BT, MT), 0, T1.dtype.element_ty)")
        n = path.in1.mul
        out.line(f"for start in range(tl.cdiv({n}, KT)):")
        out.level += 1
        out.line("k = start * KT + k_lane")
        x_addr = _address("b * D0", "k", path.in1)
        for m in range(path.in1.dim):
            out.load(f"{prefix}x{m}", "T1", f"{x_addr} + {m}", f"(b < N) & (k < {n})")
        if weight_first:
            sources = [f"{prefix}x{m}" for m in range(path.in1.dim)]
            dests = [f"{prefix}sum{m}" for m in range(path.in1.dim)]
        else:
            _project(out, path, "a", prefix, "(BT, KT)")
            sources = [f"({prefix}e{m} * {_constant(path.path_weight)})" for m in range(block.dim)]
            dests = [f"acc{m}" for m in range(block.dim)]
        out.line("for row in tl.range(0, KT, loop_unroll_factor=4):")
        out.level += 1
        addr = _weight_address(path, ("start * KT + row", "0", "w"))
        _load_uvw_weight(out, "weight", addr, f"valid & (start * KT + row < {n})")
        out.line("row_index = tl.full((BT, 1), row, tl.int32)")
        for source, dest in zip(sources, dests):
            out.line(f"{dest} = tl.fma(tl.gather({source}, row_index, 1), weight, {dest})")
        out.level -= 2
        if weight_first:
            for m in range(path.in1.dim):
                out.line(f"{prefix}x{m} = {prefix}sum{m}")
            _project(out, path, "a", prefix, "(BT, MT)")
            for m in range(block.dim):
                out.line(f"acc{m} += {prefix}e{m} * {_constant(path.path_weight)}")
    addr = _address("b * D2", "w", block)
    for m in range(block.dim):
        out.store(f"{addr} + {m}", f"acc{m}", "valid")


def _second(out, op, ir, unit, index):
    """Pack sample rows with a fixed-order reduction over contiguous channel groups."""
    block, paths, _ = unit
    out.line("b = (tile * BT + tl.arange(0, BT)).to(tl.int64)")
    out.line(f"v = {out.ids[2]}")
    out.line("inner_lane = tl.arange(0, KT)")
    out.line("wb = 0 if SHARED else b[:, None] * NW")
    for m in range(block.dim):
        out.line(f"acc{m} = tl.full((BT, KT), 0, T1.dtype.element_ty)")
    for p, path in enumerate(paths):
        n = _inner(path, op)
        prefix = f"p{index}_{p}_"
        if n <= 32:
            out.line("inner = inner_lane[None, :]")
        else:
            out.line(f"for start in tl.range(0, tl.cdiv({n}, KT), loop_unroll_factor=1, num_stages=STAGES):")
            out.level += 1
            out.line("inner = start * KT + inner_lane[None, :]")
        channels = _channels(path, op, "v", "inner")
        mask = f"(b[:, None] < N) & (v < {block.mul}) & (inner < {n})"
        _load_operands(out, path, op, prefix, channels, "b[:, None]", mask)
        addr = _weight_address(path, channels)
        out.load(f"{prefix}w", "T3", f"wb + {addr}", mask)
        _project(out, path, op, prefix, "(BT, KT)")
        for m in range(block.dim):
            out.line(f"acc{m} += {prefix}e{m} * ({prefix}w * {_constant(path.path_weight)})")
        if n > 32:
            out.level -= 1
    address = _address("b * D1", "v", block)
    for m in range(block.dim):
        out.store(f"{address} + {m}", f"tl.sum(acc{m}, 1)", f"(b < N) & (v < {block.mul})")


def _uvw_second(out, op, ir, unit, index, *, uvw_tiled=False, uvw_register=False):
    """Own one sample and second channel while streaming full contiguous W rows."""
    if uvw_register:
        _uvw_second_weight_first(out, ir, unit, index)
        return
    block, paths, _ = unit
    out.line("b = tile.to(tl.int64)")
    out.line(f"v = {out.ids[2]}")
    out.line("inner_lane = tl.arange(0, KT)")
    out.line("wb = 0 if SHARED else b * NW")
    for m in range(block.dim):
        out.line(f"acc{m} = tl.full((KT,), 0, T1.dtype.element_ty)")
    for p, path in enumerate(paths):
        n = _inner(path, op)
        prefix = f"p{index}_{p}_"
        width = path.out.mul
        if uvw_tiled and width <= 128 and not (width & (width - 1)):
            _uvw_second_tiled(out, path, prefix, block)
            continue
        out.line(f"for start in tl.range(0, tl.cdiv({n}, KT), loop_unroll_factor=1, num_stages=STAGES):")
        out.level += 1
        out.line("inner = start * KT + inner_lane")
        channels = _channels(path, op, "v", "inner")
        mask = f"(v < {block.mul}) & (inner < {n})"
        _load_operands(out, path, op, prefix, channels, "b", mask)
        addr = _weight_address(path, channels)
        out.load(f"{prefix}w", "T3", f"wb + {addr}", mask)
        _project(out, path, op, prefix, "(KT,)")
        for m in range(block.dim):
            out.line(f"acc{m} += {prefix}e{m} * ({prefix}w * {_constant(path.path_weight)})")
        out.level -= 1
    address = _address("b * D1", "v", block)
    for m in range(block.dim):
        out.store(f"{address} + {m}", f"tl.sum(acc{m}, 0)", f"v < {block.mul}")


def _uvw_second_tiled(out, path, prefix, block):
    """Keep each G row live across U tiles and broadcast X over the contiguous W lanes."""
    x, _, g = _blocks(path)
    u_tile = f"(KT // {g.mul})"
    out.line(f"w = tl.arange(0, {g.mul})")
    g_addr = _address("b * D2", "w[None, :]", g)
    for m in range(g.dim):
        out.load(f"{prefix}g{m}", "T1", f"{g_addr} + {m}", f"v < {block.mul}")
    out.line(f"for start in tl.range(0, tl.cdiv({x.mul}, {u_tile}), loop_unroll_factor=1, num_stages=STAGES):")
    out.level += 1
    out.line(f"u = start * {u_tile} + tl.arange(0, {u_tile})")
    mask = f"(v < {block.mul}) & (u[:, None] < {x.mul})"
    x_addr = _address("b * D0", "u[:, None]", x)
    for m in range(x.dim):
        out.load(f"{prefix}x{m}", "T2", f"{x_addr} + {m}", mask)
    w_addr = _weight_address(path, ("u[:, None]", "v", "w[None, :]"))
    out.load(f"{prefix}w", "T3", f"wb + {w_addr}", mask)
    _project(out, path, "c", prefix, f"({u_tile}, {g.mul})")
    for m in range(block.dim):
        value = f"{prefix}e{m} * ({prefix}w * {_constant(path.path_weight)})"
        out.line(f"acc{m} += tl.reshape({value}, (KT,))")
    out.level -= 1


def _uvw_second_weight_first(out, ir, unit, index):
    """Fused Y adjoint: reduce W against G within each owned U tile, then apply CG."""
    block, paths, _ = unit
    out.line("b = tile.to(tl.int64)")
    out.line("wb = b * NW")
    for m in range(block.dim):
        out.line(f"acc{m} = tl.full((), 0, T1.dtype.element_ty)")
    for p, path in enumerate(paths):
        x, _, g = _blocks(path)
        prefix = f"p{index}_{p}_"
        width = 1 << (g.mul - 1).bit_length()
        u_tile = f"(KT // {width})"
        out.line(f"w = tl.arange(0, {width})")
        g_addr = _address("b * D2", "w", g)
        for m in range(g.dim):
            out.load(f"g{m}", "T1", f"{g_addr} + {m}", f"w < {g.mul}")
        for m in range(block.dim):
            out.line(f"{prefix}sum{m} = tl.full(({u_tile},), 0, T1.dtype.element_ty)")
        out.line(f"for start in tl.range(0, tl.cdiv({x.mul}, {u_tile}), loop_unroll_factor=1, num_stages=STAGES):")
        out.level += 1
        out.line(f"u = start * {u_tile} + tl.arange(0, {u_tile})")
        x_addr = _address("b * D0", "u", x)
        for m in range(x.dim):
            out.load(f"{prefix}x{m}", "T2", f"{x_addr} + {m}", f"u < {x.mul}")
        w_addr = _weight_address(path, ("u[:, None]", "0", "w[None, :]"))
        _load_uvw_weight(out, "weight", w_addr, f"(u[:, None] < {x.mul}) & (w[None, :] < {g.mul})")
        for m in range(g.dim):
            out.line(f"{prefix}g{m} = tl.sum(weight * g{m}[None, :], 1)")
        _project(out, path, "c", prefix, f"({u_tile},)")
        for m in range(block.dim):
            out.line(f"{prefix}sum{m} += {prefix}e{m}")
        out.level -= 1
        for m in range(block.dim):
            out.line(f"acc{m} += tl.sum({prefix}sum{m}, 0) * {_constant(path.path_weight)}")
    addr = _address("b * D1", "0", block)
    for m in range(block.dim):
        out.store(f"{addr} + {m}", f"acc{m}", "b < N")


def _shared_dot(out, op, ir, unit, index):
    """Shared UVW A/B: project CG directly into the batch-by-contraction tile."""
    block, paths, _ = unit
    out.line("b = (tile * BT + tl.arange(0, BT)).to(tl.int64)")
    out.line(f"target = {out.ids[2]} * MT + tl.arange(0, MT)")
    out.line(f"valid = (b[:, None] < N) & (target[None, :] < {block.mul})")
    for m in range(block.dim):
        out.line(f"acc{m} = tl.full((BT, MT), 0, tl.float32)")
    for p, path in enumerate(paths):
        n = _inner(path, op)
        prefix = f"p{index}_{p}_"
        stages = ", num_stages=1" if n >= 64 else ""
        out.line(f"for start in tl.range(0, tl.cdiv({n}, KT), loop_unroll_factor=1{stages}):")
        out.level += 1
        out.line("inner = start * KT + tl.arange(0, KT)")
        x_channels = _channels(path, op, "0", "inner[None, :]")
        _load_operands(out, path, op, prefix, x_channels, "b[:, None]", f"(b[:, None] < N) & (inner[None, :] < {n})")
        w_channels = _channels(path, op, "target[None, :]", "inner[:, None]")
        address = _weight_address(path, w_channels)
        out.load(f"{prefix}w", "T3", address, f"(inner[:, None] < {n}) & (target[None, :] < {block.mul})")
        _project(out, path, op, prefix, "(BT, KT)")
        for m in range(block.dim):
            out.line(
                f"acc{m} = tl.dot({prefix}e{m}, {prefix}w * {_constant(path.path_weight)}, acc{m}, input_precision='ieee')"
            )
        out.level -= 1
    address = _address(f"b[:, None] * D{_TARGET[op]}", "target[None, :]", block)
    for m in range(block.dim):
        out.store(f"{address} + {m}", f"acc{m}", "valid")


def _weight(out, op, ir, unit, index):
    path = unit.paths[0]
    n = path.weight_numel
    out.line(f"weight = {out.ids[2]} * MT + tl.arange(0, MT)")
    if ir.shared_weights:
        out.line("batch_step = tl.cdiv(N, NSPLIT * BT)")
        out.line("split = tile")
        out.line("acc = tl.full((MT,), 0, T1.dtype.element_ty)")
        out.line("for start in range(split * batch_step, (split + 1) * batch_step):")
        out.level += 1
        out.line("b = (start * BT + tl.arange(0, BT)).to(tl.int64)[:, None]")
        out.line(f"valid = (b < N) & (weight[None, :] < {n})")
    else:
        out.line("b = tile.to(tl.int64)")
        out.line(f"valid = weight < {n}")
    if path.mode == "uvu":
        u, v, w = f"weight // {path.in2.mul}", f"weight % {path.in2.mul}", f"weight // {path.in2.mul}"
    else:
        u = f"weight // {path.in2.mul * path.out.mul}"
        v = f"(weight // {path.out.mul}) % {path.in2.mul}"
        w = f"weight % {path.out.mul}"
    prefix = f"p{index}_"
    _load_operands(out, path, op, prefix, (u, v, w), "b", "valid")
    _project(out, path, op, prefix, "(BT, MT)" if ir.shared_weights else "(MT,)")
    if ir.shared_weights:
        out.line(f"acc += tl.sum({prefix}e0, 0)")
        out.level -= 1
        out.line("value = acc")
        out.line("base = split * NW")
    else:
        out.line(f"value = {prefix}e0")
        out.line("base = b * NW")
    out.store(f"base + {path.weight_offset} + weight", f"value * {_constant(path.path_weight)}", f"weight < {n}")


def _weight_flat(out, op, ir, unit, index):
    """Pack multiple UVU weight rows into a single CTA instead of padding each row."""
    path = unit.paths[0]
    width = path.weight_numel
    if index == 0:
        out.line("bw = tile * BT + tl.arange(0, BT)")
        out.line(f"b = (bw // {width}).to(tl.int64)")
        out.line(f"weight = bw % {width}")
        out.line("valid = b < N")
    u = f"weight // {path.in2.mul}"
    v = f"weight % {path.in2.mul}"
    prefix = f"p{index}_"
    _load_operands(out, path, op, prefix, (u, v, u), "b", "valid")
    _project(out, path, op, prefix, "(BT,)")
    out.store(f"b * NW + {path.weight_offset} + weight", f"{prefix}e0 * {_constant(path.path_weight)}", "valid")


def _uvw_weight(out, op, ir, unit, index):
    """Project X/Y once for each (u, v) and dot with the contiguous tile of G channels."""
    path = unit.paths[0]
    x, y, g = _blocks(path)
    out.line("b = tile.to(tl.int64)")
    channel_tile = out.ids[2]
    out.line(f"w_tiles: tl.constexpr = ({g.mul} + MT - 1) // MT")
    out.line(f"uv = ({channel_tile} // w_tiles) * KT + tl.arange(0, KT)")
    out.line(f"w = ({channel_tile} % w_tiles) * MT + tl.arange(0, MT)")
    out.line(f"valid_uv = uv < {x.mul * y.mul}")
    out.line(f"valid_w = w < {g.mul}")
    u, v = f"uv // {y.mul}", f"uv % {y.mul}"
    prefix = f"p{index}_"
    for name, axis, channel, block, valid in (
        ("x", 0, u, x, "valid_uv"),
        ("y", 1, v, y, "valid_uv"),
        ("g", 2, "w", g, "valid_w"),
    ):
        addr = _address(f"b * D{axis}", channel, block)
        for m in range(block.dim):
            out.load(f"{prefix}{name}{m}", _PTR[op][name], f"{addr} + {m}", valid)
    _project(out, path, "a", prefix, "(KT,)")
    # Keep the projection on the UV axis so the generated multiply with G is
    # the only W-dependent operation. Each tile writes native [U, V, W] rows.
    value = " + ".join(f"{prefix}e{m}[:, None] * {prefix}g{m}[None, :]" for m in range(g.dim))
    out.line(f"value = ({value}) * {_constant(path.path_weight)}")
    weight = f"b * NW + {path.weight_offset} + uv[:, None] * {g.mul} + w[None, :]"
    out.store(weight, "value", "valid_uv[:, None] & valid_w[None, :]")


def generate(op, ir, kind, budget, name, *, uvw_tiled=False, uvw_register=False):
    """Return generated Triton Python and the static launch packs."""
    units = packs(op, ir, kind, budget)
    out = _Code()
    out.line("import triton")
    out.line("import triton.language as tl")
    out.line("")
    out.line("@triton.jit")
    out.line(f"def {name}(T1, T2, T3, OUT, N, D0: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr, NW: tl.constexpr,")
    out.line("            BT: tl.constexpr, MT: tl.constexpr, KT: tl.constexpr, SHARED: tl.constexpr,")
    out.line("            NSPLIT: tl.constexpr, STAGES: tl.constexpr, ADD: tl.constexpr):")
    out.level += 1
    _emit_schedule(out, op, ir, kind, units, uvw_tiled=uvw_tiled, uvw_register=uvw_register)
    return "\n".join(out.lines) + "\n", units


def _emit_schedule(out, op, ir, kind, units, *, uvw_tiled=False, uvw_register=False):
    out.line(f"tile = {out.ids[0]}")
    emit = {
        "diagonal": _diagonal,
        "diagonal-interleave": _diagonal,
        "uvu-tiled": _diagonal,
        "uvu-compact": _diagonal,
        "diagonal-reduction": _second,
        "legacy-diagonal-reduction": _reduction,
        "reduction": _reduction,
        "uvw-output": _uvw_native,
        "uvw-register": _uvw_register_forward,
        "uvw-first": _uvw_native,
        "uvw-second": _uvw_second,
        "uvw-second-256": _uvw_second,
        "uvw-second-512": _uvw_second,
        "uvw-second-register": _uvw_second,
        "shared-dot": _shared_dot,
        "weight": _weight,
        "weight-flat": _weight_flat,
        "uvw-weight": _uvw_weight,
    }[kind]
    for group, packed in enumerate(units):
        out.line(f"{'if' if group == 0 else 'elif'} {out.ids[1]} == {group}:")
        out.level += 1
        loaded = {}
        for index, unit in enumerate(packed):
            if kind in _DIAGONAL_KINDS:
                emit(out, op, ir, unit, index, loaded, kind)
            elif emit is _reduction:
                emit(out, op, ir, unit, index, uvw_tiled=uvw_tiled)
            elif emit in (_uvw_native, _uvw_second):
                emit(out, op, ir, unit, index, uvw_tiled=uvw_tiled, uvw_register=uvw_register)
            else:
                emit(out, op, ir, unit, index)
        out.level -= 1
    if not units:
        out.line("pass")


def generate_backward(ir, name, schedules):
    """Emit disjoint B, C, D subgrids within one kernel launch."""
    out = _Code()
    out.line("import triton")
    out.line("import triton.language as tl")
    out.line()
    for op, kind, budget, constants, _ in schedules:
        out.line("@triton.jit")
        out.line(f"def body_{op}(T1, T2, T3, OUT, N, BATCH, GROUP, CHANNEL):")
        out.level = 1
        for key, value in constants.items():
            out.line(f"{key}: tl.constexpr = {value!r}")
        out.ids = ("BATCH", "GROUP", "CHANNEL")
        _emit_schedule(out, op, ir, kind, packs(op, ir, kind, budget))
        out.level = 0
        out.line()
    out.line("@triton.jit")
    out.line(f"def {name}(G, X, Y, W, DX, DY, DW, N):")
    out.level = 1
    out.line("idx = tl.program_id(0)")
    offset = 0
    for index, ((op, _, _, _, grid), args) in enumerate(zip(schedules, ("G, Y, W, DX", "G, X, W, DY", "G, X, Y, DW"))):
        batch, groups, channels = grid
        stop = offset + batch * groups * channels
        header = ("if idx < ", "elif idx < ", "else:")[index]
        out.line(f"{header}{stop}:" if index < 2 else header)
        out.level = 2
        local = f"(idx - {offset})" if offset else "idx"
        out.line(f"body_{op}({args}, N, {local} % {batch}, ({local} // {batch}) % {groups}, {local} // {batch * groups})")
        out.level = 1
        offset = stop
    return "\n".join(out.lines) + "\n", offset


def generate_uvu_backward(ir, kernel_name, *, tuned=False):
    """Emit one fused backward CTA per sample and full coupled-channel tile."""
    out = _Code()
    out.line("import triton")
    out.line("import triton.language as tl")
    out.line()
    out.line("@triton.jit")
    out.line(f"def {kernel_name}(T1, X, Y, W, DX, DY, DW, N, BT: tl.constexpr, MT: tl.constexpr):")
    out.level = 1
    out.line("ADD: tl.constexpr = False")
    out.line("b = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)")
    out.line("u_base = tl.program_id(1) * MT")
    out.line("u = u_base + tl.arange(0, MT)")

    tile_zero = "tl.full((BT, MT), 0.0, T1.dtype.element_ty)"
    y_blocks = {}
    for block in ir.blocks[1]:
        y_blocks[block] = [(block.offset + j, f"y_{block.offset + j}") for j in range(block.dim * block.mul)]
    ranges = {}
    ordered_paths = [path for block in ir.blocks[0] for path in ir.paths if path.in1 == block]
    for index, path in enumerate(ordered_paths):
        first, _ = ranges.get(path.in2, (index, index))
        ranges[path.in2] = first, index
    y_indices = {pos: name for block in y_blocks.values() for pos, name in block}

    def load_y(values):
        for pos, name in values:
            out.load(name, "Y", f"b[:, None] * {ir.dims[1]} + {pos}", "b[:, None] < N")
            out.line(f"d{name} = {tile_zero}")

    def store_y(values, active=True):
        for pos, name in values:
            value = f"tl.sum(d{name}, 1)" if active else "0.0"
            out.line(f"tl.store(DY + b * {ir.dims[1]} + {pos}, {value}, b < N, eviction_policy='evict_first')")

    if not tuned:
        load_y(y_indices.items())

    # Each input block owns its dx accumulator. A single producer per output
    # block allows every g component to be consumed at its only point of use.
    step = 0
    for block in ir.blocks[0]:
        if not block.mul:
            continue
        x_base = f"b[:, None] * {ir.dims[0]} + {block.offset}"
        out.line(f"valid = (b[:, None] < N) & (u[None, :] < {block.mul})")
        for i in range(block.dim):
            out.line(f"dx_{i} = {tile_zero}")
        paths = [(index, path) for index, path in enumerate(ir.paths) if path.in1 == block]
        if paths:
            if tuned and block.dim > 1:
                _load_uvu_rows(out, "X", x_base, block.mul, block.dim, [f"x{i}" for i in range(block.dim)])
            else:
                for i in range(block.dim):
                    out.load(f"x{i}", "X", f"{x_base} + u[None, :] * {block.dim} + {i}", "valid")
        for index, path in paths:
            prefix = f"p{index}_"
            if tuned and step == ranges[path.in2][0]:
                load_y(y_blocks[path.in2])
            g_base = f"b[:, None] * {ir.dims[2]} + {path.out.offset}"
            if tuned and path.out.dim > 1:
                _load_uvu_rows(out, "T1", g_base, path.out.mul, path.out.dim, [f"{prefix}g{k}" for k in range(path.out.dim)])
            else:
                for k in range(path.out.dim):
                    out.load(f"{prefix}g{k}", "T1", f"{g_base} + u[None, :] * {path.out.dim} + {k}", "valid")
            by_y = [[] for _ in range(path.in2.dim)]
            for i, j, k, cg in path.cg_nonzeros:
                by_y[j].append((f"x{i}", f"{prefix}g{k}", cg))
            for j, terms in enumerate(by_y):
                out.line(f"{prefix}z{j} = {_expression(terms) if terms else tile_zero}")
            dws = []
            w_base = f"b[:, None] * {ir.weight_numel} + {path.weight_offset}"
            for v in range(path.in2.mul):
                term = f"{prefix}v{v}_"
                out.load(f"{term}w", "W", f"{w_base} + u[None, :] * {path.in2.mul} + {v}", "valid")
                out.line(f"{term}w_scaled = {term}w * {_constant(path.path_weight)}")
                for j in range(path.in2.dim):
                    y = y_indices[path.in2.offset + v * path.in2.dim + j]
                    out.line(f"{term}y{j} = {y}")
                    out.line(f"d{y} += {prefix}z{j} * {term}w_scaled")
                for k in range(path.out.dim):
                    out.line(f"{term}g{k} = {prefix}g{k}")
                _project(out, path, "b", term)
                for i in range(block.dim):
                    out.line(f"dx_{i} += {term}e{i} * {term}w_scaled")
                dws.append(f"{term}dw")
                products = " + ".join(f"{term}y{j} * {prefix}z{j}" for j in range(path.in2.dim))
                out.line(f"{term}dw = ({products}) * {_constant(path.path_weight)}")
            _store_uvu_rows(out, dws, w_base, block.mul, target="DW")
            if tuned and step == ranges[path.in2][1]:
                store_y(y_blocks[path.in2])
            step += 1
        _store_uvu_rows(out, [f"dx_{i}" for i in range(block.dim)], x_base, block.mul, target="DX")

    if tuned:
        for block, values in y_blocks.items():
            if block not in ranges:
                store_y(values, active=False)
    else:
        store_y(y_indices.items())
    return "\n".join(out.lines) + "\n"


def maximum_width(kind, units):
    return max(
        (unit.paths[0].weight_numel if unit.block is None else unit.block.mul for packed in units for unit in packed),
        default=0,
    )
