"""Generate the source-CSR first adjoint. Each (source block, channel) has one writer."""

import hashlib
from collections import Counter, defaultdict
from functools import partial
from typing import NamedTuple

import torch

from . import codegen, static_node


class Source(NamedTuple):
    key: str
    name: str
    text: str
    part_count: int
    bu: int = 32
    cost: int = 0


def eligible(plan):
    """Bound the size of the generated O(3) program, including its largest source loop."""
    return (
        bool(plan.groups)
        and plan.supported
        and len(plan.ir.in1) <= 8
        and len(plan.ir.paths) <= 100
        and plan.ir_nz <= 16384
        and all(cls.signature[0] == "l" for cls in plan.classes["b"])
        and all(group.mul >= 32 and max(group.body[:3]) <= 13 for group in plan.groups)
        and all(p.connection_mode == "uvu" and p.has_weight for p in plan.ir.paths)
    )


def tiles(plan, dtype):
    # Keeping the channel reduction inside one warp avoids a CTA barrier for
    # each edge and y component. One channel per lane bounds register pressure.
    return 32, 1


def _bundles(plan, dtype=None, tile_class=None):
    by_width = defaultdict(list)
    for cls in plan.classes["b"]:
        by_width[cls.mul].extend(cls.groups)
    source_blocks = (
        {
            (path.target, path.body.dim1)
            for groups in by_width.values()
            for pack in static_node._path_packs(plan, "b", groups, 1)
            for path in pack
        }
        if by_width
        else set()
    )
    source_dimension = sum(dimension for _, dimension in source_blocks)
    fused = tile_class != "sm_90" and dtype == torch.float32 and source_dimension <= 9
    bundles = []
    for width, groups in sorted(by_width.items()):
        budget = source_dimension if fused else 1
        bundles.extend((width, paths) for paths in static_node._path_packs(plan, "b", groups, budget))
    return bundles


def _cost(bundle):
    width, paths = bundle
    return width * sum(len(p.body.nonzeros) for p in paths)


def _partition(bundles, dtype, count=2):
    """Balance estimated per-edge CG work while keeping each source block indivisible."""
    costs = [_cost(bundle) for bundle in bundles]
    order = sorted(range(len(bundles)), key=costs.__getitem__, reverse=True)
    if dtype == torch.float64 or len(order) == 1:
        # Independent compile units give the low-degree FP64 kernels their own
        # register allocation. The caller alternates these launches by stream.
        return [[index] for index in order]
    groups = [[] for _ in range(count)]
    work = [0] * count
    # Bound the size of each large generated kernel (three bundles apiece for C8).
    limit = (len(order) + 1) // 2 if len(order) >= 6 else len(order)
    for index in order:
        group = min((i for i in range(count) if len(groups[i]) < limit), key=lambda i: (work[i], len(groups[i]), i))
        groups[group].append(index)
        work[group] += costs[index]
    return groups


def _classes(body):
    """Group (i,j) rows with identical k support and exactly equal or negated coefficients."""
    rows = defaultdict(list)
    for i, j, k, coefficient in body.nonzeros:
        rows[i, j].append((k, coefficient))
    classes = defaultdict(list)
    for (i, j), terms in sorted(rows.items()):
        sign = 1 if terms[0][1] > 0 else -1
        signature = tuple((k, sign * c) for k, c in terms)
        classes[signature].append((i, j, sign))
    return classes


_ZERO = "tl.full((BU,), 0.0, g.dtype.element_ty)"
_ARGS = "g, x, y, w, dx, dy, dw, dst, perm, rowptr, E"
_META = "BU, COMPUTE_DX, COMPUTE_DY, COMPUTE_DW, G_STRIDE, X_STRIDE, Y_STRIDE, W_STRIDE"


def _weight(emit, level, offset):
    emit(level, "if COMPUTE_DX or COMPUTE_DY:")
    emit(level + 1, f"wv = tl.load(wrow + {offset} + u, mask=mask, other=0.0, eviction_policy='evict_first')")


def _gradient(emit, level, p, k, name=None, mask="mask"):
    addr = f"grow + {p.gathered} + u * {p.body.dim3} + {k}"
    name = f"g{k}" if name is None else name
    emit(level, f"{name} = tl.load({addr}, mask={mask}, other=0.0, eviction_policy='evict_last')")


def _emit_path(emit, level, p, shared_gathered, loaded_g):
    d1, d2 = p.body[:2]
    # Fold a varying path weight into the CG constants before either precision
    # consumes them, exactly as for a common path coefficient.
    body = p.body if p.coefficient is None else p.body.scaled(p.coefficient)
    shared = p.gathered in shared_gathered
    prefix = f"g{p.gathered}_" if shared else "g"
    _weight(emit, level, p.weight)
    for k in sorted({k for _, _, k, _ in body.nonzeros}):
        name = f"{prefix}{k}"
        if name not in loaded_g:
            _gradient(emit, level, p, k, name)
            if shared:
                loaded_g.add(name)
    emit(level, "if COMPUTE_DX or COMPUTE_DW:")
    for i in range(d1):
        emit(level + 1, f"a{i} = {_ZERO}")
    emit(level, "if COMPUTE_DY:")
    for j in range(d2):
        emit(level + 1, f"b{j} = {_ZERO}")
    for terms, members in _classes(body).items():
        q = codegen._signed_factor_terms([(c, f"{prefix}{k}") for k, c in terms], "0.0", "g.dtype.element_ty")
        emit(level, f"q = {q}")
        emit(level, "if COMPUTE_DX or COMPUTE_DW:")
        for i, j, sign in members:
            operand = "q" if sign > 0 else "-q"
            emit(level + 1, f"a{i} = tl.fma(y{j}, {operand}, a{i})")
        emit(level, "if COMPUTE_DY:")
        for i, j, sign in members:
            operand = "q" if sign > 0 else "-q"
            emit(level + 1, f"b{j} = tl.fma(x{p.target}_{i}, {operand}, b{j})")
    emit(level, "if COMPUTE_DX:")
    for i in range(d1):
        acc = f"gx{p.target}_{i}"
        emit(level + 1, f"{acc} = tl.fma(wv, a{i}, {acc})")
    emit(level, "if COMPUTE_DW:")
    value = codegen._fma_sum([(f"x{p.target}_{i}", f"a{i}") for i in range(d1)], _ZERO)
    emit(level + 1, f"dwv = {value}")
    emit(level + 1, f"tl.store(dwrow + {p.weight} + u, dwv, mask=mask, eviction_policy='evict_first')")
    emit(level, "if COMPUTE_DY:")
    for j in range(d2):
        emit(level + 1, f"gy{j} = tl.fma(wv, b{j}, gy{j})")


def _emit_bundle(emit, level, paths, width, local_base, part_base, active_y, direct, *, hopper=False):
    emit(level, f"tile = part - {local_base}")
    emit(level, "u = tile * BU + tl.arange(0, BU)")
    emit(level, f"mask = u < {width}")
    blocks = {p.target: p.body.dim1 for p in paths}
    for target, dimension in blocks.items():
        emit(level, f"col{target} = n * X_STRIDE + {target} + u * {dimension}")
        emit(level, "if COMPUTE_DY or COMPUTE_DW:")
        for i in range(dimension):
            addr = f"x + col{target} + {i}"
            emit(level + 1, f"x{target}_{i} = tl.load({addr}, mask=mask, other=0.0, eviction_policy='evict_last')")
        emit(level, "if COMPUTE_DX:")
        for i in range(dimension):
            emit(level + 1, f"gx{target}_{i} = {_ZERO}")
    emit(level, "for s in tl.range(start, end, 1, num_stages=1):")
    inner = level + 1
    emit(inner, "e = tl.load(perm + s)")
    emit(inner, "grow = g + tl.load(dst + e) * G_STRIDE")
    emit(inner, "wrow = w + e * W_STRIDE")
    emit(inner, "dwrow = dw + e * W_STRIDE")
    emit(inner, "if COMPUTE_DY:")
    row = "e" if direct else f"((tile.to(tl.int64) + {part_base}) * E + e)"
    emit(inner + 1, f"dyrow = dy + {row} * Y_STRIDE")
    by_y = defaultdict(list)
    for p in paths:
        by_y[p.edge, p.body.dim2].append(p)
    for (offset, dimension), group in by_y.items():
        emit(inner, "if COMPUTE_DX or COMPUTE_DW:")
        for j in range(dimension):
            emit(inner + 1, f"y{j} = tl.load(y + e * Y_STRIDE + {offset + j})")
        emit(inner, "if COMPUTE_DY:")
        for j in range(dimension):
            emit(inner + 1, f"gy{j} = {_ZERO}")
        shared_gathered = {off for off, n in Counter(p.gathered for p in group).items() if n > 1} if hopper else set()
        loaded_g = set()
        for path in group:
            _emit_path(emit, inner, path, shared_gathered, loaded_g)
        emit(inner, "if COMPUTE_DY:")
        for j in range(dimension):
            emit(inner + 1, f"tl.store(dyrow + {offset + j}, tl.sum(gy{j}, axis=0), eviction_policy='evict_first')")
    # Every partial plane must define every active y-column. Blocks with no
    # paths anywhere are handled by the plan's empty-block initialization.
    for offset, dimension in sorted(active_y.difference(by_y)):
        emit(inner, "if COMPUTE_DY:")
        for j in range(dimension):
            emit(inner + 1, f"tl.store(dyrow + {offset + j}, 0.0, eviction_policy='evict_first')")
    emit(level, "if COMPUTE_DX:")
    for target, dimension in blocks.items():
        for i in range(dimension):
            emit(level + 1, f"tl.store(dx + col{target} + {i}, gx{target}_{i}, mask=mask, eviction_policy='evict_first')")


def _build_source(name, bundles, indices, bu, part_bases, active_y, direct, outline, *, bundle, args, meta, swizzled=False):
    emit = codegen._Emitter()
    emit(0, "import triton")
    emit(0, "import triton.language as tl")
    constants = ", ".join(f"{arg}: tl.constexpr" for arg in meta.split(", "))
    # High-degree C8 bundles have long edge loops. Compiling those loops as
    # device functions avoids optimizing all three branches as one unit.
    unit_args = args + ", n, part, start, end"
    if outline:
        base = 0
        for index in indices:
            width, paths = bundles[index]
            emit(0, "@triton.jit(noinline=True)")
            emit(0, f"def unit{index}({unit_args}, {constants}):")
            bundle(emit, 1, paths, width, base, part_bases[index], active_y, direct)
            base += (width + bu - 1) // bu
    emit(0, "@triton.jit")
    if swizzled:
        constants += ", NODE_MAJOR: tl.constexpr = False"
    emit(0, f"def {name}({args}, {constants}):")
    if swizzled:
        codegen._node_ids(emit, 1)
        emit(1, "part = task")
    else:
        emit(1, "n = tl.program_id(0).to(tl.int64)")
        emit(1, "part = tl.program_id(1)")
    emit(1, "start = tl.load(rowptr + n)")
    emit(1, "end = tl.load(rowptr + n + 1)")
    base = 0
    for index in indices:
        width, paths = bundles[index]
        stop = base + (width + bu - 1) // bu
        if len(indices) > 1:
            emit(1, f"{'if' if base == 0 else 'elif'} part < {stop}:")
        level = 1 + (len(indices) > 1)
        if outline:
            emit(level, f"unit{index}({unit_args}, {meta})")
        else:
            bundle(emit, level, paths, width, base, part_bases[index], active_y, direct)
        base = stop
    text = emit.text()
    return Source(hashlib.sha256(text.encode()).hexdigest(), name, text, base)


def _source(name, bundles, indices, bu, part_bases, active_y, direct, outline, *, swizzled=False, hopper=False):
    return _build_source(
        name,
        bundles,
        indices,
        bu,
        part_bases,
        active_y,
        direct,
        outline,
        bundle=partial(_emit_bundle, hopper=True) if hopper else _emit_bundle,
        args=_ARGS,
        meta=_META,
        swizzled=swizzled,
    )


def max_angular(plan):
    return max((max(g.body[:3]) for g in plan.groups), default=0)


def hopper_tile(plan, dtype, kind, width, paths, role="all"):
    angular = max_angular(plan)
    if width < 64 or width % 64 or role != "all" or angular > 7:
        return 32
    dim = max(p.body.dim1 for p in paths)
    if dtype == torch.float64:
        wide = (kind == "bcd" and dim <= 3) or (kind == "bcd2" and dim == 1)
    else:
        light = len(paths) <= 4 or (len(paths) == 6 and width == 64 and angular == 5)
        wide = dtype == torch.float32 and (
            (kind in ("bcd", "bcd2") and dim <= 5) or (kind == "bcd3" and (dim == 1 or (dim == 3 and light)))
        )
    return 64 if wide else 32


def _sources(plan, dtype, bu, kind, build, tile_class=None):
    bundles = _bundles(plan, dtype, tile_class)
    bundle_bu = [
        64
        if tile_class != "sm_90"
        and kind == "bcd"
        and dtype == torch.float64
        and bu == 32
        and max((path.body.dim1 for path in paths), default=0) <= 3
        else bu
        for _, paths in bundles
    ]
    if tile_class == "sm_90":
        bundle_bu = [hopper_tile(plan, dtype, kind, width, paths) for width, paths in bundles]
    active_y = {(p.edge, p.body.dim2) for _, paths in bundles for p in paths}
    # Plane numbering follows canonical bundle order. Changing the two stream
    # workloads must never change which terms are added together by reduce_dy.
    part_bases = []
    total_parts = 0
    for (width, _), tile in zip(bundles, bundle_bu):
        part_bases.append(total_parts)
        total_parts += (width + tile - 1) // tile
    outline = dtype == torch.float32 and len(bundles) >= 6 and any(max(g.body[:3]) >= 11 for g in plan.groups)
    partitions = (
        3
        if kind == "bcd2" and dtype == torch.float32 and max((max(group.body[:3]) for group in plan.groups), default=0) >= 11
        else 2
    )
    groups = [[i] for i in range(len(bundles))] if tile_class == "sm_90" else _partition(bundles, dtype, partitions)
    for index, indices in enumerate(groups):
        name = f"sform_{kind}_{plan.key[:16]}_{index}"
        tile = bundle_bu[indices[0]]
        source = build(
            name,
            bundles,
            indices,
            tile,
            part_bases,
            active_y,
            total_parts == 1,
            outline and tile_class != "sm_90",
            swizzled=tile_class == "sm_90",
        )
        source = source._replace(bu=tile)
        cost = sum(_cost(bundles[i]) for i in indices)
        yield source._replace(cost=cost), cost


def sources(plan, dtype, bu, tile_class=None):
    build = partial(_source, hopper=tile_class == "sm_90")
    return tuple(source for source, _ in _sources(plan, dtype, bu, "bcd", build, tile_class))


def load_kernel(source, owner):
    return codegen._load_cached(
        ("static-bcd", source.key, codegen._interpret()), lambda: source.name, lambda: source.text, owner
    )
