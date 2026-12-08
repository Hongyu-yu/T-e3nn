"""Generate the factored second adjoint with one traversal of source CSR."""

from collections import Counter, defaultdict
from functools import partial
from typing import NamedTuple

from . import codegen, static_bcd
from .static_bcd import _ZERO


class Source(NamedTuple):
    key: str
    name: str
    text: str
    part_count: int
    cost: int
    bu: int = 32


eligible = static_bcd.eligible
tiles = static_bcd.tiles

_ARGS = "g, x, y, w, rx, ry, rw, hx, hy, hw, dst, perm, rowptr, E"
_META = "BU, HAVE_RX, HAVE_RY, HAVE_RW, COMPUTE_HX, COMPUTE_HY, COMPUTE_HW, G_STRIDE, X_STRIDE, Y_STRIDE, W_STRIDE"


def _emit_path(emit, level, p, shared_gathered, loaded_g):
    d2 = p.body.dim2
    body = p.body if p.coefficient is None else p.body.scaled(p.coefficient)
    emit(level, "if (ACTIVE_HX and HAVE_RY) or (COMPUTE_HY and HAVE_RX):")
    emit(level + 1, f"wv = tl.load(wrow + {p.weight} + u, mask=mask, other=0.0, eviction_policy='evict_first')")
    emit(level, "if (ACTIVE_HX or COMPUTE_HY) and HAVE_RW:")
    emit(level + 1, f"rwv = tl.load(rwrow + {p.weight} + u, mask=mask, other=0.0, eviction_policy='evict_first')")
    emit(level, "if ACTIVE_HX:")
    for j in range(d2):
        emit(level + 1, "if HAVE_RY and HAVE_RW:")
        emit(level + 2, f"yd{j} = tl.fma(ry{j}, wv, y{j} * rwv)")
        emit(level + 1, "elif HAVE_RY:")
        emit(level + 2, f"yd{j} = ry{j} * wv")
        emit(level + 1, "else:")
        emit(level + 2, f"yd{j} = y{j} * rwv")
    # An output block may feed several paths of this source block. Keep its g
    # components under distinct names so later paths can reuse their first load.
    shared = p.gathered in shared_gathered
    prefix = f"g{p.gathered}_" if shared else "g"
    for k in sorted({k for _, _, k, _ in body.nonzeros}):
        name = f"{prefix}{k}"
        if name not in loaded_g:
            static_bcd._gradient(emit, level, p, k, name)
            if shared:
                loaded_g.add(name)
    emit(level, "if USE_X:")
    for j in range(d2):
        emit(level + 1, f"sx{j} = {_ZERO}")
    emit(level, "if USE_RX:")
    for j in range(d2):
        emit(level + 1, f"srx{j} = {_ZERO}")

    # The signed classes share each contraction of g across the three
    # accumulators and all members with the same (possibly negated) CG row.
    for terms, members in static_bcd._classes(body).items():
        q = codegen._signed_factor_terms([(c, f"{prefix}{k}") for k, c in terms], "0.0", "g.dtype.element_ty")
        emit(level, f"q = {q}")
        for i, j, sign in members:
            operand = "q" if sign > 0 else "-q"
            acc = f"hx{p.target}_{i}"
            emit(level, "if ACTIVE_HX:")
            emit(level + 1, f"{acc} = tl.fma(yd{j}, {operand}, {acc})")
            emit(level, "if USE_X:")
            emit(level + 1, f"sx{j} = tl.fma(x{p.target}_{i}, {operand}, sx{j})")
            emit(level, "if USE_RX:")
            emit(level + 1, f"srx{j} = tl.fma(rx{p.target}_{i}, {operand}, srx{j})")

    emit(level, "if COMPUTE_HW:")
    emit(level + 1, f"hwv = {_ZERO}")
    for j in range(d2):
        emit(level, "if COMPUTE_HY and HAVE_RX:")
        emit(level + 1, f"hy{j} = tl.fma(srx{j}, wv, hy{j})")
        emit(level, "if COMPUTE_HY and HAVE_RW:")
        emit(level + 1, f"hy{j} = tl.fma(sx{j}, rwv, hy{j})")
        emit(level, "if COMPUTE_HW and HAVE_RX:")
        emit(level + 1, f"hwv = tl.fma(srx{j}, y{j}, hwv)")
        emit(level, "if COMPUTE_HW and HAVE_RY:")
        emit(level + 1, f"hwv = tl.fma(sx{j}, ry{j}, hwv)")
    emit(level, "if COMPUTE_HW:")
    emit(level + 1, f"tl.store(hwrow + {p.weight} + u, hwv, mask=mask, eviction_policy='evict_first')")


def _emit_bundle(emit, level, paths, width, local_base, part_base, active_y, direct, *, hopper=False):
    emit(level, "tl.static_assert(BU == 32 or BU == 64)" if hopper else "tl.static_assert(BU == 32)")
    emit(level, "ACTIVE_HX: tl.constexpr = COMPUTE_HX and (HAVE_RY or HAVE_RW)")
    emit(level, "USE_X: tl.constexpr = (COMPUTE_HY and HAVE_RW) or (COMPUTE_HW and HAVE_RY)")
    emit(level, "USE_RX: tl.constexpr = (COMPUTE_HY or COMPUTE_HW) and HAVE_RX")
    emit(level, f"tile = part - {local_base}")
    emit(level, "u = tile * BU + tl.arange(0, BU)")
    emit(level, f"mask = u < {width}")
    blocks = {p.target: p.body.dim1 for p in paths}
    for target, dimension in blocks.items():
        emit(level, f"col{target} = n * X_STRIDE + {target} + u * {dimension}")
        for arg, flag in (("x", "USE_X"), ("rx", "USE_RX")):
            emit(level, f"if {flag}:")
            for i in range(dimension):
                addr = f"{arg} + col{target} + {i}"
                emit(level + 1, f"{arg}{target}_{i} = tl.load({addr}, mask=mask, other=0.0, eviction_policy='evict_last')")
        emit(level, "if COMPUTE_HX:")
        for i in range(dimension):
            emit(level + 1, f"hx{target}_{i} = {_ZERO}")

    emit(level, "for s in tl.range(start, end, 1, num_stages=1):")
    inner = level + 1
    emit(inner, "e = tl.load(perm + s)")
    emit(inner, "grow = g + tl.load(dst + e) * G_STRIDE")
    for arg in ("w", "rw", "hw"):
        emit(inner, f"{arg}row = {arg} + e * W_STRIDE")
    row = "e" if direct else f"((tile.to(tl.int64) + {part_base}) * E + e)"
    emit(inner, "if COMPUTE_HY:")
    emit(inner + 1, f"hyrow = hy + {row} * Y_STRIDE")
    by_y = defaultdict(list)
    for p in paths:
        by_y[p.edge, p.body.dim2].append(p)
    shared_gathered = {offset for offset, count in Counter(p.gathered for p in paths).items() if count > 1}
    loaded_g = set()
    for (offset, dimension), group in by_y.items():
        for arg, flag in (
            ("y", "(ACTIVE_HX and HAVE_RW) or (COMPUTE_HW and HAVE_RX)"),
            ("ry", "(ACTIVE_HX or COMPUTE_HW) and HAVE_RY"),
        ):
            emit(inner, f"if {flag}:")
            for j in range(dimension):
                emit(inner + 1, f"{arg}{j} = tl.load({arg} + e * Y_STRIDE + {offset + j})")
        emit(inner, "if COMPUTE_HY:")
        for j in range(dimension):
            emit(inner + 1, f"hy{j} = {_ZERO}")
        for p in group:
            _emit_path(emit, inner, p, shared_gathered, loaded_g)
        emit(inner, "if COMPUTE_HY:")
        for j in range(dimension):
            emit(inner + 1, f"tl.store(hyrow + {offset + j}, tl.sum(hy{j}, axis=0), eviction_policy='evict_first')")

    # The reduction reads every plane for active y-columns, including planes
    # whose source block has no paths into that column.
    for offset, dimension in sorted(active_y.difference(by_y)):
        emit(inner, "if COMPUTE_HY:")
        for j in range(dimension):
            emit(inner + 1, f"tl.store(hyrow + {offset + j}, 0.0, eviction_policy='evict_first')")
    emit(level, "if COMPUTE_HX:")
    for target, dimension in blocks.items():
        for i in range(dimension):
            emit(level + 1, f"tl.store(hx + col{target} + {i}, hx{target}_{i}, mask=mask, eviction_policy='evict_first')")


def sources(plan, dtype, bu, tile_class=None):
    bundle = partial(_emit_bundle, hopper=True) if tile_class == "sm_90" else _emit_bundle
    build = partial(static_bcd._build_source, args=_ARGS, meta=_META, bundle=bundle)
    return tuple(
        Source(source.key, source.name, source.text, source.part_count, cost, source.bu)
        for source, cost in static_bcd._sources(plan, dtype, bu, "bcd2", build, tile_class)
    )


def load_kernel(source, owner):
    return codegen._load_cached(
        ("static-bcd2", source.key, codegen._interpret()), lambda: source.name, lambda: source.text, owner
    )
