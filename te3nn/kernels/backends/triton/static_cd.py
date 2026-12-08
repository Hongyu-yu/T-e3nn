"""Static edge-stationary CD kernels and their multi-term adjoints."""

import hashlib
from typing import NamedTuple, Optional

import torch

from . import codegen


class Path(NamedTuple):
    x: int
    g: int
    w: int
    body: codegen.Body
    coefficient: Optional[float]


class Source(NamedTuple):
    key: str
    name: str
    mul: int
    body: codegen.Body
    num_packs: int
    all_targets: bool
    num_parts: int
    text: str


_MAX_NONZEROS = 131072
_PACK_NONZEROS = 1536
_PACK_PATHS = 24
_JIT = '@triton.jit(do_not_specialize=["acc_dy", "acc_dw"])'
_JIT_OUTLINED = '@triton.jit(noinline=True, do_not_specialize=["acc_dy", "acc_dw"])'
_ACC_ARGS = "acc_dy: tl.int32, acc_dw: tl.int32,"


def eligible(plan):
    """Specialize weighted O(3) UVU, including SOC labels on the same angular bodies."""
    return (
        plan.supported
        and bool(plan.groups)
        and all(
            gp.mul >= 16 and plan.ir.body_keys[group.body][0] == "o3" and max(gp.body[:3]) <= 13
            for gp, group in zip(plan.groups, plan.ir.groups)
        )
        and sum(len(group.paths) * len(gp.body.nonzeros) for gp, group in zip(plan.groups, plan.ir.groups)) <= _MAX_NONZEROS
    )


def _buckets(plan):
    ir = plan.ir
    buckets = {}
    for gp, group in zip(plan.groups, ir.groups):
        targets = buckets.setdefault(gp.mul, {})
        for q in sorted(group.paths, key=lambda q: ir.paths[q].weight_offset):
            path = ir.paths[q]
            x, b, g = ir.in1[path.i_in1], ir.in2[path.i_in2], ir.out[path.i_out]
            coefficient = plan.coef[q] if gp.path_coef else None
            targets.setdefault(b.offset, []).append(Path(x.offset, g.offset, path.weight_offset, gp.body, coefficient))
    return buckets


def _packs(targets):
    """Split wide edge targets without duplicating any weight-gradient stores."""
    packed = []
    for offset, paths in sorted(targets.items()):
        start, part, cost = 0, 0, 0
        for end, path in enumerate(paths):
            step = len(path.body.nonzeros)
            wide = max(path.body[:3]) >= 9
            max_nonzeros = 768 if wide else _PACK_NONZEROS
            max_paths = 12 if wide else _PACK_PATHS
            if end > start and (cost + step > max_nonzeros or end - start >= max_paths):
                packed.append((offset, part, paths[start:end]))
                start, part, cost = end, part + 1, 0
            cost += step
        packed.append((offset, part, paths[start:]))
    return packed


def _templates(packs):
    """Compact targets with identical CG bodies, constant weights and operand reuse patterns."""
    templates = {}
    for target_index, (offset, dy_part, paths) in enumerate(packs):
        offsets = tuple(tuple(dict.fromkeys(path[i] for path in paths)) for i in range(3))
        maps = [{actual: local for local, actual in enumerate(values)} for values in offsets]
        pattern = tuple(Path(*(maps[i][p[i]] for i in range(3)), p.body, p.coefficient) for p in paths)
        templates.setdefault(pattern, []).append((target_index, ((offset,), *offsets, (dy_part,))))
    return templates


def canonical_tensor_terms(c_terms, d_terms, sample):
    """Give K<=2 CD chunks a stable two-term-per-operator pointer signature."""
    inputs = [sample] * 12
    c_mapped, d_mapped = [], []
    for terms, base, mapped in ((c_terms, 0, c_mapped), (d_terms, 6, d_mapped)):
        for index, term in enumerate(terms):
            slots = tuple(base + 3 * index + offset for offset in range(3))
            for slot, tensor in zip(slots, term):
                inputs[slot] = tensor
            mapped.append(slots)
    return tuple(inputs), (tuple(c_mapped), tuple(d_mapped))


def _emit_offsets(emit, level, members):
    blocks, offsets = zip(*members)
    for name, blocks_of_values in zip(("edge_off", "x_off", "g_off", "w_off", "dy_pack"), zip(*offsets)):
        for index, values in enumerate(zip(*blocks_of_values)):
            symbol = f"{name}{index}"
            # Triton unifies symbols across the target branches, including affine and constant offsets.
            emit(level, f"{symbol} = tl.full((), {values[0]}, tl.int64)")
            if len(set(values)) == 1:
                continue
            delta, remainder = divmod(values[1] - values[0], blocks[1] - blocks[0])
            if not remainder and all(v == values[0] + (block - blocks[0]) * delta for block, v in zip(blocks, values)):
                emit(level, f"{symbol} += (pack.to(tl.int64) - {blocks[0]}) * {delta}")
            else:
                for block, value in zip(blocks[1:], values[1:]):
                    emit(level, f"{symbol} = tl.where(pack == {block}, {value}, {symbol})")


def _load(symbol, base, offset, mask, eviction):
    return codegen._load(symbol, base, offset, mask)[:-1] + f", eviction_policy={eviction!r})"


def _address(slot, row, col, stride, multi):
    if multi:
        return f"{slot} + {row} * {slot}_s0 + ({col}) * {slot}_s1"
    return f"{slot} + {row} * {stride} + {col}"


def _emit_path_products(emit, level, path, index, left, right, loaded, products, scalar_edge, multi):
    pairs = sorted({(i, k) for i, _, k, _ in path.body.nonzeros})
    for slot, role, block, dimension, components in (
        (left, "x", path.x, path.body.dim1, sorted({i for i, _ in pairs})),
        (right, "g", path.g, path.body.dim3, sorted({k for _, k in pairs})),
    ):
        for component in components:
            symbol = f"{role}{slot}_{block}_{component}"
            if symbol not in loaded:
                node = f"{role}node" if scalar_edge else f"{role}node[:, None]"
                col = f"{role}_off{block} + ucol * {dimension} + {component}"
                base = _address(slot, node, col, f"{role.upper()}_STRIDE", multi)
                emit(level, _load(symbol, base, 0, "eumask", "evict_last"))
                loaded.add(symbol)
    for i, k in pairs:
        a = f"x{left}_{path.x}_{i}"
        b = f"g{right}_{path.g}_{k}"
        if (a, b) not in products:
            name = f"p{index}_{i}_{k}"
            emit(level, f"{name} = {a} * {b}")
            products[a, b] = name


def _emit_projection(emit, level, path, index, left, right, loaded, products, zero, dtype, scalar_edge, multi):
    _emit_path_products(emit, level, path, index, left, right, loaded, products, scalar_edge, multi)
    for j, coefficients in codegen._m_terms(path.body).items():
        factors = [(c, products[f"x{left}_{path.x}_{i}", f"g{right}_{path.g}_{k}"]) for i, k, c in coefficients]
        value = codegen._signed_factor_terms(factors, zero, dtype)
        emit(level, f"m{index}_{j} = {value}")


def _emit_path(emit, level, path, index, loaded, products, zero, dtype, terms, multi, scalar_edge):
    c_terms, d_terms = terms
    pairs = dict.fromkeys((g, x) for g, x, _ in (*c_terms, *d_terms))
    c_by_pair = {(g, x): [w for gg, xx, w in c_terms if (gg, xx) == (g, x)] for g, x in pairs}
    d_by_pair = {(g, x): [y for gg, xx, y in d_terms if (gg, xx) == (g, x)] for g, x in pairs}
    coefficient = None if path.coefficient is None else f"tl.full((), {codegen._literal(path.coefficient)}, {dtype})"
    components = tuple(codegen._m_terms(path.body))
    has_dw = bool(d_terms)
    if has_dw:
        if not multi:
            emit(level, "if COMPUTE_DW:")
        inner = level if multi else level + 1
        emit(inner, f"dw = tl.load(dwrow + w_off{path.w}, mask=eumask & (acc_dw != 0), other=0.0)")
    for i, (g, x) in enumerate(pairs):
        name = f"{index}_{i}"
        _emit_projection(emit, level, path, name, x, g, loaded, products, zero, dtype, scalar_edge, multi)
        if c_by_pair[g, x]:
            if not multi:
                emit(level, "if COMPUTE_DY:")
            inner = level if multi else level + 1
            for term, w in enumerate(c_by_pair[g, x]):
                value = f"wv{name}_{term}"
                edge = "e" if scalar_edge else "e[:, None]"
                base = _address(w, edge, f"ucol + w_off{path.w}", "W_STRIDE", multi)
                emit(inner, _load(value, base, 0, "eumask", "evict_first"))
                if coefficient is not None:
                    emit(inner, f"{value} *= {coefficient}")
                for j in components:
                    emit(inner, f"dacc{j} = tl.fma(m{name}_{j}, {value}, dacc{j})")
        if d_by_pair[g, x]:
            if not multi:
                emit(level, "if COMPUTE_DW:")
            inner = level if multi else level + 1
            for y in d_by_pair[g, x]:
                grad = codegen._fma_sum([(f"y{y}_{j}", f"m{name}_{j}") for j in components], zero)
                if coefficient is not None:
                    grad = f"({grad}) * {coefficient}"
                emit(inner, f"dw += {grad}")
    if has_dw:
        store_level = level
        if not multi:
            emit(level, "if COMPUTE_DW:")
            store_level += 1
        emit(store_level, f"tl.store(dwrow + w_off{path.w}, dw, mask=eumask, eviction_policy='evict_first')")


def _emit_target(emit, level, paths, terms, dtype, multi, scalar_edge, unified):
    c_terms, d_terms = terms
    dim = paths[0].body.dim2
    shape = "(BU,)" if scalar_edge else "(BE, BU)"
    zero = f"tl.full({shape}, 0.0, dtype={dtype})"
    dy_level = level if multi else level + 1
    dw_level = level if multi else level + 1
    if c_terms:
        if not multi:
            emit(level, "if COMPUTE_DY:")
        for j in range(dim):
            emit(dy_level, f"dacc{j} = {zero}")
    if d_terms:
        if not multi:
            emit(level, "if COMPUTE_DW:")
        components = sorted({j for p in paths for _, j, _, _ in p.body.nonzeros})
        for y in dict.fromkeys(y for _, _, y in d_terms):
            for j in components:
                address = _address(y, "e", f"edge_off0 + {j}", "Y_STRIDE", multi)
                value = codegen._load(f"y{y}_{j}", address, 0, "emask")
                emit(dw_level, value if scalar_edge else value + "[:, None]")
    loaded, products = set(), {}
    for index, path in enumerate(paths):
        _emit_path(emit, level, path, index, loaded, products, zero, dtype, terms, multi, scalar_edge)
    if c_terms:
        if not multi:
            emit(level, "if COMPUTE_DY:")
        channel_tiles = "tl.cdiv(U, BU)" if unified else "tl.num_programs(2)"
        emit(dy_level, f"dy_tile = DY_TILE_OFFSET + dy_pack0 * {channel_tiles} + u_tile")
        emit(dy_level, "dybase = dy_ptr + (dy_tile * E + e) * Y_STRIDE + edge_off0")
        axis = 0 if scalar_edge else 1
        for j in range(dim):
            emit(dy_level, f"dy_value{j} = tl.sum(dacc{j}, axis={axis})")
        emit(dy_level, "if acc_dy:")
        for j in range(dim):
            emit(dy_level + 1, f"dy_value{j} += tl.load(dybase + {j}, mask=emask, other=0.0)")
        for j in range(dim):
            emit(dy_level, f"tl.store(dybase + {j}, dy_value{j}, mask=emask, eviction_policy='evict_first')")


def _emit_geometry(emit, level=1, *, has_dw=True, multi=False, scalar_edge=False, unified=False):
    if not unified:
        emit(level, "u_tile = tl.program_id(2).to(tl.int64) if BU < U else 0")
    channels = "tl.arange(0, BU)" if scalar_edge else "tl.arange(0, BU)[None, :]"
    mask = "emask" if scalar_edge else "emask[:, None]"
    emit(level, f"ucol = u_tile * BU + {channels}")
    emit(level, f"eumask = {mask} if U % BU == 0 else {mask} & (ucol < U)")
    emit(level, "xnode = tl.load(src_ptr + e, mask=emask, other=0)")
    emit(level, "gnode = tl.load(dst_ptr + e, mask=emask, other=0)")
    if has_dw:
        if not multi:
            emit(level, "if COMPUTE_DW:")
        edge = "e" if scalar_edge else "e[:, None]"
        emit(level if multi else level + 1, f"dwrow = dw_ptr + {edge} * W_STRIDE + ucol")


def _template_predicate(members):
    blocks = [block for block, _ in members]
    if len(blocks) > 1 and blocks[-1] - blocks[0] == len(blocks) - 1:
        return f"(pack >= {blocks[0]}) & (pack <= {blocks[-1]})"
    return " | ".join(f"(pack == {block})" for block in blocks)


def _signature(emit, level):
    emit(
        level,
        "U: tl.constexpr, G_STRIDE: tl.constexpr, X_STRIDE: tl.constexpr, Y_STRIDE: tl.constexpr, W_STRIDE: tl.constexpr,",
    )
    emit(level, _ACC_ARGS)
    emit(level, "BE: tl.constexpr, BU: tl.constexpr, COMPUTE_DY: tl.constexpr, COMPUTE_DW: tl.constexpr,")
    emit(level, "DY_TILE_OFFSET: tl.constexpr,")


def _emit_edge(emit, scalar_edge):
    if scalar_edge:
        emit(1, "tl.static_assert(BE == 1)")
        emit(1, "e = tl.program_id(0).to(tl.int64)")
    else:
        emit(1, "e = tl.program_id(0).to(tl.int64) * BE + tl.arange(0, BE)")
    emit(1, "emask = e < E")


def generate(name, packs, terms=None, *, scalar_edge=False, unified=False):
    emit = codegen._Emitter()
    emit(0, f"# Generated static edge programs ({codegen.CODEGEN_VERSION}); do not edit.")
    emit(0, "import triton")
    emit(0, "import triton.language as tl")
    emit(0)
    multi = terms is not None
    if multi:
        num_inputs = 12
        inputs = tuple(f"t{i}" for i in range(num_inputs))
        terms = tuple(tuple(tuple(inputs[slot] for slot in term) for term in group) for group in terms)
    else:
        inputs = ("g_ptr", "x_ptr", "y_ptr", "w_ptr")
        terms = ((("g_ptr", "x_ptr", "w_ptr"),), (("g_ptr", "x_ptr", "y_ptr"),))
    names = ", ".join(inputs)
    strides = "".join(f"{slot}_s0, {slot}_s1, " for slot in inputs) if multi else ""
    tile = "u_tile, " if unified else ""
    dtype = f"{inputs[0]}.dtype.element_ty"
    templates = _templates(packs)
    complexity = sum(len(p.body.nonzeros) for paths in templates for p in paths)
    outlined = len(templates) > 4 or complexity > 2048 or any(max(p.body[:3]) >= 9 for paths in templates for p in paths)
    if outlined:
        for index, (paths, members) in enumerate(templates.items()):
            emit(0, _JIT_OUTLINED)
            emit(0, f"def {name}_pack{index}(")
            emit(1, f"{names}, dy_ptr, dw_ptr, src_ptr, dst_ptr, E, pack, {tile}{strides}")
            _signature(emit, 1)
            emit(0, "):")
            _emit_edge(emit, scalar_edge)
            _emit_geometry(emit, has_dw=bool(terms[1]), multi=multi, scalar_edge=scalar_edge, unified=unified)
            _emit_offsets(emit, 1, members)
            _emit_target(emit, 1, paths, terms, dtype, multi, scalar_edge, unified)
            emit(0)

    # The unified entry inlines only dispatch to outlined templates. If the
    # templates were small enough to inline, outline this entire width body.
    emit(0, _JIT_OUTLINED if unified and not outlined and len(packs) > 3 else _JIT)
    emit(0, f"def {name}(")
    tables = "" if multi else "itab_ptr, ctab_ptr, "
    coordinates = "pack, u_tile, " if unified else ""
    emit(1, f"{names}, dy_ptr, dw_ptr, src_ptr, dst_ptr, {tables}E, {coordinates}{strides}")
    _signature(emit, 1)
    emit(0, "):")
    if not outlined:
        _emit_edge(emit, scalar_edge)
        _emit_geometry(emit, has_dw=bool(terms[1]), multi=multi, scalar_edge=scalar_edge, unified=unified)
    if not unified:
        emit(1, "pack = tl.program_id(1)" if len(packs) > 1 else "pack = 0")
    for index, (paths, members) in enumerate(templates.items()):
        level = 1
        if len(templates) > 1:
            emit(level, f"{'if' if index == 0 else 'elif'} {_template_predicate(members)}:")
            level += 1
        if outlined:
            emit(
                level,
                f"{name}_pack{index}({names}, dy_ptr, dw_ptr, src_ptr, dst_ptr, E, pack, {tile}{strides}U, G_STRIDE, "
                "X_STRIDE, Y_STRIDE, W_STRIDE, acc_dy, acc_dw, BE, BU, COMPUTE_DY, COMPUTE_DW, DY_TILE_OFFSET)",
            )
        else:
            _emit_offsets(emit, level, members)
            _emit_target(emit, level, paths, terms, dtype, multi, scalar_edge, unified)
    return emit.text()


def sources(plan, terms=None):
    """Return static kernels in a deterministic channel-width order."""
    result = []
    num_targets = sum(block.size > 0 for block in plan.ir.in2)
    for mul, targets in sorted(_buckets(plan).items()):
        packs = _packs(targets)
        identity = f"{codegen.CODEGEN_VERSION}|{plan.key}|static-cd|{mul}|{terms!r}"
        key = hashlib.sha256(identity.encode("ascii")).hexdigest()
        name = f"sform_scd_{key[:16]}"
        bodies = tuple(dict.fromkeys(path.body for _, _, paths in packs for path in paths))
        largest = max(bodies, key=lambda body: (len(body.nonzeros), *body[:3]))
        body = codegen.Body(*(max(body[axis] for body in bodies) for axis in range(3)), largest.nonzeros)
        num_parts = 1 + max(part for _, part, _ in packs)
        all_targets = len(packs) == num_targets * num_parts
        text = generate(name, packs, terms, scalar_edge=max(body[:3]) >= 9)
        result.append(Source(key, name, mul, body, len(packs), all_targets, num_parts, text))
    return tuple(result)


def load_kernel(source, owner):
    return codegen._load_cached(
        ("static-cd", source.key, codegen._interpret()), lambda: source.name, lambda: source.text, owner
    )


def unified_multi_source(plan, terms, channels):
    """Bind width buckets to disjoint ranges of one CTA grid."""
    identity = f"{codegen.CODEGEN_VERSION}|{plan.key}|unified-cd|{channels}|{terms!r}"
    key = hashlib.sha256(identity.encode("ascii")).hexdigest()
    name = f"sform_scd_multi_{key[:16]}"
    sources = [(mul, _packs(targets)) for mul, targets in sorted(_buckets(plan).items())]
    inputs = tuple(f"t{i}" for i in range(12))
    strides = "".join(f"{slot}_s0, {slot}_s1, " for slot in inputs)
    names = ", ".join(inputs)
    emit = codegen._Emitter()
    for index, (_, packs) in enumerate(sources):
        text = generate(f"{name}_width{index}", packs, terms, scalar_edge=True, unified=True)
        if index:
            text = text.split("\n", 4)[4]
        emit(0, text)
    emit(0)
    emit(0, _JIT)
    emit(0, f"def {name}({names}, dy_ptr, dw_ptr, src_ptr, dst_ptr, E, {strides}")
    _signature(emit, 1)
    emit(0, "):")
    emit(1, "tile = tl.program_id(1).to(tl.int64)")
    work, partials = 0, 0
    for index, (mul, packs) in enumerate(sources):
        tiles = (mul + channels - 1) // channels
        end = work + len(packs) * tiles
        emit(1, f"{'if' if index == 0 else 'elif'} tile < {end}:")
        emit(2, f"local = tile - {work}")
        emit(
            2,
            f"{name}_width{index}({names}, dy_ptr, dw_ptr, src_ptr, dst_ptr, E, local // {tiles}, local % {tiles}, "
            f"{strides}{mul}, G_STRIDE, X_STRIDE, Y_STRIDE, W_STRIDE, acc_dy, acc_dw, "
            f"BE, BU, COMPUTE_DY, COMPUTE_DW, {partials})",
        )
        work = end
        partials += (1 + max(part for _, part, _ in packs)) * tiles
    return key, name, emit.text(), work, partials


def multi_chunk_size(plan, dtype):
    """Bound per-kernel adjoint expansion by degree and path count."""
    return 1 if dtype == torch.float64 or plan.single_term_adjoint(dtype) else 2
