"""Static lattice-then-spin node kernels for the decoupled UVU scalar form."""

from collections import defaultdict
from hashlib import sha256
from typing import NamedTuple

import torch

from . import codegen, eager, launch, static_node


_MAX_CLUSTER_TERMS = 700
_MAX_SOURCE_LINES = 1600
_RUNTIME = ("y_stride", "s_stride", "acc_out")
_OFFSETS = ("target", "gathered", "edge", "spin_edge", "weight")


class Cluster(NamedTuple):
    owners: tuple  # (target block index, target lattice component)
    paths: tuple  # (path index, target lattice component)
    width: int
    stage: int = 0


class _Path(NamedTuple):
    target: int
    gathered: int
    edge: int
    spin_edge: int
    weight: int
    gathered_dim: int
    gathered_spins: int
    edge_spins: int
    lattice: tuple
    spin: tuple
    coefficient: float


class Source(NamedTuple):
    key: str
    name: str
    text: str
    width: int
    count: int
    acc_out: bool


def _axis(slot):
    from .factorized_nosoc import OUTPUT, X

    if slot == X:
        return 0
    if slot == OUTPUT:
        return 2
    raise ValueError(f"NoSOC node slot must be 0 or 4, got {slot}")


def _spins(block):
    return 2 * block.ir.lam + 1


def _target_and_gathered(ir, q, axis):
    p = ir.paths[q]
    return (p.i_out, p.i_in1) if axis == 2 else (p.i_in1, p.i_out)


def _split_writers(plan, owners, paths, width, axis, dual, rows):
    """Bound a large incoming path list while keeping equal lattice projections adjacent."""
    ir = plan.ir
    groups = defaultdict(list)
    for q, component in paths:
        p = ir.paths[q]
        gathered = _target_and_gathered(ir, q, axis)[1]
        edge = plan.edge_offsets[p.i_in2][0] if dual else p.i_in2
        groups[gathered, edge].append((q, component))
    current, terms, stage = [], 0, 0
    for items in groups.values():
        for q, component in items:
            lattice, spin = rows[ir.paths[q].body]
            cost = len(lattice[component]) * len(_spin_columns((spin,), dual)) + sum(map(len, spin))
            if current and terms + cost > _MAX_CLUSTER_TERMS:
                yield Cluster(owners, tuple(current), width, stage)
                current, terms = [], 0
                stage += 1
            current.append((q, component))
            terms += cost
    yield Cluster(owners, tuple(current), width, stage)


def clusters(plan, slot, dual, dtype):
    """Assign each active target slice to one writer per stage."""
    axis = _axis(slot)
    return _clusters(plan, axis, dual, dtype, _factor_rows(plan, axis))


def _clusters(plan, axis, dual, dtype, rows):
    ir = plan.ir
    blocks = ir.out if axis == 2 else ir.in1
    writers = defaultdict(list)
    for q, path in enumerate(ir.paths):
        if path.weight_numel:
            writers[_target_and_gathered(ir, q, axis)[0]].append(q)

    single_writer = defaultdict(list)
    independent = []
    for target, block in enumerate(blocks):
        if not block.mul:
            continue
        for component in range(2 * block.ir.l + 1):
            owner = target, component
            paths = writers[target]
            if axis == 2 and len(paths) == 1:
                q = paths[0]
                path = ir.paths[q]
                l2 = ir.in2[path.i_in2].ir.l
                single_writer[path.i_in1, l2, block.ir.l, component].append((owner, q))
            else:
                independent.extend(
                    _split_writers(plan, (owner,), tuple((q, component) for q in paths), block.mul, axis, dual, rows)
                )

    budget = 8 if dtype == torch.float64 else 14
    if not dual:
        # The expanded edge requires a separate lattice projection per edge-spin column.
        budget -= 2
    for owners_and_paths in single_writer.values():
        mul = blocks[owners_and_paths[0][0][0]].mul
        packs, sizes = [], []
        # Place the large spin blocks first so the remaining small blocks fill
        # the gaps, even when consecutive output blocks have the same degree.
        for owner, q in sorted(owners_and_paths, key=lambda item: -_spins(blocks[item[0][0]])):
            count = _spins(blocks[owner[0]])
            index = next((i for i, size in enumerate(sizes) if size + count <= budget), len(packs))
            if index == len(packs):
                packs.append([])
                sizes.append(0)
            packs[index].append((owner, q))
            sizes[index] += count
        for pack in packs:
            independent.append(Cluster(tuple(o for o, _ in pack), tuple((q, o[1]) for o, q in pack), mul))
    return tuple(independent)


def _projection_specs(plan, cluster, axis, dual, rows):
    ir = plan.ir
    targets, gathered = (ir.out, ir.in1) if axis == 2 else (ir.in1, ir.out)
    owners = tuple((targets[t].offset + m * _spins(targets[t]), targets[t].dim, _spins(targets[t])) for t, m in cluster.owners)
    projections = []
    for q, component in cluster.paths:
        p = ir.paths[q]
        ti, gi = _target_and_gathered(ir, q, axis)
        t, g, y = targets[ti], gathered[gi], ir.in2[p.i_in2]
        lo, so = plan.edge_offsets[p.i_in2] if dual else (y.offset, 0)
        lattice, spin = rows[p.body]
        projections.append(
            _Path(
                t.offset + component * _spins(t),
                g.offset,
                lo,
                so,
                p.weight_offset,
                g.dim,
                _spins(g),
                _spins(y),
                lattice[component],
                spin,
                ir.coefficient(q),
            )
        )
    return owners, tuple(projections)


def _factor_rows(plan, axis):
    from .factorized_nosoc import _body_rows

    factors = {}
    rows = []
    for i, (lattice, spin) in enumerate(plan.factors):
        _, l, s = plan.ir.body_keys[i]
        if (0, l) not in factors:
            factors[0, l] = tuple(
                tuple((term[2 - axis], term[1], term[3]) for term in row) for row in _body_rows(lattice, axis)
            )
        if (1, s) not in factors:
            factors[1, s] = tuple(tuple((term[2 - axis], term[1], term[3]) for term in row) for row in _body_rows(spin, axis))
        rows.append((factors[0, l], factors[1, s]))
    return tuple(rows)


def _templates(plan, packed, axis, dual, rows):
    """Intern identical schedules with immediate operand offsets selected in the prologue."""
    by_geometry = defaultdict(dict)
    for cluster in packed:
        owners, paths = _projection_specs(plan, cluster, axis, dual, rows)
        columns = (tuple(t for t, _, _ in owners),)
        columns += tuple(tuple(dict.fromkeys(getattr(p, name) for p in paths)) for name in _OFFSETS[1:])
        indices = tuple({offset: i for i, offset in enumerate(col)} for col in columns)
        shapes = tuple((dim, spins) for _, dim, spins in owners)
        normalized = tuple(
            p._replace(**{name: index[getattr(p, name)] for name, index in zip(_OFFSETS, indices)}) for p in paths
        )
        by_geometry[cluster.width, cluster.stage].setdefault((shapes, normalized), []).append(columns)
    return by_geometry


def _linear(terms):
    factors = tuple(terms)
    if len(factors) == 1:
        ((coefficient, value),) = factors
        if coefficient == 1.0:
            return value
        if coefficient == -1.0:
            return f"(-{value})"
    return codegen._signed_factor_terms(factors, "0.0", "OUT.dtype.element_ty")


def _emit_offsets(emit, level, offsets, start):
    # Each operand column is a compile-time immediate. Matching path schedules
    # reuse the same loop by selecting the column once per program.
    blocks = tuple(range(start, start + len(offsets)))
    for name, columns in zip(_OFFSETS, zip(*offsets)):
        for i, values in enumerate(zip(*columns)):
            static_node._emit_offset(emit, level, f"{name}{i}", blocks, values, "tl.int64", "pack.to(tl.int64)")


def _edge_load(emit, level, cache, role, offset, component):
    key = role, offset, component
    if key not in cache:
        name = f"{role}{offset}_{component}"
        row, col = ("lattice_row", "edge") if role == "yl" else ("spin_row", "spin_edge")
        emit(level, f"{name} = tl.load({row} + {col}{offset} + {component})")
        cache[key] = name
    return cache[key]


def _spin_columns(inputs, dual):
    return sorted({(g, 0 if dual else y) for spin in inputs for row in spin for g, y, _ in row})


def _emit_projection(emit, level, prefix, path, consumers, cache, lattice, dual):
    """Contract the lattice rows for all spin components needed by the consumer paths."""
    inputs = defaultdict(list)
    for g, y, c in path.lattice:
        inputs[g].append((y, c))
    spin_cols = _spin_columns((p.spin for p in consumers), dual)
    values = {}
    for gspin, yspin in spin_cols:
        products = []
        for g, terms in inputs.items():
            if (g, gspin) not in values:
                v = f"{prefix}_v{g}_{gspin}"
                col = g * path.gathered_spins + gspin
                emit(
                    level,
                    f"{v} = tl.load(gather_base{path.gathered} + {col}, "
                    "mask=valid, other=0.0, eviction_policy='evict_last')",
                )
                values[g, gspin] = v
            packed_terms = tuple((y if dual else y * path.edge_spins + yspin, c) for y, c in terms)
            key = path.edge, packed_terms
            if key not in lattice:
                lat = f"{prefix}_lat{g}_{yspin}"
                coeffs = [(c, _edge_load(emit, level, cache, "yl", path.edge, col)) for col, c in packed_terms]
                emit(level, f"{lat} = {_linear(coeffs)}")
                lattice[key] = lat
            products.append((values[g, gspin], lattice[key]))
        name = f"{prefix}_t{gspin}_{yspin}"
        emit(level, f"{name} = {codegen._fma_sum(products, '0.0')}")


def _emit_path(emit, level, prefix, i, path, cache, spin, dual):
    weight = f"weight_value{i}"
    emit(
        level,
        f"{weight} = tl.load(weight_row + weight{path.weight}, mask=valid, other=0.0, eviction_policy='evict_first')",
    )
    if path.coefficient != 1.0:
        emit(level, f"{weight} *= tl.full((), {codegen._literal(path.coefficient)}, OUT.dtype.element_ty)")
    for target, row in enumerate(path.spin):
        if dual:
            buckets = defaultdict(list)
            for g, y, c in row:
                buckets[g].append((y, c))
            products = []
            for g, factors in buckets.items():
                key = path.spin_edge, tuple(factors)
                if key not in spin:
                    name = f"spin_value{len(spin)}"
                    expression = _linear((c, _edge_load(emit, level, cache, "ys", path.spin_edge, y)) for y, c in factors)
                    emit(level, f"{name} = {expression}")
                    spin[key] = name
                products.append((f"{prefix}_t{g}_0", spin[key]))
            terms = codegen._fma_sum(products, "0.0")
        else:
            terms = _linear((c, f"{prefix}_t{g}_{y}") for g, y, c in row)
        acc = f"acc{path.target}_{target}"
        emit(level, f"{acc} = tl.fma({weight}, {terms}, {acc})")


def _emit_cluster(emit, level, shapes, paths, v_width, w_width, out_width, dual):
    emit(level, "if U % BLOCK_U == 0:")
    emit(level + 1, "valid = tl.full((BLOCK_U,), True, tl.int1)")
    emit(level, "else:")
    emit(level + 1, "valid = u < U")
    for target, (_, spins) in enumerate(shapes):
        for spin in range(spins):
            emit(level, f"acc{target}_{spin} = tl.full((BLOCK_U,), 0.0, OUT.dtype.element_ty)")
    if paths:
        emit(level, "for j in tl.range(start, end, num_stages=STAGES):")
        emit(level + 1, "e = tl.load(PERM + j).to(tl.int64)")
        emit(level + 1, "v = tl.load(NODE + e).to(tl.int64)")
        emit(level + 1, f"gathered_row = V + v * {v_width}")
        emit(level + 1, "lattice_row = Y + e * y_stride")
        if dual:
            emit(level + 1, "spin_row = S + e * s_stride")
        emit(level + 1, f"weight_row = W + e * {w_width} + u")
        groups = defaultdict(list)
        for i, p in enumerate(paths):
            key = (p.gathered, p.edge, p.lattice, p.gathered_dim, p.gathered_spins, 0 if dual else p.edge_spins)
            groups[key].append((i, p))
        cache, lattice, spin, gathered = {}, {}, {}, set()
        for group, consumers in enumerate(groups.values()):
            prefix = f"proj{group}"
            p = consumers[0][1]
            if p.gathered not in gathered:
                emit(level + 1, f"gather_base{p.gathered} = gathered_row + gathered{p.gathered} + u * {p.gathered_dim}")
                gathered.add(p.gathered)
            _emit_projection(emit, level + 1, prefix, p, tuple(p for _, p in consumers), cache, lattice, dual)
            for i, p in consumers:
                _emit_path(emit, level + 1, prefix, i, p, cache, spin, dual)
    for target, (dim, _) in enumerate(shapes):
        emit(level, f"out{target} = OUT + n * {out_width} + target{target} + u * {dim}")
    emit(level, "if acc_out != 0:")
    for target, (_, spins) in enumerate(shapes):
        for spin in range(spins):
            emit(level + 1, f"acc{target}_{spin} += tl.load(out{target} + {spin}, mask=valid, other=0.0)")
    for target, (_, spins) in enumerate(shapes):
        for spin in range(spins):
            emit(level, f"tl.store(out{target} + {spin}, acc{target}_{spin}, mask=valid, eviction_policy='evict_first')")


def _catalog(plan, slot, dual, dtype):
    axis = _axis(slot)
    ir = plan.ir
    value_width, output_width = (ir.dim_in1, ir.dim_out) if axis == 2 else (ir.dim_out, ir.dim_in1)
    rows = _factor_rows(plan, axis)
    templates = _templates(plan, _clusters(plan, axis, dual, dtype, rows), axis, dual, rows)
    result = []
    for (width, stage), geometry in sorted(templates.items(), key=lambda item: (item[0][1], item[0][0])):
        units, total = [], 0
        for (shapes, paths), offsets in geometry.items():
            body = codegen._Emitter()
            _emit_cluster(body, 0, shapes, paths, value_width, ir.weight_numel, output_width, dual)
            if units and total + len(body.lines) > _MAX_SOURCE_LINES:
                result.append(_generate(slot, width, bool(stage), units))
                units, total = [], 0
            units.append((body.lines, offsets))
            total += len(body.lines)
        if units:
            result.append(_generate(slot, width, bool(stage), units))
    return tuple(result)


def _generate(slot, width, acc_out, units):
    emit = codegen._Emitter()
    emit(0, f"# Generated NoSOC node slot {slot}.")
    emit(0, "import triton")
    emit(0, "import triton.language as tl")
    emit(0)
    specialize = f"do_not_specialize={list(_RUNTIME)!r}, do_not_specialize_on_alignment=['Y', 'S']"
    # Isolate each owner's CSR reduction in its own compiled device function.
    # The optimizer handles small CFGs and the only dynamic dispatch is per CTA.
    start = 0
    outlined = len(units) > 1 and sum(len(lines) for lines, _ in units) > 260
    if outlined:
        for i, (lines, offsets) in enumerate(units):
            emit(0, f"@triton.jit(noinline=True, {specialize})")
            emit(0, f"def _cluster_{i}(")
            emit(1, "V, Y, S, W, OUT, NODE, PERM, n, start, end, pack,")
            emit(1, "y_stride: tl.int64, s_stride: tl.int64, acc_out: tl.int32,")
            emit(1, "BLOCK_U: tl.constexpr, STAGES: tl.constexpr,")
            emit(0, "):")
            _emit_unit(emit, 1, width, start, lines, offsets)
            emit(0)
            start += len(offsets)
    emit(0, f"@triton.jit({specialize})")
    emit(0, "def nosoc_node(")
    emit(1, "V, Y, S, W, OUT, NODE, PERM, ROWPTR, y_stride: tl.int64, s_stride: tl.int64, acc_out: tl.int32,")
    emit(1, "BLOCK_U: tl.constexpr, STAGES: tl.constexpr,")
    emit(0, "):")
    emit(1, "n = tl.program_id(0).to(tl.int64)")
    emit(1, "pack = tl.program_id(1)")
    emit(1, "start = tl.load(ROWPTR + n)")
    emit(1, "end = tl.load(ROWPTR + n + 1)")
    start = 0
    for i, (lines, offsets) in enumerate(units):
        level = 1
        if len(units) > 1:
            stop = start + len(offsets)
            condition = f"pack < {stop}"
            emit(level, f"{'if' if start == 0 else 'elif'} {condition}:")
            level += 1
        if outlined:
            emit(
                level,
                f"_cluster_{i}(V, Y, S, W, OUT, NODE, PERM, n, start, end, pack, "
                "y_stride, s_stride, acc_out, BLOCK_U, STAGES)",
            )
        else:
            _emit_unit(emit, level, width, start, lines, offsets)
        start += len(offsets)
    text = emit.text()
    key = sha256(text.encode("ascii")).hexdigest()
    name = f"nosoc_node_{slot}_{key[:16]}"
    return Source(key, name, text.replace("def nosoc_node(", f"def {name}(", 1), width, start, acc_out)


def _emit_unit(emit, level, width, start, lines, offsets):
    emit(level, f"U: tl.constexpr = {width}")
    emit(level, "u = tl.program_id(2) * BLOCK_U + tl.arange(0, BLOCK_U)")
    _emit_offsets(emit, level, offsets, start)
    for line in lines:
        emit(level, line)


def _cache(cache, key, make):
    from .factorized_nosoc import _LOCK

    result = cache.get(key)
    if result is None:
        with _LOCK, launch._eager(), torch.inference_mode(False):
            result = cache.get(key)
            if result is None:
                result = cache[key] = make()
    return result


def sources(plan, slot, dual, dtype):
    """Return the generated launch catalog for offline compilation and live resolution."""
    return _cache(plan._static_node_sources, (slot, dual, dtype), lambda: _catalog(plan, slot, dual, dtype))


def kernel(source, plan=None):
    owner = plan._kernel_keys if plan is not None else None
    return codegen._load_cached(
        ("nosoc-node", source.key, launch.interpret_mode()), lambda: source.name, lambda: source.text, owner
    )


def meta(source, dtype):
    return dict(BLOCK_U=16 if source.width <= 16 or dtype == torch.float64 else 32, STAGES=1, num_stages=1)


def _prepare(plan, slot, dual, device, dtype):
    result = []
    for source in sources(plan, slot, dual, dtype):
        jit = kernel(source, plan)
        config = meta(source, dtype)
        tail = source.count, launch._cdiv(source.width, config["BLOCK_U"])
        result.append((jit, config, tail, int(source.acc_out), eager.prepare(jit, device, config, 1)))
    return tuple(result)


def contract(plan, slot, dual, tensors, indices, num_nodes, strides, output, tracing):
    """Launch disjoint node clusters over the applicable CSR orientation."""
    x, y, spin, weight, g = tensors
    src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr = indices
    if _axis(slot) == 0:
        v, node, perm, rowptr = g, dst, src_perm, src_rowptr
    else:
        v, node, perm, rowptr = x, src, dst_perm, dst_rowptr
    prepared = _cache(
        plan._static_node_launches,
        (slot, dual, output.device, output.dtype, launch.interpret_mode()),
        lambda: _prepare(plan, slot, dual, output.device, output.dtype),
    )
    pointers = v, y, spin if dual else y, weight, output, node.contiguous(), perm.contiguous(), rowptr.contiguous()
    with launch._device_guard(output, tracing):
        runner = prepared[0][-1] if prepared else None
        state = (
            eager.launch_state(pointers, output.device, alignment_agnostic=runner.alignment_agnostic)
            if not tracing and runner is not None
            else None
        )
        for jit, config, tail, acc_out, runner in prepared:
            launch._launch(jit, (num_nodes, *tail), pointers + (*strides, acc_out), config, 1, tracing, runner, state)
    return output
