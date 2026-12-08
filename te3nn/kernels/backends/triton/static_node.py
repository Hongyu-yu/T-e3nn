"""Static path packs for the output-stationary A and B kernels."""

import hashlib
import os
from collections import Counter
from typing import NamedTuple, Optional

import torch

from . import arch, codegen


GROUP_BUDGETS = (8, 12, 16, 24, 32)
_OFFSETS = ("target", "gathered", "edge", "weight")
_MAX_NONZEROS = 65536
_MAX_DIMENSION = 13
_B_PATHS_PER_REUSE_WINDOW = 8
_B_FP32_PATHS_PER_REUSE_WINDOW = 24
_B_MAX_TARGET_COMPONENTS = 5
_KAHAN = os.getenv("TE3NN_TRITON_KAHAN") == "1"


class Path(NamedTuple):
    target: int
    gathered: int
    edge: int
    weight: int
    body: codegen.Body
    coefficient: Optional[float]
    component: Optional[int] = None


class Source(NamedTuple):
    key: str
    name: str
    num_packs: int
    text: str
    # (multiplicity, number of packs) for the compact mixed-width node grid.
    widths: tuple = ()
    cost: int = 0


def eligible(plan, cls):
    """Limit specialization to small O(3) bodies and bounded generated code per class."""
    return (
        cls.mul >= 16
        and cls.signature[0] in ("l", "l,lam")
        and all(max(slot.body[:3]) <= _MAX_DIMENSION for slot in cls.slots)
        and _static_complexity(plan, cls.groups) <= _MAX_NONZEROS
    )


def _static_complexity(plan, groups):
    return sum(len(plan.ir.groups[i].paths) * len(plan.groups[i].body.nonzeros) for i in groups)


def operator_eligible(plan, op, policy):
    """Whether one static launch can own every class of the node operator."""
    if not policy.enabled or op not in ("a", "b"):
        return False
    from .merged import DEFAULT_MAX_NONZEROS

    classes = plan.classes.get(op, ())
    # The table limit bounds a single inlined selector. Static packs keep each
    # sparse body separate. Honor a smaller, explicitly constrained policy.
    limit = _MAX_NONZEROS if policy.max_nonzeros == DEFAULT_MAX_NONZEROS else policy.max_nonzeros
    return (
        bool(classes)
        and all(cls.nonzeros <= limit and eligible(plan, cls) for cls in classes)
        and _static_complexity(plan, (index for cls in classes for index in cls.groups)) <= _MAX_NONZEROS
    )


def envelope(plan, op):
    """Body dimensions and maximum body size for assigning a unified tuning unit."""
    bodies = [slot.body for cls in plan.classes[op] for slot in cls.slots]
    largest = max(bodies, key=lambda b: (len(b.nonzeros), b.dim1 * b.dim2 * b.dim3))
    return codegen.Body(
        max(b.dim1 for b in bodies), max(b.dim2 for b in bodies), max(b.dim3 for b in bodies), largest.nonzeros
    )


def operator_tiles(plan, op, dtype, config, device=None, *, factored=False):
    """Resolve edge/channel geometry and accumulation for a unified node launch."""
    from . import launch

    widths = {cls.mul for cls in plan.classes[op]}
    channels = max(widths)
    body = envelope(plan, op)
    angular = max(body[:3])
    tile_class = config.arch or arch.device_tile_class(device)
    # Uniform FP32 high-angular operators amortize CSR traversal across more channels.
    uniform_high = op == "a" and dtype == torch.float32 and angular in (9, 11) and len(widths) == 1
    high = angular >= 9
    wide_fp64_a = op == "a" and dtype == torch.float64 and channels >= 128 and len(widths) == 1
    if uniform_high:
        if tile_class != "sm_90":
            bu = min(128, max(64, launch._next_pow2(channels)))
            return 1, bu, bu // 32, True, False
        be, bu, warps = (1, 32, 1) if (angular == 11 and channels == 96) else (1, 64, 2)
    elif high or len(widths) > 1 or channels not in (16, 32, 64, 128) and not wide_fp64_a:
        bu = 32 if high or channels < 128 or channels % 64 or any(width % 64 for width in widths) else 64
        be, warps = 1, max(1, bu // 32)
    elif wide_fp64_a:
        # Tile by node-feature degree: edge and output blocks can have higher degree.
        be, bu, warps = (1, 64, 1 if body.dim1 <= 5 else 2) if tile_class == "sm_90" else (1, 128, 4)
    elif channels == 16 and dtype == torch.float32 and tile_class in arch.STATIC_NODE_TILES:
        be, bu, warps = arch.STATIC_NODE_TILES[tile_class][op]
    elif channels in (32, 64, 128) and (op == "b" or dtype == torch.float32) and tile_class in arch.STATIC_NODE_TILES:
        # A scalar edge shares each CG contraction across a full set of channel warps.
        be, bu, warps = 1, channels, channels // 32
    else:
        bu = min(32, launch._next_pow2(channels))
        be = 2 if op == "a" else 1
        warps = max(1, launch._cdiv(be * bu, 32))
    if factored and tile_class == "sm_90" and dtype == torch.float64:
        warps = max(1, (config.block_channels or bu) // 32)
    if config.tuned:
        key = launch.unit_key(op, dtype, body, channels)
        be, bu, warps = launch._tuned_tiles(config.tuned).get(key, (be, bu, warps))
    be, bu, warps = config.block_edges or be, config.block_channels or bu, config.num_warps or warps
    if high and not uniform_high and tile_class != "sm_90":
        be, bu, warps = 1, min(bu, 32), 1
    return be, bu, warps, be == 1, _KAHAN and op == "b" and dtype == torch.float32


def product_rule_tiles(plan, dtype, config, device=None):
    """Keep the edge projection scalar for the factored double adjoint."""
    _, bu, warps, _, _ = operator_tiles(plan, "a", dtype, config, device, factored=True)
    return 1, bu, min(warps, max(1, bu // 32)), True, False


def path_packs(plan, op, cls, budget):
    return _path_packs(plan, op, cls.groups, budget)


def _path_packs(plan, op, groups, budget):
    """Pack complete target blocks by decreasing dimension, preferring resident input operands among fitting packs."""
    ir = plan.ir
    targets = {}
    for index in groups:
        gp = plan.groups[index]
        for q in ir.groups[index].paths:
            path = ir.paths[q]
            a, b, o = ir.in1[path.i_in1], ir.in2[path.i_in2], ir.out[path.i_out]
            target, gathered = (o, a) if op == "a" else (a, o)
            coefficient = plan.coef[q] if gp.path_coef else None
            targets.setdefault((target.offset, target.dim), []).append(
                Path(target.offset, gathered.offset, b.offset, path.weight_offset, gp.body, coefficient)
            )
    packs, sizes, operands = [], [], []
    for (_, dimension), paths in sorted(targets.items(), key=lambda item: (-item[0][1], item[0][0])):
        inputs = {(0, p.gathered) for p in paths} | {(1, p.edge) for p in paths}
        fitting = [index for index, size in enumerate(sizes) if size + dimension <= budget]
        if fitting:
            index = max(fitting, key=lambda candidate: len(operands[candidate] & inputs))
            packs[index].extend(paths)
            sizes[index] += dimension
            operands[index].update(inputs)
        else:
            packs.append(paths)
            sizes.append(dimension)
            operands.append(inputs)
    return tuple(tuple(sorted(pack, key=lambda path: path.weight)) for pack in packs)


def _linear_terms(terms, name):
    """Factor coefficients with exactly equal magnitudes in the source CG body."""
    return codegen._signed_factor_terms(((c, name(j)) for j, c in terms), "0.0", "v_ptr.dtype.element_ty")


def _emit_gather(emit, level, operand, offset, dimension, components, first, scalar, strided):
    if not components:
        return
    prefix = f"v{operand}_{offset}"
    packed = not scalar and not strided and dimension in (3, 5, 7)
    if packed:
        emit(level, "if COALESCED:")
        if first:
            padded = 1 << (dimension - 1).bit_length()
            emit(level + 1, f"{prefix}_columns = tl.arange(0, BU * {padded})")
            emit(level + 1, f"{prefix}_index = channel_tile * BU * {dimension} + {prefix}_columns")
            emit(
                level + 1,
                f"{prefix}_valid = ({prefix}_index < width * {dimension}) & ({prefix}_columns < BU * {dimension})",
            )
            emit(
                level + 1,
                f"{prefix}_packed = tl.load(vnode{operand} + gathered{offset} + {prefix}_index[None, :], "
                f"mask=emask[:, None] & {prefix}_valid[None, :], other=0.0, eviction_policy='evict_last')",
            )
        for i in components:
            emit(level + 1, f"idx = tl.broadcast_to((tl.arange(0, BU) * {dimension} + {i})[None, :], (BE, BU))")
            emit(level + 1, f"{prefix}_{i} = tl.gather({prefix}_packed, idx, axis=1)")
        emit(level, "else:")
    for i in components:
        column = f"ucol * {dimension} + gathered{offset} + {i}"
        if strided:
            column = f"({column}) * V{operand}_1"
        emit(
            level + int(packed),
            f"{prefix}_{i} = tl.load(vnode{operand} + {column}, mask=eumask, other=0.0, eviction_policy='evict_last')",
        )


def _emit_pack(emit, level, paths, op, scalar, reuse_window, terms, strided, factored):
    shape = {p.target: p.body.dim3 if op == "a" else p.body.dim1 for p in paths}
    # The wide FP64 B schedule assigns a separate program to each target component.
    components = {p.target: range(shape[p.target]) if p.component is None else (p.component,) for p in paths}
    zero = "tl.full((BU,), 0.0, dtype=v_ptr.dtype.element_ty)"
    tile_zero = "tl.full((BE, BU), 0.0, dtype=v_ptr.dtype.element_ty)"
    if scalar:
        emit(level, "tl.static_assert(BE == 1)")
    for t, indices in components.items():
        for i in indices:
            # Tiled A reduces its lanes once across the complete CSR row.
            if op == "a" and not scalar:
                emit(level, f"tile{t}_{i} = {tile_zero}")
            else:
                emit(level, f"acc{t}_{i} = {zero}")
            if op == "b":
                emit(level, "if COMPENSATED:")
                emit(level + 1, f"error{t}_{i} = {zero}")
    emit(level, "for s in tl.range(row_start, row_end, BE, num_stages=STAGES):")
    level += 1
    if scalar:
        emit(level, "e = tl.load(perm_ptr + s)")
        emit(level, "node = tl.load(node_ptr + e)")
        emit(level, "eumask = umask")
        emit(level, "ucol = u")
        node_offset, edge_offset = "node", "e"
    else:
        emit(level, "kk = s + lanes")
        emit(level, "emask = kk < row_end")
        emit(level, "e = tl.load(perm_ptr + kk, mask=emask, other=0)")
        emit(level, "node = tl.load(node_ptr + e, mask=emask, other=0)")
        emit(level, "eumask = emask[:, None] & umask[None, :]")
        emit(level, "ucol = u[None, :]")
        node_offset, edge_offset = "node[:, None]", "e[:, None]"
    for operand, aliases in zip(("v", "y", "w"), zip(*terms)):
        for alias in dict.fromkeys(aliases):
            pointer = f"{operand}_ptr" if alias == 0 else f"{operand}_ptr{alias}"
            row_stride = f"{operand.upper()}{alias}_0" if strided else f"{operand.upper()}_STRIDE"
            if operand == "v":
                emit(level, f"vnode{alias} = {pointer} + {node_offset} * {row_stride}")
            elif operand == "y":
                emit(level, f"yrow{alias} = {pointer} + e * {row_stride}")
            else:
                uoffset = f"ucol * W{alias}_1" if strided else "ucol"
                emit(level, f"wrow{alias} = {pointer} + {edge_offset} * {row_stride} + {uoffset}")
    if op == "b":
        for t, indices in components.items():
            for i in indices:
                emit(level, f"tile{t}_{i} = {zero if scalar else tile_zero}")
    # A vector-edge A tile spans the CSR row before reduction. B reduces each chunk in-loop to preserve its
    # per-chunk compensated accumulation order.
    if factored:
        _emit_factored_paths(emit, level, paths, terms)
    else:
        _emit_paths(emit, level, paths, op, scalar, reuse_window, terms, strided)

    if op == "b":
        for t, indices in components.items():
            for i in indices:
                name = f"{t}_{i}"
                term = f"tile{name}" if scalar else f"tl.sum(tile{name}, axis=0)"
                emit(level, "if COMPENSATED:")
                emit(level + 1, f"adjusted = {term} - error{name}")
                emit(level + 1, f"updated = acc{name} + adjusted")
                emit(level + 1, f"error{name} = (updated - acc{name}) - adjusted")
                emit(level + 1, f"acc{name} = updated")
                emit(level, "else:")
                emit(level + 1, f"acc{name} += {term}")
    level -= 1
    if op == "a" and not scalar:
        for t, indices in components.items():
            for i in indices:
                name = f"{t}_{i}"
                emit(level, f"acc{name} = tl.sum(tile{name}, axis=0)")
    for t, d in shape.items():
        emit(level, f"obase{t} = out_ptr + n * OUT_STRIDE + target{t} + u * {d}")
    # Keep the old output out of the CSR reduction so accumulation flags
    # share the same edge loop and singletons retain their arithmetic order.
    if not factored:
        emit(level, "if acc_out != 0:")
        for t, indices in components.items():
            for i in indices:
                emit(level + 1, f"acc{t}_{i} += tl.load(obase{t} + {i}, mask=umask, other=0.0)")
    for t, indices in components.items():
        for i in indices:
            emit(level, f"tl.store(obase{t} + {i}, acc{t}_{i}, mask=umask, eviction_policy='evict_first')")


def _emit_paths(emit, level, paths, op, scalar, reuse_window, terms, strided):
    body_keys = {body: index for index, body in enumerate(dict.fromkeys(p.body for p in paths))}
    t_uses = Counter((p.edge, p.body) for p in paths)
    v_done, v_blocks, y_done, t_done = set(), set(), set(), set()
    for index, p in enumerate(paths):
        if reuse_window and index and index % reuse_window == 0:
            # Bound the lifetimes of gathered vectors and projected edge features.
            v_done.clear()
            v_blocks.clear()
            t_done.clear()
        dimension = p.body.dim1 if op == "a" else p.body.dim3
        t_terms = codegen._t_terms(p.body)
        if p.component is not None:
            t_terms = {pair: coeffs for pair, coeffs in t_terms.items() if pair[0] == p.component}
        v_components = {i for i, _ in t_terms} if op == "a" else {k for _, k in t_terms}
        use_t = len(terms) > 1 or t_uses[p.edge, p.body] > 1 or len(t_terms) < len(p.body.nonzeros)
        for v, y, w in dict.fromkeys(terms):
            new = sorted(i for i in v_components if (v, p.gathered, i) not in v_done)
            _emit_gather(emit, level, v, p.gathered, dimension, new, (v, p.gathered) not in v_blocks, scalar, strided)
            v_done.update((v, p.gathered, i) for i in new)
            if new:
                v_blocks.add((v, p.gathered))
            ys = sorted({j for coeffs in t_terms.values() for j, _ in coeffs if (y, p.edge, j) not in y_done})
            for j in ys:
                column = f"edge{p.edge} + {j}"
                if strided:
                    column = f"({column}) * Y{y}_1"
                base = f"yrow{y} + {column}"
                value = f"tl.load({base})" if scalar else f"tl.load({base}, mask=emask, other=0.0)[:, None]"
                emit(level, f"y{y}_{p.edge}_{j} = {value}")
            y_done.update((y, p.edge, j) for j in ys)
            t_key = (y, p.edge, p.body, p.component)
            prefix = f"t{y}_{p.edge}_{body_keys[p.body]}"
            if use_t and t_key not in t_done:
                for (i, k), coeffs in t_terms.items():
                    expression = _linear_terms(coeffs, lambda j: f"y{y}_{p.edge}_{j}")
                    emit(level, f"{prefix}_{i}_{k} = {expression}")
                t_done.add(t_key)
        for w in dict.fromkeys(term[2] for term in terms):
            name = f"w{w}_{p.weight}"
            offset = f"weight{p.weight} * W{w}_1" if strided else f"weight{p.weight}"
            emit(
                level,
                f"{name} = tl.load(wrow{w} + {offset}, mask=eumask, other=0.0, eviction_policy='evict_first')",
            )
            if p.coefficient is not None:
                literal = codegen._literal(p.coefficient)
                emit(level, f"{name} *= tl.full((), {literal}, v_ptr.dtype.element_ty)")
        for v, y, w in terms:
            prefix = f"t{y}_{p.edge}_{body_keys[p.body]}"
            terms_by_target = {}
            for (i, k), coeffs in t_terms.items():
                gathered, result = (i, k) if op == "a" else (k, i)
                node_value = f"v{v}_{p.gathered}_{gathered}"
                if use_t:
                    term = f"{node_value} * {prefix}_{i}_{k}"
                else:
                    ((j, c),) = coeffs
                    literal = codegen._literal(c)
                    term = f"{node_value} * (tl.full((), {literal}, v_ptr.dtype.element_ty) * y{y}_{p.edge}_{j})"
                terms_by_target.setdefault(result, []).append(term)
            for i, products in terms_by_target.items():
                name, value = f"{p.target}_{i}", f"w{w}_{p.weight} * ({' + '.join(products)})"
                emit(level, f"{'acc' if scalar and op == 'a' else 'tile'}{name} += {value}")


def _emit_factored_paths(emit, level, paths, terms):
    """Share each scalar CG projection and apply the product rule before the vector contraction."""
    have_rx = (1, 0, 0) in terms
    have_ry = (0, 1, 0) in terms
    have_rw = (0, 0, 1) in terms
    gathered = ((0,) if have_ry or have_rw else ()) + ((1,) if have_rx else ())
    edges = ((0,) if have_rx or have_rw else ()) + ((1,) if have_ry else ())
    weights = ((0,) if have_rx or have_ry else ()) + ((1,) if have_rw else ())
    body_keys = {body: index for index, body in enumerate(dict.fromkeys(p.body for p in paths))}
    v_done, y_done, t_done = set(), set(), set()
    for p in paths:
        t_terms = codegen._t_terms(p.body)
        components = sorted({i for i, _ in t_terms})
        for alias in gathered:
            new = [i for i in components if (alias, p.gathered, i) not in v_done]
            _emit_gather(emit, level, alias, p.gathered, p.body.dim1, new, False, True, False)
            v_done.update((alias, p.gathered, i) for i in new)
        for alias in edges:
            t_key = (alias, p.edge, p.body)
            if t_key not in t_done:
                js = sorted({j for coeffs in t_terms.values() for j, _ in coeffs})
                for j in js:
                    y_key = (alias, p.edge, j)
                    if y_key not in y_done:
                        emit(level, f"y{alias}_{p.edge}_{j} = tl.load(yrow{alias} + edge{p.edge} + {j})")
                        y_done.add(y_key)
                prefix = f"t{alias}_{p.edge}_{body_keys[p.body]}"
                for (i, k), coeffs in t_terms.items():
                    value = _linear_terms(coeffs, lambda j: f"y{alias}_{p.edge}_{j}")
                    emit(level, f"{prefix}_{i}_{k} = {value}")
                t_done.add(t_key)
        for alias in weights:
            emit(
                level,
                f"w{alias} = tl.load(wrow{alias} + weight{p.weight}, mask=eumask, other=0.0, "
                "eviction_policy='evict_first')",
            )
        for i in components:
            x, rx = f"v0_{p.gathered}_{i}", f"v1_{p.gathered}_{i}"
            if have_rw:
                emit(level, f"xd{i} = {x} * w1")
                if have_rx:
                    emit(level, f"xd{i} = tl.fma({rx}, w0, xd{i})")
            elif have_rx:
                emit(level, f"xd{i} = {rx} * w0")
            if have_ry:
                emit(level, f"xw{i} = {x} * w0")
        for i, k in t_terms:
            acc = f"acc{p.target}_{k}"
            prefix = f"_{p.edge}_{body_keys[p.body]}_{i}_{k}"
            if have_rx or have_rw:
                emit(level, f"{acc} = tl.fma(xd{i}, t0{prefix}, {acc})")
            if have_ry:
                emit(level, f"{acc} = tl.fma(xw{i}, t1{prefix}, {acc})")


def _templates(packs):
    """Intern identical schedules by their operand reuse pattern as well as their CG bodies.

    Shared operands retain the same reference in the template. Matching packs can then use one copy of the edge
    loop, with immediate offsets selected once in its prologue. This keeps JIT cost bounded for SOC output blocks
    compatible with the same few CG bodies.
    """
    templates = {}
    for index, pack in enumerate(packs):
        columns = [tuple(dict.fromkeys(getattr(path, name) for path in pack)) for name in _OFFSETS]
        positions = [{value: index for index, value in enumerate(column)} for column in columns]
        normalized = tuple(
            Path(
                *(values[getattr(path, name)] for name, values in zip(_OFFSETS, positions)),
                path.body,
                path.coefficient,
                path.component,
            )
            for path in pack
        )
        templates.setdefault(normalized, []).append((index, columns))
    return templates


def _emit_offsets(emit, level, members, relative=False):
    blocks, offsets = zip(*members)
    shifts = {}
    for name, array in zip(_OFFSETS, zip(*offsets)):
        for index, values in enumerate(zip(*array)):
            symbol = f"{name}{index}"
            if relative and len(set(values)) > 1 and 0 <= min(values) <= max(values) < 2**31:
                # Many SOC paths have fixed offsets relative to the same pack shift.
                # Share the selected shift so those offsets can fold into addresses.
                shift = tuple(value - values[0] for value in values)
                if shift not in shifts:
                    shifts[shift] = f"offset_shift{len(shifts)}"
                    _emit_offset(emit, level, shifts[shift], blocks, shift, "tl.int32", "pack")
                emit(level, f"{symbol} = {shifts[shift]} + {values[0]}")
            else:
                _emit_offset(emit, level, symbol, blocks, values, "tl.int64", "pack.to(tl.int64)")


def _emit_offset(emit, level, symbol, blocks, values, dtype, pack):
    emit(level, f"{symbol} = tl.full((), {values[0]}, {dtype})")
    if len(set(values)) == 1:
        return
    delta, remainder = divmod(values[1] - values[0], blocks[1] - blocks[0])
    if not remainder and all(v == values[0] + (block - blocks[0]) * delta for block, v in zip(blocks, values)):
        emit(level, f"{symbol} += ({pack} - {blocks[0]}) * {delta}")
    else:
        for block, value in zip(blocks[1:], values[1:]):
            emit(level, f"{symbol} = tl.where(pack == {block}, {value}, {symbol})")


def _argument_names(terms):
    names = ["v_ptr", "y_ptr", "w_ptr"]
    for operand, aliases in zip(("v", "y", "w"), zip(*terms)):
        names.extend(f"{operand}_ptr{alias}" for alias in range(1, max(aliases) + 1))
    return ", ".join(names)


def _stride_arguments(terms, enabled=False):
    if len(terms) == 1 and not enabled:
        return ""
    return "".join(
        f"{operand}{alias}_0, {operand}{alias}_1, "
        for operand, aliases in zip(("V", "Y", "W"), zip(*terms))
        for alias in range(max(aliases) + 1)
    )


def generate(
    op,
    packs,
    name,
    *,
    scalar_edge=False,
    reuse_window=None,
    outlined=False,
    widths=(),
    terms=((0, 0, 0),),
    strided=False,
    relative_offsets=False,
    factored=False,
    swizzled=False,
):
    """Generate one launch over all static packs of a class or a whole node operator."""
    emit = codegen._Emitter()
    emit(0, f"# Generated static path packs ({codegen.CODEGEN_VERSION}); do not edit.")
    emit(0, "import triton")
    emit(0, "import triton.language as tl")
    emit(0)
    templates = _templates(packs)
    operands = _argument_names(terms)
    strides = "" if factored else _stride_arguments(terms, strided)
    if outlined:
        # Triton's layout and LLVM passes work on each static schedule independently. One device call per CTA
        # keeps the full schedule out of the entry kernel's control flow, while preserving a single host launch.
        for index, (paths, members) in enumerate(templates.items()):
            pack_name = f"{name}_pack_{index}"
            emit(0, '@triton.jit(noinline=True, do_not_specialize=["acc_out"])')
            emit(0, f"def {pack_name}(")
            emit(1, f"{operands}, out_ptr, node_ptr, perm_ptr, n, row_start, row_end, pack, channel_tile, width,")
            emit(1, f"{strides}V_STRIDE: tl.constexpr, Y_STRIDE: tl.constexpr, W_STRIDE: tl.constexpr,")
            emit(1, "OUT_STRIDE: tl.constexpr, BE: tl.constexpr, BU: tl.constexpr, STAGES: tl.constexpr,")
            emit(1, "COALESCED: tl.constexpr, COMPENSATED: tl.constexpr, acc_out: tl.int32,")
            emit(0, "):")
            _emit_geometry(emit, scalar_edge)
            _emit_offsets(emit, 1, members, relative_offsets)
            _emit_pack(emit, 1, paths, op, scalar_edge, reuse_window, terms, strided, factored)
            emit(0)

    emit(0, '@triton.jit(do_not_specialize=["acc_out"])')
    emit(0, f"def {name}(")
    emit(1, f"{operands}, out_ptr, node_ptr, perm_ptr, rowptr_ptr, itab_ptr, ctab_ptr,")
    emit(1, f"{strides}SEC: tl.constexpr, NT: tl.constexpr, U: tl.constexpr, V_STRIDE: tl.constexpr,")
    emit(1, "Y_STRIDE: tl.constexpr, W_STRIDE: tl.constexpr, OUT_STRIDE: tl.constexpr, acc_out: tl.int32,")
    emit(1, "BE: tl.constexpr, BU: tl.constexpr, STAGES: tl.constexpr, ORDERED: tl.constexpr = False,")
    emit(
        1,
        "COALESCED: tl.constexpr = False, SCALAR_EDGE: tl.constexpr = False, " "COMPENSATED: tl.constexpr = False,",
    )
    if swizzled:
        emit(1, "NODE_MAJOR: tl.constexpr = False,")
    emit(0, "):")
    if swizzled:
        codegen._node_ids(emit, 1 if len(widths) == 1 and len(packs) == 1 else 2)
    else:
        emit(1, "n = tl.program_id(0).to(tl.int64)")
    emit(1, "if ORDERED:")
    node_count = "nodes" if swizzled else "tl.num_programs(0)"
    emit(2, f"n = tl.load(rowptr_ptr + {node_count} + 1 + n)")
    emit(1, f"tl.static_assert(SCALAR_EDGE == {scalar_edge})")
    emit(1, "row_start = tl.load(rowptr_ptr + n)")
    emit(1, "row_end = tl.load(rowptr_ptr + n + 1)")
    if len(widths) > 1:
        # Flatten (pack, channel tile) through equal-multiplicity prefixes. No
        # launch wastes CTAs on small targets or repeats a CSR row reduction.
        if not swizzled:
            emit(1, "task = tl.program_id(1)")
        emit(1, "pack = tl.full((), 0, tl.int32)")
        emit(1, "channel_tile = tl.full((), 0, tl.int32)")
        emit(1, "width = tl.full((), 0, tl.int32)")
        emit(1, "start = tl.full((), 0, tl.int32)")
        pack_start = 0
        for group, (mul, count) in enumerate(widths):
            tiles = f"tiles{group}"
            emit(1, f"{tiles}: tl.constexpr = ({mul} + BU - 1) // BU")
            emit(1, f"fits = (task >= start) & (task < start + {count} * {tiles})")
            emit(1, f"pack = tl.where(fits, {pack_start} + (task - start) // {tiles}, pack)")
            emit(1, f"channel_tile = tl.where(fits, (task - start) % {tiles}, channel_tile)")
            emit(1, f"width = tl.where(fits, {mul}, width)")
            emit(1, f"start += {count} * {tiles}")
            pack_start += count
    elif len(packs) > 1:
        emit(1, "pack = tl.program_id(1)")
        emit(1, "channel_tile = task" if swizzled else "channel_tile = tl.program_id(2)")
        emit(1, "width = U")
    else:
        emit(1, "pack = 0")
        emit(1, "channel_tile = task" if swizzled else "channel_tile = tl.program_id(2)")
        emit(1, "width = U")
    if not outlined:
        _emit_geometry(emit, scalar_edge)
    for index, (paths, members) in enumerate(templates.items()):
        level = 1
        if len(templates) > 1:
            blocks = [block for block, _ in members]
            if len(blocks) > 1 and blocks[-1] - blocks[0] == len(blocks) - 1:
                predicate = f"(pack >= {blocks[0]}) & (pack <= {blocks[-1]})"
            else:
                predicate = " | ".join(f"(pack == {block})" for block in blocks)
            emit(level, f"{'if' if index == 0 else 'elif'} {predicate}:")
            level += 1
        if outlined:
            emit(
                level,
                f"{name}_pack_{index}({operands}, out_ptr, node_ptr, perm_ptr, n, row_start, row_end, pack, "
                f"channel_tile, width, {strides}"
                "V_STRIDE, Y_STRIDE, W_STRIDE, OUT_STRIDE, BE, BU, STAGES, COALESCED, COMPENSATED, acc_out)",
            )
        else:
            _emit_offsets(emit, level, members, relative_offsets)
            _emit_pack(emit, level, paths, op, scalar_edge, reuse_window, terms, strided, factored)
    return emit.text()


def _emit_geometry(emit, scalar):
    emit(1, "u = channel_tile * BU + tl.arange(0, BU)")
    emit(1, "umask = u < width")
    if not scalar:
        emit(1, "lanes = tl.arange(0, BE)")


def source(plan, op, cls, budget, *, scalar_edge=False) -> Source:
    packs = path_packs(plan, op, cls, budget)
    identity = f"{codegen.CODEGEN_VERSION}|{plan.key}|{op}|{cls.groups}|{budget}|{scalar_edge}"
    key = hashlib.sha256(identity.encode("ascii")).hexdigest()
    name = f"sform_m{op}_{key[:16]}"
    outlined = max(max(slot.body[:3]) for slot in cls.slots) >= 9 or len(_templates(packs)) > 4
    return Source(key, name, len(packs), generate(op, packs, name, scalar_edge=scalar_edge, outlined=outlined))


def operator_pack_budget(op, budget):
    """Limit B's working set when one input block receives many path contributions."""
    return min(budget, _B_MAX_TARGET_COMPONENTS) if op == "b" else budget


def operator_reuse_window(plan, op, dtype):
    if op != "b":
        return None
    if dtype == torch.float32 and plan.ir_nz <= 1000:
        return _B_FP32_PATHS_PER_REUSE_WINDOW
    return _B_PATHS_PER_REUSE_WINDOW


def operator_source(
    plan,
    op,
    budget,
    *,
    scalar_edge=False,
    componentwise=False,
    dtype=None,
    terms=((0, 0, 0),),
    strided=False,
    factored=False,
    swizzled=False,
) -> Source:
    """One kernel owns every input or output block across the node operator."""
    groups = tuple(index for cls in plan.classes[op] for index in cls.groups)
    # B already has few target blocks. Isolate wide targets to cut its gathered-vector working set and bound
    # the longest compile unit. If a target alone exceeds the budget, it still owns its complete reduction.
    pack_budget = operator_pack_budget(op, budget)
    by_width = {}
    for cls in plan.classes[op]:
        by_width.setdefault(cls.mul, []).extend(cls.groups)
    packs, widths = [], []
    for mul, indices in sorted(by_width.items()):
        group_packs = _path_packs(plan, op, indices, pack_budget)
        if factored:
            # Include per-path normalization in the scalar CG projection.
            group_packs = tuple(
                tuple(
                    p if p.coefficient is None else p._replace(body=p.body.scaled(p.coefficient), coefficient=None)
                    for p in pack
                )
                for pack in group_packs
            )
        elif componentwise:
            group_packs = tuple(
                tuple(path._replace(component=i) for path in pack if path.target == target)
                for pack in group_packs
                for target in dict.fromkeys(path.target for path in pack)
                for i in range(next(path.body.dim1 for path in pack if path.target == target))
            )
        packs.extend(group_packs)
        widths.append((mul, len(group_packs)))
    packs, widths = tuple(packs), tuple(widths)
    reuse_window = operator_reuse_window(plan, op, dtype)
    complexity = _static_complexity(plan, groups) * len(terms)
    outlined = max(envelope(plan, op)[:3]) >= 9 or len(_templates(packs)) > 4 or complexity > 2048
    identity = (
        f"{codegen.CODEGEN_VERSION}|{plan.key}|operator|{op}|{pack_budget}|{int(scalar_edge)}"
        f"|{reuse_window}|{outlined}|{componentwise}|{terms}|{strided}"
    )
    relative_offsets = (
        op == "b" and dtype == torch.float64 and componentwise and tuple(by_width) == (16,) and plan.ir_nz > 4000
    )
    if swizzled:
        identity += "|node-last"
    if relative_offsets:
        identity += "|relative-offsets/1"
    if factored:
        identity += "|product-rule/2"
    key = hashlib.sha256(identity.encode("ascii")).hexdigest()
    name = f"sform_{'a3' if factored else 'm' + op}_{key[:16]}"
    text = generate(
        op,
        packs,
        name,
        scalar_edge=scalar_edge,
        reuse_window=reuse_window,
        outlined=outlined,
        widths=widths,
        terms=terms,
        strided=strided,
        relative_offsets=relative_offsets,
        factored=factored,
        swizzled=swizzled,
    )
    return Source(key, name, len(packs), text, widths)


def operator_sources(
    plan,
    op,
    budget,
    *,
    scalar_edge=False,
    componentwise=False,
    dtype=None,
    terms=((0, 0, 0),),
    strided=False,
    factored=False,
    swizzled=False,
    split=False,
):
    """Generate one kernel for the whole node operator or one standalone kernel per pack."""
    if not split:
        return (
            operator_source(
                plan,
                op,
                budget,
                scalar_edge=scalar_edge,
                componentwise=componentwise,
                dtype=dtype,
                terms=terms,
                strided=strided,
                factored=factored,
                swizzled=swizzled,
            ),
        )
    pack_budget = operator_pack_budget(op, budget)
    by_width = {}
    for cls in plan.classes[op]:
        by_width.setdefault(cls.mul, []).extend(cls.groups)
    if len(by_width) != 1:
        return (
            operator_source(
                plan,
                op,
                budget,
                scalar_edge=scalar_edge,
                componentwise=componentwise,
                dtype=dtype,
                terms=terms,
                strided=strided,
                factored=factored,
                swizzled=swizzled if len(by_width) > 1 else False,
            ),
        )
    ((mul, indices),) = by_width.items()
    packs = _path_packs(plan, op, indices, pack_budget)
    if factored:
        packs = tuple(
            tuple(
                p if p.coefficient is None else p._replace(body=p.body.scaled(p.coefficient), coefficient=None) for p in pack
            )
            for pack in packs
        )
    elif componentwise:
        packs = tuple(
            tuple(path._replace(component=i) for path in pack if path.target == target)
            for pack in packs
            for target in dict.fromkeys(path.target for path in pack)
            for i in range(next(path.body.dim1 for path in pack if path.target == target))
        )
    if len(packs) <= 1:
        return (
            operator_source(
                plan,
                op,
                budget,
                scalar_edge=scalar_edge,
                componentwise=componentwise,
                dtype=dtype,
                terms=terms,
                strided=strided,
                factored=factored,
                swizzled=False,
            ),
        )
    reuse_window = operator_reuse_window(plan, op, dtype)
    relative_offsets = (
        op == "b" and dtype == torch.float64 and componentwise and tuple(by_width) == (16,) and plan.ir_nz > 4000
    )
    identity = (
        f"{codegen.CODEGEN_VERSION}|{plan.key}|operator|{op}|{pack_budget}|{int(scalar_edge)}"
        f"|{reuse_window}|0|{componentwise}|{terms}|{strided}|split"
    )
    if swizzled:
        identity += "|node-last-2d"
    if relative_offsets:
        identity += "|relative-offsets/1"
    if factored:
        identity += "|product-rule/2"
    base_name = f"sform_{'a3' if factored else 'm' + op}_{hashlib.sha256(identity.encode('ascii')).hexdigest()[:16]}"
    result = []
    for index, pack in enumerate(packs):
        pack_name = f"{base_name}_p{index}"
        text = generate(
            op,
            (pack,),
            pack_name,
            scalar_edge=scalar_edge,
            reuse_window=reuse_window,
            outlined=False,
            widths=((mul, 1),),
            terms=terms,
            strided=strided,
            relative_offsets=relative_offsets,
            factored=factored,
            swizzled=swizzled,
        )
        pack_key = hashlib.sha256(f"{identity}|p{index}|{text}".encode("utf8")).hexdigest()
        pack_cost = mul * sum(len(p.body.nonzeros) for p in pack)
        result.append(Source(pack_key, pack_name, 1, text, ((mul, 1),), pack_cost))
    return tuple(result)


def load_kernel(description: Source, owner):
    return codegen._load_cached(
        ("static-node", description.key, codegen._interpret()), lambda: description.name, lambda: description.text, owner
    )
