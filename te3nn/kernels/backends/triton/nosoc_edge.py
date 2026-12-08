"""Static, edge-owned NoSOC adjoints with deterministic channel reductions."""

from collections import defaultdict
from hashlib import sha256
from typing import NamedTuple

import torch

from . import codegen, eager, launch

LATTICE, SPIN, WEIGHT, FUSED = 1, 2, 3, 5


class Pack(NamedTuple):
    paths: tuple
    columns: tuple
    lattice_rows: tuple


class Source(NamedTuple):
    key: str
    name: str
    text: str
    packs: tuple
    block_u: int
    num_warps: int
    acc_out: int


class _Rows(NamedTuple):
    lattice: tuple
    spin: tuple
    cost: int


def _factor_rows(cg, fixed):
    # The other node component is projected independently for each edge component.
    other = 2 if fixed == 0 else 0
    rows = [defaultdict(list) for _ in range(cg.shape[fixed])]
    for a, b, c in cg.nonzero().tolist():
        index = a, b, c
        rows[index[fixed]][b].append((index[other], float(cg[a, b, c])))
    return tuple(tuple(sorted(row.items())) for row in rows)


def _rows(plan):
    by_factor = {}
    result = []
    for key, (lattice, spin) in zip(plan.ir.body_keys, plan.factors):
        for fixed, degrees, cg in ((2, key[1], lattice), (0, key[2], spin)):
            if (fixed, degrees) not in by_factor:
                rows = _factor_rows(cg, fixed)
                by_factor[fixed, degrees] = rows, sum(len(terms) for row in rows for _, terms in row)
        lat_rows, lat_cost = by_factor[2, key[1]]
        spin_rows, spin_cost = by_factor[0, key[2]]
        result.append(_Rows(lat_rows, spin_rows, lat_cost + spin_cost))
    return tuple(result)


def _targets(plan, slot, dual, dtype):
    ir = plan.ir
    grouped = defaultdict(list)
    for q, path in enumerate(ir.paths):
        if not path.weight_numel:
            continue
        edge = ir.in2[path.i_in2]
        lo, so = plan.edge_offsets[path.i_in2]
        if slot == WEIGHT:
            grouped[(), ()].append(q)
        elif dual:
            lat = tuple(range(lo, lo + 2 * edge.ir.l + 1)) if slot != SPIN else ()
            spin_width = plan.dim_lattice if slot == FUSED else 0
            spin = tuple(range(spin_width + so, spin_width + so + 2 * edge.ir.lam + 1)) if slot != LATTICE else ()
            grouped[lat + spin, ()].append(q)
        else:
            # Reuse the same spin projection across several lattice rows.
            spin_dim = 2 * edge.ir.lam + 1
            lat_dim = 2 * edge.ir.l + 1
            rows_per_pack = (25 if dtype == torch.float32 else 15) // spin_dim
            for first in range(0, lat_dim, rows_per_pack):
                last = min(first + rows_per_pack, lat_dim)
                columns = tuple(range(edge.offset + first * spin_dim, edge.offset + last * spin_dim))
                grouped[columns, tuple(range(first, last))].append(q)
    return grouped


def _pack_waves(plan, slot, dual, rows, dtype):
    """Color packs so each launch writes disjoint columns, including both parts of fused output."""
    # This bounds both live channel vectors and the amount of compiler work per branch.
    budget = 112 if dtype == torch.float32 else 80
    weights = tuple(rows[path.body].cost for path in plan.ir.paths)
    waves, used = [], []
    for (columns, lattice_rows), paths in sorted(_targets(plan, slot, dual, dtype).items()):
        pack, cost = [], 0
        groups = []
        for q in paths:
            if pack and cost + weights[q] > budget:
                groups.append(Pack(tuple(pack), columns, lattice_rows))
                pack, cost = [], 0
            pack.append(q)
            cost += weights[q]
        groups.append(Pack(tuple(pack), columns, lattice_rows))
        first_wave = 0
        for pack in groups:
            for i in range(first_wave, len(waves)):
                if used[i].isdisjoint(pack.columns):
                    break
            else:
                i = len(waves)
                waves.append([])
                used.append(set())
            waves[i].append(pack)
            used[i].update(pack.columns)
            # Preserve path order when multiple packs write the same target.
            first_wave = i + 1 if columns else i
    return tuple(tuple(wave) for wave in waves)


def _groups(wave, weights):
    """Bound IR size while keeping a wave's independent packs on one grid when possible."""
    group, cost = [], 0
    for pack in wave:
        size = sum(weights[q] for q in pack.paths)
        if group and cost + size > 416:
            yield tuple(group)
            group, cost = [], 0
        group.append(pack)
        cost += size
    if group:
        yield tuple(group)


class _PathEmitter:
    def __init__(self, emit, level, plan, q, slot, dual, need_weight):
        self.emit = emit
        self.level = level
        ir = plan.ir
        self.path = ir.paths[q]
        self.x = ir.in1[self.path.i_in1]
        self.g = ir.out[self.path.i_out]
        self.edge = ir.in2[self.path.i_in2]
        self.lat_offset, self.spin_offset = plan.edge_offsets[self.path.i_in2]
        self.spin_dim = 2 * self.edge.ir.lam + 1
        self.grad_lat = slot in (LATTICE, FUSED)
        self.grad_spin = slot in (SPIN, FUSED)
        self.grad_weight = slot == WEIGHT or need_weight
        self.spin_base = plan.dim_lattice if slot == FUSED else 0
        self.dual = dual
        self.loaded = set()
        self.assign("valid", f"u < {self.x.mul}")
        self.assign("xrow", f"X + xbase + {self.x.offset} + u * {self.x.dim}")
        self.assign("grow", f"G + gbase + {self.g.offset} + u * {self.g.dim}")
        self.assign("wrow", f"e * {ir.weight_numel} + {self.path.weight_offset} + u")
        coefficient = codegen._literal(ir.coefficient(q))
        self.assign("coef", f"tl.full((), {coefficient}, X.dtype.element_ty)")
        if self.grad_lat or self.grad_spin:
            self.assign("weight", "tl.load(W + wrow, mask=valid, other=0.0, eviction_policy='evict_first') * coef")
        if self.grad_weight:
            self.assign("dw", "zero")

    def assign(self, name, expr):
        self.emit(self.level, f"{name} = {expr}")
        return name

    def node(self, kind, lattice, spin):
        name = f"{kind}{lattice}_{spin}"
        if name not in self.loaded:
            pitch = (self.x if kind == "x" else self.g).ir.lam * 2 + 1
            self.assign(
                name, f"tl.load({kind}row + {lattice * pitch + spin}, mask=valid, other=0.0, eviction_policy='evict_last')"
            )
            self.loaded.add(name)
        return name

    def edge_component(self, symbol, offset):
        name = f"{symbol.lower()}{offset}"
        if not self.dual and name not in self.loaded:
            self.assign(name, f"tl.load({symbol} + {symbol.lower()}base + {offset})")
            self.loaded.add(name)
        return name

    def projected_rows(self, name, rows, component):
        result = {}
        for edge, terms in rows:
            projected = codegen._signed_factor_terms(((coef, component(index)) for index, coef in terms), "zero", "dtype")
            result[edge] = self.assign(f"{name}{edge}", projected)
        return result

    def accumulate(self, name, left, right):
        self.assign(name, f"tl.fma({left}, {right}, {name})")

    def _dual_rows(self, symbol, offset, rows):
        """Contract a factor with its edge scalars before it is applied to node vectors."""
        contracted = []
        for fixed, row in enumerate(rows):
            by_node = defaultdict(list)
            for edge, terms in row:
                value = self.edge_component(symbol, offset + edge)
                for node, coefficient in terms:
                    by_node[node].append((coefficient, value))
            contracted.append(
                {
                    node: self.assign(
                        f"{symbol.lower()}cg{fixed}_{node}",
                        codegen._signed_factor_terms(factors, "0.0", "dtype"),
                    )
                    for node, factors in by_node.items()
                }
            )
        return contracted

    def _dual_body(self, rows):
        # L[c,p] and H[c,p] are reused by the two adjoints and the weight dot product.
        # Keeping one c slice live also exposes the X*H reduction across p before applying CG_l.
        need_lattice = self.grad_spin or self.grad_weight
        need_spin = self.grad_lat or self.grad_weight
        lat_coefficients = self._dual_rows("Y", self.lat_offset, rows.lattice) if need_lattice else ()
        spin_coefficients = self._dual_rows("S", self.spin_offset, rows.spin) if need_spin else ()
        for c, l_rows in enumerate(rows.lattice):
            if not l_rows:
                continue
            lattice, spin = {}, {}
            for p, s_rows in enumerate(rows.spin):
                if not s_rows:
                    continue
                if need_lattice:
                    pairs = [(value, self.node("x", a, p)) for a, value in lat_coefficients[c].items()]
                    lattice[p] = self.assign(f"lc{p}", codegen._fma_sum(pairs, "zero"))
                if need_spin:
                    pairs = [(value, self.node("g", c, r)) for r, value in spin_coefficients[p].items()]
                    spin[p] = self.assign(f"hc{p}", codegen._fma_sum(pairs, "zero"))
                if self.grad_weight:
                    self.accumulate("dw", lattice[p], spin[p])
            if self.grad_lat:
                nodes = dict.fromkeys(a for _, terms in l_rows for a, _ in terms)
                for a in nodes:
                    pairs = [(self.node("x", a, p), value) for p, value in spin.items()]
                    nodes[a] = self.assign(f"xh{a}", codegen._fma_sum(pairs, "zero"))
                for b, terms in l_rows:
                    value = codegen._signed_factor_terms(((coef, nodes[a]) for a, coef in terms), "zero", "dtype")
                    self.accumulate(f"acc{self.lat_offset + b}", f"({value})", "weight")
            if self.grad_spin:
                by_edge = defaultdict(list)
                products = {}
                for p, s_rows in enumerate(rows.spin):
                    for q, terms in s_rows:
                        for r, coefficient in terms:
                            if (p, r) not in products:
                                products[p, r] = self.assign(f"lg{p}_{r}", f"{lattice[p]} * {self.node('g', c, r)}")
                            by_edge[q].append((coefficient, products[p, r]))
                for q, terms in by_edge.items():
                    value = codegen._signed_factor_terms(terms, "zero", "dtype")
                    self.accumulate(f"acc{self.spin_base + self.spin_offset + q}", f"({value})", "weight")

    def expanded_pair(self, lat, spin):
        for b, value in lat.items():
            offset = self.edge.offset + b * self.spin_dim
            if self.grad_lat:
                self.assign("lw", f"{value} * weight")
                for q, part in spin.items():
                    self.accumulate(f"acc{offset + q}", part, "lw")
            else:
                expr = codegen._fma_sum([(v, self.edge_component("Y", offset + q)) for q, v in spin.items()], "zero")
                self.accumulate("dw", value, f"({expr})")

    def _expanded_body(self, rows, lattice_rows):
        for c, l_rows in enumerate(rows.lattice):
            if lattice_rows:
                l_rows = tuple(row for row in l_rows if row[0] in lattice_rows)
            if not l_rows:
                continue
            for p, s_rows in enumerate(rows.spin):
                if not s_rows:
                    continue
                lat = self.projected_rows("lp", l_rows, lambda a: self.node("x", a, p))
                spin = self.projected_rows("hp", s_rows, lambda r: self.node("g", c, r))
                self.expanded_pair(lat, spin)

    def path_body(self, rows, lattice_rows):
        if self.dual:
            self._dual_body(rows)
        else:
            self._expanded_body(rows, lattice_rows)
        if self.grad_weight:
            self.emit(self.level, "tl.store(DW + wrow, dw * coef, mask=valid, eviction_policy='evict_first')")


def _emit_pack(emit, level, plan, slot, dual, need_weight, rows, pack, block_u):
    emit(level, "lane = tl.arange(0, BLOCK_U)")
    emit(level, "dtype: tl.constexpr = X.dtype.element_ty")
    emit(level, "zero = tl.full((BLOCK_U,), 0.0, dtype)")
    for column in pack.columns:
        emit(level, f"acc{column} = zero")
    if dual:
        y_columns, s_columns = set(), set()
        for q in pack.paths:
            j = plan.ir.paths[q].i_in2
            lo, so = plan.edge_offsets[j]
            edge = plan.ir.in2[j].ir
            y_columns.update(range(lo, lo + 2 * edge.l + 1))
            s_columns.update(range(so, so + 2 * edge.lam + 1))
        if slot != LATTICE:
            for col in sorted(y_columns):
                emit(level, f"y{col} = tl.load(Y + ybase + {col})")
        if slot != SPIN:
            for col in sorted(s_columns):
                emit(level, f"s{col} = tl.load(S + sbase + {col})")
    channels = max(plan.ir.in1[plan.ir.paths[q].i_in1].mul for q in pack.paths)
    loop = channels > block_u
    if loop:
        emit(level, f"for u_start in tl.range(0, {channels}, BLOCK_U, num_stages=1):")
        level += 1
    emit(level, "u = lane + u_start" if loop else "u = lane")
    for q in pack.paths:
        path = _PathEmitter(emit, level, plan, q, slot, dual, need_weight)
        path.path_body(rows[path.path.body], pack.lattice_rows)
    if loop:
        level -= 1
    if not pack.columns:
        return
    edge_width = plan.dim_expanded
    if dual:
        edge_width = {LATTICE: plan.dim_lattice, SPIN: plan.dim_spin, FUSED: plan.dim_lattice + plan.dim_spin}[slot]
    emit(level, f"out = OUT + e * {edge_width}")
    for column in pack.columns:
        emit(level, f"result{column} = tl.sum(acc{column}, axis=0)")
    emit(level, "if acc_out != 0:")
    for column in pack.columns:
        emit(level + 1, f"result{column} += tl.load(out + {column}, eviction_policy='evict_last')")
    for column in pack.columns:
        emit(level, f"tl.store(out + {column}, result{column}, eviction_policy='evict_first')")


def _source(plan, slot, dual, dtype, need_weight, packs, rows, acc_out):
    channels = max(plan.ir.in1[plan.ir.paths[q].i_in1].mul for pack in packs for q in pack.paths)
    block_u = 32 if dtype == torch.float32 and channels >= 32 else 16
    emit = codegen._Emitter()
    emit(0, "import triton")
    emit(0, "import triton.language as tl")
    emit(0)
    outlined = len(packs) > 1
    pack_arguments = "X, Y, S, W, G, OUT, DW, e, xbase, gbase, ybase, sbase, acc_out, BLOCK_U"
    if outlined:
        # A helper is called from a uniform CTA branch with scalar arguments.
        # Outlining bounds the optimizer's live ranges across different packs.
        for i, pack in enumerate(packs):
            emit(0, "@triton.jit(noinline=True)")
            emit(0, f"def pack{i}({pack_arguments.replace('BLOCK_U', 'BLOCK_U: tl.constexpr')}):")
            _emit_pack(emit, 1, plan, slot, dual, need_weight, rows, pack, block_u)
            emit(0)
    emit(0, '@triton.jit(do_not_specialize=["y_stride", "s_stride", "acc_out"], do_not_specialize_on_alignment=["Y", "S"])')
    emit(0, "def EDGE_KERNEL(X, Y, S, W, G, OUT, DW, SRC, DST,")
    emit(1, "y_stride: tl.int64, s_stride: tl.int64, acc_out: tl.int32, BLOCK_U: tl.constexpr):")
    emit(1, "e = tl.program_id(0).to(tl.int64)")
    emit(1, f"xbase = tl.load(SRC + e).to(tl.int64) * {plan.ir.dim_in1}")
    emit(1, f"gbase = tl.load(DST + e).to(tl.int64) * {plan.ir.dim_out}")
    emit(1, "ybase = e * y_stride")
    emit(1, "sbase = e * s_stride")
    if outlined:
        emit(1, "pack = tl.program_id(1)")
        for i in range(len(packs)):
            keyword = "if" if not i else "elif"
            emit(1, f"{keyword} pack == {i}:")
            emit(2, f"pack{i}({pack_arguments})")
    else:
        _emit_pack(emit, 1, plan, slot, dual, need_weight, rows, packs[0], block_u)
    text = emit.text()
    key = sha256(text.encode("ascii")).hexdigest()
    name = f"nosoc_edge_{key[:16]}"
    return Source(key, name, text.replace("EDGE_KERNEL", name, 1), packs, block_u, 1, acc_out)


def _edge_width(plan, slot, dual):
    if slot == FUSED:
        return plan.dim_lattice + plan.dim_spin
    if slot == WEIGHT:
        return plan.ir.weight_numel
    if not dual:
        return plan.dim_expanded
    return plan.dim_lattice if slot == LATTICE else plan.dim_spin


def sources(plan, slot, dual, dtype, *, need_weight=False):
    """Cached source descriptions from the same pack selection used at runtime."""
    key = slot, dual, dtype, need_weight
    result = plan._static_edge_sources.get(key)
    if result is not None:
        return result
    rows = _rows(plan)
    weights = tuple(rows[path.body].cost for path in plan.ir.paths)
    waves = _pack_waves(plan, slot, dual, rows, dtype)
    first_wave = waves[0] if waves else ()
    first_is_full = sum(len(pack.columns) for pack in first_wave) == _edge_width(plan, slot, dual)
    result = tuple(
        _source(plan, slot, dual, dtype, need_weight, packs, rows, int(bool(i or not first_is_full)))
        for i, wave in enumerate(waves)
        for packs in _groups(wave, weights)
    )
    return plan._static_edge_sources.setdefault(key, result)


def load_kernel(source, owner=None):
    return codegen._load_cached(
        ("nosoc-edge", source.key, codegen._interpret()), lambda: source.name, lambda: source.text, owner
    )


def _resolve(plan, slot, dual, device, dtype, need_weight):
    key = slot, dual, device, dtype, need_weight, launch.interpret_mode()
    result = plan._static_edge_launches.get(key)
    if result is None:
        with launch._eager():
            launches = []
            for source in sources(plan, slot, dual, dtype, need_weight=need_weight):
                kernel = load_kernel(source, plan._kernel_keys)
                meta = {"BLOCK_U": source.block_u}
                if not launch.is_interpreted(kernel):
                    meta["num_stages"] = 1
                prepared = eager.prepare(kernel, device, meta, source.num_warps)
                launches.append((source, kernel, meta, prepared))
        result = plan._static_edge_launches.setdefault(key, tuple(launches))
    return result


def _run(plan, slot, dual, tensors, src, dst, strides, *, tracing, need_weight=False):
    x = tensors[0]
    n = src.shape[0]
    width = _edge_width(plan, slot, dual)
    if n == 0 or not width:
        return x.new_zeros((n, width)), x.new_zeros((n, plan.ir.weight_numel)) if need_weight else None
    launches = _resolve(plan, slot, dual, x.device, x.dtype, need_weight)
    if slot == WEIGHT:
        # Weighted UVU assigns one unique span per active path and allocates no spans to zero-width paths.
        initialized = bool(launches)
    else:
        initialized = bool(launches) and launches[0][0].acc_out == 0
    output = x.new_empty((n, width)) if initialized else x.new_zeros((n, width))
    dw = x.new_empty((n, plan.ir.weight_numel)) if need_weight else output
    pointers = (*tensors, output, dw, src.contiguous(), dst.contiguous())
    with launch._device_guard(x, tracing):
        prepared = launches[0][3] if launches and not tracing else None
        state = (
            eager.launch_state(pointers, x.device, alignment_agnostic=prepared.alignment_agnostic)
            if prepared is not None
            else None
        )
        for source, kernel, meta, prepared in launches:
            grid = (n, len(source.packs))
            launch._launch(
                kernel, grid, pointers + (*strides, source.acc_out), meta, source.num_warps, tracing, prepared, state
            )
    return output, dw if need_weight else None


def contract(plan, slot, tensors, src, dst, strides, *, dual, tracing):
    return _run(plan, slot, dual, tensors, src, dst, strides, tracing=tracing)[0]


def fused_backward(plan, x, lattice, spin, weight, grad, src, dst, *, need_weight):
    """Write the packed edge gradient directly, and optionally write the per-path weight adjoint."""
    lattice = lattice if lattice.stride(1) == 1 else lattice.contiguous()
    spin = spin if spin.stride(1) == 1 else spin.contiguous()
    tensors = x.contiguous(), lattice, spin, weight.contiguous(), grad.contiguous()
    return _run(
        plan,
        FUSED,
        True,
        tensors,
        src,
        dst,
        (lattice.stride(0), spin.stride(0)),
        tracing=False,
        need_weight=need_weight,
    )
