r"""Folded backend: the four S-form kernels in plain PyTorch, for any `TPProblemIR`.

For a group of paths sharing one CG body ``C[i, j, k]`` and one ``(mul1, mul2) = (U, V)``, with
``T[e, b, v, i, k] = sum_j C[i, j, k] y[e, b, v, j]`` (tiny, shared by every in1 block and channel of the group), every
kernel is one batched matrix product and one elementwise product per group and edge chunk. With ``M = (a, u)`` the
(in1 block, channel) pairs of the group as the innermost axis:

* ``A``: ``Q[e, (b, v, k), M] = T[e] @ x[src_e]^T``; ``out[dst_e, (b, k), M] += sum_v Q * w[e, b, M, v]``,
* ``B``: ``dx[src_e]^T += T[e]^T @ (g[dst_e] * w[e])``,
* ``C``: ``dy[e] = C . ((g[dst_e] * w[e]) @ x[src_e])``,
* ``D``: ``dw[e, b, M, v] = sum_k g[dst_e, (b, k), M] Q[e, (b, v, k), M]``.

A complete ``a x b`` grid needs no gather at all; any other group is evaluated as ``P`` grids of size ``1 x 1`` (the
batch becomes ``edges x paths``). Node-level tensors (``x``, ``g``, the outputs of ``A`` and ``B``) are brought to these
internal layouts once per call, which is cheap at the node level, so that the edge-level work only sees contiguous
matrix-shaped chunks and elementwise products vectorize over the wide channel axis. Edges are processed in chunks of
``chunk_size``; node-level results are accumulated with ``index_add_``. Nothing of size ``[E, dim_out]`` is allocated,
only chunk-sized intermediates. A uniform path coefficient of a group (times the problem's ``scale``, e.g. a
convolution's ``edge_scale``) is folded into the body, otherwise it multiplies the weights.

The kernels are not differentiable by themselves; `te3nn.kernels.ops` wraps them into the S-form autograd closure.
"""
from typing import Dict, List, Optional, Tuple, Union

import torch

from ..ir import TPProblemIR

__all__ = ["FoldedKernels", "CHUNK_TARGET_ELEMENTS"]

# Default chunk: the largest per-edge intermediate (or weight row) of a chunk holds about this many elements.
CHUNK_TARGET_ELEMENTS = 1 << 21

Cols = Union[slice, List[int]]


def _as_cols(cols: List[int]) -> Cols:
    """A slice if ``cols`` is a contiguous increasing range, else the list itself."""
    if not cols:
        return slice(0, 0)
    if cols == list(range(cols[0], cols[0] + len(cols))):
        return slice(cols[0], cols[0] + len(cols))
    return cols


def _block_cols(blocks, indices) -> List[int]:
    """Columns of ``blocks[i]`` for ``i in indices`` (concatenated, ``mul_ir`` layout)."""
    cols: List[int] = []
    for i in indices:
        b = blocks[i]
        cols.extend(range(b.offset, b.offset + b.size))
    return cols


def _take(t: torch.Tensor, cols) -> torch.Tensor:
    if isinstance(cols, slice):
        return t.narrow(1, cols.start, cols.stop - cols.start)
    return t.index_select(1, cols)


def _add_cols(out: torch.Tensor, cols, src: torch.Tensor) -> None:
    if isinstance(cols, slice):
        out.narrow(1, cols.start, cols.stop - cols.start).add_(src)
    else:
        out.index_add_(1, cols, src)


def _copy_cols(out: torch.Tensor, cols, src: torch.Tensor) -> None:
    if isinstance(cols, slice):
        out.narrow(1, cols.start, cols.stop - cols.start).copy_(src)
    else:
        out.index_copy_(1, cols, src)


class _GroupPlan:
    """Host-side execution plan of one `GroupIR`.

    Internal layouts (per edge): in1 ``[zm, M, d1]`` with ``M = na * U``; outputs/``g`` ``[zm, nb, d3, M]``; weights
    path-major ``[zm, nb, M, V]`` (whole ``[U, V]`` path blocks in group order). A grid has ``zm = 1``; any other group
    has ``na = nb = 1`` and ``zm = P``.
    """

    __slots__ = (
        "U",
        "V",
        "d1",
        "d2",
        "d3",
        "P",
        "grid",
        "na",
        "nb",
        "zm",
        "M",
        "n1",
        "n2",
        "set1",
        "set2",
        "a_pos",
        "b_pos",
        "ws",
        "we",
        "out_cols",
        "weight_cols",
        "weight_runs",
        "path_weights",
    )

    def __init__(self, ir: TPProblemIR, group, set1: int, set2: int, w_start: int):
        U, V = group.mul1, group.mul2
        self.U, self.V = U, V
        self.d1, self.d2, self.d3 = group.dim1, group.dim2, group.dim3
        self.P = len(group.paths)
        self.grid = group.grid
        s1, s2 = group.in1_set, group.in2_set
        self.n1, self.n2 = len(s1), len(s2)
        self.set1, self.set2 = set1, set2
        paths = [ir.paths[q] for q in group.paths]
        if self.grid:
            self.na, self.nb, self.zm = len(s1), len(s2), 1
            self.a_pos = None
            self.b_pos = None
            # group order is in2-major: path q = ib * na + ia
            order = [(ia, ib, paths[ib * self.na + ia]) for ia in range(self.na) for ib in range(self.nb)]
        else:
            self.na, self.nb, self.zm = 1, 1, self.P
            self.a_pos = [s1.index(a) for a in group.in1_blocks]
            self.b_pos = [s2.index(b) for b in group.in2_blocks]
            order = [(0, 0, p) for p in paths]
        self.M = self.na * U
        d3 = self.d3
        # columns of out (e3nn layout [U, d3] per block) in the internal order (zm, b, k, a, u)
        offsets = {(ia, ib): ir.out[p.i_out].offset for ia, ib, p in order}
        if self.grid:
            self.out_cols = [
                offsets[ia, ib] + u * d3 + k
                for ib in range(self.nb)
                for k in range(d3)
                for ia in range(self.na)
                for u in range(U)
            ]
        else:
            self.out_cols = [ir.out[p.i_out].offset + u * d3 + k for p in paths for k in range(d3) for u in range(U)]
        # weights: whole path blocks in group order (grid: in2-major, i.e. (b, a, u, v))
        self.weight_runs = [(p.weight_offset, p.weight_numel) for p in paths]
        self.weight_cols = [c for start, n in self.weight_runs for c in range(start, start + n)]
        self.path_weights = [p.path_weight for p in paths]  # (scale-free: the plan is shared by rescaled problems)
        self.ws = w_start
        self.we = w_start + len(self.weight_cols)


class _Indices:
    """Per device index tensors of a plan (they do not depend on the scale: shared by rescaled problems)."""

    def __init__(self, kernels: "FoldedKernels", device: torch.device):
        def index(cols):
            if isinstance(cols, slice):
                return cols
            return torch.tensor(cols, dtype=torch.int64, device=device)

        self.cols1 = [index(c) for c in kernels.set1_cols]
        self.cols2 = [index(c) for c in kernels.set2_cols]
        self.out_cols = [index(_as_cols(gp.out_cols)) for gp in kernels.plans]
        self.a_pos = [None if gp.a_pos is None else index(gp.a_pos) for gp in kernels.plans]
        self.b_pos = [None if gp.b_pos is None else index(gp.b_pos) for gp in kernels.plans]
        self.w_perm = None if kernels.w_perm is None else index(kernels.w_perm)
        self.w_inv = None if kernels.w_inv is None else index(kernels.w_inv)


class _Constants:
    """Per (device, dtype) tensors of a plan."""

    def __init__(self, kernels: "FoldedKernels", device: torch.device, dtype: torch.dtype):
        ir = kernels.ir
        indices = kernels._indices.get(device)
        if indices is None:
            indices = kernels._indices[device] = _Indices(kernels, device)
        self.cols1, self.cols2, self.out_cols = indices.cols1, indices.cols2, indices.out_cols
        self.a_pos, self.b_pos = indices.a_pos, indices.b_pos
        self.w_perm, self.w_inv = indices.w_perm, indices.w_inv
        self.cj: List[torch.Tensor] = []  # [d2, d1 * d3]: T = y @ cj
        self.ckij: List[torch.Tensor] = []  # [d3 * d1, d2]: dy = M @ ckij
        self.coef: List[Optional[torch.Tensor]] = []  # per-path coefficients in internal weight order (non-uniform)
        for group, gp in zip(ir.groups, kernels.plans):
            body = ir.bodies[group.body]
            if group.coefficient is not None:
                body = body * (group.coefficient * ir.scale)
                coef = None
            else:
                coefficients = [weight * ir.scale for weight in gp.path_weights for _ in range(gp.U * gp.V)]
                coef = torch.tensor(coefficients, dtype=torch.float64).to(device=device, dtype=dtype)
            self.cj.append(body.permute(1, 0, 2).reshape(gp.d2, gp.d1 * gp.d3).to(device=device, dtype=dtype))
            self.ckij.append(body.permute(2, 0, 1).reshape(gp.d3 * gp.d1, gp.d2).to(device=device, dtype=dtype))
            self.coef.append(coef)


# what `FoldedKernels` derives from a problem without looking at its scale
_SCALE_FREE = (
    "plans",
    "w_block",
    "w_perm",
    "w_inv",
    "set1_cols",
    "set2_cols",
    "set1_size",
    "set2_size",
    "out_exclusive",
    "group_elements",
    "_indices",
)


class FoldedKernels:
    r"""Executable folded plan for one `TPProblemIR`.

    All methods take and return plain tensors (they build no autograd graph):

    * ``a(x, y, w, src, dst, num_nodes)``  -> ``[num_nodes, dim_out]``
    * ``b(g, y, w, src, dst, num_nodes)``  -> ``[num_nodes, dim_in1]``
    * ``c(g, x, w, src, dst, num_nodes)``  -> ``[E, dim_in2]``
    * ``d(g, x, y, src, dst, num_nodes)``  -> ``[E, weight_numel]``

    with ``x``/``g`` node tensors (read at ``src`` / ``dst``) and ``y``/``w`` edge tensors.

    ``base`` may pass the kernels of the same problem at another scale (equal ``ir.base_key``; anything else is
    ignored): the layout tables and index tensors are then shared instead of built again.
    """

    def __init__(self, ir: TPProblemIR, base: Optional["FoldedKernels"] = None):
        self.ir = ir
        self.dim_in1, self.dim_in2, self.dim_out = ir.dim_in1, ir.dim_in2, ir.dim_out
        self.weight_numel = ir.weight_numel
        self._constants: Dict[Tuple[torch.device, torch.dtype], _Constants] = {}
        if base is not None and base.ir.base_key == ir.base_key:
            # the same problem up to its scale: share the layout tables and index tensors of ``base`` (the scale only
            # enters the per (device, dtype) constants)
            for name in _SCALE_FREE:
                setattr(self, name, getattr(base, name))
            return
        sets1: Dict[Tuple[int, ...], int] = {}
        sets2: Dict[Tuple[int, ...], int] = {}
        self.plans: List[_GroupPlan] = []
        w_perm: List[int] = []
        runs: List[Tuple[int, int]] = []
        for group in ir.groups:
            s1 = sets1.setdefault(group.in1_set, len(sets1))
            s2 = sets2.setdefault(group.in2_set, len(sets2))
            gp = _GroupPlan(ir, group, s1, s2, len(w_perm))
            self.plans.append(gp)
            w_perm.extend(gp.weight_cols)
            runs.extend(gp.weight_runs)
        assert sorted(w_perm) == list(range(ir.weight_numel)), "every weight column belongs to exactly one group"
        # The weights are permuted from instruction order to the internal group-major order. If every path owns the
        # same number L of weights the permutation moves whole [L] blocks (much cheaper than single columns).
        lengths = {n for _, n in runs}
        self.w_block = lengths.pop() if len(lengths) == 1 and all(start % n == 0 for start, n in runs) else 0
        if w_perm == list(range(len(w_perm))):
            self.w_perm = None
            self.w_inv = None
        else:
            if self.w_block:
                w_perm = [start // self.w_block for start, _ in runs]
            self.w_perm = w_perm
            inv = [0] * len(w_perm)
            for position, column in enumerate(w_perm):
                inv[column] = position
            self.w_inv = inv
        self.set1_cols = [_as_cols(_block_cols(ir.in1, s)) for s in sets1]
        self.set2_cols = [_as_cols(_block_cols(ir.in2, s)) for s in sets2]
        self.set1_size = [sum(ir.in1[i].size for i in s) for s in sets1]
        self.set2_size = [sum(ir.in2[i].size for i in s) for s in sets2]
        # every output column produced by exactly one path: A can assemble its output without zero-filling it
        all_out = [col for gp in self.plans for col in gp.out_cols]
        self.out_exclusive = len(all_out) == self.dim_out and sorted(all_out) == list(range(self.dim_out))
        self.group_elements = max(
            [gp.zm * gp.M * gp.nb * gp.V * max(gp.d1, gp.d3) for gp in self.plans] + [self.weight_numel, 1]
        )
        self._indices: Dict[torch.device, _Indices] = {}  # (shared with the kernels of rescaled problems)

    # --- helpers ---
    def constants(self, device: torch.device, dtype: torch.dtype) -> _Constants:
        key = (device, dtype)
        c = self._constants.get(key)
        if c is None:
            c = _Constants(self, device, dtype)
            self._constants[key] = c
        return c

    def chunk_size(self, num_edges: int, chunk_size: int = 0) -> int:
        """Edges per chunk (``chunk_size <= 0``: default from `CHUNK_TARGET_ELEMENTS`)."""
        if chunk_size is None or chunk_size <= 0:
            chunk_size = max(16, CHUNK_TARGET_ELEMENTS // self.group_elements)
        return max(1, min(int(chunk_size), max(num_edges, 1)))

    def _spans(self, num_edges: int, chunk_size: int):
        step = self.chunk_size(num_edges, chunk_size)
        return [(s, min(s + step, num_edges)) for s in range(0, num_edges, step)]

    @staticmethod
    def _x(gp: _GroupPlan, xs: torch.Tensor, c: _Constants, i: int, z: int) -> torch.Tensor:
        """in1 operand ``[z * zm, M, d1]``."""
        if gp.grid:
            return xs.view(z, gp.M, gp.d1)
        return xs.view(z, gp.n1, gp.U, gp.d1).index_select(1, c.a_pos[i]).view(z * gp.zm, gp.U, gp.d1)

    @staticmethod
    def _t(gp: _GroupPlan, ys: torch.Tensor, c: _Constants, i: int, z: int) -> torch.Tensor:
        """``T[z * zm, nb * V, d1, d3]``."""
        t = torch.mm(ys.reshape(-1, gp.d2), c.cj[i]).view(z, gp.n2, gp.V, gp.d1, gp.d3)
        if not gp.grid:
            t = t.index_select(1, c.b_pos[i])
        return t.view(z * gp.zm, gp.nb * gp.V, gp.d1, gp.d3)

    @staticmethod
    def _w(gp: _GroupPlan, wc: torch.Tensor, c: _Constants, i: int, z: int) -> torch.Tensor:
        """path-major weights ``[z, zm, nb, M, V]`` (coefficients applied for non-uniform groups)."""
        w = wc.narrow(1, gp.ws, gp.we - gp.ws)
        if c.coef[i] is not None:
            w = w * c.coef[i]
        return w.view(z, gp.zm, gp.nb, gp.M, gp.V)

    @staticmethod
    def _qt(x: torch.Tensor, t4: torch.Tensor, gp: _GroupPlan) -> torch.Tensor:
        """``Q[zz, (nb, V, d3), M] = T[zz, (nb, V, d3), d1] @ x[zz, M, d1]^T``."""
        tpp = t4.permute(0, 1, 3, 2).reshape(t4.shape[0], -1, gp.d1)
        if gp.d1 == 1:
            return tpp * x.transpose(1, 2)  # outer product
        return torch.bmm(tpp, x.transpose(1, 2))

    @staticmethod
    def _gw(gg: torch.Tensor, w5: torch.Tensor, gp: _GroupPlan, z: int) -> torch.Tensor:
        """``(g * w)[zz, (nb, V, d3), M]`` from gathered ``g[z, zm * nb * d3 * M]`` (consumed in place when V == 1)."""
        g6 = gg.view(z, gp.zm, gp.nb, 1, gp.d3, gp.M)
        if gp.V == 1:
            gw = g6.mul_(w5.view(z, gp.zm, gp.nb, 1, 1, gp.M))
        else:
            gw = torch.empty((z, gp.zm, gp.nb, gp.V, gp.d3, gp.M), dtype=gg.dtype, device=gg.device)
            torch.mul(g6, w5.permute(0, 1, 2, 4, 3).unsqueeze(4), out=gw)
        return gw.view(z * gp.zm, gp.nb * gp.V * gp.d3, gp.M)

    def _w_chunk(self, w: torch.Tensor, s: int, t: int, c: _Constants) -> torch.Tensor:
        """Rows ``s:t`` of the weights, columns in the internal group-major order (row-contiguous)."""
        if c.w_perm is None:
            return w[s:t].contiguous()
        if self.w_block:
            return w[s:t].reshape(t - s, -1, self.w_block).index_select(1, c.w_perm).view(t - s, -1)
        return w[s:t].index_select(1, c.w_perm)

    @staticmethod
    def _check(name, src, dst, num_nodes, tensors):
        """``tensors``: ``(label, tensor, "node" | "edge", width)``."""
        if src.dtype != torch.int64 or dst.dtype != torch.int64 or src.dim() != 1 or src.shape != dst.shape:
            raise ValueError(f"sform_{name}: src and dst must be int64 vectors of equal length")
        dtype, device = tensors[0][1].dtype, tensors[0][1].device
        if not dtype.is_floating_point:
            raise TypeError(f"sform_{name}: expected floating point tensors, got {dtype}")
        for label, t, kind, width in tensors:
            if t.dtype != dtype or t.device != device:
                raise TypeError(f"sform_{name}: all tensors must share dtype/device, {label} is {t.dtype} on {t.device}")
            rows = num_nodes if kind == "node" else src.shape[0]
            if t.dim() != 2 or t.shape[0] != rows or t.shape[1] != width:
                raise ValueError(f"sform_{name}: {label} must have shape [{rows}, {width}], got {tuple(t.shape)}")
        if src.device != device or dst.device != device:
            raise ValueError(f"sform_{name}: src/dst must be on {device}")

    # --- the four kernels ---
    @torch.no_grad()
    def a(self, x, y, w, src, dst, num_nodes: int, chunk_size: int = 0) -> torch.Tensor:
        self._check(
            "a",
            src,
            dst,
            num_nodes,
            [("x", x, "node", self.dim_in1), ("y", y, "edge", self.dim_in2), ("w", w, "edge", self.weight_numel)],
        )
        num_edges = src.shape[0]
        if num_edges == 0 or not self.plans:
            return x.new_zeros((num_nodes, self.dim_out))
        c = self.constants(x.device, x.dtype)
        xsets = [_take(x, cols) for cols in c.cols1]
        # node-level accumulators in the internal layouts, carved out of a single zero-filled buffer
        sizes = [num_nodes * len(gp.out_cols) for gp in self.plans]
        flat = x.new_zeros((sum(sizes),))
        accs = [part.view(num_nodes, -1) for part in torch.split(flat, sizes)]
        for s, t in self._spans(num_edges, chunk_size):
            z = t - s
            src_c, dst_c = src[s:t], dst[s:t]
            xs = [xi.index_select(0, src_c) for xi in xsets]
            yc = y[s:t]
            ys = [_take(yc, cols) for cols in c.cols2]
            wc = self._w_chunk(w, s, t, c)
            for i, gp in enumerate(self.plans):
                q = self._qt(self._x(gp, xs[gp.set1], c, i, z), self._t(gp, ys[gp.set2], c, i, z), gp)
                w5 = self._w(gp, wc, c, i, z)
                if gp.V == 1:
                    r = q.view(z, gp.zm, gp.nb, gp.d3, gp.M).mul_(w5.view(z, gp.zm, gp.nb, 1, gp.M))
                else:
                    q6 = q.view(z, gp.zm, gp.nb, gp.V, gp.d3, gp.M).mul_(w5.permute(0, 1, 2, 4, 3).unsqueeze(4))
                    r = torch.sum(q6, dim=3, out=x.new_empty((z, gp.zm, gp.nb, gp.d3, gp.M)))
                accs[i].index_add_(0, dst_c, r.view(z, -1))
        if self.out_exclusive:
            out = x.new_empty((num_nodes, self.dim_out))
            for i, acc in enumerate(accs):
                _copy_cols(out, c.out_cols[i], acc)
        else:
            out = x.new_zeros((num_nodes, self.dim_out))
            for i, acc in enumerate(accs):
                _add_cols(out, c.out_cols[i], acc)
        return out

    @torch.no_grad()
    def b(self, g, y, w, src, dst, num_nodes: int, chunk_size: int = 0) -> torch.Tensor:
        self._check(
            "b",
            src,
            dst,
            num_nodes,
            [("g", g, "node", self.dim_out), ("y", y, "edge", self.dim_in2), ("w", w, "edge", self.weight_numel)],
        )
        out = g.new_zeros((num_nodes, self.dim_in1))
        num_edges = src.shape[0]
        if num_edges == 0 or not self.plans:
            return out
        c = self.constants(g.device, g.dtype)
        gsets = [_take(g, cols) for cols in c.out_cols]
        accs = [g.new_zeros((num_nodes, size)) for size in self.set1_size]
        for s, t in self._spans(num_edges, chunk_size):
            z = t - s
            src_c, dst_c = src[s:t], dst[s:t]
            yc = y[s:t]
            ys = [_take(yc, cols) for cols in c.cols2]
            wc = self._w_chunk(w, s, t, c)
            bufs: Dict[int, torch.Tensor] = {}
            for i, gp in enumerate(self.plans):
                gw = self._gw(gsets[i].index_select(0, dst_c), self._w(gp, wc, c, i, z), gp, z)
                t4 = self._t(gp, ys[gp.set2], c, i, z)  # [zz, nb * V, d1, d3]
                tt = t4.permute(0, 2, 1, 3).reshape(z * gp.zm, gp.d1, -1)  # [zz, d1, (nb, V, d3)]
                dx = torch.bmm(tt, gw).transpose(1, 2)  # [zz, M, d1]
                if gp.grid:
                    dx = dx.reshape(z, -1)
                else:
                    full = g.new_zeros((z, gp.n1, gp.U * gp.d1))
                    full.index_add_(1, c.a_pos[i], dx.reshape(z, gp.P, gp.U * gp.d1))
                    dx = full.view(z, -1)
                if gp.set1 in bufs:
                    bufs[gp.set1].add_(dx)
                else:
                    bufs[gp.set1] = dx
            for s1, buf in bufs.items():
                accs[s1].index_add_(0, src_c, buf)
        for s1, acc in enumerate(accs):
            _add_cols(out, c.cols1[s1], acc)
        return out

    @torch.no_grad()
    def c(self, g, x, w, src, dst, num_nodes: int, chunk_size: int = 0) -> torch.Tensor:
        self._check(
            "c",
            src,
            dst,
            num_nodes,
            [("g", g, "node", self.dim_out), ("x", x, "node", self.dim_in1), ("w", w, "edge", self.weight_numel)],
        )
        num_edges = src.shape[0]
        out = g.new_zeros((num_edges, self.dim_in2))
        if num_edges == 0 or not self.plans:
            return out
        c = self.constants(g.device, g.dtype)
        gsets = [_take(g, cols) for cols in c.out_cols]
        xsets = [_take(x, cols) for cols in c.cols1]
        for s, t in self._spans(num_edges, chunk_size):
            z = t - s
            src_c, dst_c = src[s:t], dst[s:t]
            xs = [xi.index_select(0, src_c) for xi in xsets]
            wc = self._w_chunk(w, s, t, c)
            bufs: Dict[int, torch.Tensor] = {}
            for i, gp in enumerate(self.plans):
                gw = self._gw(gsets[i].index_select(0, dst_c), self._w(gp, wc, c, i, z), gp, z)
                xx = self._x(gp, xs[gp.set1], c, i, z)  # [zz, M, d1]
                m = torch.bmm(gw, xx)  # [zz, (nb, V, d3), d1]
                dy = torch.mm(m.view(-1, gp.d3 * gp.d1), c.ckij[i])  # [zz * nb * V, d2]
                if gp.grid:
                    dy = dy.view(z, -1)
                else:
                    full = g.new_zeros((z, gp.n2, gp.V * gp.d2))
                    full.index_add_(1, c.b_pos[i], dy.view(z, gp.P, gp.V * gp.d2))
                    dy = full.view(z, -1)
                if gp.set2 in bufs:
                    bufs[gp.set2].add_(dy)
                else:
                    bufs[gp.set2] = dy
            rows = out[s:t]
            for s2, buf in bufs.items():
                _add_cols(rows, c.cols2[s2], buf)
        return out

    @torch.no_grad()
    def d(self, g, x, y, src, dst, num_nodes: int, chunk_size: int = 0) -> torch.Tensor:
        self._check(
            "d",
            src,
            dst,
            num_nodes,
            [("g", g, "node", self.dim_out), ("x", x, "node", self.dim_in1), ("y", y, "edge", self.dim_in2)],
        )
        num_edges = src.shape[0]
        if num_edges == 0 or not self.plans:
            return g.new_zeros((num_edges, self.weight_numel))
        out = g.new_empty((num_edges, self.weight_numel))
        c = self.constants(g.device, g.dtype)
        gsets = [_take(g, cols) for cols in c.out_cols]
        xsets = [_take(x, cols) for cols in c.cols1]
        for s, t in self._spans(num_edges, chunk_size):
            z = t - s
            src_c, dst_c = src[s:t], dst[s:t]
            xs = [xi.index_select(0, src_c) for xi in xsets]
            yc = y[s:t]
            ys = [_take(yc, cols) for cols in c.cols2]
            buf = out[s:t] if c.w_perm is None else g.new_empty((z, self.weight_numel))
            for i, gp in enumerate(self.plans):
                xx = self._x(gp, xs[gp.set1], c, i, z)  # [zz, M, d1]
                t4 = self._t(gp, ys[gp.set2], c, i, z)  # [zz, nb * V, d1, d3]
                gg = gsets[i].index_select(0, dst_c)
                # reduced straight into the path-major weight layout [z, zm, nb, M, V]
                dw = buf.narrow(1, gp.ws, gp.we - gp.ws).view(z, gp.zm, gp.nb, gp.M, gp.V)
                q = self._qt(xx, t4, gp)  # [zz, (nb, V, d3), M]
                prod = q.view(z, gp.zm, gp.nb, gp.V, gp.d3, gp.M).mul_(gg.view(z, gp.zm, gp.nb, 1, gp.d3, gp.M))
                if gp.d3 == 1:
                    dw.copy_(prod.view(z, gp.zm, gp.nb, gp.V, gp.M).transpose(3, 4))
                else:
                    torch.sum(prod, dim=4, out=dw.permute(0, 1, 2, 4, 3))
                if c.coef[i] is not None:
                    dw.mul_(c.coef[i].view(gp.zm, gp.nb, gp.M, gp.V))
            if c.w_perm is not None:
                if self.w_block:
                    torch.index_select(buf.view(z, -1, self.w_block), 1, c.w_inv, out=out[s:t].view(z, -1, self.w_block))
                else:
                    torch.index_select(buf, 1, c.w_inv, out=out[s:t])
        return out

    def __call__(self, op: str, *args):
        return getattr(self, op)(*args)
