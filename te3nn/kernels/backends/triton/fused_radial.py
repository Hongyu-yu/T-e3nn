r"""Bounded-memory radial projection and UVU convolution.

The radial parameters replace the convolution's scalar-form weight operand
with the hidden-vector projection plus its bias. The derivatives are partials
of the same scalar form. Temporary weights and their adjoints have at most
chunk_size rows, including when constructing a higher-derivative graph.
"""

from functools import lru_cache
from hashlib import sha256
import threading

import torch

from ... import ops as folded
from ...graph import Graph
from ...ir import lower_tensor_product
from . import codegen, launch

__all__ = ["TensorProductConvRadial"]

_NODE_OUTPUT, _NODE_INPUT, _EDGE_ATTR, _HIDDEN, _PROJECTION, _BIAS = range(6)
_CONVOLUTION = (_NODE_OUTPUT, _NODE_INPUT, _EDGE_ATTR)
_RADIAL = (_HIDDEN, _PROJECTION)
_DEFAULT_TILE = 2048
_LOAD_LOCK = threading.Lock()
_PROJECT = None


_INLINE_PROJECTION = """
@triton.jit
def radial_tile(hidden, projection, bias, edges, edge_mask, columns, column_mask,
                WIDTH: tl.constexpr, H: tl.constexpr, BE: tl.constexpr, BU: tl.constexpr,
                HAS_H: tl.constexpr, HAS_BIAS: tl.constexpr):
    acc = tl.full((BE, BU), 0, hidden.dtype.element_ty)
    if HAS_H:
        if hidden.dtype.element_ty == tl.float32:
            hbase = tl.arange(0, 16)
            for start in range(tl.cdiv(H, 16)):
                k = start * 16 + hbase
                hv = tl.load(hidden + edges[:, None] * H + k[None, :], edge_mask[:, None] & (k[None, :] < H), 0)
                lv = tl.load(projection + k[:, None] * WIDTH + columns[None, :], (k[:, None] < H) & column_mask[None, :], 0)
                acc = tl.dot(hv, lv, acc, input_precision="ieee")
        else:
            for k in range(H):
                hv = tl.load(hidden + edges * H + k, edge_mask, 0)
                lv = tl.load(projection + k * WIDTH + columns, column_mask, 0)
                acc += hv[:, None] * lv[None, :]
    if HAS_BIAS:
        acc += tl.load(bias + columns, column_mask, 0)[None, :]
    return acc
"""


def _sum(terms):
    return " + ".join(terms) or "zero"


def _node_source(which, body):
    """One path shape per launch, with one deterministic CSR program per target."""
    name = f"radial_{which}_{body.key[:12]}"
    ad = which == _NODE_OUTPUT
    d_node, d_edge, d_out = (body.dim1, body.dim2, body.dim3) if ad else (body.dim3, body.dim2, body.dim1)
    terms = codegen._t_terms(body)
    emit = codegen._Emitter()
    emit.lines.extend(("import triton", "import triton.language as tl", _INLINE_PROJECTION))
    emit(0, "@triton.jit")
    emit(0, f"def {name}(")
    emit(1, "V, Y, HIDDEN, PROJECTION, BIAS, OUT, NEIGHBOR, PERM, PTR, TABLE, COEFS,")
    emit(1, "VS: tl.constexpr, YS: tl.constexpr, OS: tl.constexpr, WIDTH: tl.constexpr, H: tl.constexpr,")
    emit(1, "PATHS: tl.constexpr, U: tl.constexpr, BE: tl.constexpr, BU: tl.constexpr,")
    emit(1, "HAS_H: tl.constexpr, HAS_BIAS: tl.constexpr,")
    emit(0, "):")
    emit(1, "node = tl.program_id(0).to(tl.int64)")
    emit(1, "first = tl.load(PTR + node)")
    emit(1, "last = tl.load(PTR + node + 1)")
    emit(1, "u = tl.program_id(2) * BU + tl.arange(0, BU)")
    emit(1, "valid_u = u < U")
    emit(1, "zero = tl.full((BE, BU), 0, V.dtype.element_ty)")
    for i in range(d_out):
        emit(1, f"r{i} = zero")
    emit(1, "for start in range(first, last, BE):")
    emit(2, "position = start + tl.arange(0, BE)")
    emit(2, "valid_e = position < last")
    emit(2, "e = tl.load(PERM + position, valid_e, 0).to(tl.int64)")
    emit(2, "vrow = tl.load(NEIGHBOR + e, valid_e, 0).to(tl.int64) * VS")
    emit(2, "valid = valid_e[:, None] & valid_u[None, :]")
    emit(2, "for path in range(PATHS):")
    emit(3, "entry = TABLE + (tl.program_id(1) * PATHS + path) * 4")
    emit(3, "offset = tl.load(entry + 0)")
    emit(3, "yv = e * YS + tl.load(entry + 1)")
    emit(3, "weight_offset = tl.load(entry + 2)")
    emit(3, "coef = tl.load(COEFS + tl.program_id(1) * PATHS + path)")
    emit(3, "radial = radial_tile(HIDDEN, PROJECTION, BIAS, e, valid_e, weight_offset + u, valid_u,")
    emit(4, "WIDTH, H, BE, BU, HAS_H, HAS_BIAS) * coef")
    emit(3, f"vv = vrow[:, None] + offset + u[None, :] * {d_node}")
    for i in range(d_node):
        emit(3, f"v{i} = tl.load(V + vv + {i}, valid, 0)")
    for j in range(d_edge):
        emit(3, f"y{j} = tl.load(Y + yv + {j}, valid_e, 0)[:, None]")
    for a in range(d_out):
        contractions = []
        for b in range(d_node):
            k = (b, a) if ad else (a, b)
            if k in terms:
                t = _sum([f"({c!r} * y{j})" for j, c in terms[k]])
                contractions.append(f"v{b} * ({t})")
        if contractions:
            emit(3, f"r{a} += radial * ({_sum(contractions)})")
    emit(1, "offset = tl.load(TABLE + tl.program_id(1) * PATHS * 4 + 3)")
    emit(1, f"target = OUT + node * OS + offset + u * {d_out}")
    for i in range(d_out):
        emit(1, f"tl.store(target + {i}, tl.sum(r{i}, axis=0) + tl.load(target + {i}, valid_u, 0), valid_u)")
    return name, emit.text()


@lru_cache(maxsize=128)
def _node_kernel(which, body):
    name, source = _node_source(which, body)
    digest = sha256(source.encode()).hexdigest()
    return codegen._load_cached(("radial_node", digest, False), lambda: name, lambda: source)


def _node_groups(ir, which, device, dtype):
    """Pack disjoint target blocks. Groups sharing a target execute in fixed order."""
    reverse = which == _NODE_INPUT
    node, target = (ir.out, ir.in1) if reverse else (ir.in1, ir.out)
    shapes = {}
    for path in ir.paths:
        x, y, out = path.i_in1, path.i_in2, path.i_out
        i, j = (out, x) if reverse else (x, out)
        if path.weight_numel == 0:
            continue
        section = shapes.setdefault((path.body, node[i].mul), {}).setdefault(j, [])
        entry = (node[i].offset, ir.in2[y].offset, path.weight_offset, target[j].offset)
        section.append((entry, path.path_weight * ir.scale))
    for (body, channels), blocks in shapes.items():
        rows = {}
        for values in blocks.values():
            rows.setdefault(len(values), []).append(values)
        kernel = _node_kernel(which, codegen.body_from_tensor(ir.bodies[body]))
        for paths, sections in rows.items():
            table = torch.tensor([row[0] for section in sections for row in section], dtype=torch.int64, device=device)
            coeffs = torch.tensor([row[1] for section in sections for row in section], dtype=dtype, device=device)
            yield kernel, table, coeffs, len(sections), paths, channels


def _project_kernel():
    # Triton is optional until a CUDA problem needs it.
    import triton
    import triton.language as tl

    @triton.jit
    def project(
        HIDDEN,
        PROJECTION,
        BIAS,
        OUT,
        NR,
        NC: tl.constexpr,
        NK: tl.constexpr,
        HS0,
        HS1,
        LS0,
        LS1,
        BS,
        HAS_BIAS: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        row = tl.program_id(0) * BM + tl.arange(0, BM)
        col = tl.program_id(1) * BN + tl.arange(0, BN)
        k = tl.arange(0, BK)
        accum = tl.full((BM, BN), 0, tl.float32)
        for start in range(tl.cdiv(NK, BK)):
            inner = start * BK + k
            h = tl.load(HIDDEN + row[:, None] * HS0 + inner[None, :] * HS1, (row[:, None] < NR) & (inner[None, :] < NK), 0)
            l = tl.load(PROJECTION + inner[:, None] * LS0 + col[None, :] * LS1, (inner[:, None] < NK) & (col[None, :] < NC), 0)
            accum = tl.dot(h, l, accum, input_precision="ieee")
        if HAS_BIAS:
            accum += tl.load(BIAS + col * BS, col < NC, 0)[None, :]
        tl.store(OUT + row[:, None] * NC + col[None, :], accum, (row[:, None] < NR) & (col[None, :] < NC))

    return project


def _mm(left, right, bias, use_triton):
    if not use_triton or left.dtype != torch.float32 or left.shape[0] == 0 or right.shape[1] == 0:
        output = torch.mm(left, right)
        return output if bias is None else output.add_(bias)
    global _PROJECT
    if _PROJECT is None:
        with _LOAD_LOCK:
            if _PROJECT is None:
                _PROJECT = _project_kernel()
    rows, inner = left.shape
    width = right.shape[1]
    output = left.new_empty((rows, width))
    # Native strides avoid a copy when an adjoint takes a matrix transpose.
    with torch.cuda.device(left.device):
        _PROJECT[((rows + 15) // 16, (width + 31) // 32)](
            left,
            right,
            left if bias is None else bias,
            output,
            rows,
            width,
            inner,
            *left.stride(),
            *right.stride(),
            0 if bias is None else bias.stride(0),
            bias is not None,
            16,
            32,
            16,
            num_warps=4,
        )
    return output


def _sections(graph, size):
    return ((start, min(start + size, graph.num_edges)) for start in range(0, graph.num_edges, size))


def _local_csr(indices):
    # Most tiles only visit a few nodes. Compact node output without copying the node inputs.
    sorted_indices, order = torch.sort(indices, stable=True)
    nodes, counts = torch.unique_consecutive(sorted_indices, return_counts=True)
    rowptr = torch.cat((indices.new_zeros(1), counts.cumsum(0)))
    return nodes, order, rowptr


class _Plan:
    def __init__(self, ir, graph, chunk_size, hidden_dim, dtype, groups):
        self.ir = ir
        self.graph = graph
        self.use_triton = graph.device.type == "cuda" and launch.impl_for(graph.device, ir) == "triton"
        self.inline_nodes = self.use_triton and all(b.mul == 1 and b.dim <= 7 for b in ir.in2)
        self.chunk_size = chunk_size
        self.hidden_dim = hidden_dim
        self.groups = groups
        self.problem = folded.register_problem(ir)
        self.variant = (
            launch.variant(self.problem, graph.device, dtype, min(chunk_size, graph.num_edges), graph.num_nodes)
            if self.use_triton
            else None
        )

    def node(self, which, node_input, y, hidden, projection, bias):
        reverse = which == _NODE_INPUT
        graph = self.graph
        perm, rowptr = (graph.src_perm, graph.src_rowptr) if reverse else (graph.dst_perm, graph.dst_rowptr)
        neighbor = graph.edge_dst if reverse else graph.edge_src
        result = node_input.new_zeros(self.shape(which))
        node_input, y = node_input.contiguous(), y.contiguous()
        hidden = hidden.contiguous() if projection is not None else node_input
        projection = projection.contiguous() if projection is not None else None
        bias = bias.contiguous() if bias is not None else None
        cache_key = which, node_input.device, node_input.dtype
        groups = self.groups.get(cache_key)
        if groups is None:
            groups = self.groups[cache_key] = tuple(_node_groups(self.ir, *cache_key))
        with torch.cuda.device(node_input.device):
            for kernel, table, coeffs, sections, paths, channels in groups:
                kernel[(graph.num_nodes, sections, (channels + 15) // 16)](
                    node_input,
                    y,
                    hidden,
                    hidden if projection is None else projection,
                    hidden if bias is None else bias,
                    result,
                    neighbor,
                    perm,
                    rowptr,
                    table,
                    coeffs,
                    node_input.shape[1],
                    y.shape[1],
                    result.shape[1],
                    self.ir.weight_numel,
                    self.hidden_dim,
                    paths,
                    channels,
                    16,
                    16,
                    projection is not None,
                    bias is not None,
                    num_warps=4,
                )
        return result

    def shape(self, which):
        ir, graph = self.ir, self.graph
        if which == _NODE_OUTPUT:
            return (graph.num_nodes, ir.dim_out)
        if which == _NODE_INPUT:
            return (graph.num_nodes, ir.dim_in1)
        if which == _EDGE_ATTR:
            return (graph.num_edges, ir.dim_in2)
        if which == _HIDDEN:
            return (graph.num_edges, self.hidden_dim)
        if which == _PROJECTION:
            return (self.hidden_dim, ir.weight_numel)
        return (ir.weight_numel,)

    def conv_tile(self, which, first, second, third, src, dst):
        if not self.use_triton:
            op = "abcd"[which]
            return folded._run(op, first, second, third, src, dst, self.graph.num_nodes, self.problem, 0), None
        if which in (_NODE_OUTPUT, _NODE_INPUT):
            target, other = (dst, src) if which == _NODE_OUTPUT else (src, dst)
            nodes, perm, rowptr = _local_csr(target)
            run = launch.run_a if which == _NODE_OUTPUT else launch.run_b
            partial = run(first, second, third, other, perm, rowptr, nodes.numel(), self.problem, self.variant, tracing=False)
            return partial, nodes
        if which == _EDGE_ATTR:
            return launch.run_cd(first, second, None, third, src, dst, self.problem, True, False, self.variant, False)[0], None
        return launch.run_cd(first, second, third, None, src, dst, self.problem, False, True, self.variant, False)[1], None


def _evaluate(plan, which, operands):
    g, x, y, hidden, projection, bias = operands
    if which not in _CONVOLUTION:
        return _evaluate_radial_adjoints(plan, g, x, y, hidden, projection, (which,))[which - _HIDDEN]
    if which != _EDGE_ATTR and plan.inline_nodes and plan.graph.num_edges and (projection is not None or bias is not None):
        return plan.node(which, x if which == _NODE_OUTPUT else g, y, hidden, projection, bias)
    template = next(value for value in operands if value is not None)
    result = template.new_zeros(plan.shape(which)) if which != _EDGE_ATTR else template.new_empty(plan.shape(which))
    src, dst = plan.graph.edge_src, plan.graph.edge_dst
    if projection is None and bias is None:
        return result.zero_()
    for lo, hi in _sections(plan.graph, plan.chunk_size):
        local_src, local_dst = src[lo:hi], dst[lo:hi]
        if projection is None:
            weight = bias.expand(hi - lo, -1).contiguous()
        else:
            weight = _mm(hidden[lo:hi], projection, bias, plan.use_triton)
        if which == _EDGE_ATTR:
            result[lo:hi].copy_(plan.conv_tile(which, g, x, weight, local_src, local_dst)[0])
        else:
            node_input = x if which == _NODE_OUTPUT else g
            partial, nodes = plan.conv_tile(which, node_input, y[lo:hi], weight, local_src, local_dst)
            if nodes is None:
                result.add_(partial)
            else:
                # Unique nodes per tile. Accumulate the partials in a fixed tile order.
                result.index_copy_(0, nodes, result.index_select(0, nodes).add_(partial))
    return result


def _evaluate_radial_adjoints(plan, g, x, y, hidden, projection, targets):
    """Share each D tile across the radial adjoints requested by one reverse pass."""
    dh = None if _HIDDEN not in targets else g.new_empty(plan.shape(_HIDDEN))
    dL = None if _PROJECTION not in targets else g.new_zeros(plan.shape(_PROJECTION))
    db = None if _BIAS not in targets else g.new_zeros(plan.shape(_BIAS))
    src, dst = plan.graph.edge_src, plan.graph.edge_dst
    for lo, hi in _sections(plan.graph, plan.chunk_size):
        dw, _ = plan.conv_tile(_HIDDEN, g, x, y[lo:hi], src[lo:hi], dst[lo:hi])
        if dh is not None:
            dh[lo:hi].copy_(_mm(dw, projection.transpose(0, 1), None, plan.use_triton))
        if dL is not None:
            dL.add_(_mm(hidden[lo:hi].transpose(0, 1), dw, None, plan.use_triton))
        if db is not None:
            db.add_(dw.sum(0))
    return dh, dL, db


def _partial_operands(operands, which, other, grad):
    values = list(operands)
    values[which], values[other] = grad, None
    if which in _RADIAL or other in _RADIAL:
        values[_BIAS] = None
    elif which == _BIAS or other == _BIAS:
        values[_HIDDEN] = values[_PROJECTION] = None
    return values


class _Partial(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, which, *operands):
        ctx.plan, ctx.which = plan, which
        # Saved edge tensors also enforce PyTorch's normal graph-mutation/version contract.
        ctx.save_for_backward(plan.graph.edge_src, plan.graph.edge_dst, *operands)
        return _evaluate(plan, which, operands)

    @staticmethod
    def backward(ctx, grad):
        which = ctx.which
        operands = ctx.saved_tensors[2:]
        need = ctx.needs_input_grad[2:]
        result = [None] * 6
        if which in _CONVOLUTION:
            targets = tuple(i for i in (*_RADIAL, _BIAS) if need[i])
            if targets:
                filled = list(operands[:5])
                filled[which] = grad
                result[3:] = _RadialAdjoints.apply(ctx.plan, targets, *filled)
            for other in _CONVOLUTION:
                if need[other]:
                    args = _partial_operands(operands, which, other, grad)
                    result[other] = _Partial.apply(ctx.plan, other, *args)
            return None, None, *result
        for other, needed in enumerate(need):
            # The bias contribution omits H and L. Its mixed derivatives with them are zero.
            if not needed or (which == _BIAS and other in _RADIAL) or (other == _BIAS and which in _RADIAL):
                continue
            args = _partial_operands(operands, which, other, grad)
            result[other] = _Partial.apply(ctx.plan, other, *args)
        return None, None, *result


class _RadialAdjoints(torch.autograd.Function):
    @staticmethod
    def forward(ctx, plan, targets, g, x, y, hidden, projection):
        ctx.plan = plan
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(plan.graph.edge_src, plan.graph.edge_dst, g, x, y, hidden, projection)
        return _evaluate_radial_adjoints(plan, g, x, y, hidden, projection, targets)

    @staticmethod
    def backward(ctx, *cotangents):
        operands = (*ctx.saved_tensors[2:], None)
        results = []
        for other, need in enumerate(ctx.needs_input_grad[2:]):
            result = None
            if need:
                for which, grad in zip((*_RADIAL, _BIAS), cotangents):
                    if grad is None or which == other or (which == _BIAS and other in _RADIAL):
                        continue
                    args = _partial_operands(operands, which, other, grad)
                    term = _Partial.apply(ctx.plan, other, *args)
                    result = term if result is None else result + term
            results.append(result)
        return None, None, *results


class TensorProductConvRadial(torch.nn.Module):
    r"""Tensor product convolution with an external radial last layer.

    TensorProductConvRadial(conv)(x, edge_attr, h, L, bias, graph=graph)
    equals conv(x, edge_attr, h @ L + bias, graph=graph). The existing
    convolution supplies UVU paths and normalization. L has shape
    [H, conv.weight_numel], and optional bias has shape [conv.weight_numel].
    Both can be optimizer-owned parameters upstream.

    chunk_size bounds the number of edge rows in each weight or adjoint tile.
    For supported CUDA shapes the node kernels evaluate the radial contraction
    inline using IEEE FP32 dot or explicit FP64 FMA. Edge and radial adjoints
    use bounded tiles. CPU uses folded operators.
    """

    def __init__(self, conv, *, chunk_size=_DEFAULT_TILE):
        super().__init__()
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if conv.internal_weights or conv.shared_weights:
            raise ValueError("radial convolution needs external per-edge weights")
        self.conv = conv
        self.chunk_size = chunk_size
        self._base_ir = lower_tensor_product(conv.tp)
        self._ir = self._base_ir.with_scale(conv.edge_scale)
        self._groups = {}
        self.last_impl = None

    def forward(self, x, edge_attr, h, L, bias=None, edge_src=None, edge_dst=None, graph=None):
        if graph is None:
            if edge_src is None or edge_dst is None:
                raise ValueError("edge_src and edge_dst (or a graph) are required")
            graph = Graph(edge_src, edge_dst, x.shape[0])
        elif edge_src is not None or edge_dst is not None:
            raise ValueError("supply either graph or edge_src and edge_dst")
        if self._ir.scale != self.conv.edge_scale:
            self._ir = self._base_ir.with_scale(self.conv.edge_scale)
            self._groups = {}
        ir = self._ir
        # Synchronize cached edge metadata before consuming a reused mutable graph.
        _ = graph.revision
        if h.ndim != 2 or h.shape[0] != graph.num_edges or h.shape[1] == 0:
            raise ValueError("h must have shape [num_edges, H] with positive H")
        shapes = ((graph.num_nodes, ir.dim_in1), (graph.num_edges, ir.dim_in2), (h.shape[1], ir.weight_numel))
        for name, value, shape in zip(("x", "edge_attr", "L"), (x, edge_attr, L), shapes):
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {tuple(value.shape)}")
        if bias is not None and bias.shape != (ir.weight_numel,):
            raise ValueError(f"bias must have shape {(ir.weight_numel,)}")
        inputs = (edge_attr, h, L, bias)
        if graph.device != x.device or any(v.device != x.device or v.dtype != x.dtype for v in inputs if v is not None):
            raise ValueError("inputs and graph must share a device and floating tensors must share a dtype")
        if x.dtype not in (torch.float32, torch.float64):
            raise TypeError("radial convolution accepts float32 or float64 tensors")
        # Split every multi-edge input, including small graphs, so a tile never has E rows.
        size = min(self.chunk_size, max(1, graph.num_edges - 1))
        plan = _Plan(ir, graph, size, h.shape[1], x.dtype, self._groups)
        self.last_impl = "triton-inline" if plan.inline_nodes else "triton-tiled" if plan.use_triton else "folded-tiled"
        return _Partial.apply(plan, _NODE_OUTPUT, None, x, edge_attr, h, L, bias)
