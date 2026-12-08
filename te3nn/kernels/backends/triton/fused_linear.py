"""Block-streamed convolution followed by an equivariant linear map.

The scalar form is the inner product of the final cotangent with
`linear_2(conv(x, y, w))` before bias. It is linear in each of the five
operands (g, x, y, w, L). Each partial evaluates the other four operands in
bounded blocks. Differentiating a partial therefore invokes another partial
without saving the convolution output or constructing its full cotangent.
"""

from collections import defaultdict
import hashlib
from typing import NamedTuple

import torch
from torch.autograd import Function

from te3nn.kernels import ops as folded
from te3nn.kernels.dispatch import check_chunk_size
from te3nn.kernels.graph import Graph
from te3nn.kernels.ir import TPProblemIR, lower_tensor_product
from te3nn.o3._decoupled import DecoupledLinear, DecoupledTensorProduct
from te3nn.o3._linear import Linear
from te3nn.o3._tensor_product._conv import TensorProductConv, _edge_index
from te3nn.util import prod

from . import is_available, launch
from .runner import graph_tensors


__all__ = ["TensorProductConvLinear", "fused_conv_linear"]


class _Path(NamedTuple):
    local: int
    width: int
    angular: int
    out: int
    out_width: int
    weight: int
    coefficient: float
    component: int = 0
    out_angular: int = 0


class _Tile(NamedTuple):
    ir: TPProblemIR
    start: int
    stop: int
    project: tuple
    input_runs: tuple = ()
    weight_runs: tuple = ()


def _state_bodies(tp, ir):
    """Respect CG buffers stored by the codegen reference, including pre-cast rounding."""
    module = getattr(tp, "_compiled_main_left_right", None)
    stored = {}
    if isinstance(tp, DecoupledTensorProduct):
        for path, name in zip(ir.paths, tp._cg_names):
            if path.weight_numel:
                value = getattr(tp, name, None)
                if value is not None:
                    stored[ir.body_keys[path.body]] = value
    else:
        for key in ir.body_keys:
            value = getattr(module, "_w3j_{}_{}_{}".format(*key[1:]), None)
            if value is not None:
                stored[key] = value
    keys, bodies = [], []
    for key, body in zip(ir.body_keys, ir.bodies):
        buffer = stored.get(key)
        if buffer is not None and buffer.device.type != "meta":
            # A CUDA dtype-only transfer can materialize the buffer on CPU. State refresh happens outside forward.
            actual = buffer.detach().to(dtype=torch.float64, device="cpu").contiguous()
            if not torch.equal(actual, body):
                digest = hashlib.sha256(actual.numpy().tobytes()).hexdigest()
                key, body = ("m4-cg", key, digest), actual
        keys.append(key)
        bodies.append(body)
    return keys, bodies


def _partitions(ir, paths, width):
    """Bound block widths while preserving original instruction order and contiguous weights."""
    groups, selected, blocks, size = [], [], set(), 0
    for path in ir.paths:
        if not path.weight_numel:
            continue
        if path.i_out not in paths:
            if selected:
                groups.append(selected)
                selected, blocks, size = [], set(), 0
            continue
        extra = ir.out[path.i_out].size if path.i_out not in blocks else 0
        if selected and size + extra > width:
            groups.append(selected)
            selected, blocks, size = [], set(), 0
        if path.i_out not in blocks:
            blocks.add(path.i_out)
            size += ir.out[path.i_out].size
        selected.append(path)
    if selected:
        groups.append(selected)
    return groups


def _body_family(keys):
    standard = all(key[0] != "m4-cg" for key in keys)
    if not standard:
        # The launch planner groups standard keys by degree and custom keys by dimension.
        # All paths that contribute to an adjoint target must use the same classification.
        keys = [("m4-cg", key, "canonical") if key[0] != "m4-cg" else key for key in keys]
    return keys, standard


def _tiles(ir, body_keys, bodies, linear_paths, block_size):
    for paths in _partitions(ir, linear_paths, block_size):
        first, last = paths[0], paths[-1]
        starts, block_indices, blocks, body_indices, mapped = {}, {}, [], {}, []
        offset = 0
        for path in paths:
            block = ir.out[path.i_out]
            if path.i_out not in block_indices:
                starts[path.i_out] = offset
                block_indices[path.i_out] = len(blocks)
                blocks.append(block._replace(offset=offset))
                offset += block.size
            body_index = body_indices.setdefault(path.body, len(body_indices))
            mapped.append(
                path._replace(
                    i_out=block_indices[path.i_out], body=body_index, weight_offset=path.weight_offset - first.weight_offset
                )
            )
        keys, standard = _body_family([body_keys[i] for i in body_indices])
        block_ir = TPProblemIR(
            ir.in1,
            ir.in2,
            blocks,
            mapped,
            keys,
            [bodies[i] for i in body_indices],
        )
        block_ir._standard_bodies = standard
        projs = tuple(path._replace(local=starts[original]) for original in starts for path in linear_paths.get(original, ()))
        if projs:
            yield _Tile(block_ir, first.weight_offset, last.weight_offset + last.weight_numel, projs)


def _single_block_tiles(ir, body_keys, bodies, index, projection, block_size):
    """Split a single mid irrep over multiplicities, then over components if necessary."""
    out = ir.out[index]
    paths = [p for p in ir.paths if p.i_out == index and p.weight_numel]
    if not paths or not projection:
        return
    keys, standard = _body_family(body_keys)
    if out.size == 1:
        # The scalar evaluator keeps its midpoint and its upstream derivative one-dimensional.
        block = out._replace(offset=0)
        scalar = TPProblemIR(ir.in1, ir.in2, (block,), [p._replace(i_out=0) for p in paths], keys, bodies)
        scalar._standard_bodies = standard
        yield _Tile(scalar, 0, ir.weight_numel, tuple(projection))
        return
    if out.mul == 1:
        # Component slicing changes the CG body's internal dimensions only. These tiles
        # never appear at the public interface and share the original scalar channel map.
        step = min(block_size, max(1, out.dim - 1))
        for c in range(0, out.dim, step):
            count = min(step, out.dim - c)
            tile_bodies = [body[..., c : c + count].contiguous() for body in bodies]
            tile_keys = [("m4-cg", key, c, count) for key in keys]
            block = TPProblemIR(
                ir.in1,
                ir.in2,
                (out._replace(offset=0, dim=count),),
                [p._replace(i_out=0) for p in paths],
                tile_keys,
                tile_bodies,
            )
            project = tuple(p._replace(angular=count, component=c, out_angular=out.dim) for p in projection)
            yield _Tile(block, 0, ir.weight_numel, project)
        return

    step = min(out.mul - 1, max(1, block_size // out.dim))
    for c in range(0, out.mul, step):
        count = min(step, out.mul - c)
        in1, ins, slices, input_blocks = [], [], [], {}
        weight_runs, input_offset, weight_offset = [], 0, 0
        for path in paths:
            if path.i_in1 not in input_blocks:
                ip = ir.in1[path.i_in1]
                input_blocks[path.i_in1] = len(in1)
                in1.append(ip._replace(mul=count, offset=input_offset))
                slices.append((ip.offset + c * ip.dim, count * ip.dim))
                input_offset += count * ip.dim
            v = ir.in2[path.i_in2].mul
            weights = v * count
            weight_runs.append((path.weight_offset + v * c, weights))
            ins.append(
                path._replace(i_in1=input_blocks[path.i_in1], i_out=0, weight_offset=weight_offset, weight_numel=weights)
            )
            weight_offset += weights
        block = TPProblemIR(in1, ir.in2, (out._replace(mul=count, offset=0),), ins, keys, bodies)
        block._standard_bodies = standard
        project = tuple(p._replace(width=count, weight=p.weight + c * p.out_width) for p in projection)
        yield _Tile(block, 0, weight_offset, project, tuple(slices), tuple(weight_runs))


def _read_runs(value, runs):
    parts = [value[:, start : start + width] for start, width in runs]
    return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0] if parts else value


def _add_runs(result, partial, runs):
    start = 0
    for offset, width in runs:
        result[:, offset : offset + width].add_(partial[:, start : start + width])
        start += width


def _angular_slice(value, path):
    return value[:, :, path.component : path.component + path.angular]


def _output_view(g, path, out_slices):
    begin, end = out_slices[path.out]
    width = path.out_angular or path.angular
    view = g[:, begin:end].reshape(g.shape[0], path.out_width, width)
    return _angular_slice(view, path) if path.out_angular else view


def _project(mid, weight, tile, projected):
    """Accumulate compact results while a single convolution block is live."""
    rows = mid.shape[0]
    for path in tile.project:
        local = mid[:, path.local : path.local + path.width * path.angular].reshape(rows, path.width, path.angular)
        linear = weight[..., path.weight : path.weight + path.width * path.out_width].reshape(
            weight.shape[:-1] + (path.width, path.out_width)
        )
        result = torch.matmul(linear.transpose(-1, -2), local)
        if path.out_angular:
            block = projected[path.out].reshape(rows, path.out_width, path.out_angular)
            _angular_slice(block, path).add_(result, alpha=path.coefficient)
        else:
            projected[path.out] = projected[path.out] + path.coefficient * result.reshape(rows, path.out_width * path.angular)


def _unproject(g, weight, tile, out_slices):
    """Build only the active convolution block's cotangent, in sub-IR layout."""
    rows = g.shape[0]
    result = g.new_zeros((rows, tile.ir.dim_out))
    for path in tile.project:
        grad = _output_view(g, path, out_slices)
        linear = weight[..., path.weight : path.weight + path.width * path.out_width].reshape(
            weight.shape[:-1] + (path.width, path.out_width)
        )
        local = torch.matmul(linear, grad).reshape(rows, path.width * path.angular)
        result[:, path.local : path.local + local.shape[-1]].add_(local, alpha=path.coefficient)
    return result


def _linear_adjoint(g, mid, tile, out_slices, result):
    rows = g.shape[0]
    for path in tile.project:
        grad = _output_view(g, path, out_slices)
        block = mid[:, path.local : path.local + path.width * path.angular].reshape(rows, path.width, path.angular)
        if result.ndim == 1 or result.shape[0] == 1:
            # Flatten rows and angular positions so a shared projection has a single output matrix.
            left = block.transpose(0, 1).reshape(path.width, -1)
            right = grad.transpose(1, 2).reshape(rows * path.angular, path.out_width)
            value = (left @ right).reshape(-1)
        else:
            value = torch.bmm(block, grad.transpose(1, 2)).reshape(rows, path.width * path.out_width)
        result[..., path.weight : path.weight + path.width * path.out_width].add_(value, alpha=path.coefficient)


def _scalar_convolution(kind, args, graph, rows, ir):
    """A one-channel scalar midpoint remains a vector even when the final tail widens it."""
    a, b, c = args
    src, dst, dperm, dptr, sperm, sptr = graph
    output = {"a": (rows,), "b": (rows, ir.dim_in1), "c": (src.numel(), ir.dim_in2), "d": (src.numel(), ir.weight_numel)}
    result = a.new_zeros(output[kind])
    if not src.numel():
        return result
    for path in ir.paths:
        x, y = ir.in1[path.i_in1], ir.in2[path.i_in2]
        xi, yi = slice(x.offset, x.offset + x.size), slice(y.offset, y.offset + y.size)
        wi = slice(path.weight_offset, path.weight_offset + path.weight_numel)
        edges = src.numel()
        body = ir.bodies[path.body].reshape(x.dim, y.dim).to(a) * (path.path_weight * ir.scale)
        if kind == "a":
            projected = torch.einsum(
                "ei,ij,evj,ev->e", a[:, xi].index_select(0, src), body, b[:, yi].reshape(edges, y.mul, y.dim), c[:, wi]
            )
            result.add_(torch.segment_reduce(projected.index_select(0, dperm), "sum", offsets=dptr))
            continue
        g = a.index_select(0, dst)
        if kind == "b":
            projected = torch.einsum("e,ij,evj,ev->ei", g, body, b[:, yi].reshape(edges, y.mul, y.dim), c[:, wi])
            result[:, xi].add_(torch.segment_reduce(projected.index_select(0, sperm), "sum", offsets=sptr))
        else:
            xedge = b[:, xi].index_select(0, src)
            if kind == "c":
                projected = torch.einsum("e,ei,ij,ev->evj", g, xedge, body, c[:, wi])
                result[:, yi].add_(projected.reshape(edges, y.size))
            else:
                result[:, wi].copy_(torch.einsum("e,ei,ij,evj->ev", g, xedge, body, c[:, yi].reshape(edges, y.mul, y.dim)))
    return result


def _scalar_project(kind, g, mid, weight, target, tile, out_slices, rows):
    if kind == 0:
        for p in tile.project:
            view = weight[..., p.weight : p.weight + p.out_width]
            for channel in range(p.out_width):
                target[p.out][:, channel].add_(mid * view[..., channel], alpha=p.coefficient)
        return None
    if kind == 4:
        for p in tile.project:
            lo, hi = out_slices[p.out]
            for channel, column in enumerate(range(lo, hi)):
                dw = g[:, column] * mid
                if target.ndim == 1 or target.shape[0] == 1:
                    dw = dw.sum()
                target[..., p.weight + channel].add_(dw, alpha=p.coefficient)
        return None
    upstream = g.new_zeros(rows)
    for p in tile.project:
        lo, hi = out_slices[p.out]
        view = weight[..., p.weight : p.weight + p.out_width]
        for channel, column in enumerate(range(lo, hi)):
            upstream.add_(g[:, column] * view[..., channel], alpha=p.coefficient)
    return upstream


def _convolution(kind, args, graph, num_nodes, tile, impl, chunk):
    if impl == "scalar":
        return _scalar_convolution(kind, args, graph, num_nodes, tile.ir)
    a, b, c = args
    problem = tile.ir.problem
    if impl != "folded":
        from . import ops

        variant = launch.variant(problem, a.device, a.dtype, graph[0].numel(), num_nodes)
        return getattr(ops, "sform_" + kind)(a, b, c, *graph, num_nodes, problem, variant)
    return getattr(folded, "sform_" + kind)(a, b, c, graph[0], graph[1], num_nodes, problem, chunk)


class _Project(Function):
    @staticmethod
    def forward(ctx, part, plan, meta, *args):
        graph, impl, chunk, shapes = meta
        num_nodes = shapes[1][0]
        out_slices, tiles = plan
        ctx.save_for_backward(*args, *graph)
        ctx.part, ctx.plan, ctx.meta = part, plan, (impl, chunk, shapes)
        ctx.set_materialize_grads(False)
        values = list(args)
        values.insert(part, None)
        g, x, y, w, linear = values
        if part == 0:
            projected = [args[0].new_zeros((num_nodes, stop - start)) for start, stop in out_slices]
        else:
            result = args[0].new_zeros(shapes[part])
        for tile in tiles:
            tx = _read_runs(x, tile.input_runs) if x is not None and tile.input_runs else x
            if part == 3:
                tw = None
            else:
                tw = _read_runs(w, tile.weight_runs) if tile.weight_runs else w[:, tile.start : tile.stop]
            if part in (0, 4):
                mid = _convolution("a", (tx, y, tw), graph, num_nodes, tile, impl, chunk)
                if impl == "scalar":
                    _scalar_project(part, g, mid, linear, projected if part == 0 else result, tile, out_slices, num_nodes)
                elif part == 0:
                    _project(mid, linear, tile, projected)
                else:
                    _linear_adjoint(g, mid, tile, out_slices, result)
                continue
            local = (
                _scalar_project(part, g, None, linear, None, tile, out_slices, num_nodes)
                if impl == "scalar"
                else _unproject(g, linear, tile, out_slices)
            )
            if part == 1:
                partial = _convolution("b", (local, y, tw), graph, num_nodes, tile, impl, chunk)
                if tile.input_runs:
                    _add_runs(result, partial, tile.input_runs)
                else:
                    result.add_(partial)
            elif part == 2:
                result.add_(_convolution("c", (local, tx, tw), graph, num_nodes, tile, impl, chunk))
            else:
                partial = _convolution("d", (local, tx, y), graph, num_nodes, tile, impl, chunk)
                if tile.weight_runs:
                    _add_runs(result, partial, tile.weight_runs)
                elif tile.project[0].out_angular:
                    result[:, tile.start : tile.stop].add_(partial)
                else:
                    result[:, tile.start : tile.stop].copy_(partial)
        if part == 0:
            return torch.cat(projected, dim=-1) if projected else args[0].new_empty((num_nodes, 0))
        return result

    @staticmethod
    def backward(ctx, grad):
        if grad is None:
            return (None,) * 7
        saved = ctx.saved_tensors
        operands, graph = list(saved[:4]), saved[4:]
        operands.insert(ctx.part, grad)
        meta = (graph, *ctx.meta)
        result = tuple(
            _Project.apply(part, ctx.plan, meta, *(value for index, value in enumerate(operands) if index != part))
            if needed
            else None
            for part, needed in zip((i for i in range(5) if i != ctx.part), ctx.needs_input_grad[3:])
        )
        return (None, None, None, *result)


class TensorProductConvLinear(torch.nn.Module):
    """Fuse a weighted UVU convolution and its channel-only equivariant tail.

    The original child modules and their state dictionaries are retained under
    `conv` and `linear_2`. The tail may use shared or per-node weights and
    biases. `block_size` bounds the convolution width in features, with whole
    irrep blocks used when possible. A single mid block is sliced by channel
    or by component; a scalar midpoint stays a vector. CUDA uses the convolution's
    Triton backend where supported and otherwise runs the bounded folded contractions.
    """

    def __init__(self, conv, linear_2, *, block_size=1024):
        super().__init__()
        if not isinstance(conv, TensorProductConv) or not isinstance(linear_2, (Linear, DecoupledLinear)):
            raise TypeError("expected TensorProductConv and Linear or DecoupledLinear")
        if conv.irreps_out != linear_2.irreps_in or type(conv.irreps_out) is not type(linear_2.irreps_in):
            raise ValueError("convolution output irreps must equal the entire ordered projection input layout")
        if linear_2.weight.ndim > 1 or linear_2.bias.ndim > 1:
            raise NotImplementedError("tensor-product convolution tails do not support extra Linear feature axes")
        self.conv = conv
        self.linear_2 = linear_2
        self.block_size = check_chunk_size(block_size)
        if self.block_size is None:
            raise ValueError("block_size must be positive")
        self.irreps_in1 = conv.irreps_in1
        self.irreps_in2 = conv.irreps_in2
        self.irreps_out = linear_2.irreps_out
        self.weight_numel = conv.weight_numel
        self.last_impl = None
        self._out_slices = tuple((s.start, s.stop) for s in self.irreps_out.slices())
        paths = defaultdict(list)
        biases = []
        iw = ib = 0
        for ins in linear_2.instructions:
            count = prod(ins.path_shape)
            if ins.i_in == -1:
                biases.append((ins.i_out, ib, count, ins.path_weight))
                ib += count
            elif count:
                in_mul, in_ir = linear_2.irreps_in[ins.i_in]
                out_mul, out_ir = self.irreps_out[ins.i_out]
                if in_ir != out_ir:
                    raise ValueError("a tail connection must preserve the complete irrep")
                paths[ins.i_in].append(_Path(0, in_mul, in_ir.dim, ins.i_out, out_mul, iw, ins.path_weight))
                iw += count
        self._project_paths = dict(paths)
        self._bias_paths = tuple(biases)
        self._refresh_plan()
        self.register_load_state_dict_post_hook(self._state_loaded)

    def _refresh_plan(self):
        ir = lower_tensor_product(self.conv.tp)
        keys, bodies = _state_bodies(self.conv.tp, ir)
        # Keep adjoint columns disjoint and keep the whole mid tensor absent even for a small problem.
        largest = max((block.size for block in ir.out), default=0)
        width = min(self.block_size, max(largest, ir.dim_out - 1))
        nonempty = [i for i, block in enumerate(ir.out) if block.size]
        self._scalar_mid = ir.dim_out == 1
        if len(nonempty) == 1:
            idx = nonempty[0]
            tiles = _single_block_tiles(ir, keys, bodies, idx, self._project_paths.get(idx, ()), self.block_size)
        else:
            tiles = _tiles(ir, keys, bodies, self._project_paths, width)
        self._plan = self._out_slices, tuple(tiles)
        self._scaled_tiles = None
        self._triton_ok = (
            bool(self._plan[1]) and is_available() and all(launch.check_support(tile.ir)[0] for tile in self._plan[1])
        )

    def _scaled_plan(self):
        scale = self.conv.edge_scale
        cached = self._scaled_tiles
        if cached is None or cached[0] != scale:
            tiles = tuple(tile._replace(ir=tile.ir.with_scale(scale)) for tile in self._plan[1])
            for tile in tiles:
                folded.register_problem(tile.ir)
            cached = self._scaled_tiles = scale, tiles
        return self._out_slices, cached[1]

    def __getstate__(self):
        state = super().__getstate__()
        # Registration is process-local, especially for promoted/custom CG buffers.
        state["_scaled_tiles"] = None
        return state

    def _state_loaded(self, _module, _incompatible_keys):
        self._refresh_plan()

    def _apply(self, fn, recurse=True):
        result = torch.nn.Module._apply(self, fn) if recurse else torch.nn.Module._apply(self, fn, recurse=False)
        self._refresh_plan()
        return result

    def _linear_operand(self, name, value, rows):
        tail = self.linear_2
        count = getattr(tail, name + "_numel")
        if value is None:
            if count and not tail.internal_weights:
                raise RuntimeError(f"Linear {name} must be provided when internal_weights=False")
            value = getattr(tail, name)
        shapes = ((count,),) if tail.shared_weights else ((rows, count), (1, count))
        if count and tuple(value.shape) not in shapes:
            if name == "bias" and isinstance(tail, Linear) and tuple(value.shape) == (count,):
                value = value.reshape(1, count)
            else:
                raise ValueError(f"invalid linear_{name} shape {tuple(value.shape)}, expected one of {shapes}")
        return value

    def output_bias(self, x, linear_bias=None):
        """Compact once-per-destination bias, also useful with graph streaming."""
        bias = self._linear_operand("bias", linear_bias, x.shape[0])
        blocks = [x.new_zeros((x.shape[0], stop - start)) for start, stop in self._out_slices]
        for out, offset, n, coefficient in self._bias_paths:
            blocks[out] = blocks[out] + coefficient * bias[..., offset : offset + n]
        return torch.cat(blocks, dim=-1) if blocks else x.new_zeros((x.shape[0], 0))

    def forward(
        self, x, edge_attr, weight=None, edge_src=None, edge_dst=None, graph=None, *, linear_weight=None, linear_bias=None
    ):
        if x.ndim != 2 or x.shape[1] != self.irreps_in1.dim:
            raise ValueError("x must be rank two with the convolution input irreps width")
        if edge_attr.ndim != 2 or edge_attr.shape[1] != self.irreps_in2.dim:
            raise ValueError("edge_attr must be rank two with the edge irreps width")
        rows = x.shape[0]
        if graph is not None:
            if graph.num_nodes != rows:
                raise ValueError("graph.num_nodes must match x")
            edge_src = graph.edge_src if edge_src is None else edge_src
            edge_dst = graph.edge_dst if edge_dst is None else edge_dst
        if edge_src is None or edge_dst is None:
            raise ValueError("edge_src and edge_dst or a graph are required")
        src, dst = _edge_index("edge_src", edge_src), _edge_index("edge_dst", edge_dst)
        edges = edge_attr.shape[0]
        if src.shape != (edges,) or dst.shape != (edges,):
            raise ValueError("edge_src and edge_dst must have one index per edge")
        if src.device != x.device or dst.device != x.device:
            raise ValueError("edge indices must be on the convolution device")
        if weight is None and not self.weight_numel:
            weight = x.new_empty((edges, 0))
        if weight is None or weight.shape != (edges, self.weight_numel):
            raise ValueError("weight must have shape (num_edges, conv.weight_numel)")
        linear = self._linear_operand("weight", linear_weight, rows)
        if linear.numel() == 0 and (linear.device != x.device or linear.dtype != x.dtype):
            linear = x.new_empty(linear.shape)
        if any(t.device != x.device or t.dtype != x.dtype for t in (edge_attr, weight, linear)):
            raise ValueError("the convolution and its projection require a common device and dtype")
        if self._scalar_mid:
            impl = "scalar"
        else:
            impl = launch.impl_reason(x.device)[0] if self._triton_ok and self.conv.backend == "triton" else "folded"
        if graph is None:
            graph = Graph(src, dst, rows)
        graph_args = graph_tensors(graph, src, dst, rows, True, False) if impl != "folded" else (src, dst)
        self.last_impl = impl
        shapes = ((rows, self.irreps_out.dim), x.shape, edge_attr.shape, weight.shape, linear.shape)
        meta = (graph_args, impl, self.conv.chunk_size or 0, shapes)
        output = _Project.apply(0, self._scaled_plan(), meta, x, edge_attr, weight, linear)
        if self._bias_paths:
            return output + self.output_bias(x, linear_bias)
        return output


def fused_conv_linear(
    conv,
    linear_2,
    x,
    edge_attr,
    weight=None,
    edge_src=None,
    edge_dst=None,
    graph=None,
    *,
    block_size=1024,
    linear_weight=None,
    linear_bias=None,
):
    """Convenience form of `TensorProductConvLinear`; reuse a module for repeated calls."""
    return TensorProductConvLinear(conv, linear_2, block_size=block_size)(
        x, edge_attr, weight, edge_src, edge_dst, graph, linear_weight=linear_weight, linear_bias=linear_bias
    )
