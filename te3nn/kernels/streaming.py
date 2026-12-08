"""Bounded-memory destination-CSR convolution and forces for a frozen MD model."""

from bisect import bisect_right
import operator

import torch

from .graph import Graph


class _Displacement(torch.autograd.Function):
    """Reduce repeated endpoint gradients in stable CSR order without scatter atomics."""

    @staticmethod
    def forward(ctx, positions, graph):
        ctx.save_for_backward(graph.src_perm, graph.src_rowptr, graph.dst_perm, graph.dst_rowptr)
        return positions.index_select(0, graph.edge_src) - positions.index_select(0, graph.edge_dst)

    @staticmethod
    def backward(ctx, grad):
        src, src_ptr, dst, dst_ptr = ctx.saved_tensors
        send = torch.segment_reduce(grad.index_select(0, src), "sum", offsets=src_ptr)
        recv = torch.segment_reduce(grad.index_select(0, dst), "sum", offsets=dst_ptr)
        return send - recv, None


class StreamingConvolution(torch.nn.Module):
    """Evaluate a convolution with tile-local edge attributes and radial weights.

    `edge_features(displacement, edge_ids)` returns (edge_attr, radial_input).
    `radial(radial_input)` returns per-edge TP weights. Both callbacks must be
    deterministic and edge-local. The displacement convention is source minus
    destination, plus the optional Cartesian periodic shift in original edge order.
    `conv` is a TensorProductConv or TensorProductConvLinear with per-edge weights.

    `forward` provides inference. `energy_and_forces` evaluates an additive,
    row-local energy and recomputes only one edge tile at a time for the force.
    Node features are fixed with respect to position. Persistent storage includes
    the input graph and its destination CSR, features, returned node outputs and
    forces. After CSR construction, scratch scales with max_edges and max_nodes.
    The same partition splits even a single high-degree row across edge tiles.
    """

    def __init__(self, conv, edge_features, radial, *, max_edges=8192, max_nodes=1024):
        super().__init__()
        self.conv = conv
        self.edge_features = edge_features
        self.radial = radial
        self.max_edges = operator.index(max_edges)
        self.max_nodes = operator.index(max_nodes)
        if min(self.max_edges, self.max_nodes) < 1:
            raise ValueError("max_edges and max_nodes must be positive")
        if self.base_conv.shared_weights:
            raise ValueError("streaming radial convolution needs per-edge weights")

    @property
    def base_conv(self):
        return self.conv.conv if hasattr(self.conv, "linear_2") else self.conv

    def _blocks(self, graph):
        # Page the CSR offsets so host scratch is bounded even for very large frames.
        rowptr = graph.dst_rowptr
        for page in range(0, graph.num_nodes, self.max_nodes):
            ptr = rowptr[page : page + self.max_nodes + 1].cpu().tolist()
            start = 0
            while start < len(ptr) - 1:
                stop = bisect_right(ptr, ptr[start] + self.max_edges, start + 1) - 1
                stop = max(start + 1, stop)
                yield page + start, page + stop, ptr[start], ptr[stop]
                start = stop

    def _tiles(self, graph, start, stop, first, last):
        # Destination rows occupy the first local IDs. Only sources outside this
        # range need extra IDs, so even long bonds do not allocate graph-sized scratch.
        rows = torch.arange(start, stop, device=graph.device)
        for offset in range(first, last, self.max_edges):
            ids = graph.dst_perm[offset : min(offset + self.max_edges, last)]
            src = graph.edge_src.index_select(0, ids)
            dst = graph.edge_dst.index_select(0, ids) - start
            outside = (src < start) | (src >= stop)
            extra, inverse = torch.unique(src[outside], sorted=True, return_inverse=True)
            nodes = torch.cat((rows, extra))
            local_src = src - start
            local_src[outside] = inverse + rows.numel()
            yield ids, nodes, Graph(local_src, dst, nodes.numel(), validate=False)

    def _tile(self, features, positions, edge_ids, local, rows, shifts, bias):
        if torch.is_grad_enabled() and positions.requires_grad:
            disp = _Displacement.apply(positions, local)
        else:
            disp = positions.index_select(0, local.edge_src) - positions.index_select(0, local.edge_dst)
        if shifts is not None:
            disp = disp + shifts.index_select(0, edge_ids)
        attr, radial_input = self.edge_features(disp, edge_ids)
        weight = self.radial(radial_input)
        if bias is not None:
            return self.conv(features, attr, weight, graph=local, linear_bias=bias)[:rows]
        return self.conv(features, attr, weight, graph=local)[:rows]

    def _bias(self, x):
        if not hasattr(self.conv, "linear_2"):
            return None, None
        tail = self.conv.linear_2
        if not tail.bias_numel:
            return None, None
        # Apply the affine tail bias once per destination, including isolated rows.
        return self.conv.output_bias(x[:1]), torch.zeros_like(tail.bias)

    def _validate(self, x, positions, graph, shifts):
        if not isinstance(graph, Graph) or x.shape != (graph.num_nodes, self.base_conv.irreps_in1.dim):
            raise ValueError("expected node features matching graph and convolution")
        if positions.shape != (graph.num_nodes, 3) or positions.device != x.device or graph.device != x.device:
            raise ValueError("positions, features and graph must share node count and device")
        if shifts is not None and (shifts.shape != (graph.num_edges, 3) or shifts.device != x.device):
            raise ValueError("shifts must have shape [E, 3] on the node device")

    def _output_block(self, x, positions, graph, block, shifts, bias, zero_bias):
        start, stop, _, _ = block
        rows = stop - start
        out = x.new_zeros(rows, self.conv.irreps_out.dim)
        if bias is not None:
            out.add_(bias)
        for ids, nodes, local in self._tiles(graph, *block):
            out.add_(self._tile(x[nodes], positions[nodes], ids, local, rows, shifts, zero_bias))
        return out

    @torch.no_grad()
    def forward(self, x, positions, graph, shifts=None):
        """Return node outputs in original node order."""
        self._validate(x, positions, graph, shifts)
        bias, zero_bias = self._bias(x)
        result = x.new_empty(graph.num_nodes, self.conv.irreps_out.dim)
        for block in self._blocks(graph):
            result[block[0] : block[1]] = self._output_block(x, positions, graph, block, shifts, bias, zero_bias)
        return result

    @torch.no_grad()
    def energy_and_forces(self, x, positions, graph, node_energy, shifts=None):
        """Return the summed node energy and its negative position gradient, without a global tape.

        `node_energy(out)` must return a scalar per node. Its derivative is evaluated
        after *all* contributions to those destination rows have been added. The
        callback can be nonlinear. Force accumulation uses unique node IDs per tile
        and deterministic local gathers in backward.
        """
        self._validate(x, positions, graph, shifts)
        bias, zero_bias = self._bias(x)
        energy = x.new_zeros(())
        forces = torch.zeros_like(positions)
        for block in self._blocks(graph):
            start, stop, _, _ = block
            output = self._output_block(x, positions, graph, block, shifts, bias, zero_bias)
            with torch.enable_grad():
                output.requires_grad_()
                energies = node_energy(output)
                if energies.shape not in ((stop - start,), (stop - start, 1)):
                    raise ValueError("node_energy must return one scalar per destination row")
                term = energies.sum()
                upstream = torch.autograd.grad(term, output, allow_unused=True)[0] if term.requires_grad else None
            energy.add_(term.detach())
            if upstream is None:
                continue
            for ids, nodes, local in self._tiles(graph, *block):
                with torch.enable_grad():
                    coords = positions[nodes].detach().requires_grad_()
                    out = self._tile(x[nodes], coords, ids, local, stop - start, shifts, zero_bias)
                    grad = torch.autograd.grad(out, coords, upstream, allow_unused=True)[0] if out.requires_grad else None
                if grad is not None:
                    forces.index_copy_(0, nodes, forces.index_select(0, nodes) - grad)
        return energy, forces
