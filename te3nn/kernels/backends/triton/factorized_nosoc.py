"""Lattice-then-spin contractions for the NoSOC UVU scalar form."""

import threading
import weakref

from ... import ops as _registry
from ...ir import TPProblemIR, problem_key
from . import codegen, launch, nosoc_edge, nosoc_node

VERSION = 2
X, LATTICE, SPIN, WEIGHT, OUTPUT = range(5)
_LOCK = threading.RLock()
_PLANS = {}
_PROBLEM_KEYS = {}


def eligible(ir):
    """The standard lattice-major product CG bodies with one edge irrep per block."""
    return (
        bool(ir.groups)
        and ir.__dict__.get("_standard_bodies", False)
        and all(group.mul2 == 1 for group in ir.groups)
        and all(block.mul <= 1 for block in ir.in2)
        and all(hasattr(block.ir, "lam") for blocks in (ir.in1, ir.in2, ir.out) for block in blocks)
        and all(key[0] == "o3xo3" and max(*key[1], *key[2]) <= 2 for key in ir.body_keys)
    )


def _body_rows(cg, role):
    """Sparse factor rows keyed by a fixed lattice or spin component."""
    rows = [[] for _ in range(cg.shape[role])]
    for a, b, c in cg.nonzero().tolist():
        indices = (a, b, c)
        rows[indices[role]].append((*indices, float(cg[a, b, c])))
    return rows


class Plan:
    """Shared CG factors and lazily generated kernels for a five-slot contraction."""

    def __init__(self, ir):
        from ...ir import body_factors_from_key, dual_edge_layout

        if not eligible(ir):
            raise ValueError("factorized NoSOC supports standard O(3) × O(3) UVU bodies with degrees at most two")
        self.ir = ir
        self.dim_lattice, self.dim_spin, self.edge_offsets = dual_edge_layout(ir)
        self.dim_expanded = ir.dim_in2
        halves = {}
        self.factors = []
        for key in ir.body_keys:
            if key[1] not in halves or key[2] not in halves:
                lattice, spin = body_factors_from_key(key)
                halves.setdefault(key[1], lattice)
                halves.setdefault(key[2], spin)
            self.factors.append((halves[key[1]], halves[key[2]]))
        self._static_node_sources = {}
        self._static_node_launches = {}
        self._static_edge_sources = {}
        self._static_edge_launches = {}
        self._kernel_keys = set()
        weakref.finalize(self, codegen.release, self._kernel_keys)

    def edge_dims(self, edge_layout):
        if edge_layout == "expanded":
            return self.dim_expanded, 0
        if edge_layout == "dual":
            return self.dim_lattice, self.dim_spin
        raise ValueError(f"unknown NoSOC edge layout {edge_layout!r}")


def _forget(key):
    with _LOCK:
        _PLANS.pop(key, None)
        stale = [text for text, value in _PROBLEM_KEYS.items() if value == key]
        for text in stale:
            del _PROBLEM_KEYS[text]


def get_plan(problem):
    """Resolve a registered IR or self-describing problem text, including in a fresh export process."""
    ir = problem if isinstance(problem, TPProblemIR) else None
    key = ir.key if ir is not None else _PROBLEM_KEYS.get(problem)
    if key is None:
        key = problem_key(problem)
    found = _PLANS.get(key)
    if found is None:
        canonical = ir if ir is not None else _registry.get_problem(problem)
        with _LOCK, launch._eager():
            found = _PLANS.get(key)
            if found is None:
                found = Plan(canonical)
                if ir is None:
                    _PLANS[key] = found
    if ir is None and problem not in _PROBLEM_KEYS:
        with _LOCK:
            if len(_PROBLEM_KEYS) >= 4096:
                _PROBLEM_KEYS.clear()
            _PROBLEM_KEYS[problem] = key
    return found


_registry.add_eviction_hook(_forget)


def contract(plan, slot, values, indices, num_nodes, *, edge_layout="expanded", tracing=False):
    """Contract every slot except ``slot`` into an output with that omitted slot's shape.

    Slot order is ``x, edge_lattice, edge_spin, weight, output``. Expanded edge data occupies ``edge_lattice``;
    ``edge_spin`` must then be ``None``. ``indices`` follows the CSR order used by the Triton convolution runner.
    The operation is multilinear, so the same kernel also implements every higher derivative.
    """
    layout = plan.edge_dims(edge_layout)
    dual = edge_layout == "dual"
    if slot not in (X, LATTICE, WEIGHT, OUTPUT) and not (dual and slot == SPIN):
        raise ValueError(f"invalid NoSOC output slot {slot!r} for {edge_layout!r} layout")
    src, dst = indices[:2]
    ir = plan.ir
    template = next(tensor for tensor in values if tensor is not None)
    widths = ir.dim_in1, *layout, ir.weight_numel, ir.dim_out
    rows = num_nodes if slot in (X, OUTPUT) else src.shape[0]
    if rows == 0 or not widths[slot]:
        return template.new_zeros((rows, widths[slot]))
    # Slices of the compact autograd edge operand have unit inner stride but share a wider row.
    # Keep their storage (and data pointer offset); only normalize non-unit component strides.
    tensors = tuple(
        template if tensor is None else tensor if i in (LATTICE, SPIN) and tensor.stride(1) == 1 else tensor.contiguous()
        for i, tensor in enumerate(values)
    )
    strides = tuple(layout[i - 1] if values[i] is None else tensors[i].stride(0) for i in (LATTICE, SPIN))
    if slot in (X, OUTPUT):
        output = template.new_empty((rows, widths[slot]))
        return nosoc_node.contract(plan, slot, dual, tensors, indices, num_nodes, strides, output, tracing)
    return nosoc_edge.contract(plan, slot, tensors, src, dst, strides, dual=dual, tracing=tracing)
