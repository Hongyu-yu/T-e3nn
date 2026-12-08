r"""`TritonRunner`: the ``"triton"`` backend of `te3nn.o3.TensorProductConv`."""
import logging
import os
from typing import NamedTuple, Optional, Tuple

import torch
from torch import Tensor

from ... import ops as _p1
from ...graph import Graph, _is_tracing
from ...ir import TPProblemIR, dual_edge_layout, lower_tensor_product
from . import eager, launch, merged, ops, tune

__all__ = ["TritonRunner", "graph_tensors"]

logger = logging.getLogger(__name__)
_LOGGED = set()
_NOSOC_ENV = "TE3NN_TRITON_NOSOC"


class _BoundA(NamedTuple):
    device: torch.device
    dtype: torch.dtype
    edges: int
    nodes: int
    ordered: bool
    epoch: int
    tune_epoch: int
    mode: object
    directory: object
    launch: tuple


def _log_once(reason: str, message: str) -> None:
    if reason not in _LOGGED:
        _LOGGED.add(reason)
        logger.debug(message)


def _sorted_csr(index: Tensor, num_nodes) -> Tuple[Tensor, Tensor]:
    """Traceable stable CSR (no data-dependent branch): ``(perm, rowptr)`` as built by `te3nn.kernels.Graph`."""
    values, perm = torch.sort(index, stable=True)
    rowptr = torch.searchsorted(values, torch.arange(num_nodes + 1, dtype=index.dtype, device=index.device))
    return perm, rowptr


def _matches(graph: Optional[Graph], src: Tensor, dst: Tensor, num_nodes) -> bool:
    return graph is not None and graph.edge_src is src and graph.edge_dst is dst and graph.num_nodes == num_nodes


def graph_tensors(
    graph: Optional[Graph], edge_src: Tensor, edge_dst: Tensor, num_nodes, need_src: bool, tracing: bool
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """``(src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr)`` for the Triton operators.

    Eagerly the CSR views come from ``graph`` (reused when it describes exactly ``edge_src``/``edge_dst``) or from a new
    `Graph` (which validates the indices); while tracing they are recomputed with traceable operations. The src CSR is
    only built when the caller requests it, otherwise two empty tensors are passed.
    """
    if not tracing:
        if not _matches(graph, edge_src, edge_dst, num_nodes):
            graph = Graph(edge_src, edge_dst, num_nodes)
        return graph._triton_tensors(need_src)
    dst_perm, dst_rowptr = _sorted_csr(edge_dst, num_nodes)
    if need_src:
        src_perm, src_rowptr = _sorted_csr(edge_src, num_nodes)
    else:
        src_perm = src_rowptr = edge_src.new_empty((0,))
    return edge_src, edge_dst, dst_perm, dst_rowptr, src_perm, src_rowptr


class TritonRunner:
    r"""S-form convolution on the Triton kernels (``te3nn::sform_a_triton`` and its closure).

    The implementation is chosen per call from the device of the inputs (`te3nn.kernels.backends.triton.launch.impl_reason`)
    and recorded in ``last_impl``, with the reason of a folded fallback in ``fallback_reason`` (empty otherwise):

    * ``"triton"``: CUDA / ROCm / XPU tensors, compiled kernels;
    * ``"interpreter"``: ``TRITON_INTERPRET=1`` (CPU tests); while tracing, the folded kernels are used instead;
    * ``"folded"``: CPU tensors without the interpreter (logged once at debug level), NVIDIA devices older than sm_80
      (unless ``TE3NN_TRITON_ALLOW_SM70=1``), or a problem outside the scope of the Triton kernels (``supported`` is
      false, e.g. in2 multiplicities > 1).

    Before the first call ``fallback_reason`` holds the problem-level reason (empty for a supported problem).
    ``edge_scale`` is folded into the path coefficients; ``chunk_size`` only matters for the folded fallback.

    The operators get the variant of the call's device, dtype and size bucket
    (`te3nn.kernels.backends.triton.launch.variant`: the autotuner's tiles if it selected any, the merge policy), recorded
    in ``last_variant``; ``triton_config`` describes it.

    Standard no-SOC problems with spin degree two use the factorized form by default. Set
    ``TE3NN_TRITON_NOSOC=kron`` or ``factorized`` before construction to select an implementation for expanded edges.
    A pair of degree-major edge factors always uses the factorized form.
    """

    name = "triton"

    def __init__(self, ir: TPProblemIR, chunk_size: Optional[int] = None, nosoc_mode: Optional[str] = None):
        from ...dispatch import check_chunk_size

        self.ir = ir
        self.chunk_size = check_chunk_size(chunk_size)
        self._nosoc_mode = os.environ.get(_NOSOC_ENV, "auto") if nosoc_mode is None else nosoc_mode
        if self._nosoc_mode not in ("auto", "kron", "factorized"):
            raise ValueError(f"{_NOSOC_ENV} must be auto, kron or factorized")
        self._register()

    def _register(self) -> None:
        self.problem = _p1.register_problem(self.ir)
        self._key = self.ir.key
        self.supported, self._problem_reason = launch.check_support(self.ir)
        self.fallback_reason = self._problem_reason
        self._nosoc_mode_metadata()
        self.last_impl: Optional[str] = None
        self.last_nosoc_variant: Optional[str] = None
        self.last_nosoc_layout: Optional[str] = None
        self.last_variant: Optional[str] = None  # variant of the last call on the Triton kernels
        self._last_call = (None, None)  # its (device, dtype)
        self._bound_a = None
        self._device_impl = None
        self._ops = ops
        self._implicit_graph: Tuple[Optional[int], Optional[Graph]] = (None, None)
        if self.supported and not self._factorized_expanded:
            launch.variant(self._key)  # computed now (it hashes the generated sources), never while tracing
        from . import ops as registered_ops

        self._ops = registered_ops

    def _nosoc_mode_metadata(self):
        blocks = self.ir.in1 + self.ir.in2 + self.ir.out
        self._is_nosoc = bool(blocks) and all(hasattr(block.ir, "lam") for block in blocks)
        self._factorized_expanded = False
        self._dual_widths = None
        self._nosoc_version = None
        if not self._is_nosoc:
            return
        from . import factorized_nosoc

        eligible = factorized_nosoc.eligible(self.ir)
        if self._nosoc_mode == "factorized" and not eligible:
            raise ValueError("this no-SOC problem cannot use the factorized Triton kernels")
        if not eligible:
            return
        self._dual_widths = dual_edge_layout(self.ir)[:2]
        self._nosoc_version = factorized_nosoc.VERSION
        spin_two = any(max(key[2]) >= 2 for key in self.ir.body_keys)
        self._factorized_expanded = self._nosoc_mode == "factorized" or (self._nosoc_mode == "auto" and spin_two)

    @classmethod
    def from_tensor_product(cls, tp, edge_scale: float = 1.0, chunk_size: Optional[int] = None) -> "TritonRunner":
        if tp.shared_weights or tp.internal_weights:
            raise NotImplementedError("the triton backend needs shared_weights=False and internal_weights=False")
        return cls(lower_tensor_product(tp).with_scale(edge_scale), chunk_size)

    def impl_for(self, device) -> str:
        """``"triton"``, ``"interpreter"`` or ``"folded"`` for inputs on ``device``."""
        return launch.impl_for(device) if self._factorized_expanded else launch.impl_for(device, self.ir)

    @property
    def nosoc_edge_widths(self) -> Optional[Tuple[int, int]]:
        """Widths of the degree-major edge factors when dual execution is supported."""
        return self._dual_widths

    def _raw_graph_tensors(self, src, dst, num_nodes, need_src, device):
        stream = None
        if device.type == "cuda":
            with launch._device_guard(src, False):
                if torch.cuda.is_current_stream_capturing():
                    # Capture CSR allocations in the graph's pool so replay can outlive the implicit cache entry.
                    # The stable torch operations also work on a capture stream different from the warmup stream.
                    return graph_tensors(None, src, dst, num_nodes, need_src, tracing=True)
                raw_stream = eager._RAW_STREAM
                stream = raw_stream(device.index) if raw_stream is not None else torch.cuda.current_stream(device).cuda_stream
        previous_stream, graph = self._implicit_graph
        if stream != previous_stream or not _matches(graph, src, dst, num_nodes):
            # CSR construction is asynchronous. Reuse it only on the producer stream, and retain one graph at most.
            graph = Graph(src, dst, num_nodes)
            self._implicit_graph = stream, graph
        return graph._triton_tensors(need_src)

    def __call__(self, tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes: int, graph: Optional[Graph] = None):
        if weight is None:
            raise ValueError("the triton backend needs per-edge weights of shape [num_edges, weight_numel]")
        if x.dtype not in (torch.float32, torch.float64):
            raise TypeError(f"the triton backend supports float32 and float64 inputs, got {x.dtype}")
        # plainly eager calls (no tracing, no mode, plain tensors) skip the full tracing check
        dual = isinstance(edge_attr, tuple)
        y, spin = edge_attr if dual else (edge_attr, None)
        if dual and self._dual_widths is None:
            raise ValueError("dual no-SOC edge factors require a supported factorized convolution")
        plain = launch.plain_graph_eager(x, y, weight, spin, edge_src, edge_dst)
        tracing = not plain and (_is_tracing() or launch.is_tracing(x, y, weight, spin, edge_src))
        device = x.device
        factorized = dual or self._factorized_expanded
        if factorized:
            impl, reason = launch.impl_reason(device)
        elif plain and device.type == "cuda":
            impl, reason = self._eager_impl(device)
        else:
            impl, reason = launch.impl_reason(device, self.ir)
        if impl == "interpreter" and tracing:  # the interpreter cannot be traced
            impl, reason = "folded", "the Triton interpreter cannot be traced; the traced program uses the folded kernels"
        if tracing or self.last_impl != impl or self.fallback_reason != reason:
            self.last_impl, self.fallback_reason = impl, reason
        if self._is_nosoc:
            self.last_nosoc_variant = "factorized" if factorized else "kron"
            self.last_nosoc_layout = "dual" if dual else "expanded"
        if impl == "folded":
            if not tracing:
                _log_once("folded:" + reason, f"te3nn triton backend: folded fallback ({reason})")

            if not dual:
                chunk = 0 if self.chunk_size is None else self.chunk_size
                return _p1.sform_a(x, y, weight, edge_src, edge_dst, num_nodes, self.problem, chunk)

        need_src = torch.is_grad_enabled() and (
            any(t is not None and t.requires_grad for t in (x, y, spin, weight)) if factorized else x.requires_grad
        )
        if (
            not need_src
            and not factorized
            and plain
            and self._ops.fast_path_enabled()
            and torch.is_grad_enabled()
            and (y.requires_grad or weight.requires_grad)
        ):
            # The fused edge gradients use source CSR even when x is frozen.
            plan = launch.get_plan(self.problem)
            need_src = plan.bcd_enabled(launch.variant(self._key), device, impl == "interpreter")
        if plain and graph is None and device.type in ("cpu", "cuda"):
            tensors = self._raw_graph_tensors(edge_src, edge_dst, num_nodes, need_src, device)
        else:
            tensors = graph_tensors(graph, edge_src, edge_dst, num_nodes, need_src, tracing)
        if factorized:
            self.last_variant = None
            self._last_call = (device, x.dtype)
            return ops.nosoc_contract(
                4, (x, y, spin, weight, None), tensors, num_nodes, self.problem, self.last_nosoc_layout, self._nosoc_version
            )
        if plain and device.type in ("cuda", "xpu") and impl == "triton" and self._ops.fast_path_enabled():
            variant, plan, resolved, submit = self._bind_a(
                device, x.dtype, y.shape[0], num_nodes, tensors[3].numel() == 2 * num_nodes + 1
            )
            if torch.autograd.profiler._is_profiler_enabled:
                with torch.autograd.profiler.record_function("te3nn::sform_a_triton"):
                    return self._ops._runner_a(x, y, weight, tensors, num_nodes, self.problem, plan, variant, resolved, submit)
            return self._ops._runner_a(x, y, weight, tensors, num_nodes, self.problem, plan, variant, resolved, submit)
        # Symbolic sizes never enter the runner's eager cache.
        variant = launch.variant(self._key, device, x.dtype, y.shape[0], num_nodes, plain=plain)
        if tracing or self.last_variant != variant or self._last_call[0] != device or self._last_call[1] != x.dtype:
            self.last_variant, self._last_call = variant, (device, x.dtype)
        if plain and ops.fast_path_enabled():
            return ops._fast_a(x, y, weight, *tensors, num_nodes, self.problem, variant)
        return ops.sform_a(x, y, weight, *tensors, num_nodes, self.problem, variant)

    def _bind_a(self, device, dtype, num_edges, num_nodes, ordered):
        # An operator's tile selection also depends on the tuner's size bucket,
        # cache location and revision. Only immutable launch metadata is bound.
        mode = tune._env_get(tune._MODE_KEY)
        directory = tune._env_get(tune._DIR_KEY)
        epoch, tune_epoch = launch._VARIANT_EPOCH, tune.EPOCH["n"]
        previous = self._bound_a
        if previous is not None and (
            previous.device == device
            and previous.dtype == dtype
            and previous.edges == num_edges
            and previous.nodes == num_nodes
            and previous.ordered == ordered
            and previous.epoch == epoch
            and previous.tune_epoch == tune_epoch
            and previous.mode == mode
            and previous.directory == directory
        ):
            bound = previous.launch
        else:
            plan = launch.get_plan(self.problem)
            variant = launch.variant(self._key, device, dtype, num_edges, num_nodes, plain=True)
            resolved = (
                plan.resolve("a", dtype, variant, device=device, ordered=ordered, interpret=False)
                if num_edges and num_nodes
                else None
            )
            bound = variant, plan, resolved, launch.bind_static_a(resolved, num_nodes, device)
            self._bound_a = _BoundA(device, dtype, num_edges, num_nodes, ordered, epoch, tune_epoch, mode, directory, bound)
        self.last_variant = bound[0]
        if self._last_call[0] != device or self._last_call[1] != dtype:
            self._last_call = (device, dtype)
        return bound

    def _eager_impl(self, device):
        interpreter = tune._env_get(tune._INTERPRET_KEY)
        sm70 = tune._env_get(tune._SM70_KEY)
        previous = self._device_impl
        if previous is not None and previous[0] == device and previous[1] == interpreter and previous[2] == sm70:
            return previous[3]
        impl = launch.impl_reason(device) if self.supported else ("folded", self._problem_reason)
        self._device_impl = device, interpreter, sm70, impl
        return impl

    @property
    def triton_config(self) -> dict:
        """The configuration of the last Triton call (before the first one: the base variant, float32, no device): the
        variant, the tiles of every launch unit (`te3nn.kernels.backends.triton.tune.describe`) and the merge policy."""
        if self.last_nosoc_variant == "factorized" or (self.last_nosoc_variant is None and self._factorized_expanded):
            return {"nosoc_variant": "factorized", "edge_layout": self.last_nosoc_layout, "version": self._nosoc_version}
        from . import tune

        if self.last_variant is None:
            variant, device, dtype = launch.variant(self._key), None, torch.float32
        else:
            variant, (device, dtype) = self.last_variant, self._last_call
        info = tune.describe(self._key, variant, dtype=dtype, device=device)
        info["merge"] = merged.parse_merge(variant)
        if self._is_nosoc:
            info.update(nosoc_variant="kron", edge_layout="expanded")
        return info

    # pickling: keep the IR (pure data) and re-register it on load, the registries are process-local
    def __getstate__(self):
        return {"ir": self.ir, "chunk_size": self.chunk_size, "nosoc_mode": self._nosoc_mode}

    def __setstate__(self, state):
        self.ir = state["ir"]
        self.chunk_size = state["chunk_size"]
        self._nosoc_mode = state.get("nosoc_mode", "auto")
        self._register()

    def __repr__(self):
        return f"TritonRunner(problem={self._key[:12]}, supported={self.supported}, chunk_size={self.chunk_size!r})"
