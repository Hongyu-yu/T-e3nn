from typing import List, Optional, Tuple, Union

import torch

from te3nn.kernels import dispatch
from te3nn.kernels.graph import Graph, _dynamo_compiling, _size_differs
from te3nn.util._autocast import _active_autocast_dtype
from .._decoupled import DecoupledTensorProduct, DIrrep, DIrreps
from ._tensor_product import TensorProduct


def _check_chunk_size(chunk_size) -> Optional[int]:
    """``None`` or a positive Python int (numpy and other `numbers.Integral` values are accepted)."""
    return dispatch.check_chunk_size(chunk_size)


def _edge_index(name: str, index: torch.Tensor) -> torch.Tensor:
    """Edge indices as int64 (one cast here, so every backend sees the same dtype); non-integer tensors raise."""
    if not isinstance(index, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(index).__name__}")
    if index.dtype == torch.int64:
        return index
    if index.dtype == torch.bool or index.is_floating_point() or index.is_complex():
        raise TypeError(f"{name} must be an integer tensor (int64, or int32 which is converted), got {index.dtype}")
    return index.to(torch.int64)


def _check_edge_scale(edge_scale) -> float:
    return float(edge_scale)


# backends that never evaluate the front-end TensorProduct (only its instructions, normalization and weight layout)
_FRONT_END_FREE = ("folded", "triton", "luna", "oeq", "fastest")


def _is_decoupled(irreps) -> bool:
    """`DIrreps`, a `DIrrep` or a string in the ``l p | lam t`` syntax (contains ``|``)."""
    return isinstance(irreps, (DIrreps, DIrrep)) or (isinstance(irreps, str) and "|" in irreps)


class TensorProductConv(torch.nn.Module):
    r"""Graph convolution with a tensor product on every edge.

    .. math::

        \mathrm{out}[n] = s \sum_{e:\, \mathrm{dst}_e = n} \mathrm{TP}(x[\mathrm{src}_e], y_e, w_e)

    with ``s = edge_scale`` (e.g. ``1 / sqrt(avg_num_neighbors)``). The front end (selection rules including time
    reversal, normalization, weight layout) is built from the same arguments and kept as ``self.tp``:

    * an `te3nn.o3.TensorProduct` for `te3nn.o3.Irreps` ``(l, p, t)``, the SOC group :math:`O(3) \times Z_2^T`;
    * an `te3nn.o3.DecoupledTensorProduct` when the irreps are `te3nn.o3.DIrreps` ``(l, p | lam, t)`` (or strings
      containing ``|``), the no-SOC group :math:`O(3)_\mathrm{lattice} \times O(3)_\mathrm{spin}`.

    The numerical work is delegated to a kernel backend:

    * ``"codegen"``: ``self.tp`` itself between a gather and an ``index_add`` (reference implementation). For a
      decoupled problem this is the front-end module's reference einsum (one per path); like any front end it
      materializes the ``[num_edges, irreps_out.dim]`` messages, so use ``"folded"`` beyond small problems;
    * ``"folded"``: the S-form operators of `te3nn.kernels.ops` (no ``[num_edges, irreps_out.dim]`` tensor is ever
      created, derivatives of any order), lowered with the coupling bodies of the group: ``wigner_3j`` for
      ``(l, p, t)``, ``kron(wigner_3j, wigner_3j)`` (`te3nn.o3.decoupled_clebsch_gordan`) for ``(l, p | lam, t)``.
      Only ``uvu`` instructions with per-edge weights (``shared_weights=False, internal_weights=False``). Since
      this backend never evaluates the front end, an `te3nn.o3.TensorProduct` front end is generated without einsum
      optimization (``_optimize_einsums=False``, faster to build); its instructions, normalization, weight layout and
      state dict are those of the ``"codegen"`` front end, so checkpoints are interchangeable between backends;
    * ``"triton"``: the same S-form operators on generated Triton kernels (`te3nn.kernels.backends.triton`, needs
      triton) for problems whose edge blocks all have multiplicity 1 (other problems use the folded kernels). CUDA /
      ROCm / XPU tensors run the compiled kernels; CPU tensors run the Triton interpreter under ``TRITON_INTERPRET=1``
      (tests only) and the folded kernels otherwise. For standard no-SOC problems with lattice and spin degrees at
      most two, spin degree two selects factorized CG contractions. Smaller spin degrees keep the Kronecker kernels
      for expanded edges. ``TE3NN_TRITON_NOSOC=kron`` or ``factorized`` selects the expanded-edge implementation at
      construction. Separate lattice and spin factors always use factorized contractions, including the CPU fallback.
      Like ``"folded"``, this backend never evaluates the front end;
    * ``"luna"`` / ``"oeq"`` (opt-in): LunaEquivariance / OpenEquivariance on the label-erased problem, verified in
      float64 against the folded kernels before first use (`te3nn.kernels.backends.external`: CUDA sm_80+ only, eager
      only (a graph break under ``torch.compile``), derivatives up to the verified order; install the libraries with
      ``pip install --no-deps``);
    * ``"fastest"`` (opt-in): measures ``"folded"``, ``"triton"`` (and the external libraries with
      ``TE3NN_ALLOW_EXTERNAL=1``) on the first call per device, dtype and size bucket, and runs the fastest one that
      agrees with ``"folded"``; the decision is cached (``TE3NN_TUNE_DIR``) and ``conv.selected_backend`` reports it
      (`te3nn.kernels.dispatch`);
    * ``"auto"`` (default): selects the fastest native backend available for the problem in the order
      ``("triton", "folded", "codegen")`` (native Triton S-form kernels on CUDA sm>=80 / ROCm / XPU; automatic
      ``"folded"`` fallback on CPU, V100 sm_70 or installations without Triton; ``"codegen"`` for unsupported
      non-UVU, shared-weight, or half-precision ``float16``/``bfloat16`` inputs).

    The resolved backend is available as ``conv.backend``; ``conv.last_impl`` says which implementation the last call
    used (``"triton"``, ``"interpreter"`` or ``"folded"`` for the triton backend, the selected backend's for
    ``"fastest"``, else the backend name) and ``conv.fallback_reason`` why the triton backend ran the folded kernels
    (problem outside the kernels' scope, CPU tensors, an NVIDIA GPU older than sm_80, which
    ``TE3NN_TRITON_ALLOW_SM70=1`` opts in for sm_7x; empty otherwise, ``None`` for other backends).

    Assigning ``conv.edge_scale`` or ``conv.chunk_size`` rebuilds the backend runner (the scale is part of the kernel
    coefficients). Differentiation: `torch.autograd` to any order on every backend; the functorch transforms
    (``torch.func.grad``, ``jacrev``, ...) only with ``"codegen"``. The module cannot be scripted with TorchScript
    (use ``torch.export`` / AOTInductor or ``torch.compile``).

    Parameters
    ----------
    irreps_in1, irreps_in2, irreps_out, instructions
        as for `te3nn.o3.TensorProduct`, or for `te3nn.o3.DecoupledTensorProduct` with `te3nn.o3.DIrreps`
        (``irreps_in1`` lives on the nodes, ``irreps_in2`` on the edges)
    shared_weights, internal_weights : bool
        as for `te3nn.o3.TensorProduct`; default: per-edge external weights
    backend : str
        ``"auto"``, ``"codegen"``, ``"folded"``, ``"triton"``, ``"luna"``, ``"oeq"`` or ``"fastest"``; an explicitly
        requested backend that cannot run the problem raises
    chunk_size : int, optional
        number of edges per chunk for streaming backends (``None``: backend default)
    edge_scale : float
        constant factor applied to the result (folded into the path coefficients by the folded and triton backends)
    irrep_normalization, path_normalization : str, optional
        as for `te3nn.o3.TensorProduct`

    Examples
    --------
    >>> conv = TensorProductConv("4x0e + 4x1o", "0e + 1o", "4x0e + 4x1o", [
    ...     (0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 0, "uvu", True)])
    >>> conv.backend in ("triton", "folded")
    True
    >>> x = conv.irreps_in1.randn(5, -1)
    >>> src, dst = torch.tensor([0, 1, 2, 3]), torch.tensor([1, 2, 3, 4])
    >>> y, w = conv.irreps_in2.randn(4, -1), torch.randn(4, conv.weight_numel)
    >>> conv(x, y, w, src, dst).shape
    torch.Size([5, 16])

    A no-SOC convolution: spin-dependent node features and bond (x) spin edge attributes ``Y^l(r) (x) Y^lam(s)``

    >>> conv = TensorProductConv("2x0e|0e + 2x0e|1o", "0e|0e + 1o|1o", "2x0e|0e + 2x1o|1o + 2x1o|0e", [
    ...     (0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 1, 2, "uvu", True)], backend="folded")
    >>> type(conv.tp).__name__, conv.backend
    ('DecoupledTensorProduct', 'folded')
    >>> x, y, w = conv.irreps_in1.randn(5, -1), conv.irreps_in2.randn(4, -1), torch.randn(4, conv.weight_numel)
    >>> conv(x, y, w, src, dst).shape
    torch.Size([5, 26])
    """

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out,
        instructions: List[tuple],
        shared_weights: bool = False,
        internal_weights: bool = False,
        backend: str = "auto",
        chunk_size: Optional[int] = None,
        edge_scale: float = 1.0,
        irrep_normalization: Optional[str] = None,
        path_normalization: Optional[str] = None,
    ):
        super().__init__()
        chunk_size = _check_chunk_size(chunk_size)
        kwargs = dict(
            irrep_normalization=irrep_normalization,
            path_normalization=path_normalization,
            internal_weights=internal_weights,
            shared_weights=shared_weights,
        )
        resolved_hint = dispatch.resolve_backend(backend)
        will_use_kernel = resolved_hint in _FRONT_END_FREE and (
            backend != "auto"
            or (
                not shared_weights
                and not internal_weights
                and all(len(ins) >= 5 and ins[3] == "uvu" and ins[4] for ins in instructions)
            )
        )
        if any(_is_decoupled(irreps) for irreps in (irreps_in1, irreps_in2, irreps_out)):
            tp = DecoupledTensorProduct(
                irreps_in1,
                irreps_in2,
                irreps_out,
                instructions,
                _defer_cg=resolved_hint == "triton" and will_use_kernel,
                **kwargs,
            )
        else:
            if will_use_kernel or backend == "codegen":
                kwargs["backend"] = "codegen"
            if will_use_kernel:  # The kernel runner uses the front end's instructions without evaluating its einsums.
                kwargs["_optimize_einsums"] = False
            tp = TensorProduct(irreps_in1, irreps_in2, irreps_out, instructions, **kwargs)
        self._setup(tp, backend, chunk_size, edge_scale)

    @classmethod
    def from_tensor_product(
        cls,
        tp: Union[TensorProduct, DecoupledTensorProduct],
        backend: str = "auto",
        edge_scale: float = 1.0,
        chunk_size: Optional[int] = None,
    ) -> "TensorProductConv":
        """Wrap an existing `te3nn.o3.TensorProduct` or `te3nn.o3.DecoupledTensorProduct` (shared, not copied: same
        weights and buffers)."""
        if not isinstance(tp, (TensorProduct, DecoupledTensorProduct)):
            raise TypeError(f"expected an te3nn.o3.TensorProduct or te3nn.o3.DecoupledTensorProduct, got {type(tp).__name__}")
        self = cls.__new__(cls)
        torch.nn.Module.__init__(self)
        self._setup(tp, backend, chunk_size, edge_scale)
        return self

    def _setup(
        self, tp: Union[TensorProduct, DecoupledTensorProduct], backend: str, chunk_size: Optional[int], edge_scale: float
    ) -> None:
        chunk_size = _check_chunk_size(chunk_size)
        self.tp = tp
        self.irreps_in1 = tp.irreps_in1
        self.irreps_in2 = tp.irreps_in2
        self.irreps_out = tp.irreps_out
        # plain ints for forward(): reading Irreps there makes dynamo guard on Irrep (a tuple without __len__)
        self._in1_dim = tp.irreps_in1.dim
        self._in2_dim = tp.irreps_in2.dim
        self.instructions = tp.instructions
        self.weight_numel = tp.weight_numel
        self.shared_weights = tp.shared_weights
        self.internal_weights = tp.internal_weights
        self._edge_scale = _check_edge_scale(edge_scale)
        self._chunk_size = chunk_size
        self.requested_backend = backend
        self._build_runner()

    def _build_runner(self) -> None:
        self.backend, self._runner = dispatch.create_runner(
            self.requested_backend, self.tp, edge_scale=self._edge_scale, chunk_size=self._chunk_size
        )

    @property
    def edge_scale(self) -> float:
        """Constant factor of the convolution; assigning it rebuilds the backend runner."""
        return self._edge_scale

    @edge_scale.setter
    def edge_scale(self, value) -> None:
        self._edge_scale = _check_edge_scale(value)
        self._build_runner()

    @property
    def chunk_size(self) -> Optional[int]:
        """Edges per chunk of the streaming backends; assigning it rebuilds the backend runner."""
        return self._chunk_size

    @chunk_size.setter
    def chunk_size(self, value) -> None:
        self._chunk_size = _check_chunk_size(value)
        self._build_runner()

    def __setstate__(self, state):
        state = dict(state)
        for name in ("edge_scale", "chunk_size"):  # modules pickled while these were plain attributes
            if name in state and "_" + name not in state:
                state["_" + name] = state.pop(name)
        super().__setstate__(state)

    def forward(
        self,
        x: torch.Tensor,
        edge_attr: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        weight: Optional[torch.Tensor] = None,
        edge_src: Optional[torch.Tensor] = None,
        edge_dst: Optional[torch.Tensor] = None,
        graph: Optional[Graph] = None,
    ) -> torch.Tensor:
        r"""Evaluate the convolution.

        Parameters
        ----------
        x : `torch.Tensor`
            node features ``[num_nodes, irreps_in1.dim]``
        edge_attr : `torch.Tensor` or tuple of `torch.Tensor`
            edge features ``[num_edges, irreps_in2.dim]``. For no-SOC Triton convolutions a pair of
            degree-major spherical harmonic tensors ``(lattice, spin)`` is also accepted. Each factor's
            degree ``j`` starts at column ``j**2`` and has width ``2*j+1``. The total widths are
            ``(lmax+1)**2`` and ``(lammax+1)**2`` from the edge irreps. Repeated product blocks share the same
            factor columns. Use expanded edges to supply distinct values to such blocks.
        weight : `torch.Tensor`, optional
            ``[num_edges, weight_numel]`` (``[weight_numel]`` with shared weights, ``None`` with internal weights)
        edge_src, edge_dst : `torch.Tensor`, optional
            integer ``[num_edges]`` (int64; other integer dtypes such as int32 are converted once, here); taken from
            ``graph`` when omitted
        graph : `te3nn.kernels.Graph`, optional
            graph shared by several layers; must describe ``num_nodes = x.shape[0]`` nodes and the same edges. Backends
            that need CSR views (``"triton"``) reuse its cached views, or build a `te3nn.kernels.Graph` when omitted

        Returns
        -------
        `torch.Tensor`
            ``edge_scale * index_add(0, edge_dst, tp(x[edge_src], edge_attr, weight))``, shape
            ``[num_nodes, irreps_out.dim]``
        """
        if graph is not None:
            if edge_src is None:
                edge_src = graph.edge_src
            if edge_dst is None:
                edge_dst = graph.edge_dst
            if graph.num_nodes != x.shape[0]:
                raise ValueError(f"graph.num_nodes={graph.num_nodes} but x has {x.shape[0]} rows")
        if edge_src is None or edge_dst is None:
            raise ValueError("edge_src and edge_dst (or a graph) are required")
        edge_src, edge_dst = _edge_index("edge_src", edge_src), _edge_index("edge_dst", edge_dst)
        # Feature widths: while dynamo traces this code a symbolic width looks like an int and may be one that cannot be
        # guarded (sizes of tensors dynamo treats as constants), so the operators check them instead: the folded and
        # triton fake implementations (`te3nn.kernels.graph._size_differs`) and the codegen front end's own checks.
        check_widths = not _dynamo_compiling()
        if x.dim() != 2 or (check_widths and _size_differs(x.shape[1], self._in1_dim)):
            raise ValueError(f"x must have shape [num_nodes, {self._in1_dim}], got {tuple(x.shape)}")
        if isinstance(edge_attr, tuple):
            if self.backend != "triton" or self._runner.nosoc_edge_widths is None:
                raise ValueError("dual no-SOC edge factors require a supported Triton convolution")
            if len(edge_attr) != 2 or not all(isinstance(t, torch.Tensor) for t in edge_attr):
                raise TypeError("edge_attr must be a (lattice, spin) tensor pair")
            for factor, width in zip(edge_attr, self._runner.nosoc_edge_widths):
                if factor.dim() != 2 or (check_widths and _size_differs(factor.shape[1], width)):
                    raise ValueError(f"edge factor must have shape [num_edges, {width}], got {tuple(factor.shape)}")
            if edge_attr[0].shape[0] != edge_attr[1].shape[0]:
                raise ValueError("lattice and spin edge factors must have the same number of rows")
            num_edges = edge_attr[0].shape[0]
        else:
            if edge_attr.dim() != 2 or (check_widths and _size_differs(edge_attr.shape[1], self._in2_dim)):
                raise ValueError(f"edge_attr must have shape [num_edges, {self._in2_dim}], got {tuple(edge_attr.shape)}")
            num_edges = edge_attr.shape[0]
        if edge_src.shape != (num_edges,) or edge_dst.shape != (num_edges,):
            raise ValueError("edge_src and edge_dst must have shape [num_edges]")
        if self.requested_backend == "auto" and self.backend == "triton" and not isinstance(edge_attr, tuple):
            reduced_autocast = (
                x.dtype == torch.float32
                and _active_autocast_dtype(x) in (torch.float16, torch.bfloat16)
                and (x.device.type != "cpu" or self._runner.impl_for(x.device) == "interpreter")
            )
            if reduced_autocast or (x.is_floating_point() and x.dtype not in (torch.float32, torch.float64)):
                if check_widths:
                    self._runner.last_impl = "codegen"
                    self._runner.fallback_reason = (
                        "the triton backend does not support reduced-precision autocast"
                        if reduced_autocast
                        else f"the triton backend supports float32 and float64 inputs, got {x.dtype}"
                    )
                    self._runner.last_nosoc_variant = None
                    self._runner.last_nosoc_layout = None
                return dispatch.CodegenRunner(self._edge_scale)(
                    self.tp, x, edge_attr, weight, edge_src, edge_dst, x.shape[0], graph=graph
                )
        return self._runner(self.tp, x, edge_attr, weight, edge_src, edge_dst, x.shape[0], graph=graph)

    @property
    def last_impl(self) -> Optional[str]:
        """Implementation used by the most recent call: ``"triton"``, ``"interpreter"`` or ``"folded"`` for the triton
        backend, the selected runner's for ``"fastest"``, ``"luna"`` / ``"oeq"`` (``"folded"`` on a graph without edges)
        for the external backends (these four: ``None`` before the first call), the backend name otherwise."""
        return getattr(self._runner, "last_impl", self.backend)

    @property
    def selected_backend(self) -> Optional[str]:
        """Backend that ran the most recent call: for ``"fastest"`` the selected candidate (``None`` before the first
        call), else ``conv.backend``."""
        return getattr(self._runner, "selected_backend", self.backend)

    @property
    def triton_config(self):
        """The Triton runner's description of its tile configuration (``conv._runner.triton_config``; for ``"fastest"``
        that of the selected runner), ``None`` for backends without one."""
        return getattr(self._runner, "triton_config", None)

    @property
    def nosoc_variant(self) -> Optional[str]:
        """``"kron"`` or ``"factorized"`` for the last no-SOC Triton call, otherwise ``None``."""
        return getattr(self._runner, "last_nosoc_variant", None)

    @property
    def fallback_reason(self) -> Optional[str]:
        """Why the triton backend runs (or, before the first call, will run) the folded kernels: the reason of the last
        call, ``""`` when it ran Triton kernels or the interpreter; ``None`` for the other backends."""
        return getattr(self._runner, "fallback_reason", None)

    def extra_repr(self) -> str:
        return f"backend={self.backend!r}, edge_scale={self.edge_scale!r}, chunk_size={self.chunk_size!r}"
