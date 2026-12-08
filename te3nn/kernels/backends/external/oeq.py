"""OpenEquivariance convolution (backend ``"oeq"``; see `te3nn.kernels.backends.external`).

API facts used here were read from the ``v0.7.0`` tag of github.com/PASSIONLab/OpenEquivariance (commit ``62aacc4``;
PyPI ships only the sdist ``openequivariance-0.7.0.tar.gz``, sha256
``ee525af8c9ab157e65abdeb3daa14e0e395d7a0f1043ffe0a2e11a2c5f6d0268``; verified 2026-11-12):

* ``openequivariance.TPProblem(irreps_in1, irreps_in2, irreps_out, instructions, in1_var=None, in2_var=None,
  out_var=None, irrep_normalization="component", path_normalization="element", internal_weights=False,
  shared_weights=None, label=None, irrep_dtype=np.float32, weight_dtype=np.float32, layout="mul_ir")``
  (``core/e3nn_lite.py``). Instructions are e3nn 5/6-tuples ``(i_in1, i_in2, i_out, mode, has_weight[, path_weight])``
  (its docstring's 5-tuple without ``mode`` is inaccurate); ``shared_weights=None`` means shared; normalization is
  e3nn's formula, so ``"none"``/``"none"`` gives ``path_weight = sqrt(user_path_weight)``;
* ``openequivariance.TensorProductConv(problem, *, deterministic=False, kahan=False, torch_op=True,
  use_opaque=False)`` (``_torch/TensorProductConv.py``); construction queries ``DeviceProp(0)`` and allocates its
  workspace on ``"cuda"`` (the current device: builds run under ``torch.cuda.device``);
* ``forward(X, Y, W, rows, cols, sender_perm=None)``: ``rows`` are receivers (destinations), ``cols`` senders
  (sources); ``z_i = sum_{(i, j, e)} W_e (x_j (x) y_e)``. The deterministic algorithm needs symmetric directed edges
  sorted row-major by ``(row, col)`` like ``core/ConvolutionBase.py::CoordGraph``, and ``sender_perm`` = the stable
  ``(col, row)`` sort of that order (``CoordGraph.transpose_perm``). The README example computes the permutation
  before sorting; it is only consistent for an already sorted graph, so the wrapper follows ``CoordGraph``. The
  deterministic backward swaps the original endpoint arrays and uses the permutation for edge data. Swapping
  endpoints gives the transposed ordering only when each directed edge has matching reverse multiplicity.
* weights: e3nn order up to ``reorder_weights_from_e3nn`` (a per-path ``[mul1, mul2]`` transpose for ``uvu``), which
  is the identity when every in2 block has multiplicity 1 (all SpinGNN problems; README: "identical to e3nn ...
  uvu problems with multiplicity 1 for all irreps in the second input"). The wrapper tests the reordering on an
  ``arange`` and applies it (differentiably, inside the call) only when it is not the identity;
* the PyTorch extension is either precompiled at install time (needs a CUDA toolkit when building the sdist) or
  JIT-compiled on first import (``OEQ_JIT_EXTENSION=1`` forces JIT; ``torch.utils.cpp_extension`` cache);
  CUDA and HIP.

The deterministic mode is always used: T-e3nn's own kernels are deterministic. Assumed, not verified (no GPU on the
development machine; the first-use float64 probe checks them on the device): numerical agreement and the second- and
third-order autograd chain of 0.7.0 for these problems (the ecosystem survey lists third order), and HIP support.
"""
from . import GraphView, LIBRARY_NORMALIZATION, ExternalBackendUnavailable, check_path_weights, distribution_version
from . import edge_order, import_checked, library_instructions, transpose_permutation

__all__ = ["NAME", "DISTRIBUTION", "MODULE", "SUPPORTED_VERSIONS", "MAX_ORDER", "import_library", "describe", "Conv"]

NAME = "oeq"
DISTRIBUTION = "openequivariance"
MODULE = "openequivariance"
SUPPORTED_VERSIONS = ("0.7.0",)
SUPPORTS_ROCM = True
MAX_ORDER = 3
DETERMINISTIC = True


def import_library(strict: bool = False):
    """Import openequivariance (`te3nn.kernels.backends.external.import_checked`; may JIT-build its extension)."""
    return import_checked(NAME, strict=strict)


def describe(library):
    extension = {}
    for name in ("BUILT_EXTENSION", "USE_PRECOMPILED_EXTENSION"):
        if hasattr(library, name):
            extension[name] = bool(getattr(library, name))
    return {
        "distribution": DISTRIBUTION,
        "version": distribution_version(DISTRIBUTION) or getattr(library, "__version__", None),
        "supported_versions": list(SUPPORTED_VERSIONS),
        "module_file": getattr(library, "__file__", None),
        "extension": extension,
    }


class Conv:
    """One OpenEquivariance ``TensorProductConv`` for the erased problem in ``dtype`` on ``device`` (see
    `te3nn.kernels.backends.external.luna.Conv` for ``view``, ``run`` and ``bind``)."""

    name = NAME
    graph_token = "shared"  # the graph view is index arithmetic only, independent of the build

    def __init__(self, library, erased, dtype, device, deterministic=DETERMINISTIC):
        import numpy
        import torch

        if dtype not in (torch.float32, torch.float64):
            raise ExternalBackendUnavailable(f"openequivariance runs float32 or float64, got {dtype}")
        np_dtype = numpy.float64 if dtype == torch.float64 else numpy.float32
        self.dtype = dtype
        self.device = device
        self.deterministic = deterministic
        self.problem = library.TPProblem(
            erased.irreps_in1,
            erased.irreps_in2,
            erased.irreps_out,
            library_instructions(erased),
            internal_weights=False,
            shared_weights=False,
            irrep_dtype=np_dtype,
            weight_dtype=np_dtype,
            **LIBRARY_NORMALIZATION,
        )
        self.path_weight_error = check_path_weights(NAME, erased, [ins.path_weight for ins in self.problem.instructions])
        self.conv = library.TensorProductConv(self.problem, torch_op=True, deterministic=deterministic)
        self.weight_numel = int(self.conv.weight_numel)
        probe = torch.arange(2 * self.weight_numel, dtype=dtype, device=device).reshape(2, self.weight_numel)
        self.reorder_weights = not torch.equal(self.conv.reorder_weights_from_e3nn(probe, True), probe)

    def view(self, edge_src, edge_dst, num_nodes: int) -> GraphView:
        """Edges sorted by ``(dst, src)`` (stable): ``(rows, cols, sender_perm)``."""
        order = edge_order(edge_src, edge_dst, num_nodes, by_source=True)
        if order is not None:
            edge_src, edge_dst = edge_src.index_select(0, order), edge_dst.index_select(0, order)
        rows, cols = edge_dst.contiguous(), edge_src.contiguous()
        sender_perm = transpose_permutation(rows, cols, num_nodes, require_symmetric=True) if self.deterministic else None
        info = {
            "edge_permutation": order is not None,
            "sorted_by": "dst,src",
            "deterministic": self.deterministic,
            "weight_layout": "reordered" if self.reorder_weights else "e3nn",
        }
        return GraphView(order, (rows, cols, sender_perm), info)

    def run(self, view: GraphView, x, edge_attr, weight):
        if view.order is not None:  # inside the differentiable call: gradients return in the caller's edge order
            edge_attr, weight = edge_attr.index_select(0, view.order), weight.index_select(0, view.order)
        if self.reorder_weights:
            weight = self.conv.reorder_weights_from_e3nn(weight, True)
        rows, cols, sender_perm = view.data
        return self.conv(x.contiguous(), edge_attr.contiguous(), weight.contiguous(), rows, cols, sender_perm)

    def bind(self, edge_src, edge_dst, num_nodes: int):
        """``(apply, info)``: ``apply(x, edge_attr, weight)`` on this graph."""
        view = self.view(edge_src, edge_dst, num_nodes)

        def apply(x, edge_attr, weight):
            return self.run(view, x, edge_attr, weight)

        return apply, dict(view.info)

    def describe(self):
        return {
            "class": type(self.conv).__name__,
            "dtype": str(self.dtype),
            "weight_numel": self.weight_numel,
            "deterministic": self.deterministic,
            "weight_reorder": self.reorder_weights,
        }
