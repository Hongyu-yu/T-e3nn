"""LunaEquivariance ``uvu`` convolution (backend ``"luna"``; see `te3nn.kernels.backends.external`).

API facts used here were read from the published ``lunaequivariance-0.2.0-py3-none-any.whl`` (PyPI sha256
``dc3b9a93e9876eecfa5f87cb2ad979d0c09a2e030041f7fdfbfa08f4e9da6b17``) and its documentation (verified 2026-11-12):

* import name ``LunaEquivariance``; ``LunaEquivariance.TensorProductConv(irreps_in1, irreps_in2, irreps_out,
  instructions, in1_var=None, in2_var=None, out_var=None, irrep_normalization=None, path_normalization=None,
  internal_weights=None, shared_weights=None, *, dtype=None, mode=None)`` (``modules/tensorproduct.py``). Weights
  default to shared/internal, so ``uvu`` must pass ``shared_weights=False, internal_weights=False``;
* path normalization copies e3nn 0.6.0 operation by operation (``lunatp/utils/layout.py``): ``"none"``/``"none"``
  gives ``path_weight = sqrt(user_path_weight)``; ``conv.instructions`` holds the normalized weights;
* ``TensorProductConv.create_graph(src, dst, num_nodes=None)`` (alias of ``make_graph``): destinations sorted
  ascending, sources and edge data in the same order. With CUDA tensors and an explicit ``num_nodes`` the order is
  not checked (``lunatp/graph.py``), so the wrapper sorts and permutes the edge data itself;
* ``forward(x, edge_attr, weight=None, *, graph)``; per-edge weights in e3nn's ``[mul1, mul2]`` layout
  (``uvu_conv/kernels/utils.py``: ``weight_offset + edge_channel``), so weights are passed without copies;
* kernels are JIT-compiled with ninja + nvcc on first use and cached in ``LUNAEQ_CACHE_DIR`` (default
  ``$TORCH_EXTENSIONS_DIR/lunaeq``); NVIDIA compute capability >= 8.0; derivatives up to third order (paper
  arXiv:2610.18393, README).

Assumed, not verified (no GPU on the development machine; the first-use float64 probe checks them on the device):
that 0.2.0 differentiates these problems correctly to second and third order; that a graph from ``create_graph``
depends on the edges only (when ``create_graph`` is a static or class method the cached graph is shared by every
build, otherwise each build gets its own); that the module needs no ``.contiguous()`` beyond what is passed here.
"""
import inspect

from . import GraphView, LIBRARY_NORMALIZATION, check_path_weights, distribution_version, edge_order, import_checked
from . import library_instructions, new_token

__all__ = ["NAME", "DISTRIBUTION", "MODULE", "SUPPORTED_VERSIONS", "MAX_ORDER", "import_library", "describe", "Conv"]

NAME = "luna"
DISTRIBUTION = "LunaEquivariance"
MODULE = "LunaEquivariance"
SUPPORTED_VERSIONS = ("0.2.0",)
SUPPORTS_ROCM = False
MAX_ORDER = 3


def import_library(strict: bool = False):
    """Import LunaEquivariance (`te3nn.kernels.backends.external.import_checked`)."""
    return import_checked(NAME, strict=strict)


def describe(library):
    return {
        "distribution": DISTRIBUTION,
        "version": distribution_version(DISTRIBUTION) or getattr(library, "__version__", None),
        "supported_versions": list(SUPPORTED_VERSIONS),
        "module_file": getattr(library, "__file__", None),
    }


def _static_graph_builder(cls) -> bool:
    """``create_graph`` of ``cls`` is a static or class method: its graphs cannot depend on a build."""
    try:
        attribute = inspect.getattr_static(cls, "create_graph")
    except AttributeError:
        return False
    return isinstance(attribute, (staticmethod, classmethod))


class Conv:
    """One LunaEquivariance ``TensorProductConv`` for the erased problem in ``dtype`` on ``device``.

    ``view(edge_src, edge_dst, num_nodes)`` prepares a graph (`te3nn.kernels.backends.external.GraphView`),
    ``run(view, x, edge_attr, weight)`` evaluates the convolution on it (differentiable through the library's
    autograd); ``bind`` combines both for one graph (benchmark adapters).
    """

    name = NAME

    def __init__(self, library, erased, dtype, device):
        self.dtype = dtype
        self.device = device
        self.conv = library.TensorProductConv(
            erased.irreps_in1,
            erased.irreps_in2,
            erased.irreps_out,
            library_instructions(erased),
            internal_weights=False,
            shared_weights=False,
            dtype=dtype,
            **LIBRARY_NORMALIZATION,
        ).to(device)
        self.path_weight_error = check_path_weights(NAME, erased, [ins.path_weight for ins in self.conv.instructions])
        self.weight_numel = int(self.conv.weight_numel)
        self.graph_token = "shared" if _static_graph_builder(type(self.conv)) else new_token(NAME)

    def view(self, edge_src, edge_dst, num_nodes: int) -> GraphView:
        """Edges sorted by destination (stable) and the library's graph of them."""
        order = edge_order(edge_src, edge_dst, num_nodes)
        if order is not None:
            edge_src, edge_dst = edge_src.index_select(0, order), edge_dst.index_select(0, order)
        graph = self.conv.create_graph(edge_src.contiguous(), edge_dst.contiguous(), int(num_nodes))
        return GraphView(order, graph, {"edge_permutation": order is not None, "sorted_by": "dst", "weight_layout": "e3nn"})

    def run(self, view: GraphView, x, edge_attr, weight):
        if view.order is not None:  # inside the differentiable call: gradients return in the caller's edge order
            edge_attr, weight = edge_attr.index_select(0, view.order), weight.index_select(0, view.order)
        return self.conv(x.contiguous(), edge_attr.contiguous(), weight.contiguous(), graph=view.data)

    def bind(self, edge_src, edge_dst, num_nodes: int):
        """``(apply, info)``: ``apply(x, edge_attr, weight)`` on this graph."""
        view = self.view(edge_src, edge_dst, num_nodes)

        def apply(x, edge_attr, weight):
            return self.run(view, x, edge_attr, weight)

        return apply, dict(view.info)

    def describe(self):
        return {"class": type(self.conv).__name__, "dtype": str(self.dtype), "weight_numel": self.weight_numel}
