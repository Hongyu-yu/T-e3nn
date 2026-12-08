r"""Kernel layer (experimental, v2).

* `te3nn.kernels.ir`: label-free lowering IR (`lower_problem`, `lower_tensor_product`, `erase_labels`) and the
  self-describing problem strings passed to the operators (``ir.problem``, `te3nn.kernels.ir.decode_problem`)
* `te3nn.kernels.graph`: `Graph`, an edge list with lazily built CSR views
* `te3nn.kernels.ops`: S-form operators ``te3nn::sform_{a,b,c,d}`` (`torch.autograd` derivatives of any order)
* `te3nn.kernels.dispatch`: backend registry (``"codegen"``, ``"folded"``, ``"triton"``; ``"auto"`` resolves to
  ``"codegen"``)
* `te3nn.kernels.backends.folded`: pure-PyTorch implementation of the four kernels
* `te3nn.kernels.backends.triton`: generated Triton kernels and the ``te3nn::sform_*_triton`` operators (optional, needs
  triton; imported lazily by the ``"triton"`` backend)

This package only imports torch and leaf modules of e3nn at import time, so that `te3nn.o3` may import it; it never
imports triton.
"""
from . import ir, graph, ops, dispatch, backends
from .graph import Graph
from .ir import TPProblemIR, lower_problem, lower_tensor_product, erase_labels

__all__ = [
    "ir",
    "graph",
    "ops",
    "dispatch",
    "backends",
    "Graph",
    "TPProblemIR",
    "lower_problem",
    "lower_tensor_product",
    "erase_labels",
]
