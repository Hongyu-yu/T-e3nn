r"""Numerical backends of the kernel layer.

* `te3nn.kernels.backends.folded`: pure-PyTorch folded implementation of the four S-form kernels (any device/dtype).

The ``codegen`` reference backend is the existing `te3nn.o3.TensorProduct`; see `te3nn.kernels.dispatch`.
"""
from .folded import FoldedKernels

__all__ = ["FoldedKernels"]
