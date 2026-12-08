r"""Triton backend of the kernel layer (v2 P2): generated S-form kernels for ``uvu`` problems with ``mul2 == 1``.

* `te3nn.kernels.backends.triton.codegen`: one ``@triton.jit`` kernel per (operator, CG body), written to a stable
  cache directory (``$TE3NN_CACHE_DIR``, default ``~/.cache/te3nn/triton``) and imported from there;
* `te3nn.kernels.backends.triton.launch`: path tables, grids and launches (one launch per IR group, output-stationary,
  deterministic, no atomics), tiles sized per operator, dtype and CG body, `TritonConfig` / `set_config`, the variant
  strings that key compile caches, and the device gate (NVIDIA sm_80 or newer; ``TE3NN_TRITON_ALLOW_SM70=1`` opts
  sm_7x in);
* `te3nn.kernels.backends.triton.ops`: the ``te3nn::sform_{a,b,c,d,cd}_triton`` operators (`torch.library.triton_op`)
  with their autograd closure (fused CD kernel in backward);
* `TritonRunner`: the ``"triton"`` backend of `te3nn.o3.TensorProductConv`.

triton is optional: this package imports without it and only the generated kernel modules import triton (lazily, on
first use). The backend is available when triton is installed and torch provides `torch.library.triton_op`.
"""
import importlib.util

import torch

from .launch import (
    ALLOW_SM70_ENV,
    TritonConfig,
    check_support,
    device_support,
    get_config,
    impl_for,
    impl_reason,
    set_config,
    variant,
)
from .runner import TritonRunner

__all__ = [
    "is_available",
    "ALLOW_SM70_ENV",
    "TritonConfig",
    "set_config",
    "get_config",
    "variant",
    "impl_for",
    "impl_reason",
    "device_support",
    "check_support",
    "TritonRunner",
]


def is_available() -> bool:
    """triton is installed and torch has `torch.library.triton_op` / `torch.library.wrap_triton` (torch >= 2.6)."""
    library = getattr(torch, "library", None)
    if library is None or not hasattr(library, "triton_op") or not hasattr(library, "wrap_triton"):
        return False
    try:
        return importlib.util.find_spec("triton") is not None
    except (ImportError, ValueError):
        return False
