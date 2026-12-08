"""Device and batch policy for the Triton standalone tensor product."""

import os

import torch

from . import is_available
from . import tp_launch, tp_ops

_COMPILING = getattr(getattr(torch, "compiler", None), "is_compiling", lambda: False)
_AVAILABLE = is_available()
_FUNCTORCH_ACTIVE = getattr(torch._C, "_are_functorch_transforms_active", lambda: False)
_FUNCTORCH_WRAPPED = getattr(getattr(torch._C, "_functorch", None), "is_functorch_wrapped_tensor", lambda _: False)


def unsupported_reason(x, y, w, *, shared_weights, plain=False, dense=False):
    """Check whether the operands can safely use the native kernels and weight layout."""
    if not _AVAILABLE:
        return "the Triton package and torch.library.triton_op are required"
    # Tracing already handles tensor wrappers via the dispatcher. Eager transforms need differentiable codegen
    # operations because the Triton TP's registered autograd function cannot run under torch.func.
    if not plain and (_FUNCTORCH_ACTIVE() or (not _COMPILING() and any(_FUNCTORCH_WRAPPED(t) for t in (x, y, w)))):
        return "the Triton TP does not support functorch transforms"
    device, dtype = x.device, x.dtype
    if device != y.device or device != w.device or dtype != y.dtype or dtype != w.dtype:
        return "the Triton TP requires one device and dtype for all operands"
    if dtype not in (torch.float32, torch.float64):
        return "the Triton TP supports float32 and float64"
    if device.type == "cpu":
        if os.getenv("TRITON_INTERPRET") != "1" or _COMPILING() or torch.jit.is_tracing():
            return "CPU tensors need eager TRITON_INTERPRET=1 for the Triton TP"
    elif device.type == "cuda":
        if not _COMPILING():
            supported, reason = tp_launch.device_support(device)
            if not supported:
                return reason
    else:
        return "the Triton TP needs a CUDA device"
    if not w.is_contiguous():
        return "the Triton TP requires contiguous e3nn weight storage"
    if not shared_weights and not dense and not _same_batch(x, y, w):
        bx, by, bw = x.shape[:-1], y.shape[:-1], w.shape[:-1]
        if (bx != bw or by != bw) and torch.broadcast_shapes(bx, by, bw) != bw:
            return "the Triton TP requires per-sample weights for every broadcasted batch item"
    return None


def _same_batch(x, y, w):
    """The benchmark's two-dimensional unshared layout, without making shape slices."""
    return w.ndim == x.ndim == y.ndim == 2 and w.shape[0] == x.shape[0] == y.shape[0]


def run_broadcast(problem, dims, shared_weights, x, y, w):
    """Expand non-dense feature batches and restore the output's leading dimensions."""
    dim_x, dim_y, dim_out = dims
    batch_shape = torch.broadcast_shapes(x.shape[:-1], y.shape[:-1], *((w.shape[:-1],) if not shared_weights else ()))
    x = x.expand(batch_shape + (dim_x,)).reshape(-1, dim_x)
    y = y.expand(batch_shape + (dim_y,)).reshape(-1, dim_y)
    if not shared_weights:
        w = w.view(x.shape[0], w.shape[-1])
    return tp_ops.apply(0, x, y, w, problem, parallel_backward=True).reshape(batch_shape + (dim_out,))


def prepare(ir):
    """Prime the standalone launch plan before the first compiler trace."""
    if _AVAILABLE:
        tp_launch.prepare(ir)
