from contextlib import nullcontext
from typing import Optional

import torch


@torch.jit.unused
def _eager_autocast_dtype(feature: torch.Tensor) -> Optional[torch.dtype]:
    device_type = feature.device.type
    if hasattr(torch, "get_autocast_dtype"):
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
    elif feature.is_cuda and torch.is_autocast_enabled():
        return torch.get_autocast_gpu_dtype()
    elif device_type == "cpu" and hasattr(torch, "is_autocast_cpu_enabled") and torch.is_autocast_cpu_enabled():
        return torch.get_autocast_cpu_dtype()
    return None


def _active_autocast_dtype(feature: torch.Tensor) -> Optional[torch.dtype]:
    """Choose one AMP dtype for the entire contraction, including its pointwise operations."""
    if feature.dtype not in (torch.float32, torch.float16, torch.bfloat16) or feature.device.type == "meta":
        return None
    if torch.jit.is_scripting():
        # TorchScript's AMP pass cannot safely evaluate the Python AMP-state queries.
        # An empty FP32 matmul follows the device's AMP policy without allocating tensor storage.
        probe = feature.new_empty((0, 0), dtype=torch.float32)
        dtype = torch.mm(probe, probe).dtype
        if dtype != torch.float32:
            return dtype
        return None
    return _eager_autocast_dtype(feature)


def _disable_autocast(device_type: str):
    if hasattr(torch, "autocast"):
        return torch.autocast(device_type, enabled=False)
    if device_type == "cuda" and hasattr(torch.cuda, "amp"):
        return torch.cuda.amp.autocast(enabled=False)
    return nullcontext()
