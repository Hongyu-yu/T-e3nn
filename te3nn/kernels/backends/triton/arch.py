r"""Architecture profiles of the devices that run the Triton S-form kernels (v2 P3a).

An `ArchProfile` holds what the tile defaults and the autotuner (`te3nn.kernels.backends.triton.tune`) need to know about
a device: the architecture name and family, the warp (wavefront) width, the register file and shared memory limits, the
number of SMs / CUs, whether its float64 units run at the full-rate class (A100, H100, B200, MI200 / MI300) and the
*tile class*, the key of the default tile table that applies to it (`te3nn.kernels.backends.triton.launch.default_tiles`):

* ``"sm_80"`` (A100 / A800 / A30) and ``"sm_90"`` (H100 / H800 / H20): their own tables and static CD support;
* ``"sm_89"`` (Ada) and ``"sm_120"`` (Blackwell): tile tables that split wide CD channel tiles;
* ``"legacy"``: devices without a dedicated table use the P2 defaults.

Profiles are built from a compute capability (`profile_for_capability`) or an AMD ``gfx`` name (`profile_for_gfx`)
alone, without CUDA (testable on CPU), from the static limits of the CUDA / ROCm documentation; `profile_for_device`
completes them with the runtime properties torch reports for an actual device (name, SM count, shared memory, registers,
warp size, L2 size; cached per device). The SM count is only known at run time (``None`` in a static profile).
"""
import logging
import threading
from typing import Dict, NamedTuple, Optional, Tuple

import torch

__all__ = [
    "TILE_CLASSES",
    "ArchProfile",
    "profile_for_capability",
    "profile_for_gfx",
    "generic_profile",
    "profile_for_device",
    "tile_class",
    "device_tile_class",
]

logger = logging.getLogger(__name__)

TILE_CLASSES = ("legacy", "sm_80", "sm_89", "sm_90", "sm_120")
STATIC_NODE_TILES = {
    "sm_89": {"a": (2, 16, 1), "b": (1, 16, 1)},
    "sm_90": {"a": (2, 16, 1), "b": (1, 16, 1)},
    "sm_120": {"a": (2, 16, 1), "b": (1, 16, 1)},
}

KB = 1024


class ArchProfile(NamedTuple):
    """What the Triton launch layer knows about a device architecture.

    Attributes
    ----------
    name : str
        ``"sm_80"``, ``"sm_90"``, ``"gfx942"``, ... ``"cpu"`` or ``"generic"``
    vendor : str
        ``"nvidia"``, ``"amd"``, ``"intel"``, ``"cpu"`` or ``"generic"``
    family : str
        ``"ampere"``, ``"ada"``, ``"hopper"``, ``"blackwell"``, ``"cdna2"``, ``"cdna3"``, ... or ``"generic"``
    tile_class : str
        default tile table (one of `TILE_CLASSES`)
    capability : tuple of int, optional
        NVIDIA compute capability ``(major, minor)``
    warp_size : int
        threads per warp (64 on CDNA wavefronts)
    sm_count : int, optional
        streaming multiprocessors / compute units (runtime only)
    smem_per_sm : int
        shared memory (LDS) per SM / CU in bytes
    smem_per_block : int
        largest shared memory of one program (opt-in) in bytes
    regs_per_sm : int
        32-bit registers per SM / CU
    max_regs_per_thread : int
    max_threads_per_sm : int
    max_blocks_per_sm : int
    fp64_fast : bool
        float64 units of the full-rate class (half the float32 rate or better); informational, no tile depends on it
    device_name : str, optional
        e.g. ``"NVIDIA H100 80GB HBM3"`` (runtime only)
    l2_bytes : int, optional
        L2 cache size (runtime only; sizes the autotuner's cache flush)
    """

    name: str
    vendor: str
    family: str
    tile_class: str
    capability: Optional[Tuple[int, int]] = None
    warp_size: int = 32
    sm_count: Optional[int] = None
    smem_per_sm: int = 48 * KB
    smem_per_block: int = 48 * KB
    regs_per_sm: int = 65536
    max_regs_per_thread: int = 255
    max_threads_per_sm: int = 1024
    max_blocks_per_sm: int = 16
    fp64_fast: bool = False
    device_name: Optional[str] = None
    l2_bytes: Optional[int] = None

    @property
    def max_warps_per_sm(self) -> int:
        return max(1, self.max_threads_per_sm // self.warp_size)

    def occupancy(self, regs_per_thread: int, num_warps: int, smem: int = 0) -> int:
        """Resident warps per SM of a kernel using ``regs_per_thread`` registers, ``num_warps`` warps per program and
        ``smem`` bytes of shared memory (register allocation granularity ignored: an upper bound)."""
        threads = num_warps * self.warp_size
        blocks = self.max_blocks_per_sm
        blocks = min(blocks, self.max_threads_per_sm // max(1, threads))
        if regs_per_thread > 0:
            blocks = min(blocks, self.regs_per_sm // (max(1, regs_per_thread) * threads))
        if smem > 0:
            blocks = min(blocks, self.smem_per_sm // smem)
        return max(0, blocks) * num_warps


# static limits per compute capability (CUDA C programming guide, "Technical Specifications per Compute Capability"):
# (name, family, smem per SM, smem per block (opt-in), max threads per SM, max blocks per SM, full-rate fp64)
_NVIDIA: Dict[Tuple[int, int], Tuple[str, str, int, int, int, int, bool]] = {
    (7, 0): ("sm_70", "volta", 96 * KB, 96 * KB, 2048, 32, True),
    (7, 2): ("sm_72", "volta", 96 * KB, 96 * KB, 2048, 32, False),
    (7, 5): ("sm_75", "turing", 64 * KB, 64 * KB, 1024, 16, False),
    (8, 0): ("sm_80", "ampere", 164 * KB, 163 * KB, 2048, 32, True),  # A100 / A800 / A30
    (8, 6): ("sm_86", "ampere", 100 * KB, 99 * KB, 1536, 16, False),  # RTX 30xx, A10, A40
    (8, 7): ("sm_87", "ampere", 164 * KB, 163 * KB, 1536, 16, False),  # Jetson Orin
    (8, 9): ("sm_89", "ada", 100 * KB, 99 * KB, 1536, 24, False),  # RTX 40xx, L4, L40S
    (9, 0): ("sm_90", "hopper", 228 * KB, 227 * KB, 2048, 32, True),  # H100 / H800 / H20 / GH200
    (10, 0): ("sm_100", "blackwell", 228 * KB, 227 * KB, 2048, 32, True),  # B200 / GB200
    (10, 3): ("sm_103", "blackwell", 228 * KB, 227 * KB, 2048, 32, False),  # B300 / GB300
    (12, 0): ("sm_120", "blackwell", 100 * KB, 99 * KB, 1536, 32, False),  # RTX 50xx, RTX PRO 6000
    (12, 1): ("sm_121", "blackwell", 100 * KB, 99 * KB, 1536, 32, False),  # GB10
}

# the architectures with their own default tile table (`TILE_CLASSES`); every other device keeps the "legacy" table
_TILE_CLASS = {(8, 0): "sm_80", (8, 9): "sm_89", (9, 0): "sm_90", (12, 0): "sm_120"}

# sm_90 parts whose float64 units are cut down to a small fraction of the H100's (vendor datasheets)
_SLOW_FP64_NAMES = ("H800", "H20")

# AMD: (family, LDS per CU, max threads per CU, full-rate fp64, wavefront)
_AMD: Dict[str, Tuple[str, int, int, bool, int]] = {
    "gfx908": ("cdna1", 64 * KB, 2560, True, 64),  # MI100
    "gfx90a": ("cdna2", 64 * KB, 2048, True, 64),  # MI210 / MI250 / MI250X
    "gfx940": ("cdna3", 64 * KB, 2048, True, 64),
    "gfx941": ("cdna3", 64 * KB, 2048, True, 64),
    "gfx942": ("cdna3", 64 * KB, 2048, True, 64),  # MI300X / MI300A / MI325X
    "gfx950": ("cdna4", 160 * KB, 2048, True, 64),  # MI350X / MI355X
}


def tile_class(capability: Optional[Tuple[int, int]]) -> str:
    """Default tile table of an NVIDIA compute capability (``"legacy"`` for anything without its own table)."""
    if capability is None:
        return "legacy"
    return _TILE_CLASS.get((int(capability[0]), int(capability[1])), "legacy")


def generic_profile(name: str = "generic", vendor: str = "generic", warp_size: int = 32) -> ArchProfile:
    """Profile of an unknown device: conservative limits and the legacy tiles."""
    return ArchProfile(name=name, vendor=vendor, family="generic", tile_class="legacy", warp_size=warp_size)


def profile_for_capability(capability, device_name: Optional[str] = None, sm_count: Optional[int] = None) -> ArchProfile:
    """Static profile of an NVIDIA compute capability ``(major, minor)`` (no CUDA needed).

    Unknown capabilities get the limits of the closest known one of the same major version (or generic limits) under
    their own name, and the legacy tiles. ``device_name`` refines the float64 class (H800 and H20 are sm_90 parts with
    cut-down float64 units).
    """
    major, minor = int(capability[0]), int(capability[1])
    known = _NVIDIA.get((major, minor))
    if known is None:
        same_major = sorted(c for c in _NVIDIA if c[0] == major and c[1] <= minor)
        known = _NVIDIA[same_major[-1]] if same_major else None
        name = f"sm_{major}{minor}"
        if known is None:
            return generic_profile(name, "nvidia")._replace(capability=(major, minor), device_name=device_name)
        _, family, smem, smem_block, threads, blocks, fp64 = known
    else:
        name, family, smem, smem_block, threads, blocks, fp64 = known
    if fp64 and device_name and any(part in device_name.upper() for part in _SLOW_FP64_NAMES):
        fp64 = False
    return ArchProfile(
        name=name,
        vendor="nvidia",
        family=family,
        tile_class=tile_class((major, minor)),
        capability=(major, minor),
        warp_size=32,
        sm_count=sm_count,
        smem_per_sm=smem,
        smem_per_block=smem_block,
        regs_per_sm=65536,
        max_regs_per_thread=255,
        max_threads_per_sm=threads,
        max_blocks_per_sm=blocks,
        fp64_fast=fp64,
        device_name=device_name,
    )


def profile_for_gfx(gfx: str, device_name: Optional[str] = None, sm_count: Optional[int] = None) -> ArchProfile:
    """Static profile of an AMD architecture (``"gfx90a"``, ``"gfx942"``, ...; target features such as
    ``":sramecc+:xnack-"`` are ignored). CDNA has 64-wide wavefronts; RDNA (``gfx1xxx``) is treated as 32-wide.
    AMD devices keep the legacy tiles (no AMD table has been measured)."""
    base = gfx.split(":")[0].strip().lower()
    known = _AMD.get(base)
    if known is None:
        wave = 32 if base.startswith("gfx1") else 64
        return generic_profile(base or "gfx", "amd", wave)._replace(device_name=device_name, sm_count=sm_count)
    family, lds, threads, fp64, wave = known
    return ArchProfile(
        name=base,
        vendor="amd",
        family=family,
        tile_class="legacy",
        warp_size=wave,
        sm_count=sm_count,
        smem_per_sm=lds,
        smem_per_block=lds,
        regs_per_sm=4 * 512 * 64,  # 4 SIMDs x 512 VGPRs (unified VGPR / AGPR file) x 64 lanes
        max_regs_per_thread=512,
        max_threads_per_sm=threads,
        max_blocks_per_sm=32,
        fp64_fast=fp64,
        device_name=device_name,
    )


_LOCK = threading.Lock()
_DEVICE_PROFILES: Dict[Tuple[str, int], ArchProfile] = {}


def _refine(profile: ArchProfile, props) -> ArchProfile:
    """Overwrite the static limits with the runtime properties torch reports (where it reports them)."""

    def get(name, default):
        value = getattr(props, name, None)
        return default if value is None or (isinstance(value, int) and value <= 0) else value

    return profile._replace(
        sm_count=int(get("multi_processor_count", profile.sm_count or 0)) or None,
        smem_per_sm=int(get("shared_memory_per_multiprocessor", profile.smem_per_sm)),
        smem_per_block=int(get("shared_memory_per_block_optin", profile.smem_per_block)),
        regs_per_sm=int(get("regs_per_multiprocessor", profile.regs_per_sm)),
        max_threads_per_sm=int(get("max_threads_per_multi_processor", profile.max_threads_per_sm)),
        warp_size=int(get("warp_size", profile.warp_size)),
        l2_bytes=int(get("L2_cache_size", 0)) or None,
    )


def _query(device: torch.device) -> ArchProfile:
    if device.type == "cpu":
        return generic_profile("cpu", "cpu")
    if device.type == "xpu":
        return generic_profile("xpu", "intel")
    if device.type != "cuda":
        return generic_profile(device.type, "generic")
    hip = getattr(torch.version, "hip", None) is not None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        index = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
    except (RuntimeError, AssertionError, ValueError, TypeError, IndexError, AttributeError) as e:
        # e.g. fake CUDA tensors while exporting on a machine without GPU: nothing to query
        logger.debug("te3nn: no properties for %s (%s); generic architecture profile", device, e)
        return generic_profile("generic", "amd" if hip else "nvidia", 64 if hip else 32)
    name = str(getattr(props, "name", "") or "") or None
    if hip:
        gfx = str(getattr(props, "gcnArchName", "") or "")
        profile = profile_for_gfx(gfx, device_name=name)
    else:
        profile = profile_for_capability((props.major, props.minor), device_name=name)
    return _refine(profile, props)


def profile_for_device(device) -> ArchProfile:
    """Profile of a device (``torch.device`` or string), with its runtime properties; cached per device. CPU devices
    (the Triton interpreter) and devices whose properties cannot be read get a generic profile (legacy tiles)."""
    device = device if isinstance(device, torch.device) else torch.device(device)
    index = device.index
    if device.type == "cuda" and index is None:
        try:
            index = torch.cuda.current_device() if torch.cuda.is_available() else 0
        except (RuntimeError, AssertionError):
            index = 0
    key = (device.type, -1 if index is None else int(index))
    found = _DEVICE_PROFILES.get(key)
    if found is None:
        found = _query(torch.device(device.type, index) if index is not None else device)
        with _LOCK:
            _DEVICE_PROFILES[key] = found
    return found


def device_tile_class(device) -> str:
    """Default tile table of ``device`` (``"legacy"`` for ``None``)."""
    if device is None:
        return "legacy"
    return profile_for_device(device).tile_class
