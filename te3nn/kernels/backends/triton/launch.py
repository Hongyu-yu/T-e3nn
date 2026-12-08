r"""Launch layer of the Triton S-form kernels: plans, path tables, grids, launches and configuration.

**Scope.** A problem is run by the Triton kernels when every group of its IR has ``mul2 == 1`` (``V = 1``, the SpinGNN
case); anything else is evaluated by the folded backend (`check_support`).

**Plans and tables.** For each group of the IR (one CG body, one ``U``), and for each operator kind ``"a"`` (targets: out
blocks), ``"b"`` (targets: in1 blocks) and ``"c"`` (targets: in2 blocks; used by the CD kernel), the paths of the group
are sorted by target block. One int64 table per problem and device holds

* the path table: ``4 * q + (0, 1, 2, 3)`` = column offsets of ``a_q``, ``b_q``, ``o_q`` and the weight offset ``w_off``;
* per (kind, group) section at offset ``SEC`` with ``NT`` targets: the path range pointers ``[NT + 1]``, the target block
  offsets ``[NT]`` and the path indices ``[P]`` (sorted by target, group order within a target),

and one float table (in the computation dtype) holds the coefficients ``c_q = path_weight * scale``. When all paths of
a group share their coefficient (SpinGNN, the decoupled NequIP problems) the group's kernel is generated for the body
scaled by it, ``C c`` rounded once to the computation dtype like the folded backend's constants, and the table is not
read (``PATH_COEF=False``). Tables are built once per (problem, device, dtype) and cached; while tracing
(torch.compile / torch.export / AOTI) they are created as ordinary constant tensors of the traced program instead.

**Launches.** Eligible O(3) A and B problems carry a single program grid across target degrees. Programs own
disjoint targets and channels, select static path offsets before the CSR loop, and retain a channel accumulator
across the row. A scalar-edge schedule uses uniform edge attributes; the short edge-tile schedule reduces its
lanes into the running accumulator. ``node_group_budget`` selects the target pack size and zero selects table kernels.
On sm_80, sm_89, sm_90 and sm_120, eligible CD kernels group paths by edge target and channel width. Each program
writes disjoint weight gradients. Multiple channel tiles or widths use a fixed-order reduction for the edge-attribute gradient.

Other problems use the table schedule. A merged class contains the groups sharing its target degree, with a single
writer per output. With merging disabled or a class above the configured complexity limit, per-group launches accumulate
into zero-filled shared targets in group order. All schedules preserve the CSR order and use int64 pointer offsets.
The plan caches launch descriptors per device, dtype and variant. Eager CUDA calls reuse a compiled launcher;
traced programs invoke ``wrap_triton``.

**Tiles** (`tiles`): ``BE`` edges by ``BU`` channels per program. Unless a `TritonConfig` field or a tuned tile says
otherwise, the tile of each kernel is sized from its operator, dtype and CG body so that it compiles without register
spills (`default_tiles`), from the tile table of the architecture of the device it is launched on
(`te3nn.kernels.backends.triton.arch`): sm_80 and sm_90 have tables of their own, checked with ptxas on every SpinGNN
launch (``U`` in 16, 32, 64, ``lmax <= 3``, per-group and merged kernels). sm_89 and sm_120 also have dedicated tables.
The autotuner (`te3nn.kernels.backends.triton.tune`) selects tiles per
launch unit on the device, validated against the default tiles, and stores them in a persistent cache.

**Variants and compile caches.** The operators receive a *variant* string, ``"be=..,bu=..,warps=..;<merge>;<digest>"``:
the configuration fields (``arch=`` and ``tune=`` when a tile table is forced or tuned tiles are selected), the merge
section (`te3nn.kernels.backends.triton.merged`) and a digest of the generated sources, the code generation version,
the per-architecture tile tables and the resolved tiles (`variant`). It is a constant of every traced graph, so
torch's AOTAutograd / FX graph caches (whose keys hash the graph, not the kernels loaded at run time; Inductor adds the
device name) and AOTInductor packages never reuse kernels of another configuration or code generation, and the
operators take their tiles from it and from the device of their inputs, not from global state. `set_config` updates
the variants of the affected problems; ``torch.compile`` guards on them, so compiled callables recompile with the new
tiles at their next call. Programs already exported or packaged keep the variant they were traced with.

**Devices.** CUDA / ROCm / XPU tensors run the compiled kernels, eagerly with a direct ``kernel[grid](...)`` launch and
through `torch.library.wrap_triton` while tracing (so that Inductor and AOTInductor see them). NVIDIA devices older than
sm_80 (Volta, Turing) run the folded kernels unless ``TE3NN_TRITON_ALLOW_SM70=1`` is set (`device_support`). CPU tensors
run the Triton interpreter when ``TRITON_INTERPRET=1`` (testing only, the kernels are launched directly because
``wrap_triton`` rejects interpreted functions) and the folded backend otherwise. Environment variables are read when a
call is traced or run; set them before compiling.
"""

import contextlib
import hashlib
import logging
import os
import re
import threading
import weakref
from functools import lru_cache
from operator import itemgetter
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import torch
from torch import Tensor

from ... import ops as _registry  # te3nn.kernels.ops: the process-local IR registry
from ...graph import _size_differs
from ...ir import TPProblemIR, problem_key
from . import arch as _arch
from . import codegen, merged, static_bcd, static_bcd2, static_bcd3, static_cd, static_node, static_node3
from . import eager as _eager_launch

__all__ = [
    "ALLOW_SM70_ENV",
    "TritonConfig",
    "set_config",
    "get_config",
    "variant",
    "parse_variant",
    "default_tiles",
    "tiles",
    "unit_key",
    "variant_fields",
    "resolved_configs",
    "interpret_mode",
    "device_support",
    "impl_reason",
    "impl_for",
    "check_support",
    "Plan",
    "get_plan",
    "tables",
    "is_tracing",
    "run_a",
    "run_b",
    "run_cd",
    "run_cd_multi",
    "run_bcd",
    "run_o2",
    "run_o3",
]

logger = logging.getLogger(__name__)

ALLOW_SM70_ENV = "TE3NN_TRITON_ALLOW_SM70"

_LOCK = threading.RLock()
_PLANS: Dict[str, "Plan"] = {}
_FLOAT_DTYPES = (torch.float32, torch.float64)
_BOUND_SHAPES = 16
# Using both outputs changes how often the shared contraction is read. Keep implicit contraction disabled so the
# explicit FMA sequence rounds identically in the fused CD and standalone C and D kernels.
_CD_ENABLE_FP_FUSION = False


# ---------------------------------------------------------------------------------------------------------------------
# configuration, tiles and variants


class TritonConfig(NamedTuple):
    """Block configuration of the Triton kernels; ``None`` fields use the per-kernel defaults (`default_tiles`).

    Attributes
    ----------
    block_edges : int, optional
        ``BE``, edges per tile (power of two). The CD kernel uses ``min(BE, max(1, 1024 // BU))``.
    block_channels : int, optional
        cap of ``BU = min(next_pow2(U), block_channels)`` for A and B (power of two)
    num_warps : int, optional
        warps per program (power of two)
    arch : str, optional
        default tile table (one of `te3nn.kernels.backends.triton.arch.TILE_CLASSES`); ``None``: use the device table
    tuned : tuple, optional
        per-kernel tiles selected by the autotuner (`te3nn.kernels.backends.triton.tune`): sorted ``(unit, BE, BU,
        num_warps)`` entries, ``unit`` as made by `unit_key`; they replace the defaults of those kernels (fields that
        are set still win)
    num_stages : int, optional
        Triton software pipeline depth from 1 to 4. ``None`` uses the compiler default.
    node_group_budget : int, optional
        Maximum components per static node pack. ``None`` selects the default and ``0`` selects table kernels.
    cd_block_channels : int, optional
        Channel tile cap for CD (power of two).
    node_coalesced : bool
        Use contiguous gathered operand loads and deinterleaving within static node groups.
    cd_static : bool, optional
        Select static CD explicitly. ``None`` uses the default for the device and problem.
    """

    block_edges: Optional[int] = None
    block_channels: Optional[int] = None
    num_warps: Optional[int] = None
    arch: Optional[str] = None
    tuned: Optional[Tuple[Tuple[str, int, int, int], ...]] = None
    num_stages: Optional[int] = None
    node_group_budget: Optional[int] = None
    cd_block_channels: Optional[int] = None
    node_coalesced: bool = False
    cd_static: Optional[bool] = None


_BLOCK_FIELDS = ("block_edges", "block_channels", "num_warps", "cd_block_channels")
_CONFIGS: Dict[Optional[str], TritonConfig] = {}
_VARIANTS: Dict[str, Dict[bool, str]] = {}  # problem key -> variants for the legacy and Hopper policy digests
_VARIANT_EPOCH = 0
_PARSED: Dict[str, TritonConfig] = {}
_UNIT = re.compile(r"^(a|b|cd)\.(s|d)\.[0-9a-f]{12}\.[1-9][0-9]*$")  # unit keys of tuned tiles (`unit_key`)
_TUNE_BOUNDS = (4096, 1024, 32)  # largest BE, BU and num_warps of a tuned tile
_TUNE_MAX_ELEMENTS = 16384  # largest BE * BU of a tuned tile


def _is_pow2(n) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and n >= 1 and (n & (n - 1)) == 0


def _check_config(config: TritonConfig) -> None:
    """ValueError unless the block fields are powers of two, ``arch`` a tile class and ``tuned`` well-formed."""
    for name in _BLOCK_FIELDS:
        value = getattr(config, name)
        if value is not None and not _is_pow2(value):
            raise ValueError(f"TritonConfig.{name} must be None or a positive power of two, got {value!r}")
    if config.arch is not None and config.arch not in _arch.TILE_CLASSES:
        raise ValueError(f"TritonConfig.arch must be None or one of {_arch.TILE_CLASSES}, got {config.arch!r}")
    if config.cd_static is not None and type(config.cd_static) is not bool:
        raise ValueError(f"TritonConfig.cd_static must be None or a bool, got {config.cd_static!r}")
    if config.num_stages is not None and (type(config.num_stages) is not int or config.num_stages not in (1, 2, 3, 4)):
        raise ValueError(f"TritonConfig.num_stages must be None or an integer from 1 to 4, got {config.num_stages!r}")
    budget = config.node_group_budget
    if budget is not None and (type(budget) is not int or budget not in (0,) + static_node.GROUP_BUDGETS):
        raise ValueError(f"TritonConfig.node_group_budget must be None or one of 0, 8, 12, 16, 24, 32, got {budget!r}")
    if type(config.node_coalesced) is not bool:
        raise ValueError(f"TritonConfig.node_coalesced must be a bool, got {config.node_coalesced!r}")
    if config.tuned is not None:
        if not isinstance(config.tuned, tuple):
            raise ValueError(f"TritonConfig.tuned must be None or a tuple, got {type(config.tuned).__name__}")
        for entry in config.tuned:
            if not (isinstance(entry, tuple) and len(entry) == 4 and isinstance(entry[0], str) and _UNIT.match(entry[0])):
                raise ValueError(f"TritonConfig.tuned: malformed entry {entry!r}")
            if not all(_is_pow2(v) and v <= bound for v, bound in zip(entry[1:], _TUNE_BOUNDS)):
                raise ValueError(f"TritonConfig.tuned: {entry!r} needs powers of two up to {_TUNE_BOUNDS}")
            if entry[1] * entry[2] > _TUNE_MAX_ELEMENTS:
                raise ValueError(f"TritonConfig.tuned: {entry!r} has more than {_TUNE_MAX_ELEMENTS} elements per tile")
        if list(config.tuned) != sorted(set(config.tuned)) or len({e[0] for e in config.tuned}) != len(config.tuned):
            raise ValueError("TritonConfig.tuned must be sorted, one entry per unit")


def _key_of(problem) -> Optional[str]:
    if problem is None:
        return None
    if isinstance(problem, TPProblemIR):
        return problem.key
    return problem_key(problem)


def set_config(config: Optional[TritonConfig] = None, problem=None) -> None:
    """Set the block configuration of one problem (a `TPProblemIR`, its problem string or key) or, with
    ``problem=None``, the default of every problem without its own; ``config=None`` resets.

    Eager calls use the new tiles immediately; ``torch.compile``'d callables recompile at their next call (the variant
    they guard on changes). Programs already exported (``torch.export``) or packaged (AOTInductor) are not affected.
    """
    global _VARIANT_EPOCH
    key = _key_of(problem)
    if config is not None:
        if not isinstance(config, TritonConfig):
            raise TypeError(f"expected a TritonConfig, got {type(config).__name__}")
        _check_config(config)
    with _LOCK:
        if config is None:
            _CONFIGS.pop(key, None)
        else:
            _CONFIGS[key] = config
        for known in list(_VARIANTS) if key is None else [key]:  # the variants the runners read (and compile on)
            if known in _VARIANTS:
                for hopper in _VARIANTS[known]:
                    _VARIANTS[known][hopper] = _make_variant(get_plan(known), get_config(known), "sm_90" if hopper else None)
        _VARIANT_EPOCH += 1


def get_config(problem=None) -> TritonConfig:
    """Block configuration of ``problem`` (its own one if set, else the default; ``None`` fields mean automatic)."""
    config = _CONFIGS.get(_key_of(problem))
    if config is None:
        config = _CONFIGS.get(None)
    return TritonConfig() if config is None else config


def _next_pow2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def _prev_pow2(n: int) -> int:
    return 1 << max(0, int(n).bit_length() - 1) if n >= 1 else 1


def _cdiv(a, b):
    return (a + b - 1) // b


# Register budget of a program: elements of each [BE, BU] tile per thread (BE * BU / (32 * num_warps)). Register use
# grows linearly with it and with the size of the CG body (one accumulator and one operand tile per component, twice
# the registers in float64). Measured with ptxas (sm_80, sm_89, sm_120; see the P2 fix report), the budgets keep the
# SpinGNN bodies (w3j with l <= 3: up to 7 components) at U = 16, 32, 64 below ~170 registers without spills, and the
# decoupled 9^3 and 15^3 Kronecker bodies without spills; 25^3 bodies spill a little even at one element per thread.
_ELEMENTS_PER_THREAD = {
    # (kernel family, float64): ((largest component count, elements per thread), ...); larger bodies: 1
    ("node", False): ((9, 4), (15, 2)),
    ("node", True): ((5, 4), (9, 2)),
    ("edge", False): ((7, 4), (15, 2)),
    ("edge", True): ((3, 4), (7, 2)),
}
_DEFAULT_WARPS = 4
_MAX_BLOCK_EDGES = 32
_MAX_NODE_CHANNELS = 64
_MAX_EDGE_TILE = 1024  # BE * BU of the CD kernel
_STATIC_FP32_EDGE_TILES = {("sm_89", 16): 4}


class _TilePolicy(NamedTuple):
    """Default tiles of one tile class (`te3nn.kernels.backends.triton.arch.TILE_CLASSES`)."""

    elements: Dict[Tuple[str, bool], Tuple[Tuple[int, int], ...]]  # see _ELEMENTS_PER_THREAD
    warps: int
    max_block_edges: int
    max_node_channels: int
    exceptions: Dict[str, Tuple[int, int, int]] = {}  # unit key (`unit_key`) -> tile replacing the rule's
    max_edge_channels: Optional[int] = None


# Per-architecture tables (sm_80: A100 / A800 / A30; sm_90: H100 / H800 / H20), from offline AOT compilation and ptxas
# (Triton 3.6; every distinct SpinGNN launch: layers 1-2, lmax 1-3, U in 16, 32, 64, float32 and float64, A / B / CD,
# per-group and merged kernels; see the P3a G-B report). The register budgets are the legacy ones: on both
# architectures they keep every per-group launch at <= 182 registers (>= 2-3 programs of 4 warps per SM; merged class
# kernels, sized by their envelope body, reach 157-232) where one more element per thread reaches 200-255 registers and
# spills in float64. sm_80 / sm_90 SMs hold 2048 threads (64 warps) and these GPUs
# have 108-132 SMs, so the node kernels split U = 64 into two channel blocks (BU <= 32: twice the programs for the same
# registers; the per-edge CG form is computed per thread row either way). ``exceptions`` maps the units (`unit_key`)
# whose rule-based tile ptxas compiles with spills (one cold register kept in local memory across the edge loop, 4-24
# bytes) to the nearest spill-free tile of the sweep. Ada and Blackwell split large CD channel tiles instead.
_ARCH_POLICIES: Dict[str, _TilePolicy] = {
    "sm_89": _TilePolicy(_ELEMENTS_PER_THREAD, _DEFAULT_WARPS, _MAX_BLOCK_EDGES, _MAX_NODE_CHANNELS, max_edge_channels=32),
    "sm_120": _TilePolicy(
        _ELEMENTS_PER_THREAD,
        _DEFAULT_WARPS,
        _MAX_BLOCK_EDGES,
        _MAX_NODE_CHANNELS,
        # Triton 3.6's NVPTX selection aborts on this merged decoupled FP32 A kernel with BE=16.
        {"a.s.5f7f304619de.16": (8, 16, 4)},
        max_edge_channels=32,
    ),
    "sm_80": _TilePolicy(
        {
            ("node", False): ((9, 4), (15, 2)),
            ("node", True): ((5, 4), (9, 2)),
            ("edge", False): ((7, 4), (15, 2)),
            ("edge", True): ((3, 4), (7, 2)),
        },
        4,
        32,
        32,
        {
            "a.d.913737f9dd4a.16": (64, 8, 4),
            "b.d.19fb16443aff.16": (64, 8, 4),
            "b.d.e6b345f83dee.32": (16, 16, 4),
            "b.s.273ad0ae225d.16": (16, 16, 4),
            "cd.s.32c07f9e9e80.16": (16, 16, 4),
            "cd.s.32c07f9e9e80.64": (4, 64, 4),
            "cd.s.e6b345f83dee.128": (2, 128, 4),
        },
    ),
    "sm_90": _TilePolicy(
        {
            ("node", False): ((9, 4), (15, 2)),
            ("node", True): ((5, 4), (9, 2)),
            ("edge", False): ((7, 4), (15, 2)),
            ("edge", True): ((3, 4), (7, 2)),
        },
        4,
        32,
        32,
        {
            "a.d.486c9f29e793.16": (16, 16, 8),
            "a.d.913737f9dd4a.16": (64, 8, 4),
            "a.d.913737f9dd4a.32": (16, 32, 8),
            "a.d.ecb98e849d8b.32": (32, 16, 4),
            "a.s.3fcca013e479.32": (32, 16, 4),
            "a.s.8420da8c7ec8.16": (16, 16, 4),
            "b.d.19fb16443aff.16": (64, 8, 4),
            "b.d.19fb16443aff.32": (16, 32, 8),
            "b.s.03adc1c2731b.32": (32, 16, 4),
            "b.s.2a47020ac851.16": (16, 16, 4),
            "b.s.7ec885d177df.16": (16, 16, 4),
            "b.s.7ec885d177df.32": (8, 32, 4),
            "b.s.7ec885d177df.64": (8, 32, 4),
            "b.s.7ec885d177df.128": (8, 32, 4),
            "cd.s.e6b345f83dee.16": (32, 16, 8),
            "cd.s.8420da8c7ec8.128": (2, 128, 4),
            "cd.s.165f0dd3062a.128": (1, 128, 4),
            "cd.s.53fce477c8a7.128": (2, 128, 4),
            "cd.s.a3a9cd763650.16": (16, 16, 4),
            "cd.s.a3a9cd763650.32": (8, 32, 4),
            "cd.s.a3a9cd763650.64": (4, 64, 4),
        },
    ),
}


def _policy(tile_class: Optional[str]) -> _TilePolicy:
    if tile_class is None or tile_class == "legacy":  # module globals, read at call time
        return _TilePolicy(_ELEMENTS_PER_THREAD, _DEFAULT_WARPS, _MAX_BLOCK_EDGES, _MAX_NODE_CHANNELS)
    return _ARCH_POLICIES[tile_class]


def _policy_digest(tile_class: Optional[str] = None) -> str:
    """Digest of the per-architecture tables and CD compiler policy for compiled and tuned variants."""
    text = repr(
        sorted(
            (name, tuple(sorted(p.elements.items())), p[1:4], tuple(sorted(p.exceptions.items())), p.max_edge_channels)
            for name, p in _ARCH_POLICIES.items()
        )
    )
    edges = sorted(_STATIC_FP32_EDGE_TILES.items())
    static = (
        repr((edges, sorted(_arch.STATIC_NODE_TILES.items()), "sm90-adjoints-r4c")) if tile_class == "sm_90" else repr(edges)
    )
    return hashlib.sha256(f"{text}|cd_fp_fusion={_CD_ENABLE_FP_FUSION}|static={static}".encode("utf-8")).hexdigest()[:16]


def _budget(family: str, dtype: torch.dtype, body: codegen.Body, policy: Optional[_TilePolicy] = None) -> int:
    policy = _policy(None) if policy is None else policy
    size = max(body.dim1, body.dim3) if family == "node" else max(body.dim1, body.dim2, body.dim3)
    for limit, elements in policy.elements[family, dtype == torch.float64]:
        if size <= limit:
            return elements
    return 1


def _tile_class_of(arch) -> Optional[str]:
    """Tile class of an ``arch`` argument: ``None``, a tile class or architecture name (``"sm_90"``, ``"sm_86"``,
    ``"gfx942"``), an `ArchProfile`, a compute capability ``(major, minor)`` or a device."""
    if arch is None:
        return None
    if isinstance(arch, _arch.ArchProfile):
        return arch.tile_class
    if isinstance(arch, str):
        if arch in _arch.TILE_CLASSES:
            return arch
        found = re.match(r"^sm_?(\d+?)(\d)a?$", arch.strip().lower())
        if found:
            return _arch.tile_class((int(found.group(1)), int(found.group(2))))
        if arch.strip().lower().startswith(("gfx", "cpu", "generic", "xpu")):
            return "legacy"
        return _arch.device_tile_class(arch)
    if isinstance(arch, torch.device):
        return _arch.device_tile_class(arch)
    if isinstance(arch, tuple) and len(arch) == 2:
        return _arch.tile_class(arch)
    raise TypeError(f"cannot derive a tile class from {arch!r}")


_PATTERNS: Dict[codegen.Body, str] = {}
_TUNED: Dict[tuple, Dict[str, Tuple[int, int, int]]] = {}


def _pattern_key(body: codegen.Body) -> str:
    """12 hex digits of sha256 over the shape and the positions of the non-zeros of a body (not their values: the
    kernels of bodies that differ by their constants only, e.g. by the edge scale, schedule alike); memoized."""
    found = _PATTERNS.get(body)
    if found is None:
        text = f"{body.dim1},{body.dim2},{body.dim3}|" + ";".join(f"{i},{j},{k}" for i, j, k, _ in body.nonzeros)
        found = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        if len(_PATTERNS) > 4096:
            _PATTERNS.clear()
        _PATTERNS[body] = found
    return found


def unit_key(op: str, dtype: torch.dtype, body: codegen.Body, mul: int) -> str:
    """Key of one launch unit's tile in `TritonConfig.tuned`: ``"<op>.<s|d>.<pattern>.<U>"`` (the body of a group, or
    the envelope body of a merged class, as passed to `tiles`)."""
    return f"{op}.{'d' if dtype == torch.float64 else 's'}.{_pattern_key(body)}.{int(mul)}"


def _tuned_tiles(tuned) -> Dict[str, Tuple[int, int, int]]:
    found = _TUNED.get(tuned)
    if found is None:
        found = {unit: (be, bu, warps) for unit, be, bu, warps in tuned}
        if len(_TUNED) > 1024:
            _TUNED.clear()
        _TUNED[tuned] = found
    return found


def tiles(
    op: str, dtype: torch.dtype, body: codegen.Body, mul: int, config: Optional[TritonConfig] = None, arch=None
) -> Tuple[int, int, int]:
    """``(BE, BU, num_warps)`` of the ``op`` kernel of a launch unit (a group's body, or a merged class's envelope
    body, ``U = mul``) under ``config`` on an architecture ``arch`` (anything `default_tiles` accepts; ``None``:
    legacy tiles). ``config.arch``, when set, replaces ``arch``.

    Fields of ``config`` that are set are used as given (``BU`` capped by ``next_pow2(U)``, the CD kernel's ``BE`` by
    ``1024 // BU``); a tile of ``config.tuned`` for this unit (`unit_key`) supplies the others; otherwise they come
        from the tile table of the architecture (`_ARCH_POLICIES`; its exceptions first): ``BU = next_pow2(U)`` capped
        by the policy for that operator, ``BE`` filling the register budget of the operator, dtype and body
    size (elements per thread, see `_ELEMENTS_PER_THREAD`; at most 32), and 4 warps (fewer for tiles of less than 128
    elements).
    """
    config = TritonConfig() if config is None else config
    physical_arch = _tile_class_of(arch)
    policy = _policy(config.arch if config.arch is not None else physical_arch)
    edge = op == "cd"
    tuned = None
    if config.tuned or policy.exceptions:
        unit = unit_key(op, dtype, body, mul)
        tuned = _tuned_tiles(config.tuned).get(unit) if config.tuned else None
        if tuned is None:
            tuned = policy.exceptions.get(unit)
    full = _next_pow2(mul)
    channel_override = config.cd_block_channels if edge else config.block_channels
    if channel_override is not None:
        channels = min(full, channel_override)
    elif tuned is not None:
        channels = min(full, tuned[1])
    else:
        cap = policy.max_edge_channels if edge else policy.max_node_channels
        channels = full if cap is None else min(full, cap)
    if config.block_edges is not None:
        block_edges = config.block_edges
    elif tuned is not None:
        block_edges = tuned[0]
    else:
        threads = 32 * (policy.warps if config.num_warps is None else config.num_warps)
        elements = _budget("edge" if edge else "node", dtype, body, policy) * threads
        block_edges = min(policy.max_block_edges, _prev_pow2(max(1, elements // channels)))
    if edge:
        block_edges = min(block_edges, max(1, _MAX_EDGE_TILE // channels))
    # Blackwell's LLVM backend can abort while lowering a wide 2-D reduction
    # for high angular degree. Apply the cap after explicit and tuned overrides.
    if (physical_arch == "sm_120" or config.arch == "sm_120") and max(body.dim1, body.dim2, body.dim3) >= 9:
        block_edges, channels = 1, min(channels, 32)
    if config.num_warps is not None:
        warps = config.num_warps
    elif tuned is not None:
        warps = tuned[2]
    else:
        warps = _prev_pow2(max(1, min(policy.warps, (block_edges * channels) // 32)))
    return block_edges, channels, warps


def default_tiles(op: str, dtype: torch.dtype, body: codegen.Body, mul: int, arch=None) -> Tuple[int, int, int]:
    """``(BE, BU, num_warps)`` without configuration on ``arch``: ``None`` (the legacy table, as in P2), a tile class
    or architecture name (``"sm_80"``, ``"sm_90"``, ``"sm_89"``, ``"gfx942"``, ...), an
    `te3nn.kernels.backends.triton.arch.ArchProfile`, a compute capability ``(major, minor)`` or a device. Only sm_80
    and sm_90 have tables of their own; every other architecture gets the legacy tiles."""
    return tiles(op, dtype, body, mul, TritonConfig(), arch)


def _spec(config: TritonConfig) -> str:
    """``"be=..,bu=..,warps=..[,arch=..][,tune=<unit>.<BE>x<BU>x<W>/...]"`` (the optional fields only when set)."""

    def field(value):
        return "auto" if value is None else str(value)

    text = f"be={field(config.block_edges)},bu={field(config.block_channels)},warps={field(config.num_warps)}"
    if config.arch is not None:
        text += f",arch={config.arch}"
    if config.num_stages is not None:
        text += f",stages={config.num_stages}"
    if config.node_group_budget is not None:
        text += f",beta={config.node_group_budget}"
    if config.cd_block_channels is not None:
        text += f",cdbu={config.cd_block_channels}"
    if config.node_coalesced:
        text += ",node_coalesced=1"
    if config.cd_static is not None:
        text += f",cd_static={int(config.cd_static)}"
    if config.tuned:
        text += ",tune=" + "/".join(f"{unit}.{be}x{bu}x{warps}" for unit, be, bu, warps in config.tuned)
    return text


def _parse_tuned(text: str) -> Tuple[Tuple[str, int, int, int], ...]:
    entries = []
    for item in text.split("/"):
        unit, tile = item.rsplit(".", 1)
        be, bu, warps = (int(v) for v in tile.split("x"))
        entries.append((unit, be, bu, warps))
    return tuple(entries)


def variant_fields(variant: str) -> Dict[str, str]:
    """The ``name=value`` fields of the configuration section (before the first ``;``) of a variant string."""
    return dict(item.split("=") for item in variant.split(";")[0].split(","))


def parse_variant(variant: str) -> TritonConfig:
    """The `TritonConfig` encoded in a variant string (`variant`); fields it does not know are ignored."""
    config = _PARSED.get(variant)
    if config is None:
        try:
            fields = variant_fields(variant)
            values = [fields[name] for name in ("be", "bu", "warps")]
            config = TritonConfig(
                *(None if v == "auto" else int(v) for v in values),
                arch=fields.get("arch"),
                tuned=_parse_tuned(fields["tune"]) if "tune" in fields else None,
                num_stages=int(fields["stages"]) if "stages" in fields else None,
                node_group_budget=int(fields["beta"]) if "beta" in fields else None,
                cd_block_channels=int(fields["cdbu"]) if "cdbu" in fields else None,
                node_coalesced={"0": False, "1": True}[fields.get("node_coalesced", "0")],
                cd_static={"0": False, "1": True, "auto": None}[fields.get("cd_static", "auto")],
            )
        except (ValueError, KeyError) as e:
            raise ValueError(f"malformed te3nn Triton variant {variant!r}") from e
        try:
            _check_config(config)
        except ValueError as e:
            raise ValueError(f"malformed te3nn Triton variant {variant!r}: {e}") from e
        if len(_PARSED) > 4096:
            _PARSED.clear()
        _PARSED[variant] = config
    return config


def _make_variant(plan: "Plan", config: TritonConfig, tile_class: Optional[str] = None) -> str:
    """``"<config fields>;<merge section>;<digest>"``: sha256 over the code generation version, the per-architecture
    tile tables, every generated source of the plan and the resolved tiles of both dtypes (host-side Python, never
    traced)."""
    digest = hashlib.sha256(f"{codegen.CODEGEN_VERSION}|{_spec(config)}|{plan.key}".encode("utf-8"))
    digest.update(_policy_digest(config.arch or tile_class).encode("utf-8"))
    for gp in plan.groups:
        for op in codegen.OPS:
            digest.update(plan.source(op, gp).encode("utf-8"))
            for dtype in _FLOAT_DTYPES:
                digest.update(repr(tiles(op, dtype, gp.body, gp.mul, config)).encode("utf-8"))
    # G-A hook (merged launches, launch layer): the "merge=<max_nonzeros>:<digest>" / "merge=off" section
    return f"{_spec(config)};{merged.variant_part(plan, config)};{digest.hexdigest()[:16]}"


def _assume_constant(fn):
    compiler = getattr(torch, "compiler", None)
    decorator = getattr(compiler, "assume_constant_result", None)
    return fn if decorator is None else decorator(fn)


@_assume_constant
def _base_variant(problem, key, device, epoch):
    """Resolve host-side metadata outside tracing; the epoch guards config and merge changes."""
    config = get_config(key)
    tile_class = config.arch or _arch.device_tile_class(device)
    hopper = tile_class == "sm_90"
    found = _VARIANTS.get(key, {}).get(hopper)
    if found is None:
        with _LOCK:
            variants = _VARIANTS.setdefault(key, {})
            found = variants.get(hopper)
            if found is None:
                found = _make_variant(get_plan(problem), get_config(key), tile_class)
                variants[hopper] = found
    return found


def variant(problem, device=None, dtype=None, num_edges=None, num_nodes=None, *, plain=False) -> str:
    """The variant string of ``problem`` (a `TPProblemIR`, problem string or key) under the current configuration.

    It is computed once per problem and configuration (outside of any tracing: `TritonRunner` computes it when it is
    built) and kept up to date by `set_config`. The per-architecture default tiles follow from the device a kernel
    is launched on (`default_tiles`), and Hopper has a distinct policy digest.

    With ``device`` and ``dtype`` (and the sizes ``num_edges`` / ``num_nodes`` of the call), the autotuner's
    selection for that device, dtype and E / N bucket is added as a ``tune=`` field
    (`te3nn.kernels.backends.triton.tune`, mode ``TE3NN_TRITON_AUTOTUNE``: ``cache`` (default) uses the persistent
    cache, ``1`` also tunes at the first eager use, ``0`` ignores the cache); without a selection, or when the
    problem has a configuration with block sizes of its own (`set_config`), this is the base variant. While tracing
    the sizes are not used (they may be symbolic) and nothing is tuned. Cheap enough to be called per call; under
    ``torch.compile`` it is a constant that guards on the configuration.
    """
    key = problem.key if isinstance(problem, TPProblemIR) else problem_key(problem)
    found = _base_variant(problem, key, device, _VARIANT_EPOCH)
    if device is None or dtype is None:
        return found
    from . import tune

    if plain and os.environ.get(tune.MODE_ENV) == "0":
        return found
    tracing = not plain and (_compiling() or _tracing_mode_active())
    if tracing:  # symbolic sizes are never inspected (no guards, no specialization)
        num_edges = num_nodes = -1
    return tune.tuned_variant(
        key, found, str(device), str(dtype), _plain_int(num_edges), _plain_int(num_nodes), tracing, tune.EPOCH["n"]
    )


def resolved_configs(problem, dtype=torch.float32, device=None, num_edges=None, num_nodes=None, variant=None) -> dict:
    """The resolved Triton configuration of ``problem`` per operator and launch unit, without side effects (nothing is
    tuned in any mode, no file is written, no kernel compiled): ``{"variant", "arch", "dtype", "mode", "supported",
    "ops": {op: {"class:<kind>:<group>" | "group:<index>": {"be", "bu", "warps", "source", "unit"}}}}`` with
    ``source`` ``"tuned"``, ``"user"`` or ``"arch-default"``. See `te3nn.kernels.backends.triton.tune.resolved_configs`.
    """
    from . import tune

    return tune.resolved_configs(problem, dtype, device, num_edges, num_nodes, variant)


def _plain_int(n) -> int:
    return int(n) if type(n) is int and n >= 0 else -1


def _compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    return compiler is not None and getattr(compiler, "is_compiling", lambda: False)()


# ---------------------------------------------------------------------------------------------------------------------
# implementation choice


def interpret_mode() -> bool:
    """``TRITON_INTERPRET=1``: kernels are executed by the Triton interpreter (tests on CPU)."""
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def check_support(ir: TPProblemIR) -> Tuple[bool, str]:
    """``(supported, reason)``: the Triton kernels need ``mul2 == 1`` in every group."""
    for group in ir.groups:
        if group.mul2 != 1:
            return False, f"a group has in2 multiplicity {group.mul2}; the Triton kernels need mul2 == 1 (V = 1)"
    return True, ""


_CAPABILITIES: Dict[int, Optional[Tuple[int, int]]] = {}


@_assume_constant
def _capability(index: int) -> Optional[Tuple[int, int]]:
    """Compute capability of CUDA device ``index`` (cached; a constant for torch.compile), ``None`` if unknown."""
    if index not in _CAPABILITIES:
        try:
            major, minor = torch.cuda.get_device_capability(index)
            _CAPABILITIES[index] = (int(major), int(minor))
        except (RuntimeError, AssertionError, ValueError, TypeError, IndexError):
            _CAPABILITIES[index] = None
    return _CAPABILITIES[index]


def device_support(device) -> Tuple[bool, str]:
    """``(runs the compiled kernels, reason if not)`` for a CUDA / ROCm / XPU device.

    NVIDIA devices need compute capability 8.0 (Ampere) or newer: the kernels are neither compiled nor tested for
    Volta / Turing, whose CUDA tensors run the folded kernels instead, unless ``TE3NN_TRITON_ALLOW_SM70=1`` (sm_7x opt
    in). ROCm and XPU devices are not gated. Without a usable CUDA runtime (fake CUDA tensors while exporting on a
    machine without GPU) there is nothing to query and the kernels are assumed to run.
    """
    device = device if isinstance(device, torch.device) else torch.device(device)
    if device.type != "cuda" or getattr(torch.version, "hip", None) is not None:
        return True, ""
    # Real CUDA tensors already have a runtime. Querying driver availability once per operator is costly on eager
    # workloads, while fake CUDA tensors on CPU still need the pre-initialization check.
    if not torch.cuda.is_initialized() and not torch.cuda.is_available():
        return True, ""
    index = device.index if device.index is not None else torch.cuda.current_device()
    capability = _capability(index)
    if capability is None or capability[0] >= 8:
        return True, ""
    if capability[0] == 7 and os.environ.get(ALLOW_SM70_ENV, "0") == "1":
        return True, ""
    major, minor = capability
    hint = f"; set {ALLOW_SM70_ENV}=1 to run them on sm_7x anyway" if major == 7 else ""
    return False, (
        f"CUDA device {index} has compute capability {major}.{minor} (sm_{major}{minor}): the te3nn Triton kernels need "
        f"sm_80 or newer, the folded kernels run instead{hint}"
    )


def impl_reason(device, ir: Optional[TPProblemIR] = None) -> Tuple[str, str]:
    """``(implementation, reason)``: ``"triton"``, ``"interpreter"`` or ``"folded"`` for tensors on ``device`` (and
    problem ``ir``, if given), with the reason of a folded fallback (empty otherwise)."""
    if ir is not None:
        plan = get_plan(ir)
        if not plan.supported:
            return "folded", plan.reason
    device = device if isinstance(device, torch.device) else torch.device(device)
    if device.type in ("cuda", "xpu"):  # ROCm devices are "cuda" in torch
        if interpret_mode():
            return "interpreter", ""
        ok, reason = device_support(device)
        return ("triton", "") if ok else ("folded", reason)
    if device.type == "cpu" and interpret_mode():
        return "interpreter", ""
    return "folded", (
        f"{device.type} tensors run the folded kernels (the Triton kernels need CUDA, ROCm or XPU tensors; "
        "TRITON_INTERPRET=1 runs them in the Triton interpreter for tests)"
    )


def impl_for(device, ir: Optional[TPProblemIR] = None) -> str:
    """``"triton"``, ``"interpreter"`` or ``"folded"`` for tensors on ``device`` (and problem ``ir``, if given)."""
    return impl_reason(device, ir)[0]


def eager_impl_for(tensor, plan, tracing) -> str:
    """Use the caller's existing plan for real eager CUDA tensors."""
    if tracing is False and tensor.device.type == "cuda":
        return impl_for(tensor.device) if plan.supported else "folded"
    return impl_for(tensor.device, plan.ir)


# ---------------------------------------------------------------------------------------------------------------------
# plans and tables


class Section(NamedTuple):
    offset: int
    num_targets: int
    accumulate: bool


class GroupPlan(NamedTuple):
    index: int
    body: codegen.Body
    mul: int
    path_coef: bool  # coefficients read per path (else the common coefficient is part of the body constants)
    sections: Dict[str, Section]


class _Launch(NamedTuple):
    """One resolved kernel launch of a group or merged class (everything but the tensors and the sizes of the call)."""

    kernel: Any
    interpreted: bool
    grid_tail: Tuple[int, ...]  # grid after its first (node or edge-block) dimension
    block_edges: int
    head: Tuple[int, ...]  # scalar arguments before the call-dependent ones
    tail: Tuple[int, ...]  # scalar arguments after them
    meta: Dict[str, Any]
    num_warps: int
    unit: str = ""  # "group:<index>" or "class:<kind>:<first group>" (merged)
    eager: Optional[_eager_launch.CompiledLaunch] = None
    cost: int = 0

    swizzled: bool = False
    x_part: int = 0

    def for_nodes(self, nodes):
        if self.swizzled and nodes > 65535:
            return self._replace(swizzled=False, meta=dict(self.meta, NODE_MAJOR=True), eager=None)
        return self

    def node_grid(self, nodes):
        if self.swizzled:
            return (*reversed(self.grid_tail), nodes)
        return (nodes,) + self.grid_tail


_TARGET = {"a": lambda p: p.i_out, "b": lambda p: p.i_in1, "c": lambda p: p.i_in2}


class Plan:
    """Host-side launch plan of one `TPProblemIR` (pure Python data, safe to use while tracing).

    Attributes
    ----------
    supported : bool
    reason : str
        why the problem is not supported (empty if it is)
    groups : list of `GroupPlan`
    itab : list of int
        the int64 table (path table followed by the sections)
    coef : list of float
        ``c_q`` per path index (float64)
    zero_init : dict
        per kind (``"a"``, ``"b"``, ``"c"``): whether the output of the per-group launches must be zero-filled (a block
        without paths or written by several groups)
    classes : dict
        per kind: the target classes (`te3nn.kernels.backends.triton.merged.MergedClass`, sections in ``itab``)
    empty_blocks : dict
        per kind: some block of non-zero size has no path writing it
    """

    def __init__(self, ir: TPProblemIR):
        self.ir = ir
        self.key = ir.key
        # Small time-odd SOC layers can fit the same resource bounds as O(3).
        # Keep their existing double-adjoint dispatch even when BCD is enabled.
        self.nonmagnetic_o3 = all(getattr(block.ir, "t", None) == 1 for blocks in (ir.in1, ir.in2, ir.out) for block in blocks)
        # the kernels this plan loaded hold a reference each, released when the plan is garbage collected
        self._kernel_keys: set = set()
        weakref.finalize(self, codegen.release, self._kernel_keys)
        self.supported, self.reason = check_support(ir)
        self.groups: List[GroupPlan] = []
        self.ir_nz = 0
        self.itab: List[int] = []
        self.coef: List[float] = [ir.coefficient(q) for q in range(len(ir.paths))]
        self.zero_init: Dict[str, bool] = {}
        self.classes: Dict[str, tuple] = {}
        self.empty_blocks: Dict[str, bool] = {}
        self._sources: Dict[Tuple[str, int], str] = {}
        self._merged_sources: Dict[Tuple[str, Tuple[int, ...]], str] = {}
        self._node_sources: Dict[tuple, static_node.Source] = {}
        self._launches: Dict[tuple, Tuple[bool, Tuple[_Launch, ...]]] = {}
        self._tables: Dict[Tuple[torch.device, torch.dtype], Tuple[Tensor, Tensor]] = {}
        self._cd_reductions: Dict[bool, Any] = {}
        self._bound_launches: Dict[tuple, Any] = {}
        self._bcd_sources: Dict[tuple, tuple] = {}
        self._bcd_entries: Dict[tuple, Any] = {}
        self._o3_entries: Dict[tuple, Any] = {}
        self._o3_sources: Dict[tuple, Any] = {}
        self._bcd_policies: Dict[str, bool] = {}
        self._static_cd_sources: Optional[Tuple[static_cd.Source, ...]] = None
        self._static_cd_multi: Dict[tuple, tuple] = {}
        if not self.supported:
            return
        for p in ir.paths:
            self.itab += [ir.in1[p.i_in1].offset, ir.in2[p.i_in2].offset, ir.out[p.i_out].offset, p.weight_offset]
        blocks = {"a": ir.out, "b": ir.in1, "c": ir.in2}
        writers: Dict[str, Dict[int, int]] = {kind: {} for kind in _TARGET}
        for group in ir.groups:
            for kind, target in _TARGET.items():
                for block in {target(ir.paths[q]) for q in group.paths}:
                    writers[kind][block] = writers[kind].get(block, 0) + 1
        for kind in _TARGET:
            self.zero_init[kind] = not all(writers[kind].get(i, 0) == 1 for i, b in enumerate(blocks[kind]) if b.size > 0)
            self.empty_blocks[kind] = any(writers[kind].get(i, 0) == 0 for i, b in enumerate(blocks[kind]) if b.size > 0)
        raw: Dict[int, codegen.Body] = {}
        bodies: Dict[Tuple[int, Optional[float]], codegen.Body] = {}
        for index, group in enumerate(ir.groups):
            # a common coefficient is folded into the constants (one float32 rounding of C c, as in the folded backend)
            common = None if group.coefficient is None else group.coefficient * ir.scale
            if group.body not in raw:
                raw[group.body] = codegen.body_from_tensor(ir.bodies[group.body])
            if (group.body, common) not in bodies:
                bodies[group.body, common] = raw[group.body] if common is None else raw[group.body].scaled(common)
            sections = {}
            for kind, target in _TARGET.items():
                # Adjacent CD paths visit increasing per-edge weight offsets for better cache locality.
                paths = sorted(group.paths, key=lambda q: ir.paths[q].weight_offset) if kind == "c" else group.paths
                targets = sorted({target(ir.paths[q]) for q in paths})
                pointers, order = [0], []
                for block in targets:
                    order += [q for q in paths if target(ir.paths[q]) == block]
                    pointers.append(len(order))
                offset = len(self.itab)
                self.itab += pointers + [blocks[kind][block].offset for block in targets] + order
                sections[kind] = Section(offset, len(targets), any(writers[kind][block] > 1 for block in targets))
            self.groups.append(GroupPlan(index, bodies[group.body, common], group.mul1, common is None, sections))
            self.ir_nz += len(group.paths) * len(bodies[group.body, common].nonzeros)
        covered = sum(ir.paths[q].weight_numel for group in ir.groups for q in group.paths)
        assert covered == ir.weight_numel, "every weight column belongs to exactly one grouped path"
        self.classes = merged.plan_classes(ir, self.groups, self.itab)  # target classes (merged launches)

    def single_term_adjoint(self, dtype):
        """Bound generated adjoint IR by path count and emitted CG terms. Channels are tiled."""
        paths = len(self.ir.paths)
        if dtype == torch.float64:
            return paths >= 80 or self.ir_nz > 600
        return paths >= 100 or self.ir_nz > 1500

    def source(self, op: str, group: GroupPlan) -> str:
        """Generated source of the ``op`` kernel of ``group`` (cached)."""
        found = self._sources.get((op, group.index))
        if found is None:
            found = codegen.generate_source(op, group.body)
            self._sources[op, group.index] = found
        return found

    def merged_source(self, op: str, cls) -> str:
        """Generated source of the merged ``op`` kernel of the target class ``cls`` (cached)."""
        found = self._merged_sources.get((op, cls.groups))
        if found is None:
            found = codegen.generate_merged_source(op, cls.slots)
            self._merged_sources[op, cls.groups] = found
        return found

    def class_tiles(self, op: str, dtype: torch.dtype, cls, config: TritonConfig, device=None) -> Tuple[int, int, int]:
        """``(BE, BU, num_warps)`` of the merged ``op`` kernel of ``cls``: the tiles of its envelope body."""
        if self.static_node_budget(op, cls, config):
            body = merged.envelope(cls)
            unit = unit_key(op, dtype, body, cls.mul)
            tuned = _tuned_tiles(config.tuned) if config.tuned else {}
            channels = min(32, _next_pow2(cls.mul))
            arch = config.arch or _arch.device_tile_class(device)
            edges = _STATIC_FP32_EDGE_TILES.get((arch, cls.mul), 2) if dtype == torch.float32 else 2
            be, bu, warps = tuned.get(unit, (edges, channels, _cdiv(edges * channels, 32)))
            if max(body[:3]) >= 9:
                return 1, min(32, config.block_channels or bu), 1
            return config.block_edges or be, config.block_channels or bu, config.num_warps or warps
        return _unit_tiles(op, dtype, merged.envelope(cls), cls.mul, config, device)

    def static_node_budget(self, op, cls, config: TritonConfig) -> int:
        """Target-component budget of the chosen static node variant, or zero for table kernels."""
        budget = config.node_group_budget
        return budget if budget and op == "a" and static_node.eligible(self, cls) else 0

    def static_node_source(self, op, cls, budget: int, scalar_edge=False) -> static_node.Source:
        """Source and launch shape of the static node class, cached per grouping budget."""
        key = (op, cls.groups, budget, scalar_edge)
        found = self._node_sources.get(key)
        if found is None:
            found = static_node.source(self, op, cls, budget, scalar_edge=scalar_edge)
            self._node_sources[key] = found
        return found

    def operator_node_budget(self, op, config, policy, dtype=None, *, multi=False, device=None):
        """Target components per pack when one program grid can cover every class of this operator."""
        if config.node_group_budget == 0 or not static_node.operator_eligible(self, op, policy):
            return 0
        if config.node_group_budget:
            return config.node_group_budget
        if op == "a" and dtype == torch.float32:
            angular = max(static_node.envelope(self, op)[:3])
            if angular in (9, 11) and (config.arch or _arch.device_tile_class(device)) == "sm_90":
                return 24
            if angular in (9, 11) and len({cls.mul for cls in self.classes[op]}) == 1:
                return 32
            if angular <= 9:
                return 16
        if (
            op == "a"
            and dtype == torch.float64
            and not multi
            and (config.arch or _arch.device_tile_class(device)) == "sm_90"
            and max(static_node.envelope(self, op)[:3]) <= 7
        ):
            return 16
        return 8

    def operator_node_source(
        self,
        op,
        budget,
        scalar_edge=False,
        componentwise=False,
        dtype=None,
        terms=((0, 0, 0),),
        strided=False,
        factored=False,
        swizzled=False,
    ):
        key = (op, scalar_edge, budget, componentwise, dtype, terms, strided, factored, swizzled)
        found = self._node_sources.get(key)
        if found is None:
            found = static_node.operator_source(
                self,
                op,
                budget,
                scalar_edge=scalar_edge,
                componentwise=componentwise,
                dtype=dtype,
                terms=terms,
                strided=strided,
                factored=factored,
                swizzled=swizzled,
            )
            self._node_sources[key] = found
        return found

    def operator_node_sources(
        self,
        op,
        budget,
        scalar_edge=False,
        componentwise=False,
        dtype=None,
        terms=((0, 0, 0),),
        strided=False,
        factored=False,
        swizzled=False,
        split=False,
    ):
        key = (op, scalar_edge, budget, componentwise, dtype, terms, strided, factored, swizzled, "split", split)
        found = self._node_sources.get(key)
        if found is None:
            found = static_node.operator_sources(
                self,
                op,
                budget,
                scalar_edge=scalar_edge,
                componentwise=componentwise,
                dtype=dtype,
                terms=terms,
                strided=strided,
                factored=factored,
                swizzled=swizzled,
                split=split,
            )
            self._node_sources[key] = found
        return found

    def _static_node_entry(self, op, dtype, config, device, budget, terms=((0, 0, 0),), strided=False, factored=False):
        ir = self.ir
        if factored:
            be, bu, warps, scalar, compensated = static_node.product_rule_tiles(self, dtype, config, device)
        else:
            be, bu, warps, scalar, compensated = static_node.operator_tiles(self, op, dtype, config, device)
        componentwise = op == "b" and scalar and dtype == torch.float64
        source = self.operator_node_source(
            op,
            budget,
            scalar_edge=scalar,
            componentwise=componentwise,
            dtype=dtype,
            terms=terms,
            strided=strided,
            factored=factored,
        )
        kernel = static_node.load_kernel(source, self._kernel_keys)
        interpreted = is_interpreted(kernel)
        mul = max(width for width, _ in source.widths)
        stride_in, stride_out = (ir.dim_in1, ir.dim_out) if op == "a" else (ir.dim_out, ir.dim_in1)
        head = (0, source.num_packs, mul, stride_in, ir.dim_in2, ir.weight_numel, stride_out)
        meta = dict(
            BE=be,
            BU=bu,
            STAGES=config.num_stages or 1,
            COALESCED=config.node_coalesced,
            SCALAR_EDGE=scalar,
            COMPENSATED=compensated,
        )
        if (
            op == "a"
            and not factored
            and dtype == torch.float32
            and budget == 32
            and len(terms) == 1
            and not interpreted
            and device is not None
            and device.type == "cuda"
            and torch.version.hip is None
            and (config.arch or _arch.device_tile_class(device)) == "sm_120"
            and len(source.widths) == 1
            and max(static_node.envelope(self, op)[:3]) == 9
        ):
            # Eight packed C6 targets can use more registers than Blackwell's
            # occupancy target. Offline ptxas reaches this cap without spills.
            meta["maxnreg"] = 96
        if len(source.widths) == 1:
            grid = (source.num_packs, _cdiv(mul, bu))
        else:
            grid = (sum(count * _cdiv(width, bu) for width, count in source.widths), 1)
        return _Launch(kernel, interpreted, grid, be, head, (), meta, warps, f"static:{op}:{mul}")

    def _operator_entries(self, op, dtype, config, policy, compute, device):
        if op == "cd" and self._static_cd_enabled(dtype, config, policy, device):
            return any(not source.all_targets for source in self.static_cd_sources()), self._resolve_static_cd(
                dtype, config, compute, device
            )
        budget = self.operator_node_budget(op, config, policy, dtype, device=device)
        if budget:
            tile_class = config.arch or _arch.device_tile_class(device)
            widths = {cls.mul for cls in self.classes[op]}
            can_split_a = (
                op == "a"
                and dtype == torch.float32
                and tile_class == "sm_90"
                and len(widths) == 1
                and max(static_node.envelope(self, "a")[:3]) in (9, 11)
            )
            if can_split_a:
                be, bu, warps, scalar, compensated = static_node.operator_tiles(self, "a", dtype, config, device)
                sources = self.operator_node_sources("a", budget, scalar_edge=scalar, dtype=dtype, swizzled=True, split=True)
                if len(sources) > 1:
                    ir = self.ir
                    mul = next(iter(widths))
                    num_tiles = _cdiv(mul, bu)
                    entries = []
                    for index, source in enumerate(sources):
                        kernel = static_node.load_kernel(source, self._kernel_keys)
                        interpreted = is_interpreted(kernel)
                        head = (0, source.num_packs, mul, ir.dim_in1, ir.dim_in2, ir.weight_numel, ir.dim_out)
                        meta = dict(
                            BE=be,
                            BU=bu,
                            STAGES=config.num_stages or 1,
                            COALESCED=config.node_coalesced,
                            SCALAR_EDGE=scalar,
                            COMPENSATED=compensated,
                            NODE_MAJOR=False,
                        )
                        entries.append(
                            _Launch(
                                kernel,
                                interpreted,
                                (num_tiles,),
                                be,
                                head,
                                (),
                                meta,
                                warps,
                                f"static:a:{mul}:p{index}",
                                None,
                                source.cost,
                                swizzled=True,
                            )
                        )
                    return self.empty_blocks[op], tuple(entries)
            entry = self._static_node_entry(op, dtype, config, device, budget)
            return self.empty_blocks[op], (entry,)
        entries = [
            (self._resolve_class if kind == "class" else self._resolve)(op, dtype, config, compute, unit, device)
            for kind, unit in merged.launch_units(self, op, policy)
        ]
        return merged.zero_fill(self, op, policy), entries

    def resolve(
        self, op: str, dtype: torch.dtype, variant: str, compute=(True, True), device=None, ordered=False, interpret=None
    ) -> Tuple[bool, Tuple[_Launch, ...]]:
        """``(zero_fill, launches)`` of operator ``op`` (``"a"``, ``"b"``, ``"cd"``) for ``dtype`` and ``variant``: whether
        the output must be zero-filled, and the launches in order, one per merged target class or group under the merge
        policy of the variant (`te3nn.kernels.backends.triton.merged.launch_units`; merging off: one per group, in
        group order). Kernels are loaded on first use; cached per interpreter mode and device."""
        if interpret is None:
            interpret = interpret_mode()
        key = (op, dtype, variant, compute, interpret, device, ordered)
        found = self._launches.get(key)
        if found is None:
            with _LOCK, _eager():
                found = self._launches.get(key)
                if found is None:
                    config, policy = parse_variant(variant), merged.parse_merge(variant)
                    launches = []
                    zero_fill, entries = self._operator_entries(op, dtype, config, policy, compute, device)
                    for entry in entries:
                        if op == "cd" and not entry.interpreted:
                            entry.meta["enable_fp_fusion"] = _CD_ENABLE_FP_FUSION
                        if config.num_stages is not None and not entry.interpreted:
                            entry.meta["num_stages"] = config.num_stages
                        if op in ("a", "b"):
                            entry.meta["ORDERED"] = bool(ordered)
                        if not entry.interpreted:
                            entry = entry._replace(
                                eager=_eager_launch.prepare(entry.kernel, device, entry.meta, entry.num_warps)
                            )
                        launches.append(entry)
                    found = (zero_fill, tuple(launches))
                    self._launches[key] = found
        return found

    def launches(self, op: str, dtype: torch.dtype, variant: str, compute=(True, True), device=None) -> Tuple[_Launch, ...]:
        """The resolved launches of operator ``op`` for ``dtype`` and ``variant`` (see `resolve`)."""
        return self.resolve(op, dtype, variant, compute, device)[1]

    def _resolve_class(self, op: str, dtype: torch.dtype, config: TritonConfig, compute, cls, device) -> _Launch:
        ir = self.ir
        block_edges, channels, warps = self.class_tiles(op, dtype, cls, config, device)
        unit = f"class:{cls.kind}:{cls.groups[0]}"
        budget = self.static_node_budget(op, cls, config)
        if budget:
            description = self.static_node_source(op, cls, budget, scalar_edge=block_edges == 1)
            kernel = static_node.load_kernel(description, self._kernel_keys)
            targets = description.num_packs
            stride_in, stride_out = (ir.dim_in1, ir.dim_out) if op == "a" else (ir.dim_out, ir.dim_in1)
            head = (0, targets, cls.mul, stride_in, ir.dim_in2, ir.weight_numel, stride_out)
            grid_tail = (targets, _cdiv(cls.mul, channels))
            meta = dict(
                BE=block_edges,
                BU=channels,
                STAGES=config.num_stages or 1,
                COALESCED=config.node_coalesced,
                SCALAR_EDGE=block_edges == 1,
                COMPENSATED=False,
            )
            return _Launch(kernel, is_interpreted(kernel), grid_tail, block_edges, head, (), meta, warps, unit)
        kernel = codegen.load_merged_kernel(op, cls.slots, source=self.merged_source(op, cls), owner=self._kernel_keys)
        if op == "cd":
            channel_tiles = _cdiv(cls.mul, channels)
            meta = dict(
                BE=block_edges,
                BU=channels,
                SPLIT_U=channel_tiles > 1,
                PIPE_STAGES=config.num_stages,
                COMPUTE_DY=bool(compute[0]),
                COMPUTE_DW=bool(compute[1]),
            )
            tail = (ir.dim_out, ir.dim_in1, ir.dim_in2, ir.weight_numel, ir.dim_in2, ir.weight_numel)
            head, grid_tail = (cls.offset, cls.num_targets), (cls.num_targets, channel_tiles)
            return _Launch(kernel, is_interpreted(kernel), grid_tail, block_edges, head, tail, meta, warps, unit)
        head = (cls.offset, cls.num_targets, cls.mul)
        if op == "a":
            head += (ir.dim_in1, ir.dim_in2, ir.weight_numel, ir.dim_out)
        else:
            head += (ir.dim_out, ir.dim_in2, ir.weight_numel, ir.dim_in1)
        grid_tail = (cls.num_targets, _cdiv(cls.mul, channels))
        meta = dict(BE=block_edges, BU=channels)
        return _Launch(kernel, is_interpreted(kernel), grid_tail, block_edges, head, (), meta, warps, unit)

    def _resolve(self, op: str, dtype: torch.dtype, config: TritonConfig, compute, gp: GroupPlan, device=None) -> _Launch:
        ir = self.ir
        block_edges, channels, warps = _unit_tiles(op, dtype, gp.body, gp.mul, config, device)
        kernel = codegen.load_kernel(op, gp.body, source=self.source(op, gp), owner=self._kernel_keys)
        interpreted = is_interpreted(kernel)
        if op == "cd":
            section = gp.sections["c"]
            channel_tiles = _cdiv(gp.mul, channels)
            meta = dict(
                BE=block_edges,
                BU=channels,
                SPLIT_U=channel_tiles > 1,
                PIPE_STAGES=config.num_stages,
                COMPUTE_DY=bool(compute[0]),
                COMPUTE_DW=bool(compute[1]),
                PATH_COEF=gp.path_coef,
                ACCUMULATE=section.accumulate,
            )
            head = (section.offset, section.num_targets)
            tail = (gp.mul, ir.dim_out, ir.dim_in1, ir.dim_in2, ir.weight_numel, ir.dim_in2, ir.weight_numel)
            grid_tail = (section.num_targets, channel_tiles)
        else:
            section = gp.sections[op]
            meta = dict(BE=block_edges, BU=channels, PATH_COEF=gp.path_coef, ACCUMULATE=section.accumulate)
            head = (section.offset, section.num_targets, gp.mul)
            if op == "a":
                head += (ir.dim_in1, ir.dim_in2, ir.weight_numel, ir.dim_out)
            else:
                head += (ir.dim_out, ir.dim_in2, ir.weight_numel, ir.dim_in1)
            tail = ()
            grid_tail = (section.num_targets, _cdiv(gp.mul, channels))
        return _Launch(kernel, interpreted, grid_tail, block_edges, head, tail, meta, warps, f"group:{gp.index}")

    def cd_reduction(self):
        interpret = interpret_mode()
        found = self._cd_reductions.get(interpret)
        if found is None:
            with _LOCK, _eager():
                found = codegen.load_cd_reduction(self._kernel_keys)
                self._cd_reductions[interpret] = found
        return found

    def _bound_launch(self, key, prepare):
        if key not in self._bound_launches:
            with _LOCK, _eager():
                if key not in self._bound_launches:
                    if len(self._bound_launches) >= _BOUND_SHAPES:
                        self._bound_launches.pop(next(iter(self._bound_launches)))
                    self._bound_launches[key] = prepare()
        return self._bound_launches.get(key)

    def cd_reduction_submit(self, device, dtype, tiles, count):
        """Bind a fixed reduction geometry without capturing tensor addresses."""
        if device.type != "cuda" or interpret_mode():
            return None

        def prepare():
            meta = dict(TILE_COUNT=tiles, BLOCK=256)
            launcher = _eager_launch.prepare(self.cd_reduction(), device, meta, 4)
            return launcher.bind((_cdiv(count, 256),), (count,), device, 2) if launcher is not None else None

        return self._bound_launch(("reduce_dy", device, dtype, tiles, count), prepare)

    def bcd_enabled(self, variant, device, interpret):
        if not interpret and device is not None and (device.type != "cuda" or torch.version.hip is not None):
            return False
        found = self._bcd_policies.get(variant)
        if found is not None:
            return found
        config, policy = parse_variant(variant), merged.parse_merge(variant)
        found = (
            config.cd_static is not False
            and config.node_group_budget != 0
            and policy.enabled
            and (
                policy.max_nonzeros == merged.DEFAULT_MAX_NONZEROS
                or all(cls.nonzeros <= policy.max_nonzeros for op in ("b", "c") for cls in self.classes.get(op, ()))
            )
            and static_bcd.eligible(self)
        )
        self._bcd_policies[variant] = found
        return found

    def resolve_bcd(self, dtype, variant, needs, device=None, interpret=None, *, seeds=()):
        """Resolve source kernels and the canonical dy plane count.

        A double adjoint supplies the three seed flags and also receives the cost
        of each source kernel for balancing its launches against A3.
        """
        if interpret is None:
            interpret = interpret_mode()
        key = (dtype, variant, needs, device, interpret, seeds)
        if key not in self._bcd_entries:
            with _LOCK, _eager():
                if key not in self._bcd_entries:
                    self._bcd_entries[key] = self._resolve_bcd_entries(dtype, variant, needs, device, interpret, seeds)
        return self._bcd_entries[key]

    def _resolve_bcd_entries(self, dtype, variant, needs, device, interpret, seeds):
        if not self.bcd_enabled(variant, device, interpret):
            return None
        generator = static_bcd2 if seeds else static_bcd
        bu, warps = generator.tiles(self, dtype)
        tile_class = parse_variant(variant).arch or _arch.device_tile_class(device)
        swizzled = tile_class == "sm_90" and dtype == torch.float32
        source_key = (generator, dtype, bu, tile_class)
        sources = self._bcd_sources.get(source_key)
        if sources is None:
            sources = self._bcd_sources[source_key] = generator.sources(self, dtype, bu, tile_class=tile_class)
        ir = self.ir
        meta = dict(
            BU=bu,
            G_STRIDE=ir.dim_out,
            X_STRIDE=ir.dim_in1,
            Y_STRIDE=ir.dim_in2,
            W_STRIDE=ir.weight_numel,
        )
        if seeds:
            meta.update(zip(("HAVE_RX", "HAVE_RY", "HAVE_RW"), seeds))
            meta.update(zip(("COMPUTE_HX", "COMPUTE_HY", "COMPUTE_HW"), needs))
        else:
            meta.update(zip(("COMPUTE_DX", "COMPUTE_DY", "COMPUTE_DW"), needs))
        entries = []
        # Large FP64 second adjoints exceed the register file when all three outputs share a launch.
        split_hx = seeds and tile_class == "sm_90" and dtype == torch.float64 and static_bcd.max_angular(self) >= 9
        if tile_class == "sm_90":
            meta["NODE_MAJOR"] = not swizzled
        for source in sources:
            kernel = generator.load_kernel(source, self._kernel_keys)
            interpreted = is_interpreted(kernel)
            groups = (("HX",), ("HY", "HW")) if split_hx else ()
            for options in _output_options(dict(meta, BU=source.bu), groups):
                if not interpreted:
                    options.update(enable_fp_fusion=True, num_stages=1)
                prepared = None if interpreted else _eager_launch.prepare(kernel, device, options, warps)
                unit = "static:bcd2" if seeds else "static:bcd"
                entries.append(
                    _Launch(
                        kernel,
                        interpreted,
                        (source.part_count,),
                        1,
                        (),
                        (),
                        options,
                        warps,
                        unit,
                        prepared,
                        source.cost,
                        swizzled=swizzled,
                    )
                )
        result = tuple(entries), sum(source.part_count for source in sources)
        return (*result, tuple(entry.cost for entry in entries)) if seeds else result

    def bind_static_bcd(self, entries, dtype, variant, needs, device, num_nodes, edges):
        if entries[0].eager is None:
            return None
        key = ("bcd", dtype, variant, needs, device, num_nodes, edges)
        return self._bound_launch(
            key,
            lambda: tuple(entry.eager.bind(entry.node_grid(num_nodes), (edges,), device, 10) for entry in entries),
        )

    def resolve_a3(self, dtype, variant, seeds, device, ordered, interpret):
        key = ("a3", dtype, variant, seeds, device, ordered, interpret)
        if key not in self._launches:
            with _LOCK, _eager():
                if key not in self._launches:
                    config = parse_variant(variant)
                    budget = self.operator_node_budget(
                        "a", config, merged.parse_merge(variant), dtype, multi=True, device=device
                    )
                    if not budget:
                        return None
                    terms = tuple(t for t, have in zip(((1, 0, 0), (0, 1, 0), (0, 0, 1)), seeds) if have)
                    tile_class = config.arch or _arch.device_tile_class(device)
                    widths = {cls.mul for cls in self.classes["a"]}
                    can_split = (
                        tile_class == "sm_90"
                        and len(widths) == 1
                        and (dtype == torch.float32 or max(static_node.envelope(self, "a")[:3]) <= 7)
                    )
                    sources = ()
                    if can_split:
                        be, bu, warps, scalar, compensated = static_node.product_rule_tiles(self, dtype, config, device)
                        sources = self.operator_node_sources(
                            "a",
                            budget,
                            scalar_edge=scalar,
                            dtype=dtype,
                            terms=terms,
                            factored=True,
                            swizzled=True,
                            split=True,
                        )
                    if len(sources) > 1:
                        ir = self.ir
                        mul = next(iter(widths))
                        num_tiles = _cdiv(mul, bu)
                        entries = []
                        for index, source in enumerate(sources):
                            kernel = static_node.load_kernel(source, self._kernel_keys)
                            interpreted = is_interpreted(kernel)
                            head = (0, source.num_packs, mul, ir.dim_in1, ir.dim_in2, ir.weight_numel, ir.dim_out)
                            meta = dict(
                                BE=be,
                                BU=bu,
                                STAGES=config.num_stages or 1,
                                COALESCED=config.node_coalesced,
                                SCALAR_EDGE=scalar,
                                COMPENSATED=compensated,
                                ORDERED=ordered,
                                NODE_MAJOR=False,
                            )
                            if not interpreted:
                                meta.update(enable_fp_fusion=True, num_stages=1)
                            eager = None if interpreted else _eager_launch.prepare(kernel, device, meta, warps)
                            entries.append(
                                _Launch(
                                    kernel,
                                    interpreted,
                                    (num_tiles,),
                                    be,
                                    head,
                                    (),
                                    meta,
                                    warps,
                                    f"static:a3:{mul}:p{index}",
                                    eager,
                                    source.cost,
                                    swizzled=True,
                                )
                            )
                        self._launches[key] = tuple(entries)
                    else:
                        entry = self._static_node_entry("a", dtype, config, device, budget, terms, factored=True)
                        entry.meta["ORDERED"] = ordered
                        if not entry.interpreted:
                            entry.meta.update(enable_fp_fusion=True, num_stages=1)
                            entry = entry._replace(
                                eager=_eager_launch.prepare(entry.kernel, device, entry.meta, entry.num_warps)
                            )
                        self._launches[key] = entry
        return self._launches[key]

    def resolve_a6(self, dtype, variant, seeds, compute_g, ordered, device, interpret, nodes, edges, primals=(True,) * 4):
        """Resolve the independently submittable third-adjoint output packs for this mask."""
        key = ("a6", dtype, variant, seeds, compute_g, ordered, device, interpret, nodes, edges, primals)
        if key not in self._o3_entries:
            with _LOCK, _eager():
                if key not in self._o3_entries:
                    if not self.bcd_enabled(variant, device, interpret):
                        return None
                    tile_class = parse_variant(variant).arch or _arch.device_tile_class(device)
                    heavy = tile_class == "sm_90" and (dtype == torch.float64 or static_bcd.max_angular(self) >= 9)
                    budget = 8 if heavy else 16
                    stream_components = tile_class == "sm_90"
                    tile_components = stream_components and dtype == torch.float64 and static_bcd.max_angular(self) >= 11
                    source_key = ("a6", budget, stream_components, tile_components)
                    sources = self._o3_sources.get(source_key)
                    if sources is None:
                        sources = self._o3_sources[source_key] = static_node3.sources(
                            self,
                            budget,
                            stream_components=stream_components,
                            split=stream_components,
                            tile_components=tile_components,
                        )
                    entries = []
                    for source in sources:
                        if not source.num_packs:
                            continue
                        max_width = max(width for width, _ in source.widths)
                        bu = min(64 if heavy else 128, max(32, _next_pow2(max_width))) if tile_class == "sm_90" else 32
                        warps = bu // 32
                        meta = dict(
                            N=nodes,
                            ORDERED=ordered,
                            BU=bu,
                            HAVE_RX=seeds[0],
                            HAVE_RY=seeds[1],
                            HAVE_RW=seeds[2],
                            HAVE_SX=seeds[4],
                            HAVE_SY=seeds[5],
                            HAVE_SW=seeds[6],
                            COMPUTE_G=compute_g,
                            HAVE_X=primals[1],
                            HAVE_Y=primals[2],
                            HAVE_W=primals[3],
                        )
                        if stream_components:
                            meta["NODE_MAJOR"] = False
                        kernel = static_node3.load_kernel(source, self._kernel_keys)
                        interpreted = is_interpreted(kernel)
                        options = meta if interpreted else dict(meta, enable_fp_fusion=True, num_stages=1)
                        eager = None if interpreted else _eager_launch.prepare(kernel, device, options, warps)
                        cost = source.cost if tile_class == "sm_90" else sum(w * n for w, n in source.widths)
                        entry = _Launch(
                            kernel,
                            interpreted,
                            (_cdiv(max_width, bu),) if stream_components else (source.num_packs, _cdiv(max_width, bu)),
                            1,
                            (),
                            (self.ir.dim_in1, self.ir.dim_in2, self.ir.weight_numel, self.ir.dim_out),
                            options,
                            warps,
                            f"static:a6:{cost}",
                            eager,
                            source.cost,
                            swizzled=stream_components,
                        )
                        entries.append(entry)
                    self._o3_entries[key] = (tuple(entries) if stream_components else entries[0]) if entries else None
        return self._o3_entries[key]

    def resolve_bcd3(self, dtype, variant, seeds, needs, device, interpret, primals=(True,) * 4, *, workspace=False):
        """Resolve source-stationary third-adjoint launches, retaining their bundle costs."""
        key = ("bcd3", dtype, variant, seeds, needs, device, interpret, primals)
        if key not in self._o3_entries:
            with _LOCK, _eager():
                if key not in self._o3_entries:
                    if not self.bcd_enabled(variant, device, interpret):
                        return None
                    bu, warps = static_bcd3.tiles(self, dtype)
                    tile_class = parse_variant(variant).arch or _arch.device_tile_class(device)
                    swizzled = tile_class == "sm_90"
                    source_key = (static_bcd3, dtype, bu, tile_class)
                    sources = self._bcd_sources.get(source_key)
                    if sources is None:
                        sources = self._bcd_sources[source_key] = static_bcd3.sources(self, dtype, bu, tile_class=tile_class)
                    meta = dict(
                        BU=bu,
                        G_STRIDE=self.ir.dim_out,
                        X_STRIDE=self.ir.dim_in1,
                        Y_STRIDE=self.ir.dim_in2,
                        W_STRIDE=self.ir.weight_numel,
                    )
                    meta.update(zip(("HAVE_G", "HAVE_X", "HAVE_Y", "HAVE_W"), primals))
                    meta.update(zip(("HAVE_RX", "HAVE_RY", "HAVE_RW", "HAVE_SG", "HAVE_SX", "HAVE_SY", "HAVE_SW"), seeds))
                    meta.update(
                        zip(("COMPUTE_DX", "COMPUTE_DRX", "COMPUTE_DY", "COMPUTE_DRY", "COMPUTE_DW", "COMPUTE_DRW"), needs)
                    )
                    entries = []
                    for source in sources:
                        kernel = static_bcd3.load_kernel(source, self._kernel_keys)
                        interpreted = is_interpreted(kernel)
                        options = dict(meta, BU=source.bu, ROLE_X=source.role in ("x", "dx", "drx"))
                        if swizzled:
                            options["NODE_MAJOR"] = False
                        if source.role in ("dx", "drx"):
                            options["COMPUTE_DRX" if source.role == "dx" else "COMPUTE_DX"] = False
                        for options in _output_options(options, source.output_groups):
                            if not interpreted:
                                options.update(enable_fp_fusion=True, num_stages=1)
                            eager = None if interpreted else _eager_launch.prepare(kernel, device, options, warps)
                            entries.append(
                                _Launch(
                                    kernel,
                                    interpreted,
                                    (source.part_count,),
                                    1,
                                    (),
                                    (),
                                    options,
                                    warps,
                                    f"static:bcd3:{source.role}:{source.cost}",
                                    eager,
                                    source.cost,
                                    swizzled=swizzled,
                                    x_part=source.x_part,
                                )
                            )
                    parts = sum(s.y_planes for s in sources)
                    ranges = tuple(block for s in sources for block in s.x_ranges)
                    extra = max((count - 1 for _, _, count in ranges), default=0) if any(needs[:2]) else 0
                    add = static_bcd3.add_dx_kernel(ranges, self.ir.dim_in1, self._kernel_keys) if extra else None
                    self._o3_entries[key] = tuple(entries), parts, tuple(e.cost for e in entries), (extra, add)
        result = self._o3_entries[key]
        return result if workspace else result[:3]

    def static_cd_sources(self) -> Tuple[static_cd.Source, ...]:
        if self._static_cd_sources is None:
            self._static_cd_sources = static_cd.sources(self) if static_cd.eligible(self) else ()
        return self._static_cd_sources

    def _static_cd_enabled(self, dtype, config: TritonConfig, policy, device=None):
        if not policy.enabled or config.cd_static is False:
            return False
        # The default table-merge limit measures an entire class. Static CD
        # instead bounds individual packs before generating an outlined body.
        if policy.max_nonzeros != merged.DEFAULT_MAX_NONZEROS and any(
            cls.nonzeros > policy.max_nonzeros for cls in self.classes.get("c", ())
        ):
            return False
        if config.cd_static is None:
            tile_class = config.arch or _arch.device_tile_class(device)
            if tile_class not in ("sm_80", "sm_89", "sm_90", "sm_120") and not interpret_mode():
                return False
        return bool(self.static_cd_sources())

    def static_cd_tiles(self, source, dtype, config: TritonConfig, device=None):
        """Resolve tiles for static CD, where path metadata no longer occupies registers."""
        unit = unit_key("cd", dtype, source.body, source.mul)
        tuned = _tuned_tiles(config.tuned) if config.tuned else {}
        angular = max(source.body[:3])
        # Only pad the tail U tile. A smaller one-dimensional tile also keeps
        # the high-degree static kernel out of Blackwell's 2D reduction lowering.
        if dtype == torch.float32 and angular <= 7 and source.mul in (64, 128):
            bu = source.mul
        else:
            bu = min(32 if dtype == torch.float64 or angular >= 9 or source.mul % 64 else 64, _next_pow2(source.mul))
        if angular >= 9 and dtype == torch.float64:
            bu = 16
        be = max(1, min(4, 64 // bu)) if dtype == torch.float32 and angular <= 7 else 1
        warps = max(1, _cdiv(be * bu, 32))
        tile_class = config.arch or _arch.device_tile_class(device)
        if tile_class in ("sm_89", "sm_120"):
            # Both RTX cards benefit from packing four U16 edges into an FP64 CD program.
            if bu == 16 and dtype == torch.float64 and angular <= 7:
                # The large SOC fallback otherwise reshuffles its FP64 partials
                # through shared memory. Two U16 edges fit in one warp.
                be, warps = (2, 1) if tile_class == "sm_120" and self.ir_nz > 4000 else (4, 2)
            elif bu <= 32 and dtype == torch.float32:
                warps = 1
        be, bu, warps = tuned.get(unit, (be, bu, warps))
        bu = min(config.cd_block_channels or bu, _next_pow2(source.mul))
        be = 1 if angular >= 9 else config.block_edges or be
        if (config.arch or _arch.device_tile_class(device)) == "sm_120" and angular >= 9:
            return 1, min(bu, 32), 1
        return be, bu, config.num_warps or warps

    def _resolve_static_cd(self, dtype, config: TritonConfig, compute, device=None, sources=None) -> Tuple[_Launch, ...]:
        ir = self.ir
        entries = []
        dy_tile_offset = 0
        for source in self.static_cd_sources() if sources is None else sources:
            block_edges, channels, warps = self.static_cd_tiles(source, dtype, config, device)
            channel_tiles = _cdiv(source.mul, channels)
            kernel = static_cd.load_kernel(source, self._kernel_keys)
            meta = dict(
                BE=block_edges,
                BU=channels,
                COMPUTE_DY=bool(compute[0]),
                COMPUTE_DW=bool(compute[1]),
                DY_TILE_OFFSET=dy_tile_offset,
            )
            tail = (source.mul, ir.dim_out, ir.dim_in1, ir.dim_in2, ir.weight_numel)
            grid_tail = (source.num_packs, channel_tiles)
            entries.append(
                _Launch(
                    kernel, is_interpreted(kernel), grid_tail, block_edges, (), tail, meta, warps, f"static:cd:{source.mul}"
                )
            )
            dy_tile_offset += source.num_parts * channel_tiles
        return tuple(entries)

    def resolve_cd_multi(self, dtype, variant, device, terms):
        key = (dtype, variant, device, interpret_mode(), terms)
        found = self._static_cd_multi.get(key)
        if found is None:
            with _LOCK, _eager():
                found = self._static_cd_multi.get(key)
                if found is None:
                    config = parse_variant(variant)
                    if not self._static_cd_enabled(dtype, config, merged.parse_merge(variant), device):
                        found = (False, (), 0)
                    else:
                        sources = self.static_cd_sources()
                        channels = min(self.static_cd_tiles(source, dtype, config, device)[1] for source in sources)
                        key_source, name, text, work, tiles = static_cd.unified_multi_source(self, terms, channels)
                        kernel = codegen._load_cached(
                            ("static-cd-multi", key_source, codegen._interpret()),
                            lambda: name,
                            lambda: text,
                            self._kernel_keys,
                        )
                        interpreted = is_interpreted(kernel)
                        meta = dict(
                            BE=1,
                            BU=channels,
                            COMPUTE_DY=bool(terms[0]),
                            COMPUTE_DW=bool(terms[1]),
                            DY_TILE_OFFSET=0,
                        )
                        ir = self.ir
                        tail = (0, ir.dim_out, ir.dim_in1, ir.dim_in2, ir.weight_numel)
                        warps = max(1, _cdiv(channels, 32))
                        prepared = None
                        if not interpreted:
                            meta.update(enable_fp_fusion=_CD_ENABLE_FP_FUSION, num_stages=1)
                            prepared = _eager_launch.prepare(kernel, device, meta, warps)
                        entry = _Launch(kernel, interpreted, (work,), 1, (), tail, meta, warps, "static:cd:multi", prepared)
                        found = (True, (entry,), tiles)
                    self._static_cd_multi[key] = found
        return found

    def tables(self, device: torch.device, dtype: torch.dtype, tracing: bool = False) -> Tuple[Tensor, Tensor]:
        """``(itab, ctab)`` on ``device``: the int64 table and the coefficients in ``dtype`` (cached unless tracing)."""
        if tracing:
            return (
                torch.tensor(self.itab, dtype=torch.int64, device=device),
                torch.tensor(self.coef, dtype=dtype, device=device),
            )
        key = (device, dtype)
        found = self._tables.get(key)
        if found is None:
            with _LOCK:
                found = self._tables.get(key)
                if found is None:
                    found = (
                        torch.tensor(self.itab, dtype=torch.int64, device=device),
                        torch.tensor(self.coef, dtype=dtype, device=device),
                    )
                    self._tables[key] = found
        return found


def get_plan(problem) -> Plan:
    """The cached `Plan` of a problem (a `TPProblemIR`, its problem string or key; problem strings are memoized as
    given, so that a call does not re-derive their key).

    A plan belongs to the registration of its problem in `te3nn.kernels.ops` (a `TPProblemIR` passed here is registered,
    with that object as an owner) and is dropped with it; it is then rebuilt on demand."""
    if type(problem) is str:
        plan = _PLANS.get(problem)
        if plan is not None:
            return plan
    if isinstance(problem, TPProblemIR):
        ir, key = problem, problem.key
    else:
        ir, key = None, problem_key(problem)
    plan = _PLANS.get(key)
    if plan is None:
        if ir is not None:
            _registry.register_problem(ir)
        ir = _registry.get_problem(key if ir is not None else problem)  # the registry's copy, not the caller's object
        with _LOCK, _eager():
            plan = _PLANS.get(key)
            if plan is None:
                plan = Plan(ir)
                _PLANS[key] = plan
        _registry._use(key)
    if type(problem) is str and problem != key:
        with _LOCK:
            if len(_PLANS) > 8192:  # (problem strings of discarded IRs; the keyed entries are rebuilt on demand)
                _PLANS.clear()
                _PLANS[key] = plan
            _PLANS[problem] = plan
    return plan


def _forget(key: str) -> None:
    """Eviction hook of the problem registry (`te3nn.kernels.ops.add_eviction_hook`): drop the plan of ``key``, with the
    problem strings memoized for it, and its variant. A configuration set for the problem (`set_config`) is kept."""
    with _LOCK:
        plan = _PLANS.pop(key, None)
        _VARIANTS.pop(key, None)
        if plan is not None:
            for alias in [k for k, v in _PLANS.items() if v is plan]:
                del _PLANS[alias]


_registry.add_eviction_hook(_forget)


def tables(plan: Plan, device: torch.device, dtype: torch.dtype, tracing: bool = False) -> Tuple[Tensor, Tensor]:
    """``(itab, ctab)`` of ``plan`` on ``device`` (see `Plan.tables`)."""
    return plan.tables(device, dtype, tracing)


def _unit_tiles(op: str, dtype: torch.dtype, body: codegen.Body, mul: int, config: TritonConfig, device=None):
    """``(BE, BU, num_warps)`` of one launch (a group's body, or a merged class's envelope body) on ``device`` (``None``
    when the variant is computed): every launch resolves its tiles here, from the tile table of the device's
    architecture (`te3nn.kernels.backends.triton.arch.device_tile_class`; ``config.arch`` overrides it)."""
    return tiles(op, dtype, body, mul, config, None if device is None else _arch.device_tile_class(device))


@contextlib.contextmanager
def _eager():
    """Host-side tensor code (the CG bodies of a plan) runs on real CPU tensors even while tracing."""
    try:
        from torch.utils._python_dispatch import _disable_current_modes
    except ImportError:  # pragma: no cover - old torch
        yield
        return
    with _disable_current_modes():
        yield


def _tracing_mode_active() -> bool:
    get_mode = getattr(torch._C, "_get_dispatch_mode", None)
    keys = getattr(torch._C, "_TorchDispatchModeKey", None)
    if get_mode is None or keys is None:  # pragma: no cover - old torch: any dispatch mode counts
        stack_len = getattr(torch._C, "_len_torch_dispatch_stack", None)
        return stack_len is not None and stack_len() > 0
    return any(get_mode(getattr(keys, name)) is not None for name in ("FAKE", "PROXY", "FUNCTIONAL") if hasattr(keys, name))


def is_tracing(*tensors) -> bool:
    """True while torch.compile / torch.export / AOTI / make_fx trace: dynamo is compiling, a tensor is fake or
    functional, or a fake / proxy / functionalization mode is active.

    Other dispatch modes (``FlopCounterMode``, debugging or logging modes) are not tracing: under them the kernels are
    launched eagerly, exactly as without the mode.
    """
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and getattr(compiler, "is_compiling", lambda: False)():
        return True
    try:
        from torch._subclasses.fake_tensor import is_fake
    except ImportError:  # pragma: no cover - old torch (the Triton backend needs torch >= 2.6 anyway)
        return _tracing_mode_active()
    for t in tensors:
        if t is not None and (is_fake(t) or torch._is_functional_tensor(t)):
            return True
    return _tracing_mode_active()


def _state_query(name: str, unknown):
    """``torch._C.<name>`` (a state query), or a function answering ``unknown`` (= "not plainly eager")."""
    fn = getattr(torch._C, name, None)
    return fn if fn is not None else (lambda: unknown)


_compiling_now = getattr(getattr(torch, "compiler", None), "is_compiling", None) or (lambda: True)
_dispatch_modes = _state_query("_len_torch_dispatch_stack", 1)  # every dispatch mode, fake / proxy / functional included
_function_modes = _state_query("_is_torch_function_mode_enabled", True)
_functorch_active = _state_query("_are_functorch_transforms_active", True)
_jit_tracing = _state_query("_get_tracing_state", True)  # torch.jit.trace
_PLAIN_TENSORS = (Tensor, torch.nn.Parameter)


_functorch_c = getattr(torch._C, "_functorch", None)
_legacy_batched = getattr(_functorch_c, "is_legacy_batchedtensor", None)
_functorch_level = getattr(_functorch_c, "maybe_get_level", None)


def _wrapped(t) -> bool:
    """``t`` wraps another tensor although its type is `torch.Tensor`: a legacy batched tensor (the batched gradients of
    ``torch.autograd.grad(..., is_grads_batched=True)`` and ``torch.autograd.functional.jacobian / hessian(...,
    vectorize=True)``), a functorch wrapper (batched or gradient-tracking, also one that escaped its transform), or a
    functional tensor. Its storage cannot be handed to a kernel; the dispatcher (torch's batching fallback) handles it.
    Unknown on this torch: assumed wrapped."""
    if _legacy_batched is None or _functorch_level is None:
        return True
    return _legacy_batched(t) or _functorch_level(t) != -1 or torch._is_functional_tensor(t)


def plain_eager(tensors, wrappable: Optional[int] = None) -> bool:
    """True when nothing traces or intercepts a call with ``tensors`` (``None`` entries allowed): dynamo is not
    compiling, no dispatch mode (fake, proxy, functional or any other) and no ``__torch_function__`` mode is active, no
    functorch transform, no ``torch.jit.trace``, and every tensor is a plain `torch.Tensor` (or parameter) that wraps
    nothing (`_wrapped`, checked for the first ``wrappable`` tensors, default all: the floating-point operands, the only
    ones autograd or functorch hand over wrapped). Then `is_tracing` is false; about 1-3 us (the eager fast path and the
    runner check this first)."""
    if _compiling_now() or _dispatch_modes() or _function_modes() or _functorch_active():
        return False
    if _jit_tracing() is not None:
        return False
    for i, t in enumerate(tensors):
        if t is not None and type(t) not in _PLAIN_TENSORS:  # FakeTensor, FunctionalTensor, user subclasses
            return False
        if t is not None and (wrappable is None or i < wrappable) and _wrapped(t):
            return False
    return True


def plain_graph_eager(x, y, w, spin, src, dst):
    """Fixed graph signature of the runner. Indices do not participate in autograd transforms."""
    if _compiling_now() or _dispatch_modes() or _function_modes() or _functorch_active() or _jit_tracing() is not None:
        return False
    return (
        type(x) in _PLAIN_TENSORS
        and type(y) in _PLAIN_TENSORS
        and type(w) in _PLAIN_TENSORS
        and type(src) in _PLAIN_TENSORS
        and type(dst) in _PLAIN_TENSORS
        and (spin is None or type(spin) in _PLAIN_TENSORS and not _wrapped(spin))
        and not _wrapped(x)
        and not _wrapped(y)
        and not _wrapped(w)
    )


# ---------------------------------------------------------------------------------------------------------------------
# checks and launches


def is_interpreted(kernel) -> bool:
    """True for a kernel created under ``TRITON_INTERPRET=1`` (an ``InterpretedFunction``)."""
    return type(kernel).__name__ == "InterpretedFunction"


def _launch(kernel, grid, args, meta, num_warps: int, tracing: bool, prepared=None, state=None) -> None:
    if tracing:
        if is_interpreted(kernel):
            raise RuntimeError(
                "the Triton interpreter (TRITON_INTERPRET=1) cannot be traced by torch.compile / torch.export; "
                "run the te3nn Triton operators eagerly in interpreter mode"
            )
        from torch.library import wrap_triton

        wrap_triton(kernel)[grid](*args, **meta, num_warps=num_warps)
    elif is_interpreted(kernel):  # wrap_triton rejects interpreted functions; num_warps means nothing there
        kernel.run(*args, grid=grid, warmup=False, **meta)
    elif prepared is not None:
        prepared(grid, args, state)
    else:  # eager: a direct launch, no wrap_triton (``kernel.run`` is what ``kernel[grid](...)`` calls)
        kernel.run(*args, grid=grid, warmup=False, **meta, num_warps=num_warps)


_NO_GUARD = contextlib.nullcontext()
_CUDA_CURRENT_DEVICE = getattr(torch._C, "_cuda_getDevice", None)


def _launch_state(tensors, device, tracing, launches, *, same_device=False):
    if not tracing and launches and launches[0].eager is not None:
        return _eager_launch.launch_state(tensors, device, same_device=same_device)
    return None


def _device_guard(t: Tensor, tracing: bool):
    """A context manager making ``t``'s device current (Triton launches on the current device and stream)."""
    if tracing:
        return _NO_GUARD
    device = t.device
    if device.type == "cuda":
        if _CUDA_CURRENT_DEVICE is not None and torch.cuda.is_initialized() and device.index == _CUDA_CURRENT_DEVICE():
            return _NO_GUARD
        return torch.cuda.device(device)
    if device.type == "xpu":
        guard = getattr(getattr(torch, "xpu", None), "device", None)
        if guard is not None:
            return guard(device)
    return _NO_GUARD


def _differs(size, expected) -> bool:
    """`_size_differs`, with plain int sizes (eager tensors) compared directly."""
    return size != expected if type(size) is int else _size_differs(size, expected)


def check_inputs(name: str, ir: TPProblemIR, num_nodes, node=(), edge=(), graph=()) -> None:
    """Validate dtypes, devices and shapes (metadata only, so it also runs on fake tensors).

    ``node`` / ``edge``: ``(label, tensor, width)`` with ``num_nodes`` / ``E`` rows; ``graph``: ``(label, tensor, rows)``
    int64 vectors where ``rows`` may be a tuple of allowed lengths.
    """
    first = node[0][1] if node else edge[0][1]
    dtype, device = first.dtype, first.device
    if dtype not in _FLOAT_DTYPES:
        raise TypeError(f"te3nn Triton sform_{name}: only float32 and float64 are supported, got {dtype}")
    num_edges = graph[0][1].shape[0] if graph else edge[0][1].shape[0]  # edge tensors must match the edge list
    for kind, entries, rows in (("node", node, num_nodes), ("edge", edge, num_edges)):
        for label, t, width in entries:
            if t.dtype != dtype or t.device != device:
                raise TypeError(
                    f"te3nn Triton sform_{name}: all tensors must share dtype and device, {label} is {t.dtype} on "
                    f"{t.device}, expected {dtype} on {device}"
                )
            # symbolic sizes become guards (a compiled program re-traces, and rejects, other sizes) unless dynamo
            # cannot guard them (sizes of its constants; see te3nn.kernels.graph._size_differs)
            shape = t.shape
            if len(shape) != 2 or _differs(shape[0], rows) or _differs(shape[1], width):
                raise ValueError(
                    f"te3nn Triton sform_{name}: {label} must have shape [{rows}, {width}] ({kind} tensor), "
                    f"got {tuple(t.shape)}"
                )
    for label, t, rows in graph:
        allowed = rows if isinstance(rows, tuple) else (rows,)
        if t.dtype != torch.int64 or t.dim() != 1 or t.device != device:
            raise TypeError(f"te3nn Triton sform_{name}: {label} must be an int64 vector on {device}")
        if t.shape[0] not in allowed:
            raise ValueError(f"te3nn Triton sform_{name}: {label} must have length {allowed}, got {t.shape[0]}")


def bind_static_a(resolved, num_nodes, device):
    """Bind static A launch(es) once for the runner's shape/device cache."""
    if resolved is None:
        return None
    _, entries = resolved
    if len(entries) == 1:
        if entries[0].eager is None or "SCALAR_EDGE" not in entries[0].meta:
            return None
        entry = entries[0].for_nodes(num_nodes)
        if entry.eager is None:
            return None
        return entry.eager.bind_static_a(entry.node_grid(num_nodes), entry.head + (0,), device)
    if len(entries) > 1:
        if not all(e.eager is not None and "SCALAR_EDGE" in e.meta for e in entries):
            return None
        entries = tuple(e.for_nodes(num_nodes) for e in entries)
        if any(e.eager is None for e in entries):
            return None
        calls = tuple(
            e.eager.bind_operands(e.node_grid(num_nodes), e.head + (0,), device, (0, 1, 2, 3, 4, 5, 6, 4, 0)) for e in entries
        )
        stream_groups = _lpt_stream_groups(tuple(e.cost for e in entries))

        def submit(x, y, w, out, src, perm, rowptr):
            tensors = (x, y, w, out, src, perm, rowptr)
            if not (
                os.environ.get("TE3NN_TRITON_BACKWARD_STREAMS") != "0"
                and _eager_launch.fork_join(device, calls, tensors, stream_groups=stream_groups)
            ):
                for call in calls:
                    call(*tensors)

        return submit
    return None


def run_a(
    x: Tensor,
    y: Tensor,
    w: Tensor,
    src: Tensor,
    dst_perm: Tensor,
    dst_rowptr: Tensor,
    num_nodes,
    problem: str,
    variant: Optional[str] = None,
    tracing: Optional[bool] = None,
    *,
    plan=None,
    interpret=None,
    resolved=None,
    submit=None,
    _out=None,
    _accumulate=False,
):
    """``A(x, y, w)``: ``[num_nodes, dim_out]`` (dst-CSR, output-stationary over destination nodes). ``tracing`` may
    pass the caller's `is_tracing` result (``None``: determined here)."""
    if plan is None:
        plan = get_plan(problem)
    ir = plan.ir
    num_edges = y.shape[0]
    if num_edges == 0 or num_nodes == 0 or not plan.groups:
        return x.new_zeros((num_nodes, ir.dim_out))
    if tracing is None:
        tracing = is_tracing(x, y, w)
    if not x.is_contiguous():
        x = x.contiguous()
    if not y.is_contiguous():
        y = y.contiguous()
    if not w.is_contiguous():
        w = w.contiguous()
    if not src.is_contiguous():
        src = src.contiguous()
    if not dst_perm.is_contiguous():
        dst_perm = dst_perm.contiguous()
    if not dst_rowptr.is_contiguous():
        dst_rowptr = dst_rowptr.contiguous()
    device = x.device
    runner_validated = resolved is not None
    if resolved is None:
        ordered = not tracing and dst_rowptr.shape[0] == 2 * num_nodes + 1
        resolved = plan.resolve(
            "a", x.dtype, _variant(plan, variant, device), device=device, ordered=ordered, interpret=interpret
        )
    zero_fill, launches = resolved
    if _out is None:
        out = x.new_zeros((num_nodes, ir.dim_out)) if zero_fill else x.new_empty((num_nodes, ir.dim_out))
    else:
        out = _out
        if zero_fill and not _accumulate:
            out.zero_()
    if submit is not None:
        if _CUDA_CURRENT_DEVICE is not None and device.index == _CUDA_CURRENT_DEVICE():
            submit(x, y, w, out, src, dst_perm, dst_rowptr)
        else:
            with _device_guard(x, False):
                submit(x, y, w, out, src, dst_perm, dst_rowptr)
        return out
    itab, ctab = (
        (src, x) if launches and all("SCALAR_EDGE" in e.meta for e in launches) else plan.tables(device, x.dtype, tracing)
    )
    tensors = (x, y, w, out, src, dst_perm, dst_rowptr, itab, ctab)
    state = _launch_state(tensors, device, tracing, launches, same_device=runner_validated)
    with _device_guard(x, tracing):
        for entry in launches:
            entry = entry.for_nodes(num_nodes)
            scalars = entry.head + (int(_accumulate),) if "SCALAR_EDGE" in entry.meta else entry.head
            _launch(
                entry.kernel,
                entry.node_grid(num_nodes),
                tensors + scalars,
                entry.meta,
                entry.num_warps,
                tracing,
                entry.eager,
                state,
            )
    return out


def run_b(
    g: Tensor,
    y: Tensor,
    w: Tensor,
    dst: Tensor,
    src_perm: Tensor,
    src_rowptr: Tensor,
    num_nodes,
    problem: str,
    variant: Optional[str] = None,
    tracing: Optional[bool] = None,
    *,
    plan=None,
    interpret=None,
    _out=None,
    _accumulate=False,
):
    """``B(g, y, w)``: ``[num_nodes, dim_in1]`` (src-CSR, output-stationary over source nodes)."""
    if plan is None:
        plan = get_plan(problem)
    ir = plan.ir
    num_edges = y.shape[0]
    if num_edges == 0 or num_nodes == 0 or not plan.groups:
        return g.new_zeros((num_nodes, ir.dim_in1))
    if tracing is None:
        tracing = is_tracing(g, y, w)
    if not g.is_contiguous():
        g = g.contiguous()
    if not y.is_contiguous():
        y = y.contiguous()
    if not w.is_contiguous():
        w = w.contiguous()
    if not dst.is_contiguous():
        dst = dst.contiguous()
    if not src_perm.is_contiguous():
        src_perm = src_perm.contiguous()
    if not src_rowptr.is_contiguous():
        src_rowptr = src_rowptr.contiguous()
    device = g.device
    ordered = not tracing and src_rowptr.shape[0] == 2 * num_nodes + 1
    zero_fill, launches = plan.resolve(
        "b", g.dtype, _variant(plan, variant, device), device=device, ordered=ordered, interpret=interpret
    )
    if _out is None:
        out = g.new_zeros((num_nodes, ir.dim_in1)) if zero_fill else g.new_empty((num_nodes, ir.dim_in1))
    else:
        out = _out
        if zero_fill and not _accumulate:
            out.zero_()
    itab, ctab = (
        (dst, g) if len(launches) == 1 and "SCALAR_EDGE" in launches[0].meta else plan.tables(device, g.dtype, tracing)
    )
    tensors = (g, y, w, out, dst, src_perm, src_rowptr, itab, ctab)
    state = _launch_state(tensors, device, tracing, launches)
    with _device_guard(g, tracing):
        for entry in launches:
            entry = entry.for_nodes(num_nodes)
            scalars = entry.head + (int(_accumulate),) if "SCALAR_EDGE" in entry.meta else entry.head
            _launch(
                entry.kernel,
                entry.node_grid(num_nodes),
                tensors + scalars,
                entry.meta,
                entry.num_warps,
                tracing,
                entry.eager,
                state,
            )
    return out


def run_bcd(
    g: Tensor,
    x: Tensor,
    y: Tensor,
    w: Tensor,
    src: Tensor,
    dst: Tensor,
    src_perm: Tensor,
    src_rowptr: Tensor,
    num_nodes: int,
    problem: str,
    needs=(True, True, True),
    variant: Optional[str] = None,
    *,
    plan=None,
    interpret=None,
):
    """Run fused source-stationary B+C+D when the bounded generator is eligible."""
    if not any(needs):
        return None, None, None
    need_dx, need_dy, need_dw = needs
    if plan is None:
        plan = get_plan(problem)
    if interpret is None:
        interpret = interpret_mode()
    if not plain_eager((g, x, y, w, src, dst, src_perm, src_rowptr), 4):
        return None
    ir, device, dtype = plan.ir, g.device, g.dtype
    edges = src.shape[0]
    if edges == 0 or num_nodes == 0:
        return (
            x.new_zeros((num_nodes, ir.dim_in1)) if need_dx else None,
            y.new_zeros((edges, ir.dim_in2)) if need_dy else None,
            w.new_zeros((edges, ir.weight_numel)) if need_dw else None,
        )

    variant = _variant(plan, variant, device)
    resolved = plan.resolve_bcd(dtype, variant, needs, device, interpret)
    if resolved is None:
        return None
    entries, parts = resolved
    if num_nodes > 65535:
        entries = tuple(e.for_nodes(num_nodes) for e in entries)
    if src_perm.numel() == 0 and src_rowptr.numel() == 0:
        from .runner import _sorted_csr

        src_perm, src_rowptr = _sorted_csr(src, num_nodes)
    elif src_perm.numel() != edges or src_rowptr.numel() not in (num_nodes + 1, 2 * num_nodes + 1):
        return None

    dx = dy = dw = None
    if need_dx:
        allocate = x.new_zeros if plan.empty_blocks["b"] else x.new_empty
        dx = allocate((num_nodes, ir.dim_in1))
    if need_dy:
        allocate = y.new_zeros if plan.empty_blocks["c"] else y.new_empty
        shape = (parts, edges, ir.dim_in2) if parts > 1 else (edges, ir.dim_in2)
        dy = allocate(shape)
    if need_dw:
        dw = w.new_empty((edges, ir.weight_numel))

    # All output and unused operand pointers can share the dtype of g. Do not copy
    # unused inputs, especially the weight-sized w when computing only dw.
    g = g.contiguous()
    tensors = (
        g,
        x.contiguous() if need_dy or need_dw else g,
        y.contiguous() if need_dx or need_dw else g,
        w.contiguous() if need_dx or need_dy else g,
        dx if need_dx else g,
        dy if need_dy else g,
        dw if need_dw else g,
        dst.contiguous(),
        src_perm.contiguous(),
        src_rowptr.contiguous(),
    )
    submitters = plan.bind_static_bcd(entries, dtype, variant, needs, device, num_nodes, edges)
    schedule = {}
    if submitters and _hopper_fork(variant, device, len(submitters)):
        max_streams = 2 if dtype == torch.float64 and len(entries) <= 3 else 4
        schedule["stream_groups"] = _lpt_stream_groups(tuple(entry.cost for entry in entries), max_streams)
    with _device_guard(g, False):
        if submitters is None:
            args = tensors + (edges,)
            for entry in entries:
                _launch(entry.kernel, entry.node_grid(num_nodes), args, entry.meta, entry.num_warps, False)
        elif (
            len(submitters) == 1
            or os.environ.get("TE3NN_TRITON_BACKWARD_STREAMS") == "0"
            or not _eager_launch.fork_join(device, submitters, tensors, **schedule)
        ):
            for submit in submitters:
                submit(*tensors)
        if need_dy and parts > 1:
            dy = _reduce_cd_dy(plan, dy, False)
    return dx, dy, dw


def _output_options(meta, groups):
    """Partition independent output writers while retaining their canonical partial-plane offsets."""
    if not groups:
        yield meta
        return
    for group in groups:
        if any(meta["COMPUTE_" + name] for name in group):
            yield {key: value and key[8:] in group if key.startswith("COMPUTE_") else value for key, value in meta.items()}


@lru_cache(maxsize=128)
def _lpt_stream_groups(costs, max_streams=4):
    work = [0] * min(max_streams, len(costs))
    groups = [[] for _ in work]
    for index in sorted(range(len(costs)), key=costs.__getitem__, reverse=True):
        stream = min(range(len(work)), key=work.__getitem__)
        groups[stream].append(index)
        work[stream] += max(1, costs[index])
    return tuple(tuple(group) for group in groups)


def _hopper_fork(variant, device, count):
    return count >= 3 and (parse_variant(variant).arch or _arch.device_tile_class(device)) == "sm_90"


def _bind_o2(plan, dtype, variant, seeds, needs, device, ordered, interpret, nodes, edges):
    """Bind geometry, pointer layouts and stream assignments without retaining any tensors."""
    calls = []
    can_fork = True

    def bind(entry, indices, scalars):
        nonlocal can_fork
        entry = entry.for_nodes(nodes)
        grid = entry.node_grid(nodes)
        if entry.eager is not None:
            calls.append(entry.eager.bind_operands(grid, scalars, device, indices))
        else:
            can_fork = False
            select = itemgetter(*indices)

            def submit(*tensors):
                _launch(entry.kernel, grid, select(tensors) + scalars, entry.meta, entry.num_warps, False)

            calls.append(submit)

    # Shared tuple: g,x,y,w,rx,ry,rw; hgo,hx,hy,hw; src,dst,dp,dr,sp,sr.
    # Unused A table arguments alias src and x, just as in bind_static_a.
    worker = set()
    call_costs = []
    singleton_a3 = False
    a3_factor = int(seeds[0] or seeds[2]) + int(seeds[1])
    if needs[0]:
        a3 = plan.resolve_a3(dtype, variant, seeds, device, ordered, interpret)
        if a3 is None:
            return None
        a3_entries = (a3,) if isinstance(a3, _Launch) else a3
        if not a3_entries:
            return None
        extras = tuple(i for i, have in enumerate(seeds, 4) if have)
        singleton_a3 = len(a3_entries) == 1 and a3_entries[0].cost == 0
        for entry in a3_entries:
            worker.add(len(calls))
            bind(entry, (1, 2, 3) + extras + (7, 11, 13, 14, 11, 1), entry.head + (0,))
            call_costs.append(entry.cost * a3_factor)

    parts = 0
    if any(needs[1:]):
        entries, parts, costs = plan.resolve_bcd(dtype, variant, needs[1:], device, interpret, seeds=seeds)
        # Start the largest source bundle opposite A3. Estimate subsequent loads
        # by CG work times the number of active per-member accumulations.
        rx, ry, rw = seeds
        _, hx, hy, hw = needs
        source_fmas = int(hx) + int((hy and rw) or (hw and ry)) + int(rx and (hy or hw))
        primary_work = 0
        if needs[0] and singleton_a3:
            worker_work = sum(costs) * a3_factor
            call_costs[0] = worker_work
        else:
            worker_work = sum(call_costs) if needs[0] else 0
        for i in sorted(range(len(entries)), key=costs.__getitem__, reverse=True):
            cost = costs[i] * source_fmas
            call_costs.append(cost)
            if worker_work < primary_work:
                worker.add(len(calls))
                worker_work += cost
            else:
                primary_work += cost
            bind(entries[i], (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16), (edges,))
    schedule = {}
    if can_fork and len(calls) > 1:
        if _hopper_fork(variant, device, len(calls)):
            schedule["stream_groups"] = _lpt_stream_groups(tuple(call_costs))
        else:
            if not any(needs[1:]) and len(worker) == len(calls):
                worker = set(range(1, len(calls), 2))
            schedule["worker_indices"] = frozenset(worker)
    return calls, schedule, parts


def run_o2(inputs, graph, meta, needs, *, plan, interpret):
    """Evaluate the canonical double adjoint with disjoint destination and source writers."""
    if not any(needs):
        return (None,) * 4
    sample = next(t for t in inputs if t is not None)
    device, dtype = sample.device, sample.dtype
    nodes, _, variant = meta
    if not plan.nonmagnetic_o3 or not plan.bcd_enabled(variant, device, interpret):
        return None
    src, dst, dp, dr, sp, sr = graph
    edges = src.numel()
    ir = plan.ir
    shapes = ((nodes, ir.dim_out), (nodes, ir.dim_in1), (edges, ir.dim_in2), (edges, ir.weight_numel))
    if not nodes or not edges:
        return tuple(sample.new_zeros(shape) if need else None for need, shape in zip(needs, shapes))
    if any(needs[1:]):
        if sp.numel() == 0 and sr.numel() == 0:
            from .runner import _sorted_csr

            sp, sr = _sorted_csr(src, nodes)
        elif sp.numel() != edges or sr.numel() not in (nodes + 1, 2 * nodes + 1):
            return None
    ordered = dr.numel() == 2 * nodes + 1
    seeds = tuple(t is not None for t in inputs[4:])
    key = (dtype, variant, seeds, needs, device, ordered, interpret, nodes, edges)
    resolved = plan._bound_launch(("o2",) + key, lambda: _bind_o2(plan, *key))
    if resolved is None:
        return None
    calls, schedule, parts = resolved
    # Copies (including expanded autograd cotangents) and every worker-visible
    # allocation belong to the primary stream. No addresses enter the bound cache.
    values = tuple(t.contiguous() if t is not None else sample for t in inputs)
    outputs = []
    for i, (need, shape) in enumerate(zip(needs, shapes)):
        if not need:
            outputs.append(None)
            continue
        if i == 2 and parts > 1:
            shape = (parts,) + shape
        zero = i < 3 and plan.empty_blocks[("a", "b", "c")[i]]
        outputs.append(sample.new_zeros(shape) if zero else sample.new_empty(shape))
    graph_args = tuple(t.contiguous() for t in (src, dst, dp, dr, sp, sr))
    tensors = values + tuple(t if t is not None else sample for t in outputs) + graph_args
    with _device_guard(sample, False):
        if not (
            schedule
            and os.environ.get("TE3NN_TRITON_BACKWARD_STREAMS") != "0"
            and _eager_launch.fork_join(device, calls, tensors, **schedule)
        ):
            for submit in calls:
                submit(*tensors)
        if needs[2] and parts > 1:
            outputs[2] = _reduce_cd_dy(plan, outputs[2], False)
    return tuple(outputs)


def _bind_o3(plan, dtype, variant, seeds, needs, ordered, device, interpret, nodes, edges, primals):
    """Bind A6 and BCD3 to shared operands without retaining tensor addresses."""
    calls, costs = [], []
    a6 = (
        plan.resolve_a6(dtype, variant, seeds, needs[0], ordered, device, interpret, nodes, edges, primals)
        if needs[0]
        else None
    )
    if needs[0]:
        if a6 is None:
            return None
        for entry in (a6,) if isinstance(a6, _Launch) else a6:
            entry = entry.for_nodes(nodes)
            grid = entry.node_grid(nodes)
            indices = (1, 4, 8, 2, 5, 9, 3, 6, 10, 18, 20, 21, 11)
            if entry.eager is None:
                select = itemgetter(*indices)

                def submit_a6(*tensors, _entry=entry, _select=select, _grid=grid):
                    _launch(_entry.kernel, _grid, _select(tensors) + _entry.tail, _entry.meta, _entry.num_warps, False)

                submit = submit_a6
                submit.raw_ready = lambda: False
                submit.raw = lambda pointers, stream: False
            else:
                submit = entry.eager.bind_operands(grid, entry.tail, device, indices)
            calls.append(submit)
            costs.append(int(entry.unit.rsplit(":", 1)[1]))

    parts = extra = 0
    add_dx = None
    bcd_needs = (needs[1], needs[4], needs[2], needs[5], needs[3], needs[6])
    if any(bcd_needs):
        resolved = plan.resolve_bcd3(dtype, variant, seeds, bcd_needs, device, interpret, primals, workspace=True)
        if resolved is None:
            return None
        entries, parts, _, (extra, add_kernel) = resolved
        if extra:
            size = nodes * plan.ir.dim_in1
            add_grid = (_cdiv(size, 128),)
            add_meta = dict(BLOCK=128, DX=needs[1], DRX=needs[4])
            launcher = None if interpret else _eager_launch.prepare(add_kernel, device, add_meta, 1)
            if launcher is not None:
                add_dx = launcher.bind(add_grid, (size,), device, 4)
            else:

                def add_dx(*tensors):
                    _launch(add_kernel, add_grid, tensors + (size,), add_meta, 1, False)

        output_indices = {"x": 12, "rx": 15, "y": 13, "ry": 16, "w": 14, "rw": 17}
        for entry in entries:
            entry = entry.for_nodes(nodes)
            role = entry.unit.split(":")[2]
            if role == "dx" and not needs[1] or role == "drx" and not needs[4]:
                continue
            if role == "x" and not (needs[1] or needs[4]) or role == "y" and not any((needs[2], needs[3], needs[5], needs[6])):
                continue
            indices = (
                0,
                7,
                1,
                4,
                8,
                2,
                5,
                9,
                3,
                6,
                10,
                24 + 2 * (entry.x_part - 1) if entry.x_part and needs[1] else output_indices["x"],
                25 + 2 * (entry.x_part - 1) if entry.x_part and needs[4] else output_indices["rx"],
                output_indices["y"],
                output_indices["ry"],
                output_indices["w"],
                output_indices["rw"],
                19,
                22,
                23,
            )
            grid = entry.node_grid(nodes)
            if entry.eager is None:
                select = itemgetter(*indices)
                scalars = (edges,)

                def submit_bcd3(*tensors, _entry=entry, _grid=grid, _select=select, _scalars=scalars):
                    _launch(_entry.kernel, _grid, _select(tensors) + _scalars, _entry.meta, _entry.num_warps, False)

                submit = submit_bcd3
                submit.raw_ready = lambda: False
                submit.raw = lambda pointers, stream: False
            else:
                submit = entry.eager.bind_operands(grid, (edges,), device, indices)
            calls.append(submit)
            costs.append(int(entry.unit.rsplit(":", 1)[1]))
    if not calls:
        return None

    if _hopper_fork(variant, device, len(calls)):
        return tuple(calls), {"stream_groups": _lpt_stream_groups(tuple(costs))}, parts, extra, add_dx
    # Assign the largest remaining bundle to the currently lighter stream.
    worker, primary_work, worker_work = set(), 0, 0
    for index in sorted(range(len(calls)), key=costs.__getitem__, reverse=True):
        if worker_work < primary_work:
            worker.add(index)
            worker_work += costs[index]
        else:
            primary_work += costs[index]
    schedule = {"worker_indices": frozenset(worker)} if len(calls) > 1 else {}
    return tuple(calls), schedule, parts, extra, add_dx


def run_o3(inputs, graph, meta, needs, *, plan, interpret):
    """Evaluate the canonical third adjoint with output-stationary A6 and source BCD3 kernels."""
    if not any(needs):
        return (None,) * 7
    sample = next((value for value in inputs if value is not None), None)
    if sample is None:
        return None
    device, dtype = sample.device, sample.dtype
    nodes, _, variant = meta
    if not plan.nonmagnetic_o3 or not plan.bcd_enabled(variant, device, interpret):
        return None
    src, dst, dp, dr, sp, sr = graph
    edges, ir = src.numel(), plan.ir
    shapes = (
        (nodes, ir.dim_out),
        (nodes, ir.dim_in1),
        (edges, ir.dim_in2),
        (edges, ir.weight_numel),
        (nodes, ir.dim_in1),
        (edges, ir.dim_in2),
        (edges, ir.weight_numel),
    )
    if not nodes or not edges:
        return tuple(sample.new_zeros(shape) if need else None for need, shape in zip(needs, shapes))
    if needs[0]:
        if dp.numel() == 0 and dr.numel() == 0:
            from .runner import _sorted_csr

            dp, dr = _sorted_csr(dst, nodes)
        elif dp.numel() != edges or dr.numel() not in (nodes + 1, 2 * nodes + 1):
            return None
    if any(needs[1:]):
        if sp.numel() == 0 and sr.numel() == 0:
            from .runner import _sorted_csr

            sp, sr = _sorted_csr(src, nodes)
        elif sp.numel() != edges or sr.numel() not in (nodes + 1, 2 * nodes + 1):
            return None

    # Pruned primal slots alias sample, which may be smaller than the missing operand.
    primals = tuple(value is not None for value in inputs[:4])
    seeds = tuple(value is not None for value in inputs[4:])
    ordered = dr.numel() == 2 * nodes + 1
    key = (dtype, variant, seeds, tuple(needs), ordered, device, interpret, nodes, edges)
    resolved = plan._bound_launch(
        ("o3",) + key + (primals,),
        lambda: _bind_o3(plan, dtype, variant, seeds, tuple(needs), ordered, device, interpret, nodes, edges, primals),
    )
    if resolved is None:
        return None
    calls, schedule, bcd_parts, extra, add_dx = resolved
    values = tuple(value.contiguous() if value is not None else sample for value in inputs)
    outputs = []
    for index, (need, shape) in enumerate(zip(needs, shapes)):
        if not need:
            outputs.append(None)
            continue
        zero = index in (0, 1, 4) and plan.empty_blocks["a" if index == 0 else "b"]
        zero = zero or index in (2, 5) and plan.empty_blocks["c"]
        out_shape = (bcd_parts,) + shape if index in (2, 5) and bcd_parts > 1 else shape
        outputs.append(sample.new_zeros(out_shape) if zero else sample.new_empty(out_shape))
    graph_args = tuple(tensor.contiguous() for tensor in (src, dst, dp, dr, sp, sr))
    tensors = values + tuple(value if value is not None else sample for value in outputs) + graph_args
    partials = {}
    if extra:
        for index in (1, 4):
            if needs[index]:
                partials[index] = sample.new_empty((extra, nodes, ir.dim_in1))
        tensors += tuple(partials[i][k] if i in partials else sample for k in range(extra) for i in (1, 4))
    with _device_guard(sample, False):
        if not (
            schedule
            and os.environ.get("TE3NN_TRITON_BACKWARD_STREAMS") != "0"
            and _eager_launch.fork_join(device, calls, tensors, **schedule)
        ):
            for submit in calls:
                submit(*tensors)
        if add_dx is not None:
            add_dx(tensors[12], tensors[15], partials.get(1, sample), partials.get(4, sample))
        if bcd_parts > 1:
            for index in (2, 5):
                if needs[index]:
                    outputs[index] = _reduce_cd_dy(plan, outputs[index], False)
    return tuple(outputs)


def node_multi_chunk_size(plan, op, term_count, dtype):
    """Bound static adjoint IR using emitted nonzeros, independent of the channel tile width."""
    if plan.single_term_adjoint(dtype):
        return 1
    if dtype == torch.float32 and plan.ir_nz <= 600 and op == "a" and term_count <= 3:
        return term_count
    return min(term_count, 2)


def _run_node_multi(op, run, terms, index, perm, rowptr, num_nodes, problem, variant, plan, interpret):
    if not terms:
        return None
    if len(terms) == 1:
        return run(*terms[0], index, perm, rowptr, num_nodes, problem, variant, plan=plan, interpret=interpret)
    if plan is None:
        plan = get_plan(problem)
    variant = _variant(plan, variant, terms[0][0].device)
    config, policy = parse_variant(variant), merged.parse_merge(variant)
    first, edge, _ = terms[0]
    dtype, device = first.dtype, first.device
    budget = plan.operator_node_budget(op, config, policy, dtype, multi=True, device=device)
    if not budget or not plain_eager(tuple(tensor for term in terms for tensor in term)):
        out = run(*terms[0], index, perm, rowptr, num_nodes, problem, variant, plan=plan, interpret=interpret)
        for term in terms[1:]:
            out.add_(run(*term, index, perm, rowptr, num_nodes, problem, variant, plan=plan, interpret=interpret))
        return out
    width = plan.ir.dim_out if op == "a" else plan.ir.dim_in1
    if num_nodes == 0 or edge.shape[0] == 0:
        return first.new_zeros((num_nodes, width))
    if not index.is_contiguous():
        index = index.contiguous()
    if not perm.is_contiguous():
        perm = perm.contiguous()
    if not rowptr.is_contiguous():
        rowptr = rowptr.contiguous()
    ordered = rowptr.shape[0] == 2 * num_nodes + 1
    if interpret is None:
        interpret = interpret_mode()
    maximum_terms = node_multi_chunk_size(plan, op, len(terms), dtype)
    out = None
    if maximum_terms > 1:
        out = first.new_zeros((num_nodes, width)) if plan.empty_blocks[op] else first.new_empty((num_nodes, width))
    chunks = tuple(terms[i : i + maximum_terms] for i in range(0, len(terms), maximum_terms))
    for chunk_index, chunk in enumerate(chunks):
        if len(chunk) == 1:
            out = run(
                *chunk[0],
                index,
                perm,
                rowptr,
                num_nodes,
                problem,
                variant,
                False,
                plan=plan,
                interpret=interpret,
                _out=out,
                _accumulate=chunk_index > 0,
            )
            continue
        if len(chunk) == 2:
            aliases = ((0, 0, 0), (1, 1, 1))
            tensors = tuple(([chunk[0][slot], chunk[1][slot]]) for slot in range(3))
        else:
            pools = ({}, {}, {})
            tensors = ([], [], [])
            aliases = []
            for term in chunk:
                ids = []
                for tensor, pool, operands in zip(term, pools, tensors):
                    key = id(tensor)
                    if key not in pool:
                        pool[key] = len(operands)
                        operands.append(tensor)
                    ids.append(pool[key])
                aliases.append(tuple(ids))
            aliases = tuple(aliases)
        key = (op, "multi", dtype, variant, aliases, interpret, device, ordered)
        entry = plan._launches.get(key)
        if entry is None:
            with _LOCK, _eager():
                entry = plan._launches.get(key)
                if entry is None:
                    entry = plan._static_node_entry(op, dtype, config, device, budget, aliases, strided=True)
                    entry.meta["ORDERED"] = ordered
                    if config.num_stages is not None and not entry.interpreted:
                        entry.meta["num_stages"] = config.num_stages
                    if not entry.interpreted:
                        entry = entry._replace(eager=_eager_launch.prepare(entry.kernel, device, entry.meta, entry.num_warps))
                    plan._launches[key] = entry
        primaries = tuple(operands[0] for operands in tensors)
        extras = tuple(tensor for operands in tensors for tensor in operands[1:])
        entry = entry.for_nodes(num_nodes)
        args = primaries + extras + (out, index, perm, rowptr, index, first)
        strides = tuple(stride for operands in tensors for tensor in operands for stride in tensor.stride())
        state = _eager_launch.launch_state(args, device) if entry.eager else None
        with _device_guard(first, False):
            _launch(
                entry.kernel,
                entry.node_grid(num_nodes),
                args + strides + entry.head + (int(chunk_index > 0),),
                entry.meta,
                entry.num_warps,
                False,
                entry.eager,
                state,
            )
    return out


def run_a_multi(terms, src, dst_perm, dst_rowptr, num_nodes, problem, variant=None, *, plan=None, interpret=None):
    """Sum multilinear A terms in one destination-CSR traversal."""
    return _run_node_multi("a", run_a, terms, src, dst_perm, dst_rowptr, num_nodes, problem, variant, plan, interpret)


def run_b_multi(terms, dst, src_perm, src_rowptr, num_nodes, problem, variant=None, *, plan=None, interpret=None):
    """Sum multilinear B terms in one source-CSR traversal."""
    return _run_node_multi("b", run_b, terms, dst, src_perm, src_rowptr, num_nodes, problem, variant, plan, interpret)


def run_cd(
    g: Tensor,
    x: Tensor,
    y: Optional[Tensor],
    w: Optional[Tensor],
    src: Tensor,
    dst: Tensor,
    problem: str,
    compute_dy: bool = True,
    compute_dw: bool = True,
    variant: Optional[str] = None,
    tracing: Optional[bool] = None,
    *,
    plan=None,
    interpret=None,
    _dy=None,
    _dw=None,
    _acc_dy=0,
    _acc_dw=0,
    _return_partial=False,
) -> Tuple[Optional[Tensor], Optional[Tensor]]:
    """``(C(g, x, w), D(g, x, y))`` with an ordered reduction for tiled ``dy``.

    ``compute_dy`` / ``compute_dw`` select the C / D variants. The other output is ``None``, and ``w`` / ``y`` may
    then be ``None``.
    """
    if plan is None:
        plan = get_plan(problem)
    ir = plan.ir
    num_edges = src.shape[0]
    if not (compute_dy or compute_dw):
        return None, None
    if num_edges == 0 or not plan.groups:
        return (
            g.new_zeros((num_edges, ir.dim_in2)) if compute_dy else None,
            g.new_zeros((num_edges, ir.weight_numel)) if compute_dw else None,
        )
    if tracing is None:
        tracing = is_tracing(g, x, y, w)
    if not g.is_contiguous():
        g = g.contiguous()
    if not x.is_contiguous():
        x = x.contiguous()
    if not src.is_contiguous():
        src = src.contiguous()
    if not dst.is_contiguous():
        dst = dst.contiguous()
    if not compute_dw:
        y = x  # Unused constexpr operands need a valid pointer.
    elif not y.is_contiguous():
        y = y.contiguous()
    if not compute_dy:
        w = x
    elif not w.is_contiguous():
        w = w.contiguous()
    device = g.device
    zero_fill, launches = plan.resolve(
        "cd", g.dtype, _variant(plan, variant, device), (bool(compute_dy), bool(compute_dw)), device, interpret=interpret
    )
    use_static = bool(launches) and "DY_TILE_OFFSET" in launches[0].meta
    dy = None
    tiles = 1
    if compute_dy:
        if use_static:
            tiles = sum(source.num_parts * entry.grid_tail[1] for source, entry in zip(plan.static_cd_sources(), launches))
        else:
            tiles = max(entry.grid_tail[1] for entry in launches)
            # Mixed channel counts can leave unwritten slices when table launches reuse the same partial buffer.
            zero_fill = zero_fill or any(entry.grid_tail[1] != tiles for entry in launches)
        shape = (tiles, num_edges, ir.dim_in2) if tiles > 1 else (num_edges, ir.dim_in2)
        if _dy is None:
            dy = g.new_zeros(shape) if zero_fill else g.new_empty(shape)
        else:
            dy = _dy
            if zero_fill and not _acc_dy:
                dy.zero_()
    dw = (_dw if _dw is not None else g.new_empty((num_edges, ir.weight_numel))) if compute_dw else None
    itab, ctab = (x, x) if use_static else plan.tables(device, g.dtype, tracing)
    tensors = (g, x, y, w, x if dy is None else dy, x if dw is None else dw, src, dst, itab, ctab)
    state = _launch_state(tensors, device, tracing, launches)
    with _device_guard(g, tracing):
        for entry in launches:
            grid = (_cdiv(num_edges, entry.block_edges),) + entry.grid_tail
            args = tensors + entry.head + (num_edges,) + entry.tail
            if use_static:
                args += (_acc_dy, _acc_dw)
            _launch(
                entry.kernel,
                grid,
                args,
                entry.meta,
                entry.num_warps,
                tracing,
                entry.eager,
                state,
            )
        if tiles > 1 and not _return_partial:
            dy = _reduce_cd_dy(plan, dy, tracing)
    return dy, dw


def _reduce_cd_dy(plan, partials, tracing):
    tiles, edges, width = partials.shape
    result = partials.new_empty((edges, width))
    count = edges * width
    if not tracing and count:
        submit = plan.cd_reduction_submit(partials.device, partials.dtype, tiles, count)
        if submit is not None:
            submit(partials, result)
            return result
    _launch(
        plan.cd_reduction(), (_cdiv(count, 256),), (partials, result, count), dict(TILE_COUNT=tiles, BLOCK=256), 4, tracing
    )
    return result


def run_cd_multi(c_terms, d_terms, src, dst, problem, variant=None, *, plan=None, interpret=None):
    """Evaluate multiple C/D terms with shared edge loads and a single disjoint D store."""
    compute_dy, compute_dw = bool(c_terms), bool(d_terms)
    if not (compute_dy or compute_dw):
        return None, None
    if plan is None:
        plan = get_plan(problem)
    ir = plan.ir
    sample = (c_terms or d_terms)[0][0]
    num_edges = src.shape[0]
    if num_edges == 0 or not plan.groups:
        return (
            sample.new_zeros((num_edges, ir.dim_in2)) if compute_dy else None,
            sample.new_zeros((num_edges, ir.weight_numel)) if compute_dw else None,
        )
    variant = _variant(plan, variant, sample.device)
    if not plan._static_cd_enabled(sample.dtype, parse_variant(variant), merged.parse_merge(variant), sample.device):
        return None
    chunk_size = static_cd.multi_chunk_size(plan, sample.dtype)
    chunks = max(_cdiv(len(c_terms), chunk_size), _cdiv(len(d_terms), chunk_size))
    c_chunks = [c_terms[i * chunk_size : (i + 1) * chunk_size] for i in range(chunks)]
    d_chunks = [d_terms[i * chunk_size : (i + 1) * chunk_size] for i in range(chunks)]
    if chunk_size == 1:
        if interpret is None:
            interpret = interpret_mode()
        dy = dw = None
        for c_chunk, d_chunk in zip(c_chunks, d_chunks):
            # Resolve the combined variant on demand when the adjoints share
            # the same node operands, regardless of which kernels were warmed.
            if c_chunk and d_chunk:
                g, x, w = c_chunk[0]
                dg, dx, y = d_chunk[0]
                if g is dg and x is dx:
                    dy, dw = run_cd(
                        g,
                        x,
                        y,
                        w,
                        src,
                        dst,
                        problem,
                        variant=variant,
                        tracing=False,
                        plan=plan,
                        interpret=interpret,
                        _dy=dy,
                        _dw=dw,
                        _acc_dy=int(dy is not None),
                        _acc_dw=int(dw is not None),
                        _return_partial=True,
                    )
                    continue
            if c_chunk:
                g, x, w = c_chunk[0]
                dy, _ = run_cd(
                    g,
                    x,
                    None,
                    w,
                    src,
                    dst,
                    problem,
                    compute_dy=True,
                    compute_dw=False,
                    variant=variant,
                    tracing=False,
                    plan=plan,
                    interpret=interpret,
                    _dy=dy,
                    _acc_dy=int(dy is not None),
                    _return_partial=True,
                )
            if d_chunk:
                g, x, y = d_chunk[0]
                _, dw = run_cd(
                    g,
                    x,
                    y,
                    None,
                    src,
                    dst,
                    problem,
                    compute_dy=False,
                    compute_dw=True,
                    variant=variant,
                    tracing=False,
                    plan=plan,
                    interpret=interpret,
                    _dw=dw,
                    _acc_dw=int(dw is not None),
                )
        if compute_dy and dy.ndim == 3:
            with _device_guard(sample, False):
                dy = _reduce_cd_dy(plan, dy, False)
        return dy, dw
    resolved = []
    tiles = None
    for index, (c_chunk, d_chunk) in enumerate(zip(c_chunks, d_chunks)):
        tensors, terms = static_cd.canonical_tensor_terms(c_chunk, d_chunk, sample)
        accumulate = (int(index > 0 and bool(c_chunk)), int(index > 0 and bool(d_chunk)))
        _, entries, current_tiles = plan.resolve_cd_multi(sample.dtype, variant, sample.device, terms)
        if not entries or (tiles is not None and current_tiles != tiles):
            return None
        tiles = current_tiles
        resolved.append((tensors, accumulate, entries))
    dy = None
    if compute_dy:
        shape = (tiles, num_edges, ir.dim_in2) if tiles > 1 else (num_edges, ir.dim_in2)
        dy = sample.new_zeros(shape)
    dw = sample.new_empty((num_edges, ir.weight_numel)) if compute_dw else None
    src = src if src.is_contiguous() else src.contiguous()
    dst = dst if dst.is_contiguous() else dst.contiguous()
    with _device_guard(sample, False):
        for tensors, accumulate, launches in resolved:
            inputs = (
                *tensors,
                sample if dy is None else dy,
                sample if dw is None else dw,
                src,
                dst,
            )
            strides = tuple(stride for tensor in tensors for stride in tensor.stride())
            for entry in launches:
                state = _launch_state(inputs, sample.device, False, launches)
                grid = (_cdiv(num_edges, entry.block_edges),) + entry.grid_tail
                _launch(
                    entry.kernel,
                    grid,
                    inputs + (num_edges,) + strides + entry.tail + accumulate,
                    entry.meta,
                    entry.num_warps,
                    False,
                    entry.eager,
                    state,
                )
        if compute_dy and tiles > 1:
            dy = _reduce_cd_dy(plan, dy, False)
    return dy, dw


def _variant(plan: Plan, given: Optional[str], device=None) -> str:
    return given if given is not None else variant(plan.key, device)
