"""Plan standalone tensor-product launches without graph or weight-layout staging."""

import functools
import os
from typing import NamedTuple
import weakref

import torch

from te3nn.kernels.tp_ir import decode_problem

from . import arch, codegen, eager, tp_codegen


class _Config(NamedTuple):
    batch_tile: int
    channel_tile: int
    reduction_tile: int
    num_warps: int


class _Plan:
    def __init__(self, op, ir, kind, interpreted, *, uvw_tiled=False, uvw_register=False):
        budget = 192 if kind in ("diagonal", "diagonal-interleave", "uvu-tiled", "uvu-compact") and op == "a" else 96
        self.kind = kind
        self.budget = budget
        suffix = "_register" if uvw_register else "_tiled" if uvw_tiled else ""
        label = op + "_" + kind.replace("-", "_") + suffix
        name = "te3nn_tp_" + label + "_" + ir.key[:12]
        source, units = tp_codegen.generate(op, ir, kind, budget, name, uvw_tiled=uvw_tiled, uvw_register=uvw_register)
        owner = set()
        weakref.finalize(self, codegen.release, owner)
        self.kernel = codegen._load_cached(
            ("standalone_" + label, ir.key, interpreted), lambda: name, lambda: source, owner=owner
        )
        self.groups = len(units)
        self.width = tp_codegen.maximum_width(kind, units)
        self.shared_gradient = op == "d" and ir.shared_weights
        if kind == "uvw-weight":
            # Keep long contiguous store runs while reusing each CG projection
            # across all W lanes that own the same UV row.
            width = max(path.out.mul for path in ir.paths if path.weight_numel)
            w_tile = min(64, 1 << (width - 1).bit_length())
            self.config = _Config(1, w_tile, 512 // w_tile, 4)
        else:
            self.config = _CONFIG["shared-weight" if self.shared_gradient else kind]
        if kind == "shared-dot" and any(path.in1.mul * path.in2.mul >= 64 or path.out.mul >= 64 for path in ir.paths):
            # A wide contraction has multiple K iterations. Limit its per-CTA staging
            # to fit the 99 KiB shared-memory ceiling on both RTX architectures.
            self.config = _Config(32, 16, 16, 4)
        self.flat_rows = kind in ("diagonal", "diagonal-interleave", "weight-flat")
        self.channel_tiles = 1 if self.flat_rows else _cdiv(self.width, self.config.channel_tile)
        if kind == "uvw-weight":
            uv_tile = self.config.reduction_tile
            self.channel_tiles = max(
                _cdiv(path.in1.mul * path.in2.mul, uv_tile) * _cdiv(path.out.mul, w_tile)
                for path in ir.paths
                if path.weight_numel
            )
        self.constants = dict(
            D0=ir.dims[0],
            D1=ir.dims[1],
            D2=ir.dims[2],
            NW=ir.weight_numel,
            BT=self.config.batch_tile,
            MT=self.config.channel_tile,
            KT=self.config.reduction_tile,
            SHARED=ir.shared_weights,
            NSPLIT=1,
            STAGES=2 if kind == "uvw-second" else 1,
            ADD=False,
        )
        self.meta = tuple(self.constants.items())
        self.add_constants = dict(self.constants, ADD=True)
        self.add_meta = tuple(self.add_constants.items())


_CONFIG = {
    "diagonal": _Config(128, 1, 1, 4),
    "diagonal-interleave": _Config(128, 1, 1, 4),
    "uvu-tiled": _Config(4, 32, 1, 4),
    "uvu-compact": _Config(2, 32, 1, 2),
    "diagonal-reduction": _Config(4, 1, 32, 4),
    "legacy-diagonal-reduction": _Config(1, 4, 64, 4),
    "reduction": _Config(1, 8, 32, 4),
    "uvw-output": _Config(1, 16, 16, 4),
    "uvw-register": _Config(4, 32, 32, 4),
    "uvw-first": _Config(1, 4, 32, 4),
    "uvw-second": _Config(1, 1, 128, 4),
    "uvw-second-256": _Config(1, 1, 256, 4),
    "uvw-second-512": _Config(1, 1, 512, 4),
    "uvw-second-register": _Config(1, 1, 512, 4),
    "shared-dot": _Config(32, 16, 32, 4),
    "weight": _Config(1, 128, 1, 4),
    "weight-flat": _Config(128, 1, 1, 4),
    "shared-weight": _Config(32, 32, 1, 4),
}
_SPLITS = 32
_INTERPRETED = os.getenv("TRITON_INTERPRET") == "1"
_CURRENT_DEVICE = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_TARGET = {"a": 2, "b": 0, "c": 1}
_MERGED_BATCH = 4096
_UVW_TILED = os.getenv("TE3NN_TP_UVW_TILED", "auto")
_UVU_FUSED_BACKWARD = os.getenv("TE3NN_TP_UVU_FUSED_BACKWARD", "auto")
_UVU_TILED_FORWARD = os.getenv("TE3NN_TP_UVU_TILED_FORWARD", "auto")


@functools.lru_cache(maxsize=16)
def _cuda_support(device):
    if torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] < 8:
        return False, "standalone Triton requires NVIDIA compute capability 8.0 or greater"
    return True, ""


def device_support(device):
    """Whether the standalone backends can run on this device."""
    if _INTERPRETED:
        return True, ""
    if device.type != "cuda" or torch.version.hip is not None:
        return False, "standalone Triton requires an NVIDIA CUDA device"
    return _cuda_support(device)


def _uvu_tiled_geometry(ir, *, tuned=False):
    return (
        not ir.shared_weights
        and bool(ir.paths)
        and all(path.mode == "uvu" and path.in1.mul <= 64 and path.in2.mul in (1, 4) for path in ir.paths)
        and all(block.dim <= (7 if tuned else 5) and block.mul <= 64 for axis in ir.blocks for block in axis)
    )


@functools.lru_cache(maxsize=128)
def _uvu_measured_paths(problem):
    ir = decode_problem(problem)
    shapes = ((64, 1), (64, 3), (64, 5)), ((1, 1), (1, 3), (1, 5))
    if not _uvu_tiled_geometry(ir) or tuple(tuple((b.mul, b.dim) for b in bs) for bs in ir.blocks[:2]) != shapes:
        return 0
    if len(ir.paths) not in (11, 15) or len({path.out for path in ir.paths}) != len(ir.blocks[2]):
        return 0
    return len(ir.paths)


def _uvu_schedule(option, ir, dtype, device=None, n=None, *, backward=False, tracing=False):
    # The original tiled/fused override supports both dtypes. The compact
    # schedules are FP32 candidates, so FP64 keeps architecture-based selection.
    if option == "tuned":
        if dtype == torch.float32:
            return option
        option = "auto"
    if option == "1":
        return option
    if option != "auto" or tracing or _INTERPRETED or device is None or device.type != "cuda" or n != _MERGED_BATCH:
        return "0"
    paths = _uvu_measured_paths(ir.problem)
    if not paths:
        return "0"
    tile_class = arch.device_tile_class(device)
    # Reuse the exact audited schedules. Keep the existing path where its
    # end-to-end median beat the candidate, including both FP32 backward cells
    # on Blackwell and the smaller FP32 backward cell on Ada.
    ada_winner = tile_class == "sm_89" and (dtype == torch.float64 or paths == 15)
    blackwell_winner = tile_class == "sm_120" and dtype == torch.float64 and backward
    hopper_winner = tile_class == "sm_90" and backward and (dtype == torch.float64 or paths == 15)
    return "1" if ada_winner or blackwell_winner or hopper_winner else "0"


def _uvw_register_geometry(ir):
    return (
        not ir.shared_weights
        and bool(ir.paths)
        and all(path.mode == "uvw" and path.in2.mul == 1 for path in ir.paths)
        and all(block.dim <= 5 and block.mul <= 64 for axis in ir.blocks for block in axis)
    )


def _uvw_schedule(ir, dtype, interpreted, tracing=False):
    if _UVW_TILED == "auto":
        if dtype == torch.float64 and not interpreted and not tracing and _uvw_register_geometry(ir):
            return "register"
        return "0"
    return _UVW_TILED


def _kind(op, ir, dtype, interpreted, large_batch=False, *, tiled=False, uvw_register=False, uvu_schedule="0"):
    modes = {p.mode for p in ir.paths}
    if op == "d":
        if tiled and modes == {"uvw"} and not ir.shared_weights and ir.weight_numel:
            return "uvw-weight"
        return "weight-flat" if modes == {"uvu"} and not ir.shared_weights else "weight"
    if modes == {"uvu"}:
        if op == "a":
            tuned = uvu_schedule == "tuned" and dtype == torch.float32
            if (tuned or uvu_schedule == "1") and _uvu_tiled_geometry(ir, tuned=tuned):
                return "uvu-compact" if tuned else "uvu-tiled"
        if op != "c":
            if (
                dtype == torch.float32
                and not large_batch
                and all(path.in1.mul <= 64 and path.in2.mul == 1 for path in ir.paths)
            ):
                return "diagonal-interleave"
            return "diagonal"
        # Wide FP32 reductions can be close to cancellation at high degree.
        # Keep the path-by-path order when combining their CG contractions.
        if (
            dtype == torch.float32
            and any(path.in1.mul >= 128 for path in ir.paths)
            and any(block.dim >= 7 for operand in ir.blocks for block in operand)
        ):
            return "legacy-diagonal-reduction"
        return "diagonal-reduction"
    if op == "c" and modes == {"uvw"}:
        if uvw_register:
            return "uvw-second-register"
        # A single larger reduction tile lets the compiler keep CG products
        # live across the contiguous weight rows. Stay with the smaller tile
        # outside the measured FP32, low-degree, one-edge-channel schedule.
        if (
            dtype == torch.float32
            and not interpreted
            and not ir.shared_weights
            and all(path.in1.mul in (16, 32, 64) and path.in2.mul == 1 for path in ir.paths)
            and all(block.dim <= 5 for operand in ir.blocks for block in operand)
        ):
            if max(path.in1.mul * path.out.mul for path in ir.paths) <= 256:
                return "uvw-second-256"
            return "uvw-second-512"
        return "uvw-second"
    if op in ("a", "b") and modes == {"uvw"} and ir.shared_weights and dtype == torch.float32 and not interpreted:
        return "shared-dot"
    if modes == {"uvw"} and not ir.shared_weights:
        if op == "a":
            if uvw_register:
                return "uvw-register"
            return "uvw-output"
        # The smaller reduction tile cuts per-sample latency, but saturates
        # slower than the legacy FP32 B schedule for large batches.
        if dtype == torch.float32 and (large_batch or any(path.in1.mul <= 16 for path in ir.paths)):
            return "reduction"
        return "uvw-first"
    return "reduction"


@functools.lru_cache(maxsize=128)
def _plan(op, problem, dtype, interpreted, large_batch=False, *, tiled=False, uvw_schedule="0", uvu_schedule="0"):
    ir = decode_problem(problem)
    tiled = tiled or uvw_schedule != "0"
    uvw_register = uvw_schedule == "register" and dtype == torch.float64 and _uvw_register_geometry(ir)
    kind = _kind(op, ir, dtype, interpreted, large_batch, tiled=tiled, uvw_register=uvw_register, uvu_schedule=uvu_schedule)
    uvw_tiled = (
        tiled
        and op in ("b", "c")
        and not ir.shared_weights
        and bool(ir.paths)
        and all(path.mode == "uvw" for path in ir.paths)
    )
    return _Plan(op, ir, kind, interpreted, uvw_tiled=uvw_tiled, uvw_register=uvw_register and uvw_tiled)


def prepare(ir):
    """Prepare generated Python outside Dynamo and before warmup; CUDA compilation stays lazy."""
    interpreted = _INTERPRETED
    for op in "abcd":
        for dtype in (torch.float32, torch.float64):
            uvu_schedule = _uvu_schedule(_UVU_TILED_FORWARD, ir, dtype) if op == "a" else "0"
            uvw_schedule = _uvw_schedule(ir, dtype, interpreted)
            _plan(op, ir.problem, dtype, interpreted, uvw_schedule=uvw_schedule, uvu_schedule=uvu_schedule)
    if ir.shared_weights:
        _sum_kernel(interpreted)


@functools.lru_cache(maxsize=2)
def _sum_kernel(interpreted):
    name = "te3nn_tp_shared_reduce"
    source = """import triton
import triton.language as tl


@triton.jit
def te3nn_tp_shared_reduce(PARTIALS, OUT, N, TILE: tl.constexpr, SPLIT_TILE: tl.constexpr,
                           NSPLIT: tl.constexpr, ADD: tl.constexpr):
    j = tl.program_id(0) * TILE + tl.arange(0, TILE)
    i = tl.arange(0, SPLIT_TILE)
    values = tl.load(PARTIALS + i[:, None] * N + j[None, :], (i[:, None] < NSPLIT) & (j[None, :] < N), 0)
    result = tl.sum(values, 0)
    if ADD:
        result = tl.load(OUT + j, j < N, 0) + result
    tl.store(OUT + j, result, j < N)
"""
    return codegen._load_cached(("standalone_reduce", "", interpreted), lambda: name, lambda: source)


@functools.lru_cache(maxsize=256)
def _prepared(kernel, dtype, device, meta, num_warps):
    return eager.prepare(kernel, device, dict(meta), num_warps)


def _launch(kernel, grid, args, constants, meta, num_warps, *, tracing, interpreted):
    if tracing:
        if interpreted:
            raise RuntimeError("the Triton interpreter cannot be traced by torch.compile / torch.export")
        torch.library.wrap_triton(kernel)[grid](*args, **constants, num_warps=num_warps)
        return
    if interpreted:
        kernel.run(*args, grid=grid, warmup=False, **constants)
        return

    first = args[0]
    prepared = _prepared(kernel, first.dtype, first.device, meta, num_warps)
    if prepared is None:
        kernel.run(*args, grid=grid, warmup=False, **constants, num_warps=num_warps)
    else:
        prepared(grid, args, eager.launch_state(args[:-1], first.device))


def _cdiv(n, d):
    return (n + d - 1) // d


def _grid(plan, n):
    batch_tile = plan.config.batch_tile
    tiles = _cdiv(n * plan.width, batch_tile) if plan.flat_rows else _cdiv(n, batch_tile)
    return tiles, plan.groups, plan.channel_tiles


@functools.lru_cache(maxsize=128)
def bind_forward(problem, dtype, device, n):
    """Bind geometry and the compiled launcher; resolve pointers and the stream on every call."""
    ir = decode_problem(problem)
    uvu_schedule = _uvu_schedule(_UVU_TILED_FORWARD, ir, dtype, device, n)
    uvw_schedule = _uvw_schedule(ir, dtype, False)
    plan = _plan(
        "a", problem, dtype, False, dtype == torch.float32 and n >= 16384, uvw_schedule=uvw_schedule, uvu_schedule=uvu_schedule
    )
    grid = _grid(plan, n)
    shape = (n, ir.dims[2])
    launch = _prepared(plan.kernel, dtype, device, plan.meta, plan.config.num_warps)

    def forward(x, y, w):
        out = x.new_empty(shape)
        args = (x, y, w, out, n)
        if launch is None:
            plan.kernel.run(*args, grid=grid, warmup=False, **plan.constants, num_warps=plan.config.num_warps)
        else:
            launch(grid, args, eager.launch_state((x, y, w, out), device))
        return out

    return forward


class _BackwardPlan:
    def __init__(self, ir, dtype, schedule, interpreted):
        if schedule == "tuned" and dtype != torch.float32:
            self.kernel = None
            return
        tuned = schedule == "tuned"
        self.fused = schedule != "0"
        self.num_warps = 2 if tuned else 4
        if self.fused:
            # All U channels must fit in one CTA, so no later dy reduction or
            # per-path output buffer is needed. Maximum multiplicity is 64.
            if (
                not _uvu_tiled_geometry(ir, tuned=tuned)
                or ir.dims[1] > 36
                or len(ir.paths) > (36 if tuned else 24)
                or sum(len(path.cg_nonzeros) * path.in2.mul for path in ir.paths) > 1024
                or len({path.out for path in ir.paths}) != len(ir.paths)
            ):
                self.kernel = None
                return
            width = max(block.mul for block in ir.blocks[0])
            self.batch_tile = 1 if tuned else 2
            self.constants = dict(BT=self.batch_tile, MT=1 << (width - 1).bit_length())
            name = "te3nn_tp_uvu_backward_" + ("tuned_" if tuned else "") + ir.key[:12]
            source = tp_codegen.generate_uvu_backward(ir, name, tuned=tuned)
        elif (
            not ir.paths
            or ir.shared_weights
            or any(path.mode != "uvu" or path.in2.mul != 1 or path.in1.mul not in (32, 64) for path in ir.paths)
            # Paired end-to-end controls favor separate partials for FP64 U64.
            or (dtype == torch.float64 and any(path.in1.mul == 64 for path in ir.paths))
            or max(block.dim for operand in ir.blocks for block in operand) > 5
        ):
            self.kernel = None
            return
        else:
            plans = tuple(_plan(op, ir.problem, dtype, False, False) for op in "bcd")
            if any(plan.config.num_warps != 4 for plan in plans):
                self.kernel = None
                return
            schedules = tuple(
                (op, plan.kind, plan.budget, plan.constants, _grid(plan, _MERGED_BATCH)) for op, plan in zip("bcd", plans)
            )
            name = "te3nn_tp_bcd_" + ir.key[:12]
            source, self.tiles = tp_codegen.generate_backward(ir, name, schedules)
            self.constants = {}
        self.meta = tuple(self.constants.items())
        owner = set()
        weakref.finalize(self, codegen.release, owner)
        self.kernel = codegen._load_cached(
            ("standalone_bcd_" + schedule, ir.key + str(dtype), interpreted),
            lambda: name,
            lambda: source,
            owner=owner,
        )

    def grid(self, n):
        return (_cdiv(n, self.batch_tile), 1, 1) if self.fused else (self.tiles, 1, 1)


@functools.lru_cache(maxsize=32)
def _backward_plan(problem, dtype, schedule, interpreted):
    return _BackwardPlan(decode_problem(problem), dtype, schedule, interpreted)


def run_backward(g, x, y, w, ir):
    """Launch all three partials for a fully requested terminal backward."""
    n = g.shape[0]
    if not n or (not g.is_cuda and not _INTERPRETED) or ir.shared_weights:
        return None
    if not (x.is_contiguous() and y.is_contiguous() and w.is_contiguous()):
        return None
    schedule = _uvu_schedule(_UVU_FUSED_BACKWARD, ir, g.dtype, g.device, n, backward=True)
    plan = _backward_plan(ir.problem, g.dtype, schedule, _INTERPRETED) if schedule != "0" else None
    if plan is None or plan.kernel is None:
        if _INTERPRETED or n != _MERGED_BATCH:
            return None
        plan = _backward_plan(ir.problem, g.dtype, "0", False)
        if plan.kernel is None:
            return None
    # The caller disables this combined path for dispatch modes and higher-order
    # recording. No downstream autograd node can observe a separate partial.
    dx, dy, dw = (g.new_empty(t.shape) for t in (x, y, w))
    args = (g.contiguous(), x, y, w, dx, dy, dw, n)
    grid = plan.grid(n)
    if _INTERPRETED or g.device.index == _CURRENT_DEVICE():
        _launch(plan.kernel, grid, args, plan.constants, plan.meta, plan.num_warps, tracing=False, interpreted=_INTERPRETED)
    else:
        with torch.cuda.device(g.device):
            _launch(plan.kernel, grid, args, plan.constants, plan.meta, plan.num_warps, tracing=False, interpreted=False)
    return dx, dy, dw


def run(op, t1, t2, t3, ir, *, tracing=False, output=None):
    """Evaluate a partial, optionally adding into a private pre-existing contiguous output."""
    n = t1.shape[0]
    dim = ir.weight_numel if op == "d" else ir.dims[_TARGET[op]]
    shared_gradient = ir.shared_weights and op == "d"
    shape = (dim,) if shared_gradient else (n, dim)
    if output is not None and (
        tracing
        or output.shape != shape
        or output.dtype != t1.dtype
        or output.device != t1.device
        or not output.is_contiguous()
    ):
        raise ValueError("a standalone partial can only accumulate into its own contiguous eager result")
    if n == 0 or dim == 0 or not ir.paths:
        return t1.new_zeros(shape) if output is None else output

    interpreted = _INTERPRETED
    # Do not specialize a dynamic export to a batch-size threshold.
    large_batch = t1.dtype == torch.float32 and (tracing or n >= 16384)
    device = t1.device
    uvu_schedule = _uvu_schedule(_UVU_TILED_FORWARD, ir, t1.dtype, device, n, tracing=tracing) if op == "a" else "0"
    uvw_schedule = _uvw_schedule(ir, t1.dtype, interpreted, tracing)
    plan = _plan(op, ir.problem, t1.dtype, interpreted, large_batch, uvw_schedule=uvw_schedule, uvu_schedule=uvu_schedule)
    if device.type == "cuda" and not tracing and device.index != _CURRENT_DEVICE():
        with torch.cuda.device(device):
            return _run_current(plan, t1, t2, t3, n, dim, shape, tracing, interpreted, output)
    return _run_current(plan, t1, t2, t3, n, dim, shape, tracing, interpreted, output)


def _run_current(plan, t1, t2, t3, n, dim, shape, tracing, interpreted, output):
    batch_tile, _, _, num_warps = plan.config
    if output is None or plan.shared_gradient:
        constants, meta = plan.constants, plan.meta
    else:
        constants, meta = plan.add_constants, plan.add_meta
    if plan.shared_gradient:
        # Partial storage is bounded by the fixed split count, independent of the batch size.
        nsplits = _SPLITS if tracing else min(_SPLITS, max(1, _cdiv(n, batch_tile)))
        out = t1.new_empty((nsplits, dim))
        tiles = nsplits
        if nsplits != 1:
            constants = dict(constants, NSPLIT=nsplits)
            meta = tuple(constants.items())
    else:
        out = t1.new_empty(shape) if output is None else output
        tiles = _grid(plan, n)[0]
    _launch(
        plan.kernel,
        (tiles, plan.groups, plan.channel_tiles),
        (t1, t2, t3, out, n),
        constants,
        meta,
        num_warps,
        tracing=tracing,
        interpreted=interpreted,
    )
    if not plan.shared_gradient:
        return out
    if nsplits == 1 and output is None:
        return out[0]
    result = t1.new_empty((dim,)) if output is None else output
    split_tile = 1 << (nsplits - 1).bit_length()
    constants = dict(TILE=128, SPLIT_TILE=split_tile, NSPLIT=nsplits, ADD=output is not None)
    _launch(
        _sum_kernel(interpreted),
        (_cdiv(dim, 128), 1, 1),
        (out, result, dim),
        constants,
        tuple(constants.items()),
        num_warps,
        tracing=tracing,
        interpreted=interpreted,
    )
    return result
