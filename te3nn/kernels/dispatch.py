r"""Backend registry of the kernel layer.

A backend is a name, an availability probe and a factory. The factory receives the front-end
`te3nn.o3.TensorProduct` (already checked and normalized) and returns a *runner*, a small picklable object called as
``runner(tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph=None)`` that returns
``edge_scale * index_add(0, edge_dst, tp(x[edge_src], edge_attr, weight))`` of shape ``[num_nodes, irreps_out.dim]``
(``graph`` is the optional `te3nn.kernels.Graph` of the call; runners that need no CSR ignore it).
A factory raises `NotImplementedError` for problems it cannot run.

Backends:

* ``"codegen"``: the existing `te3nn.o3.TensorProduct` (its FX code generation) between a gather and an ``index_add``;
  reference semantics. The front-end `te3nn.o3.TensorProduct` stays TorchScript-compatible, but
  `te3nn.o3.TensorProductConv` itself (with any backend) cannot be scripted: deploy it with ``torch.export`` /
  AOTInductor or ``torch.compile``.
* ``"folded"``: the S-form operators of `te3nn.kernels.ops` on the folded PyTorch kernels; only ``uvu`` paths with
  per-sample weights.
* ``"triton"`` (P2, available when triton is installed): the generated Triton S-form kernels of
  `te3nn.kernels.backends.triton` on CUDA (sm_80 or newer; ``TE3NN_TRITON_ALLOW_SM70=1`` opts sm_7x in), ROCm and XPU
  tensors; CPU tensors use the Triton interpreter under ``TRITON_INTERPRET=1``, and every other case the folded kernels
  (the choice of the last call is ``conv.last_impl``, the reason of a fallback ``conv.fallback_reason``).
* ``"luna"`` / ``"oeq"`` (P3a, opt-in by name; available when LunaEquivariance / openequivariance is installed, with
  ``pip install --no-deps``): the label-erased problem on the external library, verified in float64 against the folded
  kernels (on the CPU) before first use; CUDA (NVIDIA sm_80 or newer) only, explicit errors otherwise; eager only
  (``torch.compile`` runs the call in a graph break, ``torch.export`` refuses it; `te3nn.kernels.backends.external`).
* ``"fastest"`` (P3a, opt-in by name): on the first eager call per (device, dtype, edge/node bucket, gradient mode,
  graph reuse) every candidate (``"folded"``, ``"triton"`` when it would run compiled kernels, plus ``"luna"`` and
  ``"oeq"`` with ``TE3NN_ALLOW_EXTERNAL=1`` when installed and usable) is run once on the call's inputs, compared with
  ``"folded"`` (max-norm relative error `FASTEST_TOLERANCE`: 1e-12 in float64, 1e-5 in float32), timed (median of
  `FASTEST_REPEATS` runs: forward, plus the first-order backward when the inputs require grad) and the fastest verified
  candidate runs this and every later call with that key. Decisions are cached in ``$TE3NN_TUNE_DIR/fastest-v1.json``
  (default ``~/.cache/te3nn/tune``; directory 0700, atomic writes, a cached decision is never rewritten;
  ``TE3NN_FASTEST_CACHE=read`` uses cached decisions but never writes or creates anything, ``=0`` ignores the file)
  under a key of the problem, device model, dtype, buckets, candidate set, library versions and a digest of the
  kernel layer's sources (a cached decision is not verified again; the libraries' own first-use check is). While tracing
  (``torch.compile``, ``torch.export``, ``torch.jit.trace``) nothing is timed: the traced program uses the fastest
  traceable candidate (``"folded"`` or ``"triton"``) of a decision already made in this process for the call's key (for
  symbolic sizes: the latest decision for the device and dtype), else ``"folded"``. The choice of the last call is
  ``conv.selected_backend``, its implementation ``conv.last_impl``; `set_fastest_timer` replaces the timer (tests).

``"auto"`` resolves to the first candidate of `AUTO_CANDIDATES` (``("triton", "folded", "codegen")``) that is available
and whose factory accepts the problem, so CUDA sm>=80 runs native Triton kernels by default while CPU, V100 (sm_70),
no-Triton installations and non-UVU problems fall back seamlessly to ``"folded"`` or ``"codegen"``.

Differentiation: every backend supports `torch.autograd` to any order (``backward``, ``torch.autograd.grad`` with
``create_graph=True``), except ``"luna"`` and ``"oeq"`` (the orders their first-use probe verified, at most 3; higher
orders raise). On ``"folded"`` and ``"triton"`` the functorch differentiation transforms (``torch.func.grad``,
``jacrev``, ``jvp``, ...) are not supported: torch 2.11 does not apply the ``register_autograd`` formulas of custom
operators under them. ``"codegen"`` supports them.
"""
import contextlib
import hashlib
import json
import logging
import numbers
import os
import platform
import stat
import statistics
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import torch

from . import ops
from .graph import _is_tracing as _graph_is_tracing
from .ir import TPProblemIR, erase_labels, lower_tensor_product

__all__ = [
    "BackendInfo",
    "AUTO_CANDIDATES",
    "register_backend",
    "get_backend",
    "list_backends",
    "available_backends",
    "resolve_backend",
    "create_runner",
    "CodegenRunner",
    "FoldedRunner",
    "FastestRunner",
    "check_chunk_size",
    "is_tracing",
    "EXTERNAL_BACKENDS",
    "FASTEST_CANDIDATES",
    "TRACEABLE_BACKENDS",
    "FASTEST_TOLERANCE",
    "ALLOW_EXTERNAL_ENV",
    "TUNE_DIR_ENV",
    "FASTEST_CACHE_ENV",
    "FASTEST_CACHE_FILE",
    "tune_dir",
    "set_fastest_timer",
    "default_timer",
    "clear_fastest_decisions",
]

logger = logging.getLogger(__name__)

# Order in which "auto" tries backends: native Triton -> pure-PyTorch folded -> reference codegen.
AUTO_CANDIDATES: Tuple[str, ...] = ("triton", "folded", "codegen")


class BackendInfo(NamedTuple):
    name: str
    factory: Callable
    is_available: Callable[[], bool]
    description: str


_BACKENDS: Dict[str, BackendInfo] = {}
_UNAVAILABLE_REASONS: Dict[str, Callable[[], str]] = {}


def register_backend(
    name: str,
    factory: Callable,
    is_available: Optional[Callable[[], bool]] = None,
    description: str = "",
    overwrite: bool = False,
    unavailable_reason: Optional[Callable[[], str]] = None,
) -> None:
    """Register ``factory(tp, edge_scale=..., chunk_size=...) -> runner`` under ``name``.

    ``unavailable_reason()`` (optional) explains, in the error of an explicit request, why ``is_available()`` is false.
    """
    if name == "auto":
        raise ValueError("'auto' is reserved")
    if name in _BACKENDS and not overwrite:
        raise ValueError(f"backend {name!r} is already registered")
    _BACKENDS[name] = BackendInfo(name, factory, is_available or (lambda: True), description)
    if unavailable_reason is None:
        _UNAVAILABLE_REASONS.pop(name, None)
    else:
        _UNAVAILABLE_REASONS[name] = unavailable_reason


def get_backend(name: str) -> BackendInfo:
    try:
        return _BACKENDS[name]
    except KeyError:
        raise ValueError(f"unknown kernel backend {name!r}; registered: {sorted(_BACKENDS)} (or 'auto')") from None


def list_backends() -> List[str]:
    """All registered backend names."""
    return list(_BACKENDS)


def available_backends() -> List[str]:
    """Registered backends whose availability probe succeeds on this machine."""
    return [name for name, info in _BACKENDS.items() if info.is_available()]


def resolve_backend(name: str) -> str:
    """``"auto"`` -> the first available candidate in `AUTO_CANDIDATES`; other names are validated."""
    if name == "auto":
        for candidate in AUTO_CANDIDATES:
            if candidate in _BACKENDS and _BACKENDS[candidate].is_available():
                return candidate
        return "codegen"
    info = get_backend(name)
    if not info.is_available():
        reason = _UNAVAILABLE_REASONS.get(name)
        reason = reason() if reason is not None else ""
        raise RuntimeError(f"kernel backend {name!r} is not available on this machine" + (f": {reason}" if reason else ""))
    return name


def create_runner(name: str, tp, edge_scale: float = 1.0, chunk_size: Optional[int] = None):
    """Return ``(resolved_name, runner)``.

    For ``"auto"`` the candidates are tried in order and a candidate raising `NotImplementedError` falls back to
    ``"codegen"``; an explicitly requested backend propagates the error.
    """
    if name == "auto":
        for candidate in AUTO_CANDIDATES:
            info = _BACKENDS.get(candidate)
            if info is None or not info.is_available():
                continue
            try:
                return candidate, info.factory(tp, edge_scale=edge_scale, chunk_size=chunk_size)
            except NotImplementedError:
                continue
        return "codegen", _BACKENDS["codegen"].factory(tp, edge_scale=edge_scale, chunk_size=chunk_size)
    resolved = resolve_backend(name)
    return resolved, _BACKENDS[resolved].factory(tp, edge_scale=edge_scale, chunk_size=chunk_size)


def check_chunk_size(chunk_size) -> Optional[int]:
    """``None`` or a positive Python int (any `numbers.Integral`, e.g. a numpy integer, is accepted)."""
    if chunk_size is None:
        return None
    if not isinstance(chunk_size, numbers.Integral) or isinstance(chunk_size, bool) or int(chunk_size) <= 0:
        raise ValueError(f"chunk_size must be None or a positive int, got {chunk_size!r}")
    return int(chunk_size)


class CodegenRunner:
    """``edge_scale * index_add(0, edge_dst, tp(x[edge_src], edge_attr, weight))`` with the module's own codegen."""

    name = "codegen"

    def __init__(self, edge_scale: float = 1.0):
        self.edge_scale = float(edge_scale)

    @classmethod
    def from_tensor_product(cls, tp, edge_scale: float = 1.0, chunk_size: Optional[int] = None) -> "CodegenRunner":
        return cls(edge_scale)

    def __call__(self, tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes: int, graph=None) -> torch.Tensor:
        gathered = x.index_select(0, edge_src)
        forward = tp
        # TensorProduct already selects FX when tracing. Retain the module call so the tracer sees the child.
        if getattr(tp, "backend", None) == "triton" and not torch.jit.is_tracing():
            forward = getattr(tp, "_forward_codegen", tp)
        # Internal weights: call with two arguments, the signature of a traced front end.
        edge = forward(gathered, edge_attr) if weight is None else forward(gathered, edge_attr, weight)
        out = edge.new_zeros((num_nodes, edge.shape[-1])).index_add(0, edge_dst, edge)
        if self.edge_scale != 1.0:
            out = out * self.edge_scale
        return out

    def __repr__(self):
        return f"CodegenRunner(edge_scale={self.edge_scale!r})"


class FoldedRunner:
    """S-form convolution ``te3nn::sform_a`` on the folded kernels; ``edge_scale`` is folded into the coefficients."""

    name = "folded"

    def __init__(self, ir: TPProblemIR, chunk_size: Optional[int] = None):
        self.ir = ir
        self.chunk_size = check_chunk_size(chunk_size)
        self.problem = ops.register_problem(ir)

    @classmethod
    def from_tensor_product(cls, tp, edge_scale: float = 1.0, chunk_size: Optional[int] = None) -> "FoldedRunner":
        if tp.shared_weights or tp.internal_weights:
            raise NotImplementedError("the folded backend needs shared_weights=False and internal_weights=False")
        ir = lower_tensor_product(tp).with_scale(edge_scale)
        return cls(ir, chunk_size)

    def __call__(self, tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes: int, graph=None) -> torch.Tensor:
        if weight is None:
            raise ValueError("the folded backend needs per-edge weights of shape [num_edges, weight_numel]")
        chunk = 0 if self.chunk_size is None else self.chunk_size
        return ops.sform_a(x, edge_attr, weight, edge_src, edge_dst, num_nodes, self.problem, chunk)

    # pickling: keep the IR (pure data) and re-register it on load, the registry is process-local
    def __getstate__(self):
        return {"ir": self.ir, "chunk_size": self.chunk_size}

    def __setstate__(self, state):
        self.ir = state["ir"]
        self.chunk_size = state["chunk_size"]
        self.problem = ops.register_problem(self.ir)

    def __repr__(self):
        return f"FoldedRunner(problem={self.ir.key[:12]}, chunk_size={self.chunk_size!r})"


register_backend(
    "codegen",
    CodegenRunner.from_tensor_product,
    description="te3nn.o3.TensorProduct code generation + index_add (reference)",
)
register_backend(
    "folded",
    FoldedRunner.from_tensor_product,
    description="pure-PyTorch folded S-form kernels (uvu, per-sample weights; any device)",
)


def _triton_available() -> bool:
    from .backends.triton import is_available  # lazy: imports neither triton nor the operators

    return is_available()


def _triton_factory(tp, edge_scale: float = 1.0, chunk_size: Optional[int] = None):
    from .backends.triton import TritonRunner

    return TritonRunner.from_tensor_product(tp, edge_scale=edge_scale, chunk_size=chunk_size)


register_backend(
    "triton",
    _triton_factory,
    _triton_available,
    description="generated Triton S-form kernels (uvu, mul2 == 1, per-sample weights; CUDA/ROCm/XPU, CPU interpreter)",
)


# --- tracing -----------------------------------------------------------------------------------------------------------


def _tracing_mode_active() -> bool:
    get_mode = getattr(torch._C, "_get_dispatch_mode", None)
    keys = getattr(torch._C, "_TorchDispatchModeKey", None)
    if get_mode is None or keys is None:  # pragma: no cover - old torch: any dispatch mode counts
        stack_len = getattr(torch._C, "_len_torch_dispatch_stack", None)
        return stack_len is not None and stack_len() > 0
    return any(get_mode(getattr(keys, name)) is not None for name in ("FAKE", "PROXY", "FUNCTIONAL") if hasattr(keys, name))


def is_tracing(*tensors) -> bool:
    """True while torch.compile / torch.export / AOTI / make_fx / torch.jit trace: dynamo is compiling, jit is tracing
    or scripting, a tensor is fake or functional, or a fake / proxy / functionalization mode is active."""
    if _graph_is_tracing():
        return True
    try:
        from torch._subclasses.fake_tensor import is_fake
    except ImportError:  # pragma: no cover - old torch
        is_fake = None
    is_functional = getattr(torch, "_is_functional_tensor", None)
    for t in tensors:
        if t is None:
            continue
        if (is_fake is not None and is_fake(t)) or (is_functional is not None and is_functional(t)):
            return True
    return _tracing_mode_active()


# --- external libraries (P3a): "luna" and "oeq" ----------------------------------------------------------------------

EXTERNAL_BACKENDS: Tuple[str, ...] = ("luna", "oeq")


def _external():
    from .backends import external  # lazy: imports neither library

    return external


def _external_entry(name: str):
    def factory(tp, edge_scale: float = 1.0, chunk_size: Optional[int] = None):
        return _external().ExternalRunner.from_tensor_product(name, tp, edge_scale=edge_scale, chunk_size=chunk_size)

    def available() -> bool:
        return _external().is_installed(name)

    def reason() -> str:
        return _external().unavailable_reason(name)

    return factory, available, reason


for _name, _description in (
    ("luna", "LunaEquivariance 0.2.0 uvu convolution on the label-erased problem (external, opt-in; NVIDIA sm_80+)"),
    ("oeq", "OpenEquivariance 0.7.0 deterministic convolution on the label-erased problem (external, opt-in; CUDA)"),
):
    _factory, _available, _reason = _external_entry(_name)
    register_backend(_name, _factory, _available, description=_description, unavailable_reason=_reason)
del _name, _description, _factory, _available, _reason


# --- "fastest" (P3a) ------------------------------------------------------------------------------------------------------

FASTEST_CANDIDATES: Tuple[str, ...] = ("folded", "triton", "luna", "oeq")  # also the order of ties
TRACEABLE_BACKENDS: Tuple[str, ...] = ("folded", "triton")
# Max-norm relative error of every compared tensor against "folded" (the repository's float64 tolerance and the float32
# agreement bound of tests/kernels/triton_gpu_test.py).
FASTEST_TOLERANCE: Dict[str, float] = {"torch.float64": 1e-12, "torch.float32": 1e-5}
FASTEST_WARMUP = 1
FASTEST_REPEATS = 5
FASTEST_SEED = 20261116
ALLOW_EXTERNAL_ENV = "TE3NN_ALLOW_EXTERNAL"
TUNE_DIR_ENV = "TE3NN_TUNE_DIR"
FASTEST_CACHE_ENV = "TE3NN_FASTEST_CACHE"
FASTEST_CACHE_FILE = "fastest-v1.json"
FASTEST_SCHEMA = "te3nn-fastest/1"
_MAX_CACHE_BYTES = 8 * 1024 * 1024
_MAX_CACHE_ENTRIES = 4096

_FASTEST_LOCK = threading.RLock()
_DECISIONS: Dict[str, Dict[str, Any]] = {}  # digest of the decision fields -> decision (process-wide)
_FASTEST_TIMER: Optional[Callable] = None
_WARNED = set()


def _warn_once(key, message: str, *args) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(message, *args)


def set_fastest_timer(timer: Optional[Callable]) -> Optional[Callable]:
    """Replace the timer of ``backend="fastest"`` (``None``: `default_timer`); returns the previous one.

    ``timer(run, device, name) -> seconds``: ``run()`` executes one pass of candidate ``name`` on ``device`` (its result
    already verified); the returned number is compared between candidates (smaller is faster).
    """
    global _FASTEST_TIMER
    previous, _FASTEST_TIMER = _FASTEST_TIMER, timer
    return previous


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "xpu" and getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
        torch.xpu.synchronize(device)


def default_timer(run: Callable, device, name: str = "") -> float:
    """Median of `FASTEST_REPEATS` runs after `FASTEST_WARMUP` warm-up runs: CUDA events on CUDA devices, the wall
    clock between device synchronizations elsewhere."""
    device = device if isinstance(device, torch.device) else torch.device(device)
    for _ in range(FASTEST_WARMUP):
        run()
    _synchronize(device)
    times = []
    if device.type == "cuda" and torch.cuda.is_available():
        with torch.cuda.device(device):
            for _ in range(FASTEST_REPEATS):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                run()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) * 1e-3)
    else:
        for _ in range(FASTEST_REPEATS):
            begin = time.perf_counter()
            run()
            _synchronize(device)
            times.append(time.perf_counter() - begin)
    return float(statistics.median(times))


def _bucket(n: int) -> int:
    """Smallest power of two >= ``n`` (0 for 0): calls with sizes in one bucket share a decision."""
    n = int(n)
    return 0 if n <= 0 else 1 << (n - 1).bit_length()


def _relerr(a: torch.Tensor, b: torch.Tensor) -> float:
    """max |a - b| / max |b| in float64 (``inf`` for different shapes, 0 if both vanish)."""
    if a.shape != b.shape:
        return float("inf")
    if b.numel() == 0:
        return 0.0
    a, b = a.detach().to(torch.float64), b.detach().to(torch.float64)
    scale = float(b.abs().max())
    difference = float((a - b).abs().max())
    return difference / scale if scale > 0 else difference


def _digest(fields: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def tune_dir() -> str:
    """Directory of the tuning caches: ``$TE3NN_TUNE_DIR`` or ``~/.cache/te3nn/tune``."""
    path = os.environ.get(TUNE_DIR_ENV)
    if not path:
        path = os.path.join(os.path.expanduser("~"), ".cache", "te3nn", "tune")
    return path


def _cache_mode() -> str:
    """``TE3NN_FASTEST_CACHE``: ``"1"`` (default) read and write, ``"read"`` read only (missing decisions are measured
    and kept in memory; the directory is neither created nor changed), ``"0"`` no file at all."""
    value = os.environ.get(FASTEST_CACHE_ENV, "1").strip().lower()
    if value in ("0", "off", "false", "no"):
        return "off"
    return "read" if value in ("read", "ro", "readonly", "read-only", "cache") else "write"


def _readable_dir(path: str) -> Tuple[bool, str]:
    """``path`` is an existing directory of this user that others cannot write to (checked, never changed)."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return False, ""
    except OSError as e:
        return False, f"cannot inspect it ({e})"
    if not stat.S_ISDIR(st.st_mode):
        return False, "it is not a directory"
    if os.name != "nt":
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            return False, f"it belongs to uid {st.st_uid}"
        if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            return False, "other users can write to it"
    return True, ""


def _private_dir(path: str) -> Tuple[bool, str]:
    """Create ``path`` (mode 0700) or check it: ``(usable, reason if not)``, with the policy of the Triton caches
    (`te3nn.kernels.backends.triton.codegen._private_dir`, non-strict): another owner, a non-directory or a symbolic
    link to a directory others can write to are refused; a real directory others can *write* to is restricted to 0700;
    a directory others can only read is left as it is."""
    from .backends.triton.codegen import _private_dir as private_dir  # no triton import

    return private_dir(path, strict=False)


def _valid_entry(digest: str, entry) -> bool:
    if not isinstance(entry, dict) or not isinstance(entry.get("fields"), dict) or _digest(entry["fields"]) != digest:
        return False
    ranking = entry.get("ranking")
    candidates = entry["fields"].get("candidates")
    if not isinstance(ranking, list) or not ranking or not isinstance(candidates, list):
        return False
    if not all(name in FASTEST_CANDIDATES and name in candidates for name in ranking):
        return False
    return entry.get("backend") == ranking[0] and entry.get("traceable") in TRACEABLE_BACKENDS


def _read_decisions(path: str) -> Dict[str, Dict[str, Any]]:
    """Valid entries of the decision file ``path`` (``{}`` if it is missing; an unsafe or corrupt file is ignored)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return {}
    except OSError as e:
        _warn_once(("open", path), "te3nn fastest: ignoring the decision cache %s (%s)", path, e)
        return {}
    try:
        with os.fdopen(fd, "rb") as handle:
            st = os.fstat(handle.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("it is not a regular file")
            if os.name != "nt" and hasattr(os, "getuid") and st.st_uid != os.getuid():
                raise ValueError(f"it belongs to uid {st.st_uid}")
            if os.name != "nt" and st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                raise ValueError("other users can write to it")
            if st.st_size > _MAX_CACHE_BYTES:
                raise ValueError(f"it is larger than {_MAX_CACHE_BYTES} bytes")
            data = json.loads(handle.read(_MAX_CACHE_BYTES + 1).decode("utf-8"))
        if not isinstance(data, dict) or data.get("schema") != FASTEST_SCHEMA or not isinstance(data.get("entries"), dict):
            raise ValueError(f"it is not a {FASTEST_SCHEMA} file")
    except (OSError, ValueError, UnicodeError, RecursionError, MemoryError) as e:
        _warn_once(("read", path, type(e).__name__), "te3nn fastest: ignoring the decision cache %s (%s)", path, e)
        return {}
    try:
        return {digest: entry for digest, entry in data["entries"].items() if _valid_entry(digest, entry)}
    except (TypeError, ValueError, RecursionError) as e:  # entries that cannot even be hashed or compared
        _warn_once(("entries", path, type(e).__name__), "te3nn fastest: ignoring the decision cache %s (%s)", path, e)
        return {}


def _cache_path(write: bool) -> Optional[str]:
    """The decision file, ``None`` when the mode or the directory does not allow the access (``write``: read and
    write, the directory is created or restricted to 0700; else read only, nothing is created or changed)."""
    mode = _cache_mode()
    if mode == "off" or (write and mode != "write"):
        return None
    directory = tune_dir()
    usable, reason = _private_dir(directory) if mode == "write" else _readable_dir(directory)
    if not usable:
        if reason:
            _warn_once(
                ("dir", directory),
                "te3nn fastest: decisions are kept in memory only: %s is not usable (%s)",
                directory,
                reason,
            )
        return None
    return os.path.join(directory, FASTEST_CACHE_FILE)


def _load_decision(digest: str) -> Optional[Dict[str, Any]]:
    path = _cache_path(write=False)
    return None if path is None else _read_decisions(path).get(digest)


@contextlib.contextmanager
def _file_lock(directory: str):
    """Exclusive advisory lock of the decision file (POSIX ``flock`` on ``.fastest.lock``; no lock elsewhere)."""
    try:
        import fcntl
    except ImportError:  # pragma: no cover - not POSIX
        yield
        return
    fd = os.open(os.path.join(directory, ".fastest.lock"), os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _store_decision(digest: str, record: Dict[str, Any]) -> None:
    """Add a new decision to the file (read-write mode only); a decision already in the file is never rewritten."""
    path = _cache_path(write=True)
    if path is None:
        return
    try:
        with _file_lock(os.path.dirname(path)):  # read, merge and replace under the lock: concurrent writers lose nothing
            _merge_decision(path, digest, record)
    except OSError as e:
        _warn_once(("lock", path), "te3nn fastest: cannot lock the decision cache %s (%s)", path, e)


def _merge_decision(path: str, digest: str, record: Dict[str, Any]) -> None:
    entries = _read_decisions(path)
    if digest in entries:  # another process decided first: the file keeps its decision, unchanged
        return
    entries[digest] = record
    if len(entries) > _MAX_CACHE_ENTRIES:  # keep the newest decisions
        newest = sorted(entries, key=lambda key: entries[key].get("created", 0.0), reverse=True)[:_MAX_CACHE_ENTRIES]
        entries = {key: entries[key] for key in newest}
    directory = os.path.dirname(path)
    try:
        fd, tmp = tempfile.mkstemp(prefix=".fastest-", suffix=".tmp", dir=directory)  # mode 0600
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"schema": FASTEST_SCHEMA, "entries": entries}, handle, sort_keys=True, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
    except (OSError, ValueError) as e:
        _warn_once(("write", path), "te3nn fastest: cannot write the decision cache %s (%s)", path, e)


def clear_fastest_decisions() -> None:
    """Forget the decisions of this process (the on-disk cache is kept)."""
    with _FASTEST_LOCK:
        _DECISIONS.clear()


def _device_identity(device: torch.device) -> Dict[str, Any]:
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        return {
            "type": "cuda",
            "name": torch.cuda.get_device_name(index),
            "capability": list(torch.cuda.get_device_capability(index)),
            "hip": getattr(torch.version, "hip", None),
            "cuda": getattr(torch.version, "cuda", None),
        }
    if device.type == "xpu":
        index = device.index if device.index is not None else 0
        return {"type": "xpu", "name": torch.xpu.get_device_name(index)}
    return {
        "type": device.type,
        "machine": platform.machine(),
        "processor": platform.processor(),
        "threads": torch.get_num_threads(),
    }


_CODE_DIGEST: List[Optional[str]] = []


def _code_digest() -> Optional[str]:
    """sha256 of the kernel layer's Python sources (``te3nn/kernels/**.py``): a decision taken with other kernels
    (another commit with the same version string) is never reused. ``None`` if the sources cannot be read."""
    if not _CODE_DIGEST:
        digest = hashlib.sha256()
        root = os.path.dirname(os.path.abspath(__file__))
        try:
            for folder, directories, files in sorted(os.walk(root)):
                directories[:] = sorted(d for d in directories if d != "__pycache__")
                for name in sorted(files):
                    if name.endswith(".py"):
                        path = os.path.join(folder, name)
                        digest.update(os.path.relpath(path, root).encode("utf-8") + b"\0")
                        with open(path, "rb") as handle:
                            digest.update(handle.read() + b"\0")
            _CODE_DIGEST.append(digest.hexdigest())
        except OSError:
            _CODE_DIGEST.append(None)
    return _CODE_DIGEST[0]


def _versions(candidates) -> Dict[str, Optional[str]]:
    te3nn = sys.modules.get("te3nn")
    versions = {"te3nn": getattr(te3nn, "__version__", None), "kernels": _code_digest(), "torch": torch.__version__}
    if "triton" in candidates:
        from .backends.external import distribution_version

        versions["triton"] = distribution_version("triton")
    for name in EXTERNAL_BACKENDS:
        if name in candidates:
            versions[name] = _external().library_version(name)
    return versions


class FastestRunner:
    r"""The ``"fastest"`` backend: per call key, the fastest verified candidate (see the module documentation).

    ``selected_backend`` is the candidate of the last call (``None`` before the first one), ``selection`` its decision
    record (timings in seconds, rejected and skipped candidates with reasons, the key fields), ``last_impl`` the
    implementation the selected runner reported. ``chunk_size`` is passed to the candidates.
    """

    name = "fastest"

    def __init__(self, ir: TPProblemIR, chunk_size: Optional[int] = None):
        self.ir = ir
        self.chunk_size = check_chunk_size(chunk_size)
        self._setup()

    def _setup(self) -> None:
        self._folded = FoldedRunner(self.ir, self.chunk_size)
        self._runners: Dict[str, Any] = {"folded": self._folded}
        self._choices: Dict[Tuple, Dict[str, Any]] = {}  # call key -> decision
        self._latest: Dict[Tuple, str] = {}  # (device type, index, dtype) -> traceable choice of the latest decision
        self._erasable: Optional[bool] = None
        self.selected_backend: Optional[str] = None
        self.selection: Optional[Dict[str, Any]] = None
        self._last = None
        self._graph_fallback_reason: Optional[str] = None

    @classmethod
    def from_tensor_product(cls, tp, edge_scale: float = 1.0, chunk_size: Optional[int] = None) -> "FastestRunner":
        if tp.shared_weights or tp.internal_weights:
            raise NotImplementedError("the fastest backend needs shared_weights=False and internal_weights=False")
        return cls(lower_tensor_product(tp).with_scale(edge_scale), chunk_size)

    @property
    def last_impl(self) -> Optional[str]:
        """Implementation of the last call: the selected runner's ``last_impl`` (e.g. ``"triton"``, ``"luna"``), the
        selected backend's name for runners without one (``"folded"``); ``None`` before the first call."""
        if self._last is None:
            return None
        return getattr(self._last, "last_impl", None) or self.selected_backend

    @property
    def triton_config(self):
        """``triton_config`` of the selected runner of the last call (``None`` unless it is the Triton runner)."""
        return None if self._last is None else getattr(self._last, "triton_config", None)

    @property
    def fallback_reason(self) -> Optional[str]:
        """Why the last call used a fallback, if the decision or selected runner supplied a reason."""
        if self._graph_fallback_reason is not None:
            return self._graph_fallback_reason
        return None if self._last is None else getattr(self._last, "fallback_reason", None)

    def __call__(self, tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes: int, graph=None) -> torch.Tensor:
        if weight is None:
            raise ValueError("the fastest backend needs per-edge weights of shape [num_edges, weight_numel]")
        if is_tracing(x, edge_attr, weight, edge_src):
            name = self._traced_choice(x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph)
        else:
            name = self._eager_choice(tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph)
        runner = self._runners[name]
        self.selected_backend = name
        self._last = runner
        self._graph_fallback_reason = None
        try:
            return runner(tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph=graph)
        except _external().ExternalBackendUnsupportedGraph as error:
            if name != "oeq":
                raise
            # The size bucket can share one decision between graphs with different edge topology.
            record = self.selection
            name = record["traceable"]
            runner = self._runners[name]
            self.selected_backend, self._last = name, runner
            self._graph_fallback_reason = str(error)
            self.selection = dict(
                record, backend=name, ranking=[name], rejected={**record["rejected"], "oeq": self._graph_fallback_reason}
            )
            return runner(tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph=graph)

    # --- keys --------------------------------------------------------------------------------------------------------

    @staticmethod
    def _call_key(x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph) -> Optional[Tuple]:
        """``(device type, index, dtype, edge bucket, node bucket, grad, graph reuse)``; ``None`` for symbolic sizes."""
        num_edges = edge_attr.shape[0]
        if type(num_edges) is not int or type(num_nodes) is not int:
            return None
        grad = torch.is_grad_enabled() and (x.requires_grad or edge_attr.requires_grad or weight.requires_grad)
        reuse = graph is not None and graph.edge_src is edge_src and graph.edge_dst is edge_dst
        return (x.device.type, x.device.index, x.dtype, _bucket(num_edges), _bucket(num_nodes), bool(grad), bool(reuse))

    def _traced_choice(self, x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph) -> str:
        """While tracing nothing is timed: a decision already made in this process, else folded."""
        key = self._call_key(x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph)
        record = None if key is None else self._choices.get(key)
        if record is not None:
            return record["traceable"]
        name = self._latest.get((x.device.type, x.device.index, x.dtype))
        return "folded" if name is None else name

    def _eager_choice(self, tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph) -> str:
        key = self._call_key(x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph)
        record = self._choices.get(key)
        if record is not None and "triton" in record["fields"]["candidates"]:
            # set_config / set_merge / a new autotuner selection change the Triton variant: decide again
            current = self._triton_variant(x.device, x.dtype, edge_attr.shape[0], num_nodes)
            if current != record["fields"].get("triton_variant"):
                record = None
        if record is None:
            with _FASTEST_LOCK:
                record = self._choices.get(key)
                if record is not None and "triton" in record["fields"]["candidates"]:
                    current = self._triton_variant(x.device, x.dtype, edge_attr.shape[0], num_nodes)
                    if current != record["fields"].get("triton_variant"):
                        record = None
                if record is None:
                    record = self._decide(key, tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph)
                    self._choices[key] = record
        self._latest[key[:3]] = record["traceable"]
        self.selection = record
        return record["backend"]

    # --- candidates --------------------------------------------------------------------------------------------------

    def _candidates(self, device: torch.device, dtype: torch.dtype) -> Tuple[List[str], Dict[str, str]]:
        names, skipped = ["folded"], {}
        supported_dtype = dtype in (torch.float32, torch.float64)
        info = _BACKENDS.get("triton")
        if not supported_dtype:
            skipped["triton"] = f"{dtype} (the Triton kernels run float32 and float64)"
        elif info is None or not info.is_available():
            skipped["triton"] = "not available (needs triton and torch.library.triton_op)"
        else:
            from .backends.triton import impl_reason

            impl, reason = impl_reason(device, self.ir)
            if impl == "triton":
                names.append("triton")
            else:
                skipped["triton"] = f"it would run {impl} on {device.type} ({reason})" if reason else f"it would run {impl}"
        allowed = os.environ.get(ALLOW_EXTERNAL_ENV, "0") == "1"
        for name in EXTERNAL_BACKENDS:
            if not allowed:
                skipped[name] = f"external libraries are candidates only with {ALLOW_EXTERNAL_ENV}=1"
                continue
            external = _external()
            if not external.is_installed(name):
                skipped[name] = external.unavailable_reason(name)
                continue
            if not supported_dtype:
                skipped[name] = f"{dtype} (the libraries run float32 and float64)"
                continue
            if self._erasable is None:
                try:
                    erase_labels(self.ir)
                    self._erasable = True
                except ValueError:
                    self._erasable = False
            if not self._erasable:
                skipped[name] = "not an (l, p, t) problem: the labels cannot be erased"
                continue
            try:
                external.check_device(device, name)
            except external.ExternalBackendUnavailable as error:
                skipped[name] = str(error)
                continue
            names.append(name)
        return names, skipped

    def _runner(self, name: str):
        runner = self._runners.get(name)
        if runner is None:
            if name == "triton":
                from .backends.triton import TritonRunner

                runner = TritonRunner(self.ir, self.chunk_size)
            else:
                runner = _external().ExternalRunner(name, self.ir, self.chunk_size)
            self._runners[name] = runner
        return runner

    def _triton_variant(self, device, dtype, num_edges, num_nodes) -> Optional[str]:
        """The Triton variant of this call (configuration, merge policy and the autotuner's selection for the device,
        dtype and bucket: `te3nn.kernels.backends.triton.launch.variant`, read only in the ``cache`` / ``0`` autotune
        modes); eager calls only."""
        try:
            from .backends.triton import variant

            return variant(self.ir.key, device, dtype, num_edges, num_nodes)
        except Exception:  # noqa: B902 - the variant string only refines the key
            return None

    def _fields(self, key, device, dtype, candidates, num_edges=None, num_nodes=None) -> Dict[str, Any]:
        fields = {
            "schema": FASTEST_SCHEMA,
            "problem": self.ir.key,
            "device": _device_identity(device),
            "dtype": str(dtype),
            "edges_bucket": key[3],
            "nodes_bucket": key[4],
            "grad": key[5],
            "graph": key[6],
            "chunk_size": self.chunk_size,
            "candidates": list(candidates),
            "versions": _versions(candidates),
        }
        if "triton" in candidates:
            fields["triton_variant"] = self._triton_variant(device, dtype, num_edges, num_nodes)
        return fields

    # --- decisions ---------------------------------------------------------------------------------------------------

    def _decide(self, key, tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph) -> Dict[str, Any]:
        device, dtype = x.device, x.dtype
        candidates, skipped = self._candidates(device, dtype)
        fields = self._fields(key, device, dtype, candidates, edge_attr.shape[0], num_nodes)
        digest = _digest(fields)
        record = _DECISIONS.get(digest)
        if record is None:
            loaded = _load_decision(digest)
            if loaded is not None:
                try:
                    for name in {loaded["backend"], loaded["traceable"]}:
                        self._runner(name)
                    record = loaded
                except Exception as error:  # noqa: B902 - e.g. the library no longer imports: measure again
                    logger.warning("te3nn fastest: cached decision %s is unusable (%r); measuring again", digest[:12], error)
        if record is None:
            record = self._measure(fields, candidates, skipped, tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph)
            _store_decision(digest, record)
            logger.info(
                "te3nn fastest: %s for problem %s on %s %s (timings %s, rejected %s)",
                record["backend"],
                self.ir.key[:12],
                fields["device"].get("name", device.type),
                dtype,
                record["timings"],
                sorted(record["rejected"]),
            )
        for name in {record["backend"], record["traceable"]}:
            self._runner(name)
        if len(_DECISIONS) >= 4096 and digest not in _DECISIONS:  # e.g. one per conv.edge_scale value; the disk cache stays
            _DECISIONS.clear()
        _DECISIONS[digest] = record
        return record

    def _measure(self, fields, candidates, skipped, tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph):
        record = {
            "backend": "folded",
            "ranking": ["folded"],
            "traceable": "folded",
            "timings": {},
            "rejected": {},
            "skipped": dict(skipped),
            "max_rel_errors": {},
            "fields": fields,
            "created": time.time(),
            "timer": "custom" if _FASTEST_TIMER is not None else "default",
        }
        if len(candidates) == 1:
            name = candidates[0]
            record.update(backend=name, ranking=[name], traceable=name if name in TRACEABLE_BACKENDS else "folded")
            return record
        grad = fields["grad"]
        inputs = (x, edge_attr, weight)
        wanted = [i for i, t in enumerate(inputs) if grad and t.requires_grad]
        leaves = tuple(t.detach().requires_grad_(i in wanted) for i, t in enumerate(inputs))
        cotangent = None
        if wanted:
            generator = torch.Generator(device="cpu").manual_seed(FASTEST_SEED)
            cotangent = torch.randn((num_nodes, self.ir.dim_out), dtype=torch.float64, generator=generator)
            cotangent = cotangent.to(device=x.device, dtype=x.dtype)

        def make_run(runner):
            def run():
                if wanted:
                    with torch.enable_grad():
                        out = runner(tp, *leaves, edge_src, edge_dst, num_nodes, graph=graph)
                        grads = torch.autograd.grad(out, [leaves[i] for i in wanted], cotangent)
                    return (out.detach(),) + tuple(grads)
                with torch.no_grad():
                    return (runner(tp, *leaves, edge_src, edge_dst, num_nodes, graph=graph),)

            return run

        reference = make_run(self._folded)()
        bound = FASTEST_TOLERANCE.get(str(x.dtype))
        accepted = {}
        for name in candidates:
            if name == "folded":
                accepted[name] = make_run(self._folded)
                continue
            try:
                runner = self._runner(name)
                run = make_run(runner)
                values = run()  # compiles / builds, and verifies external libraries, before anything is timed
                if bound is None:
                    record["rejected"][name] = f"no fastest tolerance for {x.dtype}"
                    continue
                error = max(_relerr(a, b) for a, b in zip(values, reference))
                del values
                impl = getattr(runner, "last_impl", None) or name
                if impl != name:
                    record["rejected"][name] = f"it ran {impl!r} instead ({getattr(runner, 'fallback_reason', '')})"
                elif not error <= bound:  # also rejects NaN
                    record["rejected"][name] = f"max relative error {error:.3e} against folded exceeds {bound:.0e}"
                else:
                    record["max_rel_errors"][name] = error
                    accepted[name] = run
            except Exception as error:  # noqa: B902 - a failing candidate is rejected, with the evidence
                record["rejected"][name] = repr(error)[:2000]
        if len(accepted) > 1:
            timer = _FASTEST_TIMER if _FASTEST_TIMER is not None else default_timer
            for name, run in accepted.items():
                try:
                    record["timings"][name] = float(timer(run, x.device, name))
                except Exception as error:  # noqa: B902
                    record["rejected"][name] = f"timing failed: {error!r}"[:2000]
            accepted = {name: run for name, run in accepted.items() if name in record["timings"]}
        timings = record["timings"]
        ranking = sorted(accepted, key=lambda name: (timings.get(name, 0.0), FASTEST_CANDIDATES.index(name)))
        if not ranking:
            ranking = ["folded"]  # every timing failed: the reference itself ran above
        record.update(
            backend=ranking[0], ranking=ranking, traceable=next((n for n in ranking if n in TRACEABLE_BACKENDS), "folded")
        )
        return record

    # pickling: the problem only; decisions are taken again (or loaded from the cache) in the new process
    def __getstate__(self):
        return {"ir": self.ir, "chunk_size": self.chunk_size}

    def __setstate__(self, state):
        self.ir = state["ir"]
        self.chunk_size = state["chunk_size"]
        self._setup()

    def __repr__(self):
        return f"FastestRunner(problem={self.ir.key[:12]}, selected={self.selected_backend!r}, chunk_size={self.chunk_size!r})"


register_backend(
    "fastest",
    FastestRunner.from_tensor_product,
    description="measures folded, triton (and luna/oeq with TE3NN_ALLOW_EXTERNAL=1) on first use, runs the fastest "
    "verified one (decisions cached in TE3NN_TUNE_DIR)",
)
