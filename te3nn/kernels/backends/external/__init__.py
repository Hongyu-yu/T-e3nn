r"""External convolution libraries as opt-in backends: LunaEquivariance (``"luna"``) and OpenEquivariance (``"oeq"``).

``o3.TensorProductConv(..., backend="luna")`` (or ``"oeq"``) runs the convolution on the library. Naming the backend is
the opt-in; nothing else ever selects a library, except ``backend="fastest"`` with ``TE3NN_ALLOW_EXTERNAL=1``
(`te3nn.kernels.dispatch`). How a T-e3nn problem reaches a library:

1. **Label erasure.** The libraries only know upstream-e3nn ``(l, p)`` irreps. The lowered problem
   (`te3nn.kernels.ir.lower_tensor_product`, selection rules and normalization of the T-e3nn front end) is erased with
   `te3nn.kernels.ir.erase_labels`: ``(mul, (l, p, t)) -> (mul, (l, p))``, block order, duplicates and the instruction
   table unchanged. Erasure is exact for the numerical kernel; paths are never regenerated from erased labels.
2. **Path weights.** The final coefficient ``c`` of every path (normalization and ``|edge_scale|`` included) is passed
   as an e3nn 6-tuple with ``irrep_normalization="none"`` and ``path_normalization="none"``: the libraries copy e3nn's
   formula ``sqrt(alpha * path_weight)`` with ``alpha = 1``, so ``c * c`` is passed and the library's normalized
   weights are checked against ``c`` (`PATH_WEIGHT_RTOL`). A negative ``edge_scale`` negates the result.
3. **Graphs.** Luna needs edges sorted by destination, OpenEquivariance's deterministic mode edges sorted by
   ``(destination, source)`` plus the transpose permutation ``sender_perm``. The wrapper sorts the edge indices and
   permutes the edge data inside the differentiable call, so gradients w.r.t. ``edge_attr`` and ``weight`` come back in
   the caller's edge order; the node output needs no permutation. With an `te3nn.kernels.Graph` (its own edge tensors
   passed to the call) the sorted graph is built once and cached on the Graph object, keyed by backend, device, a
   builder token (shared when the library's graph builder is a static method, else per library instance) and the
   version counters of the edge tensors (an in-place change of the indices rebuilds it).
4. **Verification.** On first use per (device, dtype), before any result is returned, a float64 build of the library
   is compared with the T-e3nn folded kernels in float64 **on the CPU** on a small unsorted probe graph (repeated edge,
   isolated node): the output and the derivatives of order 1 to `MAX_ORDER` w.r.t. ``x``, ``edge_attr`` and ``weight``,
   max-norm relative error `FP64_TOLERANCE` (1e-12). A float32 build is checked the same way, to the same order,
   with `LOW_PRECISION_NORMWISE_RTOL` against the same float64 reference; its verified order is its own. A wrong
   output or first derivative refuses the backend (`ExternalBackendMismatch`); a failing higher order lowers the
   verified order.
5. **Derivatives** use the library's own autograd. Each call wraps its inputs in an order guard that counts the
   differentiation passes reaching the library and refuses (``RuntimeError``) an order above the verified one instead
   of returning unverified values. The count is exact for chained ``torch.autograd.grad`` passes (it uses the autograd
   graph-task id when torch provides it); it is a lower bound otherwise.

**Backends and their limits.**

=========  ===============================  ===============  ==========================================================
backend    library (verified version)       devices          derivatives (library claim; verified at first use)
=========  ===============================  ===============  ==========================================================
``luna``   ``LunaEquivariance`` 0.2.0       NVIDIA sm_80+    1 to 3 (paper, README); higher orders refused
``oeq``    ``openequivariance`` 0.7.0       NVIDIA sm_80+,   1 to 3 (survey); higher orders refused
                                            ROCm (untested)
=========  ===============================  ===============  ==========================================================

Not supported, with an explicit error and no silent fallback: CPU tensors, NVIDIA devices below compute capability
8.0, Luna on ROCm, dtypes other than float32/float64, tracing (``torch.export``, ``torch.jit.trace``,
``torch.compile(fullgraph=True)``; a plain ``torch.compile`` runs the library call eagerly in a graph break),
problems that are not ``(l, p, t)`` `te3nn.o3.TensorProduct` problems (the decoupled O(3)xO(3) irreps cannot be
erased), shared or internal weights. A graph without edges returns the exact zeros of the
folded kernels (``last_impl == "folded"``, with ``fallback_reason``).

**Installation never replaces T-e3nn.** T-e3nn ships under the dedicated ``te3nn`` distribution and import namespace
(``te3nn==2.0.0``), so installing upstream ``e3nn``, ``LunaEquivariance``, or ``openequivariance`` never shadows or
replaces ``te3nn``. In offline or isolated environments, install optional libraries with ``--no-deps``::

    pip install --no-deps LunaEquivariance==0.2.0       # JIT-compiles CUDA on first use (ninja, nvcc, CUDA toolkit)
    pip install --no-deps openequivariance==0.7.0      # sdist: builds or JIT-compiles its extension (CUDA toolkit)
    python -c "import te3nn; assert te3nn.__version__ == '2.0.0', te3nn.__version__"

Luna compiles kernels on first use; build (and verify) them from one thread: SevenNet observed crashes when Luna
kernels were compiled from several threads at once. The library objects are built and verified under a process lock.

Neither library is imported when ``te3nn`` is imported: the ``"luna"`` and ``"oeq"`` entries of the backend registry
only look up the installed distributions until a backend is requested.
"""
import collections
import contextlib
import importlib
import json
import logging
import sys
import threading
import warnings
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

import torch

from ... import ops
from ...graph import tensor_version
from ...ir import TPProblemIR, erase_labels, lower_tensor_product

__all__ = [
    "EXTERNAL_BACKENDS",
    "MAX_ORDER",
    "MIN_CAPABILITY",
    "FP64_TOLERANCE",
    "LOW_PRECISION_NORMWISE_RTOL",
    "LIBRARY_NORMALIZATION",
    "PATH_WEIGHT_RTOL",
    "PROBE_GRAPH",
    "ExternalBackendError",
    "ExternalBackendUnavailable",
    "ExternalBackendUnsupportedGraph",
    "ExternalBackendMismatch",
    "GraphView",
    "ExternalRunner",
    "library_module",
    "distribution_version",
    "library_version",
    "is_installed",
    "unavailable_reason",
    "import_checked",
    "require_te3nn",
    "check_device",
    "library_instructions",
    "check_path_weights",
    "edge_order",
    "transpose_permutation",
    "derivative_probe",
    "probe_problem",
    "verify",
    "clear_cache",
]

logger = logging.getLogger(__name__)

EXTERNAL_BACKENDS = ("luna", "oeq")
# Highest derivative order the libraries claim and the first-use probe checks.
MAX_ORDER = 3
MIN_CAPABILITY = (8, 0)
# float64 builds: max-norm relative error (max |candidate - reference| / max |reference|) of every compared tensor, the
# repository's float64 agreement (tests/kernels, backend="fastest"). The benchmark adapters pass their protocol's
# (looser, elementwise) gate explicitly.
FP64_TOLERANCE = {"normwise_rtol": 1e-12}
# float32 builds: the same probe and orders, max-norm relative error against the float64 reference.
LOW_PRECISION_NORMWISE_RTOL = 1e-4
LIBRARY_NORMALIZATION = {"irrep_normalization": "none", "path_normalization": "none"}
PATH_WEIGHT_RTOL = 1e-15
# Probe graph: node 6 is isolated, the last edge repeats the first, edges are unsorted.
PROBE_GRAPH = {"num_nodes": 7, "num_edges": 20, "seed": 20261112}
_VARIABLES = ("x", "edge_attr", "weight")
_LOCK = threading.RLock()


class ExternalBackendError(RuntimeError):
    """Base class of external-backend failures."""


class ExternalBackendUnavailable(ExternalBackendError):
    """The library is missing or cannot run here (device, dtype, problem); nothing falls back silently."""


class ExternalBackendUnsupportedGraph(ExternalBackendUnavailable):
    """The external backend cannot run this graph's topology."""


class ExternalBackendMismatch(ExternalBackendError):
    """The library disagrees with the T-e3nn reference and is refused. ``details``: the evidence (JSON-ready)."""

    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details


# --- libraries -------------------------------------------------------------------------------------------------------


def library_module(name: str):
    """The backend module ``te3nn.kernels.backends.external.<name>`` (``"luna"`` or ``"oeq"``)."""
    if name not in EXTERNAL_BACKENDS:
        raise ValueError(f"unknown external backend {name!r}; known: {EXTERNAL_BACKENDS}")
    return importlib.import_module("." + name, __name__)


def distribution_version(name: str) -> Optional[str]:
    """Installed version of distribution ``name`` without importing it (``None`` if absent)."""
    try:
        from importlib import metadata
    except ImportError:  # pragma: no cover - Python 3.7
        try:
            import importlib_metadata as metadata
        except ImportError:
            return None
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
    except Exception:  # pragma: no cover - broken metadata
        return None


def library_version(name: str) -> Optional[str]:
    """Version of the ``name`` library: ``__version__`` of an already imported module, else the distribution's."""
    module = library_module(name)
    loaded = sys.modules.get(module.MODULE)
    if loaded is not None and getattr(loaded, "__version__", None) is not None:
        return str(loaded.__version__)
    return distribution_version(module.DISTRIBUTION)


def is_installed(name: str) -> bool:
    """The library of backend ``name`` is installed (or already imported); nothing is imported."""
    module = library_module(name)
    return sys.modules.get(module.MODULE) is not None or distribution_version(module.DISTRIBUTION) is not None


def unavailable_reason(name: str) -> str:
    """Why backend ``name`` is unavailable (installation advice), ``""`` if its library is installed."""
    if is_installed(name):
        return ""
    module = library_module(name)
    return (
        f"{module.DISTRIBUTION} is not installed. Install it with `pip install {module.DISTRIBUTION}=="
        f"{module.SUPPORTED_VERSIONS[-1]}` (or with `--no-deps` in offline/isolated environments); "
        "see te3nn.kernels.backends.external"
    )


def require_te3nn() -> Dict[str, str]:
    """Assert that ``te3nn`` is importable and intact; return its version and file."""
    try:
        import te3nn
    except ImportError as error:  # pragma: no cover - this module lives in te3nn
        raise ExternalBackendUnavailable(f"te3nn is not importable: {error}") from error
    version = str(getattr(te3nn, "__version__", ""))
    location = str(Path(getattr(te3nn, "__file__", "") or ".").resolve())
    if not version or not hasattr(te3nn, "o3"):
        raise ExternalBackendUnavailable(
            f"te3nn {version!r} at {location} is not a valid T-e3nn installation (missing __version__ or te3nn.o3); "
            "see te3nn.kernels.backends.external."
        )
    return {"version": version, "file": location}


_WARNED = set()


def import_checked(name: str, strict: bool = False):
    """Import the library of backend ``name``; raise `ExternalBackendUnavailable` with installation advice.

    A version other than the verified ones raises with ``strict`` (benchmarks), else warns once: every build is checked
    numerically at first use anyway.
    """
    module = library_module(name)
    version = library_version(name)
    if version is None:
        raise ExternalBackendUnavailable(unavailable_reason(name))
    if version not in module.SUPPORTED_VERSIONS:
        message = f"{module.DISTRIBUTION} {version} is installed; T-e3nn verified its API against {module.SUPPORTED_VERSIONS}"
        if strict:
            raise ExternalBackendUnavailable(message + " only")
        if (name, version) not in _WARNED:
            _WARNED.add((name, version))
            warnings.warn(message + "; it is checked numerically before first use", RuntimeWarning, stacklevel=3)
    try:
        library = importlib.import_module(module.MODULE)
    except Exception as error:  # Luna imports torch extension helpers and e3nn, OEq (JIT-)builds its extension
        raise ExternalBackendUnavailable(f"{module.DISTRIBUTION} {version} failed to import: {error!r}") from error
    require_te3nn()  # the library imported e3nn too: it must still be T-e3nn
    return library


def _capability(index: int) -> Optional[Tuple[int, int]]:
    try:
        major, minor = torch.cuda.get_device_capability(index)
        return int(major), int(minor)
    except (RuntimeError, AssertionError, ValueError, TypeError, IndexError):
        return None


def check_device(device, name: str) -> None:
    """Raise `ExternalBackendUnavailable` unless backend ``name`` runs on ``device`` (no fallback is ever applied)."""
    module = library_module(name)
    device = device if isinstance(device, torch.device) else torch.device(device)
    alternatives = "use backend='folded' (any device) or 'triton' instead"
    if device.type != "cuda":
        raise ExternalBackendUnavailable(
            f"the {name} backend ({module.DISTRIBUTION}) runs on CUDA devices only, got {device.type} tensors; {alternatives}"
        )
    if not torch.cuda.is_available():
        raise ExternalBackendUnavailable(f"the {name} backend needs CUDA, which is not available on this machine")
    if getattr(torch.version, "hip", None) is not None:
        if not module.SUPPORTS_ROCM:
            raise ExternalBackendUnavailable(
                f"the {name} backend ({module.DISTRIBUTION}) runs on NVIDIA GPUs only, this is a ROCm device; {alternatives}"
            )
        return
    index = device.index if device.index is not None else torch.cuda.current_device()
    capability = _capability(index)
    if capability is None or capability < MIN_CAPABILITY:
        found = "unknown" if capability is None else "{}.{} (sm_{}{})".format(*capability, *capability)
        raise ExternalBackendUnavailable(
            f"the {name} backend ({module.DISTRIBUTION}) needs an NVIDIA GPU with compute capability >= "
            f"{MIN_CAPABILITY[0]}.{MIN_CAPABILITY[1]} (sm_80, Ampere or newer); CUDA device {index} has {found}; "
            f"{alternatives}"
        )


def _inference_mode(enabled: bool):
    mode = getattr(torch, "inference_mode", None)
    return contextlib.nullcontext() if mode is None else mode(enabled)


@contextlib.contextmanager
def _on_device(device):
    """Make ``device`` current while a library object is built (OEq allocates its workspace on the current device)."""
    if device.type == "cuda" and torch.cuda.is_available():
        with torch.cuda.device(device):
            yield
    else:
        yield


# --- problem translation -------------------------------------------------------------------------------------------


def library_instructions(erased):
    """e3nn-style 6-tuples whose ``"none"``-normalized path weight ``sqrt(1 * c * c)`` is the erased weight ``c``."""
    instructions = []
    for i_in1, i_in2, i_out, mode, has_weight, path_weight in erased.instructions:
        if not path_weight >= 0.0:
            raise ExternalBackendUnavailable(f"path weight {path_weight!r} cannot be expressed through e3nn normalization")
        instructions.append((i_in1, i_in2, i_out, mode, has_weight, path_weight * path_weight))
    return instructions


def check_path_weights(name: str, erased, normalized) -> float:
    """The library's normalized path weights must equal the erased (T-e3nn) ones; return the largest relative error."""
    expected = [ins[5] for ins in erased.instructions]
    normalized = [float(value) for value in normalized]
    if len(normalized) != len(expected):
        raise ExternalBackendMismatch(f"{name}: {len(normalized)} normalized paths, T-e3nn has {len(expected)}")
    worst = 0.0
    for actual, wanted in zip(normalized, expected):
        error = abs(actual - wanted) / wanted if wanted else abs(actual)
        worst = max(worst, error)
    if worst > PATH_WEIGHT_RTOL:
        raise ExternalBackendMismatch(f"{name}: normalized path weights differ from erase_labels by {worst:.3e} relative")
    return worst


def edge_order(edge_src, edge_dst, num_nodes: int, by_source: bool = False):
    """Stable permutation sorting edges by ``dst`` (and ``src`` if ``by_source``), ``None`` if already sorted."""
    key = edge_dst * num_nodes + edge_src if by_source else edge_dst
    if key.numel() < 2 or bool((key[1:] >= key[:-1]).all()):
        return None
    return torch.sort(key, stable=True).indices


def transpose_permutation(rows, cols, num_nodes: int, *, require_symmetric: bool = False):
    """For edges in row-major ``(rows, cols)`` order: the stable ``(cols, rows)`` sort, OpenEquivariance's
    ``sender_perm`` (``core.ConvolutionBase.CoordGraph.transpose_perm`` in openequivariance 0.7.0)."""
    transposed, order = torch.sort(cols * num_nodes + rows, stable=True)
    if require_symmetric and not torch.equal(transposed, rows * num_nodes + cols):
        raise ExternalBackendUnsupportedGraph("OpenEquivariance requires reciprocal edge multiplicities in deterministic mode")
    return order


class GraphView(NamedTuple):
    """A graph prepared for one library: the edge permutation (``None``: already sorted), the library's graph data and
    a JSON-ready description."""

    order: Optional[torch.Tensor]
    data: Any
    info: Dict[str, Any]


# --- verification ----------------------------------------------------------------------------------------------------


def _probe_levels(apply, inputs, cotangents, order: int):
    """``(levels, error)``: ``levels[k]`` lists ``(label, value)`` of derivative level ``k`` (0: the output); the
    computation stops at the first exception, returned as ``error``."""
    levels = []
    try:
        variables = tuple(t.detach().clone().requires_grad_(True) for t in inputs)
        output = apply(*variables)
        levels.append([("output", output.detach())])
        scalar = (output * cotangents[0]).sum()
        for level in range(1, order + 1):
            grads = torch.autograd.grad(scalar, variables, create_graph=level < order, allow_unused=True)
            grads = [torch.zeros_like(v) if g is None else g for g, v in zip(grads, variables)]
            levels.append([(f"d{level}/{name}", g.detach()) for name, g in zip(_VARIABLES, grads)])
            if level < order:
                scalar = sum((g * c).sum() for g, c in zip(grads, cotangents[level]))
    except Exception as error:  # noqa: B902 - any failure of the candidate is evidence
        return levels, error
    return levels, None


def derivative_probe(apply, inputs, cotangents, order: int):
    """Output and the derivatives of chained linear functionals up to ``order`` w.r.t. ``(x, edge_attr, weight)``.

    ``cotangents[0]`` pairs with the output, ``cotangents[k]`` (three tensors) with the ``k``-th derivatives.
    Derivatives that the candidate does not produce count as zeros, so they show up as mismatches.
    """
    levels, error = _probe_levels(apply, inputs, cotangents, order)
    if error is not None:
        raise error
    return [value for level in levels for value in level]


def probe_problem(dims, dim_out: int, order: int, spec=None):
    """``(src, dst, num_nodes, inputs, cotangents)`` of the probe graph ``spec`` (`PROBE_GRAPH`), float64 on the CPU."""
    spec = PROBE_GRAPH if spec is None else spec
    num_nodes, num_edges = spec["num_nodes"], spec["num_edges"]
    generator = torch.Generator(device="cpu").manual_seed(spec["seed"])
    src = torch.randint(0, num_nodes - 1, (num_edges,), generator=generator)
    dst = torch.randint(0, num_nodes - 1, (num_edges,), generator=generator)
    src, dst = torch.cat([src, src[:1]]), torch.cat([dst, dst[:1]])
    if spec.get("symmetric", False):
        src, dst = torch.cat((src, dst)), torch.cat((dst, src))

    def randn(*shape):
        return torch.randn(shape, dtype=torch.float64, generator=generator)

    inputs = (randn(num_nodes, dims[0]), randn(src.shape[0], dims[1]), randn(src.shape[0], dims[2]))
    cotangents = [randn(num_nodes, dim_out)]
    cotangents += [[randn(*t.shape) for t in inputs] for _ in range(1, order)]
    return src, dst, num_nodes, inputs, cotangents


def _row(label, wanted, actual, tolerance, dtype):
    row = {"tensor": label, "shape": list(wanted.shape)}
    if actual.shape != wanted.shape or actual.dtype != dtype:
        row.update(passed=False, error=f"shape/dtype {list(actual.shape)}/{actual.dtype}")
        return row
    actual = actual.to(torch.float64)
    difference = (actual - wanted).abs()
    scale = float(wanted.abs().max()) if wanted.numel() else 0.0
    largest = float(difference.max()) if difference.numel() else 0.0
    finite = bool(torch.isfinite(actual).all())
    if "normwise_rtol" in tolerance:
        within = largest <= tolerance["normwise_rtol"] * scale if scale > 0 else largest == 0.0
    else:
        within = bool((difference <= tolerance["atol"] + tolerance["rtol"] * wanted.abs()).all())
    row.update(
        passed=finite and within,
        max_abs_error=largest if finite else None,
        max_rel_error=(largest / scale if scale > 0 else largest) if finite else None,
    )
    return row


def verify(
    reference,
    bind,
    device,
    order: int,
    dims,
    dim_out: int,
    name: str = "external",
    require: Optional[int] = None,
    spec=None,
    tolerance=None,
    dtype=torch.float64,
):
    """Compare ``bind(src, dst, num_nodes)[0]`` on ``device`` with ``reference(src, dst, num_nodes)`` on the CPU.

    Both callables return ``apply(x, edge_attr, weight)`` bound to the probe graph (`probe_problem`); the reference runs
    in float64 on the CPU, the candidate in ``dtype`` on ``device`` and its results are compared on the CPU. Levels
    ``0..order`` (output, derivatives) are compared with ``tolerance`` (default `FP64_TOLERANCE`; a dict with
    ``normwise_rtol`` compares max-norm relative errors, one with ``rtol``/``atol`` elementwise). ``require`` (default
    ``order``) is the level that must pass: below it `ExternalBackendMismatch` is raised (with the rows as
    ``details``); above it a failure only lowers the record's ``verified_order``.
    """
    require = order if require is None else require
    tolerance = dict(FP64_TOLERANCE if tolerance is None else tolerance)
    spec = PROBE_GRAPH if spec is None else spec
    if name == "oeq":
        # OEq's deterministic backward reads endpoints by swapping the original adjacency indices.
        spec = dict(spec, symmetric=True)
    src, dst, num_nodes, inputs, cotangents = probe_problem(dims, dim_out, order, spec)
    expected, error = _probe_levels(reference(src, dst, num_nodes), inputs, cotangents, order)
    if error is not None:
        raise error  # the reference itself failed: a T-e3nn bug, not a library mismatch
    on_device = tuple(t.to(device=device, dtype=dtype) for t in inputs)
    device_cotangents = [cotangents[0].to(device=device, dtype=dtype)]
    device_cotangents += [[t.to(device=device, dtype=dtype) for t in level] for level in cotangents[1:]]
    probe = str(dtype).replace("torch.", "")
    try:
        apply = bind(src.to(device), dst.to(device), num_nodes)[0]
    except Exception as error:  # noqa: B902
        raise ExternalBackendMismatch(f"{name} failed the {probe} probe (order {order}): {error!r}") from error
    candidate, error = _probe_levels(apply, on_device, device_cotangents, order)
    candidate = [[(label, value.cpu()) for label, value in level] for level in candidate]
    del on_device, device_cotangents
    rows, failures, verified = [], [], -1
    for level, (wanted_level, actual_level) in enumerate(zip(expected, candidate)):
        level_rows = [
            _row(label, wanted, actual, tolerance, dtype) for (label, wanted), (_, actual) in zip(wanted_level, actual_level)
        ]
        rows += level_rows
        failed = [row for row in level_rows if not row["passed"]]
        failures += failed
        if not failed and verified == level - 1:
            verified = level
    if verified < require:
        if error is not None and verified == len(candidate) - 1:  # every computed level passed, the next one raised
            raise ExternalBackendMismatch(
                f"{name} failed the {probe} probe (order {order}): {error!r}", details=rows
            ) from error
        raise ExternalBackendMismatch(
            f"{name} disagrees with the T-e3nn float64 reference: {json.dumps(failures)}", details=rows
        )
    record = {
        "status": "PASS",
        "order": order,
        "verified_order": verified,
        "dtype": str(dtype),
        "device": str(device),
        "reference_device": "cpu",
        "tolerance": tolerance,
        "graph": {"num_nodes": num_nodes, "num_edges": int(src.shape[0]), "seed": spec["seed"]},
        "tensors": rows,
    }
    if spec.get("symmetric", False):
        record["graph"]["symmetric"] = True
    if error is not None:
        record["error"] = repr(error)[:2000]
    return record


# --- derivative-order guard ------------------------------------------------------------------------------------------


class _GuardState:
    """Per-call state of the order guard: the backend name and the highest verified derivative order."""

    __slots__ = ("name", "limit")

    def __init__(self, name: str, limit: int):
        self.name = name
        self.limit = limit


_PASS_LEVELS: "collections.OrderedDict[Tuple[int, int], int]" = collections.OrderedDict()
_PASS_LEVELS_MAX = 4096


def _pass_level(state: _GuardState, level: int) -> int:
    """The derivative order of the running autograd pass: ``level``, raised to the highest level a guard of the same
    call saw in this pass (graph tasks run the guards nearest to the differentiated quantity first)."""
    task_id = getattr(torch._C, "_current_graph_task_id", None)
    task = task_id() if task_id is not None else -1
    if task < 0:
        return level
    key = (task, id(state))
    seen = _PASS_LEVELS.get(key, 0)
    if level > seen:
        _PASS_LEVELS[key] = level
        while len(_PASS_LEVELS) > _PASS_LEVELS_MAX:
            _PASS_LEVELS.popitem(last=False)
        return level
    return seen


class _OrderGuard(torch.autograd.Function):
    """Identity on the inputs of a library call; its backward runs once per differentiation pass through the library
    and refuses passes above the verified order (and marks the gradients it returns as one order higher)."""

    @staticmethod
    def forward(ctx, state, level, *tensors):
        ctx.state, ctx.level = state, level
        return tuple(t.view_as(t) for t in tensors)

    @staticmethod
    def backward(ctx, *grads):
        state = ctx.state
        level = _pass_level(state, ctx.level)
        if level > state.limit:
            raise RuntimeError(
                f"the {state.name} backend refuses a derivative of order {level}: its library was verified up to order "
                f"{state.limit} on this device (higher orders are not computed rather than returned unverified); use "
                "backend='folded' or 'triton' (any order)"
            )
        if torch.is_grad_enabled():  # create_graph=True: the gradients may be differentiated again
            grads = _guard(state, level + 1, grads)
        return (None, None) + tuple(grads)


def _guard(state: _GuardState, level: int, tensors):
    """``tensors`` with those that require grad passed through one `_OrderGuard` of ``level`` (others unchanged, so
    the library never computes gradients nobody asked for)."""
    present = [i for i, t in enumerate(tensors) if t is not None and t.requires_grad]
    if not present:
        return tuple(tensors)
    out = _OrderGuard.apply(state, level, *[tensors[i] for i in present])
    if isinstance(out, torch.Tensor):
        out = (out,)
    result = list(tensors)
    for i, t in zip(present, out):
        result[i] = t
    return tuple(result)


# --- graph views cached on te3nn.kernels.Graph ---------------------------------------------------------------------------

_VIEW_ATTRIBUTE = "_te3nn_external_views"
_TOKENS = [0]


def new_token(prefix: str) -> str:
    """A process-unique token (never an ``id()``, which is reused after garbage collection)."""
    with _LOCK:
        _TOKENS[0] += 1
        return f"{prefix}-{_TOKENS[0]}"


def _graph_view(conv, graph, edge_src, edge_dst, num_nodes: int) -> GraphView:
    """``conv.view(...)``, cached on ``graph`` when it describes exactly these edge tensors (else built per call)."""
    if graph is None or graph.edge_src is not edge_src or graph.edge_dst is not edge_dst or graph.num_nodes != num_nodes:
        return conv.view(edge_src, edge_dst, num_nodes)
    attributes = getattr(graph, "__dict__", None)
    if attributes is None:  # a Graph without instance attributes: nothing to cache on
        return conv.view(edge_src, edge_dst, num_nodes)
    cache = attributes.get(_VIEW_ATTRIBUTE)
    if cache is None:
        cache = attributes[_VIEW_ATTRIBUTE] = {}
    key = (conv.name, conv.graph_token, str(edge_src.device))
    # `Graph.revision` counts the in-place changes of the edge tensors (version counters; a compared copy for inference
    # tensors, which have none); a graph-like object without it is keyed on the version counters directly
    revision = getattr(graph, "revision", None)
    if revision is None:
        revision = (tensor_version(edge_src), tensor_version(edge_dst))
        if -1 in revision:  # no counter to key on: build per call
            return conv.view(edge_src, edge_dst, num_nodes)
    entry = cache.get(key)
    if entry is None or entry[0] != revision:
        entry = (revision, conv.view(edge_src, edge_dst, num_nodes))
        cache[key] = entry
    return entry[1]


# --- the runner ------------------------------------------------------------------------------------------------------


def _is_tracing(*tensors) -> bool:
    from ...dispatch import is_tracing  # lazy: dispatch imports this package lazily

    return is_tracing(*tensors)


def _dynamo_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    return bool(compiler is not None and getattr(compiler, "is_compiling", lambda: False)())


def _eager_call(runner, *args, **kwargs):
    return runner._run(*args, **kwargs)


# Under torch.compile the library call is a graph break: dynamo runs it eagerly, on real tensors, between two graphs.
_compiler = getattr(torch, "compiler", None)
_graph_break_call = _compiler.disable(_eager_call) if _compiler is not None and hasattr(_compiler, "disable") else None


class _Instance(NamedTuple):
    library: Any
    conv: Any
    record: Dict[str, Any]
    max_order: int


# (backend, unsigned problem key, device, dtype) -> verified _Instance, shared by every runner of the problem
_INSTANCES: Dict[Tuple[str, str, str, torch.dtype], _Instance] = {}


def _forget(key: str) -> None:
    """Eviction hook of the problem registry (`te3nn.kernels.ops.add_eviction_hook`): drop the library builds of a
    problem without a live runner (they are built and verified again by the next runner of that problem)."""
    with _LOCK:
        for known in [k for k in _INSTANCES if k[1] == key]:
            _INSTANCES.pop(known, None)


ops.add_eviction_hook(_forget)


def clear_cache() -> None:
    """Forget every verified library build (tests; the next call builds and verifies again)."""
    with _LOCK:
        _INSTANCES.clear()
        _PASS_LEVELS.clear()


class ExternalRunner:
    r"""The ``"luna"`` / ``"oeq"`` backend of `te3nn.o3.TensorProductConv` (see the module documentation).

    ``ir`` is the lowered problem including ``edge_scale`` (as for the folded backend). The library is imported at
    construction (an explicit, early error when it is missing); its builds are created and verified on first use per
    (device, dtype). ``verification`` maps ``(device, dtype)`` to the JSON-ready evidence, ``max_order`` is the verified
    derivative order of the last call's build. ``last_impl`` is the backend name (``"folded"`` for a graph without
    edges, with ``fallback_reason``).
    """

    def __init__(self, name: str, ir: TPProblemIR, chunk_size: Optional[int] = None, library=None):
        from ...dispatch import check_chunk_size  # lazy: dispatch imports this package lazily

        self.name = name
        self._module = library_module(name)
        self.ir = ir
        self.chunk_size = check_chunk_size(chunk_size)
        self._prepare()
        self._library = library if library is not None else import_checked(name)

    def _prepare(self) -> None:
        ir = self.ir
        self.sign = -1.0 if ir.scale < 0 else 1.0
        self._unsigned = ir.with_scale(-1.0) if ir.scale < 0 else ir
        try:
            self.erased = erase_labels(self._unsigned)
        except ValueError as error:
            raise NotImplementedError(
                f"the {self.name} backend runs (l, p, t) problems of te3nn.o3.TensorProduct only: {error}"
            ) from error
        self.problem = ops.register_problem(ir)  # the folded reference (and graphs without edges)
        if self._unsigned is not ir:  # the key of the library builds (`_INSTANCES`): dropped with this owner
            ops.register_problem(self._unsigned)
        self.last_impl: Optional[str] = None
        self.fallback_reason: Optional[str] = None
        self.max_order: Optional[int] = None
        self.verification: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._instances: Dict[Tuple[str, torch.dtype], _Instance] = {}
        self._checked = set()

    @classmethod
    def from_tensor_product(cls, name: str, tp, edge_scale: float = 1.0, chunk_size: Optional[int] = None):
        if tp.shared_weights or tp.internal_weights:
            raise NotImplementedError(f"the {name} backend needs shared_weights=False and internal_weights=False")
        return cls(name, lower_tensor_product(tp).with_scale(edge_scale), chunk_size)

    # --- builds -----------------------------------------------------------------------------------------------------

    def _reference(self, src, dst, num_nodes):
        problem = self.problem
        return lambda x, y, w: ops.sform_a(x, y, w, src, dst, num_nodes, problem, 0)

    def _signed(self, conv):
        sign = self.sign

        def bind(src, dst, num_nodes):
            apply, info = conv.bind(src, dst, num_nodes)
            return (apply if sign > 0 else (lambda x, y, w: -apply(x, y, w))), info

        return bind

    def _new_conv(self, device: torch.device, dtype: torch.dtype):
        try:
            return self._module.Conv(self._library, self.erased, dtype, device)
        except ExternalBackendError:
            raise
        except Exception as error:  # noqa: B902 - an API the wrapper does not know
            raise ExternalBackendUnavailable(f"{self.name} cannot build this problem in {dtype}: {error!r}") from error

    def _build(self, device: torch.device, dtype: torch.dtype) -> _Instance:
        library = self._library
        dims = (self.ir.dim_in1, self.ir.dim_in2, self.ir.weight_numel)
        key = (self.name, self._unsigned.key, str(device), torch.float64)
        reference = _INSTANCES.get(key)
        if reference is None or reference.library is not library:
            with _on_device(device):
                conv = self._new_conv(device, torch.float64)
                record = verify(
                    self._reference, self._signed(conv), device, MAX_ORDER, dims, self.ir.dim_out, name=self.name, require=1
                )
            record["path_weight_max_rel_error"] = conv.path_weight_error
            reference = _Instance(library, conv, record, record["verified_order"])
            _INSTANCES[key] = reference
            if reference.max_order < MAX_ORDER:
                logger.warning(
                    "te3nn %s backend: derivatives verified up to order %d only (%s); higher orders are refused",
                    self.name,
                    reference.max_order,
                    record.get("error", "mismatch"),
                )
        if dtype == torch.float64:
            return reference
        key = (self.name, self._unsigned.key, str(device), dtype)
        instance = _INSTANCES.get(key)
        if instance is None or instance.library is not library:
            with _on_device(device):
                conv = self._new_conv(device, dtype)
                tolerance = {"normwise_rtol": LOW_PRECISION_NORMWISE_RTOL}
                record = verify(
                    self._reference,
                    self._signed(conv),
                    device,
                    MAX_ORDER,
                    dims,
                    self.ir.dim_out,
                    name=self.name,
                    require=1,
                    tolerance=tolerance,
                    dtype=dtype,
                )
            record["path_weight_max_rel_error"] = conv.path_weight_error
            record["float64_verification"] = {"verified_order": reference.max_order}
            # the orders verified for this build itself, never more than the float64 build's
            instance = _Instance(library, conv, record, min(record["verified_order"], reference.max_order))
            _INSTANCES[key] = instance
        return instance

    def _instance(self, device: torch.device, dtype: torch.dtype) -> _Instance:
        key = (str(device), dtype)
        instance = self._instances.get(key)
        if instance is None:
            if self._library is None:  # unpickled: import now
                self._library = import_checked(self.name)
            # the probe differentiates, whatever the caller's mode (no_grad, inference_mode)
            with _LOCK, _inference_mode(False), torch.enable_grad():
                instance = self._build(device, dtype)
            self._instances[key] = instance
            self.verification[key[0], str(dtype)] = instance.record
        return instance

    # --- calls ------------------------------------------------------------------------------------------------------

    def __call__(self, tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes: int, graph=None):
        if _graph_break_call is not None and _dynamo_compiling():
            return _graph_break_call(self, tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph=graph)
        return self._run(tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes, graph=graph)

    def _run(self, tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes: int, graph=None):
        name = self.name
        if weight is None:
            raise ValueError(f"the {name} backend needs per-edge weights of shape [num_edges, weight_numel]")
        if _is_tracing(x, edge_attr, weight, edge_src):
            raise NotImplementedError(
                f"the {name} backend runs eagerly only: it cannot be traced (torch.export, torch.jit.trace, "
                "torch.compile(fullgraph=True); plain torch.compile runs it eagerly in a graph break); use "
                "backend='triton' or 'folded' for traced programs"
            )
        dtype = x.dtype
        key = (str(x.device), dtype)
        if key not in self._checked:  # once per device and dtype (the device does not change its capability)
            check_device(x.device, name)
            if dtype not in (torch.float32, torch.float64):
                raise TypeError(f"the {name} backend supports float32 and float64 inputs, got {dtype}")
            self._checked.add(key)
        num_edges = edge_attr.shape[0]
        for label, t in (("edge_attr", edge_attr), ("weight", weight), ("edge_src", edge_src), ("edge_dst", edge_dst)):
            if t.device != x.device:
                raise ValueError(f"the {name} backend needs every input on {x.device}, {label} is on {t.device}")
        if edge_attr.dtype != dtype or weight.dtype != dtype:
            raise TypeError(
                f"the {name} backend needs x, edge_attr and weight of one dtype ({edge_attr.dtype}, {weight.dtype})"
            )
        if weight.dim() != 2 or tuple(weight.shape) != (num_edges, self.ir.weight_numel):
            raise ValueError(f"weight must have shape [{num_edges}, {self.ir.weight_numel}], got {tuple(weight.shape)}")
        if num_edges == 0 or num_nodes == 0:
            self.last_impl = "folded"
            self.fallback_reason = "a graph without edges (or nodes): the folded kernels return the exact zeros"
            return ops.sform_a(x, edge_attr, weight, edge_src, edge_dst, num_nodes, self.problem, 0)
        instance = self._instances.get(key)
        if instance is None:
            instance = self._instance(x.device, dtype)
        self.max_order = instance.max_order
        view = _graph_view(instance.conv, graph, edge_src, edge_dst, num_nodes)
        inputs = (x, edge_attr, weight)
        if torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
            inputs = _guard(_GuardState(name, instance.max_order), 1, inputs)
        out = instance.conv.run(view, *inputs)
        if self.sign < 0:
            out = -out
        self.last_impl = name
        self.fallback_reason = ""
        return out

    # pickling: the problem only; the library is imported and the builds are verified again on first use
    def __getstate__(self):
        return {"name": self.name, "ir": self.ir, "chunk_size": self.chunk_size}

    def __setstate__(self, state):
        self.name = state["name"]
        self._module = library_module(self.name)
        self.ir = state["ir"]
        self.chunk_size = state["chunk_size"]
        self._prepare()
        self._library = None

    def __repr__(self):
        return f"ExternalRunner({self.name!r}, problem={self.ir.key[:12]}, max_order={self.max_order!r})"
