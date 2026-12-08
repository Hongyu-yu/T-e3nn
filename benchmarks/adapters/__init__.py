r"""Label-erasure adapters that run T-e3nn convolutions on external libraries (benchmark-only, not part of e3nn).

The ``conv-uvu-soc`` benchmark family compares T-e3nn's convolution backends with LunaEquivariance (`luna`) and
OpenEquivariance (`oeq`). The library calls themselves (constructor arguments, ``c * c`` path weights under ``"none"``
normalization and their check, destination / ``(destination, source)`` edge sorting, OEq's ``sender_perm`` and weight
reordering) are those of the runtime backends ``backend="luna"`` / ``backend="oeq"`` of ``o3.TensorProductConv``,
`e3nn.kernels.backends.external`, which this package reuses (the API facts and what is verified are documented there).
On top of them this package adds the benchmark protocol:

1. asserts that T-e3nn (``te3nn`` in v1.0.0+, or legacy pre-rename ``e3nn`` whose ``__version__`` ends with ``+spin``)
   is importable and intact; the library versions are pinned (`luna.SUPPORTED_VERSIONS`, `oeq.SUPPORTED_VERSIONS`);
2. builds the T-e3nn front end (``o3.TensorProduct``, selection rules with time reversal, normalization) and erases
   its labels with `e3nn.kernels.ir.erase_labels`: ``(mul, (l, p, t)) -> (mul, (l, p))``, block order, duplicates
   and the instruction table unchanged. Erasure is exact for the numerical kernel only; paths are never regenerated
   from the erased labels;
3. passes the final, normalized path weights ``c`` to the library as e3nn-style 6-tuples with
   ``irrep_normalization="none"`` and ``path_normalization="none"``. e3nn (and both libraries, which copy its
   formula) then compute ``sqrt(alpha * path_weight)`` with ``alpha = 1``, so the adapter passes ``c * c`` and checks
   that the library's normalized path weights equal ``c`` to within 1e-15 relative;
4. sorts edges by destination (and source) when the library requires it and permutes the edge data accordingly,
   inside the differentiable call; benchmark graphs are generated pre-sorted, so this costs nothing there;
5. before it is used, compares the library (float64 build, on the target device) with the T-e3nn reference (gather,
   ``o3.TensorProduct``, ``index_add``), which runs in float64 **on the CPU**: output and first, second (and, for
   ``triple-backward``, third) derivatives on a small unsorted probe graph with a repeated edge and an isolated node,
   with the protocol's float64 tolerance (``|candidate - reference| <= 1e-10 + 1e-9 |reference|`` elementwise). The
   reference never touches the measured GPU, so no cuBLAS workspace or cached block of it can enter the measured
   process's memory; the probe's own blocks are released afterwards;
6. then checks the instance that is actually measured (the build in the measured dtype, bound to the real graph):
   one forward on the real graph, compared on the destination nodes ``[0, k)`` (at most `INSTANCE_CHECK` edges, all
   other edge inputs zero) with the float64 CPU reference. It guards the binding, the edge order and the weight
   layout: the max-norm relative error must stay within ``INSTANCE_CHECK["normwise_rtol"]``; whether every element
   is also within the protocol's dtype tolerance is recorded (the numerical acceptance remains the float64 probe and
   the matrix's ``compare-tensors``).

Any mismatch or failure raises `AdapterMismatch` (its ``details`` hold the error magnitudes) and the benchmark refuses
to run. Missing libraries, a missing CUDA device, a foreign ``e3nn`` or a source tree without
``e3nn.kernels.backends.external`` raise `AdapterUnavailable` with an explicit message; errors of the library layer are
translated into these two classes. The package imports nothing at import time (e3nn is imported inside the functions,
after the benchmark activated its frozen source tree); the benchmark driver loads it by path under a private package
name.
"""

import contextlib
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import sys
import time

__all__ = [
    "ADAPTERS",
    "CONV_ADAPTERS",
    "FP64_TOLERANCE",
    "LIBRARY_NORMALIZATION",
    "PROBE_GRAPH",
    "AdapterError",
    "AdapterUnavailable",
    "AdapterMismatch",
    "Adapter",
    "external",
    "translate_errors",
    "source_digests",
    "distribution_version",
    "require_te3nn",
    "require_device",
    "erased_problem",
    "library_instructions",
    "check_path_weights",
    "edge_order",
    "transpose_permutation",
    "reference_conv",
    "derivative_probe",
    "verify",
    "check_instance",
    "release_device_memory",
    "load",
    "create",
    "create_tp",
]

ADAPTERS = ("luna", "oeq")
CONV_ADAPTERS = ADAPTERS + ("oeq-nondet",)
# Identical to the float64 gate of benchmarks/tensor_product.py (NUMERICAL_TOLERANCES["torch.float64"]) and to
# e3nn.kernels.backends.external.FP64_TOLERANCE.
FP64_TOLERANCE = {"rtol": 1e-9, "atol": 1e-10}
# The protocol's elementwise tolerances (benchmarks/tensor_product.py NUMERICAL_TOLERANCES), recorded by the instance
# check; its pass criterion is the max-norm relative error below (a binding/layout guard, not a numerical gate).
DTYPE_TOLERANCES = {"torch.float32": {"rtol": 1.3e-6, "atol": 1e-5}, "torch.float64": dict(FP64_TOLERANCE)}
INSTANCE_CHECK = {"max_edges": 512, "seed": 20261115, "normwise_rtol": {"torch.float32": 1e-4, "torch.float64": 1e-9}}
LIBRARY_NORMALIZATION = {"irrep_normalization": "none", "path_normalization": "none"}
# Probe graph of the float64 check: node 6 is isolated, the last edge repeats the first, edges are unsorted.
PROBE_GRAPH = {"num_nodes": 7, "num_edges": 20, "seed": 20261112}


class AdapterError(RuntimeError):
    """Base class of adapter failures."""


class AdapterUnavailable(AdapterError):
    """The library, a CUDA device or T-e3nn itself is missing; the adapter cannot run here."""


class AdapterMismatch(AdapterError):
    """The library disagrees with the T-e3nn reference; the adapter refuses to run. ``details``: the evidence."""

    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details


class Adapter:
    """A verified external convolution or standalone tensor product.

    ``front_end`` describes the T-e3nn problem (irreps strings, normalized instructions, ``weight_numel``) exactly as
    the T-e3nn backends describe it; ``info`` is the JSON-ready provenance (library version, erasure, path weight
    check, float64 verification, graph binding, timings).
    """

    def __init__(self, name, apply, info, front_end):
        self.name = name
        self.last_impl = name
        self.info = info
        self.front_end = front_end
        self._apply = apply

    def __call__(self, x, edge_attr, weight):
        return self._apply(x, edge_attr, weight)

    def __repr__(self):
        return "Adapter({!r})".format(self.name)


def _preferred_roots():
    if "e3nn" in sys.modules and "te3nn" not in sys.modules:
        return ("e3nn", "te3nn")
    return ("te3nn", "e3nn")


def external(name=None):
    """`te3nn.kernels.backends.external` (or legacy `e3nn.kernels.backends.external`) of the active source tree."""
    last_error = None
    for root in _preferred_roots():
        mod_name = root + ".kernels.backends.external"
        try:
            package = importlib.import_module(mod_name)
            return package if name is None else package.library_module(name)
        except ImportError as error:
            last_error = error
    raise AdapterUnavailable(
        "this source tree has no te3nn.kernels.backends.external (or legacy e3nn.kernels.backends.external; "
        "T-e3nn v2 P3a or later is required for the adapters): {!r}".format(last_error)
    ) from last_error


@contextlib.contextmanager
def translate_errors():
    """Errors of the library layer as adapter errors (`AdapterUnavailable`, `AdapterMismatch` with its details)."""
    package = external()
    try:
        yield
    except package.ExternalBackendMismatch as error:
        raise AdapterMismatch(str(error), details=error.details) from error
    except package.ExternalBackendUnavailable as error:
        raise AdapterUnavailable(str(error)) from error


def source_digests():
    """sha256 of every Python file of this package, keyed ``adapters/<name>`` (benchmark provenance)."""
    folder = Path(__file__).resolve().parent
    return {"adapters/" + p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*.py"))}


def distribution_version(name):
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


def codegen_tp_kwargs(o3):
    """Pin the reference on trees with standalone dispatch. Earlier frozen trees only expose codegen."""
    return {"backend": "codegen"} if "backend" in inspect.signature(o3.TensorProduct.__init__).parameters else {}


def require_te3nn():
    """Assert that T-e3nn (``te3nn`` or legacy pre-rename ``e3nn`` with ``+spin``) is importable; return version/file."""
    last_error = None
    for root in _preferred_roots():
        try:
            mod = importlib.import_module(root)
        except ImportError as error:
            last_error = error
            continue
        version = str(getattr(mod, "__version__", ""))
        location = str(Path(getattr(mod, "__file__", "") or ".").resolve())
        if root == "te3nn":
            if not version or not hasattr(mod, "o3"):
                raise AdapterUnavailable(
                    "te3nn {!r} at {} is not a valid T-e3nn installation (missing __version__ or te3nn.o3).".format(
                        version, location
                    )
                )
            return {"version": version, "file": location}
        if not version.endswith("+spin"):
            if "te3nn" not in _preferred_roots() or root == _preferred_roots()[-1]:
                raise AdapterUnavailable(
                    "e3nn {!r} at {} is not legacy T-e3nn (version must end with '+spin') and te3nn is not installed.".format(
                        version, location
                    )
                )
            continue
        return {"version": version, "file": location}
    raise AdapterUnavailable("neither te3nn nor legacy T-e3nn e3nn is importable: {}".format(last_error)) from last_error


def require_device(torch, device, allow_cpu=False):
    """External kernels are CUDA-only; ``allow_cpu`` exists for CPU tests with fake libraries."""
    device = torch.device(device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise AdapterUnavailable("CUDA is not available on this machine; the external adapters need a CUDA GPU")
        return device
    if not allow_cpu:
        raise AdapterUnavailable("the external adapters run on CUDA devices only, got device {!r}".format(str(device)))
    return device


def import_te3nn(submodule=""):
    """Import ``te3nn[.submodule]`` (or legacy ``e3nn[.submodule]`` when a legacy snapshot is active)."""
    suffix = "." + submodule if submodule else ""
    last_error = None
    for root in _preferred_roots():
        try:
            return importlib.import_module(root + suffix)
        except ImportError as error:
            last_error = error
    raise AdapterUnavailable(
        "neither te3nn{} nor legacy e3nn{} is importable: {}".format(suffix, suffix, last_error)
    ) from last_error


def erased_problem(tp):
    """``(ir_key, erased)``: the kernel IR key and `te3nn.kernels.ir.erase_labels` of a T-e3nn ``o3.TensorProduct``."""
    try:
        ir_mod = import_te3nn("kernels.ir")
        erase_labels, lower_tensor_product = ir_mod.erase_labels, ir_mod.lower_tensor_product
    except AdapterUnavailable as error:
        raise AdapterUnavailable(
            "this source tree has no te3nn.kernels.ir (or legacy e3nn.kernels.ir; T-e3nn v2 P1 or later is required)"
        ) from error
    ir = lower_tensor_product(tp)
    return ir.key, erase_labels(ir)


def library_instructions(erased):
    """e3nn-style 6-tuples whose ``"none"``-normalized path weight ``sqrt(1 * c * c)`` is the erased weight ``c``."""
    with translate_errors():
        return external().library_instructions(erased)


def check_path_weights(name, erased, normalized):
    """The library's normalized path weights must equal the erased (T-e3nn) ones; return the largest relative error."""
    with translate_errors():
        return external().check_path_weights(name, erased, normalized)


def edge_order(torch, edge_src, edge_dst, num_nodes, by_source=False):
    """Stable permutation sorting edges by ``dst`` (and ``src`` if ``by_source``), ``None`` if already sorted."""
    return external().edge_order(edge_src, edge_dst, num_nodes, by_source=by_source)


def transpose_permutation(torch, rows, cols, num_nodes):
    """For edges in row-major ``(rows, cols)`` order: the stable ``(cols, rows)`` sort, OpenEquivariance's
    ``sender_perm`` (``core.ConvolutionBase.CoordGraph.transpose_perm`` in openequivariance 0.7.0)."""
    return external().transpose_permutation(rows, cols, num_nodes)


def reference_conv(tp, x, edge_attr, weight, edge_src, edge_dst, num_nodes):
    """T-e3nn reference: ``index_add(0, dst, tp(x[src], edge_attr, weight))`` (differentiable to any order)."""
    edge = tp(x.index_select(0, edge_src), edge_attr, weight)
    return edge.new_zeros((num_nodes, edge.shape[1])).index_add(0, edge_dst, edge)


def derivative_probe(torch, apply, inputs, cotangents, order):
    """Output and the derivatives of chained linear functionals up to ``order`` w.r.t. ``(x, edge_attr, weight)``.

    ``cotangents[0]`` pairs with the output, ``cotangents[k]`` (three tensors) with the ``k``-th derivatives.
    Derivatives that the candidate does not produce count as zeros, so they show up as mismatches.
    """
    return external().derivative_probe(apply, inputs, cotangents, order)


def verify(torch, reference_tp, bind, device, order, name="adapter"):
    """Compare ``bind(src, dst, num_nodes)[0]`` on ``device`` with the T-e3nn reference in float64.

    ``reference_tp`` is a float64 ``o3.TensorProduct`` on the CPU: the reference runs on the CPU and the candidate's
    results are compared there, so the reference leaves nothing in the measured device's memory. The probe graph is
    `PROBE_GRAPH` with reciprocal edges for OEq, and the tolerance `FP64_TOLERANCE`. Every level up to ``order`` must pass
    (`e3nn.kernels.backends.external.verify`).
    """

    def reference(src, dst, num_nodes):
        return lambda x, edge_attr, weight: reference_conv(reference_tp, x, edge_attr, weight, src, dst, num_nodes)

    dims = (reference_tp.irreps_in1.dim, reference_tp.irreps_in2.dim, reference_tp.weight_numel)
    with translate_errors():
        return external().verify(
            reference,
            bind,
            device,
            order,
            dims,
            reference_tp.irreps_out.dim,
            name=name,
            spec=PROBE_GRAPH,
            tolerance=FP64_TOLERANCE,
        )


def _instance_nodes(torch, edge_dst, num_nodes, max_edges):
    """``(k, edges)``: the smallest node prefix ``[0, k)`` whose incoming edges reach ``min(E, max_edges)``."""
    num_edges = int(edge_dst.shape[0])
    counts = torch.bincount(edge_dst, minlength=num_nodes).cumsum(0)
    wanted = min(num_edges, max_edges)
    k = int(torch.searchsorted(counts, torch.tensor(wanted, dtype=counts.dtype)).item()) + 1
    k = min(max(k, 1), num_nodes)
    return k, torch.nonzero(edge_dst < k).flatten()


def _scatter_rows(torch, rows, values, edges, device, dtype):
    """``[rows, values.shape[1]]`` zeros on ``device`` with ``values`` at ``edges`` (a slice when they are contiguous)."""
    tensor = torch.zeros((rows, values.shape[1]), dtype=dtype, device=device)
    count = int(edges.numel())
    if count and int(edges[-1]) - int(edges[0]) + 1 == count:
        tensor[int(edges[0]) : int(edges[0]) + count] = values.to(device)
    elif count:
        tensor[edges.to(device)] = values.to(device)
    return tensor


def check_instance(torch, reference_tp, apply, edge_src, edge_dst, num_nodes, dtype, device, name="adapter"):
    """One forward of the measured instance ``apply`` (bound to the real graph) against the float64 CPU reference.

    Inputs come from a private generator: ``x`` everywhere, ``edge_attr`` and ``weight`` on the incoming edges of the
    destination nodes ``[0, k)`` (`INSTANCE_CHECK` ``max_edges``) and zero elsewhere, so the reference only needs
    those edges. Rows ``[0, k)`` of the output are compared. Raises `AdapterMismatch` if the max-norm relative error
    exceeds ``INSTANCE_CHECK["normwise_rtol"]`` for ``dtype``; returns the evidence.
    """
    key = str(dtype)
    if key not in INSTANCE_CHECK["normwise_rtol"]:
        raise AdapterUnavailable("{}: no instance check for {}".format(name, dtype))
    src, dst = edge_src.detach().cpu(), edge_dst.detach().cpu()
    num_edges = int(dst.shape[0])
    record = {"dtype": key, "device": str(device), "reference_device": "cpu", "graph_edges": num_edges}
    if num_edges == 0 or num_nodes == 0:
        return dict(record, status="SKIPPED", reason="graph without edges")
    k, edges = _instance_nodes(torch, dst, num_nodes, INSTANCE_CHECK["max_edges"])
    generator = torch.Generator(device="cpu").manual_seed(INSTANCE_CHECK["seed"])
    dims = (reference_tp.irreps_in1.dim, reference_tp.irreps_in2.dim, reference_tp.weight_numel)
    x = torch.randn((num_nodes, dims[0]), dtype=dtype, generator=generator)
    attr = torch.randn((edges.numel(), dims[1]), dtype=dtype, generator=generator)
    weight = torch.randn((edges.numel(), dims[2]), dtype=dtype, generator=generator)
    try:
        with torch.no_grad():
            full_attr = _scatter_rows(torch, num_edges, attr, edges, device, dtype)
            full_weight = _scatter_rows(torch, num_edges, weight, edges, device, dtype)
            actual = apply(x.to(device), full_attr, full_weight)[:k].detach().cpu().double()
            del full_attr, full_weight
    except Exception as error:
        raise AdapterMismatch("{} failed the instance check on the real graph: {!r}".format(name, error)) from error
    with torch.no_grad():
        expected = reference_conv(reference_tp, x.double(), attr.double(), weight.double(), src[edges], dst[edges], num_nodes)
    wanted = expected[:k]
    difference = (actual - wanted).abs()
    tolerance = DTYPE_TOLERANCES[key]
    scale = float(wanted.abs().max()) if wanted.numel() else 0.0
    largest = float(difference.max()) if difference.numel() else 0.0
    finite = bool(torch.isfinite(actual).all())
    normwise = largest / scale if scale > 0 else largest
    bound = INSTANCE_CHECK["normwise_rtol"][key]
    record.update(
        nodes=k,
        checked_edges=int(edges.numel()),
        shape=list(actual.shape),
        max_abs_error=largest if finite else None,
        normwise_rel_error=normwise if finite else None,
        reference_max_abs=scale,
        normwise_rtol=bound,
        within_dtype_tolerance=finite and bool((difference <= tolerance["atol"] + tolerance["rtol"] * wanted.abs()).all()),
        dtype_tolerance=dict(tolerance),
        seed=INSTANCE_CHECK["seed"],
    )
    if not finite or normwise > bound:
        record["status"] = "FAIL"
        raise AdapterMismatch(
            "{} disagrees with the T-e3nn reference on the real graph ({}): {}".format(name, key, json.dumps(record)),
            details=record,
        )
    record["status"] = "PASS"
    return record


def release_device_memory(torch, device):
    """Return the construction's cached blocks and torch-managed cuBLAS workspaces before measurement starts."""
    if torch.device(device).type != "cuda":
        return
    torch.cuda.synchronize()
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if clear is not None:
        clear()
    torch.cuda.empty_cache()


def load(name):
    """The library module of the requested benchmark backend."""
    if name not in CONV_ADAPTERS:
        raise ValueError("unknown adapter {!r}; known: {}".format(name, CONV_ADAPTERS))
    return importlib.import_module("." + ("oeq" if name == "oeq-nondet" else name), __name__)


def _digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def create(
    name,
    irreps_in1,
    irreps_in2,
    irreps_out,
    instructions,
    dtype,
    device,
    edge_src,
    edge_dst,
    num_nodes,
    order=2,
    allow_cpu=False,
    library=None,
):
    """Build the ``name`` adapter for one T-e3nn ``uvu`` problem, verified in float64 and bound to one graph.

    ``instructions`` are e3nn instructions for ``o3.TensorProduct`` (per-edge weights); ``order`` is the highest
    derivative order the float64 probe checks (2, or 3 for ``triple-backward``); ``library`` replaces the imported
    library module (CPU tests use fakes with ``allow_cpu=True``).
    """
    import torch

    te3nn = require_te3nn()
    o3 = import_te3nn("o3")
    decoupled = tuple(getattr(o3, name) for name in ("DIrrep", "DIrreps") if hasattr(o3, name))
    if any(
        isinstance(irreps, decoupled) or (isinstance(irreps, str) and "|" in irreps)
        for irreps in (irreps_in1, irreps_in2, irreps_out)
    ):
        raise AdapterUnavailable(
            "{} only implements O(3) Clebsch–Gordan tensors; decoupled O(3) x O(3) convolution requires "
            "Kronecker Clebsch–Gordan tensors".format(name)
        )
    device = require_device(torch, device, allow_cpu)
    module = load(name)
    if library is None:
        library = module.import_library()
    started = time.perf_counter()
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # T-e3nn builds its Wigner buffers in the default dtype
    try:
        # The float64 reference stays on the CPU: nothing of it may enter the measured device's memory.
        reference = o3.TensorProduct(
            irreps_in1,
            irreps_in2,
            irreps_out,
            instructions,
            shared_weights=False,
            internal_weights=False,
            **codegen_tp_kwargs(o3),
        )
    finally:
        torch.set_default_dtype(previous)
    front_end = {
        "irreps_in1": str(reference.irreps_in1),
        "irreps_in2": str(reference.irreps_in2),
        "irreps_out": str(reference.irreps_out),
        "instructions": [list(ins) for ins in reference.instructions],
        "weight_numel": reference.weight_numel,
    }
    ir_key, erased = erased_problem(reference)

    def build(build_dtype):
        try:
            if name == "oeq-nondet":
                return module.Conv(library, erased, build_dtype, device, deterministic=False)
            return module.Conv(library, erased, build_dtype, device)
        except AdapterError:
            raise
        except Exception as error:
            raise AdapterUnavailable("{} cannot build this problem in {}: {!r}".format(name, build_dtype, error)) from error

    check = build(torch.float64)
    built = time.perf_counter()
    verification = verify(torch, reference, check.bind, device, order, name=name)
    verified = time.perf_counter()
    if dtype == torch.float64:
        conv = check
    else:
        check = None  # the float64 build is not measured: free it before the measured build
        release_device_memory(torch, device)
        conv = build(dtype)
    with translate_errors():
        apply, binding = conv.bind(edge_src, edge_dst, num_nodes)
    bound = time.perf_counter()
    # The measured instance itself (its dtype, its graph binding) on the real graph; this is its first forward.
    instance = check_instance(torch, reference, apply, edge_src, edge_dst, num_nodes, dtype, device, name=name)
    checked = time.perf_counter()
    info = {
        "adapter": name,
        "ir_key": ir_key,
        "library": module.describe(library),
        "te3nn": te3nn,
        "erasure": {
            "irreps_in1": erased.irreps_in1,
            "irreps_in2": erased.irreps_in2,
            "irreps_out": erased.irreps_out,
            "num_instructions": len(erased.instructions),
            "sha256": _digest_json(list(erased)),
        },
        "normalization": dict(LIBRARY_NORMALIZATION, path_weight="c * c"),
        "path_weight_max_rel_error": conv.path_weight_error,
        "verification": verification,
        "instance_check": instance,
        "binding": binding,
        "conv": conv.describe(),
        "build_seconds": built - started,
        "verify_seconds": verified - built,
        "bind_seconds": bound - verified,
        "instance_check_seconds": checked - bound,
    }
    del reference
    release_device_memory(torch, device)  # the probes' cached blocks leave before the memory windows open
    return Adapter(name, apply, info, front_end)


def create_tp(
    name,
    irreps_in1,
    irreps_in2,
    irreps_out,
    instructions,
    dtype,
    device,
    *,
    shared_weights=False,
    order=2,
    allow_cpu=False,
    library=None,
):
    """Build and verify a standalone external O(3) tensor product with e3nn-layout weights."""
    from ._tensor_product import create

    return create(
        name, (irreps_in1, irreps_in2, irreps_out, instructions), dtype, device, shared_weights, order, allow_cpu, library
    )
