"""GPU-node preflight of the benchmark environment (``gpu_tests.sbatch``); not a measurement.

It applies the measurement child's settings (``CUBLAS_WORKSPACE_CONFIG``, deterministic algorithms, TF32 off,
``highest`` float32 matmul precision, float32 default dtype, one thread) and checks:

* the stack (Python 3.10, torch 2.11 with CUDA) and exactly one visible GPU of the expected model (``--gpu-name``:
  model tokens such as ``H100`` or ``V100|V100S``, matched as whole tokens of the device name like the measurement
  driver does, so ``H20`` never accepts an ``H200``), a whole GPU (never a MIG instance) and the expected compute
  capability, including that torch was built for it (``torch.cuda.get_arch_list()``: the device's ``sm_XY``, a
  binary-compatible ``sm_XZ`` with ``Z <= Y``, or a ``compute_AB`` PTX target with ``AB <= XY``);
* that ``e3nn`` is T-e3nn imported from the checkout's own ``e3nn/`` package (never from an environment directory,
  even one inside the checkout);
* the kernel backends that this tree registers, and one forward and backward of each T-e3nn backend (``codegen``,
  ``folded``, ``triton``) on the GPU against the float64 CPU reference, with the executed path: ``triton`` must run
  Triton on Tier-1 GPUs and must fall back to ``folded`` (``conv.fallback_reason``) on Tier-3 GPUs (compute
  capability < 8.0) unless ``TE3NN_TRITON_ALLOW_SM70=1`` requests the experimental path;
* every requested external adapter, built for the gate problem (SpinGNN layer 2, U=16, lmax=2, spingnn-3408 graph):
  its float64 verification (second order required, third order recorded) and its instance check. On Tier-3 GPUs the
  adapters are rejected (they need compute capability >= 8.0).

The JSON evidence is always written, also when torch, CUDA or e3nn are unusable (the failing step is recorded with its
traceback); exit status 0 means every required check passed.

Usage::

    preflight.py --checkout ROOT --gpu-name 4090 --capability 8.9 --adapters luna oeq --output preflight.json
"""
import argparse
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback

TIER1_MIN_CAPABILITY = (8, 0)
TRITON_SM70_OVERRIDE = "TE3NN_TRITON_ALLOW_SM70"
TE3NN_BACKENDS = ("codegen", "folded", "triton")
BACKEND_CHECK_SEED = 20261115
# float32 GPU result against the float64 CPU reference: a gross-error guard (wrong path, wrong kernel image), not the
# numerical acceptance (GPU tests and the matrix probes).
BACKEND_NORMWISE_RTOL = 1e-4
CHILD_SETTINGS = {
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "deterministic_algorithms": True,
    "tf32": False,
    "float32_matmul_precision": "highest",
    "default_dtype": "torch.float32",
    "threads": 1,
}


def load_driver(root):
    spec = importlib.util.spec_from_file_location("te3nn_measurement_driver", str(root / "benchmarks" / "tensor_product.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def name_tokens(text):
    return re.findall(r"[A-Z0-9]+", str(text).upper())


def gpu_name_matches(expected, name):
    """Device ``name`` is model ``expected`` (``|``-separated alternatives of whole tokens, ignoring case).

    The same rule as ``gpu_name_matches`` of the measurement driver (a test keeps them identical).
    """
    tokens = name_tokens(name)
    for alternative in str(expected).split("|"):
        wanted = name_tokens(alternative)
        if wanted and any(tokens[i : i + len(wanted)] == wanted for i in range(len(tokens) - len(wanted) + 1)):
            return True
    return False


def te3nn_location_error(root, e3nn_file):
    """``None`` if ``e3nn_file`` is the checkout's own ``te3nn/__init__.py`` (or legacy ``e3nn/__init__.py``), else the reason.

    A containment test is not enough: the overlay environment lives inside the checkout
    (``validation/env/...``), so an upstream e3nn installed there would also be "under the checkout".
    """
    root_path = Path(root).resolve()
    pkg = "te3nn" if (root_path / "te3nn" / "__init__.py").is_file() else "e3nn"
    expected = (root_path / pkg / "__init__.py").resolve()
    location = Path(e3nn_file).resolve()
    if location != expected:
        return "{} imported from {}, not from the checkout's {}".format(pkg, location, expected)
    return None


def capability_tuple(text):
    major, _, minor = str(text).partition(".")
    return int(major), int(minor or 0)


def arch_support(arch_list, capability):
    """How a torch build with ``arch_list`` runs a device of ``capability``: ``(kind, arch)`` or ``(None, None)``.

    ``sm_XY`` SASS runs on devices ``X.Z`` with ``Z >= Y`` (same major); ``compute_AB`` PTX is JIT-compiled for any
    device ``>= A.B``.
    """
    major, minor = capability
    target = major * 10 + minor
    compatible, ptx = [], []
    for arch in arch_list:
        kind, _, number = arch.partition("_")
        if not number.isdigit():
            continue
        value = int(number)
        if kind == "sm" and value == target:
            return "sass", arch
        if kind == "sm" and value // 10 == major and value % 10 <= minor:
            compatible.append((value, arch))
        if kind == "compute" and value <= target:
            ptx.append((value, arch))
    if compatible:
        return "compatible-sass", max(compatible)[1]
    if ptx:
        return "ptx-jit", max(ptx)[1]
    return None, None


def arch_diagnosis(torch_version, arch_list, name, capability):
    major, minor = capability
    return (
        "torch {} was built for {} and contains no code for {} (sm_{}{}, CC {}.{}): kernels fail with 'no kernel image "
        "is available'. Use a base environment whose torch arch list covers sm_{}{} (official torch 2.11.0 wheels: only "
        "+cu126 contains sm_70; check with python -c 'import torch; print(torch._C._cuda_getArchFlags())'), see "
        "benchmarks/cluster/README.md, 'V100 / Tier-3'".format(
            torch_version, " ".join(arch_list) or "no CUDA architecture", name, major, minor, major, minor, major, minor
        )
    )


def apply_child_settings(torch):
    """The measurement child's numerical settings (benchmarks/tensor_product.py ``child``)."""
    torch.set_num_threads(CHILD_SETTINGS["threads"])
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(CHILD_SETTINGS["deterministic_algorithms"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision(CHILD_SETTINGS["float32_matmul_precision"])
    return {
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "tf32": bool(torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "default_dtype": str(torch.get_default_dtype()),
        "threads": torch.get_num_threads(),
    }


def backend_reference(torch, o3, problem, graph):
    """float32 inputs and the float64 CPU reference (output and first derivatives) of the backend checks."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # T-e3nn builds its Wigner buffers in the default dtype
    try:
        reference = o3.TensorProduct(*problem, shared_weights=False, internal_weights=False)
    finally:
        torch.set_default_dtype(previous)
    src, dst, num_nodes = graph["src"], graph["dst"], graph["num_nodes"]
    generator = torch.Generator(device="cpu").manual_seed(BACKEND_CHECK_SEED)
    shapes = ((num_nodes, reference.irreps_in1.dim), (src.shape[0], reference.irreps_in2.dim))
    shapes += ((src.shape[0], reference.weight_numel), (num_nodes, reference.irreps_out.dim))
    x, y, w, g = (torch.randn(shape, dtype=torch.float32, generator=generator) for shape in shapes)
    variables = [t.double().requires_grad_(True) for t in (x, y, w)]
    edge = reference(variables[0].index_select(0, src), variables[1], variables[2])
    output = edge.new_zeros((num_nodes, edge.shape[1])).index_add(0, dst, edge)
    grads = torch.autograd.grad((output * g.double()).sum(), variables)
    return {"inputs": (x, y, w), "cotangent": g, "expected": [output.detach()] + [grad.detach() for grad in grads]}


def backend_check(torch, o3, problem, graph, backend, tier3, override, cache):
    """Forward and backward of ``o3.TensorProductConv(backend=...)`` on CUDA against the float64 CPU reference."""

    def run():
        pkg = getattr(o3, "__name__", "te3nn.o3").split(".", 1)[0]
        Graph = importlib.import_module(pkg + ".kernels").Graph

        if "reference" not in cache:
            cache["reference"] = backend_reference(torch, o3, problem, graph)
        reference = cache["reference"]
        irreps_in1, irreps_in2, irreps_out, instructions = problem
        conv = o3.TensorProductConv(
            irreps_in1, irreps_in2, irreps_out, instructions, shared_weights=False, internal_weights=False, backend=backend
        ).to(device="cuda", dtype=torch.float32)
        inputs = [t.to("cuda").requires_grad_(True) for t in reference["inputs"]]
        cuda_graph = Graph(graph["src"].to("cuda"), graph["dst"].to("cuda"), graph["num_nodes"])
        output = conv(*inputs, graph=cuda_graph)
        grads = torch.autograd.grad((output * reference["cotangent"].to("cuda")).sum(), inputs)
        actual = [output.detach().cpu().double()] + [grad.cpu().double() for grad in grads]
        errors = {}
        for label, a, b in zip(("output", "d1/x", "d1/edge_attr", "d1/weight"), actual, reference["expected"]):
            scale = float(b.abs().max()) if b.numel() else 0.0
            largest = float((a - b).abs().max()) if b.numel() else 0.0
            errors[label] = largest / scale if scale > 0 else largest
        last_impl = getattr(conv, "last_impl", conv.backend)
        record = {
            "resolved_backend": conv.backend,
            "last_impl": last_impl,
            "fallback_reason": getattr(conv, "fallback_reason", None),
            "normwise_rel_errors": errors,
            "normwise_rtol": BACKEND_NORMWISE_RTOL,
        }
        worst = max(errors.values())
        if not (math.isfinite(worst) and worst <= BACKEND_NORMWISE_RTOL):
            raise AssertionError("{} disagrees with the float64 reference: {}".format(backend, errors))
        if backend == "triton":
            record["expected_last_impl"] = "folded" if tier3 and not override else "triton"
            if last_impl != record["expected_last_impl"]:
                raise AssertionError(
                    "triton ran {!r}, expected {!r} on this GPU (fallback_reason={!r})".format(
                        last_impl, record["expected_last_impl"], record["fallback_reason"]
                    )
                )
        return record

    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument(
        "--gpu-name", required=True, help="model token(s) of the expected device name, e.g. 4090, H100 or V100|V100S"
    )
    parser.add_argument("--capability", help="expected compute capability, e.g. 8.9 (default: not checked)")
    parser.add_argument("--adapters", nargs="*", default=["luna", "oeq"], choices=("luna", "oeq", "none"))
    parser.add_argument(
        "--backends", nargs="*", default=list(TE3NN_BACKENDS), choices=TE3NN_BACKENDS + ("none",), help="T-e3nn backends"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=1)
    parser.add_argument("--num-features", type=int, default=16)
    parser.add_argument("--lmax", type=int, default=2)
    parser.add_argument("--graph", default="spingnn-3408")
    args = parser.parse_args(argv)
    root = args.checkout.resolve()
    checks = []
    record = {"status": "FAIL", "checkout": str(root), "checks": checks, "settings": None}

    def check(name, function, required=True):
        started = time.perf_counter()
        try:
            value = function()
            checks.append({"check": name, "status": "PASS", "required": required, "value": value})
        except Exception as error:  # every failure is evidence; keep going
            entry = {
                "check": name,
                "status": "FAIL",
                "required": required,
                "error": repr(error),
                "traceback": traceback.format_exc(),
            }
            details = getattr(error, "details", None)
            if details is not None:
                entry["details"] = details
            checks.append(entry)
            value = None
        checks[-1]["seconds"] = time.perf_counter() - started
        return value

    try:
        run_checks(args, root, check, record)
    except BaseException as error:  # the evidence is written in every case; the failing step is recorded
        checks.append(
            {
                "check": "preflight",
                "status": "FAIL",
                "required": True,
                "error": repr(error),
                "traceback": traceback.format_exc(),
            }
        )
        if not isinstance(error, Exception):
            write_record(args, record, checks)
            raise
    return write_record(args, record, checks)


def write_record(args, record, checks):
    passed = bool(checks) and all(entry["status"] == "PASS" for entry in checks if entry["required"])
    record["status"] = "PASS" if passed else "FAIL"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    for entry in checks:
        print("PREFLIGHT {} {}{}".format(entry["check"], entry["status"], "" if entry["required"] else " (informational)"))
    print("PREFLIGHT_END status={} evidence={}".format(record["status"], args.output))
    return 0 if passed else 1


def run_checks(args, root, check, record):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CHILD_SETTINGS["CUBLAS_WORKSPACE_CONFIG"]  # before torch initializes CUDA
    sys.path.insert(0, str(root))
    torch = check("import_torch", lambda: importlib.import_module("torch"))
    if torch is None:
        return
    checks = record["checks"]
    checks[-1]["value"] = {"version": str(torch.__version__), "file": str(torch.__file__)}
    record["settings"] = check("child_settings", lambda: apply_child_settings(torch))
    pkg = "te3nn" if (root / "te3nn" / "__init__.py").is_file() else "e3nn"
    e3nn = check("import_e3nn", lambda: importlib.import_module(pkg))
    if e3nn is not None:
        checks[-1]["value"] = {"version": getattr(e3nn, "__version__", None), "file": getattr(e3nn, "__file__", None)}
    expected_capability = capability_tuple(args.capability) if args.capability else None
    override = os.environ.get(TRITON_SM70_OVERRIDE) == "1"
    state = {}

    def stack():
        assert sys.version_info[:2] == (3, 10), sys.version
        assert torch.__version__.startswith("2.11.") and torch.version.cuda, torch.__version__
        return {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda}

    def device():
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "exactly one visible CUDA device is required"
        prop = torch.cuda.get_device_properties(0)
        capability = (prop.major, prop.minor)
        tier = 1 if capability >= TIER1_MIN_CAPABILITY else 3
        state.update(capability=capability, tier=tier)  # the actual device's, even if it is not the expected one
        assert gpu_name_matches(args.gpu_name, prop.name), "{} is not a {}".format(prop.name, args.gpu_name)
        # A MIG instance is not a whole GPU: the protocol samples process memory per physical GPU UUID.
        assert "MIG" not in name_tokens(prop.name), "{} is a MIG instance; the protocol needs a whole GPU".format(prop.name)
        if expected_capability is not None:
            assert capability == expected_capability, "{} has compute capability {}.{}, expected {}.{}".format(
                prop.name, prop.major, prop.minor, *expected_capability
            )
        return {"name": prop.name, "uuid": str(prop.uuid), "capability": [prop.major, prop.minor], "tier": tier}

    def arch_list():
        assert "capability" in state, "no usable CUDA device"
        archs = list(torch.cuda.get_arch_list())
        kind, arch = arch_support(archs, state["capability"])
        name = torch.cuda.get_device_name(0)
        assert kind is not None, arch_diagnosis(torch.__version__, archs, name, state["capability"])
        state["arch_ok"] = True
        return {"arch_list": archs, "support": kind, "arch": arch}

    def source():
        assert e3nn is not None, "{} is not importable".format(pkg)
        if pkg == "te3nn":
            assert getattr(e3nn, "__version__", "") and hasattr(e3nn, "o3"), getattr(e3nn, "__version__", None)
        else:
            assert e3nn.__version__.endswith("+spin"), e3nn.__version__
        problem = te3nn_location_error(root, e3nn.__file__)
        assert problem is None, problem
        return {"version": e3nn.__version__, "file": str(Path(e3nn.__file__).resolve())}

    def kernels():
        dispatch = importlib.import_module(pkg + ".kernels.dispatch")

        return {"registered": dispatch.list_backends(), "available": dispatch.available_backends()}

    check("stack", stack)
    check("cuda_device", device)
    check("arch_list", arch_list)
    check("te3nn_source", source)
    check("kernel_backends", kernels)
    usable = state.get("arch_ok", False)
    tier3 = state.get("tier") == 3
    record["tier"] = state.get("tier")
    record["experimental_triton_override"] = override
    backends = [name for name in args.backends if name != "none"]
    adapters = [name for name in args.adapters if name != "none"]
    if not (backends or adapters):
        return
    driver = check("load_driver", lambda: load_driver(root))
    if driver is None:
        return
    package = check("load_adapter_package", driver.load_adapters)
    problems = check("problem_builder", lambda: importlib.import_module(driver.ADAPTER_PACKAGE + "._spingnn_problems"))
    if package is None or problems is None:
        return
    problem = check("gate_problem", lambda: problems.spingnn_layer(args.layer, args.num_features, args.lmax))
    graph = check("gate_graph", lambda: problems.benchmark_graph(args.graph))
    if problem is None or graph is None:
        return
    checks = record["checks"]
    checks[-2]["value"] = {"layer": args.layer, "num_features": args.num_features, "lmax": args.lmax, "paths": len(problem[3])}
    checks[-1]["value"] = graph["stats"]
    o3 = importlib.import_module(pkg + ".o3")

    def unusable():
        raise RuntimeError("no usable CUDA device (see cuda_device and arch_list)")

    cache = {}
    for name in backends:
        experimental = name == "triton" and tier3 and override
        function = backend_check(torch, o3, problem, graph, name, tier3, override, cache) if usable else unusable
        check("te3nn_backend:{}".format(name), function, required=not experimental)
    for name in adapters:
        if tier3:

            def rejected(name=name):
                major, minor = state["capability"]
                raise RuntimeError(
                    "Tier-3: CC {}.{} < 8.0: the {} adapter needs compute capability >= 8.0; only the codegen and "
                    "folded arms run on this GPU (roadmap 1.2); use ADAPTERS=none".format(major, minor, name)
                )

            check("adapter:{}:order2".format(name), rejected)
            continue

        def build(name, order):
            def run():
                assert usable, "no usable CUDA device (see cuda_device and arch_list)"
                src, dst = graph["src"].to("cuda"), graph["dst"].to("cuda")
                adapter = package.create(name, *problem, torch.float32, "cuda", src, dst, graph["num_nodes"], order=order)
                info = adapter.info
                keys = ("library", "binding", "build_seconds", "verify_seconds", "verification", "instance_check")
                return {key: info.get(key) for key in keys + ("instance_check_seconds",)}

            return run

        if check("adapter:{}:order3".format(name), build(name, 3), required=False) is None:
            check("adapter:{}:order2".format(name), build(name, 2))
        else:
            checks.append({"check": "adapter:{}:order2".format(name), "status": "PASS", "required": True, "implied": True})


if __name__ == "__main__":
    sys.exit(main())
