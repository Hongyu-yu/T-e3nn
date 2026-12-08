"""Source-bound tensor-product measurements (Python 3.10, PyTorch 2.11).

The controller imports no numerical library and samples the child process, never
the whole GPU. A run records measurements; only an independent numerical check
and paired comparison can establish acceptance. All tensor inputs are bounded
and reused, and each step releases its autograd graph.
"""

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

SCHEMA = 1
CONV_FAMILY = "conv-uvu-soc"
O3_CONV_FAMILY = "conv-uvu-o3"
O3_TP_FAMILY = "tp-o3"
NOSOC_CONV_FAMILY = "conv-uvu-nosoc"
BACKEND_FAMILIES = (CONV_FAMILY, O3_CONV_FAMILY, O3_TP_FAMILY, NOSOC_CONV_FAMILY)
FAMILIES = ("tri-unweighted", "tri-weighted", "uvuv-scalar-left", "uvuv-scalar-right", "uvuv-scalar-output") + BACKEND_FAMILIES
WORKLOADS = ("inference", "backward", "double-backward", "triple-backward")
# Keep the existing FP32 gate and make FP64 at least as strict as the library tests.
NUMERICAL_TOLERANCES = {
    "torch.float32": {"rtol": 1.3e-6, "atol": 1e-5},
    "torch.float64": {"rtol": 1e-9, "atol": 1e-10},
}
# conv-uvu-soc: SpinGNN NequIP-SOC convolutions on fixed-seed graphs. Options apply to this family only.
CONV_BACKENDS = ("codegen", "folded", "triton", "luna", "oeq", "fastest")
BACKENDS = CONV_BACKENDS + ("oeq-nondet",)
# backend="fastest" (library dispatch: times its candidates at the first forward and keeps the fastest, exposed as
# conv.selected_backend): an informational arm that never enters a gate (cluster/collect.py).
INFORMATIONAL_BACKENDS = ("fastest",)
# Arms whose kernels read the tuning cache (TE3NN_TUNE_DIR: Triton autotuning; fastest also keeps its selection there).
TUNED_BACKENDS = ("triton", "fastest")
AUTOTUNE_VARIABLE = "TE3NN_TRITON_AUTOTUNE"  # cache (library default) | 1 (tune at first use, write) | 0 (no cache)
TUNE_DIR_VARIABLE = "TE3NN_TUNE_DIR"
DEFAULT_TUNE_DIR = "~/.cache/te3nn/tune"  # the library's default when TE3NN_TUNE_DIR is unset
ALLOW_EXTERNAL_VARIABLE = "TE3NN_ALLOW_EXTERNAL"  # 1: backend="fastest" also considers LunaEquivariance/OpenEquivariance
FASTEST_CACHE_VARIABLE = "TE3NN_FASTEST_CACHE"  # 0: backend="fastest" keeps its decisions in memory (no tuning cache)
# Formal evidence never tunes inside a measured process: "1" is for the tune step (cluster/matrix.py tune) only.
FORMAL_AUTOTUNE_MODES = ("cache", "0")
# Set by cluster/matrix.py from a frozen tuning cache: the device name it was tuned on (a cache of another model would
# silently fall back to the architecture defaults in "cache" mode).
TUNE_DEVICE_VARIABLE = "TE3NN_BENCH_TUNE_DEVICE"
CONV_GRAPHS = ("spingnn-3408", "omat-768", "md-10k", "smoke")
CONV_OPTIONS = ("backend", "num_features", "lmax", "layer", "graph")
CONV_DEFAULTS = {"backend": "codegen", "num_features": 16, "lmax": 2, "layer": 1, "graph": "spingnn-3408"}
# Programmatic callers that set no conv options (CPU workload contracts) get this tiny smoke configuration.
CONV_SMOKE = {"backend": "codegen", "num_features": 2, "lmax": 1, "layer": 0, "graph": "smoke"}
# Values of the generic shape options that the conv family requires (it ignores them).
GENERIC_DEFAULTS = {"batch": 4096, "mul": 32, "ell": 2, "outputs": "single", "weights": "shared", "alias_inputs": False}
O3_CONV_CASES = {
    "small-u": ((16,), (2, 3)),
    "nequip-std": ((32, 64), (2, 3)),
    "sevennet-0": ((128,), (2, 3)),
    "nequip-xl": ((64, 128), (3, 4)),
}
O3_TP_CASES = {"tp-uvu": ((32, 64, 128), (2, 3)), "tp-uvu-even": ((64,), (2,)), "tp-uvw": ((16, 32, 64), (2, 3))}
MODEL_CASES = {O3_CONV_FAMILY: O3_CONV_CASES, O3_TP_FAMILY: O3_TP_CASES}
FAMILY_OPTIONS = {
    CONV_FAMILY: CONV_OPTIONS,
    O3_CONV_FAMILY: ("backend", "case", "num_features", "lmax", "graph"),
    O3_TP_FAMILY: ("backend", "case", "num_features", "lmax", "mul2", "shared_weights", "batch", "tensor_input"),
    NOSOC_CONV_FAMILY: ("backend", "num_features", "lmax", "graph", "lam_max", "truncate"),
}
NEW_OPTIONS = ("case", "mul2", "shared_weights", "lam_max", "truncate", "verification_order", "tensor_input")
ADAPTER_PACKAGE = "te3nn_benchmark_adapters"
JIT_CACHE_VARIABLES = (
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "TE3NN_CACHE_DIR",
    "LUNAEQ_CACHE_DIR",
    "TORCH_EXTENSIONS_DIR",
)
# conv-uvu-soc JIT caches: "shared" keeps the caches of the environment (the job caches of benchmarks/cluster/common.sh,
# so only the first process of a job compiles), "isolated" gives every measured process private, empty caches.
CONV_JIT_CACHES = ("shared", "isolated")
CONV_CACHE_FOLDERS = {
    "TRITON_CACHE_DIR": "triton",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "TE3NN_CACHE_DIR": "te3nn",
    "LUNAEQ_CACHE_DIR": "lunaeq",
    "TORCH_EXTENSIONS_DIR": "torch_extensions",
}
# Roadmap 1.2 Tier-3 (compute capability < 8.0, e.g. V100): only the codegen and folded arms run; the external
# libraries never do; Triton (officially CC >= 8.0) only as an explicitly requested experiment.
TIER1_MIN_CAPABILITY = (8, 0)
TRITON_SM70_OVERRIDE = "TE3NN_TRITON_ALLOW_SM70"
# Labels of the tensors that the conv workloads return (compare-tensors diagnostics).
CONV_TENSOR_LABELS = {
    "inference": ("output",),
    "backward": ("output", "d1/x", "d1/edge_attr", "d1/weight"),
    "double-backward": ("output", "force/x", "force/edge_attr", "d2/x", "d2/edge_attr", "d2/weight"),
    "triple-backward": (
        "output",
        "force/x",
        "force/edge_attr",
        "d2/x",
        "d2/edge_attr",
        "d2/weight",
        "d3/x",
        "d3/edge_attr",
        "d3/weight",
    ),
}


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def name_tokens(text):
    return re.findall(r"[A-Z0-9]+", str(text).upper())


def gpu_name_matches(expected, name):
    """Whether device ``name`` is the model ``expected`` (``GPU_TYPE`` of the child, e.g. ``H100`` or ``V100|V100S``).

    Each ``|``-separated alternative matches when its tokens appear consecutively among the alphanumeric tokens of the
    device name, ignoring case: ``A100`` matches ``NVIDIA A100-SXM4-80GB``, while ``A30`` never matches an
    ``RTX A3000`` and ``H20`` never an ``H200`` or ``GH200`` (cf. ``te3nn_gpu_name_matches`` in cluster/common.sh).
    """
    tokens = name_tokens(name)
    for alternative in str(expected).split("|"):
        wanted = name_tokens(alternative)
        if wanted and any(tokens[i : i + len(wanted)] == wanted for i in range(len(tokens) - len(wanted) + 1)):
            return True
    return False


def tune_cache_files(path):
    """``{relative path: sha256}`` of the JSON files of a tuning cache directory (``TE3NN_TUNE_DIR``).

    The library stores its tuned configurations (and backend="fastest" its selections) as JSON; lock or temporary
    files are not part of the cache content.
    """
    root = Path(path)
    return {p.relative_to(root).as_posix(): digest_file(p) for p in sorted(root.rglob("*.json")) if p.is_file()}


def tuning_record(environ=None):
    """``report["measurement"]["tuning"]`` of a conv run: autotuning mode, the tuning cache and its content digest.

    The mode is ``TE3NN_TRITON_AUTOTUNE`` (unset: the library default ``cache``); the cache is ``TE3NN_TUNE_DIR`` or
    the library default directory. Both arms of a paired comparison must agree on this record (`compare_pairs`), and
    it must not change while a run executes (`tuning_change`).
    """
    environ = os.environ if environ is None else environ
    explicit = environ.get(TUNE_DIR_VARIABLE)
    path = Path(explicit or DEFAULT_TUNE_DIR).expanduser()
    files = tune_cache_files(path) if path.is_dir() else None
    return {
        "autotune": environ.get(AUTOTUNE_VARIABLE) or "cache",
        "tune_dir": str(path.resolve()),
        "tune_dir_source": "environment" if explicit else "library_default",
        "state": "absent" if files is None else "populated" if files else "empty",
        "files": 0 if files is None else len(files),
        "cache_sha256": None if files is None else digest_json(files),
        "allow_external": environ.get(ALLOW_EXTERNAL_VARIABLE),
        "fastest_cache": environ.get(FASTEST_CACHE_VARIABLE),
    }


def tuning_change(before, after):
    """The error of a run whose tuning cache changed while it executed (``None`` if unchanged or a tune run)."""
    if before == after or before.get("autotune") == "1":
        return None
    return (
        "The tuning cache changed during the run ({} {} -> {} files, sha256 {} -> {}): tuning or backend selection "
        "inside a measured process; pre-tune and freeze the configurations (cluster/matrix.py tune, freeze-tune) and "
        "measure with {}=cache".format(
            before.get("tune_dir"),
            before.get("files"),
            after.get("files"),
            str(before.get("cache_sha256"))[:12],
            str(after.get("cache_sha256"))[:12],
            AUTOTUNE_VARIABLE,
        )
    )


def check_tune_device(name, environ=None):
    """A frozen tuning cache only applies to the GPU model it was tuned on (``TE3NN_BENCH_TUNE_DEVICE``)."""
    environ = os.environ if environ is None else environ
    expected = environ.get(TUNE_DEVICE_VARIABLE)
    if expected and expected != name:
        raise ValueError(
            "The frozen tuning cache was tuned on {!r}, not on this {!r}: in cache mode its configurations would not "
            "apply (architecture defaults instead); tune on this GPU model (cluster/tune.sbatch)".format(expected, name)
        )
    return expected or None


def jsonable(value, depth=0):
    """A JSON-ready copy of a configuration object (named tuples, dataclasses, mappings, sequences; else its repr)."""
    import dataclasses

    if depth > 8:
        return repr(value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if hasattr(value, "_asdict"):
        value = value._asdict()
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item, depth + 1) for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [jsonable(item, depth + 1) for item in value]
    return repr(value)


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _package_name(root):
    root = Path(root).resolve()
    if (root / "te3nn" / "__init__.py").is_file():
        return "te3nn"
    if (root / "e3nn" / "__init__.py").is_file():
        return "e3nn"
    raise ValueError("Incomplete te3nn/e3nn source tree")


def source_files(root):
    root = Path(root).resolve()
    pkg = _package_name(root)
    files = {p.relative_to(root).as_posix(): digest_file(p) for p in sorted((root / pkg).rglob("*.py"))}
    if f"{pkg}/__init__.py" not in files or len(files) < 20:
        raise ValueError("Incomplete {} source tree".format(pkg))
    return files


def write_json(path, value, replace=False):
    """Publish complete evidence atomically without overwriting historical runs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            if replace:
                # CPython's compact one-shot encoder avoids the recursive Python
                # encoder cycles that otherwise accumulate between memory samples.
                handle.write(json.dumps(value, sort_keys=True, allow_nan=False))
            else:
                json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        try:
            Path(tmp).unlink()
        except FileNotFoundError:
            pass


def snapshot(args):
    root = args.source_root.resolve()
    revision_root = (args.revision_root or root).resolve()
    files = source_files(root)
    git_top = subprocess.check_output(["git", "-C", str(revision_root), "rev-parse", "--show-toplevel"], text=True).strip()
    if Path(git_top).resolve() != revision_root:
        raise ValueError("Revision root must be the T-e3nn checkout root")
    head = subprocess.check_output(["git", "-C", str(revision_root), "rev-parse", "HEAD"], text=True).strip()
    if len(head) != 40:
        raise ValueError("Expected a real Git revision")
    pkg = _package_name(root)
    dirty = subprocess.check_output(["git", "-C", str(revision_root), "status", "--porcelain", "--", pkg], text=True)
    write_json(
        args.output,
        {
            "schema": SCHEMA,
            "root": str(root),
            "revision_root": str(revision_root),
            "head": head,
            "dirty": dirty.splitlines(),
            "files": files,
            "tree_sha256": digest_json(files),
            "driver_sha256": digest_file(__file__),
        },
    )


def validate_source(root, manifest):
    value = json.loads(Path(manifest).read_text())
    files = source_files(root)
    if (
        value.get("schema") != SCHEMA
        or value.get("root") != str(Path(root).resolve())
        or value.get("files") != files
        or value.get("tree_sha256") != digest_json(files)
        or value.get("driver_sha256") != digest_file(__file__)
        or len(value.get("head", "")) != 40
    ):
        raise ValueError("Source/driver manifest mismatch")
    return value


def assert_imports(root):
    root_path = Path(root).resolve()
    if (root_path / "te3nn" / "__init__.py").is_file() or (
        "te3nn" in sys.modules and not (root_path / "e3nn" / "__init__.py").is_file() and "e3nn" not in sys.modules
    ):
        pkg = "te3nn"
    else:
        pkg = "e3nn"
    package = root_path / pkg
    other = "e3nn" if pkg == "te3nn" else "te3nn"
    loaded = {}
    for name, module in list(sys.modules.items()):
        if name == other or name.startswith(other + "."):
            location = getattr(module, "__file__", None)
            if location is not None:
                raise ValueError("Foreign {} import while {} snapshot is active: {}".format(other, pkg, location))
        if name == pkg or name.startswith(pkg + "."):
            location = getattr(module, "__file__", None)
            if location is None:
                continue
            path = Path(location).resolve()
            try:
                path.relative_to(package)
            except ValueError:
                raise ValueError("Foreign {} import: {}".format(pkg, path)) from None
            loaded[name] = str(path)
    if pkg not in loaded:
        raise ValueError("{} was not imported".format(pkg))
    return loaded


def child_proc_pid(pid):
    # A container can expose procfs mounted in an ancestor PID namespace.
    if int(os.readlink("/proc/self")) == os.getpid():
        return pid
    for candidate in Path("/proc/thread-self/children").read_text().split():
        status = Path(f"/proc/{candidate}/status").read_text()
        namespace = re.search(r"^NSpid:\s*([\d \t]+)$", status, re.MULTILINE)
        if namespace and int(namespace[1].split()[-1]) == pid:
            return int(candidate)
    raise RuntimeError(f"Cannot attribute procfs child to PID {pid}")


def process_identity(pid):
    text = Path("/proc/{}/stat".format(pid)).read_text()
    # comm may contain spaces and parentheses; starttime is field 22.
    return {"pid": pid, "start_ticks": int(text[text.rfind(")") + 2 :].split()[19])}


def host_sample(pid):
    values = {}
    for line in Path("/proc/{}/status".format(pid)).read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, number, unit = line.split()
            if unit != "kB" or int(number) <= 0:
                raise ValueError("Invalid process memory")
            values[key[:-1]] = int(number) * 1024
    if set(values) != {"VmRSS", "VmHWM"}:
        raise ValueError("Live child is missing RSS evidence")
    return values


def normalize_gpu_uuid(value):
    """Torch and NVML differ only in the optional GPU- prefix on physical UUIDs."""
    if (
        not isinstance(value, str)
        or re.fullmatch(r"(?:GPU-)?[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", value) is None
    ):
        raise ValueError("Invalid physical GPU UUID: {!r}".format(value))
    return "GPU-" + str(uuid.UUID(value[4:] if value.startswith("GPU-") else value))


class GPUProcessEvidenceError(ValueError):
    """Keep the actual NVML rows when a process ownership assertion fails."""

    def __init__(self, identity, expected_uuid, rows):
        self.diagnostics = {"process": identity, "expected_uuid": expected_uuid, "observed_rows": rows}
        super().__init__(
            "Missing, duplicated, or wrong-UUID GPU process memory: " + json.dumps(self.diagnostics, sort_keys=True)
        )


def gpu_rows():
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_gpu_memory", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    rows = []
    for line in result.stdout.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 3 or not fields[0].isdigit() or not fields[2].isdigit():
            raise ValueError("Unparseable GPU process memory: " + line)
        rows.append(
            {
                "pid": int(fields[0]),
                "uuid": normalize_gpu_uuid(fields[1]),
                "uuid_raw": fields[1],
                "bytes": int(fields[2]) * 1024 * 1024,
                "raw_line": line,
            }
        )
    return rows


def sample_process(identity, gpu_uuid=None):
    if process_identity(identity["pid"]) != identity:
        raise ValueError("Child PID was replaced")
    sample = {"monotonic_ns": time.monotonic_ns(), **identity, **host_sample(identity["pid"])}
    if gpu_uuid is not None:
        expected_uuid = normalize_gpu_uuid(gpu_uuid)
        rows = [row for row in gpu_rows() if row["pid"] == identity["pid"]]
        if len(rows) != 1 or rows[0]["uuid"] != expected_uuid or rows[0]["bytes"] <= 0:
            raise GPUProcessEvidenceError(identity, expected_uuid, rows)
        sample["gpu_bytes"] = rows[0]["bytes"]
        sample["gpu_uuid"] = rows[0]["uuid"]
        sample["gpu_row"] = rows[0]
    if process_identity(identity["pid"]) != identity:
        raise ValueError("Child PID changed while sampling")
    return sample


def handshake(control, phase, gpu_uuid=None):
    """Boundaries guarantee samples even when the timed block is very short."""
    write_json(control / "phase.json", {"phase": phase, "uuid": gpu_uuid}, replace=True)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        ack = control / "ack.json"
        if ack.exists() and json.loads(ack.read_text()).get("phase") == phase:
            return
        time.sleep(0.01)
    raise TimeoutError("Controller did not acknowledge " + phase)


def make_workload(args, torch, o3):
    if args.family in BACKEND_FAMILIES:
        return make_conv_workload(args, torch, o3)
    mul, ell = args.mul, args.ell
    tri = args.family.startswith("tri-")
    l1 = 0 if args.family == "uvuv-scalar-left" else ell
    l2 = 0 if args.family == "uvuv-scalar-right" else ell
    if tri:
        outputs = list(range(2 * ell + 1)) if args.outputs == "all" else [ell]
        mode = "uvu<v" if args.family == "tri-unweighted" else "u<vw"
        out_mul = mul * (mul - 1) // 2 if mode == "uvu<v" else mul
    else:
        outputs = [0 if args.family == "uvuv-scalar-output" else ell]
        mode, out_mul = "uvuv", mul * mul
    weighted = args.family == "tri-weighted" or (not tri and args.weights != "none")
    shared = args.weights != "unshared"
    if args.family == "tri-weighted" and args.weights == "none":
        raise ValueError("u<vw requires weights")
    if args.alias_inputs and l1 != l2:
        raise ValueError("Aliased inputs require equal input irreps")
    irreps1, irreps2 = o3.Irreps([(mul, (l1, 1, -1))]), o3.Irreps([(mul, (l2, 1, -1))])
    irreps_out = o3.Irreps([(out_mul, (ell_out, 1, 1)) for ell_out in outputs])
    module = o3.TensorProduct(
        irreps1,
        irreps2,
        irreps_out,
        [(0, 0, i, mode, weighted) for i in range(len(outputs))],
        internal_weights=False,
        shared_weights=shared,
    )
    dtype = getattr(torch, args.dtype)
    module = module.to(device=args.device, dtype=dtype)
    # A private CPU generator makes inputs/weights independent of construction RNG use.
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    tensors, hashes = {}, {}

    def random(name, shape, grad=False):
        tensor = torch.randn(shape, dtype=dtype, generator=generator)
        hashes[name] = {"sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest(), "shape": list(shape)}
        tensors[name] = tensor.to(args.device).requires_grad_(grad)
        return tensors[name]

    grad = args.workload != "inference"
    x = random("input1", (args.batch, irreps1.dim), grad)
    y = x if args.alias_inputs else random("input2", (args.batch, irreps2.dim), grad)
    if args.alias_inputs:
        hashes["input2"] = {**hashes["input1"], "alias_of": "input1"}
    w = random("weight", (module.weight_numel,) if shared else (args.batch, module.weight_numel), grad) if weighted else None
    cotangent = random("output_cotangent", (args.batch, irreps_out.dim)) if grad else None
    variables = [x] if args.alias_inputs else [x, y]
    input_count = len(variables)
    targets = (
        [random("force_target_{}".format(i), tuple(t.shape)) for i, t in enumerate(variables)]
        if args.workload == "double-backward"
        else []
    )
    if w is not None:
        variables.append(w)
    description = {
        "family": args.family,
        "batch": args.batch,
        "mul": mul,
        "ell": ell,
        "outputs": args.outputs,
        "weights": args.weights,
        "alias_inputs": args.alias_inputs,
        "workload": args.workload,
        "seed": args.seed,
        "dtype": args.dtype,
        "irreps_in1": str(irreps1),
        "irreps_in2": str(irreps2),
        "irreps_out": str(irreps_out),
        "instructions": [list(ins) for ins in module.instructions],
        "weight_numel": module.weight_numel,
        "input_digests": hashes,
    }

    def step():
        if args.workload == "inference":
            with torch.no_grad():
                return (module(x, y, w).detach(),)
        output = module(x, y, w)
        energy = (output.tanh() * cotangent).sum() / math.sqrt(max(output.numel(), 1))
        if args.workload == "backward":
            gradients = torch.autograd.grad(energy, variables)
            return (output.detach(),) + tuple(value.detach() for value in gradients)
        forces = torch.autograd.grad(energy, variables[:input_count], create_graph=True)
        loss = sum((force - target).square().mean() for force, target in zip(forces, targets))
        gradients = torch.autograd.grad(loss, variables)
        return (output.detach(),) + tuple(value.detach() for value in forces) + tuple(value.detach() for value in gradients)

    return module, step, description


def load_adapters():
    """The ``adapters`` package next to this driver, under a private name that cannot shadow anything else."""
    import importlib.util

    folder = Path(__file__).resolve().with_name("adapters")
    module = sys.modules.get(ADAPTER_PACKAGE)
    if module is not None:
        if Path(module.__file__).resolve().parent != folder:
            raise ValueError("A different adapter package is already loaded: " + str(module.__file__))
        return module
    spec = importlib.util.spec_from_file_location(
        ADAPTER_PACKAGE, str(folder / "__init__.py"), submodule_search_locations=[str(folder)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[ADAPTER_PACKAGE] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[ADAPTER_PACKAGE]
        raise
    return module


def conv_options(args):
    """Options of a named operator, including defaults for direct callers."""
    family = args.family
    if family == CONV_FAMILY:
        defaults = CONV_SMOKE
    else:
        case = getattr(args, "case", None)
        if family in MODEL_CASES:
            cases = MODEL_CASES[family]
            case = case or next(iter(cases))
            if case not in cases:
                raise ValueError("Unknown case {!r} for {}".format(case, family))
            features, lmax = cases[case]
            defaults = dict(backend="codegen", case=case, num_features=features[0], lmax=lmax[0])
        else:
            defaults = dict(backend="codegen", num_features=16, lmax=2, lam_max=1, truncate=False)
        if family == O3_TP_FAMILY:
            defaults.update(mul2=1, shared_weights=False, batch=4096, tensor_input=None)
        else:
            defaults["graph"] = CONV_DEFAULTS["graph"]
    return {name: default if getattr(args, name, None) is None else getattr(args, name) for name, default in defaults.items()}


def family_backends(family):
    if family == CONV_FAMILY:
        return BACKENDS
    return tuple(backend for backend in BACKENDS if backend not in INFORMATIONAL_BACKENDS)


def problem_option_error(family, options):
    """CLI and matrix shape validation without loading numerical packages."""
    if options["backend"] not in family_backends(family):
        return "Backend {!r} does not apply to {}".format(options["backend"], family)
    features, lmax = options["num_features"], options["lmax"]
    if type(features) is not int or type(lmax) is not int or min(features, lmax) < 1:
        return "--num-features and --lmax must be positive integers"
    if family != O3_TP_FAMILY and options["graph"] not in CONV_GRAPHS:
        return "Unknown graph {!r}".format(options["graph"])
    if family == CONV_FAMILY and options["layer"] not in (0, 1):
        return "--layer must be 0 or 1"
    if family in MODEL_CASES:
        shape = MODEL_CASES[family].get(options["case"])
        if shape is None or features not in shape[0] or lmax not in shape[1]:
            return "Invalid --case/--num-features/--lmax combination for {}".format(family)
    if family == O3_TP_FAMILY:
        if type(options["batch"]) is not int or options["batch"] < 1:
            return "--batch must be a positive integer"
        if type(options["shared_weights"]) is not bool or type(options["mul2"]) is not int:
            return "Invalid --shared-weights or --mul2"
        if options["case"] in ("tp-uvu", "tp-uvu-even") and options["mul2"] not in (1, 4):
            return "tp-uvu needs --mul2 1 or 4"
        if options["case"] == "tp-uvw" and options["mul2"] != 1:
            return "tp-uvw needs --mul2 1"
    if family == NOSOC_CONV_FAMILY and (
        features not in (16, 32) or lmax != 2 or options["lam_max"] not in (1, 2) or type(options["truncate"]) is not bool
    ):
        return "conv-uvu-nosoc needs --num-features 16 or 32, --lmax 2 and --lam-max 1 or 2"
    return None


def conv_tier_policy(backend, capability, environ=None):
    """Roadmap 1.2 Tier-3 rule for a conv arm on a CUDA device of compute ``capability`` ``(major, minor)``.

    Returns ``None`` for a supported arm, or the note that marks an experimental one (``triton`` below compute
    capability 8.0 with ``TE3NN_TRITON_ALLOW_SM70=1``). Raises ``ValueError`` for an arm that never runs there.
    """
    environ = os.environ if environ is None else environ
    major, minor = (int(part) for part in capability)
    if (major, minor) >= TIER1_MIN_CAPABILITY:
        return None
    tier = "Tier-3: CC {}.{} < {}.{}".format(major, minor, *TIER1_MIN_CAPABILITY)
    if backend in ("luna", "oeq", "fastest"):
        library = {"luna": "LunaEquivariance", "oeq": "OpenEquivariance", "fastest": "informational dispatch"}[backend]
        raise ValueError(
            "{}: the {} arm ({}) needs compute capability >= 8.0; only the codegen and folded arms run on this GPU "
            "(roadmap 1.2)".format(tier, backend, library)
        )
    if backend == "triton":
        if major != 7 or environ.get(TRITON_SM70_OVERRIDE) != "1":
            raise ValueError(
                "{}: Triton needs compute capability >= 8.0 and the triton backend falls back to folded on this GPU; "
                "measure codegen or folded{}".format(
                    tier, ", or set {}=1 for the experimental Triton path".format(TRITON_SM70_OVERRIDE) if major == 7 else ""
                )
            )
        return "{}: experimental triton arm ({}=1)".format(tier, TRITON_SM70_OVERRIDE)
    return None


class ConvHandle:
    """Provenance of a conv workload for ``child``: requested backend, implementation and executed path.

    ``selected`` returns ``conv.selected_backend`` (backend="fastest"), ``kernel`` the Triton kernel configuration
    record (`triton_record`); both are ``None`` where the arm or the source tree has none.
    """

    def __init__(
        self,
        backend,
        implementation,
        last_impl,
        last_impl_source,
        details,
        graph_module=None,
        fallback=None,
        selected=None,
        kernel=None,
    ):
        self.backend = backend
        self.implementation = implementation
        self.last_impl_source = last_impl_source
        self.details = details
        self._last_impl = last_impl
        self._fallback = fallback
        self._selected = selected
        self._kernel = kernel
        # Recorded in generated_graph.txt exactly like the module of the other families.
        self._compiled_main_left_right = graph_module

    def last_impl(self):
        return self._last_impl()

    def fallback_reason(self):
        """Why the backend ran another implementation (``conv.fallback_reason``; ``None`` if not exposed)."""
        if self._fallback is None:
            return None
        value = self._fallback()
        return None if value is None else str(value)

    def selected_backend(self):
        """``conv.selected_backend`` (the backend that backend="fastest" chose; ``None`` if not exposed or unset)."""
        if self._selected is None:
            return None
        value = self._selected()
        return None if value is None else str(value)

    def kernel_config(self):
        """The Triton kernel configuration actually used (`triton_record`), ``None`` for arms without Triton."""
        return None if self._kernel is None else self._kernel()


def triton_record(conv, ir):
    """Per-operator Triton configuration of a conv module: ``conv.triton_config`` and the kernel ``variant``.

    ``conv.triton_config`` (the selected tiles, from the tuning cache or the architecture defaults) is recorded where
    the source tree exposes it; the variant string of ``e3nn.kernels.backends.triton.launch.variant`` encodes the
    configuration and the generated sources. Failures are recorded, never raised: the record is provenance.
    """
    record = {}
    if hasattr(type(conv), "triton_config") or "triton_config" in getattr(conv, "__dict__", {}):
        try:
            record["triton_config"] = jsonable(conv.triton_config)
        except Exception as error:  # provenance only
            record["triton_config_error"] = repr(error)
    try:
        pkg = conv.__class__.__module__.split(".", 1)[0]
        if pkg not in ("te3nn", "e3nn"):
            pkg = "te3nn"
        launch = importlib.import_module(pkg + ".kernels.backends.triton.launch")

        record["variant"] = str(launch.variant(ir))
    except Exception as error:  # no triton, or a tree whose variant has another signature
        record["variant_error"] = repr(error)
    return record


def make_te3nn_conv(o3, backend, problem, device, dtype, edge_src, edge_dst, num_nodes):
    """``(apply, front-end tensor product, handle)`` for the T-e3nn backends codegen, folded and triton."""
    irreps_in1, irreps_in2, irreps_out, instructions = problem
    if backend == "codegen" and not hasattr(o3, "TensorProductConv"):
        # Source trees without o3.TensorProductConv (the v1.0 baseline): CodegenRunner's gather -> TP -> index_add.
        tp = o3.TensorProduct(irreps_in1, irreps_in2, irreps_out, instructions, shared_weights=False, internal_weights=False)
        tp = tp.to(device=device, dtype=dtype)

        def inline(x, edge_attr, weight):
            edge = tp(x.index_select(0, edge_src), edge_attr, weight)
            return edge.new_zeros((num_nodes, edge.shape[-1])).index_add(0, edge_dst, edge)

        graph_module = getattr(tp, "_compiled_main_left_right", None)
        details = {"resolved_backend": "codegen"}
        return inline, tp, ConvHandle(backend, "inline-v1-reference", lambda: "codegen", "inline", details, graph_module)
    try:
        conv = o3.TensorProductConv(
            irreps_in1, irreps_in2, irreps_out, instructions, shared_weights=False, internal_weights=False, backend=backend
        )
    except (AttributeError, ImportError, NotImplementedError, RuntimeError, ValueError) as error:
        raise ValueError("--backend {} is unavailable in this e3nn source tree: {}".format(backend, error)) from error
    conv = conv.to(device=device, dtype=dtype)
    pkg = getattr(o3, "__name__", "te3nn.o3").split(".", 1)[0]
    if pkg not in ("te3nn", "e3nn"):
        pkg = "te3nn"
    Graph = importlib.import_module(pkg + ".kernels").Graph
    lower_tensor_product = importlib.import_module(pkg + ".kernels.ir").lower_tensor_product

    graph = Graph(edge_src, edge_dst, num_nodes)  # CSR views are built lazily on first use and then reused

    def apply(x, edge_attr, weight):
        return conv(x, edge_attr, weight, graph=graph)

    exposes = hasattr(conv, "last_impl")

    def last_impl():
        return conv.last_impl if exposes else conv.backend

    def fallback_reason():
        return getattr(conv, "fallback_reason", None)  # absent in trees without the capability gate

    def selected_backend():
        return getattr(conv, "selected_backend", None)  # backend="fastest" (absent in trees without it)

    ir = lower_tensor_product(conv.tp)
    details = {"resolved_backend": conv.backend, "ir_key": ir.key}
    kernel = None
    if backend in TUNED_BACKENDS:
        scaled = ir.with_scale(getattr(conv, "edge_scale", 1.0)) if hasattr(ir, "with_scale") else ir

        def kernel_record():
            return triton_record(conv, scaled)

        kernel = kernel_record

    graph_module = getattr(conv.tp, "_compiled_main_left_right", None) if conv.backend == "codegen" else None
    source = "conv.last_impl" if exposes else "conv.backend"
    handle = ConvHandle(
        backend,
        "o3.TensorProductConv",
        last_impl,
        source,
        details,
        graph_module,
        fallback_reason,
        selected=selected_backend,
        kernel=kernel,
    )
    return apply, conv.tp, handle


def digest_tensor(tensor):
    """sha256 of a CPU tensor's bytes without copying them (large edge weights)."""
    return hashlib.sha256(tensor.contiguous().numpy()).hexdigest()


def make_product(args, torch, o3, adapters, options, dtype, device):
    """Build the requested product and bind the graph for convolution workloads."""
    family, backend = args.family, options["backend"]
    graphs = importlib.import_module(ADAPTER_PACKAGE + "._spingnn_problems")
    graph = None if family == O3_TP_FAMILY else graphs.benchmark_graph(options["graph"])
    if family == CONV_FAMILY:
        problem = graphs.spingnn_layer(options["layer"], options["num_features"], options["lmax"])
    else:
        problems = importlib.import_module(ADAPTER_PACKAGE + "._o3_problems")
        shape = (options["num_features"], options["lmax"])
        if family == O3_CONV_FAMILY:
            problem = problems.conv_o3(*shape)
        elif family == O3_TP_FAMILY:
            problem = problems.tp_o3(*shape, options["case"][3:], options["mul2"])
        else:
            problem = problems.conv_nosoc(*shape, options["lam_max"], options["truncate"])
    order = max(3 if args.workload == "triple-backward" else 2, getattr(args, "verification_order", None) or 2)
    if family == O3_TP_FAMILY:
        if backend in ("luna", "oeq", "oeq-nondet"):
            apply = adapters.create_tp(backend, *problem, dtype, device, shared_weights=options["shared_weights"], order=order)
            tp = None
        elif backend in ("codegen", "triton"):
            # Older frozen trees still provide the codegen reference without a backend keyword.
            kwargs = {"backend": backend} if backend == "triton" else adapters.codegen_tp_kwargs(o3)
            tp = o3.TensorProduct(*problem, shared_weights=options["shared_weights"], internal_weights=False, **kwargs)
            apply = tp.to(device=device, dtype=dtype)
            details = {"resolved_backend": backend}
            handle = ConvHandle(
                backend,
                "o3.TensorProduct",
                lambda: getattr(tp, "last_impl", "codegen"),
                "tp.last_impl" if backend == "triton" else "module",
                details,
                tp._compiled_main_left_right if backend == "codegen" else None,
                fallback=lambda: getattr(tp, "fallback_reason", None),
            )
        else:
            raise adapters.AdapterUnavailable("{} exposes convolution kernels only for this source tree".format(backend))
    else:
        edges = (graph["src"].to(device), graph["dst"].to(device), graph["num_nodes"])
        if backend in ("luna", "oeq", "oeq-nondet"):
            if family == NOSOC_CONV_FAMILY:
                raise adapters.AdapterUnavailable("{} cannot represent decoupled O(3) lattice and spin irreps".format(backend))
            apply = adapters.create(backend, *problem, dtype, device, *edges, order=order)
            tp = None
        else:
            apply, tp, handle = make_te3nn_conv(o3, backend, problem, device, dtype, *edges)
    if tp is None:
        front_end = apply.front_end
        handle = ConvHandle(
            backend, "adapter:" + backend, lambda: apply.last_impl, "adapter", dict(apply.info, resolved_backend=backend)
        )
    else:
        front_end = {
            "irreps_in1": str(tp.irreps_in1),
            "irreps_in2": str(tp.irreps_in2),
            "irreps_out": str(tp.irreps_out),
            "instructions": [list(ins) for ins in tp.instructions],
            "weight_numel": tp.weight_numel,
        }
    return apply, handle, front_end, graph, tuple(irreps.dim for irreps in problem[:3])


def make_conv_workload(args, torch, o3):
    """Named tensor product or convolution on fixed-seed inputs.

    Arms of a comparison differ by ``--backend`` (and possibly the source tree) only: the backend stays out of the
    workload description, which is identical for all backends, and is reported in ``report["conv"]``.
    """
    options = conv_options(args)
    adapters = load_adapters()
    adapter_files = adapters.source_digests()
    dtype = getattr(torch, args.dtype)
    device = torch.device(args.device)
    apply, handle, front_end, graph, (dim_in1, dim_in2, dim_out) = make_product(
        args, torch, o3, adapters, options, dtype, device
    )
    num_items = options["batch"] if graph is None else graph["stats"]["num_edges"]
    num_rows = num_items if graph is None else graph["num_nodes"]
    weight_numel = front_end["weight_numel"]
    weight_shape = (weight_numel,) if options.get("shared_weights", False) else (num_items, weight_numel)
    # Unshared UVW can require more weight bytes than GPU capacity before any intermediates are allocated.
    if device.type == "cuda":
        weight_elements = weight_numel if len(weight_shape) == 1 else num_items * weight_numel
        weight_bytes = weight_elements * torch.empty((), dtype=dtype, device="cpu").element_size()
        if weight_bytes > torch.cuda.get_device_properties(device).total_memory:
            raise torch.OutOfMemoryError("CUDA out of memory: benchmark weights alone require {} bytes".format(weight_bytes))
        # The benchmark returns a dense dw for every derivative workload. Third order also
        # keeps the seeded weight cotangent and d2w alive when it returns d3w.
        weight_copies = {"inference": 1, "backward": 2, "double-backward": 2, "triple-backward": 4}[args.workload]
        if weight_bytes * weight_copies > torch.cuda.get_device_properties(device).total_memory:
            raise torch.OutOfMemoryError(
                "CUDA out of memory: live weight-sized tensors alone require at least {} bytes".format(
                    weight_bytes * weight_copies
                )
            )
    # A private CPU generator makes inputs/weights independent of construction RNG use.
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    hashes = {}

    def random(name, shape, grad=False):
        tensor = torch.randn(shape, dtype=dtype, generator=generator)
        hashes[name] = {"sha256": digest_tensor(tensor), "shape": list(shape)}
        return tensor.to(device).requires_grad_(grad)

    grad = args.workload != "inference"
    shared_tensor_digest = None
    if getattr(args, "tensor_input", None):
        with torch.serialization.safe_globals([slice]):
            bundle = torch.load(args.tensor_input, map_location="cpu", weights_only=True)

        def canonical_front(front):
            result = {k: front[k] for k in ("instructions", "weight_numel")}
            for key in ("irreps_in1", "irreps_in2", "irreps_out"):
                blocks = front[key]
                if not isinstance(blocks, str):
                    blocks = [(m, tuple(ir)) for m, ir in blocks]
                result[key] = [[int(m), [int(ir.l), int(ir.p)]] for m, ir in o3.Irreps(blocks)]
            return result

        neutral_front = canonical_front(front_end)
        expected_problem = {
            "family": args.family,
            "case": options["case"],
            "batch": options["batch"],
            "num_features": options["num_features"],
            "lmax": options["lmax"],
            "mul2": options["mul2"],
            "shared_weights": front_end.get("shared_weights", options["shared_weights"]),
            "dtype": args.dtype,
            "front_end": neutral_front,
        }
        stored = bundle["problem"]
        if dict(stored, front_end=canonical_front(stored["front_end"])) != expected_problem:
            raise ValueError("shared TP fixture problem identity differs from active front end")
        tensor_hashes = {name: digest_tensor(value) for name, value in bundle["tensors"].items()}
        if tensor_hashes != bundle.get("tensor_sha256"):
            raise ValueError("shared TP fixture tensor digest mismatch")
        required = {"input1", "input2", "weight", "output_cotangent"}
        if set(bundle["tensors"]) != required:
            raise ValueError("shared TP fixture tensor keys differ from the contract")
        from benchmarks.h100_suite.audit_utils import tp_fixture_digest

        identity = digest_json(stored)
        content = tp_fixture_digest(bundle)
        if bundle["problem_identity_sha256"] != identity or bundle["fixture_sha256"] != content:
            raise ValueError("shared TP bundle checksum mismatch")
        x = bundle["tensors"]["input1"].to(device).requires_grad_(grad)
        y = bundle["tensors"]["input2"].to(device).requires_grad_(grad)
        w = bundle["tensors"]["weight"].to(device).requires_grad_(grad)
        cotangent = bundle["tensors"]["output_cotangent"].to(device) if grad else None
        hashes = {key: {"sha256": value, "shape": list(bundle["tensors"][key].shape)} for key, value in tensor_hashes.items()}
        shared_tensor_digest = digest_file(args.tensor_input)
    else:
        x = random("input1", (num_rows, dim_in1), grad)
        y = random("input2", (num_items, dim_in2), grad)
        w = random("weight", weight_shape, grad)
        cotangent = random("output_cotangent", (num_rows, dim_out)) if grad else None
    variables = [x, y, w]
    higher = args.workload in ("double-backward", "triple-backward")
    targets = [random("force_target_{}".format(i), tuple(t.shape)) for i, t in enumerate(variables[:2])] if higher else []
    third = args.workload == "triple-backward"
    meta = [random("meta_cotangent_{}".format(i), tuple(t.shape)) for i, t in enumerate(variables)] if third else []
    problem_options = {key: value for key, value in options.items() if key not in ("backend", "graph", "tensor_input")}
    if args.family == CONV_FAMILY:
        problem_options["model"] = "spingnn-nequip-soc"
    description = {
        "family": args.family,
        "workload": args.workload,
        "seed": args.seed,
        "dtype": args.dtype,
        "problem": dict(
            front_end,
            num_paths=len(front_end["instructions"]),
            edge_scale=1.0,
            **problem_options,
        ),
        "adapter_files": adapter_files,
        "input_digests": hashes,
        "shared_tensor_fixture_sha256": shared_tensor_digest,
    }
    if graph is not None:
        description.update(graph=graph["stats"], graph_reuse="built_once_outside_timing")

    def detached(values):
        return tuple(value.detach() for value in values)

    def step():
        if args.workload == "inference":
            with torch.no_grad():
                return (apply(x, y, w).detach(),)
        output = apply(x, y, w)
        energy = (output.tanh() * cotangent).sum() / math.sqrt(max(output.numel(), 1))
        if args.workload == "backward":
            return (output.detach(),) + detached(torch.autograd.grad(energy, variables))
        forces = torch.autograd.grad(energy, variables[:2], create_graph=True)
        loss = sum((force - target).square().mean() for force, target in zip(forces, targets))
        if not third:
            return (output.detach(),) + detached(forces) + detached(torch.autograd.grad(loss, variables))
        second = torch.autograd.grad(loss, variables, create_graph=True)
        scale = math.sqrt(max(sum(value.numel() for value in second), 1))
        hessian = sum((value * c).sum() for value, c in zip(second, meta)) / scale
        return (output.detach(),) + detached(forces) + detached(second) + detached(torch.autograd.grad(hessian, variables))

    return handle, step, description


def jit_cache_states(control=None):
    """Path and state (``unset``/``absent``/``empty``/``populated``) of every JIT cache directory variable.

    With the run's ``control`` directory, each entry also records its ``scope``: ``process`` (private to this measured
    process), ``shared`` (inherited from the environment, e.g. the job caches) or ``default`` (variable unset: the
    library's own default location).
    """
    states = {}
    control = None if control is None else Path(control).resolve()
    for name in JIT_CACHE_VARIABLES:
        value = os.environ.get(name)
        if not value:
            states[name] = {"path": None, "state": "unset"}
            if control is not None:
                states[name]["scope"] = "default"
            continue
        path = Path(value)
        state = "absent" if not path.exists() else "populated" if any(path.iterdir()) else "empty"
        states[name] = {"path": str(path.resolve()), "state": state}
        if control is not None:
            states[name]["scope"] = "process" if control in path.resolve().parents else "shared"
    return states


def conv_runtime():
    """Environment facts of the conv family (identical for every arm run in one environment)."""
    adapters = load_adapters()
    libraries = {name: adapters.distribution_version(name) for name in ("triton", "LunaEquivariance", "openequivariance")}
    nvcc = shutil.which("nvcc")
    release = None
    if nvcc is not None:
        result = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=60)
        lines = [line for line in result.stdout.splitlines() if "release" in line]
        release = lines[-1].strip() if lines else None
    return {"libraries": libraries, "cuda_home": os.environ.get("CUDA_HOME"), "nvcc": release}


def conv_warmup(args, torch, step, start):
    """The conv family's warmup; returns the time of its first step (JIT compilation, lazily built CSR views)."""
    first = None
    for index in range(args.warmup):
        values = step()
        del values
        if index == 0:
            if args.device == "cuda":
                torch.cuda.synchronize()
            first = time.perf_counter() - start
    return first


_UNCHECKED = object()


def conv_report(
    args,
    handle,
    workload,
    impl_after_warmup,
    first_step_seconds,
    jit_caches,
    selection_after_warmup=_UNCHECKED,
    kernel_after_warmup=_UNCHECKED,
    **extra,
):
    """``report["conv"]``; rejects a run whose executed path changed or whose triton arm did not run Triton.

    ``selection_after_warmup`` and ``kernel_after_warmup`` (when given) are ``conv.selected_backend`` and the Triton
    configuration record after the warmup: the run fails if either changed during measurement (a backend selection or
    a configuration change inside the timed blocks). ``extra`` (``jit_cache_policy``, ``experimental``,
    ``setup_allocator``) is recorded as given.
    """
    last_impl = handle.last_impl()
    fallback_reason = handle.fallback_reason()
    selected = handle.selected_backend()
    kernel = handle.kernel_config()
    if last_impl != impl_after_warmup:
        raise ValueError("Conv execution path changed during measurement: {!r} -> {!r}".format(impl_after_warmup, last_impl))
    if selection_after_warmup is not _UNCHECKED and selected != selection_after_warmup:
        raise ValueError(
            "Conv backend selection changed during measurement: {!r} -> {!r}".format(selection_after_warmup, selected)
        )
    if kernel_after_warmup is not _UNCHECKED and kernel != kernel_after_warmup:
        raise ValueError(
            "Triton kernel configuration changed during measurement: {} -> {}".format(
                json.dumps(kernel_after_warmup, sort_keys=True), json.dumps(kernel, sort_keys=True)
            )
        )
    if args.device == "cuda" and handle.backend == "triton" and last_impl != "triton":
        raise ValueError(
            "The triton backend did not execute Triton kernels on CUDA (last_impl={!r}, fallback_reason={!r})".format(
                last_impl, fallback_reason
            )
        )
    if load_adapters().source_digests() != workload["adapter_files"]:
        raise ValueError("Adapter source changed during run")
    return dict(
        handle.details,
        backend=handle.backend,
        implementation=handle.implementation,
        last_impl=last_impl,
        last_impl_source=handle.last_impl_source,
        fallback_reason=fallback_reason,
        selected_backend=selected,
        triton=kernel,
        informational=handle.backend in INFORMATIONAL_BACKENDS,
        first_step_seconds=first_step_seconds,
        jit_caches=jit_caches,
        **extra,
    )


def child(args):
    before = validate_source(args.source_root, args.manifest)
    pkg = _package_name(args.source_root)
    if any(name == pkg or name.startswith(pkg + ".") for name in sys.modules):
        raise ValueError("{} was imported before source activation".format(pkg))
    sys.path.insert(0, str(args.source_root.resolve()))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    conv = args.family in BACKEND_FAMILIES
    jit_caches = jit_cache_states(args.control) if conv else None  # before anything can populate them
    import torch

    pkg_mod = importlib.import_module(pkg)
    o3 = importlib.import_module(pkg + ".o3")

    assert_imports(args.source_root)
    if not torch.__version__.startswith("2.11."):
        raise ValueError("This measurement protocol requires pinned torch 2.11")
    torch.set_num_threads(1)
    torch.set_default_dtype(getattr(torch, args.dtype))
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    runtime = {
        "python": sys.version,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "e3nn": pkg_mod.__version__,
        "deterministic_algorithms": True,
        "tf32": False,
        "numerical_env": {k: os.environ.get(k) for k in ("NVIDIA_TF32_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG")},
        "float32_matmul_precision": "highest",
        "threads": torch.get_num_threads(),
    }
    if conv:
        runtime.update(conv_runtime())
    gpu_uuid = None
    if args.device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("Exactly one visible CUDA device is required")
        torch.cuda.set_device(0)
        prop = torch.cuda.get_device_properties(0)
        if os.environ.get("GPU_TYPE") and not gpu_name_matches(os.environ["GPU_TYPE"], prop.name):
            raise ValueError(
                "Allocated GPU name disagrees with GPU_TYPE: {!r} is not {}".format(prop.name, os.environ["GPU_TYPE"])
            )
        if conv:
            runtime["tuned_on"] = check_tune_device(prop.name)
        gpu_uuid = normalize_gpu_uuid(str(prop.uuid))
        runtime["gpu"] = {
            "uuid": gpu_uuid,
            "uuid_raw": str(prop.uuid),
            "name": prop.name,
            "capability": [prop.major, prop.minor],
            "total_memory": prop.total_memory,
        }
    # Tier-3 arms fail here, before any construction, with the reason (roadmap 1.2).
    experimental = conv_tier_policy(args.backend, (prop.major, prop.minor)) if conv and args.device == "cuda" else None
    setup_start = time.perf_counter()
    module, step, workload = make_workload(args, torch, o3)
    if args.device == "cuda":
        torch.cuda.synchronize()
    setup_seconds = time.perf_counter() - setup_start
    setup_allocator = None
    if conv and args.device == "cuda":
        # Construction (adapter verification included) stays out of the cold allocator peaks; its footprint is kept.
        setup_allocator = allocator(torch, args.device)
        torch.cuda.reset_peak_memory_stats()
    handshake(args.control, "cold", gpu_uuid)
    warmup_start = time.perf_counter()
    if conv:
        first_step_seconds = conv_warmup(args, torch, step, warmup_start)
    else:
        for _ in range(args.warmup):
            values = step()
            del values
    if args.device == "cuda":
        torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - warmup_start
    impl_after_warmup = module.last_impl() if conv else None
    # backend="fastest" selects at its first forward and Triton configurations resolve at first use: both inside the
    # warmup; neither may change in the timed blocks (conv_report).
    selection_after_warmup = module.selected_backend() if conv else None
    kernel_after_warmup = module.kernel_config() if conv else None
    cold_allocator = allocator(torch, args.device)
    handshake(args.control, "steady", gpu_uuid)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    blocks = []
    if args.mode == "profile":
        activities = [torch.profiler.ProfilerActivity.CPU]
        if args.device == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities, record_shapes=True, profile_memory=True) as profile:
            for _ in range(args.profile_steps):
                values = step()
                del values
            if args.device == "cuda":
                torch.cuda.synchronize()
        profile.export_chrome_trace(str(args.control / "trace.json"))
        (args.control / "profile.txt").write_text(profile.key_averages().table(sort_by="self_cpu_time_total", row_limit=40))
    else:
        for index in range(args.blocks):
            if args.device == "cuda":
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                if args.family != O3_TP_FAMILY:
                    torch.cuda.synchronize()
                start.record()
            begin = time.perf_counter()
            for _ in range(args.steps):
                values = step()
                del values
            if args.device == "cuda":
                end.record()
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            blocks.append(
                {
                    "index": index,
                    "steps": args.steps,
                    "wall_seconds": elapsed,
                    "cuda_seconds": start.elapsed_time(end) / 1000 if args.device == "cuda" else None,
                }
            )
    steady_allocator = allocator(torch, args.device)
    handshake(args.control, "complete", gpu_uuid)
    values = step()
    names = CONV_TENSOR_LABELS.get(args.workload, ()) if conv else ()
    failed = {
        names[i] if i < len(names) else f"output_{i}": int((~torch.isfinite(v)).sum())
        for i, v in enumerate(values)
        if not torch.isfinite(v).all()
    }
    numerical = {
        "finite": not failed,
        "nonfinite_count": sum(failed.values()),
        "failed_tensors": failed,
        "tensor_shapes": [list(value.shape) for value in values],
        "l2_norms": [finite_or_none(value.double().norm()) for value in values],
    }
    if args.tensor_output:
        if args.tensor_output.exists():
            raise FileExistsError(str(args.tensor_output))
        torch.save(tuple(value.cpu() for value in values), args.tensor_output)
        numerical["artifact"] = {"path": str(args.tensor_output.resolve()), "sha256": digest_file(args.tensor_output)}
    repeat_evidence = {}
    if getattr(args, "tensor_input", None):
        first = [digest_tensor(value.detach().cpu()) for value in values]
        second = [digest_tensor(value.detach().cpu()) for value in step()]
        repeat_evidence = {
            "repeat_output_sha256": [first, second],
            "deterministic_bytes": first == second,
            "determinism_status": "PASS" if first == second else "FAIL",
            "timing_status": "CPU_SMOKE_ONLY"
            if args.device == "cpu"
            else "RECORDED"
            if blocks and all(b["cuda_seconds"] > 0 for b in blocks)
            else "HOLD",
        }
    del values
    loaded = assert_imports(args.source_root)
    after = validate_source(args.source_root, args.manifest)
    if before != after:
        raise ValueError("Source identity changed during run")
    graph = getattr(module, "_compiled_main_left_right", None)
    (args.control / "generated_graph.txt").write_text(str(getattr(graph, "code", graph)))
    record = {
        **repeat_evidence,
        "schema": SCHEMA,
        "status": "FAIL" if failed else "RECORDED",
        **({"accuracy_status": "FAIL"} if failed else {}),
        "passed": False,
        "source": before,
        "imports": loaded,
        "runtime": runtime,
        "workload": workload,
        "workload_sha256": digest_json(workload),
        "pid": os.getpid(),
        "mode": args.mode,
        "warmup": args.warmup,
        "blocks": blocks,
        **(
            {"timing_protocol": "block_elapsed_per_step", "steps": args.steps}
            if args.family == O3_TP_FAMILY and args.mode != "profile"
            else {}
        ),
        "setup_seconds": setup_seconds,
        "warmup_seconds": warmup_seconds,
        "cold_allocator": cold_allocator,
        "steady_allocator": steady_allocator,
        "numerical": numerical,
    }
    if conv:
        record["conv"] = conv_report(
            args,
            module,
            workload,
            impl_after_warmup,
            first_step_seconds,
            jit_caches,
            selection_after_warmup=selection_after_warmup,
            kernel_after_warmup=kernel_after_warmup,
            jit_cache_policy=args.jit_caches,
            experimental=experimental,
            setup_allocator=setup_allocator,
        )
    write_json(args.control / "child.json", record)


def allocator(torch, device):
    if device != "cuda":
        return None
    return {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def summarize_samples(samples, phase):
    values = [sample for sample in samples if sample["phase"] == phase]
    if not values:
        raise ValueError("Missing memory samples for " + phase)
    result = {
        "samples": len(values),
        "host_peak_bytes": max(v["VmRSS"] for v in values),
        "host_median_bytes": statistics.median(v["VmRSS"] for v in values),
        "host_hwm_bytes": max(v["VmHWM"] for v in values),
    }
    if "gpu_bytes" in values[0]:
        result.update(
            gpu_peak_bytes=max(v["gpu_bytes"] for v in values),
            gpu_median_bytes=statistics.median(v["gpu_bytes"] for v in values),
        )
    return result


def run(args):
    validate_source(args.source_root, args.manifest)
    if args.device == "cuda" and any(row["pid"] == os.getpid() for row in gpu_rows()):
        raise ValueError("Measurement controller already owns a CUDA context")
    args.output.mkdir(parents=True, exist_ok=False)
    control = args.output.resolve()
    command = [sys.executable, str(Path(__file__).resolve()), "_child", "--control", str(control)]
    for name in (
        "source_root",
        "manifest",
        "family",
        "batch",
        "mul",
        "ell",
        "outputs",
        "weights",
        "workload",
        "seed",
        "dtype",
        "device",
        "mode",
        "warmup",
        "blocks",
        "steps",
        "profile_steps",
    ):
        command.extend(["--" + name.replace("_", "-"), str(getattr(args, name))])
    operator = args.family in BACKEND_FAMILIES
    if operator:
        options = conv_options(args)
        options.pop("batch", None)  # emitted with the common options above
        command.extend(option_arguments(options))
        if getattr(args, "verification_order", None) is not None:
            command.extend(["--verification-order", str(args.verification_order)])
        command.extend(["--jit-caches", args.jit_caches])
    if args.alias_inputs:
        command.append("--alias-inputs")
    if args.tensor_output:
        command.extend(["--tensor-output", str(args.tensor_output.resolve())])
    suite = Path(__file__).resolve().parent / "h100_suite"
    sys.path.insert(0, str(suite))
    try:
        from audit_utils import benchmark_env
    finally:
        sys.path.pop(0)
    environment = benchmark_env(os.environ)
    if not operator:
        environment["TORCHINDUCTOR_CACHE_DIR"] = str(control / "inductor")
        environment["TRITON_CACHE_DIR"] = str(control / "triton")
    elif args.jit_caches == "isolated":
        # Every JIT cache private to this process: Triton, Inductor, generated sources and the library extensions.
        for name, folder in CONV_CACHE_FOLDERS.items():
            environment[name] = str(control / folder)
    # Operators with "shared" caches keep the environment's (job) caches; compilation stays in the warmup.
    environment["OMP_NUM_THREADS"] = "1"
    # The tuning cache is configuration, not a JIT cache: every policy keeps it, and it must not change during the run.
    tuning = tuning_record(environment) if operator else None
    samples, errors, sampling_errors, identity = [], [], [], None
    started = time.monotonic()
    with (control / "stdout.log").open("w") as stdout, (control / "stderr.log").open("w") as stderr:
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=environment)
        try:
            identity = process_identity(child_proc_pid(process.pid))
            complete = False
            while process.poll() is None:
                if time.monotonic() - started > args.timeout:
                    raise TimeoutError("Measurement child exceeded deadline")
                phase_file = control / "phase.json"
                if phase_file.exists() and not complete:
                    phase = json.loads(phase_file.read_text())
                    sample = sample_process(identity, phase["uuid"])
                    # The completion handshake closes the window before CUDA teardown.
                    sample["phase"] = "steady" if phase["phase"] == "complete" else phase["phase"]
                    samples.append(sample)
                    write_json(control / "ack.json", {"phase": phase["phase"]}, replace=True)
                    complete = phase["phase"] == "complete"
                time.sleep(args.sample_interval)
            if process.returncode != 0:
                raise RuntimeError("Child exited with status {}".format(process.returncode))
            if not complete:
                raise ValueError("Child did not close the measurement window")
        except Exception as error:
            errors.append(str(error))
            if isinstance(error, GPUProcessEvidenceError):
                sampling_errors.append(error.diagnostics)
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    if tuning is not None:
        changed = tuning_change(tuning, tuning_record(environment))
        if changed is not None:
            errors.append(changed)
    write_json(control / "samples.json", samples)
    report = {
        "schema": SCHEMA,
        "status": "INVALID",
        "passed": False,
        "run_complete": False,
        "run_id": str(uuid.uuid4()),
        "process": identity,
        "errors": errors,
        "sampling_errors": sampling_errors,
        "returncode": process.returncode,
        "allocation": os.environ.get("SLURM_JOB_ID"),
        "hostname": os.uname().nodename,
        "controller_pid": os.getpid(),
        "command": command,
        "driver_sha256": digest_file(__file__),
        "started_monotonic_ns": int(started * 1e9),
        "finished_monotonic_ns": time.monotonic_ns(),
        "measurement": {
            "sample_interval_seconds": args.sample_interval,
            "timing": "synchronized_wall_and_cuda_event",
            "sampler": "independent_parent_process",
        },
    }
    if operator:
        report["measurement"]["jit_caches"] = args.jit_caches  # part of the paired signature of compare-pairs
        report["measurement"]["tuning"] = tuning  # both arms of a pair must use the same (frozen) configurations
    if not errors:
        report.update(json.loads((control / "child.json").read_text()))
        report.update(
            run_complete=True,
            memory={
                "scope": "child_pid_and_uuid",
                "window": "post_setup_through_measurement",
                "cold": summarize_samples(samples, "cold"),
                "steady": summarize_samples(samples, "steady"),
                "samples_sha256": digest_file(control / "samples.json"),
            },
        )
    write_json(control / "report.json", report)
    print(json.dumps({"report": str(control / "report.json"), "status": report["status"]}))
    if errors:
        raise RuntimeError("; ".join(errors))


def finite_or_none(value):
    value = float(value)
    return value if math.isfinite(value) else None


def tensor_errors(torch, baseline, candidate, tolerance):
    """Error magnitudes of one compared tensor against the ``assert_close`` bound ``atol + rtol |baseline|``."""
    row = {"shape": list(baseline.shape), "numel": baseline.numel(), **tolerance}
    if candidate.shape != baseline.shape:
        return dict(row, passed=False, candidate_shape=list(candidate.shape))
    expected, actual = baseline.double(), candidate.double()
    difference = (actual - expected).abs()
    finite = torch.isfinite(difference)
    row["nonfinite_count"] = int((~finite).sum())
    within = finite & (difference <= tolerance["atol"] + tolerance["rtol"] * expected.abs())
    nonzero = expected != 0
    largest = float(difference.max()) if difference.numel() else 0.0
    scale = float(expected.abs().max()) if expected.numel() else 0.0
    relative = float((difference[nonzero] / expected.abs()[nonzero]).max()) if bool(nonzero.any()) else 0.0
    return dict(
        row,
        passed=bool(within.all()),
        mismatched=int((~within).sum()),
        max_abs_error=finite_or_none(largest),
        max_rel_error=finite_or_none(relative),
        normwise_rel_error=finite_or_none(largest / scale) if scale > 0 else finite_or_none(largest),
        reference_max_abs=finite_or_none(scale),
    )


def write_tensor_diagnostics(torch, path, reports, tensors):
    """``compare-tensors --diagnostics``: per-tensor error magnitudes, written before the gate asserts (pass or fail).

    Nothing is written when the comparison is invalid (mismatched dtypes): that is not a numerical result.
    """
    workload = reports[0]["workload"]
    family = workload.get("family")
    labels = CONV_TENSOR_LABELS.get(workload.get("workload")) if family in BACKEND_FAMILIES else None
    if labels is not None and family == O3_TP_FAMILY:
        labels = tuple(label.replace("/x", "/input1").replace("/edge_attr", "/input2") for label in labels)
    if labels is None or len(labels) != len(tensors[0]):
        labels = ["tensor{}".format(index) for index in range(len(tensors[0]))]
    rows = []
    for label, baseline, candidate in zip(labels, *tensors):
        dtype = str(baseline.dtype)
        if dtype not in NUMERICAL_TOLERANCES or candidate.dtype != baseline.dtype:
            return None
        rows.append(dict(tensor_errors(torch, baseline, candidate, NUMERICAL_TOLERANCES[dtype]), tensor=label, dtype=dtype))
    failed = [row for row in rows if not row["passed"]]
    worst = max(failed or rows, key=lambda row: row.get("normwise_rel_error") or 0.0) if rows else None
    value = {
        "status": "NUMERICAL_FAIL" if failed else "NUMERICAL_PASS",
        "kind": "numerical_diagnostics",
        "tolerance": "explicit_dtype_tolerances_v1",
        "failed_tensors": [row["tensor"] for row in failed],
        "worst": worst,
        "tensors": rows,
        "comparator_sha256": digest_file(__file__),
    }
    write_json(path, value)
    return value


def compare_tensors(args):
    import torch

    reports = [json.loads(path.read_text()) for path in (args.baseline, args.candidate)]
    for report in reports:
        validate_report(report, formal=False)
    if reports[0]["workload"] != reports[1]["workload"] or reports[0]["runtime"] != reports[1]["runtime"]:
        raise ValueError("Numerical workload/runtime mismatch")
    tensors = []
    for report in reports:
        artifact = report["numerical"]["artifact"]
        if digest_file(artifact["path"]) != artifact["sha256"]:
            raise ValueError("Numerical artifact changed")
        tensors.append(torch.load(artifact["path"], map_location="cpu", weights_only=True))
    if len(tensors[0]) != len(tensors[1]):
        raise ValueError("Derivative participation mismatch")
    if getattr(args, "diagnostics", None) is not None:
        write_tensor_diagnostics(torch, args.diagnostics, reports, tensors)
    differences = []
    tolerances = []
    for baseline, candidate in zip(*tensors):
        dtype = str(baseline.dtype)
        if dtype not in NUMERICAL_TOLERANCES or candidate.dtype != baseline.dtype:
            raise ValueError("Numerical comparison requires matching float32 or float64 tensors")
        tolerance = NUMERICAL_TOLERANCES[dtype]
        torch.testing.assert_close(candidate, baseline, **tolerance)
        differences.append(float((candidate - baseline).abs().max()) if baseline.numel() else 0.0)
        tolerances.append({"dtype": dtype, **tolerance})
    write_json(
        args.output,
        {
            "status": "PASS",
            "kind": "numerical_only",
            "tolerance": "explicit_dtype_tolerances_v1",
            "tensor_tolerances": tolerances,
            "comparator_sha256": digest_file(__file__),
            "reports": [{"path": str(p.resolve()), "sha256": digest_file(p)} for p in (args.baseline, args.candidate)],
            "max_abs_differences": differences,
        },
    )


def validate_report(report, formal=True):
    if (
        report.get("schema") != SCHEMA
        or report.get("status") != "RECORDED"
        or report.get("passed") is not False
        or report.get("run_complete") is not True
        or report.get("errors")
        or report.get("returncode") != 0
        or report.get("mode") != "measure"
    ):
        raise ValueError("Incomplete or invalid measurement report")
    if report.get("workload_sha256") != digest_json(report["workload"]):
        raise ValueError("Workload digest mismatch")
    source = report["source"]
    if (
        source.get("tree_sha256") != digest_json(source["files"])
        or len(source["files"]) < 20
        or source.get("driver_sha256") != report.get("driver_sha256")
    ):
        raise ValueError("Incomplete source evidence")
    if not report["numerical"].get("finite"):
        raise ValueError("Missing finite numerical probe")
    if formal:
        if not report.get("allocation") or not report["runtime"].get("gpu", {}).get("uuid"):
            raise ValueError("Formal comparison requires a Slurm GPU allocation")
        if report["warmup"] < 20 or len(report["blocks"]) < 5 or any(b["steps"] < 200 for b in report["blocks"]):
            raise ValueError("Insufficient warmup or measured work")
        if report["workload"].get("family") in BACKEND_FAMILIES:
            validate_tuning(report.get("measurement", {}).get("tuning"))
    for block in report["blocks"]:
        if block["wall_seconds"] <= 0 or not math.isfinite(block["wall_seconds"]):
            raise ValueError("Invalid timing")
    if report["process"]["pid"] != report["pid"] or report["memory"]["scope"] != "child_pid_and_uuid":
        raise ValueError("Memory process identity mismatch")
    if report["finished_monotonic_ns"] <= report["started_monotonic_ns"]:
        raise ValueError("Invalid execution time window")


def validate_tuning(tuning):
    """Formal conv evidence never tunes in a measured process and reads only an explicit (frozen) tuning cache."""
    if not isinstance(tuning, dict) or "autotune" not in tuning or "cache_sha256" not in tuning:
        raise ValueError(
            "Formal conv measurement without a tuning record: the report predates P3a; regenerate the frozen tree, its "
            "manifest and the plan with this driver and measure again"
        )
    if tuning["autotune"] not in FORMAL_AUTOTUNE_MODES:
        raise ValueError(
            "Formal conv measurement with {}={!r}: tuning inside a measured process; pre-tune and freeze the "
            "configurations (cluster/matrix.py tune, freeze-tune) and measure with {}=cache".format(
                AUTOTUNE_VARIABLE, tuning["autotune"], AUTOTUNE_VARIABLE
            )
        )
    if tuning["autotune"] == "cache" and tuning.get("tune_dir_source") != "environment":
        raise ValueError(
            "Formal conv measurement in cache mode without an explicit {} (the library default directory is not a "
            "frozen cache)".format(TUNE_DIR_VARIABLE)
        )


def per_step_wall(report):
    return statistics.median(block["wall_seconds"] / block["steps"] for block in report["blocks"])


def compare_pairs(args):
    """Consume ordered A/B records; collection alone never implies acceptance."""
    protocol = json.loads(args.pairs.read_text())
    pairs = protocol["pairs"]
    if len(pairs) < 5:
        raise ValueError("At least five independent pairs are required")
    identities, ratios, sources, common = set(), [], {}, None
    bindings = []
    conv_arms = {}  # conv-uvu-soc arms differ by backend: each arm must keep one backend and execution path
    tunings = []  # conv-uvu-soc: one tuning record (mode and frozen cache) for every report of both arms
    previous_end = 0
    for index, pair in enumerate(pairs):
        expected_order = ["baseline", "candidate"] if index % 2 == 0 else ["candidate", "baseline"]
        if pair.get("order") != expected_order:
            raise ValueError("Pairs must alternate AB/BA")
        reports = {}
        for arm in expected_order:
            path = Path(pair[arm])
            report = json.loads(path.read_text())
            validate_report(report)
            if report["started_monotonic_ns"] <= previous_end:
                raise ValueError("Declared AB/BA order disagrees with execution windows")
            previous_end = report["finished_monotonic_ns"]
            samples_path = path.parent / "samples.json"
            if digest_file(samples_path) != report["memory"]["samples_sha256"]:
                raise ValueError("Memory samples changed")
            samples = json.loads(samples_path.read_text())
            if any(
                sample["pid"] != report["pid"]
                or sample["start_ticks"] != report["process"]["start_ticks"]
                or sample.get("gpu_uuid") != report["runtime"]["gpu"]["uuid"]
                for sample in samples
            ):
                raise ValueError("Raw memory process/UUID identity mismatch")
            if any(summarize_samples(samples, phase) != report["memory"][phase] for phase in ("cold", "steady")):
                raise ValueError("Memory summary disagrees with raw samples")
            identity = (report["hostname"], report["process"]["pid"], report["process"]["start_ticks"])
            if identity in identities:
                raise ValueError("A process was reused across measurements")
            identities.add(identity)
            if "tuning" in report["measurement"]:
                if tunings and report["measurement"]["tuning"] != tunings[0]:
                    raise ValueError(
                        "Paired arms used different tuning configurations ({} mode, frozen cache): both arms must "
                        "run with the same frozen tuning cache".format(AUTOTUNE_VARIABLE)
                    )
                tunings.append(report["measurement"]["tuning"])
            signature = (
                report["allocation"],
                report["hostname"],
                report["runtime"],
                report["workload"],
                report["warmup"],
                [block["steps"] for block in report["blocks"]],
                report["memory"]["window"],
                report["driver_sha256"],
                report["measurement"],
            )
            if common is not None and signature != common:
                raise ValueError("Paired allocation/runtime/workload mismatch")
            common = signature
            if arm in sources and sources[arm] != report["source"]:
                raise ValueError("Source drift within arm")
            sources[arm] = report["source"]
            if "conv" in report:
                backend = {key: report["conv"].get(key) for key in ("backend", "implementation", "last_impl")}
                # The selection of backend="fastest" and the per-operator Triton configuration are part of the arm.
                backend.update({key: report["conv"][key] for key in ("selected_backend", "triton") if key in report["conv"]})
                if conv_arms.setdefault(arm, backend) != backend:
                    raise ValueError("Conv backend drift within arm")
            reports[arm] = report
            bindings.append({"path": str(path.resolve()), "sha256": digest_file(path)})
        baseline, candidate = reports["baseline"], reports["candidate"]
        ratios.append(
            {
                "time": per_step_wall(candidate) / per_step_wall(baseline),
                "gpu": candidate["memory"]["steady"]["gpu_peak_bytes"] / baseline["memory"]["steady"]["gpu_peak_bytes"],
                "host": candidate["memory"]["steady"]["host_peak_bytes"] / baseline["memory"]["steady"]["host_peak_bytes"],
            }
        )
    medians = {key: statistics.median(row[key] for row in ratios) for key in ("time", "gpu", "host")}
    benefit = (
        medians["time"] <= 1 / 1.10
        and all(row["time"] < 1 for row in ratios)
        or medians["gpu"] <= 0.90
        and all(row["gpu"] < 1 for row in ratios)
    )
    accepted = benefit and all(value <= 1.05 for value in medians.values())
    result = {
        "status": "PERFORMANCE_PASS" if accepted else "PERFORMANCE_REJECTED",
        "passed": accepted,
        "requires_separate_numerical_acceptance": True,
        "median_ratios": medians,
        "pair_ratios": ratios,
        "reports": bindings,
    }
    if conv_arms:
        result["conv_arms"] = conv_arms
    if tunings:
        result["tuning"] = tunings[0]
    write_json(args.output, result)
    if not accepted:
        raise SystemExit(1)


def option_arguments(options):
    """Encode family options for a child command, including explicit boolean settings."""
    arguments = []
    for name, value in options.items():
        if value is None:
            continue
        flag = name.replace("_", "-")
        if isinstance(value, bool):
            arguments.append(("--" if value else "--no-") + flag)
        else:
            arguments.extend(["--" + flag, str(value)])
    return arguments


def add_workload(parser):
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--mul", type=int, default=32)
    parser.add_argument("--ell", type=int, default=2)
    parser.add_argument("--outputs", choices=("single", "all"), default="single")
    parser.add_argument("--weights", choices=("none", "shared", "unshared"), default="shared")
    parser.add_argument("--alias-inputs", action="store_true")
    parser.add_argument("--workload", choices=WORKLOADS, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--mode", choices=("measure", "profile"), default="measure")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--profile-steps", type=int, default=3)
    parser.add_argument("--tensor-output", type=Path)
    conv = parser.add_argument_group("named operators", "shape and backend options for " + ", ".join(BACKEND_FAMILIES))
    conv.add_argument("--backend", choices=BACKENDS)
    conv.add_argument("--num-features", type=int, help="channels per feature irrep (U)")
    conv.add_argument("--lmax", type=int, help="largest spatial degree")
    conv.add_argument("--layer", type=int, choices=(0, 1), help="SpinGNN interaction layer")
    conv.add_argument("--graph", choices=CONV_GRAPHS, help="fixed-seed graph (smoke: CPU tests only)")
    conv.add_argument("--case", choices=tuple(O3_CONV_CASES) + tuple(O3_TP_CASES))
    conv.add_argument("--mul2", type=int, choices=(1, 4), help="second input multiplicity for tp-uvu")
    conv.add_argument("--shared-weights", action="store_true", default=None, help="share tp-uvw weights across the batch")
    conv.add_argument("--no-shared-weights", action="store_false", dest="shared_weights", help="use per-sample weights")
    conv.add_argument("--lam-max", type=int, choices=(1, 2), help="largest spin degree for conv-uvu-nosoc")
    conv.add_argument("--truncate", action="store_true", default=None, help="keep only l + lam <= 3 for conv-uvu-nosoc")
    conv.add_argument("--no-truncate", action="store_false", dest="truncate", help="keep all lattice and spin products")
    conv.add_argument("--verification-order", type=int, choices=(2, 3), help="minimum derivative order of the external probe")
    conv.add_argument("--tensor-input", type=Path, help="frozen CPU inputs shared by all standalone TP arms")
    conv.add_argument(
        "--jit-caches",
        choices=CONV_JIT_CACHES,
        help="shared (default): keep the environment's JIT caches, e.g. the job caches, so later processes of a job "
        "reuse compiled kernels; isolated: private empty caches for every measured process",
    )


def validate_conv_args(parser, args):
    """Fill named-operator defaults and reject options that do not apply to the family."""
    family = args.family
    allowed = FAMILY_OPTIONS.get(family, ())
    if family in BACKEND_FAMILIES:
        allowed += ("jit_caches", "verification_order")
    flagged = [
        "--" + name.replace("_", "-")
        for name in CONV_OPTIONS + NEW_OPTIONS + ("jit_caches",)
        if getattr(args, name, None) is not None and name not in allowed
    ]
    if flagged:
        parser.error("{} do not apply to --family {}".format(", ".join(flagged), family))
    if family not in BACKEND_FAMILIES:
        if args.workload == "triple-backward":
            parser.error("triple-backward only applies to " + ", ".join(BACKEND_FAMILIES))
        return
    unused = [
        "--" + name.replace("_", "-")
        for name, default in GENERIC_DEFAULTS.items()
        if name not in allowed and getattr(args, name) != default
    ]
    if unused:
        parser.error("{} do not apply to --family {}".format(", ".join(unused), family))
    try:
        options = (
            {name: value if getattr(args, name) is None else getattr(args, name) for name, value in CONV_DEFAULTS.items()}
            if family == CONV_FAMILY
            else conv_options(args)
        )
    except ValueError as error:
        parser.error(str(error))
    error = problem_option_error(family, options)
    if error:
        parser.error(error)
    for name, value in options.items():
        setattr(args, name, value)
    if args.jit_caches is None:
        args.jit_caches = CONV_JIT_CACHES[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    snap = commands.add_parser("snapshot", help="Run on the submission host before freezing sources")
    snap.add_argument("--source-root", type=Path, required=True)
    snap.add_argument("--revision-root", type=Path, help="Originating T-e3nn Git checkout for an immutable source copy")
    snap.add_argument("--output", type=Path, required=True)
    snap.set_defaults(func=snapshot)
    measure = commands.add_parser("run")
    add_workload(measure)
    measure.add_argument("--output", type=Path, required=True)
    measure.add_argument("--sample-interval", type=float, default=0.2)
    measure.add_argument("--timeout", type=float, default=3600)
    measure.set_defaults(func=run)
    worker = commands.add_parser("_child", help=argparse.SUPPRESS)
    add_workload(worker)
    worker.add_argument("--control", type=Path, required=True)
    worker.set_defaults(func=child)
    tensors = commands.add_parser("compare-tensors")
    tensors.add_argument("--baseline", type=Path, required=True)
    tensors.add_argument("--candidate", type=Path, required=True)
    tensors.add_argument("--output", type=Path, required=True)
    tensors.add_argument(
        "--diagnostics", type=Path, help="also write per-tensor error magnitudes here, for failing comparisons too"
    )
    tensors.set_defaults(func=compare_tensors)
    pairs = commands.add_parser("compare-pairs")
    pairs.add_argument("--pairs", type=Path, required=True)
    pairs.add_argument("--output", type=Path, required=True)
    pairs.set_defaults(func=compare_pairs)
    args = parser.parse_args()
    if args.command in ("run", "_child"):
        if min(args.batch, args.mul, args.warmup, args.blocks, args.steps, args.profile_steps) < 1 or args.ell < 0:
            parser.error("Shapes and repetition counts must be positive")
        if args.family.startswith("tri-") and args.mul < 2:
            parser.error("Triangular workloads need mul >= 2; use uvuv for mul=1 controls")
        validate_conv_args(parser, args)
    args.func(args)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(2)
