"""Small provenance helpers shared by the Phase 1 benchmark launchers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import re
from pathlib import Path
import sys
import tempfile

EXPECTED_E3NN_VERSION = "0.5.0"
EXPECTED_E3NN_WHEEL_SHA256 = "c513cf00686204d958f9c44a997b211281ab9914ccb02224b5ce6bc6ab3446df"
EXPECTED_E3NN_TREE_SHA256 = "da22eb68e3b8a735ab19543a98589ad37cc88cecfe8112290c9999711af2e30a"
DEFAULT_UPSTREAM_PYTHON = Path(os.environ.get("TE3NN_UPSTREAM_PYTHON", sys.executable))
DEFAULT_UPSTREAM_WHEEL = Path(os.environ.get("TE3NN_UPSTREAM_WHEEL", "e3nn-0.5.0-py3-none-any.whl"))
_DIGEST_CACHE = {}


def benchmark_env(base):
    return dict(base, NVIDIA_TF32_OVERRIDE="0", CUBLAS_WORKSPACE_CONFIG=":4096:8")


def clean_benchmark_env(snapshot_root=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("TE3NN_") and k != "PYTHONPATH"}
    if snapshot_root is not None:
        env["PYTHONPATH"] = str(snapshot_root)
    return benchmark_env(env)


def numerical_env():
    return {name: os.environ.get(name) for name in ("NVIDIA_TF32_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG")}


def tensor_error(name, actual, expected, *, atol, rtol):
    import torch

    row = {"tensor": name, "passed": False, "max_abs_error": None, "nonfinite_count": 0,
           "numel": actual.numel()}
    if actual.shape != expected.shape:
        return dict(row, reason="shape mismatch")
    delta = (actual.detach().double() - expected.detach().double()).abs()
    row["nonfinite_count"] = int((~torch.isfinite(delta)).sum())
    if not row["nonfinite_count"]:
        row["max_abs_error"] = float(delta.max()) if delta.numel() else 0.0
        row["passed"] = bool((delta <= atol + rtol * expected.double().abs()).all())
    return row


def output_signature(values):
    return {name: {"shape": list(value.shape), "dtype": str(value.dtype),
                   "sha256": hashlib.sha256(value.detach().cpu().contiguous().numpy()).hexdigest()}
            for name, value in values.items()}


def mlip_inputs(model, workload):
    return {"pos": workload.pos, "species": workload.species, "src": workload.graph.edge_src,
            "dst": workload.graph.edge_dst, "periodic_shift": workload.periodic_shift,
            "force_target": workload.force_target, "target_energy": workload.target_energy,
            "rbf_centers": model.rbf_centers}


def mlip_input_digest(inputs, parameters):
    import torch

    fields = dict(inputs)
    fields.update(("parameter." + name, value) for name, value in parameters)
    signature = {k: v for k, v in fields.items() if not torch.is_tensor(v)}
    signature.update(output_signature({k: v for k, v in fields.items() if torch.is_tensor(v)}))
    return hashlib.sha256(json.dumps(signature, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sass_counts(text):
    # cuobjdump instruction lines carry a hex offset, optional predicate and terminating semicolon.
    lines = re.findall(r"(?m)^[ \t]*/\*[0-9a-fA-F]+\*/[ \t]*(.*)$", text)
    ops = []
    for line in lines:
        parsed = re.match(r"(?:@!?U?P(?:T|\d+)\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)*)(?=[\s;])[^;/]*;", line)
        if parsed:
            ops.append(parsed[1])
    bases = [op.partition(".")[0] for op in ops]
    # Establish that the listing really contains machine instructions. New mnemonics
    # may coexist with these identifiable instructions in later cuobjdump versions.
    known = set("MOV UMOV S2R S2UR CS2R BRA EXIT RET CALL NOP BAR BSSY BSYNC WARPSYNC "
                "IADD IADD3 IMAD IMNMX ISETP LEA LOP3 SHF PRMT SEL FADD FMUL FFMA FSETP "
                "DADD DMUL DFMA DSETP HMMA MMA WGMMA LD LDC LDG LDS LDL ST STG STS STL "
                "ATOM ATOMG ATOMS RED REDG REDS SUATOM SURED".split())
    return {"sass_instruction_count": sum(op in known for op in bases), "sass_unparsed_count": len(lines) - len(ops),
            "sass_atomic_count": sum(bool(re.fullmatch(r"(?:SU)?(?:ATOM[GS]?|RED[GS]?)", op)) for op in bases),
            "sass_bar_sync_count": sum(op == "BAR.SYNC" or op.startswith("BAR.SYNC.") for op in ops),
            "sass_stl_count": bases.count("STL"), "sass_ldl_count": bases.count("LDL")}


def tp_fixture_digest(bundle):
    """Logical content checksum; hash the serialized file separately after it is closed."""
    def signature(value):
        return [list(value.shape), str(value.dtype), hashlib.sha256(value.detach().contiguous().numpy()).hexdigest()]

    identity = {k: bundle[k] for k in ("schema", "problem", "raw_instructions", "normalization", "seed")}
    identity["inputs"] = {k: signature(v) for k, v in bundle["tensors"].items()}
    identity["expected"] = {order: [signature(v) for v in outputs] for order, outputs in bundle["expected"].items()}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha256_file(path):
    path = Path(path)
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    cached = _DIGEST_CACHE.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    _DIGEST_CACHE[key] = value
    return value


def _failed_row_json(value, failed=False):
    # Older worker FAIL rows can contain IEEE NaN in an error summary.
    if isinstance(value, dict):
        failed = failed or value.get("accuracy_status") == "FAIL" or value.get("status") == "FAIL"
        return {k: _failed_row_json(v, failed) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_failed_row_json(v, failed) for v in value]
    if failed and isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            try:
                json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            except ValueError:
                stream.seek(0)
                stream.truncate()
                json.dump(_failed_row_json(value), stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        try:
            Path(temp_path).unlink()
        except FileNotFoundError:
            pass


def snapshot_import_error(package_file, snapshot_root):
    root = Path(snapshot_root).resolve()
    pkg = "te3nn" if (root / "te3nn" / "__init__.py").is_file() else "e3nn"
    expected = root / pkg / "__init__.py"
    actual = Path(package_file).resolve()
    return None if actual == expected else "{} import {} != snapshot package {}".format(pkg, actual, expected)


def verify_upstream_runtime(python=None, wheel=None, source_root=None):
    import e3nn
    import torch
    import triton

    executable = Path(python or sys.executable).expanduser().absolute()
    expected_prefix = executable.parent.parent.resolve()
    actual_prefix = Path(sys.prefix).resolve()
    if actual_prefix != expected_prefix:
        raise RuntimeError("Env B prefix {} != selected interpreter prefix {}".format(actual_prefix, expected_prefix))
    dist = importlib.metadata.distribution("e3nn")
    version = dist.version
    package_file = Path(e3nn.__file__).resolve()
    distribution_file = Path(dist.locate_file("e3nn/__init__.py")).resolve()
    if version != EXPECTED_E3NN_VERSION or e3nn.__version__ != EXPECTED_E3NN_VERSION:
        raise RuntimeError("expected official e3nn=={}, got {} / {}".format(EXPECTED_E3NN_VERSION, version, e3nn.__version__))
    if package_file != distribution_file or expected_prefix not in package_file.parents:
        raise RuntimeError("e3nn package file does not belong to selected distribution: {} vs {}".format(package_file, distribution_file))
    if source_root is not None:
        source_root = Path(source_root).resolve()
        if source_root in package_file.parents:
            raise RuntimeError("upstream e3nn resolved inside fork source root: {}".format(package_file))
    tree = hashlib.sha256()
    package_dir = package_file.parent
    package_files = sorted(package_dir.rglob("*.py"))
    for file in package_files:
        tree.update(file.relative_to(package_dir).as_posix().encode())
        tree.update(bytes.fromhex(sha256_file(file)))
    tree_hash = tree.hexdigest()
    if tree_hash != EXPECTED_E3NN_TREE_SHA256:
        raise RuntimeError("upstream e3nn installed source digest mismatch: {}".format(tree_hash))
    wheel_path = Path(wheel or DEFAULT_UPSTREAM_WHEEL).expanduser().absolute()
    if not wheel_path.is_file():
        raise RuntimeError("frozen upstream e3nn wheel is missing: {}".format(wheel_path))
    wheel_hash = sha256_file(wheel_path)
    if wheel_hash != EXPECTED_E3NN_WHEEL_SHA256:
        raise RuntimeError("upstream e3nn wheel digest mismatch: {}".format(wheel_hash))
    return {
        "version": version,
        "e3nn_file": str(package_file),
        "distribution_file": str(distribution_file),
        "sys_prefix": str(actual_prefix),
        "sys_executable": sys.executable,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "triton": str(triton.__version__),
        "installed_tree_sha256": tree_hash,
        "wheel_path": str(wheel_path),
        "wheel_sha256": wheel_hash,
        "package_python_files": len(package_files),
    }
