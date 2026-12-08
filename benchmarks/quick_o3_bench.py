"""Measure multiple O(3) shapes in one job against the seeded codegen reference.

Run `python benchmarks/quick_o3_bench.py --help` for filters. Each JSONL row is flushed
after its backend finishes. Timings exclude construction, correctness checks and host copies.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

import tensor_product as bench


BACKENDS = ("codegen", "folded", "triton", "luna", "oeq", "oeq-nondet")
FAMILIES = ("conv-uvu-o3", "tp-o3", "conv-uvu-nosoc")
GRAPHS = ("spingnn-3408", "omat-768")
CHUNK_ELEMENTS = 262144
SAMPLE_INTERVAL_SECONDS = 0.05


def cases():
    for name, (widths, degrees) in bench.O3_CONV_CASES.items():
        for width, ell, graph in itertools.product(widths, degrees, GRAPHS):
            yield dict(family=FAMILIES[0], case=name, num_features=width, lmax=ell, graph=graph)
    for name in ("tp-uvu", "tp-uvu-even"):
        widths, degrees = bench.O3_TP_CASES[name]
        for width, ell, mul2, batch, shared in itertools.product(widths, degrees, (1, 4), (4096, 37304), (False, True)):
            yield dict(
                family=FAMILIES[1], case=name, num_features=width, lmax=ell, mul2=mul2, batch=batch, shared_weights=shared
            )
    for width, ell, shared, batch in itertools.product((16, 32, 64), (2, 3), (False, True), (4096, 37304)):
        yield dict(family=FAMILIES[1], case="tp-uvw", num_features=width, lmax=ell, mul2=1, batch=batch, shared_weights=shared)
    for width, lam, graph in itertools.product((16, 32), (1, 2), GRAPHS):
        yield dict(family=FAMILIES[2], case="nosoc", num_features=width, lmax=2, lam_max=lam, graph=graph)


def selection(args):
    filters = ("family", "case", "num_features", "lmax", "mul2", "batch", "lam_max", "graph", "shared_weights")
    for shape in cases():
        if any(getattr(args, k) and str(shape.get(k)).lower() not in getattr(args, k) for k in filters):
            continue
        if args.truncate and shape["family"] != FAMILIES[2]:
            continue
        if shape["family"] == FAMILIES[2]:
            shape["truncate"] = args.truncate
        yield shape


def compare(torch, reference, actual, tolerance):
    """Check every element in bounded host-memory chunks, retaining both absolute and max-norm differences."""
    if len(reference) != len(actual) or any(x.shape != y.shape for x, y in zip(reference, actual)):
        raise ValueError("Reference/candidate output shapes differ")
    if any(x.dtype != y.dtype for x, y in zip(reference, actual)):
        raise ValueError("Reference/candidate output dtypes differ")
    mismatch, worst, absolute = 0, 0.0, 0.0
    for expected, result in zip(reference, actual):
        largest, scale = 0.0, 0.0
        for x, y in zip(expected.reshape(-1).split(CHUNK_ELEMENTS), result.reshape(-1).split(CHUNK_ELEMENTS)):
            if not x.numel():
                continue
            # Keep the reference on the host across backends. A full UVW weight gradient
            # can be tens of GiB; stream the candidate without holding two such host copies.
            x, y = x.cpu().double(), y.cpu().double()
            delta = (x - y).abs()
            finite = torch.isfinite(x) & torch.isfinite(y)
            largest = max(largest, delta.max().item()) if finite.all() else math.inf
            scale = max(scale, x.abs().masked_fill(~torch.isfinite(x), 0).max().item())
            matches = finite & (delta <= tolerance["atol"] + tolerance["rtol"] * x.abs())
            mismatch += (~matches).sum().item()
        worst = max(worst, largest / scale if scale else largest)
        absolute = max(absolute, largest)
    return dict(max_rel_diff=bench.finite_or_none(worst), max_abs_diff=bench.finite_or_none(absolute), mismatched=mismatch)


def output_bytes(torch, outputs, raw, *, compare_with_previous=False):
    """Stream every output to or from a temporary file to bound the memory used by exact comparison."""
    digests, equal = [], True
    all_finite = True
    for tensor in outputs:
        digest = hashlib.sha256()
        for chunk in tensor.detach().reshape(-1).split(CHUNK_ELEMENTS):
            cpu_chunk = chunk.cpu().contiguous()
            data = memoryview(cpu_chunk.view(torch.uint8).numpy())
            digest.update(data)
            if compare_with_previous:
                equal = data == raw.read(len(data)) and equal
            else:
                raw.write(data)
            all_finite = bool(torch.isfinite(cpu_chunk).all()) and all_finite
        digests.append(dict(shape=list(tensor.shape), dtype=str(tensor.dtype), sha256=digest.hexdigest()))
    return digests, all_finite, equal


def measure(torch, o3, shape, backend, opts, reference, root, memory_boundary=None):
    args = argparse.Namespace(
        **shape,
        backend=backend,
        device=opts.device,
        dtype=opts.dtype,
        seed=opts.seed,
        workload=opts.workload,
        verification_order=opts.verification_order,
    )
    device = torch.device(opts.device)
    cuda = device.type == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    if cuda and torch.cuda.memory_allocated(device) != 0:
        raise ValueError("CUDA allocator is not empty before make_workload")
    handle, step, description = bench.make_workload(args, torch, o3)
    if cuda and shape["family"] == bench.O3_TP_FAMILY:
        # External TP adapters release their construction-time cuBLAS workspaces.
        # Give every arm the same starting state, including native arms following codegen.
        bench.load_adapters().release_device_memory(torch, device)
    for _ in range(opts.warmup):
        step()
    sync()
    if cuda:
        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    if memory_boundary is not None:
        memory_boundary("steady")
    durations = []
    host_times = []
    for i in range(opts.steps):
        start = time.perf_counter()
        outputs = step()
        submitted = time.perf_counter()
        sync()
        durations.append(1000 * (time.perf_counter() - start))
        host_times.append(1e6 * (submitted - start))
        if i + 1 < opts.steps:
            del outputs
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    reserved_peak = torch.cuda.max_memory_reserved(device) if cuda else None
    if memory_boundary is not None:
        memory_boundary("complete")
    info = dict(
        impl=handle.last_impl(),
        fallback=handle.fallback_reason(),
        median_ms=statistics.median(durations),
        peak_mib=peak / 2**20 if cuda else None,
        reserved_peak_mib=reserved_peak / 2**20 if cuda else None,
        incremental_mib=(peak - base) / 2**20 if cuda else None,
        samples_ms=durations,
        median_host_submit_us=statistics.median(host_times),
        input_sha256=bench.digest_json(description["input_digests"]),
        verification=handle.details.get("verification"),
        instance_check=handle.details.get("instance_check"),
    )
    if root:
        bench.assert_imports(root)
    candidate = None
    with tempfile.TemporaryFile() as raw:
        measured_digests, measured_finite, _ = output_bytes(torch, outputs, raw)
        if backend == "codegen":
            if not measured_finite:
                raise ValueError("Nonfinite codegen reference")
            info.update(status="reference", max_rel_diff=0.0, max_abs_diff=0.0, mismatched=0)
            candidate = (info["input_sha256"], [out.detach().cpu() for out in outputs])
        elif reference is None:
            info["status"] = "no-reference"
        else:
            if reference[0] != info["input_sha256"]:
                raise ValueError("Seeded inputs do not match the reference")
            info.update(compare(torch, reference[1], outputs, bench.NUMERICAL_TOLERANCES["torch." + opts.dtype]))
            info["status"] = "pass" if info["mismatched"] == 0 else "mismatch"
        del outputs
        raw.seek(0)
        repeated_digests, repeated_finite, equal = output_bytes(torch, step(), raw, compare_with_previous=True)
    info.update(
        bitwise_deterministic=equal and measured_digests == repeated_digests,
        output_digests=measured_digests,
        repeated_output_digests=repeated_digests,
        finite=measured_finite and repeated_finite,
    )
    if not info["finite"]:
        info["status"] = "mismatch"
        candidate = None
    elif not info["bitwise_deterministic"] and info["status"] in ("reference", "pass"):
        info["status"] = "nondeterministic"
        candidate = None
    if info["fallback"] or info["impl"] != backend:
        info["status"] = "fallback"
        candidate = None
    return info, candidate


def source_info(root):
    if root:
        manifest = json.loads((root / "manifest.json").read_text())
        files = bench.source_files(root)
        if files != manifest["files"] or bench.digest_json(files) != manifest["tree_sha256"]:
            raise ValueError("Frozen e3nn files differ from their Phase 0 manifest")
        bench.assert_imports(root)
        return dict(e3nn_root=str(root), tree_sha256=manifest["tree_sha256"], head=manifest["head"])
    import importlib

    pkg_mod = importlib.import_module("te3nn")
    return dict(e3nn_root=str(Path(pkg_mod.__file__).resolve().parent.parent))


def split_csv(value):
    return value.lower().split(",")


def cell_error(error):
    return dict(
        status="error",
        error_type=type(error).__name__,
        error=str(error),
        details=getattr(error, "details", None) or getattr(error, "diagnostics", None),
        traceback=traceback.format_exc(),
    )


def run_child(control):
    cell = json.loads((control / "cell.json").read_text())
    shape, backend = cell["shape"], cell["backend"]
    opts = argparse.Namespace(**cell["options"])
    root = Path(opts.source_root) if opts.source_root else None
    if root:
        sys.path.insert(0, str(root))

    # cuBLAS reads its determinism configuration when CUDA first creates a handle.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import importlib
    import torch

    pkg = bench._package_name(root) if root else "te3nn"
    o3 = importlib.import_module(pkg + ".o3")

    torch.set_default_dtype(getattr(torch, opts.dtype))
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = torch.cuda.get_device_properties(0) if opts.device == "cuda" else None
    source = source_info(root)
    stamp = dict(
        **source,
        driver_sha256=bench.digest_file(bench.__file__),
        harness_sha256=bench.digest_file(__file__),
        adapters_sha256=bench.load_adapters().source_digests(),
        torch=str(torch.__version__),
        host=socket.gethostname(),
        gpu=gpu.name if gpu else None,
        gpu_uuid=str(gpu.uuid) if gpu else None,
        job=os.getenv("SLURM_JOB_ID"),
        pid=os.getpid(),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        tp_kernel_options={
            key: os.environ[key]
            for key in (
                "TE3NN_TP_SHARED_UVW",
                "TE3NN_TP_UVU_FUSED_BACKWARD",
                "TE3NN_TP_UVU_TILED_FORWARD",
                "TE3NN_TP_UVW_TILED",
            )
            if key in os.environ
        },
        cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        dtype=opts.dtype,
        workload=opts.workload,
        seed=opts.seed,
        warmup=opts.warmup,
        steps=opts.steps,
        verification_order=opts.verification_order,
        tolerance=bench.NUMERICAL_TOLERANCES["torch." + opts.dtype],
    )
    reference_path = Path(cell["reference"])
    try:
        reference = None
        if backend != "codegen" and reference_path.exists():
            reference = torch.load(reference_path, map_location="cpu", mmap=True, weights_only=True)

        def memory_boundary(phase):
            bench.handshake(control, phase, stamp["gpu_uuid"])

        row, candidate = measure(torch, o3, shape, backend, opts, reference, root, memory_boundary if gpu else None)
        if source_info(root) != source:
            raise ValueError("Source changed during measurements")
        if candidate is not None:
            candidate_path = control / "reference.pt"
            torch.save(candidate, candidate_path)
            candidate_path.replace(reference_path)
    except Exception as error:
        row = cell_error(error)
    bench.write_json(control / "row.json", dict(**stamp, **row))


def run_cell(control, shape, backend, opts, reference):
    """Run one fresh allocator and sample its PID/physical UUID from the controller."""
    control.mkdir()
    options = {
        key: getattr(opts, key) for key in ("device", "dtype", "seed", "workload", "verification_order", "warmup", "steps")
    }
    options["source_root"] = str(opts.source_root.resolve()) if opts.source_root else None
    bench.write_json(control / "cell.json", dict(shape=shape, backend=backend, options=options, reference=str(reference)))
    command = [sys.executable, str(Path(__file__).resolve()), "--_cell", str(control)]
    samples = []
    complete = False
    with (control / "child.log").open("w+") as log, subprocess.Popen(command, stdout=log, stderr=log) as child:
        try:
            if opts.device == "cuda":
                identity = bench.process_identity(child.pid)
                phase_path = control / "phase.json"
                while child.poll() is None and not complete:
                    if phase_path.exists():
                        boundary = json.loads(phase_path.read_text())
                        samples.append(bench.sample_process(identity, boundary["uuid"])["gpu_bytes"])
                        bench.write_json(control / "ack.json", {"phase": boundary["phase"]}, replace=True)
                        complete = boundary["phase"] == "complete"
                    if not complete:
                        time.sleep(SAMPLE_INTERVAL_SECONDS)
            if child.wait() != 0:
                log.seek(max(0, log.seek(0, os.SEEK_END) - 8192))
                raise RuntimeError("Cell child exited with status {}:\n{}".format(child.returncode, log.read()))
            row = json.loads((control / "row.json").read_text())
            if opts.device == "cuda" and row["status"] != "error" and not complete:
                raise ValueError("Missing NVML samples at the measurement boundaries")
        except BaseException:
            if child.poll() is None:
                child.kill()
            raise
    row.update(nvml_peak_mib=max(samples) / 2**20 if samples else None, nvml_sample_count=len(samples))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("family", "case", "num-features", "lmax", "graph", "batch", "mul2", "lam-max", "shared-weights"):
        parser.add_argument("--" + key, type=split_csv, help="Comma-separated shape filter")
    parser.add_argument("--truncate", action="store_true", help="Restrict decoupled irreps to l + lambda <= 3")
    parser.add_argument(
        "--backends", type=split_csv, default=BACKENDS, help="Comma-separated backends; codegen always runs first"
    )
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workload", choices=bench.WORKLOADS, default="inference")
    parser.add_argument("--verification-order", type=int, choices=(2, 3), default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--source-root", type=Path, help="Require these frozen e3nn imports and verify its source manifest")
    parser.add_argument("--output", type=Path, help="Create a JSONL evidence file exclusively (default stdout)")
    parser.add_argument("--_cell", type=Path, help=argparse.SUPPRESS)
    opts = parser.parse_args()
    if opts._cell:
        run_child(opts._cell)
        return
    shapes = list(selection(opts))
    if not shapes or opts.steps < 1 or opts.warmup < 0 or set(opts.backends) - set(BACKENDS):
        parser.error("Select at least one matching shape, supported backends, positive steps and nonnegative warmup")
    output = opts.output.open("x", buffering=1) if opts.output else sys.stdout
    try:
        for shape in shapes:
            with tempfile.TemporaryDirectory(prefix="te3nn-quick-o3-") as tmp:
                control = Path(tmp)
                reference = control / "reference.pt"
                for backend in dict.fromkeys(("codegen", *opts.backends)):
                    try:
                        row = run_cell(control / backend, shape, backend, opts, reference)
                    except Exception as error:
                        row = cell_error(error)
                    if backend == "codegen" and row["status"] != "reference" and reference.exists():
                        reference.unlink()
                    report = dict(row, shape=shape, backend=backend, dtype=opts.dtype)
                    print(json.dumps(report, allow_nan=False), file=output, flush=True)
    finally:
        if opts.output:
            output.close()


if __name__ == "__main__":
    main()
