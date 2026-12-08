"""Each Slurm array task measures one allocator policy in a fresh CUDA process."""
import argparse
import gc
import itertools
import json
import os
from pathlib import Path
import statistics
import re
import subprocess
import time
import traceback
from types import SimpleNamespace

RAW = Path("validation/results/te3nn-v2/paper-supp/exp1")
OUTPUT = Path(__file__).with_suffix(".json")
SHAPES = ["soc16", "o3-64", "o3-128"]
ARMS = ["triton-0", "triton-1", "luna", "oeq", "codegen"]
CELLS = list(itertools.product(SHAPES, ["backward", "double-backward"], ARMS))


def measure(row, directory):
    import numpy as np
    import torch
    from te3nn import o3
    from benchmarks import tensor_product as bench

    shape, workload, arm = CELLS[row["cell"]]
    soc = shape == "soc16"
    dtype = torch.float64 if soc else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(dtype)
    torch.manual_seed(1729)
    props = torch.cuda.get_device_properties(0)
    uuid = bench.normalize_gpu_uuid(str(props.uuid))
    smi = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=uuid,name", "--format=csv,noheader"], text=True)
    assert uuid.lower() in smi.lower() and row["gpu"] in props.name
    row.update(gpu_uuid=uuid, gpu_name=props.name, total_bytes=props.total_memory, torch=torch.__version__)
    args = SimpleNamespace(
        family=bench.CONV_FAMILY if soc else bench.O3_CONV_FAMILY,
        case=None if soc else ("nequip-std" if shape == "o3-64" else "sevennet-0"),
        layer=1,
        num_features=row["U"],
        lmax=row["lmax"],
        graph="omat-768",
        backend=arm.split("-")[0],
        device="cuda",
        dtype=row["dtype"],
        workload=workload,
        seed=1729,
    )
    handle, step, desc = bench.make_conv_workload(args, torch, o3)
    assert desc["graph"]["num_edges"] == 37304 and desc["graph"]["num_nodes"] == 768
    row["input_digests"] = desc["input_digests"]
    row["stage"] = "warmup"
    for _ in range(20):
        step()
    torch.cuda.synchronize()
    row.update(impl=handle.last_impl(), fallback=handle.fallback_reason())
    if args.backend == "triton" and row["impl"] != "triton":
        raise RuntimeError(f"Fallback: {row['impl']} {row['fallback']}")
    row["stage"] = "measurement"
    events = [torch.cuda.Event(enable_timing=True) for _ in range(201)]
    pid = os.getpid()
    samples = directory / "process-memory.csv"
    with samples.open("w") as stream:
        poller = subprocess.Popen(
            [
                "stdbuf",
                "-oL",
                "nvidia-smi",
                "-i",
                uuid,
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
                "--loop-ms=50",
            ],
            stdout=stream,
        )
        try:
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            events[0].record()
            for event in events[1:]:
                step()
                event.record()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        finally:
            poller.terminate()
            poller.wait()
    memory = []
    for line in samples.read_text().splitlines():
        fields = line.strip().split(",")
        if len(fields) == 2 and fields[0].strip() == str(pid) and fields[1].strip().isdigit():
            memory.append(int(fields[1]))
    if not memory:
        raise RuntimeError(f"No process samples for PID {pid} on {uuid}")
    durations = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
    row.update(
        median_ms=statistics.median(durations),
        wall_ms_per_step=5 * elapsed,
        allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        nvml_peak_mib=max(memory),
        nvml_samples=len(memory),
        measured_steps=200,
    )
    (directory / "intervals.json").write_text(json.dumps(durations))
    row["stage"] = "verification"
    # Move outputs to host RAM before releasing the timed model and its CUDA allocator.
    # Comparing outside the timing window avoids writing gigabyte-sized files on shared storage.
    observed = [tensor.cpu().numpy() for tensor in step()]
    del step, handle
    gc.collect()
    torch.cuda.empty_cache()
    if arm == "codegen":
        reference = observed
    else:
        args.backend = "codegen"
        ref_handle, ref_step, ref_desc = bench.make_conv_workload(args, torch, o3)
        assert ref_desc["input_digests"] == row["input_digests"]
        reference = [tensor.cpu().numpy() for tensor in ref_step()]
        assert ref_handle.last_impl() == "codegen"
    row["verification"] = compare_arrays(observed, reference, row)
    # Two original measurements predate in-memory verification and await this one reference.
    if arm == "codegen" and os.environ.get("PAPER_SAVE_REFERENCE") == "1":
        for i, values in enumerate(reference):
            np.save(directory / f"tensor-{i}.npy", values, allow_pickle=False)
    row.update(status="measured", stage="complete")


def run(cell):
    shape, workload, arm = CELLS[cell]
    os.environ["TE3NN_TRITON_BACKWARD_STREAMS"] = "1" if arm == "triton-1" else "0"
    gpu, job = os.environ["PAPER_GPU"], os.environ["SLURM_JOB_ID"]
    directory = RAW / gpu / str(cell) / job
    directory.mkdir(parents=True, exist_ok=True)
    row = dict(
        cell=cell,
        shape=shape,
        workload=workload,
        arm=arm,
        gpu=gpu,
        job=job,
        array_task=os.environ.get("SLURM_ARRAY_TASK_ID"),
        array_job=os.environ.get("SLURM_ARRAY_JOB_ID"),
        dtype="float64" if shape == "soc16" else "float32",
        U=16 if shape == "soc16" else int(shape[3:]),
        lmax=2 if shape == "soc16" else 3,
        stage="setup",
    )
    try:
        measure(row, directory)
    except Exception as error:
        row.update(status="oom" if "out of memory" in str(error).lower() else "error", error=str(error))
        traceback.print_exc()
    (directory / "result.json").write_text(json.dumps(row, indent=2))
    print(json.dumps({k: v for k, v in row.items() if k != "input_digests"}), flush=True)
    if row["status"] == "error":
        raise SystemExit(1)


def compare_arrays(observed, reference, row):
    import numpy as np

    rtol, atol = (1e-9, 1e-10) if row["dtype"] == "float64" else (1.3e-6, 1e-5)
    errors = []
    assert len(observed) == len(reference)
    for idx, (a, b) in enumerate(zip(observed, reference)):
        assert a.shape == b.shape
        a, b = a.reshape(-1), b.reshape(-1)
        count = 0
        maximum = 0.0
        for j in range(0, a.size, 1000000):
            x, y = a[j : j + 1000000], b[j : j + 1000000]
            delta = np.abs(x - y)
            finite = np.isfinite(x) & np.isfinite(y)
            count += int((~(finite & (delta <= atol + rtol * np.abs(y)))).sum())
            if finite.any():
                maximum = max(maximum, float(delta[finite].max()))
        errors.append(dict(tensor=f"tensor-{idx}", outside=count, max_abs=maximum))
    assert len(errors) == (4 if row["workload"] == "backward" else 6)
    return dict(status="fail" if any(e["outside"] for e in errors) else "pass", tensors=errors, rtol=rtol, atol=atol)


def verify(directory, reference, row):
    import numpy as np
    paths = sorted(directory.glob("tensor-*.npy"))
    return compare_arrays([np.load(p, mmap_mode="r") for p in paths],
                          [np.load(reference / p.name, mmap_mode="r") for p in paths], row)


def collect(arrays, compact=False):
    output = subprocess.check_output(
        ["sacct", "-X", "-n", "-P", "-j", ",".join(arrays), "-o", "JobIDRaw,JobID%50,JobName%40,State,ExitCode"], text=True
    )
    jobs = {
        v[0]: dict(display=v[1], name=v[2], state=v[3], exit_code=v[4])
        for line in output.splitlines()
        if (v := line.split("|")) and len(v) == 5
    }
    latest, excluded = {}, []
    for path in RAW.glob("*/*/*/result.json"):
        row = json.loads(path.read_text())
        if row.get("array_job") not in arrays:
            continue
        job = jobs.get(row["job"], {})
        log = RAW.parent / "logs" / f"{job.get('name')}-{row['array_job']}_{row['array_task']}.out"
        body = log.read_text(errors="replace") if log.exists() else ""
        initial = re.findall(r"^source_sha256=(\w+)", body, flags=re.M)
        final = re.findall(r"^terminal_source_sha256=(\w+)", body, flags=re.M)
        ok = (
            job.get("state") == "COMPLETED"
            and job["exit_code"] == "0:0"
            and len(initial) == 1
            and initial == final
            and row.get("gpu_uuid")
            and row["gpu_uuid"] in body
        )
        if not ok:
            excluded.append(
                dict(
                    cell=row["cell"],
                    gpu=row["gpu"],
                    job=row["job"],
                    accounting=job,
                    error=row.get("error"),
                    status=row["status"],
                )
            )
            continue
        row.update(source_sha256=initial[0], accounting=job, raw=str(path))
        key = row["gpu"], row["cell"]
        if key not in latest or int(row["job"]) > int(latest[key][0]["job"]):
            latest[key] = row, path.parent
    rows = []
    for (gpu, cell), (row, directory) in sorted(latest.items()):
        ref = latest.get((gpu, cell // 5 * 5 + 4))
        cached = directory / "verification.json"
        if cached.is_file():
            row["verification"] = json.loads(cached.read_text())
        if "verification" not in row and row["status"] == "measured" and ref and ref[0]["status"] == "measured":
            assert row["input_digests"] == ref[0]["input_digests"]
            row["verification"] = verify(directory, ref[1], row)
            tmp = cached.with_suffix(".tmp")
            tmp.write_text(json.dumps(row["verification"]))
            tmp.replace(cached)
        row.setdefault("verification", {"status": "unavailable"})
        rows.append(row)
    if compact:
        # Persist per-tensor residuals before reclaiming our intermediate arrays.
        for (gpu, cell), (row, directory) in latest.items():
            if row["verification"]["status"] in ("pass", "fail"):
                for tensor in directory.glob("tensor-*.npy"):
                    tensor.unlink()
    OUTPUT.write_text(
        json.dumps(
            dict(
                expected=60,
                graph="omat-768",
                nodes=768,
                edges=37304,
                warmup=20,
                steps=200,
                poll_ms=50,
                arrays=arrays,
                excluded=excluded,
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--cell", type=int, default=os.environ.get("SLURM_ARRAY_TASK_ID"))
    parser.add_argument("--arrays", nargs="+", default=["2398652", "2398653", "2398872", "2398959", "2398975"])
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect(args.arrays, args.compact)
    else:
        run(args.cell)
