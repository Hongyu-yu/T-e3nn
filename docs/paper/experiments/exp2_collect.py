#!/usr/bin/env python3
"""Collect the end-to-end MLIP matrix with terminal Slurm provenance."""

import argparse
import json
from pathlib import Path
import subprocess

from exp2_protocol import CELLS, MODES, SEED, SPECIES, TOLERANCES, variants, write_json


def slurm_status(job_arrays):
    output = subprocess.run(
        ["sacct", "-X", "-n", "-P", "-j", ",".join(job_arrays),
         "-o", "JobID%50,JobIDRaw%24,State%30,ExitCode%12"],
        check=True, text=True, stdout=subprocess.PIPE,
    ).stdout
    return {job_id: {"job": raw_id, "state": state, "exit_code": exit_code}
            for job_id, raw_id, state, exit_code in (line.split("|") for line in output.splitlines())}


def task_allocation(states, array, index):
    allocation = states.get(f"{array}_{index}")
    if allocation:
        return allocation
    prefix = f"{array}_["
    for key, state in states.items():
        if not key.startswith(prefix):
            continue
        tasks = key[len(prefix):-1].split("%", 1)[0]
        for segment in tasks.split(","):
            first, _, last = segment.partition("-")
            if int(first) <= index <= int(last or first):
                return state
    return None


def profile_valid(result):
    breakdown = result.get("breakdown", {})
    if breakdown.get("method") != "cupti_launch_correlation":
        return False
    return breakdown["unmatched_cuda_activity_ms"] < 0.05 * breakdown["total_kernel_ms"]


def read_attempt(raw, gpu, index, array, allocation):
    model, graph, dtype = CELLS[index]
    job = allocation.get("job", "")
    workdir = raw / "exp2/matrix" / f"{gpu}-{index:02d}-{job}"
    files = list((raw / "logs").glob(f"paper-e2e-*-{array}_{index}.out"))
    source = {}
    if len(files) == 1:
        with files[0].open(errors="replace") as log:
            for line in log:
                if line.startswith(("source_sha256=", "terminal_source_sha256=")):
                    key, _, value = line.split()[0].partition("=")
                    source[key] = value
    terminal_source = source.get("terminal_source_sha256")
    terminal = allocation["state"] not in {"RUNNING", "PENDING", "CONFIGURING", "COMPLETING", "UNKNOWN"}
    verified = (allocation["state"] == "COMPLETED" and allocation.get("exit_code") == "0:0"
                and terminal_source is not None and terminal_source == source.get("source_sha256"))
    cpu_ref_path = workdir / "cpu-reference.json"
    cpu_ref = json.loads(cpu_ref_path.read_text()) if cpu_ref_path.is_file() else {}
    cpu_verified = False
    if verified and cpu_ref.get("source_sha256") == terminal_source:
        cpu_state = slurm_status([cpu_ref["job"]]).get(cpu_ref["job"], {})
        cpu_verified = cpu_state.get("state") == "COMPLETED" and cpu_state.get("exit_code") == "0:0"
    attempt = {"gpu_model": gpu, "array": array, "cell": index, "allocation": allocation,
               "source": source, "terminal_provenance_verified": verified, "terminal": terminal,
               "log": str(files[0].relative_to(raw.parents[3])) if len(files) == 1 else None}
    codegen_modes = {}
    rows = []
    pending_cpu = []
    for arm in variants(model):
        path = workdir / f"{arm}.json"
        row = (json.loads(path.read_text()) if path.is_file()
               else {"model": model, "graph": graph, "dtype": dtype, "variant": arm,
                     "status": "unmeasured", "modes": {}})
        row["gpu_model"] = gpu
        row["array_job"] = array
        row["array_task"] = index
        row["allocation_state"] = allocation["state"]
        row["terminal_provenance_verified"] = verified
        if arm == "codegen":
            codegen_modes = row["modes"]
        for mode, result in row["modes"].items():
            if result.get("verification", {}).get("status") != "reference_unavailable":
                continue
            cpu_result = cpu_ref.get("verification", {}).get(mode, {}).get(arm)
            if cpu_verified and row.get("script_sha256") == cpu_ref.get("gpu_script_sha256") and cpu_result:
                result["verification"] = {"reference_job": cpu_ref["job"], **cpu_result}
            elif verified and result["status"] == "ok" and codegen_modes.get(mode, {}).get("status") == "oom":
                pending_cpu.append({"cell": index, "gpu_model": gpu, "variant": arm, "mode": mode,
                                    "gpu_job": job, "out": str(workdir)})
        rows.append(row)
    modes = [result for row in rows for result in row["modes"].values()]
    successful = [result for result in modes if result["status"] == "ok"]
    passed = [result for result in successful if result.get("verification", {}).get("status") == "ok"]
    score = (verified, len(successful), len(passed), sum(map(profile_valid, successful)), terminal, int(array))
    attempt["observed_modes"] = len(modes)
    attempt["successful_modes"] = len(successful)
    attempt["verified_modes"] = len(passed) if verified else 0
    return score, attempt, rows, pending_cpu


def collect(args):
    paper = Path(__file__).resolve().parents[1]
    raw = paper.parents[1] / "validation/results/te3nn-v2/paper-supp"
    submissions = {}
    for pair in args.jobs:
        gpu, array = pair.split(":", 1)
        submissions.setdefault(gpu, []).append(array)
    states = slurm_status([array for arrays in submissions.values() for array in arrays])
    results = []
    attempts = []
    selected = []
    pending_cpu_references = []
    for gpu, arrays in submissions.items():
        for index, _ in enumerate(CELLS):
            cell_attempts = []
            for array in arrays:
                allocation = task_allocation(states, array, index)
                if allocation:
                    cell_attempts.append(read_attempt(raw, gpu, index, array, allocation))
            if not cell_attempts:
                cell_attempts.append(read_attempt(raw, gpu, index, arrays[0], {"state": "UNKNOWN"}))
            _, chosen, rows, pending_cpu = max(cell_attempts, key=lambda item: item[0])
            attempts.extend(item[1] for item in cell_attempts)
            selected.append(chosen)
            chosen["selected"] = True
            results.extend(rows)
            pending_cpu_references.extend(pending_cpu)
    summary = {
        "experiment": "P0-2",
        "method": {
            "graph_generator": "benchmarks.adapters._spingnn_problems.benchmark_graph, with reproduced periodic positions",
            "seed": SEED,
            "species": SPECIES,
            "radial": "eight Gaussian RBFs and a 32-unit radial MLP per layer",
            "targets": "fixed synthetic energy and force/torque targets",
            "timing": "synchronized end-to-end wall time, three warmup steps and nine samples",
            "training": "energy+force(+torque) loss and gradients of all parameters at a fixed model state",
            "breakdown": "CUPTI kernel and memory activity attributed by CUDA launch and autograd flow correlation",
            "m4": "second layer uses expanded M4 edges; dual-m4 uses factorized dual edges in the first layer",
            "folded_chunk_edges": 2048,
            "o3_batched_sh": "one bond vector per edge; a singleton bank uses the batched SH API",
            "baseline": "v1-style codegen, separate Gate extraction and tensor product, per-node linear weights",
            "numerics": "elementwise codegen reference for atomic/total energy, forces, torques, loss and all parameter gradients",
            "reference_oom": "checkpointed complete destination rows on GPU, then full-graph CPU codegen if required",
            "tolerances": {dtype: {"rtol": pair[0], "atol": pair[1]} for dtype, pair in TOLERANCES.items()},
            "external_backends": {"luna": "0.2.0", "oeq": "0.7.0"},
        },
        "job_arrays": {gpu: arrays[0] for gpu, arrays in submissions.items()},
        "retry_arrays": {gpu: arrays[1:] for gpu, arrays in submissions.items()},
        "allocations": attempts,
        "pending_cpu_references": pending_cpu_references,
        "results": results,
    }
    observed = sum(len(row["modes"]) for row in results)
    validated = sum(result["status"] == "ok" and result.get("verification", {}).get("status") == "ok"
                    and row["terminal_provenance_verified"]
                    for row in results for result in row["modes"].values())
    breakdowns = sum(profile_valid(result) and row["terminal_provenance_verified"]
                     for row in results for result in row["modes"].values())
    expected = len(results) * len(MODES)
    terminal = all(attempt["terminal"] for attempt in attempts)
    provenance = all(attempt["terminal_provenance_verified"] for attempt in selected)
    if terminal and provenance and validated == breakdowns == expected:
        summary["status"] = "complete"
    elif terminal:
        summary["status"] = "collected_with_gaps"
    else:
        summary["status"] = "incomplete"
    summary["coverage"] = {"expected": expected, "observed": observed, "verified": validated, "profiled": breakdowns}
    destination = args.out or paper / "experiments/exp2_e2e_mlip.json"
    write_json(destination, summary)
    print(json.dumps(summary["coverage"]), flush=True)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", nargs="+", required=True, help="Slurm arrays as GPU_MODEL:JOB_ID pairs")
    collect(parser.parse_args())
