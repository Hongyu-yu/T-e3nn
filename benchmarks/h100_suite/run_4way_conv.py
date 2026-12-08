#!/usr/bin/env python3
"""Fair four-arm O(3) convolution runner and evidence validator."""

from __future__ import annotations

import argparse
import hashlib
import gc
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from audit_utils import sass_counts, clean_benchmark_env, atomic_write_json, sha256_file, snapshot_import_error

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BASE_DRIVER = HERE / "run_w4c_bench.py"
ARMS = ("te3nn_auto", "upstream_e3nn_050", "luna", "oeq_det")
RESUME_KEYS = (
    "gpu_uuid", "allocation_id", "git_head", "snapshot_e3nn_sha256", "driver_sha256",
    "experiments_sha256", "env_sha256", "fixture_sha256", "resolved_variant",
    "backend_version", "cache_state",
)


def digest(path):
    return sha256_file(path)


def _snapshot_pkg(root):
    root = Path(root)
    if (root / "te3nn" / "__init__.py").is_file():
        return "te3nn"
    if (root / "e3nn" / "__init__.py").is_file():
        return "e3nn"
    return None


def tree_digest(root):
    root = Path(root)
    pkg = _snapshot_pkg(root) or "te3nn"
    records = []
    for path in sorted((root / pkg).rglob("*.py")):
        records.append((path.relative_to(root).as_posix(), digest(path)))
    return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()


def directory_digest(root):
    records = [(path.relative_to(root).as_posix(), digest(path)) for path in sorted(Path(root).glob("*.py"))]
    return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()


def digest_json_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_bootstrap(args, script_arguments):
    root = Path(args.snapshot_root).resolve()
    driver = root / "benchmarks" / "h100_suite" / "run_w4c_bench.py"
    fixture_helper = root / "benchmarks" / "h100_suite" / "neutral_fixtures.py"
    pkg = _snapshot_pkg(root)
    if pkg is None or not driver.is_file() or not fixture_helper.is_file():
        raise ValueError("snapshot root must contain te3nn/e3nn and the bound benchmark driver/helpers: {}".format(root))
    script_arguments = list(script_arguments)
    if script_arguments and Path(script_arguments[0]).name == "run_w4c_bench.py":
        script_arguments = script_arguments[1:]
    code = (
        "import importlib,os,sys,runpy,pathlib; "
        "root=pathlib.Path(%r).resolve(); "
        "sys.path[:]=[str(root),str(root/'benchmarks/h100_suite')]+[p for p in sys.path if "
        "os.path.normcase(os.path.realpath(p or os.getcwd())) not in "
        "{os.path.normcase(str(root)),os.path.normcase(%r)}]; "
        "mod=importlib.import_module(%r); "
        "expected=root/%r/'__init__.py'; actual=pathlib.Path(mod.__file__).resolve(); "
        "assert actual==expected.resolve(), (actual,expected.resolve()); "
        "sys.argv=%r; runpy.run_path(%r,run_name='__main__')"
    ) % (str(root), str(REPO), pkg, pkg, [str(driver), *script_arguments], str(driver))
    return [sys.executable, "-c", code]


def run_snapshot_worker(args, script_arguments, env, timeout=None):
    command = snapshot_bootstrap(args, script_arguments)
    env = dict(env, PHASE1_ALLOCATION_ID=str(getattr(args, "allocation_id", "")))
    return capture_worker(command, env, timeout)


def capture_worker(command, env, timeout):
    try:
        return subprocess.run(command, cwd="/tmp", env=env, text=True, capture_output=True,
                              check=False, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        return {"status": "TIMEOUT", "timeout_s": timeout, "stderr_tail": str(error.stderr or "")[-2000:]}
    except OSError as error:
        return {"status": "ERROR", "error": str(error)}


def worker_is_complete(payload):
    if payload.get("status") == "UNSUPPORTED":
        return payload.get("unsupported_verified") is True and "HOLD" not in (payload.get("accuracy_status"), payload.get("determinism_status"), payload.get("timing_status"))
    states = (payload.get("accuracy_status"), payload.get("determinism_status"), payload.get("timing_status"))
    return payload.get("status") in ("OK", "PASS") and payload.get("pre_cell_mem_allocated") == 0 and states == ("PASS", "PASS", "RECORDED")


def small_arm_passes(row, reference, arm, order):
    labels = (("output",), ("dx", "dy", "dw"), ("dg", "dx", "dy", "dw"),
              ("d_g", "d_x", "d_y", "d_w", "d_rx", "d_ry", "d_rw"))[order]
    if arm == "upstream_e3nn_050":
        labels = tuple(f"o{order}_{i}" for i in range(len(labels)))
    errors = row.get("accuracy_tensors")
    if not isinstance(errors, list) or len(errors) != len(labels) or not all(isinstance(e, dict) for e in errors):
        return False
    return (row.get("status") in ("OK", "PASS") and row.get("accuracy_status") == "PASS"
            and all(reference.get(key) and row.get(key) == reference[key]
                    for key in ("fixture_sha256", "ref_sha256", "operator_sha256", "problem_identity_sha256"))
            and {e.get("tensor") for e in errors} == set(labels)
            and all(e.get("passed") is True and e.get("nonfinite_count") == 0
                    and type(e.get("max_abs_error")) in (int, float) and math.isfinite(e["max_abs_error"])
                    and e["max_abs_error"] >= 0 and type(e.get("numel")) is int and e["numel"] > 0 for e in errors))


def cells_for_profile(profile, include_c8_768=False):
    if profile == "h100":
        cells = [(f"C{i}", "omat-448" if i == 8 else "omat-768", "float32", o) for i in range(1, 9) for o in range(3)]
        cells += [(case, "omat-768", "float32", 3) for case in ("C1", "C2", "C4", "C6")]
        cells += [(case, "omat-768", "float64", o) for case in ("C2", "C4") for o in range(4)]
        if include_c8_768:
            cells += [("C8", "omat-768", "float32", o) for o in range(3)]
        return cells
    if profile == "h200":
        return ([(case, "omat-768", "float32", 3) for case in ("C1", "C2", "C4", "C6")]
                + [(case, "omat-768" if case != "C8" else "omat-448", "float32", o)
                   for case in ("C2", "C4", "C7", "C8") for o in range(3)]
                + [(case, "omat-768", "float64", o) for case in ("C2", "C4") for o in range(4)])
    return ([(case, "omat-768", "float32", o) for case in ("C1", "C2", "C4") for o in range(3)]
            + [(case, "omat-768", "float64", o) for case in ("C2", "C4") for o in range(3)])


def si_compile_cells():
    return [(case, "omat-768", dtype, order)
            for case in ("C1", "C2", "C4")
            for dtype in ("float32", "float64")
            for order in range(3)]


def validate_g2(records):
    return audit_g2_cells({"injected": {"worker": records}})


def audit_g2_cells(cells):
    if not cells:
        return {"status": "HOLD", "reason": "no G2 cells"}
    audits = {}
    for key, entry in cells.items():
        worker = entry.get("worker", {})
        if worker.get("kernels"):
            audit = validate_live_cubin_report(worker)
        else:
            audit = {"status": "HOLD", "reason": "kernel evidence missing"}
        audits[key] = audit
    statuses = [row.get("status") for row in audits.values()]
    status = "FAIL" if "FAIL" in statuses else "HOLD" if any(value != "PASS" for value in statuses) else "PASS"
    return {"status": status, "cells": audits}


def audit_kernel_artifacts(kernel):
    required = ("cubin", "ptx", "sass", "spills", "smem_bytes")
    if any(kernel.get(name) is None for name in required):
        return {"status": "HOLD", "kernel": kernel.get("name"), "reason": "missing live kernel artifact or resource field"}
    artifacts = {name: Path(kernel[name]) for name in ("cubin", "ptx", "sass")}
    if any(not path.is_file() for path in artifacts.values()):
        return {"status": "HOLD", "kernel": kernel.get("name"), "reason": "missing cubin/PTX/SASS file"}
    texts = {name: path.read_text(errors="ignore") for name, path in artifacts.items() if name != "cubin"}
    sass = sass_counts(texts["sass"])
    if not sass["sass_instruction_count"] or sass["sass_unparsed_count"]:
        return {"status": "HOLD", "reason": "incomplete SASS disassembly", **sass}
    counts = {
        "ptx_atomics": len(re.findall(r"(?m)^\s*(?:@\S+\s+)?(?:atom|red)\.", texts["ptx"])),
        "ptx_bar_sync": len(re.findall(r"(?m)^\s*(?:@\S+\s+)?bar\.sync\b", texts["ptx"])),
        "sass_atomics": sass["sass_atomic_count"], "sass_bar_sync": sass["sass_bar_sync_count"],
        "sass_stl_count": sass["sass_stl_count"], "sass_ldl_count": sass["sass_ldl_count"],
    }
    summary = {"name": kernel.get("name"), "cubin_sha256": digest(artifacts["cubin"]),
               "ptx_sha256": digest(artifacts["ptx"]), "sass_sha256": digest(artifacts["sass"]),
               "spills": kernel["spills"], "smem_bytes": kernel["smem_bytes"], **counts}
    return {**summary, "status": "PASS" if all(summary[name] == 0 for name in ("spills", "smem_bytes", *counts)) else "FAIL"}


def validate_live_cubin_report(report):
    kernels = report.get("kernels", [])
    if report.get("pre_cell_mem_allocated") != 0 or not kernels:
        return {"status": "HOLD", "reason": "missing fresh-cell or emitted-kernel evidence"}
    launched = report.get("launched_kernels", [])
    artifact_ids = {(kernel.get("name"), kernel.get("compiled_hash")) for kernel in kernels}
    launch_ids = {(kernel.get("name"), kernel.get("compiled_hash")) for kernel in launched}
    if any(not name or not h for name,h in artifact_ids) or len(artifact_ids) != len(kernels) or not launched or len(launch_ids) != len(launched) or launch_ids != artifact_ids:
        return {"status": "HOLD", "reason": "live artifacts do not exactly match the successful kernel launch list"}
    required = ("ptx_available", "ptx_sha256", "ptx_atomic_count", "ptx_bar_sync_count",
                "n_spills", "metadata_shared_bytes")
    for kernel in kernels:
        cubin = kernel.get("cubin", {})
        if any(kernel.get(field) is None for field in required) or any(
            cubin.get(field) is None for field in ("cubin_sha256", "sass_sha256", "sass_atomic_count", "sass_bar_sync_count",
                                                  "sass_stl_count", "sass_ldl_count", "local_bytes", "stack_bytes", "shared_bytes")
        ):
            return {"status": "HOLD", "reason": "missing artifact hash or per-kernel resource field", "kernel": kernel.get("name")}
        if (type(cubin.get("sass_instruction_count")) is not int or cubin["sass_instruction_count"] <= 0
                or cubin.get("sass_unparsed_count") != 0):
            return {"status": "HOLD", "reason": "incomplete SASS disassembly", "kernel": kernel.get("name")}
        if kernel["ptx_available"] is not True:
            return {"status": "HOLD", "reason": "PTX artifact missing", "kernel": kernel.get("name")}
        if not all(isinstance(h, str) and h for h in (kernel["ptx_sha256"], cubin["cubin_sha256"], cubin["sass_sha256"])):
            return {"status": "HOLD", "reason": "empty artifact hash"}
        if (kernel.get("n_spills") != 0 or kernel.get("metadata_shared_bytes") != 0
                or cubin.get("local_bytes") != 0 or cubin.get("stack_bytes") != 0
                or cubin.get("shared_bytes") != 0 or cubin.get("sass_stl_count") != 0
                or cubin.get("sass_ldl_count") != 0):
            return {"status": "FAIL", "kernel": kernel.get("name"), "reason": "spill or shared-memory use"}
        if any(kernel.get(field) != 0 for field in ("ptx_atomic_count", "ptx_bar_sync_count")) or any(
            cubin.get(field) != 0 for field in ("sass_atomic_count", "sass_bar_sync_count")
        ):
            return {"status": "FAIL", "kernel": kernel.get("name"), "reason": "atomic or barrier instruction found"}
    if type(report.get("order")) is not int:
        return {"status": "HOLD", "reason": "missing derivative order"}
    if report["order"] >= 3 and report.get("case") in {"C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"}:
        if any(not any(name.startswith(prefix) for name, _ in launch_ids)
               for prefix in ("sform_a6_", "sform_bcd3_")):
            return {"status": "HOLD", "reason": "expected o3 A6/Bcd3 emitted kernel is absent"}
    if report.get("all_zero_spills") is False:
        return {"status": "FAIL", "reason": "worker spill aggregate is false"}
    return {"status": "PASS", "kernels": len(kernels)}


def run_legacy_worker(args, worker, case, dtype, order, graph, extra=()):
    if worker == "nvml_o3_200" and args.exclusive_single_gpu:
        extra = (*extra, "--exclusive-single-gpu")
    command = [sys.executable, str(BASE_DRIVER), "--worker", worker, "--case", case, "--graph", graph,
               "--dtype", dtype, "--order", str(order), "--graph-cache-dir", str(args.out_dir / "graphs"), *extra]
    env = clean_benchmark_env(args.snapshot_root)
    if worker == "o2_parity" and "serial" in extra:
        env["TE3NN_TRITON_BACKWARD_STREAMS"] = "0"
    result = run_snapshot_worker(args, command[1:], env, args.worker_timeout)
    return parse_worker_result(result, "__WAVE4C_BENCH_JSON__")


def parse_worker_result(result, marker=None):
    if isinstance(result, dict):
        return result
    raw = (result.stdout or "").strip()
    marked = next((line[len(marker):] for line in reversed(raw.splitlines()) if marker and line.startswith(marker)), None)
    stderr = result.stderr or ""
    if result.returncode and marked is None and re.search(r"\btorch\.(?:cuda\.)?OutOfMemoryError\b|\bCUDA out of memory\b", stderr, re.I):
        return {"status": "OOM", "returncode": result.returncode, "stderr_tail": stderr[-2000:]}
    try:
        row = json.loads(raw if marked is None else marked)
        if isinstance(row, dict) and (not result.returncode or row.get("status") in ("ERROR", "FAIL", "TIMEOUT", "OOM")):
            return row
    except ValueError:
        pass
    return {"status": "ERROR", "returncode": result.returncode,
            "stdout_tail": result.stdout[-2000:], "stderr_tail": result.stderr[-2000:]}


def paired_worker(args, cell, arm, fixture, output, compile_probe=False):
    command = worker_command(args, cell, arm, fixture, output)
    if arm == "upstream_e3nn_050":
        if compile_probe:
            command.extend(["--compile", "--device", "cuda"])
        env = clean_benchmark_env()
        if compile_probe:
            with tempfile.TemporaryDirectory(prefix="t-e3nn-si-compile-") as root:
                for name in ("HOME", "XDG_CACHE_HOME", "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "TORCHINDUCTOR_CACHE_DIR"):
                    path = Path(root, name.lower())
                    path.mkdir()
                    env[name] = str(path)
                result = capture_worker(command, env, args.worker_timeout)
        else:
            result = capture_worker(command, env, args.worker_timeout)
        row = parse_worker_result(result, "__UPSTREAM_E3NN_JSON__")
    else:
        result = run_snapshot_worker(args, command[1:], clean_benchmark_env(args.snapshot_root), args.worker_timeout)
        row = parse_worker_result(result, "__WAVE4C_BENCH_JSON__")
    row.update(expected_gpu_uuid=args.gpu_uuid, expected_allocation_id=args.allocation_id)
    if row.get("status") in ("OK", "PASS"):
        valid = (row.get("allocation_id") == args.allocation_id and row.get("gpu_uuid") == args.gpu_uuid
                 and row.get("fixture_sha256") == digest(fixture) and row.get("pre_cell_mem_allocated") == 0)
        if arm != "upstream_e3nn_050":
            valid &= snapshot_import_error(row.get("e3nn_file", ""), args.snapshot_root) is None
        if not valid:
            row.update(status="HOLD", strict_equivalence_pass=False, error="worker identity mismatch")
    row.setdefault("accuracy_status", "HOLD")
    row.setdefault("timing_status", "HOLD")
    row.setdefault("determinism_status", "HOLD")
    return row


def run_cold_compile_probe(args, cell):
    output = args.out_dir / "workers" / "cold_{}_{}_{}_o{}.json".format(*cell)
    output.parent.mkdir(parents=True, exist_ok=True)
    fixture = fixture_path(args.out_dir / "fixtures", *cell[:3], args.snapshot_root, args.worker_timeout)
    command = worker_command(args, cell, "te3nn_auto", fixture, output)
    with tempfile.TemporaryDirectory(prefix="t-e3nn-cold-") as root:
        env = clean_benchmark_env(args.snapshot_root)
        for name in ("home", "xdg", "triton", "extensions", "inductor", "luna", "oeq"):
            Path(root, name).mkdir()
        for name, folder in (("HOME", "home"), ("XDG_CACHE_HOME", "xdg"), ("TRITON_CACHE_DIR", "triton"),
                             ("TORCH_EXTENSIONS_DIR", "extensions"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
                             ("LUNAEQ_CACHE_DIR", "luna"), ("OEQ_CACHE_DIR", "oeq")):
            env[name] = str(Path(root, folder))
        env["PYTHONPATH"] = str(args.snapshot_root)
        result = run_snapshot_worker(args, command[1:], env, args.worker_timeout)
    return parse_worker_result(result, "__WAVE4C_BENCH_JSON__") if not isinstance(result, dict) else result


def run_si_compile_probe(args, cell):
    case, graph, dtype, order = cell
    fixture = fixture_path(args.out_dir / "fixtures", case, graph, dtype, args.snapshot_root, args.worker_timeout)
    output = args.out_dir / "workers" / "si_compile_{}_{}_{}_o{}.json".format(case, graph, dtype, order)
    return paired_worker(args, cell, "upstream_e3nn_050", fixture, output, compile_probe=True)


def validate_nvml_o3_report(report):
    from run_w4c_bench import NVML_PROBE_BYTES, valid_nvml_pulse

    samples = report.get("nvml_samples_bytes", [])
    baseline = report.get("nvml_baseline_bytes")
    synchronized = report.get("nvml_after_sync_bytes")
    scopes = {"process_pid", "process_nspid", "per_process_container_verified"}
    positive_samples = len(samples) == 200 and all(type(value) is int and value > 0 for value in samples)
    peak = max([baseline] + samples + ([synchronized] if type(synchronized) is int else [])) if positive_samples and type(baseline) is int else None
    drift_peak = peak - baseline if peak is not None and type(baseline) is int else None
    drift_sync = synchronized - baseline if type(synchronized) is int and type(baseline) is int else None
    scope_counts = report.get("nvml_scope_counts", {})
    probe = report.get("exclusive_device_probe", {})
    scope = report.get("nvml_scope")
    attributable = (
        isinstance(probe, dict) and probe.get("attempted") is True and probe.get("verified") is True
        and probe.get("source") == "usedGpuMemory" and probe.get("allocator") == "cudaMalloc"
        and type(probe.get("host_pid")) is int and probe["host_pid"] > 0
        and probe.get("probe_bytes") == NVML_PROBE_BYTES and scope_counts == {scope: 202}
        and valid_nvml_pulse(probe.get("before_bytes"), probe.get("during_bytes"), probe.get("after_bytes"))
    )
    valid_contract = (report.get("steps") == 200 and report.get("valid_nvml_samples") == 200
              and report.get("all_200_samples_valid") is True and positive_samples
              and type(baseline) is int and baseline > 0 and type(synchronized) is int and synchronized > 0
              and scope in scopes and attributable)
    status = "HOLD" if not valid_contract else "PASS" if drift_peak == 0 and drift_sync == 0 else "FAIL"
    return {"status": status, "samples": len(samples),
            "valid_samples": sum(type(value) is int and value > 0 for value in samples), "baseline_bytes": baseline,
            "after_sync_bytes": synchronized, "peak_bytes": peak,
            "drift_peak_bytes": drift_peak, "drift_after_sync_bytes": drift_sync,
            "scope": scope, "scope_counts": scope_counts, "exclusive_probe": probe}


def validate_fj_serial_pairs(pairs):
    required = {"C1|float32", "C2|float32", "C4|float32", "C6|float32", "C2|float64", "C4|float64"}
    if set(pairs) != required:
        return {"status": "HOLD", "missing": sorted(required - set(pairs)), "unexpected": sorted(set(pairs) - required)}
    failures, missing = {}, {}
    names = {"o3_" + s for s in ("g", "x", "y", "w", "rx", "ry", "rw")}
    for key, pair in pairs.items():
        fj, serial = pair.get("forkjoin", {}), pair.get("serial", {})
        if fj.get("status") != "OK" or serial.get("status") != "OK":
            missing[key] = "worker did not complete"
            continue
        diffs = (fj.get("repeat_total_diff_bytes"), serial.get("repeat_total_diff_bytes"),
                 serial.get("vs_forkjoin_total_diff_bytes"))
        hashes = [arm.get("raw_tensor_sha256") for arm in (fj, serial)]
        if any(type(n) is int and n > 0 for n in diffs):
            failures[key] = "repeat or cross-arm byte mismatch"
        elif not all(type(n) is int and n == 0 for n in diffs) or not all(
            isinstance(h, dict) and set(h) == names
            and all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in h.values()) for h in hashes
        ):
            missing[key] = "missing byte counts or seven independent output digests"
        elif hashes[0] != hashes[1]:
            failures[key] = "FJ/Serial tensor digests differ"
    return {"status": "FAIL" if failures else "HOLD" if missing else "PASS", "cells": len(pairs),
            "failures": failures, "missing_evidence": missing}


def validate_g3(nvml_cells, fj_serial_pairs):
    nvml_audits = {key: validate_nvml_o3_report(row) for key, row in nvml_cells.items()}
    if set(nvml_cells) != {"C2", "C4"}:
        nvml_status = "HOLD"
    else:
        statuses = [row["status"] for row in nvml_audits.values()]
        nvml_status = "FAIL" if "FAIL" in statuses else "HOLD" if any(value != "PASS" for value in statuses) else "PASS"
    parity = validate_fj_serial_pairs(fj_serial_pairs)
    overall = "FAIL" if nvml_status == "FAIL" or parity["status"] == "FAIL" else "PASS" if nvml_status == parity["status"] == "PASS" else "HOLD"
    return {"status": overall, "nvml_status": nvml_status, "nvml": nvml_audits, "fj_serial": parity}


def fixture_path(cache, case, graph, dtype, snapshot_root=None, timeout_s=1800):
    device = "cpu" if graph in ("tiny-8", "acc-32") else "cuda"
    namespace = "cpu"
    if device == "cuda":
        import torch
        namespace = str(torch.cuda.get_device_properties(0).uuid)
    path = Path(cache) / "v2" / namespace / f"{case}_{graph}_{dtype}.pt"
    helper = (Path(snapshot_root) / "benchmarks/h100_suite/neutral_fixtures.py") if snapshot_root else HERE / "neutral_fixtures.py"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(helper), "--case", case, "--graph", graph,
                   "--dtype", dtype, "--output", str(path), "--reference-device",
                   device]
        env = clean_benchmark_env(snapshot_root)
        result = subprocess.run(command, cwd="/tmp", env=env, capture_output=True, text=True,
                                check=False, timeout=timeout_s)
        if result.returncode:
            raise RuntimeError("fixture generation failed: {}".format(result.stderr[-2000:]))
    verify = subprocess.run([sys.executable, str(helper), "--verify", str(path), "--verify-case-graph-dtype", case, graph, dtype, "--reference-device",
                             device], cwd="/tmp",
                            env=clean_benchmark_env(snapshot_root), capture_output=True, text=True,
                            check=False, timeout=timeout_s)
    if verify.returncode:
        raise RuntimeError("snapshot fixture validation failed: {}".format(verify.stderr[-2000:]))
    return path


def worker_command(args, cell, arm, fixture, output):
    case, graph, dtype, order = cell
    if arm == "upstream_e3nn_050":
        return [sys.executable, str(HERE / "run_upstream_e3nn_worker.py"), "--python", str(args.upstream_python),
                "--wheel", str(args.upstream_wheel),
                *(["--exclusive-single-gpu"] if getattr(args, "exclusive_single_gpu", False) else []),
                "--allocation-id", args.allocation_id,
                "--expected-gpu-uuid", args.gpu_uuid,
                "--warmup", str(args.warmup), "--repeats", str(args.repeats),
                "--timeout", str(args.worker_timeout),
                "--fixture", str(fixture), "--output", str(output), "--order", str(order)]
    return [sys.executable, str(BASE_DRIVER), *(["--exclusive-single-gpu"] if getattr(args, "exclusive_single_gpu", False) else []), "--worker", "bench", "--case", case, "--graph", graph,
            "--dtype", dtype, "--backend", arm, "--order", str(order), "--warmup", str(args.warmup),
            "--repeats", str(args.repeats), "--graph-cache-dir", str(Path(args.out_dir) / "graphs"),
            "--fixture", str(fixture)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("h100", "h200", "4090_rep"), default="h100")
    parser.add_argument("--include-c8-768", action="store_true")
    parser.add_argument("--snapshot-root", type=Path, default=REPO)
    parser.add_argument("--upstream-python", type=Path, default=Path(os.environ.get("TE3NN_UPSTREAM_PYTHON", sys.executable)))
    parser.add_argument("--upstream-wheel", type=Path, default=Path(os.environ.get("TE3NN_UPSTREAM_WHEEL", "e3nn-0.5.0-py3-none-any.whl")))
    parser.add_argument("--allocation-id", default=os.environ.get("SLURM_JOB_ID", "local"))
    parser.add_argument("--exclusive-single-gpu", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results_4way_conv")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cold-compile", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--worker-timeout", type=int, default=1800)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--si-compile", action="store_true")
    parser.add_argument("--cpu-self-test", action="store_true")
    args = parser.parse_args()
    cells = cells_for_profile(args.profile, args.include_c8_768)
    if args.cpu_self_test:
        from types import SimpleNamespace
        from run_w4c_bench import resolve_benchmark_graph

        assert len(cells_for_profile("h100")) == 36
        assert len(cells_for_profile("h200")) == 24
        assert len(cells_for_profile("4090_rep")) == 15
        assert len(si_compile_cells()) == 18
        assert resolve_benchmark_graph("C1", None) == "omat-768"
        assert resolve_benchmark_graph("C8", None) == "omat-448"
        assert resolve_benchmark_graph("SOC_L1_U16_l2", None) == "spingnn-3408"
        assert resolve_benchmark_graph("SOC_L1_U16_l3", None) == "omat-768"
        assert resolve_benchmark_graph("C1", "tiny-8") == "tiny-8"
        assert snapshot_import_error(REPO / "te3nn/__init__.py", REPO) is None
        assert snapshot_import_error(REPO / "te3nn/__init__.py", Path("/tmp/not-the-snapshot")) is not None
        help_run = subprocess.run(snapshot_bootstrap(SimpleNamespace(snapshot_root=REPO), ["--help"]),
                                  cwd="/tmp", env=clean_benchmark_env(REPO), capture_output=True, text=True, check=False)
        assert help_run.returncode == 0 and "--worker" in help_run.stdout
        assert validate_g2({})["status"] == "HOLD"
        base_bytes = 100 * 2**20
        nvml = {"steps": 200, "valid_nvml_samples": 200, "nvml_samples_bytes": [base_bytes] * 200,
                "nvml_baseline_bytes": base_bytes, "nvml_after_sync_bytes": base_bytes,
                "all_200_samples_valid": True, "nvml_scope": "process_pid",
                "nvml_scope_counts": {"process_pid": 202}}
        nvml["exclusive_device_probe"] = {
            "attempted": True, "verified": True, "allocator": "cudaMalloc", "source": "usedGpuMemory",
            "host_pid": 11, "probe_bytes": 64 * 2**20, "before_bytes": base_bytes,
            "during_bytes": base_bytes + 64 * 2**20, "after_bytes": base_bytes,
        }
        hashes = {"o3_" + key: "a"*64 for key in ("g","x","y","w","rx","ry","rw")}
        valid_fj = {"status": "OK", "repeat_total_diff_bytes": 0, "raw_tensor_sha256": hashes}
        valid_serial = {**valid_fj, "vs_forkjoin_total_diff_bytes": 0}
        pairs = {key: {"forkjoin": valid_fj, "serial": valid_serial}
                 for key in ("C1|float32", "C2|float32", "C4|float32", "C6|float32", "C2|float64", "C4|float64")}
        assert validate_g3({"C2": nvml, "C4": nvml}, pairs)["status"] == "PASS"
        grown = dict(nvml, nvml_samples_bytes=[*([base_bytes] * 199), base_bytes + 4 * 2**20],
                     nvml_after_sync_bytes=base_bytes + 4 * 2**20)
        assert validate_g3({"C2": grown, "C4": nvml}, pairs)["status"] == "FAIL"
        assert validate_g3({"C2": nvml}, pairs)["status"] == "HOLD"
        assert validate_live_cubin_report({})["status"] == "HOLD"
        assert validate_nvml_o3_report(nvml)["status"] == "PASS"
        leaked = dict(nvml, nvml_samples_bytes=[*([base_bytes] * 199), base_bytes + 4 * 2**20],
                      nvml_after_sync_bytes=base_bytes + 4 * 2**20)
        assert validate_nvml_o3_report(leaked)["status"] == "FAIL"
        assert validate_nvml_o3_report(dict(nvml, nvml_scope="exclusive_device_used",
                                            exclusive_device_probe={"verified": False}))["status"] == "HOLD"
        def fake_kernel(name):
            return {"name": name, "compiled_hash": name, "ptx_available": True, "ptx_sha256": "a", "ptx_atomic_count": 0,
                    "ptx_bar_sync_count": 0, "n_spills": 0, "metadata_shared_bytes": 0,
                    "cubin": {"cubin_sha256": "b", "sass_sha256": "c", "sass_instruction_count": 1, "sass_unparsed_count": 0, "sass_atomic_count": 0,
                              "sass_bar_sync_count": 0, "sass_stl_count": 0, "sass_ldl_count": 0,
                              "local_bytes": 0, "stack_bytes": 0, "shared_bytes": 0}}
        g2 = {"case": "C1", "order": 3, "pre_cell_mem_allocated": 0, "num_a6_kernels": 1,
              "num_bcd3_kernels": 1, "all_kernel_artifacts_hashed": True, "all_ptx_sass_atomics": True,
              "all_zero_bar_sync": True, "all_zero_spills": True,
              "launched_kernels": [{"name": name, "compiled_hash": name}
                                   for name in ("sform_a6_test", "sform_bcd3_test")],
              "kernels": [fake_kernel("sform_a6_test"), fake_kernel("sform_bcd3_test")]}
        assert validate_live_cubin_report(g2)["status"] == "PASS"
        spill = json.loads(json.dumps(g2))
        spill["kernels"][0]["cubin"]["sass_stl_count"] = 3
        spill["all_zero_spills"] = False
        assert validate_live_cubin_report(spill)["status"] == "FAIL"
        valid_fj = {"status": "OK", "repeat_total_diff_bytes": 0, "raw_tensor_sha256": hashes}
        valid_serial = {"status": "OK", "repeat_total_diff_bytes": 0, "vs_forkjoin_total_diff_bytes": 0,
                        "raw_tensor_sha256": hashes}
        pairs = {key: {"forkjoin": valid_fj, "serial": valid_serial}
                 for key in ("C1|float32", "C2|float32", "C4|float32", "C6|float32", "C2|float64", "C4|float64")}
        assert validate_fj_serial_pairs(pairs)["status"] == "PASS"
        pairs["C4|float32"]["serial"]["vs_forkjoin_total_diff_bytes"] = 8
        assert validate_fj_serial_pairs(pairs)["status"] == "FAIL"
        print(json.dumps({"status": "PASS"}))
        return
    if args.plan_only:
        print(json.dumps({"profile": args.profile, "cells": [dict(case=c, graph=g, dtype=d, order=o) for c, g, d, o in cells], "arms": ARMS}, indent=2))
        return

    import torch

    args.snapshot_root = args.snapshot_root.resolve()
    args.out_dir = args.out_dir.resolve()
    args.upstream_python = args.upstream_python.expanduser().absolute()
    args.upstream_wheel = args.upstream_wheel.expanduser().absolute()
    pkg = _snapshot_pkg(args.snapshot_root)
    if pkg is None:
        raise ValueError("snapshot root does not contain te3nn/__init__.py or e3nn/__init__.py: {}".format(args.snapshot_root))
    if snapshot_import_error(args.snapshot_root / pkg / "__init__.py", args.snapshot_root):
        raise ValueError("invalid snapshot root {}".format(args.snapshot_root))
    args.upstream_python = args.upstream_python.expanduser().absolute()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / f"fourway_{args.profile}.json"
    report = json.loads(report_path.read_text()) if args.resume and report_path.exists() else {"schema": "fourway-conv-v1", "profile": args.profile, "cells": {}}
    if not torch.cuda.is_available():
        raise RuntimeError("formal convolution measurements require CUDA; use --plan-only for CPU planning")
    gpu_uuid = str(torch.cuda.get_device_properties(0).uuid)
    args.gpu_uuid = gpu_uuid
    args.exclusive_single_gpu = bool(args.exclusive_single_gpu)
    args.allocation_id = os.environ.get("SLURM_JOB_ID", args.allocation_id)
    if args.allocation_id in (None, "", "local"):
        raise RuntimeError("formal paired measurements require an explicit GPU allocation id")
    head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    for cell in cells:
        case, graph, dtype, order = cell
        key = "{}|{}|{}|o{}".format(case, graph, dtype, order)
        fixture = fixture_path(args.out_dir / "fixtures", case, graph, dtype, args.snapshot_root, args.worker_timeout)
        fixture_sha = digest(fixture)
        report["cells"].setdefault(key, {})
        for arm in ARMS:
            version = "0.5.0" if arm == "upstream_e3nn_050" else ("0.2.0" if arm == "luna" else "0.7.0" if arm == "oeq_det" else "source")
            resume_key = {
                "gpu_uuid": gpu_uuid, "allocation_id": args.allocation_id, "git_head": head,
                "snapshot_e3nn_sha256": tree_digest(args.snapshot_root),
                "driver_sha256": hashlib.sha256((digest(Path(__file__)) + digest(args.snapshot_root / "benchmarks/h100_suite/run_w4c_bench.py")).encode()).hexdigest(),
                "experiments_sha256": directory_digest(REPO / "docs/paper/experiments"),
                "env_sha256": hashlib.sha256(json.dumps({key: value for key, value in sorted(os.environ.items()) if not key.startswith("TE3NN_")}, sort_keys=True).encode()).hexdigest(),
                "fixture_sha256": fixture_sha, "resolved_variant": arm, "backend_version": version, "cache_state": "warm",
                "cold_compile_probe": args.cold_compile,
                "warmup": args.warmup, "repeats": args.repeats,
                "upstream_worker_sha256": digest(HERE / "run_upstream_e3nn_worker.py"),
                "upstream_env_sha256": hashlib.sha256((str(args.upstream_python) + digest(args.upstream_wheel)).encode()).hexdigest(),
                "fixture_helper_sha256": digest(args.snapshot_root / "benchmarks/h100_suite/neutral_fixtures.py"),
                "snapshot_root": str(args.snapshot_root),
            }
            previous = report["cells"][key].get(arm)
            if args.resume and previous:
                if previous.get("resume_key") != resume_key:
                    raise ValueError("resume provenance mismatch for {} {}".format(key, arm))
                if worker_is_complete(previous):
                    continue
            output = args.out_dir / "workers" / f"{case}_{graph}_{dtype}_o{order}_{arm}.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            payload = paired_worker(args, cell, arm, fixture, output)
            payload["strict_equivalence_pass"] = False  # requires the independent small-graph gate
            report["cells"][key][arm] = {"resume_key": resume_key, **payload}
            atomic_write_json(report_path, report)
        if args.cold_compile:
            report.setdefault("cold_compile_probes", {})[key] = run_cold_compile_probe(args, cell)
            atomic_write_json(report_path, report)
    report["accuracy_cells"] = report.get("accuracy_cells", {})
    for case in sorted({cell[0] for cell in cells}):
        for graph in ("tiny-8", "acc-32"):
            for order in range(4):
                cell = (case, graph, "float64", order)
                fixture = fixture_path(args.out_dir / "fixtures", *cell[:3], args.snapshot_root, args.worker_timeout)
                key = f"{case}|{graph}|float64|o{order}"
                report["accuracy_cells"].setdefault(key, {})
                for arm in ARMS:
                    output = args.out_dir / "workers" / (key.replace("|", "_") + "_" + arm + ".json")
                    payload = paired_worker(args, cell, arm, fixture, output)
                    report["accuracy_cells"][key][arm] = payload
                    atomic_write_json(report_path, report)
    # Env B compares directly to the frozen Env A FP64 codegen tensors.
    gates = {}
    for key, rows in report["accuracy_cells"].items():
        a, b = rows["te3nn_auto"], rows["upstream_e3nn_050"]
        errors = b.get("accuracy_tensors") or []
        order = int(key[-1])
        bound = (a.get("status") == "OK" and b.get("status") == "PASS" and b.get("ref_sha256") and b["ref_sha256"] == a.get("ref_sha256")
                 and b.get("operator_sha256") and a.get("operator_sha256") == b["operator_sha256"]
                 and a.get("fixture_sha256") == b.get("fixture_sha256") and len(errors) == (1, 3, 4, 7)[order])
        passed = (bound and small_arm_passes(a, b, "te3nn_auto", order)
                  and small_arm_passes(b, b, "upstream_e3nn_050", order)
                  and all(e["max_abs_error"] < 1e-12 for e in errors))
        gates[key] = {"status": "PASS" if passed else "FAIL" if bound else "HOLD",
                      "operator_sha256": b.get("operator_sha256"), "ref_sha256": b.get("ref_sha256"), "errors": errors}
    report["small_graph_fp64_gate"] = gates
    for key, rows in report["cells"].items():
        case, graph, dtype, order = key.split("|")
        ref = rows["upstream_e3nn_050"].get("ref_sha256")
        for arm, row in rows.items():
            small_passes = []
            for small_graph in ("tiny-8", "acc-32"):
                small_key = f"{case}|{small_graph}|float64|{order}"
                gate = gates[small_key]
                small = report["accuracy_cells"][small_key]
                small_passes.append(gate["status"] == "PASS" and gate["operator_sha256"] == row.get("operator_sha256")
                                    and small_arm_passes(small.get(arm, {}), small["upstream_e3nn_050"], arm, int(order[1:])))
            row["strict_equivalence_pass"] = bool(ref and ref == row.get("ref_sha256")
                and worker_is_complete(rows["upstream_e3nn_050"]) and row.get("accuracy_status") == "PASS"
                and worker_is_complete(row) and all(small_passes))
    report["hardware_audit_status"] = "HOLD"
    if args.si_compile:
        report["si_compile"] = {}
        for cell in si_compile_cells():
            key = "{}|{}|{}|o{}".format(*cell)
            try:
                result = run_si_compile_probe(args, cell)
            except subprocess.TimeoutExpired:
                result = {"status": "TIMEOUT", "timeout_s": args.worker_timeout}
            report["si_compile"][key] = result
            atomic_write_json(report_path, report)
    report["g2"] = {"status": "HOLD", "cells": {}}
    for case, dtype in (("C1", "float32"), ("C2", "float32"), ("C4", "float32"),
                        ("C6", "float32"), ("C2", "float64"), ("C4", "float64")):
        graph = "omat-448" if case == "C8" else "omat-768"
        row = run_legacy_worker(args, "cubin_audit", case, dtype, 3, graph)
        report["g2"]["cells"]["{}|{}|o3".format(case, dtype)] = {
            "worker": row, "audit": validate_live_cubin_report(row)}
    report["g2"]["status"] = audit_g2_cells(report["g2"]["cells"])["status"]
    report["g3"] = {"status": "HOLD", "cells": {}}
    for case in ("C2", "C4"):
        extra = ["--steps", "200"]
        row = run_legacy_worker(args, "nvml_o3_200", case, "float32", 3, "omat-768", extra)
        report["g3"]["cells"][case] = {"worker": row, "audit": validate_nvml_o3_report(row)}
    fj_pairs = {}
    for case, dtype in (("C1", "float32"), ("C2", "float32"), ("C4", "float32"),
                        ("C6", "float32"), ("C2", "float64"), ("C4", "float64")):
        graph = "omat-768"
        reference = args.out_dir / "workers" / "fj_serial_{}_{}.pt".format(case, dtype)
        forkjoin = run_legacy_worker(args, "o2_parity", case, dtype, 3, graph,
                                     ("--mode-label", "forkjoin", "--save-pt", str(reference)))
        serial = run_legacy_worker(args, "o2_parity", case, dtype, 3, graph,
                                   ("--mode-label", "serial", "--compare-pt", str(reference)))
        fj_pairs["{}|{}".format(case, dtype)] = {"forkjoin": forkjoin, "serial": serial}
    report["g3"]["pairs"] = fj_pairs
    report["g3"]["fj_serial_gate"] = validate_fj_serial_pairs(fj_pairs)
    report["g3"]["status"] = validate_g3(
        {case: row["worker"] for case, row in report["g3"]["cells"].items()}, fj_pairs
    )["status"]
    report["hardware_audit_status"] = "FAIL" if "FAIL" in (report["g2"]["status"], report["g3"]["status"]) else "PASS" if report["g2"]["status"] == report["g3"]["status"] == "PASS" else "HOLD"
    atomic_write_json(report_path, report)
    print(str(report_path))


if __name__ == "__main__":
    main()
