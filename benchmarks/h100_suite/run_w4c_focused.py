#!/usr/bin/env python3
"""Focused Wave 4C RTX 5090 benchmark & verification runner.

Uses 8-worker parallel Luna nvcc prewarm (~5 min instead of ~45 min serial)
and directly evaluates ALL Wave 4C targets on the exact same RTX 5090 node:
  1. o3 FP32 (C1, C2, C4, C6): T-e3nn Wave 4C (fork-join & serial) vs Live Luna 0.2.0,
     including exact 0-byte uint8 parity, 200-step unsync NVML drift, and strict
     live cubin/PTX audit (num_a6 > 0, num_bcd3 > 0, 0 spills, 0 SMEM, 0 atomics, 0 bar.sync).
  2. FP64 (C2, C4) o0, o1, o2, o3: T-e3nn Wave 4C vs Live Luna 0.2.0 (verifying BU=64 static_bcd + o3).
  3. lmax=5 (C7, C8) FP32 o0, o1, o2: T-e3nn Wave 4C vs Live Luna 0.2.0.
  4. C2 FP32 o1 & o2 re-check (verifying single-bundle static_bcd).
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
BASE_SCRIPT = str(BASE_DIR / "run_w4c_bench.py")

sys.path.insert(0, str(BASE_DIR))
from audit_utils import atomic_write_json, clean_benchmark_env, sha256_file
from run_4way_conv import validate_live_cubin_report, validate_nvml_o3_report
from run_w4c_bench import (  # noqa: E402
    resolve_benchmark_graph,
    build_or_load_graph,
    graph_cache_path,
    sha256_file as graph_file_sha256,
    run_subproc,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=str(BASE_DIR))
    p.add_argument("--graph-cache-dir", default="/tmp/w4c_focused_graphs")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--exclusive-single-gpu", action="store_true")
    p.add_argument("--include-c8-768", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    import torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "w4c_focused_results.json"
    py = sys.executable
    t0 = time.perf_counter()

    clean_env = clean_benchmark_env(BASE_DIR.parents[1])
    def _read_git_head(repo: Path) -> str:
        try:
            return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            head_txt = (repo / ".git" / "HEAD").read_text().strip()
            if head_txt.startswith("ref: "):
                ref_file = repo / ".git" / head_txt[5:].strip()
                if ref_file.exists():
                    return ref_file.read_text().strip()
            return head_txt

    prop = torch.cuda.get_device_properties(0)
    clean_env.setdefault("TORCH_CUDA_ARCH_LIST", f"{prop.major}.{prop.minor}")
    repo = BASE_DIR.parents[1]
    sources = {p.relative_to(repo).as_posix(): sha256_file(p) for p in sorted((repo / "te3nn").rglob("*"))
               if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")}
    for driver in (Path(BASE_SCRIPT), Path(__file__).resolve()):
        sources[driver.relative_to(repo).as_posix()] = sha256_file(driver)
    graph_digests = {}
    for name in ("omat-448", "omat-768", "acc-32", "tiny-8"):
        build_or_load_graph(name, args.graph_cache_dir)
        graph_digests[name] = graph_file_sha256(graph_cache_path(name, args.graph_cache_dir))
    resume_key = {
        "graph_digests": graph_digests,
        "gpu_uuid": str(prop.uuid),
        "device_name": prop.name,
        "compute_capability": f"{prop.major}.{prop.minor}",
        "git_head": _read_git_head(repo),
        "source_sha256": hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "exclusive_single_gpu": args.exclusive_single_gpu,
    }
    if args.resume and out_json.exists():
        data = json.loads(out_json.read_text())
        if data.get("resume_key") != resume_key:
            raise ValueError("focused resume_key mismatch: GPU, source, graph or timing provenance differs")
        for sec in ("prewarm_luna", "cells", "o3_forkjoin_vs_serial", "o3_nvml_200_step", "live_cubin_audit"):
            data.setdefault(sec, {})
    else:
        data = {
            "schema": "wave4c-focused-v1",
            "device_name": prop.name,
            "compute_capability": f"{prop.major}.{prop.minor}",
            "hostname": os.uname().nodename,
            "git_head": resume_key["git_head"],
            "resume_key": resume_key,
            "prewarm_luna": {},
            "cells": {},
            "o3_forkjoin_vs_serial": {},
            "o3_nvml_200_step": {},
            "live_cubin_audit": {},
        }

    def save():
        atomic_write_json(out_json, data)

    # Phase 1: Parallel Luna prewarm (8 workers x MAX_JOBS=1, exact --order int!)
    all_prewarm_specs = [
        ("C1", "float32", 3),
        ("C2", "float32", 3),
        ("C4", "float32", 3),
        ("C6", "float32", 3),
        ("C7", "float32", 2),
        ("C8", "float32", 2),
        ("C2", "float64", 3),
        ("C4", "float64", 3),
    ]
    # Phase 2 specs defined early so --resume only prewarms needed Luna cases!
    bench_specs = [
        ("C1", "float32", 3),
        ("C2", "float32", 3),
        ("C4", "float32", 3),
        ("C6", "float32", 3),
        ("C2", "float32", 1),
        ("C2", "float32", 2),
        ("C2", "float64", 0),
        ("C2", "float64", 1),
        ("C2", "float64", 2),
        ("C2", "float64", 3),
        ("C4", "float64", 0),
        ("C4", "float64", 1),
        ("C4", "float64", 2),
        ("C4", "float64", 3),
        ("C7", "float32", 0),
        ("C7", "float32", 1),
        ("C7", "float32", 2),
        ("C8", "float32", 0),
        ("C8", "float32", 1),
        ("C8", "float32", 2),
    ]
    bench_specs = [(case, dtype, order, resolve_benchmark_graph(case, None)) for case, dtype, order in bench_specs]
    if args.include_c8_768:
        bench_specs.extend(("C8", "float32", order, "omat-768") for order in range(3))

    def cell_key(case, dtype, order, graph):
        return f"{case}|{graph}|{dtype}|o{order}" if case == "C8" else f"{case}|{dtype}|o{order}"

    # Older focused reports dispatched all unqualified C8 rows to omat-768.
    for order in range(3):
        old = data["cells"].pop(f"C8|float32|o{order}", {})
        for arm, row in old.items():
            key = cell_key("C8", "float32", order, row.get("graph") or "omat-768")
            data["cells"].setdefault(key, {}).setdefault(arm, row)
    needed_luna = set()
    for case, dtype, order, graph in bench_specs:
        key = cell_key(case, dtype, order, graph)
        previous = (data["cells"].get(key) or {}).get("luna", {})
        if previous.get("status") != "OK" or previous.get("graph") != graph:
            needed_luna.add((case, dtype))
    prewarm_specs = [s for s in all_prewarm_specs if (s[0], s[1]) in needed_luna]
    print(f"=== Phase 1: Parallel Luna prewarm ({len(prewarm_specs)} workers) ===", flush=True)

    def _prewarm(spec):
        case, dtype, max_order = spec
        env = clean_env.copy()
        env["MAX_JOBS"] = "1"
        cmd = [
            py,
            BASE_SCRIPT,
            "--worker",
            "prewarm_luna",
            "--case",
            case,
            "--dtype",
            dtype,
            "--order",
            str(max_order),
            "--graph-cache-dir",
            args.graph_cache_dir,
        ]
        return f"{case}|{dtype}", run_subproc(cmd, env, timeout_s=1200)

    if prewarm_specs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(prewarm_specs))) as ex:
            for key, res in ex.map(_prewarm, prewarm_specs):
                data["prewarm_luna"][key] = res
                print(
                    f"[PREWARM] {key:14s} status={res.get('status')} max_o={res.get('max_order')} jit={res.get('cold_jit_s')}s wall={res.get('elapsed_s')}s",
                    flush=True,
                )
        save()

    # Phase 2: Head-to-head timing on exact same GPU
    print("\n=== Phase 2: Head-to-Head T-e3nn Wave 4C vs Live Luna 0.2.0 ===", flush=True)
    for case, dtype, order, graph in bench_specs:
        key = cell_key(case, dtype, order, graph)
        data["cells"].setdefault(key, {})
        for backend in ("te3nn_auto", "luna"):
            previous = data["cells"][key].get(backend) or {}
            if previous.get("status") == "OK" and previous.get("graph") == graph:
                continue
            cmd = [
                py,
                BASE_SCRIPT,
                "--worker",
                "bench",
                "--case",
                case,
                "--graph",
                graph,
                "--dtype",
                dtype,
                "--backend",
                backend,
                "--order",
                str(order),
                "--warmup",
                str(args.warmup),
                "--repeats",
                str(args.repeats),
                "--graph-cache-dir",
                args.graph_cache_dir,
            ]
            if args.exclusive_single_gpu:
                cmd.append("--exclusive-single-gpu")
            timeout_s = 1200 if order == 3 else 600
            res = run_subproc(cmd, clean_env.copy(), timeout_s=timeout_s)
            data["cells"][key][backend] = res
            med = (res.get("stage_gpu_ms") or {}).get("median")
            cum = (res.get("cum_gpu_ms") or {}).get("median")
            mem = res.get("peak_alloc_mib")
            jit = res.get("cold_jit_s")
            print(
                f"[CELL] {key:18s} {backend:10s} {res.get('status'):6s} stage={med} ms cum={cum} ms mem={mem} MiB jit={jit}s",
                flush=True,
            )
        save()

    # Phase 3: o3 Fork-Join vs Serial bitwise parity + 200-step NVML + live cubin/PTX audit
    print("\n=== Phase 3: o3 Determinism, 200-step NVML, & Live Cubin/PTX Audit ===", flush=True)
    for case, dtype in (("C1", "float32"), ("C2", "float32"), ("C4", "float32"), ("C6", "float32"), ("C2", "float64"), ("C4", "float64")):
        tag = f"{case}|{dtype}|o3"
        if not (data["o3_forkjoin_vs_serial"].get(tag) or {}).get("zero_differing_uint8_bytes"):
            pt_fj = str(out_dir / f"tmp_fj_{case}_{dtype}_o3.pt")
            cmd_fj = [
                py, BASE_SCRIPT, "--worker", "o2_parity",
                "--case", case, "--graph", "omat-768", "--dtype", dtype, "--order", "3",
                "--mode-label", "forkjoin", "--save-pt", pt_fj,
                "--graph-cache-dir", args.graph_cache_dir,
            ]
            res_fj = run_subproc(cmd_fj, clean_env.copy(), timeout_s=900)
            env_ser = clean_env.copy()
            env_ser["TE3NN_TRITON_BACKWARD_STREAMS"] = "0"
            cmd_ser = [
                py, BASE_SCRIPT, "--worker", "o2_parity",
                "--case", case, "--graph", "omat-768", "--dtype", dtype, "--order", "3",
                "--mode-label", "serial", "--compare-pt", pt_fj,
                "--graph-cache-dir", args.graph_cache_dir,
            ]
            res_ser = run_subproc(cmd_ser, env_ser, timeout_s=900)
            try:
                os.unlink(pt_fj)
            except OSError:
                pass
            zero_diff = (
                res_fj.get("status") == "OK"
                and res_ser.get("status") == "OK"
                and res_fj.get("repeat_total_diff_bytes") == 0
                and res_ser.get("repeat_total_diff_bytes") == 0
                and res_ser.get("vs_forkjoin_total_diff_bytes") == 0
            )
            data["o3_forkjoin_vs_serial"][tag] = {
                "forkjoin": res_fj,
                "serial": res_ser,
                "zero_differing_uint8_bytes": zero_diff,
            }
            print(
                f"[FJ/SER] {tag:18s} ok={zero_diff} fj_rep={res_fj.get('repeat_total_diff_bytes')} ser_rep={res_ser.get('repeat_total_diff_bytes')} cross={res_ser.get('vs_forkjoin_total_diff_bytes')}",
                flush=True,
            )
            save()

        # Live cubin + PTX audit (strictly requires num_a6 > 0, num_bcd3 > 0, all_ptx_available, 0 spills/SMEM/atomics/bar.sync)
        if validate_live_cubin_report(data["live_cubin_audit"].get(tag) or {})["status"] != "PASS":
            cmd_cubin = [
                py, BASE_SCRIPT, "--worker", "cubin_audit",
                "--case", case, "--dtype", dtype, "--order", "3",
                "--graph-cache-dir", args.graph_cache_dir,
            ]
            cubin = run_subproc(cmd_cubin, clean_env.copy(), timeout_s=900)
            cubin["audit"] = validate_live_cubin_report(cubin)
            cubin["resource_checks_pass"] = cubin["audit"]["status"] == "PASS"
            data["live_cubin_audit"][tag] = cubin
            print(
                f"[CUBIN]  {tag:18s} pass={cubin['resource_checks_pass']} a6={cubin.get('num_a6_kernels')} bcd3={cubin.get('num_bcd3_kernels')} ptx={cubin.get('all_ptx_available')} spills_ok={cubin.get('all_zero_spills')} max_regs={cubin.get('max_regs')}",
                flush=True,
            )
            save()

    # 200-step unsynchronized o3 NVML residency on C2 & C4 FP32
    for case in ("C2", "C4"):
        if validate_nvml_o3_report(data["o3_nvml_200_step"].get(case) or {})["status"] == "PASS":
            continue
        cmd_nvml = [
            py, BASE_SCRIPT, "--worker", "nvml_o3_200",
            "--case", case, "--graph", "omat-768", "--dtype", "float32", "--mode-label", "forkjoin",
            "--steps", "200", "--warmup", str(args.warmup),
            "--graph-cache-dir", args.graph_cache_dir,
        ]
        if args.exclusive_single_gpu:
            cmd_nvml.append("--exclusive-single-gpu")
        nvml = run_subproc(cmd_nvml, clean_env.copy(), timeout_s=900)
        nvml["zero_mib_drift"] = validate_nvml_o3_report(nvml)["status"] == "PASS"
        data["o3_nvml_200_step"][case] = nvml
        print(f"[NVML]   {case}|float32|o3 drift_peak={nvml.get('nvml_drift_peak_mib')} MiB zero={nvml['zero_mib_drift']}", flush=True)
        save()

    data["total_wall_s"] = round(time.perf_counter() - t0, 2)
    save()
    print(f"\n=== WAVE 4C FOCUSED BENCH DONE in {data['total_wall_s']}s -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
