#!/usr/bin/env python3
"""Fast grouped-cache isolated-subprocess runner: compiles each (workload, dtype, arm) once on o0->o1->o2,
then reuses the node-local warm cache for omat-768 and accuracy checks, while keeping EVERY cell in a fresh
isolated subprocess with pre_cell_mem_allocated==0 and ALL arms of each workload on the exact same GPU."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
W3_REPO = str(SCRIPT_DIR.parents[1])
PYTHON = sys.executable
JOB_ID = os.environ.get("SLURM_JOB_ID", "local")


def groups_for_shard(shard: str):
    """Return list of (workload_spec, dtype, arm, [(graph, order), ...], acc_orders)."""
    # Each shard keeps ALL arms of a given (workload, dtype) on the EXACT SAME RTX 5090 GPU!
    G = []

    def add_group(wname, u, lmax, lam, trunc, dtype, arm, graph_orders, acc_orders):
        G.append(
            {
                "workload": wname,
                "num_features": u,
                "lmax": lmax,
                "lam_max": lam,
                "truncate": trunc,
                "dtype": dtype,
                "arm": arm,
                "graph_orders": graph_orders,
                "acc_orders": acc_orders,
            }
        )

    if shard == "u16_f32":
        for arm in ("W3_dual", "W3_expanded", "Kron", "PreW3_dual"):
            add_group(
                "U16_l2_lam2_full", 16, 2, 2, False, "float32", arm,
                [("spingnn-3408", "o0"), ("spingnn-3408", "o1"), ("spingnn-3408", "o2"),
                 ("omat-768", "o0"), ("omat-768", "o1"), ("omat-768", "o2")],
                ["o0", "o1", "o2"],
            )
        add_group(
            "U16_l2_lam2_full", 16, 2, 2, False, "float32", "Folded",
            [("spingnn-3408", "o0"), ("spingnn-3408", "o1"), ("omat-768", "o0"), ("omat-768", "o1")],
            [],
        )

    elif shard == "u16_f64":
        for arm in ("W3_dual", "W3_expanded", "Kron", "PreW3_dual"):
            add_group(
                "U16_l2_lam2_full", 16, 2, 2, False, "float64", arm,
                [("spingnn-3408", "o0"), ("spingnn-3408", "o1"), ("spingnn-3408", "o2"),
                 ("omat-768", "o0"), ("omat-768", "o1")],
                ["o0", "o1", "o2"],
            )

    elif shard == "u32":
        for arm in ("W3_dual", "W3_expanded", "Kron"):
            add_group(
                "U32_l2_lam2_full", 32, 2, 2, False, "float32", arm,
                [("spingnn-3408", "o0"), ("spingnn-3408", "o1"), ("spingnn-3408", "o2"),
                 ("omat-768", "o0"), ("omat-768", "o1"), ("omat-768", "o2")],
                ["o0", "o1", "o2"],
            )
        add_group(
            "U32_l2_lam2_full", 32, 2, 2, False, "float32", "PreW3_dual",
            [("spingnn-3408", "o0"), ("spingnn-3408", "o1")],
            [],
        )
        for arm in ("W3_dual", "Kron"):
            add_group(
                "U32_l2_lam2_full", 32, 2, 2, False, "float64", arm,
                [("spingnn-3408", "o0"), ("spingnn-3408", "o1")],
                ["o0", "o1", "o2"],
            )

    elif shard == "trunc":
        for arm in ("W3_dual", "W3_expanded", "Kron", "PreW3_dual"):
            add_group(
                "U16_l2_lam2_trunc", 16, 2, 2, True, "float32", arm,
                [("spingnn-3408", "o0"), ("spingnn-3408", "o1"), ("spingnn-3408", "o2")],
                ["o0", "o1", "o2"],
            )
        for arm in ("W3_dual", "W3_expanded", "Kron", "PreW3_dual"):
            add_group(
                "U16_l2_lam2_trunc", 16, 2, 2, True, "float64", arm,
                [("spingnn-3408", "o0"), ("spingnn-3408", "o1")],
                ["o0", "o1", "o2"],
            )

    elif shard == "lam1":
        for arm in ("Kron", "W3_dual"):
            add_group(
                "U16_l2_lam1_full", 16, 2, 1, False, "float32", arm,
                [("spingnn-3408", "o0"), ("spingnn-3408", "o1"), ("spingnn-3408", "o2"),
                 ("omat-768", "o0"), ("omat-768", "o1"), ("omat-768", "o2")],
                ["o0", "o1", "o2"],
            )
            add_group(
                "U16_l2_lam1_full", 16, 2, 1, False, "float64", arm,
                [("spingnn-3408", "o0"), ("spingnn-3408", "o1"),
                 ("omat-768", "o0"), ("omat-768", "o1")],
                ["o0", "o1", "o2"],
            )

    return G


def make_clean_env(repo: str, cache_root: Path, arm: str, lam_max: int):
    from audit_utils import clean_benchmark_env
    env = {k: v for k, v in clean_benchmark_env(repo).items()
           if not k.startswith(("TRITON_", "TORCHINDUCTOR_"))}

    for sub in ("triton", "torch_extensions", "inductor"):
        (cache_root / sub).mkdir(parents=True, exist_ok=True)
    env["TRITON_CACHE_DIR"] = str(cache_root / "triton")
    env["TORCH_EXTENSIONS_DIR"] = str(cache_root / "torch_extensions")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor")
    env["NVIDIA_TF32_OVERRIDE"] = "0"

    if arm == "Kron":
        env["TE3NN_TRITON_NOSOC"] = "kron"
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", choices=["u16_f32", "u16_f64", "u32", "trunc", "lam1"], required=True)
    ap.add_argument("--out-dir", default=str(SCRIPT_DIR / "results_nosoc"))
    ap.add_argument("--pre-w3-repo", default="", help="Optional path to pre-Wave-3 checkout for PreW3_dual ablation")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pre_w3_repo = args.pre_w3_repo

    import torch
    import triton

    gpu_info = {
        "hostname": os.uname().nodename,
        "slurm_job_id": JOB_ID,
        "shard": args.shard,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "capability": list(torch.cuda.get_device_capability(0)),
        "total_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
    }
    print(f"FAST SHARD {args.shard} GPU INFO:", json.dumps(gpu_info), flush=True)

    groups = groups_for_shard(args.shard)
    if not pre_w3_repo:
        groups = [g for g in groups if g["arm"] != "PreW3_dual"]
    bench_records = []
    acc_records = []
    jsonl_bench = out_dir / f"fast_bench_{args.shard}.jsonl"
    jsonl_acc = out_dir / f"fast_acc_{args.shard}.jsonl"
    for p in (jsonl_bench, jsonl_acc):
        if p.exists():
            p.unlink()

    t_start = time.perf_counter()

    for gi, grp in enumerate(groups):
        repo = pre_w3_repo if grp["arm"] == "PreW3_dual" else W3_REPO
        cache_root = Path(tempfile.mkdtemp(prefix="w3_grp_{}_{}_".format(JOB_ID, args.shard)))
        env = make_clean_env(repo, cache_root, grp["arm"], grp["lam_max"])

        print(f"\n=== Group {gi+1}/{len(groups)}: {grp['workload']} {grp['dtype']} {grp['arm']} ===", flush=True)
        seen_orders = set()
        cum_cold_s = {}
        running_cold_sum = 0.0

        try:
            for ci, (graph, order) in enumerate(grp["graph_orders"]):
                if not seen_orders:
                    cache_state = "cold"
                elif order not in seen_orders:
                    cache_state = "cold_inc"
                else:
                    cache_state = "warm"

                out_json = cache_root / f"cell_{ci}.json"
                cmd = [
                    PYTHON,
                    str(SCRIPT_DIR / "run_nosoc_cell.py"),
                    "--repo", repo,
                    "--workload-name", grp["workload"],
                    "--num-features", str(grp["num_features"]),
                    "--lmax", str(grp["lmax"]),
                    "--lam-max", str(grp["lam_max"]),
                    "--graph", graph,
                    "--dtype", grp["dtype"],
                    "--order", order,
                    "--arm", grp["arm"],
                    "--cache-state", cache_state,
                    "--warmup", "10",
                    "--reps", "30",
                    "--output-json", str(out_json),
                ]
                if grp["truncate"]:
                    cmd.append("--truncate")

                t0 = time.perf_counter()
                try:
                    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=360)
                    wall_s = time.perf_counter() - t0
                    if proc.stdout:
                        print(proc.stdout.strip(), flush=True)
                    if proc.returncode == 0 and out_json.is_file():
                        rec = json.loads(out_json.read_text())
                        rec["subprocess_wall_s"] = round(wall_s, 3)
                        if cache_state in ("cold", "cold_inc"):
                            running_cold_sum += rec["cold_compile_s"]
                            cum_cold_s[order] = round(running_cold_sum, 4)
                        rec["cumulative_cold_compile_s"] = cum_cold_s.get(order)
                    else:
                        rec = {
                            "status": "error",
                            "workload": grp["workload"],
                            "graph": graph,
                            "dtype": grp["dtype"],
                            "order": order,
                            "arm": grp["arm"],
                            "cache_state": cache_state,
                            "returncode": proc.returncode,
                            "stderr_tail": "\n".join((proc.stderr or "").splitlines()[-25:]),
                        }
                        print(f"[ERR] {graph} {order} rc={proc.returncode}\n{rec['stderr_tail']}", flush=True)
                except subprocess.TimeoutExpired:
                    rec = {
                        "status": "timeout",
                        "workload": grp["workload"],
                        "graph": graph,
                        "dtype": grp["dtype"],
                        "order": order,
                        "arm": grp["arm"],
                        "cache_state": cache_state,
                        "timeout_s": 360,
                    }
                    print(f"[TIMEOUT] {graph} {order} >360s", flush=True)

                seen_orders.add(order)
                bench_records.append(rec)
                with jsonl_bench.open("a") as f:
                    f.write(json.dumps(rec) + "\n")

            # Accuracy checks for this (workload, dtype, arm) reusing warm cache!
            for ai, order in enumerate(grp["acc_orders"]):
                out_json = cache_root / f"acc_{ai}.json"
                acc_rec = None
                for graph_choice in ("spingnn-3408", "small-32-256"):
                    cmd = [
                        PYTHON,
                        str(SCRIPT_DIR / "run_nosoc_accuracy.py"),
                        "--repo", repo,
                        "--workload-name", grp["workload"],
                        "--num-features", str(grp["num_features"]),
                        "--lmax", str(grp["lmax"]),
                        "--lam-max", str(grp["lam_max"]),
                        "--graph", graph_choice,
                        "--dtype", grp["dtype"],
                        "--order", order,
                        "--arm", grp["arm"],
                        "--output-json", str(out_json),
                    ]
                    if grp["truncate"]:
                        cmd.append("--truncate")
                    try:
                        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240)
                        if proc.stdout:
                            print(proc.stdout.strip(), flush=True)
                        if proc.returncode == 0 and out_json.is_file():
                            acc_rec = json.loads(out_json.read_text())
                            if graph_choice != "spingnn-3408":
                                acc_rec["fallback_from_graph"] = "spingnn-3408"
                            break
                        if "OutOfMemoryError" in (proc.stderr or "") and graph_choice == "spingnn-3408":
                            print(f"[ACC OOM on spingnn-3408, falling back to small-32-256]", flush=True)
                            continue
                        err_tail = "\n".join((proc.stderr or "").splitlines()[-15:])
                        acc_rec = {
                            "status": "error",
                            "workload": grp["workload"],
                            "graph": graph_choice,
                            "dtype": grp["dtype"],
                            "order": order,
                            "arm": grp["arm"],
                            "returncode": proc.returncode,
                            "stderr_tail": err_tail,
                        }
                        print(f"[ACC ERR] {order} rc={proc.returncode}\n{err_tail}", flush=True)
                        break
                    except subprocess.TimeoutExpired:
                        acc_rec = {
                            "status": "timeout",
                            "workload": grp["workload"],
                            "graph": graph_choice,
                            "dtype": grp["dtype"],
                            "order": order,
                            "arm": grp["arm"],
                        }
                        print(f"[ACC TIMEOUT] {order}", flush=True)
                        break
                acc_records.append(acc_rec)
                with jsonl_acc.open("a") as f:
                    f.write(json.dumps(acc_rec) + "\n")
        finally:
            shutil.rmtree(cache_root, ignore_errors=True)

    wall_total = round(time.perf_counter() - t_start, 2)
    (out_dir / f"fast_bench_{args.shard}.json").write_text(
        json.dumps({"gpu": gpu_info, "wall_s": wall_total, "cells": bench_records}, indent=2)
    )
    (out_dir / f"fast_acc_{args.shard}.json").write_text(
        json.dumps(
            {
                "gpu": gpu_info,
                "wall_s": wall_total,
                "all_passed": all(r.get("status") == "ok" and r.get("passed") is True for r in acc_records),
                "checks": acc_records,
            },
            indent=2,
        )
    )
    print(f"\nDONE SHARD {args.shard} in {wall_total:.1f}s ({len(bench_records)} bench, {len(acc_records)} acc)", flush=True)


if __name__ == "__main__":
    main()
