#!/usr/bin/env python3
"""Portable isolated-subprocess runner for Live OpenEquivariance 0.7.0 (det) o0/o1/o2 on H100/H200/4090/5090."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MAIN_SCRIPT = str(BASE_DIR / "run_w4c_bench.py")
RESULT_MARKER = "__WAVE4C_BENCH_JSON__"

LUNA_GRAPHS = {
    "C1": "omat-768",
    "C2": "omat-768",
    "C3": "omat-768",
    "C4": "omat-768",
    "C5": "omat-768",
    "C6": "omat-768",
    "C7": "omat-768",
    "C8": "omat-448",
}


def run_one(case: str, graph: str, dtype: str, order: int, graph_cache: str, cuda_arch: str) -> dict:
    env = os.environ.copy()
    env["TORCH_CUDA_ARCH_LIST"] = cuda_arch
    for k in list(env):
        if k.startswith("TE3NN_"):
            env.pop(k, None)
    cmd = [
        sys.executable,
        MAIN_SCRIPT,
        "--worker",
        "bench",
        "--case",
        case,
        "--graph",
        graph,
        "--dtype",
        dtype,
        "--backend",
        "oeq_det",
        "--order",
        str(order),
        "--warmup",
        "5",
        "--repeats",
        "15",
        "--graph-cache-dir",
        graph_cache,
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    for line in reversed((proc.stdout or "").splitlines()):
        if line.startswith(RESULT_MARKER):
            return json.loads(line[len(RESULT_MARKER) :])
    return {
        "status": "ERROR",
        "returncode": proc.returncode,
        "stderr_tail": "\n".join(((proc.stderr or "") + "\n" + (proc.stdout or "")).splitlines()[-25:]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=str(BASE_DIR / "results_oeq"))
    p.add_argument("--graph-cache-dir", default="/tmp/w4c_oeq_graphs")
    args = p.parse_args()

    import torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(BASE_DIR))
    import run_w4c_bench as m

    for gname in ("omat-768", "omat-448"):
        m.build_or_load_graph(gname, args.graph_cache_dir)

    prop = torch.cuda.get_device_properties(0)
    cuda_arch = os.environ.get("TORCH_CUDA_ARCH_LIST") or f"{prop.major}.{prop.minor}"

    cells = []
    for c in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"):
        for o in (0, 1, 2):
            cells.append((c, LUNA_GRAPHS[c], "float32", o))
    for c in ("C2", "C4"):
        for o in (0, 1, 2):
            cells.append((c, LUNA_GRAPHS[c], "float64", o))

    out = {
        "hostname": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "gpu": {"name": prop.name, "cc": f"{prop.major}.{prop.minor}"},
        "oeq_benchmarks": {},
    }
    t0 = time.perf_counter()
    for i, (c, g, dt, o) in enumerate(cells, 1):
        key = f"{c}|{dt}|oeq_det|o{o}"
        res = run_one(c, g, dt, o, args.graph_cache_dir, cuda_arch)
        out["oeq_benchmarks"][key] = res
        med = (res.get("stage_gpu_ms") or {}).get("median")
        iqr = (res.get("stage_gpu_ms") or {}).get("iqr")
        mem = res.get("peak_alloc_mib")
        print(
            f"[OEQ {i:2d}/{len(cells)}] {key:28s} {res.get('status'):6s} med={med}ms iqr={iqr}ms mem={mem}MiB T+{time.perf_counter()-t0:.0f}s",
            flush=True,
        )
        (out_dir / "audit_oeq_o0_o2.json").write_text(json.dumps(out, indent=2))
    print(f"DONE OEQ in {time.perf_counter()-t0:.1f}s -> {out_dir / 'audit_oeq_o0_o2.json'}", flush=True)


if __name__ == "__main__":
    main()
