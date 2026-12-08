#!/usr/bin/env python3
"""Isolated Subprocess Wrapper for End-to-End Multi-Layer MLIPs (exp2_e2e_mlip.py).

Uses the exact Workload, Potential, step, gradient_check, and chunked-reference
definitions from docs/paper/experiments/exp2_e2e_mlip.py on commit 9e9895a, while
strictly enforcing:
  - Isolated subprocess per (model, graph, dtype, variant)
  - torch.cuda.memory_allocated() == 0 before setup
  - ZERO hidden TE3NN_* performance env vars (explicit TE3NN_TRITON_NOSOC=kron ONLY
    on the legacy 'kron' ablation arm; default 'factorized-dual' sets ZERO env vars!)
  - Strict IEEE (allow_tf32=False, float32_matmul_precision="highest") + deterministic
  - Raw-byte uint8 determinism check on force_training
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
from audit_utils import clean_benchmark_env, numerical_env, output_signature, tensor_error, mlip_inputs, mlip_input_digest, sha256_file

REPO_PATH = str(Path(__file__).resolve().parents[2])
EXP2_DIR = str(Path(REPO_PATH) / "docs" / "paper" / "experiments")
RESULT_MARKER = "__E2E_CELL_JSON__"

MODEL_VARIANTS = {
    "o3-l2": ("codegen", "triton", "luna", "oeq"),
    "o3-l3": ("codegen", "triton", "luna", "oeq"),
    "soc-l2": ("codegen", "triton", "luna", "oeq"),
    "hybrid-lambda2": ("codegen", "folded", "kron", "factorized-dual"),
}


def measure_cuda_and_wall(step_fn, model, workload, mode, warmup, repeats, signatures):
    import torch

    for _ in range(warmup):
        signatures.append(output_signature(step_fn(model, workload, mode)))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    wall_ms = []
    ev_ms = []
    for _ in range(repeats):
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        ev_s.record()
        values = step_fn(model, workload, mode)
        ev_e.record()
        torch.cuda.synchronize()
        wall_ms.append((time.perf_counter() - t0) * 1e3)
        ev_ms.append(float(ev_s.elapsed_time(ev_e)))
        signatures.append(output_signature(values))
        del values

    med_wall = float(statistics.median(wall_ms))
    med_ev = float(statistics.median(ev_ms))
    return {
        "median_ms": round(med_wall, 4),
        "median_event_ms": round(med_ev, 4),
        "samples_ms": [round(x, 4) for x in wall_ms],
        "steps_per_second": round(1e3 / med_wall, 4),
        "atoms_per_second": round(workload.stats["num_nodes"] * (1e3 / med_wall), 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (2**20), 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (2**20), 2),
    }


def repeat_verdict(baseline, repeats):
    return {"bitwise_uint8_equal": bool(repeats) and all(item == baseline for item in repeats),
            "first_output_sha256": baseline, "repeat_output_sha256": repeats}


def worker_run(args):
    import torch

    sys.path.insert(0, REPO_PATH)
    sys.path.insert(0, EXP2_DIR)
    import exp2_e2e_mlip as exp2

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.cuda.set_device(0)
    pre_alloc = int(torch.cuda.memory_allocated(0))
    pre_res = int(torch.cuda.memory_reserved(0))
    assert pre_alloc == 0, f"pre_alloc={pre_alloc}"
    assert pre_res == 0, f"pre_res={pre_res}"

    # Strict audit check on TE3NN_* env vars
    if args.arm == "kron":
        os.environ["TE3NN_TRITON_NOSOC"] = "kron"
    else:
        for k in list(os.environ):
            if k.startswith("TE3NN_") and k not in ("TE3NN_CACHE_DIR", "TE3NN_TRITON_CACHE_DIR"):
                raise RuntimeError(f"Forbidden TE3NN env var {k}={os.environ[k]} for arm {args.arm}")

    dtype = exp2.DTYPES[args.dtype]
    exp2.numerical_environment(dtype, 1)
    torch.set_float32_matmul_precision("highest")

    ref_dir = Path(args.ref_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)

    row = {
        "status": "ran",
        "model": args.model,
        "graph": args.graph,
        "dtype": args.dtype,
        "variant": args.arm,
        "env_TE3NN_TRITON_NOSOC": os.environ.get("TE3NN_TRITON_NOSOC"),
        "pre_cell_mem_allocated": pre_alloc,
        "pre_cell_mem_reserved": pre_res,
        "numerical_env": numerical_env(), "modes": {},
    }

    try:
        workload = exp2.Workload(args.graph, dtype)
        model = exp2.Potential(args.model, args.arm, workload).cuda()
        model.prepare(workload)
        if getattr(args, "bundle", None):
            row.update(gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                       allocation_id=os.environ.get("SLURM_JOB_ID") or os.environ.get("PHASE1_ALLOCATION_ID"),
                       fixture_sha256=sha256_file(args.bundle),
                       input_sha256=mlip_input_digest(mlip_inputs(model, workload), model.named_parameters()))
        row["graph_stats"] = workload.stats
        row["parameters"] = sum(p.numel() for p in model.parameters())
    except Exception as exc:
        row["status"] = "oom" if exp2.cuda_oom(exc) else "setup_error"
        row["error"] = f"{type(exc).__name__}: {exc}"
        print(f"{RESULT_MARKER}{json.dumps(row)}", flush=True)
        return

    modes = tuple(args.modes.split(","))
    for mode in modes:
        mres = {}
        t0 = time.monotonic()
        ref_path = ref_dir / f"codegen-{mode}.pt"
        chunked_path = ref_dir / f"codegen-chunked-{mode}.pt"
        try:
            state = exp2.detached_step(model, workload, mode)
            impls = []
            for layer in model.interactions:
                expected = exp2.convolution_backend(args.arm)
                actual = layer.conv.last_impl
                if actual != expected:
                    raise RuntimeError(f"expected {expected}, observed {actual}")
                impls.append({
                    "backend": actual,
                    "nosoc_variant": getattr(layer.conv, "nosoc_variant", None),
                })
            mres["implementations"] = impls
            mres["first_step_s"] = round(time.monotonic() - t0, 3)

            reference = None
            if args.arm == "codegen":
                torch.save(state, ref_path)
                reference = state
            elif ref_path.is_file() or chunked_path.is_file():
                reference = torch.load(ref_path if ref_path.is_file() else chunked_path,
                                       map_location="cpu", weights_only=True)
            if reference is None:
                mres["verification"] = {"status": "reference_unavailable"}
            else:
                tol = (1e-5, 1.3e-6) if args.dtype == "fp32" else (1e-10, 1e-9)
                errors = {k: tensor_error(k, state[k], reference[k], atol=tol[0], rtol=tol[1])
                          for k in state.keys() & reference.keys()}
                match = state.keys() == reference.keys() and all(e["passed"] for e in errors.values())
                mres["verification"] = {"status": "ok" if match else "mismatch", "tensors": errors}
            baseline = output_signature(state)
            signatures = []
            del state
            torch.cuda.empty_cache()

            # Adaptive repeats for very slow codegen cells
            t_p0 = time.perf_counter()
            probe = exp2.step(model, workload, mode)
            torch.cuda.synchronize()
            probe_s = time.perf_counter() - t_p0
            signatures.append(output_signature(probe))
            del probe
            warmup = args.warmup
            repeats = args.repeats
            if probe_s > 0.5:
                warmup = min(warmup, 2)
                repeats = min(repeats, 5)
            elif probe_s > 0.15:
                warmup = min(warmup, 3)
                repeats = min(repeats, 9)

            mres.update(measure_cuda_and_wall(exp2.step, model, workload, mode, warmup, repeats, signatures))
            mres["determinism"] = repeat_verdict(baseline, signatures)
            mres["status"] = "ok" if mres["verification"]["status"] == "ok" and mres["determinism"]["bitwise_uint8_equal"] else "FAIL"
        except Exception as exc:
            mres["status"] = "oom" if exp2.cuda_oom(exc) else "error"
            mres["error"] = f"{type(exc).__name__}: {exc}"

        if args.arm == "codegen" and mres["status"] == "oom" and not ref_path.is_file():
            mres["chunked_reference"] = exp2.build_chunked_reference(model, workload, mode, chunked_path)

        row["modes"][mode] = mres
        torch.cuda.empty_cache()

    print(f"{RESULT_MARKER}{json.dumps(row)}", flush=True)


def run_subproc(cmd, timeout_s: int):
    try:
        proc = subprocess.run(cmd, env=clean_benchmark_env(), capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "timeout_s": timeout_s}
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            return json.loads(line[len(RESULT_MARKER):])
    return {
        "status": "ERROR",
        "returncode": proc.returncode,
        "stderr_tail": proc.stderr[-1500:],
        "stdout_tail": proc.stdout[-800:],
    }


def orchestrate(args):
    import torch

    bad_env = {
        k: v for k, v in os.environ.items()
        if k.startswith("TE3NN_") and k not in ("TE3NN_CACHE_DIR", "TE3NN_TRITON_CACHE_DIR")
    }
    assert not bad_env, f"Forbidden TE3NN_* env vars set: {bad_env}"

    props = torch.cuda.get_device_properties(0)
    git_head = subprocess.check_output(["git", "-C", REPO_PATH, "rev-parse", "HEAD"], text=True).strip()
    git_diff = subprocess.check_output(["git", "-C", REPO_PATH, "diff", "--stat", "HEAD", "--", "e3nn/", "tests/"], text=True).strip()
    assert git_head.startswith("9e9895a"), f"Wrong HEAD: {git_head}"
    assert git_diff == "", f"Dirty tree: {git_diff}"

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ref_root = Path(args.ref_root)
    ref_root.mkdir(parents=True, exist_ok=True)

    script = str(Path(__file__).resolve())
    py = sys.executable

    data = {
        "experiment": "exp2_e2e_mlip",
        "graph": args.graph,
        "git_head": git_head,
        "git_diff_empty": git_diff == "",
        "hardware": {
            "hostname": os.uname().nodename,
            "gpu_name": props.name,
            "capability": [props.major, props.minor],
            "total_memory_gib": round(props.total_memory / (1024.0 ** 3), 2),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        },
        "rows": [],
    }

    models = args.models.split(",")
    dtypes = args.dtypes.split(",")
    for model_name in models:
        arms = MODEL_VARIANTS[model_name]
        for dtype_name in dtypes:
            cell_ref = ref_root / f"{model_name}_{args.graph}_{dtype_name}"
            for arm in arms:
                cmd = [
                    py, script, "--worker",
                    "--model", model_name, "--graph", args.graph, "--dtype", dtype_name,
                    "--arm", arm, "--modes", args.modes,
                    "--warmup", str(args.warmup), "--repeats", str(args.repeats),
                    "--ref-dir", str(cell_ref),
                ]
                res = run_subproc(cmd, timeout_s=args.timeout)
                res.setdefault("model", model_name)
                res.setdefault("graph", args.graph)
                res.setdefault("dtype", dtype_name)
                res.setdefault("variant", arm)
                data["rows"].append(res)

                modes_info = res.get("modes", {})
                ft = modes_info.get("force_training", {})
                fo = modes_info.get("forces", {})
                inf = modes_info.get("inference", {})
                print(
                    f"[E2E] {model_name:14s} {args.graph:12s} {dtype_name:4s} {arm:15s} | "
                    f"inf={inf.get('median_ms', inf.get('status'))} "
                    f"frc={fo.get('median_ms', fo.get('status'))} "
                    f"ft={ft.get('median_ms', ft.get('status'))}ms "
                    f"vram={ft.get('peak_allocated_mib', '-')}MiB "
                    f"ver={ft.get('verification', {}).get('status', '-')} "
                    f"det={ft.get('determinism', {}).get('bitwise_uint8_equal', '-')}",
                    flush=True,
                )
                out_path.write_text(json.dumps(data, indent=2))

    # Clean up large .pt reference files after verification
    for pt in ref_root.rglob("*.pt"):
        try:
            pt.unlink()
        except OSError:
            pass

    print(f"DONE -> {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--model")
    p.add_argument("--models", default="o3-l2,o3-l3,soc-l2,hybrid-lambda2")
    p.add_argument("--graph", required=True)
    p.add_argument("--dtype")
    p.add_argument("--dtypes", default="fp32,fp64")
    p.add_argument("--arm")
    p.add_argument("--modes", default="inference,forces,force_training")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--ref-dir")
    p.add_argument("--bundle", type=Path)
    p.add_argument("--ref-root", default="/tmp/pub_e2e_refs")
    p.add_argument("--output")
    args = p.parse_args()

    if args.worker:
        try:
            worker_run(args)
        except Exception:
            traceback.print_exc()
            sys.exit(1)
    else:
        orchestrate(args)


if __name__ == "__main__":
    main()
