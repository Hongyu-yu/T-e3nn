#!/usr/bin/env python3
"""Isolated subprocess runner (v2) for a single (workload, graph, dtype, order, arm) benchmark cell."""

import argparse
import gc
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path


def expand_edge(irreps_in2, lattice, spin):
    import torch

    return torch.cat(
        [
            (
                lattice[:, ir.l**2 : (ir.l + 1) ** 2, None]
                * spin[:, None, ir.lam**2 : (ir.lam + 1) ** 2]
            ).flatten(1)
            for _, ir in irreps_in2
        ],
        dim=1,
    )


def inspect_triton_kernels(triton_cache_dir: str, scan_whole_cache: bool = False):
    """Collect n_regs / n_spills from loaded CompiledKernel objects and their cubin cuobjdump."""
    compiled_kernels = []
    seen_hashes = set()
    cubin_paths = set()

    try:
        from triton.compiler.compiler import CompiledKernel

        for obj in gc.get_objects():
            if isinstance(obj, CompiledKernel):
                h = getattr(obj, "hash", id(obj))
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                try:
                    if getattr(obj, "n_regs", None) is None and hasattr(obj, "_init_handles"):
                        obj._init_handles()
                except Exception:
                    pass
                n_regs = getattr(obj, "n_regs", None)
                n_spills = getattr(obj, "n_spills", None)
                meta = getattr(obj, "metadata", None)
                num_warps = getattr(meta, "num_warps", None) if meta is not None else None
                shared = getattr(meta, "shared", None) if meta is not None else None
                mg = getattr(obj, "metadata_group", None) or {}
                for _, p in mg.items():
                    if str(p).endswith(".cubin") and Path(p).is_file():
                        cubin_paths.add(Path(p))
                compiled_kernels.append(
                    {
                        "name": getattr(obj, "name", "unknown"),
                        "n_regs": int(n_regs) if n_regs is not None else None,
                        "n_spills": int(n_spills) if n_spills is not None else None,
                        "num_warps": int(num_warps) if num_warps is not None else None,
                        "shared": int(shared) if shared is not None else None,
                    }
                )
    except Exception as exc:
        compiled_kernels.append({"inspect_error": repr(exc)})

    if scan_whole_cache and not cubin_paths and triton_cache_dir:
        cache_path = Path(triton_cache_dir)
        if cache_path.is_dir():
            cubin_paths.update(cache_path.rglob("*.cubin"))

    cubin_entries = []
    import shutil as _shutil

    cuobjdump = (
        os.environ.get("CUOBJDUMP")
        or _shutil.which("cuobjdump")
        or (str(Path(os.environ["CUDA_HOME"]) / "bin" / "cuobjdump") if os.environ.get("CUDA_HOME") else "/usr/local/cuda/bin/cuobjdump")
    )
    if cubin_paths and cuobjdump and Path(cuobjdump).is_file():
        for cubin in sorted(cubin_paths):
            try:
                out = subprocess.check_output(
                    [cuobjdump, "--dump-resource-usage", str(cubin)],
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=30,
                )
                for line in out.splitlines():
                    if "REG:" in line:
                        m_func = re.search(r"Function\s+(\S+):", line)
                        m_reg = re.search(r"REG:(\d+)", line)
                        m_stack = re.search(r"STACK:(\d+)", line)
                        m_local = re.search(r"LOCAL:(\d+)", line)
                        m_shared = re.search(r"SHARED:(\d+)", line)
                        cubin_entries.append(
                            {
                                "cubin": cubin.name,
                                "function": m_func.group(1) if m_func else cubin.stem,
                                "reg": int(m_reg.group(1)) if m_reg else None,
                                "stack_bytes": int(m_stack.group(1)) if m_stack else 0,
                                "local_bytes": int(m_local.group(1)) if m_local else 0,
                                "shared_bytes": int(m_shared.group(1)) if m_shared else 0,
                            }
                        )
            except Exception as exc:
                cubin_entries.append({"cubin": cubin.name, "error": repr(exc)})

    regs_list = [k["n_regs"] for k in compiled_kernels if isinstance(k.get("n_regs"), int)]
    spills_list = [k["n_spills"] for k in compiled_kernels if isinstance(k.get("n_spills"), int)]
    cubin_regs = [e["reg"] for e in cubin_entries if isinstance(e.get("reg"), int)]
    cubin_local = [e["local_bytes"] for e in cubin_entries if isinstance(e.get("local_bytes"), int)]
    cubin_stack = [e["stack_bytes"] for e in cubin_entries if isinstance(e.get("stack_bytes"), int)]

    top_kernels = sorted(
        [k for k in compiled_kernels if isinstance(k.get("n_regs"), int)],
        key=lambda k: (-k["n_regs"], -(k["n_spills"] or 0)),
    )[:5]

    return {
        "num_compiled_kernels": len(compiled_kernels),
        "max_regs": max(regs_list) if regs_list else (max(cubin_regs) if cubin_regs else None),
        "max_spills": max(spills_list) if spills_list else None,
        "total_spills": sum(spills_list) if spills_list else None,
        "num_cubin_functions": len(cubin_entries),
        "max_cubin_regs": max(cubin_regs) if cubin_regs else None,
        "max_cubin_local_bytes": max(cubin_local) if cubin_local else None,
        "max_cubin_stack_bytes": max(cubin_stack) if cubin_stack else None,
        "top_kernels": top_kernels,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--workload-name", required=True)
    p.add_argument("--num-features", type=int, required=True)
    p.add_argument("--lmax", type=int, required=True)
    p.add_argument("--lam-max", type=int, required=True)
    p.add_argument("--truncate", action="store_true")
    p.add_argument("--graph", required=True)
    p.add_argument("--dtype", choices=["float32", "float64"], required=True)
    p.add_argument("--order", choices=["o0", "o1", "o2"], required=True)
    p.add_argument("--arm", choices=["W3_dual", "W3_expanded", "Kron", "PreW3_dual", "Folded"], required=True)
    p.add_argument("--cache-state", default="cold")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument("--output-json", required=True)
    args = p.parse_args()

    variant_env = os.environ.get("TE3NN_TRITON_NOSOC")
    if args.arm == "Kron":
        if variant_env != "kron":
            raise RuntimeError("Kron requires TE3NN_TRITON_NOSOC=kron")
        allowed_ablation_env = {"TE3NN_TRITON_NOSOC": "kron"}
    elif variant_env is not None:
        raise RuntimeError("TE3NN_TRITON_NOSOC is reserved for the Kron ablation, got {!r}".format(variant_env))
    else:
        allowed_ablation_env = {}
    unexpected_te3nn = {key: value for key, value in os.environ.items()
                        if key.startswith("TE3NN_") and key not in allowed_ablation_env}
    if unexpected_te3nn:
        raise RuntimeError("unexpected TE3NN_* environment for {}: {}".format(args.arm, unexpected_te3nn))

    repo_path = str(Path(args.repo).resolve())
    sys.path.insert(0, repo_path)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    import torch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)

    dtype = getattr(torch, args.dtype)
    torch.set_default_dtype(dtype)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    import te3nn as e3nn
    from te3nn import o3
    from te3nn.kernels import Graph
    from benchmarks.adapters._o3_problems import conv_nosoc
    from benchmarks.adapters._spingnn_problems import benchmark_graph

    e3nn_file = str(Path(e3nn.__file__).resolve())
    assert e3nn_file.startswith(repo_path), f"Unexpected e3nn import: {e3nn_file} vs {repo_path}"

    pre_cell_mem_allocated = int(torch.cuda.memory_allocated(device))
    assert pre_cell_mem_allocated == 0, f"pre_cell_mem_allocated != 0: {pre_cell_mem_allocated}"

    problem = conv_nosoc(args.num_features, args.lmax, args.lam_max, truncate=args.truncate)
    irreps_in1, irreps_in2, irreps_out, instructions = problem
    backend = "folded" if args.arm == "Folded" else "triton"
    conv = o3.TensorProductConv(
        irreps_in1,
        irreps_in2,
        irreps_out,
        instructions,
        shared_weights=False,
        internal_weights=False,
        backend=backend,
    ).to(device=device, dtype=dtype)

    gdata = benchmark_graph(args.graph)
    num_nodes = gdata["num_nodes"]
    num_edges = gdata["stats"]["num_edges"]
    src = gdata["src"].to(device)
    dst = gdata["dst"].to(device)
    graph = Graph(src, dst, num_nodes)

    dim_in1 = irreps_in1.dim
    dim_out = irreps_out.dim
    weight_numel = conv.weight_numel
    dim_lat = (args.lmax + 1) ** 2
    dim_spin = (args.lam_max + 1) ** 2

    dual = args.arm in ("W3_dual", "PreW3_dual")
    need_grad = args.order in ("o1", "o2")

    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    def make_cpu(shape):
        return (torch.randn(shape, dtype=torch.float64, generator=gen) * 0.25).to(dtype)

    x_cpu = make_cpu((num_nodes, dim_in1))
    lat_cpu = make_cpu((num_edges, dim_lat))
    spin_cpu = make_cpu((num_edges, dim_spin))
    w_cpu = make_cpu((num_edges, weight_numel))
    cot_cpu = make_cpu((num_nodes, dim_out)) if need_grad else None

    if dual:
        x = x_cpu.to(device).requires_grad_(need_grad)
        y_lat = lat_cpu.to(device).requires_grad_(need_grad)
        y_spin = spin_cpu.to(device).requires_grad_(need_grad)
        w = w_cpu.to(device).requires_grad_(need_grad)
        edge_input = (y_lat, y_spin)
        variables = (x, y_lat, y_spin, w)
        force_vars = (x, y_lat, y_spin)
        edge_input_bytes = y_lat.nelement() * y_lat.element_size() + y_spin.nelement() * y_spin.element_size()
        del lat_cpu, spin_cpu
    else:
        y_exp_cpu = expand_edge(irreps_in2, lat_cpu, spin_cpu)
        x = x_cpu.to(device).requires_grad_(need_grad)
        y_exp = y_exp_cpu.to(device).requires_grad_(need_grad)
        w = w_cpu.to(device).requires_grad_(need_grad)
        edge_input = y_exp
        variables = (x, y_exp, w)
        force_vars = (x, y_exp)
        edge_input_bytes = y_exp.nelement() * y_exp.element_size()
        del lat_cpu, spin_cpu, y_exp_cpu

    cotangent = cot_cpu.to(device) if need_grad else None
    if args.order == "o2":
        force_targets = tuple(make_cpu(v.shape).to(device) for v in force_vars)
    else:
        force_targets = ()
    del x_cpu, w_cpu, cot_cpu

    def step():
        if args.order == "o0":
            with torch.no_grad():
                return (conv(x, edge_input, w, graph=graph).detach(),)
        out = conv(x, edge_input, w, graph=graph)
        energy = (out.tanh() * cotangent).sum() / math.sqrt(max(out.numel(), 1))
        if args.order == "o1":
            grads = torch.autograd.grad(energy, variables)
            return (out.detach(),) + tuple(g.detach() for g in grads)
        forces = torch.autograd.grad(energy, force_vars, create_graph=True)
        loss = sum((f - t).square().mean() for f, t in zip(forces, force_targets))
        second = torch.autograd.grad(loss, variables)
        return (out.detach(),) + tuple(f.detach() for f in forces) + tuple(s.detach() for s in second)

    # 1) First call wall time (cold or incremental compile depending on cache_state)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    first_out = step()
    torch.cuda.synchronize(device)
    first_call_s = time.perf_counter() - t0

    runner = conv._runner
    last_impl = getattr(runner, "last_impl", getattr(conv, "backend", None))
    last_nosoc_variant = getattr(runner, "last_nosoc_variant", None)
    last_nosoc_layout = getattr(runner, "last_nosoc_layout", None)
    fallback_reason = getattr(runner, "fallback_reason", None)
    if args.arm != "Folded":
        assert last_impl == "triton", f"Expected last_impl=='triton', got {last_impl!r} (fallback={fallback_reason!r})"

    # 2) Raw-byte uint8 determinism
    det_a = step()
    det_b = step()
    torch.cuda.synchronize(device)
    det_diff_bytes = 0
    det_tensor_diffs = []
    for idx, (ta, tb) in enumerate(zip(det_a, det_b)):
        ba = ta.contiguous().view(torch.uint8)
        bb = tb.contiguous().view(torch.uint8)
        diff = int((ba != bb).sum().item())
        det_diff_bytes += diff
        if diff > 0:
            det_tensor_diffs.append({"tensor_idx": idx, "diff_bytes": diff, "shape": list(ta.shape)})
    num_output_tensors = len(det_a)
    del first_out, det_a, det_b

    # 3) Warmup + CUDA event timing + Peak VRAM
    torch.cuda.synchronize(device)
    ts0 = time.perf_counter()
    v_probe = step()
    torch.cuda.synchronize(device)
    probe_s = time.perf_counter() - ts0
    del v_probe

    warmup_n = args.warmup
    reps_n = args.reps
    if probe_s > 1.0:
        warmup_n = min(warmup_n, 3)
        reps_n = min(reps_n, 10)
    elif probe_s > 0.3:
        warmup_n = min(warmup_n, 5)
        reps_n = min(reps_n, 15)

    for _ in range(warmup_n):
        vals = step()
        del vals
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    times_ms = []
    for _ in range(reps_n):
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        vals = step()
        end_ev.record()
        end_ev.synchronize()
        times_ms.append(float(start_ev.elapsed_time(end_ev)))
        del vals

    peak_mem_allocated_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    peak_mem_reserved_mib = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)

    kernel_stats = (
        inspect_triton_kernels(os.environ.get("TRITON_CACHE_DIR", ""), scan_whole_cache=(args.cache_state == "cold"))
        if args.arm != "Folded"
        else None
    )

    if args.arm == "W3_dual":
        from run_w4c_bench import launched_triton_kernels, inspect_compiled_triton_kernels
        from run_4way_conv import validate_live_cubin_report

        with launched_triton_kernels() as launched:
            step()
            torch.cuda.synchronize(device)
        live = {"case": args.arm, "order": int(args.order[1:]), "pre_cell_mem_allocated": pre_cell_mem_allocated,
                "kernels": inspect_compiled_triton_kernels(objects=launched.values()),
                "launched_kernels": [{"name": name, "compiled_hash": h} for name, h in launched]}
        if (last_nosoc_variant, last_nosoc_layout) != ("factorized", "dual"):
            raise RuntimeError(f"W3_dual resolved to {last_nosoc_variant}/{last_nosoc_layout}")
        kernel_stats["live"] = live
        kernel_stats["audit"] = validate_live_cubin_report(live)

    times_sorted = sorted(times_ms)
    record = {
        "status": "ok",
        "workload": args.workload_name,
        "num_features": args.num_features,
        "lmax": args.lmax,
        "lam_max": args.lam_max,
        "truncate": args.truncate,
        "graph": args.graph,
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "dtype": args.dtype,
        "order": args.order,
        "arm": args.arm,
        "cache_state": args.cache_state,
        "repo": repo_path,
        "e3nn_file": e3nn_file,
        "numerical_env": {k: os.getenv(k) for k in ("NVIDIA_TF32_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG")},
        "env_TE3NN_TRITON_NOSOC": os.environ.get("TE3NN_TRITON_NOSOC"),
        "allowed_ablation_env": allowed_ablation_env,
        "pre_cell_mem_allocated": pre_cell_mem_allocated,
        "last_impl": last_impl,
        "last_nosoc_variant": last_nosoc_variant,
        "last_nosoc_layout": last_nosoc_layout,
        "resolved_variant": last_nosoc_variant,
        "input_layout": "(lattice, spin)" if dual else "expanded-y",
        "fallback_reason": fallback_reason,
        "edge_input_mib": round(edge_input_bytes / (1024.0 * 1024.0), 4),
        "cold_compile_s": round(first_call_s, 4),
        "warmup": warmup_n,
        "reps": reps_n,
        "median_ms": round(statistics.median(times_ms), 4),
        "mean_ms": round(statistics.mean(times_ms), 4),
        "min_ms": round(times_sorted[0], 4),
        "p10_ms": round(times_sorted[max(0, int(0.1 * len(times_sorted)))], 4),
        "p90_ms": round(times_sorted[min(len(times_sorted) - 1, int(0.9 * len(times_sorted)))], 4),
        "peak_mem_allocated_mib": round(peak_mem_allocated_mib, 3),
        "peak_mem_reserved_mib": round(peak_mem_reserved_mib, 3),
        "num_output_tensors": num_output_tensors,
        "det_diff_bytes": det_diff_bytes,
        "det_pass": det_diff_bytes == 0,
        "det_tensor_diffs": det_tensor_diffs,
        "kernel_stats": kernel_stats,
        "hardware_audit_status": kernel_stats["audit"]["status"] if args.arm == "W3_dual" else None,
    }

    Path(args.output_json).write_text(json.dumps(record, indent=2))
    print(
        f"[OK] {args.workload_name} {args.graph} {args.dtype} {args.order} {args.arm:11s} ({args.cache_state:10s}) | "
        f"med={record['median_ms']:8.3f}ms first={record['cold_compile_s']:6.2f}s "
        f"vram={record['peak_mem_allocated_mib']:7.1f}MiB "
        f"var={last_nosoc_variant}/{last_nosoc_layout} "
        f"regs={kernel_stats['max_regs'] if kernel_stats else '-'} "
        f"spills={kernel_stats['max_spills'] if kernel_stats else '-'} "
        f"det={record['det_pass']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
