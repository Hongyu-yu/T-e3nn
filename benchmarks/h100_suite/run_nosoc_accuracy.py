#!/usr/bin/env python3
"""Accuracy gate: compare every arm's outputs and 1st/2nd gradients against FP64 folded reference."""

import argparse
import json
import math
import os
import sys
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


def make_small_graph(num_nodes=32, num_edges=256, seed=999):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    src = torch.randint(0, num_nodes, (num_edges,), generator=gen, dtype=torch.int64)
    dst = torch.randint(0, num_nodes, (num_edges,), generator=gen, dtype=torch.int64)
    order = torch.sort(dst * num_nodes + src, stable=True).indices
    return src[order].contiguous(), dst[order].contiguous(), num_nodes


def eval_tensors(conv, graph, x, lat, spin, w, cotangent, force_targets, order, dual, use_expand_inside=False):
    import torch

    need_grad = order in ("o1", "o2")
    x_l = x.detach().clone().requires_grad_(need_grad)
    w_l = w.detach().clone().requires_grad_(need_grad)

    if dual or use_expand_inside:
        lat_l = lat.detach().clone().requires_grad_(need_grad)
        spin_l = spin.detach().clone().requires_grad_(need_grad)
        edge_arg = (lat_l, spin_l) if dual else expand_edge(conv.irreps_in2, lat_l, spin_l)
        variables = (x_l, lat_l, spin_l, w_l)
        force_vars = (x_l, lat_l, spin_l)
        labels_o1 = ("output", "d1/x", "d1/lat", "d1/spin", "d1/w")
        labels_o2 = ("output", "force/x", "force/lat", "force/spin", "d2/x", "d2/lat", "d2/spin", "d2/w")
    else:
        y_exp = expand_edge(conv.irreps_in2, lat, spin).detach().clone().requires_grad_(need_grad)
        edge_arg = y_exp
        variables = (x_l, y_exp, w_l)
        force_vars = (x_l, y_exp)
        labels_o1 = ("output", "d1/x", "d1/y", "d1/w")
        labels_o2 = ("output", "force/x", "force/y", "d2/x", "d2/y", "d2/w")

    if order == "o0":
        with torch.no_grad():
            out = conv(x_l, edge_arg, w_l, graph=graph).detach()
        return [("output", out)]

    out = conv(x_l, edge_arg, w_l, graph=graph)
    energy = (out.tanh() * cotangent).sum() / math.sqrt(max(out.numel(), 1))
    if order == "o1":
        grads = torch.autograd.grad(energy, variables)
        return list(zip(labels_o1, (out.detach(),) + tuple(g.detach() for g in grads)))

    forces = torch.autograd.grad(energy, force_vars, create_graph=True)
    loss = sum((f - t).square().mean() for f, t in zip(forces, force_targets))
    second = torch.autograd.grad(loss, variables)
    return list(zip(labels_o2, (out.detach(),) + tuple(f.detach() for f in forces) + tuple(s.detach() for s in second)))


def compare_tensors(actual_list, ref_list, dtype_str):
    import torch

    rtol, atol = (1.3e-6, 1e-5) if dtype_str == "float32" else (1e-9, 1e-10)
    per_tensor = []
    total_failed = 0
    worst_rel_l2 = 0.0
    worst_max_abs = 0.0
    for (name, act), (rname, ref) in zip(actual_list, ref_list):
        assert name == rname, f"Label mismatch: {name} vs {rname}"
        a64 = act.detach().to(torch.float64)
        r64 = ref.detach().to(torch.float64)
        diff = (a64 - r64).abs()
        nonfinite = int((~torch.isfinite(diff)).sum())
        if nonfinite:
            per_tensor.append({"name": name, "shape": list(act.shape), "nonfinite_count": nonfinite,
                               "max_abs": None, "rel_l2": None, "failed_elements": nonfinite, "finite": False})
            total_failed += nonfinite
            continue
        max_abs = float(diff.max().item()) if diff.numel() else 0.0
        ref_norm = float(torch.linalg.vector_norm(r64).item()) if r64.numel() else 0.0
        diff_norm = float(torch.linalg.vector_norm(a64 - r64).item()) if diff.numel() else 0.0
        rel_l2 = diff_norm / ref_norm if ref_norm > 0 else diff_norm
        ok_mask = torch.isclose(a64, r64, rtol=rtol, atol=atol)
        finite_ok = bool(torch.isfinite(a64).all().item())
        failed = int((~ok_mask).sum().item()) if finite_ok else int(a64.numel())
        total_failed += failed
        worst_rel_l2 = max(worst_rel_l2, rel_l2)
        worst_max_abs = max(worst_max_abs, max_abs)
        per_tensor.append(
            {
                "name": name,
                "shape": list(act.shape),
                "rel_l2": rel_l2,
                "max_abs": max_abs,
                "failed_elements": failed,
                "finite": finite_ok,
            }
        )
    nonfinite = sum(row.get("nonfinite_count", 0) for row in per_tensor)
    return {
        "nonfinite_count": nonfinite,
        "rtol": rtol,
        "atol": atol,
        "passed": total_failed == 0,
        "total_failed_elements": total_failed,
        "worst_rel_l2": None if nonfinite else worst_rel_l2,
        "worst_max_abs": None if nonfinite else worst_max_abs,
        "tensors": per_tensor,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--workload-name", required=True)
    p.add_argument("--num-features", type=int, required=True)
    p.add_argument("--lmax", type=int, required=True)
    p.add_argument("--lam-max", type=int, required=True)
    p.add_argument("--truncate", action="store_true")
    p.add_argument("--graph", default="spingnn-3408")
    p.add_argument("--dtype", choices=["float32", "float64"], required=True)
    p.add_argument("--order", choices=["o0", "o1", "o2"], required=True)
    p.add_argument("--arm", choices=["W3_dual", "W3_expanded", "Kron", "PreW3_dual"], required=True)
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument("--output-json", required=True)
    args = p.parse_args()

    repo_path = str(Path(args.repo).resolve())
    sys.path.insert(0, repo_path)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    import torch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    from te3nn import o3
    from te3nn.kernels import Graph
    from benchmarks.adapters._o3_problems import conv_nosoc
    from benchmarks.adapters._spingnn_problems import benchmark_graph

    problem = conv_nosoc(args.num_features, args.lmax, args.lam_max, truncate=args.truncate)
    irreps_in1, irreps_in2, irreps_out, instructions = problem

    if args.graph == "small-32-256":
        src_cpu, dst_cpu, num_nodes = make_small_graph(32, 256)
    else:
        gdata = benchmark_graph(args.graph)
        src_cpu, dst_cpu, num_nodes = gdata["src"], gdata["dst"], gdata["num_nodes"]

    num_edges = int(src_cpu.shape[0])
    src = src_cpu.to(device)
    dst = dst_cpu.to(device)
    graph = Graph(src, dst, num_nodes)

    dtype = getattr(torch, args.dtype)
    dual = args.arm in ("W3_dual", "PreW3_dual")

    # Build FP64 folded reference + target arm conv
    torch.set_default_dtype(torch.float64)
    ref_conv = o3.TensorProductConv(
        irreps_in1, irreps_in2, irreps_out, instructions, shared_weights=False, internal_weights=False, backend="folded"
    ).to(device=device, dtype=torch.float64)

    torch.set_default_dtype(dtype)
    arm_conv = o3.TensorProductConv(
        irreps_in1, irreps_in2, irreps_out, instructions, shared_weights=False, internal_weights=False, backend="triton"
    ).to(device=device, dtype=dtype)

    dim_in1 = irreps_in1.dim
    dim_out = irreps_out.dim
    weight_numel = ref_conv.weight_numel
    dim_lat = (args.lmax + 1) ** 2
    dim_spin = (args.lam_max + 1) ** 2

    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    def rand64(shape):
        return torch.randn(shape, dtype=torch.float64, generator=gen) * 0.25

    x64 = rand64((num_nodes, dim_in1)).to(device)
    lat64 = rand64((num_edges, dim_lat)).to(device)
    spin64 = rand64((num_edges, dim_spin)).to(device)
    w64 = rand64((num_edges, weight_numel)).to(device)
    cot64 = rand64((num_nodes, dim_out)).to(device) if args.order in ("o1", "o2") else None

    if args.order == "o2":
        if dual:
            ft64 = (rand64(x64.shape).to(device), rand64(lat64.shape).to(device), rand64(spin64.shape).to(device))
        else:
            y_exp_shape = (num_edges, irreps_in2.dim)
            ft64 = (rand64(x64.shape).to(device), rand64(y_exp_shape).to(device))
    else:
        ft64 = ()

    # For FP32 test: quantize inputs to FP32 first, then cast back to FP64 for exact FP64 reference on IDENTICAL bit-inputs!
    x_arm = x64.to(dtype)
    lat_arm = lat64.to(dtype)
    spin_arm = spin64.to(dtype)
    w_arm = w64.to(dtype)
    cot_arm = cot64.to(dtype) if cot64 is not None else None
    ft_arm = tuple(t.to(dtype) for t in ft64)

    x_ref = x_arm.to(torch.float64)
    lat_ref = lat_arm.to(torch.float64)
    spin_ref = spin_arm.to(torch.float64)
    w_ref = w_arm.to(torch.float64)
    cot_ref = cot_arm.to(torch.float64) if cot_arm is not None else None
    ft_ref = tuple(t.to(torch.float64) for t in ft_arm)

    ref_out = eval_tensors(
        ref_conv, graph, x_ref, lat_ref, spin_ref, w_ref, cot_ref, ft_ref, args.order, dual=False, use_expand_inside=dual
    )
    torch.cuda.synchronize(device)
    arm_out = eval_tensors(
        arm_conv, graph, x_arm, lat_arm, spin_arm, w_arm, cot_arm, ft_arm, args.order, dual=dual, use_expand_inside=False
    )
    torch.cuda.synchronize(device)

    cmp_res = compare_tensors(arm_out, ref_out, args.dtype)
    runner = arm_conv._runner
    result = {
        "status": "ok" if cmp_res["passed"] else "FAIL",
        "accuracy_status": "PASS" if cmp_res["passed"] else "FAIL",
        "workload": args.workload_name,
        "graph": args.graph,
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "dtype": args.dtype,
        "order": args.order,
        "arm": args.arm,
        "last_impl": getattr(runner, "last_impl", None),
        "last_nosoc_variant": getattr(runner, "last_nosoc_variant", None),
        "last_nosoc_layout": getattr(runner, "last_nosoc_layout", None),
        **cmp_res,
    }
    Path(args.output_json).write_text(json.dumps(result, indent=2))
    print(
        f"[ACC {'PASS' if cmp_res['passed'] else 'FAIL'}] {args.workload_name} {args.graph} {args.dtype} {args.order} "
        f"{args.arm:11s} | worst_rel_l2={cmp_res['worst_rel_l2']} worst_max_abs={cmp_res['worst_max_abs']} "
        f"failed_elems={cmp_res['total_failed_elements']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
