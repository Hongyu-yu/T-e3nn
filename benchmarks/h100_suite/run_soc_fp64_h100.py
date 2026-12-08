#!/usr/bin/env python3
"""Plan and validate the H100 FP64 SOC time-reversal workload matrix."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from audit_utils import clean_benchmark_env, numerical_env, tensor_error
from audit_utils import atomic_write_json

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def workloads():
    return ([{"graph": "spingnn-3408", "case": "SOC_L1_U16_l2", "dtype": "float64", "order": order}
             for order in range(4)]
            + [{"graph": "omat-768", "case": "SOC_L1_U16_l2", "dtype": "float64", "order": order}
               for order in range(3)])


def _transform(value, irreps):
    import torch

    pieces = []
    offset = 0
    for mul, ir in irreps:
        size = mul * ir.dim
        pieces.append(value[..., offset:offset + size] * getattr(ir, "t", 1))
        offset += size
    if offset != value.shape[-1]:
        raise ValueError("time-reversal irreps do not cover the tensor's final dimension")
    return torch.cat(pieces, dim=-1)


def check_time_reversal(apply, problem, tensors):
    from run_w4c_bench import run_order_chain

    left, right, out = problem[:3]
    actions = {"x": left, "y": right, "g": out, "rx": left, "ry": right,
               "sx": left, "sy": right, "sg": out}
    moved = {k: _transform(v, actions[k]) if k in actions else v for k, v in tensors.items()}
    if not any(ir.t == -1 for action in (left, right, out) for _, ir in action):
        raise ValueError("SOC check requires a time-odd channel")
    keys = (("g",), ("x", "y", "w"), ("g", "x", "y", "w"), ("g", "x", "y", "w", "rx", "ry", "rw"))
    errors = {}
    for order, names in enumerate(keys):
        original, _ = run_order_chain(apply, tensors, order)
        transformed, _ = run_order_chain(apply, moved, order)
        if len(original) != len(names) or len(transformed) != len(names):
            raise ValueError("incomplete derivative chain")
        rows = []
        for key, target, actual in zip(names, original, transformed):
            expected = _transform(target, actions[key]) if key in actions else target
            rows.append(tensor_error(key, actual, expected, atol=1e-12, rtol=1e-12))
        errors[f"o{order}"] = rows
    return {"status": "PASS" if all(r["passed"] for rows in errors.values() for r in rows) else "FAIL",
            "orders": errors}


def evaluate_fixture(backend, fixture, device):
    import torch
    from te3nn import o3
    from neutral_fixtures import validate_fixture
    from run_w4c_bench import build_case_spec, build_runner

    validate_fixture(fixture)
    if fixture["case"] != "SOC_L1_U16_l2" or fixture["dtype"] != "float64":
        raise ValueError("unexpected SOC time-reversal workload")
    problem = build_case_spec(fixture["case"])
    if backend == "erased_codegen":
        erased = [o3.Irreps([(m, (ir.l, ir.p)) for m, ir in blocks]) for blocks in problem[:3]]
        runner_problem = (*erased, problem[3])
    else:
        runner_problem = problem
    src, dst = (fixture["graph"][k].to(device) for k in ("src", "dst"))
    apply, _, meta = build_runner("te3nn_codegen" if backend == "erased_codegen" else backend,
                                  *runner_problem, src, dst, fixture["graph"]["num_nodes"], torch.float64, device)
    row = check_time_reversal(apply, problem, {k: t.to(device) for k,t in fixture["tensors"].items()})
    return dict(row, backend=backend, runtime=meta, numerical_env=numerical_env())


def cpu_self_test():
    import torch
    from neutral_fixtures import build_fixture

    torch.set_default_dtype(torch.float64)
    fixture = build_fixture("SOC_L1_U16_l2", "tiny-8", "float64")
    rows = {arm: evaluate_fixture(arm, fixture, torch.device("cpu")) for arm in ("te3nn_codegen", "erased_codegen")}
    assert all(row["status"] == "PASS" for row in rows.values()), rows
    return {"status": "PASS", "arms": rows}


def valid_pairs(report, allocation, uuid):
    pairs = []
    for key, arms in report["cells"].items():
        for external in ("luna", "oeq_det"):
            rows = [arms.get(name, {}) for name in ("te3nn_auto", external)]
            if (all(r.get("status") == "OK" and r.get("accuracy_status") == "PASS"
                    and r.get("determinism_status") == "PASS" and r.get("timing_status") == "RECORDED" and r.get("gpu_uuid") == uuid
                    and r.get("allocation_id") == allocation and r.get("fixture_sha256") for r in rows)
                    and rows[0].get("ref_sha256") and rows[0]["ref_sha256"] == rows[1].get("ref_sha256")
                    and rows[0]["fixture_sha256"] == rows[1]["fixture_sha256"]
                    and all(report["time_reversal_equivariance"].get(name, {}).get("status") == "PASS"
                            for name in ("te3nn_auto", external))):
                pairs.append([key, external])
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--cpu-self-test", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results_soc_fp64")
    parser.add_argument("--snapshot-root", type=Path, default=REPO)
    parser.add_argument("--upstream-python", type=Path, default=Path(os.environ.get("TE3NN_UPSTREAM_PYTHON", sys.executable)))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--env-a-python", type=Path, default=Path(os.environ.get("TE3NN_ENV_A_PYTHON", sys.executable)))
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--worker-timeout", type=int, default=1800)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--allocation-id", default=os.environ.get("SLURM_JOB_ID"))
    parser.add_argument("--backend", choices=("te3nn_auto", "luna", "oeq_det"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        if not args.backend or args.output is None or args.fixture is None:
            parser.error("worker mode requires --backend, --fixture and --output")
        import torch
        from run_w4c_bench import configure_runtime
        torch.cuda.set_device(0)
        if torch.cuda.memory_allocated() or torch.cuda.memory_reserved():
            raise RuntimeError("dirty SOC worker allocator")
        configure_runtime("float64")
        row = evaluate_fixture(args.backend, torch.load(args.fixture, map_location="cpu", weights_only=True),
                               torch.device("cuda:0"))
        row["gpu_uuid"] = str(torch.cuda.get_device_properties(0).uuid)
        atomic_write_json(args.output, row)
        print("__SOC_TR_JSON__" + json.dumps(row))
        return
    if args.cpu_self_test:
        print(json.dumps(cpu_self_test()))
        return
    cells = workloads()
    if args.plan_only:
        print(json.dumps({"cells": cells, "paired_comparisons": len(cells) * 2,
                          "hardware_audit": "SOC_L1_U16_l3 FP64 live cubin/PTX/SASS required"}, indent=2))
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir = args.out_dir.resolve()
    args.snapshot_root = args.snapshot_root.resolve()
    from run_4way_conv import capture_worker, parse_worker_result, run_legacy_worker, validate_live_cubin_report

    report_path = args.out_dir / "soc_fp64_h100.json"
    report = {"schema": "soc-fp64-h100-v1", "cells": {}, "paired_comparisons": 0}
    upstream_output = args.out_dir / "upstream"
    upstream_output.mkdir(parents=True, exist_ok=True)
    import torch
    if not args.allocation_id:
        parser.error("formal SOC run requires --allocation-id or SLURM_JOB_ID")
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    for cell in cells:
        graph, case, dtype, order = cell["graph"], cell["case"], cell["dtype"], cell["order"]
        fixture_dir = args.out_dir / "fixtures"
        from run_4way_conv import fixture_path

        fixture = fixture_path(fixture_dir, case, graph, dtype, args.snapshot_root, args.worker_timeout)
        key = "{}|{}|o{}".format(graph, case, order)
        report["cells"][key] = {}
        for arm in ("te3nn_auto", "upstream_e3nn_050", "luna", "oeq_det"):
            if arm == "upstream_e3nn_050":
                output = upstream_output / (key.replace("|", "_") + ".json")
                command = [sys.executable, str(HERE / "run_upstream_e3nn_worker.py"), "--python", str(args.upstream_python),
                           "--fixture", str(fixture), "--output", str(output), "--order", str(order),
                           "--expected-uuid", uuid, "--allocation-id", args.allocation_id, "--warmup", str(args.warmup),
                           "--repeats", str(args.repeats)]
                env = clean_benchmark_env()
                result = capture_worker(command, env, args.worker_timeout)
                report["cells"][key][arm] = parse_worker_result(result)
            else:
                result = run_legacy_worker(args, "bench", case, dtype, order, graph,
                                           ("--fixture", str(fixture), "--backend", arm, "--warmup", str(args.warmup), "--repeats", str(args.repeats)))
                report["cells"][key][arm] = result
            atomic_write_json(report_path, report)

    report["time_reversal_equivariance"] = {}
    fixture = fixture_path(fixture_dir, "SOC_L1_U16_l2", "tiny-8", "float64", args.snapshot_root, args.worker_timeout)
    for backend in ("te3nn_auto", "luna", "oeq_det"):
        worker_output = upstream_output / ("tr_" + backend + ".json")
        command = [str(args.env_a_python), str(args.snapshot_root / "benchmarks/h100_suite/run_soc_fp64_h100.py"), "--worker", "--fixture", str(fixture), "--backend", backend,
                   "--output", str(worker_output)]
        env = clean_benchmark_env(args.snapshot_root)
        result = capture_worker(command, env, args.worker_timeout)
        row = parse_worker_result(result, "__SOC_TR_JSON__")
        if row.get("status") == "PASS" and row.get("gpu_uuid") != uuid:
            row.update(status="HOLD", reason="time reversal ran on a different GPU")
        report["time_reversal_equivariance"][backend] = row
        atomic_write_json(report_path, report)

    report["valid_pairs"] = valid_pairs(report, args.allocation_id, uuid)
    report["paired_comparisons"] = len(report["valid_pairs"])
    audit = run_legacy_worker(args, "cubin_audit", "SOC_L1_U16_l3", "float64", 3, "omat-768")
    report["soc_l1_u16_l3_cubin_audit"] = {"worker": audit, "audit": validate_live_cubin_report(audit)}
    atomic_write_json(report_path, report)
    print(str(report_path))


if __name__ == "__main__":
    main()
