"""Run one conv-uvu-soc workload for Nsight: warmup outside, then N steps inside one cudaProfilerStart/Stop range.

It builds the workload with the frozen driver next to this file (``validate_source``, ``assert_imports``,
``make_workload`` and the measurement child's numerical settings), so the profiled problem, graph and inputs are
byte-identical to the measured ones. Profiles are diagnostics for hypotheses H1-H5 only: they are never formal
measurements and their timings must not be mixed with ``bench_matrix`` results. The tuning environment is the
caller's (``nsight_profile.sbatch``: a staged frozen tuning cache in ``cache`` mode, or ``TE3NN_TRITON_AUTOTUNE=0``);
the record keeps it with the Triton configuration and ``conv.selected_backend``, and a run whose tuning cache changed
(tuning inside the profiled process) fails.

Usage (``nsight_profile.sbatch``)::

    ncu --profile-from-start off ... python profile_conv.py --source-root FROZEN --manifest MANIFEST \\
        --backend luna --layer 1 --num-features 16 --lmax 2 --graph spingnn-3408 --workload backward \\
        --dtype float32 --warmup 5 --steps 1 --output record.json
"""
import argparse
import importlib.util
import os
from pathlib import Path
import sys

DRIVER = Path(__file__).resolve().parents[1] / "tensor_product.py"


def load_driver(path=DRIVER):
    spec = importlib.util.spec_from_file_location("te3nn_measurement_driver", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    driver = load_driver()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--backend", choices=driver.CONV_BACKENDS, required=True)
    parser.add_argument("--layer", type=int, choices=(0, 1), default=1)
    parser.add_argument("--num-features", type=int, default=16)
    parser.add_argument("--lmax", type=int, default=2)
    parser.add_argument("--graph", choices=driver.CONV_GRAPHS, default="spingnn-3408")
    parser.add_argument("--workload", choices=driver.WORKLOADS, default="backward")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    source = driver.validate_source(args.source_root, args.manifest)
    pkg = driver._package_name(args.source_root)
    if any(name == pkg or name.startswith(pkg + ".") for name in sys.modules):
        raise ValueError("{} was imported before source activation".format(pkg))
    sys.path.insert(0, str(args.source_root.resolve()))
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import importlib
    import torch

    o3 = importlib.import_module(pkg + ".o3")

    driver.assert_imports(args.source_root)
    if not torch.cuda.is_available():
        raise ValueError("profiling needs a CUDA device")
    torch.cuda.set_device(0)
    # Tier-3 GPUs (compute capability < 8.0): the arm policy of the measurement child (roadmap 1.2).
    experimental = driver.conv_tier_policy(args.backend, torch.cuda.get_device_capability(0))
    tuned_on = driver.check_tune_device(torch.cuda.get_device_name(0))
    tuning = driver.tuning_record()
    torch.set_num_threads(1)
    torch.set_default_dtype(getattr(torch, args.dtype))
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    options = {key: getattr(args, key) for key in driver.CONV_OPTIONS}
    workload_args = argparse.Namespace(
        family=driver.CONV_FAMILY, workload=args.workload, seed=args.seed, dtype=args.dtype, device="cuda", **options
    )
    handle, step, workload = driver.make_workload(workload_args, torch, o3)
    for _ in range(args.warmup):
        values = step()
        del values
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for index in range(args.steps):
        torch.cuda.nvtx.range_push("te3nn-{}-step-{}".format(args.backend, index))
        values = step()
        torch.cuda.nvtx.range_pop()
        del values
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    driver.assert_imports(args.source_root)
    if driver.validate_source(args.source_root, args.manifest) != source:
        raise ValueError("Source identity changed during profiling")
    changed = driver.tuning_change(tuning, driver.tuning_record())
    if changed is not None:
        raise ValueError(changed)
    driver.write_json(
        args.output,
        {
            "kind": "profile_only",
            "backend": args.backend,
            "last_impl": handle.last_impl(),
            "implementation": handle.implementation,
            "warmup": args.warmup,
            "profiled_steps": args.steps,
            "workload": workload,
            "workload_sha256": driver.digest_json(workload),
            "source_tree_sha256": source["tree_sha256"],
            "driver_sha256": driver.digest_file(driver.__file__),
            "gpu": torch.cuda.get_device_name(0),
            "experimental": experimental,
            "selected_backend": handle.selected_backend(),
            "triton": handle.kernel_config(),
            "tuning": tuning,
            "tuned_on": tuned_on,
        },
    )


if __name__ == "__main__":
    main()
