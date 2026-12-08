"""Quick, informal timing of ``o3.TensorProductConv`` backends on the SpinGNN NequIP-SOC convolution.

This is a first-look tool for a new GPU machine (one process, no AB/BA pairs, no provenance). Formal measurements
and gates use ``benchmarks/tensor_product.py --family conv-uvu-soc`` and ``benchmarks/cluster/`` (see their READMEs).

Example (GPU)::

    python benchmarks/quick_conv_bench.py --device cuda --backends codegen,folded,triton --graph spingnn-3408

Per backend it reports the implementation actually used (``conv.last_impl``), the median step time of each pass,
the peak CUDA memory above the inputs, and the max relative difference to the first backend (fp64 runs give a
correctness check; fp32 differences of ~1e-6 relative are rounding).
"""
import argparse
import os
import statistics
import sys
import time
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adapters._spingnn_problems import benchmark_graph, spingnn_layer  # noqa: E402

from te3nn import o3  # noqa: E402

PASSES = ("inference", "forces", "force-training")


def run_pass(conv, x, y, w, src, dst, which):
    if which == "inference":
        with torch.no_grad():
            return [conv(x, y, w, src, dst)]
    x, y, w = (t.detach().requires_grad_(True) for t in (x, y, w))
    out = conv(x, y, w, src, dst)
    energy = torch.tanh(out).sum()
    if which == "forces":
        return list(torch.autograd.grad(energy, (x, y, w)))
    gx, gy = torch.autograd.grad(energy, (x, y), create_graph=True)
    return list(torch.autograd.grad(gx.square().sum() + gy.square().sum(), (x, y, w)))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(conv, args, x, y, w, src, dst, which, device):
    for _ in range(args.warmup):
        run_pass(conv, x, y, w, src, dst, which)
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
    times = []
    for _ in range(args.steps):
        t = time.perf_counter()
        result = run_pass(conv, x, y, w, src, dst, which)
        sync(device)
        times.append(time.perf_counter() - t)
    peak = (torch.cuda.max_memory_allocated(device) - base) / 2**20 if device.type == "cuda" else float("nan")
    return statistics.median(times) * 1e3, peak, [r.detach() for r in result]


def _count(minimum):
    def parse(text):
        value = int(text)
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be an integer >= {minimum}, got {value}")
        return value

    return parse


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--backends", default="codegen,folded,triton")
    parser.add_argument("--layer", type=int, default=1, choices=(0, 1), help="0: first conv layer, 1: second (211 paths)")
    parser.add_argument("--num-features", type=int, default=16)
    parser.add_argument("--lmax", type=int, default=2)
    parser.add_argument("--graph", default="spingnn-3408", help="spingnn-3408 | omat-768 | md-10k | smoke")
    parser.add_argument("--dtype", default="float32", choices=("float32", "float64"))
    parser.add_argument("--passes", default=",".join(PASSES))
    parser.add_argument("--warmup", type=_count(0), default=3)
    parser.add_argument("--steps", type=_count(1), default=10)
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_default_dtype(dtype)
    g = benchmark_graph(args.graph)
    src, dst, n = g["src"].to(device), g["dst"].to(device), g["num_nodes"]
    spec = spingnn_layer(args.layer, args.num_features, args.lmax)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        print(f"device: {props.name} (sm_{props.major}{props.minor}), torch {torch.__version__}")
        print(f"torch CUDA arch list: {torch.cuda.get_arch_list()}")
    problem = f"layer {args.layer} nf={args.num_features} lmax={args.lmax} {len(spec[3])} paths"
    print(f"problem: {problem}; graph {args.graph}: N={n} E={src.numel()}")
    passes = args.passes.split(",")
    reference = {}
    header = f"{'backend':8s} {'impl':12s} " + " ".join(f"{p + ' ms':>18s} {'peak MB':>9s}" for p in passes)
    print(header + "   max rel.diff vs first")

    def benchmark_backend(backend):
        t0 = time.perf_counter()
        conv = o3.TensorProductConv(*spec, backend=backend).to(device)
        build = time.perf_counter() - t0
        gen = torch.Generator().manual_seed(0)  # identical inputs even if the previous backend failed
        x = torch.randn(n, conv.irreps_in1.dim, generator=gen, dtype=torch.float64).to(device, dtype)
        y = torch.randn(src.numel(), conv.irreps_in2.dim, generator=gen, dtype=torch.float64).to(device, dtype)
        w = torch.randn(src.numel(), conv.weight_numel, generator=gen, dtype=torch.float64).to(device, dtype)
        cells, diffs = [], []
        candidate_reference = {}
        for which in passes:
            ms, peak, result = measure(conv, args, x, y, w, src, dst, which, device)
            cells.append(f"{ms:18.2f} {peak:9.1f}")
            if which in reference:
                diffs.append(
                    max(
                        ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item() for a, b in zip(result, reference[which])
                    )
                )
            else:
                candidate_reference[which] = result
        impl = getattr(conv, "last_impl", backend)
        reason = getattr(conv, "fallback_reason", None)
        diff = f"{max(diffs):.1e}" if diffs else "(reference)"
        row = (
            f"{backend:8s} {str(impl):12s} "
            + " ".join(cells)
            + f"   {diff}   build {build:.1f}s"
            + (f"   fallback: {reason}" if reason else "")
        )
        return row, candidate_reference

    for backend in args.backends.split(","):
        try:
            row, candidate_reference = benchmark_backend(backend)
        except Exception as error:  # noqa: BLE001
            print(f"{backend:8s} unavailable: {type(error).__name__}: {error}")
            traceback.print_exc()
            continue
        if not reference:
            reference = candidate_reference  # A backend that fails partway cannot supply the reference.
        print(row)


if __name__ == "__main__":
    main()
