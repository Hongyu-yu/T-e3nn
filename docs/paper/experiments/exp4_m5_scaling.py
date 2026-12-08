"""Measure Phase 3's periodic O(3) UVU potential with paged and native convolution."""

import argparse
import fcntl
import gc
import hashlib
import json
import os
import socket
import statistics
import subprocess
import time
import traceback
from pathlib import Path

import torch

from benchmarks.adapters._o3_problems import conv_o3
from benchmarks.adapters._spingnn_problems import GRAPHS, LATTICE_JITTER, _lattice_positions, benchmark_graph
from te3nn import o3
from te3nn.kernels import Graph
from te3nn.kernels.backends.external import library_module
from te3nn.kernels.ir import erase_labels, lower_tensor_product
from te3nn.kernels.streaming import _Displacement

STREAM_SIZES = (10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 10_000_000)
EXTERNAL_SIZES = (10_000, 50_000, 100_000, 200_000)
SHARDS = [
    ("stream", "inference", STREAM_SIZES[:5]),
    ("stream", "forces", STREAM_SIZES[:5]),
    ("stream", "inference", STREAM_SIZES[5:7]),
    ("stream", "forces", STREAM_SIZES[5:7]),
    ("stream", "inference", STREAM_SIZES[7:8]),
    ("stream", "forces", STREAM_SIZES[7:8]),
    ("stream", "inference", STREAM_SIZES[8:]),
    ("stream", "forces", STREAM_SIZES[8:]),
    *((arm, task, EXTERNAL_SIZES) for arm in ("luna", "oeq") for task in ("inference", "forces")),
]
RTOL, ATOL = 1.3e-6, 1e-5
MIB = 2**20


class EdgeFeatures(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.sh = o3.SphericalHarmonics([0, 1, 2], normalize=True, normalization="component")
        self.register_buffer("centers", torch.linspace(0, 2, 8))
        self.register_buffer("box", torch.ones(3))

    def forward(self, displacement, _edge_ids):
        displacement = displacement - self.box * torch.round(displacement / self.box)
        length = torch.linalg.vector_norm(displacement, dim=-1, keepdim=True)
        return self.sh(displacement), torch.exp(-(length - self.centers).square())


def node_energy(features):
    return features[:, :32].tanh().mean(-1)


def metrics(candidate, reference):
    candidate, reference = candidate.detach().cpu().double(), reference.detach().cpu().double()
    finite = torch.isfinite(candidate) & torch.isfinite(reference)
    delta = (candidate - reference).abs()
    return {
        "elements": reference.numel(),
        "mismatched": int((~finite | (delta > ATOL + RTOL * reference.abs())).sum()),
        "max_abs": float(delta.max()) if bool(finite.all()) else None,
    }


def base_graph():
    path = Path(os.environ["PAPER_RAW"]) / "exp4-md10k.pt"
    config = GRAPHS["md-10k"]
    positions = _lattice_positions(config["cells"], config["seed"], LATTICE_JITTER).float()
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not path.is_file():
            generated = benchmark_graph("md-10k")
            temp = path.with_suffix(".tmp")
            torch.save((generated["src"], generated["dst"], positions, generated["stats"]), temp)
            temp.replace(path)
        src, dst, cached_positions, stats = torch.load(path, weights_only=True)

    expected = "808a6d7fd850774a3a08d73f5e46933ed328877f09d39ad98b5140bdb48b1c6a"
    digest = hashlib.sha256()
    for index in (src, dst):
        digest.update(index.numpy().astype("<i8").tobytes())
    if digest.hexdigest() != expected or stats["sha256"] != expected or not torch.equal(positions, cached_positions):
        raise ValueError("Cached md-10k fixture differs from the Phase 3 graph")
    return src, dst, positions, stats


class PeriodicModel:
    def __init__(self, arm, device):
        self.device = device
        config = GRAPHS["md-10k"]
        src, dst, base_pos, self.base_stats = base_graph()
        self.base_size = self.base_stats["num_nodes"]
        self.period = config["cells"][2]
        self.box_xy = list(config["cells"][:2])
        # Orient each reciprocal pair once so the z-image connects adjacent periods.
        mask = src < dst
        self.a, self.b = src[mask], dst[mask]
        jump = torch.round((base_pos[self.a, 2] - base_pos[self.b, 2]) / self.period).long()
        self.template = tuple(t.to(device) for t in (self.a, self.b, jump, base_pos))
        spec = conv_o3(32, 2)
        self.conv = o3.TensorProductConv(*spec, backend="triton").to(device)
        self.radial = torch.nn.Sequential(
            torch.nn.Linear(8, 64), torch.nn.SiLU(), torch.nn.Linear(64, self.conv.weight_numel)
        ).to(device)
        self.radial.requires_grad_(False)
        self.edge_features = EdgeFeatures().to(device)
        self.stream = o3.StreamingConvolution(self.conv, self.edge_features, self.radial, max_edges=8192, max_nodes=512)
        self.external = None
        if arm != "stream":
            lib = library_module(arm)
            self.external = lib.Conv(lib.import_library(strict=True), erase_labels(lower_tensor_product(self.conv.tp)),
                                     torch.float32, device)

    def edge_count(self, n):
        periods, tail = divmod(n, self.base_size)
        return 2 * (periods * self.a.numel() + int((self.a < tail).sum()))

    def build(self, n):
        a, b, jump, pos0 = self.template
        repeat = (n + self.base_size - 1) // self.base_size
        periods = torch.arange(repeat, device=self.device)[:, None]
        first = (a[None, :] + periods * self.base_size).flatten()
        second = ((b[None, :] + (periods + jump) * self.base_size) % n).flatten()
        if n % self.base_size:
            use = first < n
            first, second = first[use], second[use]
        src, dst = torch.cat((first, second)), torch.cat((second, first))
        del first, second
        order = torch.argsort(dst * n + src)
        graph = Graph(src[order], dst[order], n, validate=False)
        del order, src, dst
        pos = pos0.repeat((repeat, 1))[:n].clone()
        pos[:, 2] += torch.arange(n, device=self.device).div(self.base_size, rounding_mode="floor") * self.period
        self.edge_features.box.copy_(pos.new_tensor([*self.box_xy, repeat * self.period]))
        features = torch.randn((n, self.conv.irreps_in1.dim), generator=torch.Generator().manual_seed(1043)).to(self.device)
        return features, pos, graph

    def make_step(self, n, task, arm):
        x, pos, graph = self.build(n)
        want_forces = task == "forces"
        if arm == "stream":
            _ = graph.dst_rowptr
            if want_forces:
                return lambda: self.stream.energy_and_forces(x, pos, graph, node_energy)
            return lambda: (self.stream(x, pos, graph),)

        apply, _ = self.external.bind(graph.edge_src, graph.edge_dst, n)
        edge_ids = torch.arange(graph.num_edges, device=self.device)

        def run():
            with torch.set_grad_enabled(want_forces):
                coords = pos.detach().requires_grad_(want_forces)
                displacement = (_Displacement.apply(coords, graph) if want_forces
                                else coords[graph.edge_src] - coords[graph.edge_dst])
                sh, radial = self.edge_features(displacement, edge_ids)
                out = apply(x, sh, self.radial(radial))
                if not want_forces:
                    return (out,)
                energy = node_energy(out).sum()
                return energy.detach(), -torch.autograd.grad(energy, coords)[0]

        return run


def finite(tensor):
    # A full-sized boolean mask would change the capacity of the inference workload.
    low, high = torch.aminmax(tensor)
    return bool(torch.isfinite(low) & torch.isfinite(high))


def probe(model, n, task, arm, repeats):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ooms = torch.cuda.memory_stats().get("num_ooms", 0)
    stage = "setup"
    try:
        step = model.make_step(n, task, arm)
        stage = "warmup"
        sample = step()
        torch.cuda.synchronize()
        setup_peak = torch.cuda.max_memory_allocated() / MIB
        stage = "verification"
        if not all(finite(v) for v in sample):
            raise ValueError("Nonfinite output")
        del sample
        torch.cuda.reset_peak_memory_stats()
        times = []
        stage = "measurement"
        for _ in range(repeats):
            start = time.perf_counter()
            sample = step()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
            del sample
        return {"status": "FIT", "setup_and_warmup_peak_mib": setup_peak,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / MIB,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / MIB,
                "median_ms": statistics.median(times) if times else None, "times_ms": times}
    except Exception as exc:
        oom = (isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
               or torch.cuda.memory_stats().get("num_ooms", 0) > ooms)
        return {"status": "OOM" if oom else "ERROR", "stage": stage, "error": str(exc),
                "trace": traceback.format_exc()[-3400:]}


def find_external_limit(test, samples, gpu, arm, task):
    # Use the historical boundary only as a hint. Both adjacent endpoints must be rerun on this allocation.
    hints = {
        ("4090", "luna", "inference"): 526740, ("4090", "oeq", "inference"): 529143,
        ("5090", "luna", "inference"): 674646, ("5090", "oeq", "inference"): 677778,
        ("4090", "luna", "forces"): 248383, ("4090", "oeq", "forces"): 250002,
        ("5090", "luna", "forces"): 315557, ("5090", "oeq", "forces"): 319943,
    }
    hint = hints[gpu, arm, task]
    fallback = [hint, hint + 1, 5000, 250_000, 400_000, 650_000, 900_000, 1_200_000, 1_600_000, 2_000_000]
    low = high = None
    while True:
        failures = [n for n, record in samples.items() if record["status"] == "OOM"]
        high = min(failures, default=None)
        low = max((n for n, record in samples.items()
                   if record["status"] == "FIT" and (high is None or n < high)), default=None)
        if low is not None and high is not None:
            if high == low + 1:
                break
            n = (low + high) // 2
        else:
            n = next((n for n in fallback if n not in samples and (high is None or n < high)
                      and (low is None or n > low)), None)
        if n is None or n in samples or test(n, 0)["status"] == "ERROR":
            break
    return low, high


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--no-limit-search", action="store_true")
    args = parser.parse_args()
    arm, task, sizes = SHARDS[args.shard]
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(935)
    device = torch.device("cuda")
    gpu = os.environ["PAPER_GPU"]
    props = torch.cuda.get_device_properties(device)
    if gpu not in props.name:
        raise RuntimeError(f"Expected RTX {gpu}; got {props.name}")
    cap = 24 * 2**30 if gpu == "4090" and props.total_memory > 24 * 2**30 else None
    if cap:
        torch.cuda.set_per_process_memory_fraction(cap / props.total_memory)
    job = os.environ["SLURM_JOB_ID"]
    raw = Path(os.environ["PAPER_RAW"]) / f"exp4-{job}.jsonl"
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    meta = {"job_id": job, "array_job_id": os.getenv("SLURM_ARRAY_JOB_ID"), "shard": args.shard, "host": socket.gethostname(),
            "gpu": gpu, "gpu_name": props.name, "gpu_uuid": "GPU-" + str(props.uuid).removeprefix("GPU-"),
            "device_total_mib": props.total_memory / MIB, "allocator_cap_mib": cap / MIB if cap else None,
            "arm": arm, "task": task, "source": source, "torch": str(torch.__version__),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "dtype": "float32", "tf32": False, "deterministic": True}

    def emit(kind, **record):
        line = json.dumps(dict(meta, kind=kind, **record), allow_nan=False)
        with raw.open("a") as handle:
            handle.write(line + "\n")
        print(line, flush=True)

    model = PeriodicModel(arm, device)
    emit("setup", graph=model.base_stats)
    samples = {}

    def test(n, repeats):
        record = probe(model, n, task, arm, repeats)
        samples[n] = record
        emit("measurement" if repeats else "capacity_probe", n=n, e=model.edge_count(n),
             average_degree=model.edge_count(n) / n, **record)
        return record

    for n in args.sizes or sizes:
        test(n, args.repeats)
    if arm == "stream":
        return

    if samples.get(10_000, {}).get("status") == "FIT":
        native_step = model.make_step(10_000, task, arm)
        native = tuple(v.detach().cpu() for v in native_step())
        del native_step
        streamed = model.make_step(10_000, task, "stream")()
        labels = ("features",) if task == "inference" else ("energy", "forces")
        emit("verification", n=10_000, rtol=RTOL, atol=ATOL,
             checks={label: metrics(got, ref) for label, got, ref in zip(labels, streamed, native)})
        del streamed, native
    if not args.no_limit_search:
        lower, upper = find_external_limit(test, samples, gpu, arm, task)
        emit("capacity", last_fit=lower, first_oom=upper, adjacent=bool(lower and upper == lower + 1),
             last_fit_edges=model.edge_count(lower) if lower else None,
             first_oom_edges=model.edge_count(upper) if upper else None)


if __name__ == "__main__":
    main()
