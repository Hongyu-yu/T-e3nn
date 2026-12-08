#!/usr/bin/env python3
"""Gates 2, 3, 4, 5 — RTX 5090 Wave 4C Benchmark and Verification Driver.

Strictly read-only on T-e3nn. Runs ALL Gate 2 backends (T-e3nn Wave 4B default
fork-join, T-e3nn serial, Live Luna 0.2.0, Live OpenEquivariance 0.7.0 det)
on the EXACT same RTX 5090 node, with isolated subprocess per cell,
pre_cell_mem_allocated == 0, ZERO TE3NN_* perf env vars, allow_tf32=False,
and torch.use_deterministic_algorithms(True).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import gc
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path


RESULT_MARKER = "__WAVE4C_BENCH_JSON__"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_cuobjdump() -> str:
    env_bin = os.environ.get("CUOBJDUMP")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("cuobjdump")
    if found:
        return found
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        cand = Path(cuda_home) / "bin" / "cuobjdump"
        if cand.is_file():
            return str(cand)
    return "/usr/local/cuda/bin/cuobjdump"


def _detect_cuda_arch() -> str:
    if os.environ.get("TORCH_CUDA_ARCH_LIST"):
        return os.environ["TORCH_CUDA_ARCH_LIST"]
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            return f"{major}.{minor}"
    except Exception:
        pass
    return "9.0"


CUOBJDUMP = _find_cuobjdump()

LUNA_CASES = {
    "C1": {
        "lmax": 2,
        "in1": "128x0e+64x1e+32x2e",
        "in2": "1x0e+1x1e+1x2e",
        "expected_out_simp": "224x0e+384x1e+352x2e",
        "graph": "omat-768",
    },
    "C2": {
        "lmax": 2,
        "in1": "128x0e+128x1o+128x2e",
        "in2": "1x0e+1x1o+1x2e+1x3o",
        "expected_out_simp": "384x0e+640x1o+640x2e+512x3o",
        "graph": "omat-768",
    },
    "C3": {
        "lmax": 3,
        "in1": "128x0e+64x1o+32x2e+32x3o",
        "in2": "1x0e+1x1o+1x2e+1x3o",
        "expected_out_simp": "256x0e+352x1o+384x2e+320x3o",
        "graph": "omat-768",
    },
    "C4": {
        "lmax": 3,
        "in1": "256x0e+256x1o+256x2e+256x3o",
        "in2": "1x0e+1x1o+1x2e+1x3o",
        "expected_out_simp": "1024x0e+1536x1o+1792x2e+1536x3o",
        "graph": "omat-768",
    },
    "C5": {
        "lmax": 4,
        "in1": "320x0e+96x1o+64x2e+32x3o+32x4e",
        "in2": "1x0e+1x1o+1x2e+1x3o+1x4e",
        "expected_out_simp": "544x0e+736x1o+832x2e+800x3o+704x4e",
        "graph": "omat-768",
    },
    "C6": {
        "lmax": 4,
        "in1": "128x0e+128x1o+128x2e+128x3o+128x4e",
        "in2": "1x0e+1x1o+1x2e+1x3o+1x4e",
        "expected_out_simp": "640x0e+1024x1o+1280x2e+1280x3o+1152x4e",
        "graph": "omat-768",
    },
    "C7": {
        "lmax": 5,
        "in1": "128x0e+64x1o+32x2e+32x3o+32x4e+32x5o",
        "in2": "1x0e+1x1o+1x2e+1x3o+1x4e+1x5o",
        "expected_out_simp": "320x0e+480x1o+576x2e+608x3o+608x4e+512x5o",
        "graph": "omat-768",
    },
    "C8": {
        "lmax": 5,
        "in1": "96x0e+96x1o+96x2e+96x3o+96x4e+96x5o",
        "in2": "1x0e+1x1o+1x2e+1x3o+1x4e+1x5o",
        "expected_out_simp": "576x0e+960x1o+1248x2e+1344x3o+1344x4e+1152x5o",
        "graph": "omat-448",
    },
}

SOC_CASES = {
    "SOC_L1_U16_l2": (1, 16, 2),
    "SOC_L1_U16_l3": (1, 16, 3),
}
SOC_GRAPH_DEFAULTS = {"SOC_L1_U16_l2": "spingnn-3408", "SOC_L1_U16_l3": "omat-768"}


def resolve_benchmark_graph(case: str, graph: str | None) -> str:
    if graph is not None:
        return graph
    if case in SOC_CASES:
        return SOC_GRAPH_DEFAULTS[case]
    try:
        return LUNA_CASES[case]["graph"]
    except KeyError as error:
        raise ValueError("case {!r} has no default benchmark graph".format(case)) from error


GRAPH_SPECS = {
    "omat-768": {"frames": 1, "cells": (8, 8, 12), "edges_per_frame": 37304, "seed": 768},
    "omat-448": {"frames": 1, "cells": (7, 8, 8), "edges_per_frame": 20386, "seed": 448},
    "spingnn-3408": {"frames": 2, "cells": (4, 4, 4), "edges_per_frame": 1704, "seed": 3408},
    "acc-32": {"frames": 1, "cells": (4, 4, 2), "edges_per_frame": 256, "seed": 32},
    "tiny-8": {"frames": 1, "cells": (2, 2, 2), "edges_per_frame": 24, "seed": 8},
}


def graph_cache_path(name, cache_dir):
    return Path(cache_dir) / f"graph_{name}.pt"


def build_or_load_graph(name: str, cache_dir: str) -> dict:
    import torch
    from benchmarks.adapters._spingnn_problems import (
        LATTICE_JITTER,
        _lattice_positions,
        _nearest_pairs,
        benchmark_graph,
    )

    p = graph_cache_path(name, cache_dir)
    if p.is_file():
        return torch.load(p, map_location="cpu", weights_only=False)

    if name in ("omat-768", "spingnn-3408"):
        g = benchmark_graph(name)
    else:
        spec = GRAPH_SPECS[name]
        frames, cells, edges_per_frame, seed = spec["frames"], tuple(spec["cells"]), spec["edges_per_frame"], spec["seed"]
        box = torch.tensor(cells, dtype=torch.float64)
        atoms = cells[0] * cells[1] * cells[2]
        sources, targets = [], []
        for frame in range(frames):
            positions = _lattice_positions(cells, seed + frame, LATTICE_JITTER)
            i, j, _ = _nearest_pairs(positions, box, edges_per_frame // 2)
            offset = frame * atoms
            sources += [i + offset, j + offset]
            targets += [j + offset, i + offset]
        src, dst = torch.cat(sources), torch.cat(targets)
        num_nodes = frames * atoms
        order = torch.sort(dst * num_nodes + src, stable=True).indices
        src, dst = src[order].contiguous(), dst[order].contiguous()
        in_deg = torch.bincount(dst, minlength=num_nodes)
        digest = hashlib.sha256()
        for idx in (src, dst):
            digest.update(idx.numpy().astype("<i8").tobytes())
        g = {
            "src": src,
            "dst": dst,
            "num_nodes": num_nodes,
            "stats": {
                "name": name,
                "num_nodes": num_nodes,
                "num_edges": int(src.shape[0]),
                "average_degree": float(src.shape[0]) / num_nodes,
                "min_in_degree": int(in_deg.min()),
                "max_in_degree": int(in_deg.max()),
                "sorted_by": "dst,src",
                "sha256": digest.hexdigest(),
            },
        }
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    torch.save(g, tmp)
    tmp.replace(p)
    return g


def build_case_spec(case_name: str):
    from te3nn import o3
    from benchmarks.adapters._spingnn_problems import interaction_tp_spec, spingnn_layer
    from benchmarks.adapters._o3_problems import conv_nosoc

    if case_name in SOC_CASES:
        layer, u, lmax = SOC_CASES[case_name]
        return spingnn_layer(layer, u, lmax)
    if case_name == "W3_dual":
        return conv_nosoc(16, 2, 2, truncate=False)
    cfg = LUNA_CASES[case_name]
    in1 = o3.Irreps(cfg["in1"])
    in2 = o3.Irreps(cfg["in2"])
    in1, in2, out, instructions = interaction_tp_spec(in1, in2, in2)
    assert str(out.simplify()) == str(
        o3.Irreps(cfg["expected_out_simp"])
    ), f"{case_name} mismatch: got {out.simplify()}, expected {cfg['expected_out_simp']}"
    return in1, in2, out, instructions


def configure_runtime(dtype_name: str, seed: int = 20261127):
    import torch

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    dtype = torch.float32 if dtype_name == "float32" else torch.float64
    torch.set_default_dtype(dtype)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    return dtype


def assert_clean_env(allow_serial_override: bool = False):
    bad = {}
    for k, v in os.environ.items():
        if k.startswith("TE3NN_"):
            if allow_serial_override and k == "TE3NN_TRITON_BACKWARD_STREAMS" and v == "0":
                continue
            bad[k] = v
    assert not bad, f"Forbidden TE3NN_* env vars detected: {bad}"
    if not allow_serial_override:
        assert "TE3NN_TRITON_BACKWARD_STREAMS" not in os.environ
    else:
        assert os.environ.get("TE3NN_TRITON_BACKWARD_STREAMS") == "0"


def build_runner(backend: str, in1, in2, out, instructions, src, dst, num_nodes, dtype, device):
    from te3nn import o3
    from te3nn.kernels import Graph
    from te3nn.kernels.ir import erase_labels, lower_tensor_product

    meta = {"backend": backend}
    if backend in ("te3nn_auto", "te3nn_serial", "te3nn_codegen", "te3nn_folded"):
        req = {
            "te3nn_auto": "auto",
            "te3nn_serial": "auto",
            "te3nn_codegen": "codegen",
            "te3nn_folded": "folded",
        }[backend]
        conv = o3.TensorProductConv(
            in1,
            in2,
            out,
            instructions,
            shared_weights=False,
            internal_weights=False,
            backend=req,
        ).to(device=device, dtype=dtype)
        graph = Graph(src, dst, num_nodes)
        _ = graph.dst_rowptr
        _ = graph.dst_perm
        _ = graph.src_rowptr
        _ = graph.src_perm
        meta["resolved_backend"] = conv.backend
        meta["weight_numel"] = int(conv.weight_numel)
        meta["edge_permutation"] = False

        def apply(x, y, w):
            return conv(x, y, w, graph=graph)

        return apply, conv, meta

    tp = o3.TensorProduct(
        in1,
        in2,
        out,
        instructions,
        shared_weights=False,
        internal_weights=False,
        _optimize_einsums=False,
    )
    erased = erase_labels(lower_tensor_product(tp))

    if backend == "luna":
        from te3nn.kernels.backends.external import luna as ext_luna

        lib = ext_luna.import_library(strict=True)
        conv = ext_luna.Conv(lib, erased, dtype, device)
        assert conv.path_weight_error < 1e-15, f"luna path_weight_error={conv.path_weight_error}"
        apply, bind_info = conv.bind(src, dst, num_nodes)
        assert bind_info.get("edge_permutation") is False
        meta.update(conv.describe())
        meta.update(bind_info)
        meta["path_weight_error"] = float(conv.path_weight_error)
        return apply, conv, meta

    if backend == "oeq_det":
        from te3nn.kernels.backends.external import oeq as ext_oeq

        lib = ext_oeq.import_library(strict=True)
        conv = ext_oeq.Conv(lib, erased, dtype, device, deterministic=True)
        assert conv.path_weight_error < 1e-15, f"oeq path_weight_error={conv.path_weight_error}"
        apply, bind_info = conv.bind(src, dst, num_nodes)
        assert bind_info.get("edge_permutation") is False
        assert bind_info.get("weight_layout") == "e3nn"
        meta.update(conv.describe())
        meta.update(bind_info)
        meta["path_weight_error"] = float(conv.path_weight_error)
        return apply, conv, meta

    raise ValueError(f"Unknown backend: {backend}")


def make_inputs(
    num_nodes,
    num_edges,
    in1_dim,
    in2_dim,
    out_dim,
    weight_numel,
    dtype,
    device,
    order: int,
    seed: int = 20261127,
    fp64_source: bool = False,
):
    import torch

    if fp64_source:
        gen = torch.Generator(device="cpu").manual_seed(seed)

        def _mk(shape):
            return (torch.randn(shape, generator=gen, dtype=torch.float64) / 4.0).to(device=device, dtype=dtype).contiguous()

    else:
        gen = torch.Generator(device=device).manual_seed(seed)

        def _mk(shape):
            return (torch.randn(shape, generator=gen, device=device, dtype=dtype) / 4.0).contiguous()

    inp = {
        "x": _mk((num_nodes, in1_dim)),
        "y": _mk((num_edges, in2_dim)),
        "w": _mk((num_edges, weight_numel)),
    }
    if order >= 1:
        inp["g"] = _mk((num_nodes, out_dim))
    if order >= 2:
        inp["rx"] = _mk((num_nodes, in1_dim))
        inp["ry"] = _mk((num_edges, in2_dim))
        inp["rw"] = _mk((num_edges, weight_numel))
    if order >= 3:
        inp["sx"] = _mk((num_nodes, in1_dim))
        inp["sy"] = _mk((num_edges, in2_dim))
        inp["sw"] = _mk((num_edges, weight_numel))
        inp["sg"] = _mk((num_nodes, out_dim))
    return inp


def load_neutral_fixture(path, case, graph_name, dtype_name, in1, in2, out, weight_numel, device):
    import torch
    from te3nn import o3

    from neutral_fixtures import validate_fixture, problem_digest

    with torch.serialization.safe_globals([slice]):
        fixture = torch.load(path, map_location="cpu", weights_only=True)
    validate_fixture(fixture)
    expected = (case, graph_name, dtype_name)
    actual = (fixture.get("case"), fixture.get("graph_name"), fixture.get("dtype"))
    if actual != expected:
        raise ValueError("fixture identity mismatch: {} != {}".format(actual, expected))
    problem = fixture["problem"]
    if (
        problem["irreps_in1"] != str(in1)
        or problem["irreps_in2"] != str(in2)
        or problem["irreps_out"] != str(out)
        or problem["weight_numel"] != weight_numel
    ):
        raise ValueError("fixture tensor-product problem differs from the active case")
    if problem["raw_instructions"] != [list(ins[:5]) for ins in build_case_spec(case)[3]]:
        raise ValueError("fixture raw instruction sequence differs from the active unmerged problem")
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        reference_tp = o3.TensorProduct(
            in1,
            in2,
            out,
            [tuple(ins) for ins in problem["raw_instructions"]],
            shared_weights=False,
            internal_weights=False,
            _optimize_einsums=True,
        )
    finally:
        torch.set_default_dtype(previous_dtype)
    normalized = [list(ins[:5]) + list(ins[5:]) for ins in reference_tp.instructions]
    if normalized != problem["instructions"] or int(reference_tp.weight_numel) != problem["weight_numel"]:
        raise ValueError("fixture instruction normalization or weight layout differs from active front end")
    dtype = getattr(torch, dtype_name)
    tensors = {name: value.to(device=device, dtype=dtype) for name, value in fixture["tensors"].items()}
    graph = {name: fixture["graph"][name].to(device=device) for name in ("src", "dst")}
    graph["num_nodes"] = fixture["graph"]["num_nodes"]
    metadata = {
        "operator_sha256": problem_digest(problem),
        "graph_sha256": fixture["graph_sha256"],
        "references": fixture["references"],
        "reference_sha256": fixture["reference_sha256"],
        "reference_binding": fixture["reference_binding"],
        "problem_identity_sha256": fixture["problem_identity_sha256"],
        "sender_perm": fixture["graph"]["sender_perm"],
    }
    del fixture
    return graph, tensors, metadata


def run_order_chain(apply, inp, order: int, record_events: bool = False):
    """Exact LunaTP full (x, y, w) derivative chain.
    For order=2, returns (dg, dx, dy, dw) in canonical audit order!
    """
    import torch

    if order == 0:
        if record_events:
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
            with torch.no_grad():
                out = apply(inp["x"], inp["y"], inp["w"])
            ev_e.record()
            torch.cuda.synchronize()
            ms = float(ev_s.elapsed_time(ev_e))
            return (out,), {"stage_gpu_ms": ms, "cum_gpu_ms": ms}
        with torch.no_grad():
            out = apply(inp["x"], inp["y"], inp["w"])
        return (out,), None

    x = inp["x"].detach().requires_grad_(True)
    y = inp["y"].detach().requires_grad_(True)
    w = inp["w"].detach().requires_grad_(True)
    g = inp["g"].detach().requires_grad_(order >= 2)
    rx = inp["rx"].detach().requires_grad_(order >= 3) if order >= 2 else None
    ry = inp["ry"].detach().requires_grad_(order >= 3) if order >= 2 else None
    rw = inp["rw"].detach().requires_grad_(order >= 3) if order >= 2 else None
    sx = inp["sx"].detach() if order >= 3 else None
    sy = inp["sy"].detach() if order >= 3 else None
    sw = inp["sw"].detach() if order >= 3 else None
    sg = inp["sg"].detach() if order >= 3 else None

    if record_events:
        ev_cum_s = torch.cuda.Event(enable_timing=True)
        ev_stg_s = torch.cuda.Event(enable_timing=True)
        ev_stg_e = torch.cuda.Event(enable_timing=True)
        ev_cum_e = torch.cuda.Event(enable_timing=True)
        ev_cum_s.record()
    else:
        ev_cum_s = ev_stg_s = ev_stg_e = ev_cum_e = None

    out = apply(x, y, w)

    if order == 1:
        if record_events:
            ev_stg_s.record()
        g1 = torch.autograd.grad(out, (x, y, w), grad_outputs=g, create_graph=False)
        if record_events:
            ev_stg_e.record()
            ev_cum_e.record()
            torch.cuda.synchronize()
            return g1, {
                "stage_gpu_ms": float(ev_stg_s.elapsed_time(ev_stg_e)),
                "cum_gpu_ms": float(ev_cum_s.elapsed_time(ev_cum_e)),
            }
        return g1, None

    g1 = torch.autograd.grad(out, (x, y, w), grad_outputs=g, create_graph=True)

    if order == 2:
        if record_events:
            ev_stg_s.record()
        # Return in explicit (dg, dx, dy, dw) order
        g2 = torch.autograd.grad(g1, (g, x, y, w), grad_outputs=(rx, ry, rw), create_graph=False)
        if record_events:
            ev_stg_e.record()
            ev_cum_e.record()
            torch.cuda.synchronize()
            return g2, {
                "stage_gpu_ms": float(ev_stg_s.elapsed_time(ev_stg_e)),
                "cum_gpu_ms": float(ev_cum_s.elapsed_time(ev_cum_e)),
            }
        return g2, None

    g2 = torch.autograd.grad(g1, (g, x, y, w), grad_outputs=(rx, ry, rw), create_graph=True)
    if order == 3:
        if record_events:
            ev_stg_s.record()
        g3 = torch.autograd.grad(
            g2,
            (g, x, y, w, rx, ry, rw),
            grad_outputs=(sg, sx, sy, sw),
            create_graph=False,
        )
        if record_events:
            ev_stg_e.record()
            ev_cum_e.record()
            torch.cuda.synchronize()
            return g3, {
                "stage_gpu_ms": float(ev_stg_s.elapsed_time(ev_stg_e)),
                "cum_gpu_ms": float(ev_cum_s.elapsed_time(ev_cum_e)),
            }
        return g3, None

    raise ValueError(f"Unsupported order {order}")


def stats_summary(vals: list[float]) -> dict:
    s = sorted(vals)
    n = len(s)
    med = float(statistics.median(s))
    # Linear-interpolated Q25/Q75

    def _pct(p):
        idx = p * (n - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return float(s[lo])
        return float(s[lo] + (idx - lo) * (s[hi] - s[lo]))

    q25 = _pct(0.25)
    q75 = _pct(0.75)
    return {
        "median": round(med, 5),
        "q25": round(q25, 5),
        "q75": round(q75, 5),
        "iqr": round(q75 - q25, 5),
        "mean": round(float(statistics.fmean(s)), 5),
        "min": round(float(s[0]), 5),
        "max": round(float(s[-1]), 5),
    }


def _nspid_values(status_path="/proc/self/status"):
    try:
        for line in Path(status_path).read_text().splitlines():
            if line.startswith("NSpid:"):
                return tuple(int(value) for value in line.split()[1:])
    except (OSError, ValueError):
        pass
    return ()


NVML_PROBE_BYTES = 64 * 2**20


def valid_nvml_pulse(before, during, after):
    return (
        all(type(v) is int and 0 < v < (1 << 63) for v in (before, during, after))
        and NVML_PROBE_BYTES <= during - before <= NVML_PROBE_BYTES + 2 * 2**20
        and after == before
    )


@contextmanager
def process_peak(device, exclusive=False):
    peak = {"process_nvml_peak_bytes": None}
    if device.type != "cuda":
        peak["nvml_error"] = "CPU execution"
        yield peak
        return
    try:
        read, close, scope = make_nvml_reader(device.index or 0, exclusive_device=exclusive)
    except (OSError, AssertionError, RuntimeError, AttributeError) as error:
        peak["nvml_error"] = str(error)
        yield peak
        return
    stop = threading.Event()

    def sample():
        try:
            value = read()
            if value is None:
                peak["nvml_error"] = "no uniquely attributable process reading"
            else:
                peak["process_nvml_peak_bytes"] = max(value, peak["process_nvml_peak_bytes"] or 0)
        except (OSError, RuntimeError) as error:
            peak["nvml_error"] = str(error)

    def poll():
        while not stop.wait(0.01):
            sample()

    thread = threading.Thread(target=poll, daemon=True)
    sample()
    thread.start()
    try:
        yield peak
    finally:
        stop.set()
        thread.join()
        try:
            sample()
            peak.update(scope())
            if "nvml_error" in peak:
                peak["process_nvml_peak_bytes"] = None
        finally:
            close()


def bytes_to_mib(value):
    return None if value is None else value / (1024.0**2)


def _load_cudart():
    from importlib.util import find_spec

    candidates = []
    try:
        runtime = find_spec("nvidia.cuda_runtime")
    except ModuleNotFoundError:
        runtime = None
    if runtime:
        candidates.extend(str(Path(root) / "lib/libcudart.so.12") for root in runtime.submodule_search_locations or ())
    for name in (*candidates, "libcudart.so.12", "libcudart.so"):
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        lib.cudaFree.argtypes = [ctypes.c_void_p]
        return lib
    raise OSError("unable to load libcudart")


def make_nvml_reader(device_index: int = 0, exclusive_device: bool = False):
    import torch

    class ProcessInfo(ctypes.Structure):
        _fields_ = (
            ("pid", ctypes.c_uint),
            ("bytes", ctypes.c_ulonglong),
            ("gpu_instance", ctypes.c_uint),
            ("compute_instance", ctypes.c_uint),
        )

    nvml = ctypes.CDLL("libnvidia-ml.so.1")
    query = nvml.nvmlDeviceGetComputeRunningProcesses_v3
    rc = nvml.nvmlInit_v2()
    assert rc == 0, f"nvmlInit_v2 failed: {rc}"
    uuid_str = str(torch.cuda.get_device_properties(device_index).uuid).removeprefix("GPU-")
    handle = ctypes.c_void_p()
    rc = nvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid_str}".encode(), ctypes.byref(handle))
    assert rc == 0, f"nvmlDeviceGetHandleByUUID failed: {rc}"
    pid = os.getpid()
    nspids = _nspid_values()
    scope_counts = {}

    def process_bytes():
        count = ctypes.c_uint(0)
        rc = query(handle, ctypes.byref(count), None)
        if rc not in (0, 7):
            return {}
        count.value += 8
        rows = (ProcessInfo * count.value)()
        if query(handle, ctypes.byref(count), rows) != 0:
            return {}
        snapshot = {}
        for row in rows[: count.value]:
            if row.pid in snapshot or row.pid <= 0 or not 0 < row.bytes < (1 << 63):
                return {}
            snapshot[row.pid] = row.bytes
        return snapshot

    size = NVML_PROBE_BYTES
    probe = dict(attempted=True, verified=False, probe_bytes=size, allocator="cudaMalloc", source="usedGpuMemory")
    try:
        runtime = _load_cudart()
        torch.cuda.set_device(device_index)
        torch.cuda.synchronize(device_index)
        before = process_bytes()
        ptr = ctypes.c_void_p()
        try:
            rc = runtime.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(size))
            if rc or not ptr:
                raise RuntimeError(f"cudaMalloc failed: {rc}")
            torch.cuda.synchronize(device_index)
            during = process_bytes()
        finally:
            rc = runtime.cudaFree(ptr) if ptr else 0
            torch.cuda.synchronize(device_index)
            after = process_bytes()
            if rc:
                raise RuntimeError(f"cudaFree failed: {rc}")
        if before.keys() == during.keys() == after.keys():
            matches = [p for p in before if valid_nvml_pulse(before[p], during[p], after[p])]
            if len(matches) == 1 and (not exclusive_device or len(before) == 1):
                host_pid = matches[0]
                probe.update(
                    verified=True,
                    host_pid=host_pid,
                    before_bytes=before[host_pid],
                    during_bytes=during[host_pid],
                    after_bytes=after[host_pid],
                )
        if not probe["verified"]:
            probe.update(before_by_pid=before, during_by_pid=during, after_by_pid=after)
    except (OSError, RuntimeError, AttributeError) as exc:
        probe["error"] = str(exc)

    def read_bytes():
        value, scope = None, "diagnostic"
        if probe["verified"]:
            rows = process_bytes()
            host_pid = probe["host_pid"]
            if host_pid in rows and (not exclusive_device or len(rows) == 1):
                value = rows[host_pid]
                if host_pid == pid:
                    scope = "process_pid"
                elif host_pid in nspids:
                    scope = "process_nspid"
                else:
                    scope = "per_process_container_verified"
        scope_counts[scope] = scope_counts.get(scope, 0) + 1
        return value

    def scope_info():
        used = {name: count for name, count in scope_counts.items() if name != "diagnostic"}
        scopes = sorted(used)
        return {
            "nvml_scope": scopes[0] if len(scopes) == 1 else "mixed" if scopes else "diagnostic",
            "nvml_scope_counts": dict(sorted(scope_counts.items())),
            "exclusive_device_probe": dict(probe),
        }

    def close():
        nvml.nvmlShutdown()

    return read_bytes, close, scope_info


@contextmanager
def launched_triton_kernels():
    from triton.compiler.compiler import CompiledKernel

    launched = {}
    descriptor = CompiledKernel.run

    def observed(kernel):
        launch = descriptor.__get__(kernel)

        def run(*args, **kwargs):
            result = launch(*args, **kwargs)
            launched[(kernel.name, kernel.hash)] = kernel
            return result

        return run

    CompiledKernel.run = property(observed)
    try:
        yield launched
    finally:
        CompiledKernel.run = descriptor


def inspect_compiled_triton_kernels(prefix_filter: tuple[str, ...] | None = None, objects=None) -> list[dict]:
    """Inspect ALL live Triton CompiledKernel objects in memory via metadata, cubin cuobjdump, SASS, and PTX."""
    from triton.compiler.compiler import CompiledKernel

    results = []
    seen = set()
    for obj in gc.get_objects() if objects is None else objects:
        if not isinstance(obj, CompiledKernel):
            continue
        key = (getattr(obj, "name", ""), getattr(obj, "hash", id(obj)))
        if key in seen:
            continue
        seen.add(key)
        name = getattr(obj, "name", "unknown")
        if prefix_filter is not None and not name.startswith(prefix_filter):
            continue
        try:
            if getattr(obj, "n_regs", None) is None and hasattr(obj, "_init_handles"):
                obj._init_handles()
        except Exception:
            pass
        meta = getattr(obj, "metadata", None)
        n_regs = getattr(obj, "n_regs", None)
        n_spills = getattr(obj, "n_spills", None)
        shared_meta = getattr(meta, "shared", None) if meta is not None else None
        num_warps = getattr(meta, "num_warps", None) if meta is not None else None
        num_stages = getattr(meta, "num_stages", None) if meta is not None else None

        asm = getattr(obj, "asm", {}) or {}
        mg = getattr(obj, "metadata_group", None) or {}
        ptx_text = asm.get("ptx", "")
        if not ptx_text:
            for _, p in mg.items():
                if str(p).endswith(".ptx") and Path(p).is_file():
                    ptx_text = Path(p).read_text(errors="ignore")
                    break
        if isinstance(ptx_text, bytes):
            ptx_text = ptx_text.decode("utf-8", errors="ignore")
        ptx_available = bool(ptx_text and ptx_text.strip())
        ptx_atomics = re.findall(r"(?m)^\s*(?:@\S+\s+)?(?:atom|red)\.\S+", ptx_text) if ptx_available else []
        ptx_bar_sync = re.findall(r"(?m)^\s*(?:@\S+\s+)?bar\.sync\b", ptx_text) if ptx_available else []
        ptx_sha256 = hashlib.sha256(ptx_text.encode()).hexdigest() if ptx_available else None

        cubin_bytes = asm.get("cubin", None)
        cubin_path_cached = None
        if not (isinstance(cubin_bytes, (bytes, bytearray)) and len(cubin_bytes) > 0):
            for _, p in mg.items():
                if str(p).endswith(".cubin") and Path(p).is_file():
                    cubin_path_cached = str(p)
                    break
        cubin_res = {
            "reg": None,
            "stack_bytes": None,
            "local_bytes": None,
            "shared_bytes": None,
            "sass_stl_count": None,
            "sass_ldl_count": None,
            "cubin_sha256": None,
            "sass_sha256": None,
            "sass_atomic_count": None,
            "sass_bar_sync_count": None,
        }
        if ((isinstance(cubin_bytes, (bytes, bytearray)) and len(cubin_bytes) > 0) or cubin_path_cached) and Path(
            CUOBJDUMP
        ).is_file():
            tmp_created = False
            if cubin_path_cached:
                cpath = cubin_path_cached
            else:
                with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
                    tf.write(cubin_bytes)
                    cpath = tf.name
                tmp_created = True
            try:
                out_res = subprocess.check_output(
                    [CUOBJDUMP, "--dump-resource-usage", cpath], stderr=subprocess.STDOUT, text=True, timeout=30
                )
                regs, stacks, locals_, shareds = [], [], [], []
                for line in out_res.splitlines():
                    if "REG:" in line:
                        m_reg = re.search(r"REG:(\d+)", line)
                        m_st = re.search(r"STACK:(\d+)", line)
                        m_lo = re.search(r"LOCAL:(\d+)", line)
                        m_sh = re.search(r"SHARED:(\d+)", line)
                        if m_reg:
                            regs.append(int(m_reg.group(1)))
                        if m_st:
                            stacks.append(int(m_st.group(1)))
                        if m_lo:
                            locals_.append(int(m_lo.group(1)))
                        if m_sh:
                            shareds.append(int(m_sh.group(1)))
                cubin_res["reg"] = max(regs) if regs else None
                resource_rows = len(regs)
                cubin_res["stack_bytes"] = max(stacks) if resource_rows and len(stacks) == resource_rows else None
                cubin_res["local_bytes"] = max(locals_) if resource_rows and len(locals_) == resource_rows else None
                cubin_res["shared_bytes"] = max(shareds) if resource_rows and len(shareds) == resource_rows else None

                out_sass = subprocess.check_output(
                    [CUOBJDUMP, "--dump-sass", cpath], stderr=subprocess.STDOUT, text=True, timeout=60
                )
                cubin_res["sass_sha256"] = hashlib.sha256(out_sass.encode()).hexdigest()
                from audit_utils import sass_counts

                cubin_res.update(sass_counts(out_sass))
            finally:
                if tmp_created:
                    try:
                        os.unlink(cpath)
                    except OSError:
                        pass
        if isinstance(cubin_bytes, (bytes, bytearray)) and cubin_bytes:
            cubin_res["cubin_sha256"] = hashlib.sha256(cubin_bytes).hexdigest()
        elif cubin_path_cached and Path(cubin_path_cached).is_file():
            cubin_res["cubin_sha256"] = hashlib.sha256(Path(cubin_path_cached).read_bytes()).hexdigest()

        results.append(
            {
                "name": name,
                "compiled_hash": getattr(obj, "hash", id(obj)),
                "n_regs": int(n_regs) if n_regs is not None else None,
                "n_spills": int(n_spills) if n_spills is not None else None,
                "metadata_shared_bytes": int(shared_meta) if shared_meta is not None else None,
                "num_warps": int(num_warps) if num_warps is not None else None,
                "num_stages": int(num_stages) if num_stages is not None else None,
                "ptx_available": ptx_available,
                "ptx_sha256": ptx_sha256,
                "ptx_atomic_count": len(ptx_atomics) if ptx_available else None,
                "ptx_bar_sync_count": len(ptx_bar_sync) if ptx_available else None,
                "ptx_atomics_sample": ptx_atomics[:5],
                "cubin": cubin_res,
            }
        )
    results.sort(key=lambda r: r["name"])
    return results


# ======================== WORKERS ========================


def worker_prewarm_luna(args):
    import torch

    t0 = time.perf_counter()
    torch.cuda.set_device(0)
    dtype = configure_runtime(args.dtype)
    device = torch.device("cuda:0")
    in1, in2, out, instructions = build_case_spec(args.case)
    gdata = build_or_load_graph("tiny-8", args.graph_cache_dir)
    src = gdata["src"].to(device=device)
    dst = gdata["dst"].to(device=device)
    num_nodes = gdata["num_nodes"]
    apply, _, meta = build_runner("luna", in1, in2, out, instructions, src, dst, num_nodes, dtype, device)
    inp = make_inputs(
        num_nodes, int(src.shape[0]), in1.dim, in2.dim, out.dim, meta["weight_numel"], dtype, device, order=args.order
    )
    t_jit0 = time.perf_counter()
    for o in range(args.order + 1):
        outs, _ = run_order_chain(apply, inp, o, record_events=False)
        torch.cuda.synchronize()
        del outs
    jit_s = time.perf_counter() - t_jit0
    result = {
        "status": "OK",
        "case": args.case,
        "dtype": args.dtype,
        "max_order": args.order,
        "cold_jit_s": round(jit_s, 3),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    print(f"{RESULT_MARKER}{json.dumps(result)}", flush=True)


def worker_bench(args):
    import torch
    from te3nn import o3
    import te3nn as e3nn
    import triton
    from audit_utils import numerical_env, tensor_error

    t_wall0 = time.perf_counter()
    assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    pre_alloc = int(torch.cuda.memory_allocated(0))
    pre_res = int(torch.cuda.memory_reserved(0))
    assert pre_alloc == 0 and pre_res == 0, f"Dirty pre-cell memory: alloc={pre_alloc}, res={pre_res}"

    if args.backend == "te3nn_auto":
        assert_clean_env(allow_serial_override=False)
    elif args.backend == "te3nn_serial":
        assert_clean_env(allow_serial_override=True)

    dtype = configure_runtime(args.dtype)
    device = torch.device("cuda:0")
    prop = torch.cuda.get_device_properties(0)

    in1, in2, out, instructions = build_case_spec(args.case)
    fixture_data = None
    if args.fixture:
        gdata, fixture_tensors, fixture_data = load_neutral_fixture(
            args.fixture,
            args.case,
            args.graph,
            args.dtype,
            in1,
            in2,
            out,
            o3.TensorProduct(in1, in2, out, instructions, shared_weights=False, internal_weights=False).weight_numel,
            torch.device("cuda:0"),
        )
    else:
        gdata = build_or_load_graph(args.graph, args.graph_cache_dir)
    num_nodes = gdata["num_nodes"]
    src = gdata["src"].to(device=device)
    dst = gdata["dst"].to(device=device)
    num_edges = int(src.shape[0])
    if fixture_data is not None and args.backend == "oeq_det":
        from benchmarks.adapters import transpose_permutation

        sender_perm = transpose_permutation(torch, dst, src, num_nodes)
        if not torch.equal(sender_perm.cpu(), fixture_data["sender_perm"]):
            raise ValueError("OEq sender_perm differs from the neutral fixture")

    t_build0 = time.perf_counter()
    apply, conv_obj, meta = build_runner(args.backend, in1, in2, out, instructions, src, dst, num_nodes, dtype, device)
    torch.cuda.synchronize()
    build_s = time.perf_counter() - t_build0

    if fixture_data is None:
        inp = make_inputs(
            num_nodes, num_edges, in1.dim, in2.dim, out.dim, meta["weight_numel"], dtype, device, order=args.order
        )
    else:
        inp = fixture_tensors
        expected_shapes = {
            "x": (num_nodes, in1.dim),
            "y": (num_edges, in2.dim),
            "w": (num_edges, meta["weight_numel"]),
            "g": (num_nodes, out.dim),
            "rx": (num_nodes, in1.dim),
            "ry": (num_edges, in2.dim),
            "rw": (num_edges, meta["weight_numel"]),
            "sx": (num_nodes, in1.dim),
            "sy": (num_edges, in2.dim),
            "sw": (num_edges, meta["weight_numel"]),
            "sg": (num_nodes, out.dim),
        }
        if any(tuple(inp[name].shape) != shape for name, shape in expected_shapes.items()):
            raise ValueError("fixture input shapes differ from the active graph or case")

    reference_tensors = None
    reference_source = None
    reference_sha256 = None
    if fixture_data is not None:
        names = [
            "o{}_{}".format(args.order, index)
            for index in range(1 if args.order == 0 else 3 if args.order == 1 else 4 if args.order == 2 else 7)
        ]
        if names and all(name in fixture_data["references"] for name in names):
            reference_tensors = tuple(fixture_data["references"][name] for name in names)
            reference_source = fixture_data["reference_binding"]["source"]
            reference_sha256 = hashlib.sha256(
                json.dumps([(name, fixture_data["reference_sha256"][name]) for name in names], separators=(",", ":")).encode()
            ).hexdigest()
    with process_peak(device, getattr(args, "exclusive_single_gpu", False)) as nvml_peak:
        # First step (captures cold JIT if uncached)
        t_first0 = time.perf_counter()
        w0, _ = run_order_chain(apply, inp, args.order, record_events=False)
        torch.cuda.synchronize()
        first_step_s = time.perf_counter() - t_first0
        accuracy_tensors = []
        accuracy_status = "HOLD_REFERENCE_UNAVAILABLE"
        if reference_tensors is not None:
            tolerance = {"rtol": 1.3e-6, "atol": 1e-5} if args.dtype == "float32" else {"rtol": 1e-9, "atol": 1e-10}
            labels = {
                0: ("output",),
                1: ("dx", "dy", "dw"),
                2: ("dg", "dx", "dy", "dw"),
                3: ("d_g", "d_x", "d_y", "d_w", "d_rx", "d_ry", "d_rw"),
            }[args.order]
            accuracy_tensors = [
                tensor_error(label, actual.cpu(), expected, **tolerance)
                for label, actual, expected in zip(labels, w0, reference_tensors)
            ]
            accuracy_status = "PASS" if all(item["passed"] for item in accuracy_tensors) else "FAIL"
        del w0

        if args.backend in ("te3nn_auto", "te3nn_serial"):
            meta["last_impl"] = getattr(conv_obj, "last_impl", None)
            meta["fallback_reason"] = getattr(conv_obj, "fallback_reason", None)
            assert meta["last_impl"] == "triton", f"Expected triton, got {meta['last_impl']} ({meta['fallback_reason']})"

        for _ in range(max(0, args.warmup - 1)):
            ww, _ = run_order_chain(apply, inp, args.order, record_events=False)
            del ww
        torch.cuda.synchronize()

        # Check whether fork worker was activated on warm o2
        if args.backend in ("te3nn_auto", "te3nn_serial"):
            from te3nn.kernels.backends.triton import eager as triton_eager

            meta["fork_workers_active"] = bool(triton_eager._FORK_WORKERS)

        stage_ms, cum_ms = [], []
        for _ in range(args.repeats):
            torch.cuda.synchronize()
            outs, td = run_order_chain(apply, inp, args.order, record_events=True)
            stage_ms.append(td["stage_gpu_ms"])
            cum_ms.append(td["cum_gpu_ms"])
            del outs
        torch.cuda.synchronize()

    # Repeated-run raw-byte uint8 determinism check
    ra, _ = run_order_chain(apply, inp, args.order, record_events=False)
    ra = tuple(t.detach().contiguous().clone() for t in ra)
    torch.cuda.synchronize()
    rb, _ = run_order_chain(apply, inp, args.order, record_events=False)
    rb = tuple(t.detach().contiguous().clone() for t in rb)
    torch.cuda.synchronize()
    diff_bytes = 0
    mismatch_tensors = 0
    for ta, tb in zip(ra, rb):
        ba, bb = ta.view(torch.uint8), tb.view(torch.uint8)
        if not torch.equal(ba, bb):
            mismatch_tensors += 1
            diff_bytes += int((ba != bb).sum().item())
    del ra, rb, ta, tb, ba, bb
    torch.cuda.synchronize()

    # Clean peak VRAM measurement
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    base_alloc_mib = torch.cuda.memory_allocated(0) / (1024.0**2)
    om, _ = run_order_chain(apply, inp, args.order, record_events=False)
    torch.cuda.synchronize()
    peak_alloc_mib = torch.cuda.max_memory_allocated(0) / (1024.0**2)
    peak_res_mib = torch.cuda.max_memory_reserved(0) / (1024.0**2)
    del om
    torch.cuda.synchronize()

    res = {
        **nvml_peak,
        "status": "FAIL" if accuracy_status == "FAIL" else "OK",
        "case": args.case,
        "graph": args.graph,
        "dtype": args.dtype,
        "backend": args.backend,
        "order": args.order,
        "gpu_name": prop.name,
        "gpu_uuid": str(prop.uuid),
        "allocation_id": os.environ.get("SLURM_JOB_ID", os.environ.get("PHASE1_ALLOCATION_ID")),
        "device": str(device),
        "e3nn_version": e3nn.__version__,
        "e3nn_file": str(Path(e3nn.__file__).resolve()),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "pre_cell_mem_allocated": pre_alloc,
        "numerical_env": numerical_env(),
        "fixture_sha256": sha256_file(args.fixture) if args.fixture else None,
        "graph_sha256": fixture_data["graph_sha256"] if fixture_data else gdata.get("stats", {}).get("sha256"),
        "operator_sha256": fixture_data["operator_sha256"] if fixture_data else None,
        "accuracy_status": accuracy_status,
        "accuracy_tensors": accuracy_tensors,
        "determinism_status": "PASS" if diff_bytes == 0 else "FAIL",
        "timing_status": "RECORDED" if stage_ms and all(math.isfinite(value) for value in stage_ms) else "HOLD",
        "resolved_backend": meta.get("resolved_backend", args.backend),
        "strict_equivalence_pass": accuracy_status == "PASS" and diff_bytes == 0,
        "ref_sha256": reference_sha256,
        "reference_source": reference_source,
        "problem_identity_sha256": fixture_data["problem_identity_sha256"] if fixture_data else None,
        "pre_cell_mem_reserved": pre_res,
        "build_s": round(build_s, 3),
        "cold_jit_s": round(first_step_s, 3),
        "raw_stage_gpu_ms": stage_ms,
        "raw_cum_gpu_ms": cum_ms,
        "stage_gpu_ms": stats_summary(stage_ms),
        "cum_gpu_ms": stats_summary(cum_ms),
        "peak_alloc_mib": round(peak_alloc_mib, 2),
        "peak_reserved_mib": round(peak_res_mib, 2),
        "base_alloc_mib": round(base_alloc_mib, 2),
        "repeat_uint8_diff_bytes": diff_bytes,
        "repeat_mismatch_tensors": mismatch_tensors,
        "meta": meta,
        "total_wall_s": round(time.perf_counter() - t_wall0, 3),
    }
    print(f"{RESULT_MARKER}{json.dumps(res)}", flush=True)


def worker_bench_multi(args):
    """Isolated subprocess for one (case, dtype, backend), executing multiple orders while
    strictly enforcing pre_cell_mem_allocated == 0 and pre_cell_mem_reserved == 0 before EACH order."""
    import torch

    orders = [int(x) for x in args.orders.split(",") if x.strip() != ""]
    for order in orders:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        try:
            from te3nn.kernels.backends.triton import eager as triton_eager

            triton_eager._FORK_WORKERS.clear()
        except Exception:
            pass
        args.order = order
        try:
            worker_bench(args)
        except Exception as exc:
            is_oom = "OutOfMemoryError" in type(exc).__name__ or "CUDA out of memory" in str(exc)
            err = {
                "status": "OOM" if is_oom else "ERROR",
                "case": args.case,
                "graph": args.graph,
                "dtype": args.dtype,
                "backend": args.backend,
                "order": order,
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"{RESULT_MARKER}{json.dumps(err)}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


def worker_o2_parity(args):
    """Run o2 in an isolated subprocess, check repeated uint8 determinism, and either save or compare against reference .pt."""
    import torch

    assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    pre_alloc = int(torch.cuda.memory_allocated(0))
    assert pre_alloc == 0
    is_serial = args.mode_label == "serial"
    assert_clean_env(allow_serial_override=is_serial)

    dtype = configure_runtime(args.dtype)
    device = torch.device("cuda:0")
    in1, in2, out, instructions = build_case_spec(args.case)
    gdata = build_or_load_graph(args.graph, args.graph_cache_dir)
    num_nodes = gdata["num_nodes"]
    src = gdata["src"].to(device=device)
    dst = gdata["dst"].to(device=device)
    num_edges = int(src.shape[0])

    apply, conv_obj, meta = build_runner(
        "te3nn_serial" if is_serial else "te3nn_auto",
        in1,
        in2,
        out,
        instructions,
        src,
        dst,
        num_nodes,
        dtype,
        device,
    )
    order = args.order
    inp = make_inputs(num_nodes, num_edges, in1.dim, in2.dim, out.dim, meta["weight_numel"], dtype, device, order=order)

    # Warmup 3 steps so the selected stream mode is active.
    for _ in range(3):
        w0, _ = run_order_chain(apply, inp, order, record_events=False)
        del w0
    torch.cuda.synchronize()
    assert getattr(conv_obj, "last_impl", None) == "triton"

    from te3nn.kernels.backends.triton import eager as triton_eager

    fork_active = bool(triton_eager._FORK_WORKERS)
    if not is_serial:
        assert fork_active, "Expected fork-join worker stream to be active in default mode!"
    else:
        assert not fork_active, "Expected NO fork-join worker stream in serial mode!"

    r1, _ = run_order_chain(apply, inp, order, record_events=False)
    r1 = tuple(t.detach().contiguous().cpu() for t in r1)
    torch.cuda.synchronize()
    r2, _ = run_order_chain(apply, inp, order, record_events=False)
    r2 = tuple(t.detach().contiguous().cpu() for t in r2)
    torch.cuda.synchronize()

    names = ("dg", "dx", "dy", "dw") if order == 2 else ("o3_g", "o3_x", "o3_y", "o3_w", "o3_rx", "o3_ry", "o3_rw")
    repeat_diffs = {}
    for nm, a, b in zip(names, r1, r2):
        repeat_diffs[nm] = int((a.view(torch.uint8) != b.view(torch.uint8)).sum().item())

    out_info = {
        "status": "OK",
        "case": args.case,
        "dtype": args.dtype,
        "mode_label": args.mode_label,
        "raw_tensor_sha256": {nm: hashlib.sha256(t.numpy()).hexdigest() for nm, t in zip(names, r1)},
        "order": order,
        "fork_workers_active": fork_active,
        "repeat_uint8_diff_bytes": repeat_diffs,
        "repeat_total_diff_bytes": sum(repeat_diffs.values()),
    }

    if args.save_pt:
        torch.save(r1, args.save_pt)
        out_info["raw_tensor_path"] = str(Path(args.save_pt).resolve())
        out_info["artifact_sha256"] = sha256_file(args.save_pt)
    if args.compare_pt:
        ref = torch.load(args.compare_pt, map_location="cpu", weights_only=False)
        if len(ref) != len(r1):
            raise ValueError("FJ/Serial raw tensor count differs")
        cross_diffs = {}
        for nm, a, b in zip(names, r1, ref):
            cross_diffs[nm] = int((a.view(torch.uint8) != b.view(torch.uint8)).sum().item())
        out_info["vs_forkjoin_uint8_diff_bytes"] = cross_diffs
        out_info["vs_forkjoin_total_diff_bytes"] = sum(cross_diffs.values())
        out_info["compare_tensor_path"] = str(Path(args.compare_pt).resolve())
        out_info["compare_tensor_sha256"] = hashlib.sha256(Path(args.compare_pt).read_bytes()).hexdigest()

    print(f"{RESULT_MARKER}{json.dumps(out_info)}", flush=True)


def worker_nvml_o2_200(args):
    """Gate 3: 200-step unsynchronized o2 NVML residency & allocator audit."""
    import torch

    t0 = time.perf_counter()
    assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    pre_alloc = int(torch.cuda.memory_allocated(0))
    pre_res = int(torch.cuda.memory_reserved(0))
    assert pre_alloc == 0 and pre_res == 0

    is_serial = args.mode_label == "serial"
    assert_clean_env(allow_serial_override=is_serial)

    dtype = configure_runtime(args.dtype)
    device = torch.device("cuda:0")
    in1, in2, out, instructions = build_case_spec(args.case)
    gdata = build_or_load_graph(args.graph, args.graph_cache_dir)
    num_nodes = gdata["num_nodes"]
    src = gdata["src"].to(device=device)
    dst = gdata["dst"].to(device=device)
    num_edges = int(src.shape[0])

    apply, conv_obj, meta = build_runner(
        "te3nn_serial" if is_serial else "te3nn_auto",
        in1,
        in2,
        out,
        instructions,
        src,
        dst,
        num_nodes,
        dtype,
        device,
    )
    inp = make_inputs(num_nodes, num_edges, in1.dim, in2.dim, out.dim, meta["weight_numel"], dtype, device, order=2)

    read_nvml, close_nvml, nvml_scope_info = make_nvml_reader(0, args.exclusive_single_gpu)
    try:
        # 20 warmup steps of o2 (synced after warmup)
        for _ in range(args.warmup):
            x = inp["x"].detach().requires_grad_(True)
            y = inp["y"].detach().requires_grad_(True)
            w = inp["w"].detach().requires_grad_(True)
            g = inp["g"].detach().requires_grad_(True)
            o = apply(x, y, w)
            g1 = torch.autograd.grad(o, (x, y, w), grad_outputs=g, create_graph=True)
            g2 = torch.autograd.grad(g1, (g, x, y, w), grad_outputs=(inp["rx"], inp["ry"], inp["rw"]), create_graph=False)
            del o, g1, g2, x, y, w, g
        torch.cuda.synchronize()
        assert getattr(conv_obj, "last_impl", None) == "triton"

        from te3nn.kernels.backends.triton import eager as triton_eager

        fork_active = bool(triton_eager._FORK_WORKERS)
        if not is_serial:
            assert fork_active, "Fork-join worker must be active in default mode"
        else:
            assert not fork_active, "Fork-join worker must NOT be active in serial mode"

        torch.cuda.reset_peak_memory_stats(0)
        nvml_warmup = read_nvml()
        assert nvml_warmup is not None and nvml_warmup > 0, "NVML baseline must be positive"

        stop_evt = threading.Event()
        bg_samples = []

        def _poller():
            while not stop_evt.is_set():
                v = read_nvml()
                if v is not None:
                    bg_samples.append(v)
                stop_evt.wait(0.01)

        th = threading.Thread(target=_poller, daemon=True)
        th.start()

        step_nvml = {}
        step_nvml_bytes = {}
        step_torch_alloc = {}
        step_torch_res = {}
        t_loop0 = time.perf_counter()
        # 200 UNSYNCHRONIZED o2 steps (NO torch.cuda.synchronize() inside loop!)
        for step in range(1, args.steps + 1):
            x = inp["x"].detach().requires_grad_(True)
            y = inp["y"].detach().requires_grad_(True)
            w = inp["w"].detach().requires_grad_(True)
            g = inp["g"].detach().requires_grad_(True)
            o = apply(x, y, w)
            g1 = torch.autograd.grad(o, (x, y, w), grad_outputs=g, create_graph=True)
            g2 = torch.autograd.grad(g1, (g, x, y, w), grad_outputs=(inp["rx"], inp["ry"], inp["rw"]), create_graph=False)
            del o, g1, g2, x, y, w, g
            if step in (10, 50, 100, 150, 200):
                value = read_nvml()
                step_nvml_bytes[str(step)] = value
                step_nvml[str(step)] = bytes_to_mib(value)
                step_torch_alloc[str(step)] = round(torch.cuda.memory_allocated(0) / (1024.0**2), 2)
                step_torch_res[str(step)] = round(torch.cuda.memory_reserved(0) / (1024.0**2), 2)

        t_enq = time.perf_counter()
        nvml_before_sync = read_nvml()
        torch.cuda.synchronize()
        t_sync = time.perf_counter()
        stop_evt.set()
        th.join(timeout=5.0)
        nvml_after_sync = read_nvml()

        max_alloc = torch.cuda.max_memory_allocated(0) / (1024.0**2)
        max_res = torch.cuda.max_memory_reserved(0) / (1024.0**2)
        max_alloc_bytes = int(torch.cuda.max_memory_allocated(0))
        max_res_bytes = int(torch.cuda.max_memory_reserved(0))
        mstats = torch.cuda.memory_stats(0)

        all_nvml = [
            v
            for v in [nvml_warmup, nvml_before_sync, nvml_after_sync, *bg_samples, *step_nvml_bytes.values()]
            if v is not None
        ]
        nvml_peak = max(all_nvml)
        drift_200_minus_50_bytes = step_nvml_bytes["200"] - step_nvml_bytes["50"]
        drift_after_sync_minus_warmup_bytes = nvml_after_sync - nvml_warmup
        drift_peak_minus_50_bytes = nvml_peak - step_nvml_bytes["50"]
    finally:
        close_nvml()

    res = {
        "status": "OK",
        "case": args.case,
        "graph": args.graph,
        "dtype": args.dtype,
        "mode_label": args.mode_label,
        "fork_workers_active": fork_active,
        "pre_cell_mem_allocated": pre_alloc,
        "pre_cell_mem_reserved": pre_res,
        "nvml_after_warmup_mib": bytes_to_mib(nvml_warmup),
        "nvml_after_warmup_bytes": nvml_warmup,
        "nvml_steps_mib": step_nvml,
        "nvml_steps_bytes": step_nvml_bytes,
        "nvml_before_sync_mib": bytes_to_mib(nvml_before_sync),
        "nvml_before_sync_bytes": nvml_before_sync,
        "nvml_after_sync_mib": bytes_to_mib(nvml_after_sync),
        "nvml_after_sync_bytes": nvml_after_sync,
        "nvml_peak_mib": bytes_to_mib(nvml_peak),
        "nvml_peak_bytes": nvml_peak,
        "nvml_bg_sample_count": len(bg_samples),
        "nvml_bg_sample_bytes": bg_samples,
        **nvml_scope_info(),
        "nvml_drift_200_minus_50_bytes": drift_200_minus_50_bytes,
        "nvml_drift_peak_minus_50_bytes": drift_peak_minus_50_bytes,
        "nvml_drift_sync_minus_warmup_bytes": drift_after_sync_minus_warmup_bytes,
        "nvml_drift_200_minus_50_mib": drift_200_minus_50_bytes / (1024.0**2),
        "nvml_drift_peak_minus_50_mib": drift_peak_minus_50_bytes / (1024.0**2),
        "nvml_drift_sync_minus_warmup_mib": drift_after_sync_minus_warmup_bytes / (1024.0**2),
        "torch_max_memory_allocated_mib": round(max_alloc, 4),
        "torch_max_memory_reserved_mib": round(max_res, 4),
        "torch_max_memory_allocated_bytes": max_alloc_bytes,
        "torch_max_memory_reserved_bytes": max_res_bytes,
        "torch_step_alloc_mib": step_torch_alloc,
        "torch_step_reserved_mib": step_torch_res,
        "torch_num_alloc_retries": int(mstats.get("num_alloc_retries", 0)),
        "torch_num_ooms": int(mstats.get("num_ooms", 0)),
        "enqueue_ms": round((t_enq - t_loop0) * 1e3, 2),
        "total_200_steps_ms": round((t_sync - t_loop0) * 1e3, 2),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    print(f"{RESULT_MARKER}{json.dumps(res)}", flush=True)


def worker_nvml_o3_200(args):
    """Measure unsynchronized third-adjoint residency after warmup."""
    import torch

    torch.cuda.set_device(0)
    assert args.steps == 200, f"G3 requires exactly 200 steps, got {args.steps}"
    assert int(torch.cuda.memory_allocated(0)) == 0
    assert int(torch.cuda.memory_reserved(0)) == 0
    serial = args.mode_label == "serial"
    assert_clean_env(allow_serial_override=serial)
    dtype = configure_runtime(args.dtype)
    device = torch.device("cuda:0")
    in1, in2, out, instructions = build_case_spec(args.case)
    graph_name = resolve_benchmark_graph(args.case, args.graph)
    gdata = build_or_load_graph(graph_name, args.graph_cache_dir)
    src, dst = gdata["src"].to(device), gdata["dst"].to(device)
    nodes = gdata["num_nodes"]
    apply, conv, _ = build_runner(
        "te3nn_serial" if serial else "te3nn_auto", in1, in2, out, instructions, src, dst, nodes, dtype, device
    )
    inp = make_inputs(nodes, src.numel(), in1.dim, in2.dim, out.dim, conv.weight_numel, dtype, device, order=3)
    for _ in range(args.warmup):
        values, _ = run_order_chain(apply, inp, 3)
        del values
    torch.cuda.synchronize(device)
    read_nvml, close_nvml, nvml_scope_info = make_nvml_reader(0, exclusive_device=args.exclusive_single_gpu)
    try:
        from te3nn.kernels.backends.triton import eager as triton_eager

        fork_active = bool(triton_eager._FORK_WORKERS)
        if not serial:
            assert fork_active, "Expected the o3 fork-join worker stream to be active"
        else:
            assert not fork_active, "Serial mode must not initialize the fork-join worker stream"
        if nvml_scope_info()["exclusive_device_probe"].get("probe_bytes"):
            values, _ = run_order_chain(apply, inp, 3)
            del values
            torch.cuda.synchronize(device)
        baseline = read_nvml()
        samples = []
        for _ in range(args.steps):
            values, _ = run_order_chain(apply, inp, 3)
            del values
            samples.append(read_nvml())
        torch.cuda.synchronize()
        after_sync = read_nvml()
    finally:
        close_nvml()
    valid = [value for value in samples if value is not None]
    complete = len(valid) == 200 and bool(baseline and after_sync)
    peak_bytes = max(valid + [v for v in (baseline, after_sync) if v is not None], default=None)
    drift_peak_bytes = peak_bytes - baseline if complete else None
    drift_after_sync_bytes = after_sync - baseline if complete else None
    result = {
        "status": "OK" if complete else "HOLD",
        "case": args.case,
        "dtype": args.dtype,
        "steps": args.steps,
        "mode_label": args.mode_label,
        "pre_cell_mem_allocated": 0,
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "nvml_baseline_bytes": baseline,
        "nvml_peak_bytes": peak_bytes,
        "nvml_drift_peak_bytes": drift_peak_bytes,
        "nvml_after_sync_bytes": after_sync,
        "nvml_samples_bytes": samples,
        "nvml_baseline_mib": bytes_to_mib(baseline),
        "nvml_peak_mib": bytes_to_mib(peak_bytes),
        "nvml_drift_peak_mib": bytes_to_mib(drift_peak_bytes),
        "nvml_after_sync_mib": bytes_to_mib(after_sync),
        "nvml_samples_mib": [bytes_to_mib(value) for value in samples],
        "valid_nvml_samples": len(valid),
        "all_200_samples_valid": len(samples) == 200 and all(value is not None and value > 0 for value in samples),
        "nvml_drift_after_sync_bytes": drift_after_sync_bytes,
        "nvml_drift_after_sync_mib": bytes_to_mib(drift_after_sync_bytes),
        **nvml_scope_info(),
        "fork_workers_active": fork_active,
    }
    print(f"{RESULT_MARKER}{json.dumps(result)}", flush=True)


def worker_accuracy_o2(args):
    """Gate 4A: Strict IEEE accuracy vs FP64 codegen on o2 (all 4 outputs dg, dx, dy, dw), plus FP32 codegen baseline."""
    import torch

    assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    assert int(torch.cuda.memory_allocated(0)) == 0
    if args.backend == "te3nn_auto":
        assert_clean_env(allow_serial_override=False)

    device = torch.device("cuda:0")
    in1, in2, out, instructions = build_case_spec(args.case)
    gdata = build_or_load_graph("acc-32", args.graph_cache_dir)
    num_nodes = gdata["num_nodes"]
    src = gdata["src"].to(device=device)
    dst = gdata["dst"].to(device=device)
    num_edges = int(src.shape[0])

    # 1. FP64 codegen reference
    configure_runtime("float64")
    ref_apply, _, ref_meta = build_runner(
        "te3nn_codegen", in1, in2, out, instructions, src, dst, num_nodes, torch.float64, device
    )
    ref_inp = make_inputs(
        num_nodes,
        num_edges,
        in1.dim,
        in2.dim,
        out.dim,
        ref_meta["weight_numel"],
        torch.float64,
        device,
        order=2,
        fp64_source=True,
    )
    ref_o2, _ = run_order_chain(ref_apply, ref_inp, 2, record_events=False)
    ref_o2 = tuple(t.detach().cpu().double() for t in ref_o2)
    del ref_apply, ref_inp
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Candidate backend
    dtype = configure_runtime(args.dtype)
    cand_apply, conv_obj, cand_meta = build_runner(
        args.backend, in1, in2, out, instructions, src, dst, num_nodes, dtype, device
    )
    cand_inp = make_inputs(
        num_nodes, num_edges, in1.dim, in2.dim, out.dim, cand_meta["weight_numel"], dtype, device, order=2, fp64_source=True
    )
    for _ in range(3):
        ww, _ = run_order_chain(cand_apply, cand_inp, 2, record_events=False)
        del ww
    torch.cuda.synchronize()
    cand_o2, _ = run_order_chain(cand_apply, cand_inp, 2, record_events=False)
    cand_o2 = tuple(t.detach().cpu().double() for t in cand_o2)

    if args.backend == "te3nn_auto":
        assert getattr(conv_obj, "last_impl", None) == "triton"
        from te3nn.kernels.backends.triton import eager as triton_eager

        fork_active = bool(triton_eager._FORK_WORKERS)
    else:
        fork_active = None

    names = ("dg", "dx", "dy", "dw")
    atol = 1e-5 if args.dtype == "float32" else 1e-10
    rtol = 1.3e-6 if args.dtype == "float32" else 1e-9
    per_output = {}
    tot_max_abs = 0.0
    tot_diff_sq = 0.0
    tot_ref_sq = 0.0
    tot_elems = 0
    tot_fail = 0
    all_finite = True

    for nm, ca, rf in zip(names, cand_o2, ref_o2):
        fin = bool(torch.isfinite(ca).all().item() and torch.isfinite(rf).all().item())
        all_finite = all_finite and fin
        diff = (ca - rf).abs()
        tol = atol + rtol * rf.abs()
        nonfinite = int((~torch.isfinite(diff)).sum())
        if nonfinite:
            per_output[nm] = {
                "tensor": nm,
                "nonfinite_count": nonfinite,
                "max_abs": None,
                "rel_l2": None,
                "rmse": None,
                "max_tol_ratio": None,
            }
            all_finite = False
            tot_fail += nonfinite
            tot_elems += diff.numel()
            continue
        m_abs = float(diff.max().item()) if diff.numel() else 0.0
        d_sq = float((diff * diff).sum().item())
        r_sq = float((rf * rf).sum().item())
        n_el = int(diff.numel())
        n_fail = int((diff > tol).sum().item())
        max_tr = float((diff / tol).max().item()) if diff.numel() else 0.0
        per_output[nm] = {
            "max_abs": m_abs,
            "rel_l2": math.sqrt(d_sq / r_sq) if r_sq > 0 else 0.0,
            "rmse": math.sqrt(d_sq / n_el) if n_el else 0.0,
            "max_tol_ratio": max_tr,
            "failed_elements": n_fail,
            "total_elements": n_el,
        }
        tot_max_abs = max(tot_max_abs, m_abs)
        tot_diff_sq += d_sq
        tot_ref_sq += r_sq
        tot_elems += n_el
        tot_fail += n_fail

    res = {
        "status": "OK",
        "case": args.case,
        "dtype": args.dtype,
        "backend": args.backend,
        "accuracy_status": "PASS" if all_finite and not tot_fail else "FAIL",
        "fork_workers_active": fork_active,
        "all_finite": all_finite,
        "overall_max_abs": tot_max_abs if all_finite else None,
        "overall_rel_l2": math.sqrt(tot_diff_sq / tot_ref_sq) if tot_ref_sq > 0 else 0.0,
        "overall_rmse": math.sqrt(tot_diff_sq / tot_elems) if tot_elems else 0.0,
        "overall_failed_elements": tot_fail,
        "overall_total_elements": tot_elems,
        "per_output": per_output,
    }
    if res["accuracy_status"] == "FAIL":
        res["status"] = "FAIL"
    print(f"{RESULT_MARKER}{json.dumps(res)}", flush=True)


def worker_cubin_audit(args):
    """Gate 4B (and Gate 5 SOC l3): Live RTX 5090 cubin resource & PTX atomic inspection."""
    import torch

    assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    pre_cell_mem_allocated = int(torch.cuda.memory_allocated(0))
    assert pre_cell_mem_allocated == 0
    assert_clean_env(allow_serial_override=False)

    dtype = configure_runtime(args.dtype)
    device = torch.device("cuda:0")
    in1, in2, out, instructions = build_case_spec(args.case)
    graph_name = resolve_benchmark_graph(args.case, args.graph)
    gdata = build_or_load_graph(graph_name, args.graph_cache_dir)
    num_nodes = gdata["num_nodes"]
    src = gdata["src"].to(device=device)
    dst = gdata["dst"].to(device=device)
    num_edges = int(src.shape[0])

    apply, conv_obj, meta = build_runner("te3nn_auto", in1, in2, out, instructions, src, dst, num_nodes, dtype, device)
    inp = make_inputs(num_nodes, num_edges, in1.dim, in2.dim, out.dim, meta["weight_numel"], dtype, device, order=args.order)
    with launched_triton_kernels() as launched:
        for _ in range(2):
            outs, _ = run_order_chain(apply, inp, args.order, record_events=False)
            del outs
    torch.cuda.synchronize()
    assert getattr(conv_obj, "last_impl", None) == "triton"
    kernels = inspect_compiled_triton_kernels(objects=launched.values())

    a3_kernels = [k for k in kernels if k["name"].startswith("sform_a3_")]
    a6_kernels = [k for k in kernels if k["name"].startswith("sform_a6_")]
    bcd2_kernels = [k for k in kernels if k["name"].startswith("sform_bcd2_")]
    bcd3_kernels = [k for k in kernels if k["name"].startswith("sform_bcd3_")]

    def _zero_spills(k):
        c = k["cubin"]
        return (
            (k["n_spills"] == 0)
            and (c["local_bytes"] == 0)
            and (c["stack_bytes"] == 0)
            and (c["sass_stl_count"] == 0)
            and (c["sass_ldl_count"] == 0)
        )

    def _zero_smem(k):
        return (k["metadata_shared_bytes"] == 0) and (k["cubin"]["shared_bytes"] == 0)

    all_zero_spills = bool(kernels) and all(_zero_spills(k) for k in kernels)
    all_ptx_available = bool(kernels) and all(k.get("ptx_available") is True for k in kernels)
    all_zero_atomics = all_ptx_available and all(k.get("ptx_atomic_count") == 0 for k in kernels)
    if args.order >= 3 and args.case in LUNA_CASES:
        a6_present = len(a6_kernels) > 0
        bcd3_present = len(bcd3_kernels) > 0
        a6_zero_smem = a6_present and all(_zero_smem(k) for k in a6_kernels)
        bcd3_zero_smem = (
            bcd3_present
            and all(_zero_smem(k) for k in bcd3_kernels)
            and all(k.get("ptx_available") is True and k.get("ptx_bar_sync_count") == 0 for k in bcd3_kernels)
        )
    else:
        a6_present = len(a6_kernels) > 0
        bcd3_present = len(bcd3_kernels) > 0
        a6_zero_smem = (not a6_kernels) or all(_zero_smem(k) for k in a6_kernels)
        bcd3_zero_smem = (not bcd3_kernels) or all(_zero_smem(k) for k in bcd3_kernels)

    res = {
        "status": "OK",
        "case": args.case,
        "dtype": args.dtype,
        "order": args.order,
        "graph": args.graph,
        "resolved_graph": graph_name,
        "pre_cell_mem_allocated": pre_cell_mem_allocated,
        "num_kernels": len(kernels),
        "launched_kernels": [{"name": name, "compiled_hash": compiled_hash} for name, compiled_hash in sorted(launched)],
        "num_a3_kernels": len(a3_kernels),
        "num_a6_kernels": len(a6_kernels),
        "num_bcd2_kernels": len(bcd2_kernels),
        "num_bcd3_kernels": len(bcd3_kernels),
        "a6_present": a6_present,
        "bcd3_present": bcd3_present,
        "all_ptx_available": all_ptx_available,
        "all_zero_spills": all_zero_spills,
        "all_zero_shared_memory": bool(kernels) and all(_zero_smem(k) for k in kernels),
        "all_zero_ptx_atomics": all_zero_atomics,
        "all_ptx_sass_atomics": bool(kernels)
        and all(k.get("ptx_atomic_count") == 0 and k["cubin"].get("sass_atomic_count") == 0 for k in kernels),
        "all_zero_bar_sync": bool(kernels)
        and all(k.get("ptx_bar_sync_count") == 0 and k["cubin"].get("sass_bar_sync_count") == 0 for k in kernels),
        "all_kernel_artifacts_hashed": bool(kernels)
        and all(k.get("ptx_sha256") and k["cubin"].get("cubin_sha256") and k["cubin"].get("sass_sha256") for k in kernels),
        "a6_zero_smem": a6_zero_smem,
        "bcd3_zero_smem": bcd3_zero_smem,
        "max_regs": max((k["cubin"]["reg"] or k["n_regs"] or 0) for k in kernels) if kernels else 0,
        "kernels": kernels,
    }
    from run_4way_conv import validate_live_cubin_report

    res["audit"] = validate_live_cubin_report(res)
    res["status"] = "OK" if res["audit"]["status"] == "PASS" else res["audit"]["status"]
    print(f"{RESULT_MARKER}{json.dumps(res)}", flush=True)


def worker_soc_folded_parity(args):
    """Gate 5: SOC folded parity check (orders 0..max_order)."""
    import torch

    assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    assert int(torch.cuda.memory_allocated(0)) == 0
    assert_clean_env(allow_serial_override=False)

    device = torch.device("cuda:0")
    in1, in2, out, instructions = build_case_spec(args.case)
    gdata = build_or_load_graph("acc-32", args.graph_cache_dir)
    num_nodes = gdata["num_nodes"]
    src = gdata["src"].to(device=device)
    dst = gdata["dst"].to(device=device)
    num_edges = int(src.shape[0])

    # FP64 folded reference
    configure_runtime("float64")
    ref_apply, _, ref_meta = build_runner(
        "te3nn_folded", in1, in2, out, instructions, src, dst, num_nodes, torch.float64, device
    )
    ref_inp = make_inputs(
        num_nodes,
        num_edges,
        in1.dim,
        in2.dim,
        out.dim,
        ref_meta["weight_numel"],
        torch.float64,
        device,
        order=args.order,
        fp64_source=True,
    )
    ref_outs = {}
    for o in range(args.order + 1):
        outs, _ = run_order_chain(ref_apply, ref_inp, o, record_events=False)
        ref_outs[o] = tuple(t.detach().cpu().double() for t in outs)
    del ref_apply, ref_inp
    gc.collect()
    torch.cuda.empty_cache()

    dtype = configure_runtime(args.dtype)
    cand_apply, conv_obj, cand_meta = build_runner(
        "te3nn_auto", in1, in2, out, instructions, src, dst, num_nodes, dtype, device
    )
    cand_inp = make_inputs(
        num_nodes,
        num_edges,
        in1.dim,
        in2.dim,
        out.dim,
        cand_meta["weight_numel"],
        dtype,
        device,
        order=args.order,
        fp64_source=True,
    )

    orders_report = {}
    for o in range(args.order + 1):
        outs, _ = run_order_chain(cand_apply, cand_inp, o, record_events=False)
        if o == 0:
            assert getattr(conv_obj, "last_impl", None) == "triton"
        ca_list = tuple(t.detach().cpu().double() for t in outs)
        rf_list = ref_outs[o]
        m_abs, d_sq, r_sq = 0.0, 0.0, 0.0
        failures = {}
        for idx, (ca, rf) in enumerate(zip(ca_list, rf_list)):
            diff = (ca - rf).abs()
            if not torch.isfinite(diff).all():
                failures[f"o{o}_{idx}"] = int((~torch.isfinite(diff)).sum())
                continue
            m_abs = max(m_abs, float(diff.max().item()) if diff.numel() else 0.0)
            d_sq += float((diff * diff).sum().item())
            r_sq += float((rf * rf).sum().item())
        orders_report[f"o{o}"] = {
            "failed_tensors": failures,
            "nonfinite_count": sum(failures.values()),
            "max_abs": None if failures else m_abs,
            "rel_l2": math.sqrt(d_sq / r_sq) if r_sq > 0 else 0.0,
        }

    print(
        RESULT_MARKER
        + json.dumps(
            {
                "status": "FAIL" if any(r["failed_tensors"] for r in orders_report.values()) else "OK",
                "case": args.case,
                "dtype": args.dtype,
                "orders": orders_report,
            }
        ),
        flush=True,
    )


def worker_w3_dual(args):
    """Gate 5: Wave 3 decoupled Non-SOC W3_dual (omat-768 U16 lam2 FP32 o0, o1) benchmark + folded parity."""
    import torch
    from te3nn import o3
    from te3nn.kernels import Graph

    assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    pre_alloc = int(torch.cuda.memory_allocated(0))
    pre_res = int(torch.cuda.memory_reserved(0))
    assert pre_alloc == 0 and pre_res == 0
    assert_clean_env(allow_serial_override=False)

    dtype = configure_runtime("float32")
    device = torch.device("cuda:0")
    in1, in2, out, instructions = build_case_spec("W3_dual")

    def expand_edge(irreps_in2, lat, spin):
        return torch.cat(
            [
                (lat[:, ir.l**2 : (ir.l + 1) ** 2, None] * spin[:, None, ir.lam**2 : (ir.lam + 1) ** 2]).flatten(1)
                for _, ir in irreps_in2
            ],
            dim=1,
        )

    # Part 1: Folded parity on acc-32 (o0, o1)
    g_acc = build_or_load_graph("acc-32", args.graph_cache_dir)
    n_a, src_a, dst_a = g_acc["num_nodes"], g_acc["src"].to(device), g_acc["dst"].to(device)
    e_a = int(src_a.shape[0])
    conv_tr = o3.TensorProductConv(
        in1, in2, out, instructions, shared_weights=False, internal_weights=False, backend="auto"
    ).to(device=device, dtype=dtype)
    conv_fl = o3.TensorProductConv(
        in1, in2, out, instructions, shared_weights=False, internal_weights=False, backend="folded"
    ).to(device=device, dtype=dtype)
    gr_a = Graph(src_a, dst_a, n_a)
    gen_a = torch.Generator(device=device).manual_seed(20261127)
    xa = torch.randn(n_a, in1.dim, generator=gen_a, device=device, dtype=dtype) / 4.0
    la = torch.randn(e_a, 9, generator=gen_a, device=device, dtype=dtype) / 4.0
    sa = torch.randn(e_a, 9, generator=gen_a, device=device, dtype=dtype) / 4.0
    wa = torch.randn(e_a, conv_tr.weight_numel, generator=gen_a, device=device, dtype=dtype) / 4.0
    ga = torch.randn(n_a, out.dim, generator=gen_a, device=device, dtype=dtype) / 4.0

    # Triton o0 + o1
    x1, l1, s1, w1 = (t.detach().clone().requires_grad_(True) for t in (xa, la, sa, wa))
    o_tr = conv_tr(x1, (l1, s1), w1, graph=gr_a)
    g_tr = torch.autograd.grad(o_tr, (x1, l1, s1, w1), grad_outputs=ga)
    assert conv_tr.last_impl == "triton", f"Expected triton, got {conv_tr.last_impl}"
    assert conv_tr.nosoc_variant == "factorized", f"Expected factorized, got {conv_tr.nosoc_variant}"

    # Folded o0 + o1
    x2, l2, s2, w2 = (t.detach().clone().requires_grad_(True) for t in (xa, la, sa, wa))
    o_fl = conv_fl(x2, expand_edge(in2, l2, s2), w2, graph=gr_a)
    g_fl = torch.autograd.grad(o_fl, (x2, l2, s2, w2), grad_outputs=ga)

    def _err(a, b):
        diff = (a.double() - b.double()).abs()
        return {
            "nonfinite_count": int((~torch.isfinite(diff)).sum()),
            "max_abs": float(diff.max()) if torch.isfinite(diff).all() else None,
            "rel_l2": float(diff.norm() / max(b.double().norm(), 1e-30)) if torch.isfinite(diff).all() else None,
        }

    parity = {
        "o0": _err(o_tr, o_fl),
        "o1_dx": _err(g_tr[0], g_fl[0]),
        "o1_dlat": _err(g_tr[1], g_fl[1]),
        "o1_dspin": _err(g_tr[2], g_fl[2]),
        "o1_dw": _err(g_tr[3], g_fl[3]),
    }
    del conv_fl, gr_a, xa, la, sa, wa, ga, x1, l1, s1, w1, x2, l2, s2, w2, o_tr, o_fl, g_tr, g_fl
    gc.collect()
    torch.cuda.empty_cache()

    # Part 2: Benchmark on omat-768 (o0, o1)
    g_bm = build_or_load_graph("omat-768", args.graph_cache_dir)
    n_b, src_b, dst_b = g_bm["num_nodes"], g_bm["src"].to(device), g_bm["dst"].to(device)
    e_b = int(src_b.shape[0])
    gr_b = Graph(src_b, dst_b, n_b)
    _ = gr_b.dst_rowptr, gr_b.dst_perm, gr_b.src_rowptr, gr_b.src_perm
    gen_b = torch.Generator(device=device).manual_seed(20261127)
    xb = (torch.randn(n_b, in1.dim, generator=gen_b, device=device, dtype=dtype) / 4.0).contiguous()
    lb = (torch.randn(e_b, 9, generator=gen_b, device=device, dtype=dtype) / 4.0).contiguous()
    sb = (torch.randn(e_b, 9, generator=gen_b, device=device, dtype=dtype) / 4.0).contiguous()
    wb = (torch.randn(e_b, conv_tr.weight_numel, generator=gen_b, device=device, dtype=dtype) / 4.0).contiguous()
    gb = (torch.randn(n_b, out.dim, generator=gen_b, device=device, dtype=dtype) / 4.0).contiguous()

    bench = {}
    for order in (0, 1):

        def _step(record=False):
            if order == 0:
                if record:
                    es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    es.record()
                    with torch.no_grad():
                        o = conv_tr(xb, (lb, sb), wb, graph=gr_b)
                    ee.record()
                    torch.cuda.synchronize()
                    return (o,), float(es.elapsed_time(ee))
                with torch.no_grad():
                    return (conv_tr(xb, (lb, sb), wb, graph=gr_b),), 0.0
            xx = xb.detach().requires_grad_(True)
            ll = lb.detach().requires_grad_(True)
            ss = sb.detach().requires_grad_(True)
            ww = wb.detach().requires_grad_(True)
            o = conv_tr(xx, (ll, ss), ww, graph=gr_b)
            if record:
                es, ee = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                es.record()
                gr = torch.autograd.grad(o, (xx, ll, ss, ww), grad_outputs=gb)
                ee.record()
                torch.cuda.synchronize()
                return gr, float(es.elapsed_time(ee))
            return torch.autograd.grad(o, (xx, ll, ss, ww), grad_outputs=gb), 0.0

        for _ in range(5):
            r, _ = _step(False)
            del r
        torch.cuda.synchronize()
        ra, _ = _step(False)
        ra = tuple(t.detach().contiguous().clone() for t in ra)
        rb, _ = _step(False)
        rb = tuple(t.detach().contiguous().clone() for t in rb)
        diff_b = sum(int((a.view(torch.uint8) != b.view(torch.uint8)).sum().item()) for a, b in zip(ra, rb))
        del ra, rb

        torch.cuda.reset_peak_memory_stats(0)
        om, _ = _step(False)
        torch.cuda.synchronize()
        pk_alloc = torch.cuda.max_memory_allocated(0) / (1024.0**2)
        del om

        vals = []
        for _ in range(15):
            torch.cuda.synchronize()
            ro, ms = _step(True)
            vals.append(ms)
            del ro
        bench[f"o{order}"] = {
            "stage_gpu_ms": stats_summary(vals),
            "peak_alloc_mib": round(pk_alloc, 2),
            "repeat_uint8_diff_bytes": diff_b,
        }

    res = {
        "status": "OK",
        "case": "W3_dual",
        "graph": "omat-768",
        "dtype": "float32",
        "last_impl": conv_tr.last_impl,
        "nosoc_variant": conv_tr.nosoc_variant,
        "parity_vs_folded": parity,
        "bench": bench,
    }
    if any(r["nonfinite_count"] for r in parity.values()):
        res.update(status="FAIL", accuracy_status="FAIL")
    print(f"{RESULT_MARKER}{json.dumps(res)}", flush=True)


# ======================== ORCHESTRATOR ========================


def run_subproc(cmd: list[str], env: dict, timeout_s: int) -> dict:
    from audit_utils import benchmark_env

    env = benchmark_env(env)
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        for line in reversed((proc.stdout or "").splitlines()):
            if line.startswith(RESULT_MARKER):
                return json.loads(line[len(RESULT_MARKER) :])
        return {
            "status": "ERROR",
            "returncode": proc.returncode,
            "stderr_tail": "\n".join(((proc.stderr or "") + "\n" + (proc.stdout or "")).splitlines()[-30:]),
        }
    except subprocess.TimeoutExpired as exc:
        return {"status": "TIMEOUT", "timeout_s": timeout_s, "stderr_tail": str(exc)}


def run_subproc_multi(cmd: list[str], env: dict, timeout_s: int) -> list[dict]:
    from audit_utils import benchmark_env

    env = benchmark_env(env)
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        found = []
        for line in (proc.stdout or "").splitlines():
            if line.startswith(RESULT_MARKER):
                found.append(json.loads(line[len(RESULT_MARKER) :]))
        if found:
            return found
        return [
            {
                "status": "ERROR",
                "returncode": proc.returncode,
                "stderr_tail": "\n".join(((proc.stderr or "") + "\n" + (proc.stdout or "")).splitlines()[-30:]),
            }
        ]
    except subprocess.TimeoutExpired as exc:
        return [{"status": "TIMEOUT", "timeout_s": timeout_s, "stderr_tail": str(exc)}]


def orchestrate_wave4c(args):
    """Run each benchmark cell in a fresh process and persist a structured report."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = str(out_dir / "graphs")
    report_path = out_dir / "w4c_bench_results.json"
    script = str(Path(__file__).resolve())
    clean_env = {key: value for key, value in os.environ.items() if not key.startswith("TE3NN_")}
    cases = [(case, "float32", order) for case in LUNA_CASES for order in range(3)]
    cases += [(case, "float32", 3) for case in ("C1", "C2", "C4", "C6")]
    cases += [(case, "float64", order) for case in ("C2", "C4") for order in range(4)]
    backends = ("te3nn_auto", "luna", "oeq_det")
    data = {
        "schema": "wave4c-bench-v1",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "requested_gpu": os.environ.get("GPU_TYPE", "auto"),
        "cells": {},
        "o3_fork_join_serial_byte_checks": {},
        "o3_nvml_200_step": {},
        "live_cubin_audit": {},
    }

    def save():
        temp = report_path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2))
        temp.replace(report_path)

    py = sys.executable
    for case, dtype, order in cases:
        graph = LUNA_CASES[case]["graph"]
        key = f"{case}|{dtype}|o{order}"
        data["cells"][key] = {}
        for backend in backends:
            env = clean_env.copy()
            cmd = [
                py,
                script,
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
                cache_dir,
            ]
            result = run_subproc(cmd, env, args.cell_timeout)
            data["cells"][key][backend] = result
            save()
            print(
                f"[CELL] {key} {backend} {result.get('status')} median={result.get('stage_gpu_ms', {}).get('median')}",
                flush=True,
            )

    parity_cases = ("C1", "C2", "C4", "C6")
    for case in parity_cases:
        ref_path = out_dir / f"{case}_o3_forkjoin.pt"
        for mode in ("forkjoin", "serial"):
            env = clean_env.copy()
            if mode == "serial":
                env["TE3NN_TRITON_BACKWARD_STREAMS"] = "0"
            cmd = [
                py,
                script,
                "--worker",
                "o2_parity",
                "--case",
                case,
                "--dtype",
                "float32",
                "--mode-label",
                mode,
                "--order",
                "3",
                "--graph",
                LUNA_CASES[case]["graph"],
                "--graph-cache-dir",
                cache_dir,
            ]
            if mode == "forkjoin":
                cmd += ["--save-pt", str(ref_path)]
            else:
                cmd += ["--compare-pt", str(ref_path)]
            result = run_subproc(cmd, env, args.cell_timeout)
            data["o3_fork_join_serial_byte_checks"][f"{case}|{mode}"] = result
            save()
        fork_result = data["o3_fork_join_serial_byte_checks"][f"{case}|forkjoin"]
        serial_result = data["o3_fork_join_serial_byte_checks"][f"{case}|serial"]
        data["o3_fork_join_serial_byte_checks"][f"{case}|comparison"] = {
            "status": "OK",
            "zero_differing_uint8_bytes": (
                fork_result.get("status") == "OK"
                and serial_result.get("status") == "OK"
                and fork_result.get("repeat_total_diff_bytes") == 0
                and serial_result.get("repeat_total_diff_bytes") == 0
                and serial_result.get("vs_forkjoin_total_diff_bytes") == 0
            ),
            "forkjoin_repeat_diff_bytes": fork_result.get("repeat_total_diff_bytes"),
            "serial_repeat_diff_bytes": serial_result.get("repeat_total_diff_bytes"),
            "serial_vs_forkjoin_diff_bytes": serial_result.get("vs_forkjoin_total_diff_bytes"),
        }
        if not data["o3_fork_join_serial_byte_checks"][f"{case}|comparison"]["zero_differing_uint8_bytes"]:
            data["o3_fork_join_serial_byte_checks"][f"{case}|comparison"]["status"] = "FAIL"
        save()

        env = clean_env.copy()
        cmd = [
            py,
            script,
            "--worker",
            "nvml_o3_200",
            "--case",
            case,
            "--graph",
            LUNA_CASES[case]["graph"],
            "--dtype",
            "float32",
            "--mode-label",
            "forkjoin",
            "--steps",
            "200",
            "--warmup",
            str(args.warmup),
            "--graph-cache-dir",
            cache_dir,
        ]
        data["o3_nvml_200_step"][case] = run_subproc(cmd, env, args.o3_timeout)
        nvml = data["o3_nvml_200_step"][case]
        from run_4way_conv import validate_nvml_o3_report

        nvml["zero_mib_drift"] = validate_nvml_o3_report(nvml)["status"] == "PASS"
        save()

        cmd = [
            py,
            script,
            "--worker",
            "cubin_audit",
            "--case",
            case,
            "--dtype",
            "float32",
            "--order",
            "3",
            "--graph-cache-dir",
            cache_dir,
        ]
        data["live_cubin_audit"][f"{case}|float32|o3"] = run_subproc(cmd, clean_env.copy(), args.cell_timeout)
        cubin = data["live_cubin_audit"][f"{case}|float32|o3"]
        from run_4way_conv import validate_live_cubin_report

        cubin["audit"] = validate_live_cubin_report(cubin)
        cubin["resource_checks_pass"] = cubin["audit"]["status"] == "PASS"
        save()

    save()
    print(f"[DONE] {report_path}", flush=True)


def orchestrate(args):
    import torch

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = args.suite
    out_json = out_dir / (f"audit_{suite}.json" if suite != "all" else "gates2_to_5.json")
    graph_cache = str(Path(os.environ.get("TRITON_CACHE_DIR", "/tmp")) / "graphs")
    script_path = str(Path(__file__).resolve())
    py = sys.executable

    assert_clean_env(allow_serial_override=False)
    for gname in ("omat-768", "omat-448", "spingnn-3408", "acc-32", "tiny-8"):
        build_or_load_graph(gname, graph_cache)

    prop = torch.cuda.get_device_properties(0)
    data = {
        "schema": "wave4b-blind-gpu-audit-v1",
        "suite": suite,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "gpu": {
            "name": prop.name,
            "cc": f"{prop.major}.{prop.minor}",
            "total_mem_mib": round(prop.total_memory / (1024.0**2), 1),
        },
        "prewarm_luna": {},
        "gate2_benchmarks": {},
        "gate2_o2_parity": {},
        "gate3_nvml_200": {},
        "gate4_accuracy": {},
        "gate4_cubin": {},
        "gate5_soc_nosoc": {},
    }

    def save():
        tmp = out_json.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(out_json)

    t0 = time.perf_counter()

    if suite in ("all", "gate2"):
        # ------------------------------------------------------------
        # Phase A: Prewarm Live Luna 0.2.0 in parallel (10 configs)
        # ------------------------------------------------------------
        luna_jobs = [
            ("C1", "float32", 3),
            ("C2", "float32", 3),
            ("C3", "float32", 2),
            ("C4", "float32", 3),
            ("C5", "float32", 2),
            ("C6", "float32", 3),
            ("C7", "float32", 2),
            ("C8", "float32", 2),
            ("C2", "float64", 2),
            ("C4", "float64", 2),
        ]
        print(f"=== PHASE A: PREWARM LIVE LUNA 0.2.0 ({len(luna_jobs)} configs, 5 workers x MAX_JOBS=3) ===", flush=True)

        def _prewarm(job):
            case, dtype, max_o = job
            env = os.environ.copy()
            env["MAX_JOBS"] = "3"
            env["TORCH_CUDA_ARCH_LIST"] = _detect_cuda_arch()
            cmd = [
                py,
                script_path,
                "--worker",
                "prewarm_luna",
                "--case",
                case,
                "--dtype",
                dtype,
                "--order",
                str(max_o),
                "--graph-cache-dir",
                graph_cache,
            ]
            res = run_subproc(cmd, env, timeout_s=900)
            key = f"{case}|{dtype}|o0..o{max_o}"
            print(
                f"[LUNA-PREWARM] {key:22s} {res.get('status'):8s} jit={res.get('cold_jit_s')}s T+{time.perf_counter()-t0:.0f}s",  # noqa: E501
                flush=True,
            )
            return key, res

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            for key, res in pool.map(_prewarm, luna_jobs):
                data["prewarm_luna"][key] = res
        save()

        # ------------------------------------------------------------
        # Phase B: Gate 2 Head-to-Head Benchmarks (SAME GPU!)
        # 1 isolated subprocess per (case, dtype, backend), verifying pre_alloc==0 before EACH order!
        # ------------------------------------------------------------
        bench_groups = []
        o3_cases = {"C1", "C2", "C4", "C6"}
        for c in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"):
            g = LUNA_CASES[c]["graph"]
            for b in ("te3nn_auto", "luna", "oeq_det"):
                orders = "0,1,2,3" if (c in o3_cases and b in ("te3nn_auto", "luna")) else "0,1,2"
                bench_groups.append((c, g, "float32", b, orders))
        for c in ("C2", "C4"):
            g = LUNA_CASES[c]["graph"]
            for b in ("te3nn_auto", "luna", "oeq_det"):
                bench_groups.append((c, g, "float64", b, "0,1,2"))
        # Serial T-e3nn o2 comparison: FP32 C1, C2, C4, C6 + FP64 C2, C4
        for c in ("C1", "C2", "C4", "C6"):
            bench_groups.append((c, LUNA_CASES[c]["graph"], "float32", "te3nn_serial", "2"))
        for c in ("C2", "C4"):
            bench_groups.append((c, LUNA_CASES[c]["graph"], "float64", "te3nn_serial", "2"))

        print(f"\n=== PHASE B: GATE 2 HEAD-TO-HEAD BENCHMARKS ({len(bench_groups)} isolated subprocesses) ===", flush=True)
        for idx, (case, graph, dtype, backend, orders_str) in enumerate(bench_groups, 1):
            env = os.environ.copy()
            env["TORCH_CUDA_ARCH_LIST"] = _detect_cuda_arch()
            if backend == "te3nn_serial":
                env["TE3NN_TRITON_BACKWARD_STREAMS"] = "0"
            cmd = [
                py,
                script_path,
                "--worker",
                "bench_multi",
                "--case",
                case,
                "--graph",
                graph,
                "--dtype",
                dtype,
                "--backend",
                backend,
                "--orders",
                orders_str,
                "--warmup",
                "5",
                "--repeats",
                "15",
                "--graph-cache-dir",
                graph_cache,
            ]
            res_list = run_subproc_multi(cmd, env, timeout_s=600)
            for res in res_list:
                o = res.get("order", "err")
                key = f"{case}|{dtype}|{backend}|o{o}"
                data["gate2_benchmarks"][key] = res
                med = res.get("stage_gpu_ms", {}).get("median", None)
                iqr = res.get("stage_gpu_ms", {}).get("iqr", None)
                mem = res.get("peak_alloc_mib", None)
                print(
                    f"[BENCH {idx:2d}/{len(bench_groups)}] {key:32s} {res.get('status'):6s} "
                    f"med={med}ms iqr={iqr}ms mem={mem}MiB jit={res.get('cold_jit_s')}s T+{time.perf_counter()-t0:.0f}s",
                    flush=True,
                )
            save()

        # ------------------------------------------------------------
        # Phase C: Gate 2 Fork-Join vs Serial Bitwise uint8 Parity
        # ------------------------------------------------------------
        parity_cases = [
            ("C1", "float32"),
            ("C2", "float32"),
            ("C4", "float32"),
            ("C6", "float32"),
            ("C2", "float64"),
            ("C4", "float64"),
        ]
        print(f"\n=== PHASE C: GATE 2 FORK-JOIN vs SERIAL BITWISE PARITY ({len(parity_cases)} cases) ===", flush=True)
        for case, dtype in parity_cases:
            key = f"{case}|{dtype}|o2"
            graph = LUNA_CASES[case]["graph"]
            tmp_pt = str(Path(os.environ.get("TRITON_CACHE_DIR", "/tmp")) / f"parity_{case}_{dtype}.pt")
            env_fj = os.environ.copy()
            cmd_fj = [
                py,
                script_path,
                "--worker",
                "o2_parity",
                "--case",
                case,
                "--graph",
                graph,
                "--dtype",
                dtype,
                "--mode-label",
                "forkjoin",
                "--save-pt",
                tmp_pt,
                "--graph-cache-dir",
                graph_cache,
            ]
            res_fj = run_subproc(cmd_fj, env_fj, timeout_s=240)

            env_ser = os.environ.copy()
            env_ser["TE3NN_TRITON_BACKWARD_STREAMS"] = "0"
            cmd_ser = [
                py,
                script_path,
                "--worker",
                "o2_parity",
                "--case",
                case,
                "--graph",
                graph,
                "--dtype",
                dtype,
                "--mode-label",
                "serial",
                "--compare-pt",
                tmp_pt,
                "--graph-cache-dir",
                graph_cache,
            ]
            res_ser = run_subproc(cmd_ser, env_ser, timeout_s=240)
            try:
                os.unlink(tmp_pt)
            except OSError:
                pass
            data["gate2_o2_parity"][key] = {"forkjoin": res_fj, "serial": res_ser}
            print(
                f"[PARITY] {key:18s} fj_rep={res_fj.get('repeat_total_diff_bytes')} "
                f"ser_rep={res_ser.get('repeat_total_diff_bytes')} "
                f"fj_vs_ser={res_ser.get('vs_forkjoin_total_diff_bytes')} T+{time.perf_counter()-t0:.0f}s",
                flush=True,
            )
        save()

    if suite in ("all", "gates345"):
        # ------------------------------------------------------------
        # Phase D: Gate 3 — 200-Step Unsynchronized o2 NVML Residency
        # ------------------------------------------------------------
        nvml_cases = [
            ("C2", "float32"),
            ("C4", "float32"),
            ("C2", "float64"),
            ("C4", "float64"),
        ]
        print(f"\n=== PHASE D: GATE 3 — 200-STEP UNSYNCHRONIZED o2 NVML AUDIT ({len(nvml_cases)*2} runs) ===", flush=True)
        for case, dtype in nvml_cases:
            graph = LUNA_CASES[case]["graph"]
            for mode in ("forkjoin", "serial"):
                key = f"{case}|{dtype}|{mode}"
                env = os.environ.copy()
                if mode == "serial":
                    env["TE3NN_TRITON_BACKWARD_STREAMS"] = "0"
                cmd = [
                    py,
                    script_path,
                    "--worker",
                    "nvml_o2_200",
                    "--case",
                    case,
                    "--graph",
                    graph,
                    "--dtype",
                    dtype,
                    "--mode-label",
                    mode,
                    "--warmup",
                    "20",
                    "--steps",
                    "200",
                    "--graph-cache-dir",
                    graph_cache,
                ]
                res = run_subproc(cmd, env, timeout_s=300)
                data["gate3_nvml_200"][key] = res
                print(
                    f"[NVML] {key:24s} {res.get('status'):6s} steps={res.get('nvml_steps_mib')} "
                    f"drift200-50={res.get('nvml_drift_200_minus_50_mib')}MiB "
                    f"alloc={res.get('torch_max_memory_allocated_mib')}MiB "
                    f"res={res.get('torch_max_memory_reserved_mib')}MiB T+{time.perf_counter()-t0:.0f}s",
                    flush=True,
                )
        save()

        # ------------------------------------------------------------
        # Phase E: Gate 4 — Strict IEEE Accuracy & Live Cubin Audit
        # ------------------------------------------------------------
        acc_jobs = [
            ("C1", "float32", "te3nn_auto"),
            ("C1", "float32", "te3nn_codegen"),
            ("C2", "float32", "te3nn_auto"),
            ("C2", "float32", "te3nn_codegen"),
            ("C4", "float32", "te3nn_auto"),
            ("C4", "float32", "te3nn_codegen"),
            ("C6", "float32", "te3nn_auto"),
            ("C6", "float32", "te3nn_codegen"),
            ("C8", "float32", "te3nn_auto"),
            ("C8", "float32", "te3nn_codegen"),
            ("C2", "float64", "te3nn_auto"),
            ("C4", "float64", "te3nn_auto"),
        ]
        print(f"\n=== PHASE E1: GATE 4 — STRICT IEEE o2 ACCURACY ({len(acc_jobs)} runs) ===", flush=True)
        for case, dtype, backend in acc_jobs:
            key = f"{case}|{dtype}|{backend}|o2"
            env = os.environ.copy()
            cmd = [
                py,
                script_path,
                "--worker",
                "accuracy_o2",
                "--case",
                case,
                "--dtype",
                dtype,
                "--backend",
                backend,
                "--graph-cache-dir",
                graph_cache,
            ]
            res = run_subproc(cmd, env, timeout_s=240)
            data["gate4_accuracy"][key] = res
            print(
                f"[ACC] {key:30s} {res.get('status'):6s} "
                f"max_abs={res.get('overall_max_abs')} rel_l2={res.get('overall_rel_l2')} T+{time.perf_counter()-t0:.0f}s",
                flush=True,
            )
        save()

        cubin_jobs = [(c, "float32", 2) for c in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8")] + [
            ("C2", "float64", 2),
            ("C4", "float64", 2),
        ]
        print(f"\n=== PHASE E2: GATE 4 — LIVE RTX 5090 CUBIN AUDIT ({len(cubin_jobs)} cases) ===", flush=True)
        for case, dtype, order in cubin_jobs:
            key = f"{case}|{dtype}|o{order}"
            env = os.environ.copy()
            cmd = [
                py,
                script_path,
                "--worker",
                "cubin_audit",
                "--case",
                case,
                "--dtype",
                dtype,
                "--order",
                str(order),
                "--graph-cache-dir",
                graph_cache,
            ]
            res = run_subproc(cmd, env, timeout_s=240)
            data["gate4_cubin"][key] = res
            print(
                f"[CUBIN] {key:18s} {res.get('status'):6s} a3={res.get('num_a3_kernels')} bcd2={res.get('num_bcd2_kernels')} "
                f"spills_ok={res.get('all_zero_spills')} bcd2_smem0={res.get('bcd2_zero_smem')} "
                f"atomics0={res.get('all_zero_ptx_atomics')} max_reg={res.get('max_regs')} T+{time.perf_counter()-t0:.0f}s",
                flush=True,
            )
        save()

        # ------------------------------------------------------------
        # Phase F: Gate 5 — SOC & Decoupled Non-SOC Regression Checks
        # ------------------------------------------------------------
        print("\n=== PHASE F: GATE 5 — SOC & W3_dual REGRESSION SPOT-CHECKS ===", flush=True)
        env_clean = os.environ.copy()

        # SOC_L1_U16_l2 FP32 o0, o1, o2, o3 bench (1 subprocess, pre_alloc==0 before each order)
        cmd = [
            py,
            script_path,
            "--worker",
            "bench_multi",
            "--case",
            "SOC_L1_U16_l2",
            "--graph",
            "spingnn-3408",
            "--dtype",
            "float32",
            "--backend",
            "te3nn_auto",
            "--orders",
            "0,1,2,3",
            "--warmup",
            "5",
            "--repeats",
            "15",
            "--graph-cache-dir",
            graph_cache,
        ]
        for res in run_subproc_multi(cmd, env_clean, timeout_s=360):
            o = res.get("order", "err")
            key = f"SOC_L1_U16_l2|float32|te3nn_auto|o{o}"
            data["gate5_soc_nosoc"][key] = res
            print(
                f"[GATE5] {key:42s} {res.get('status'):6s} med={res.get('stage_gpu_ms', {}).get('median')}ms T+{time.perf_counter()-t0:.0f}s",  # noqa: E501
                flush=True,
            )

        # SOC_L1_U16_l2 FP32 folded parity o0..o3
        cmd = [
            py,
            script_path,
            "--worker",
            "soc_folded_parity",
            "--case",
            "SOC_L1_U16_l2",
            "--dtype",
            "float32",
            "--order",
            "3",
            "--graph-cache-dir",
            graph_cache,
        ]
        res = run_subproc(cmd, env_clean, timeout_s=300)
        data["gate5_soc_nosoc"]["SOC_L1_U16_l2|float32|folded_parity"] = res
        print(f"[GATE5] SOC_L1_U16_l2|float32|folded_parity        {res.get('status'):6s} {res.get('orders')}", flush=True)

        # SOC_L1_U16_l3 FP64 o1 bench + folded parity + cubin 0-spill check
        cmd = [
            py,
            script_path,
            "--worker",
            "bench",
            "--case",
            "SOC_L1_U16_l3",
            "--graph",
            "spingnn-3408",
            "--dtype",
            "float64",
            "--backend",
            "te3nn_auto",
            "--order",
            "1",
            "--warmup",
            "5",
            "--repeats",
            "15",
            "--graph-cache-dir",
            graph_cache,
        ]
        res = run_subproc(cmd, env_clean, timeout_s=300)
        data["gate5_soc_nosoc"]["SOC_L1_U16_l3|float64|te3nn_auto|o1"] = res
        print(
            f"[GATE5] SOC_L1_U16_l3|float64|te3nn_auto|o1        {res.get('status'):6s} med={res.get('stage_gpu_ms', {}).get('median')}ms",  # noqa: E501
            flush=True,
        )

        cmd = [
            py,
            script_path,
            "--worker",
            "soc_folded_parity",
            "--case",
            "SOC_L1_U16_l3",
            "--dtype",
            "float64",
            "--order",
            "1",
            "--graph-cache-dir",
            graph_cache,
        ]
        res = run_subproc(cmd, env_clean, timeout_s=300)
        data["gate5_soc_nosoc"]["SOC_L1_U16_l3|float64|folded_parity"] = res
        print(f"[GATE5] SOC_L1_U16_l3|float64|folded_parity        {res.get('status'):6s} {res.get('orders')}", flush=True)

        cmd = [
            py,
            script_path,
            "--worker",
            "cubin_audit",
            "--case",
            "SOC_L1_U16_l3",
            "--dtype",
            "float64",
            "--order",
            "1",
            "--graph-cache-dir",
            graph_cache,
        ]
        res = run_subproc(cmd, env_clean, timeout_s=300)
        data["gate5_soc_nosoc"]["SOC_L1_U16_l3|float64|cubin_o1"] = res
        print(
            f"[GATE5] SOC_L1_U16_l3|float64|cubin_o1             {res.get('status'):6s} spills_ok={res.get('all_zero_spills')} kernels={res.get('num_kernels')}",  # noqa: E501
            flush=True,
        )

        # Wave 3 W3_dual (omat-768 U16 lam2 FP32 o0, o1)
        cmd = [
            py,
            script_path,
            "--worker",
            "w3_dual",
            "--graph-cache-dir",
            graph_cache,
        ]
        res = run_subproc(cmd, env_clean, timeout_s=300)
        data["gate5_soc_nosoc"]["W3_dual|float32|omat-768"] = res
        print(
            f"[GATE5] W3_dual|float32|omat-768                   {res.get('status'):6s} bench={res.get('bench')} parity={res.get('parity_vs_folded')}",  # noqa: E501
            flush=True,
        )

    data["total_wall_s"] = round(time.perf_counter() - t0, 2)
    save()
    print(f"\n=== SUITE {suite} DONE in {data['total_wall_s']}s -> {out_json} ===", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", default=None)
    p.add_argument("--suite", default="wave4c", choices=["wave4c", "all", "gate2", "gates345"])
    p.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    p.add_argument("--case", default=None)
    p.add_argument("--graph", default=None)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--backend", default="te3nn_auto")
    p.add_argument("--order", type=int, default=0)
    p.add_argument("--orders", default="0,1,2")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--exclusive-single-gpu", action="store_true")
    p.add_argument("--cell-timeout", type=int, default=900)
    p.add_argument("--o3-timeout", type=int, default=1800)
    p.add_argument("--mode-label", default="forkjoin")
    p.add_argument("--save-pt", default=None)
    p.add_argument("--compare-pt", default=None)
    p.add_argument("--fixture", default=None)
    p.add_argument("--graph-cache-dir", default="/tmp/wave4b_graphs")
    args = p.parse_args()

    dispatch = {
        None: orchestrate_wave4c if args.suite == "wave4c" else orchestrate,
        "wave4c": orchestrate_wave4c,
        "prewarm_luna": worker_prewarm_luna,
        "bench": worker_bench,
        "bench_multi": worker_bench_multi,
        "o2_parity": worker_o2_parity,
        "nvml_o2_200": worker_nvml_o2_200,
        "nvml_o3_200": worker_nvml_o3_200,
        "accuracy_o2": worker_accuracy_o2,
        "cubin_audit": worker_cubin_audit,
        "soc_folded_parity": worker_soc_folded_parity,
        "w3_dual": worker_w3_dual,
    }
    dispatch[args.worker](args)


if __name__ == "__main__":
    main()
