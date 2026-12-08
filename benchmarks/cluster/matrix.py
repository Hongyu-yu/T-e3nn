"""Plan and run ``conv-uvu-soc`` benchmark matrices with the protocol of ``benchmarks/tensor_product.py``.

A plan names two arms (backend, frozen source tree and its manifest) and a list of cells (layer, num_features,
lmax, graph, workload, dtype). For every cell, ``run`` executes, in one allocation:

1. a numerical probe: one short fresh-process run per arm with ``--tensor-output``, then ``compare-tensors``;
2. ``pairs`` alternating AB/BA pairs of fresh processes (20 warmup + 5 x 200 steps by default);
3. ``compare-pairs`` on them (formal plans only).

Like the protocol requires, the whole matrix stops after an invalid or incomplete measurement (any nonzero
measurement exit, a report that is not of the planned cell and arm, an unusable numerical record, invalid pair
evidence). A numerical mismatch (``compare-tensors``
assertion) is recorded as ``NUMERICAL_FAIL`` with its per-tensor error magnitudes and the measurements continue; a
rejected performance comparison is recorded as ``PERFORMANCE_REJECTED``. Nothing is ever a pass by collection
alone: see ``collect.py``.

Out of memory: in an informal (feasibility) plan, a measurement that ran out of memory (a CUDA allocation, or the
host allocator on the inputs) marks its cell ``INFEASIBLE`` with the evidence (log path, sha256 and the matched line,
per arm; the other arm's probe still runs) and the matrix continues; ``collect.py`` uses that evidence to exclude the
cell from the gates. In a formal plan it is an invalid measurement like any other: the cell records the evidence and
the matrix stops (formal plans must not contain infeasible cells). ``plan --gpu-type`` records a memory lower bound
per cell and arm (`memory_lower_bound`) with its expectation on every memory size of that GPU type (e.g. A100 40 and
80 GB); a formal plan refuses cells predicted not to fit (or drops them with ``--predicted-infeasible drop``), and
``run`` refuses a plan written for a larger memory than the device has.

GPU types (`GPU_TYPES`): the Tier-1 cards 4090, 5090, h100 and a100, the Tier-2 aliases a800, a30 (sm_80 class) and
h800, h20 (sm_90 class), and the Tier-3 v100. Device names are matched by whole model tokens (``A30`` never matches an
``RTX A3000``, ``H20`` never an ``H200``), together with the compute capability. A plan written with ``--gpu-type`` only
runs on that type; on a100/h100 its cells include float64 by default (roadmap 1.3).

Tuning: ``tune`` runs every cell of a plan once per triton/fastest arm with ``TE3NN_TRITON_AUTOTUNE=1`` and a fresh
``TE3NN_TUNE_DIR`` (so the tuned problems are exactly the measured ones), and writes ``tune.json`` (the GPU, the
runtime, every run and the content digest of the cache); ``freeze-tune`` copies a complete tuning run to a frozen
location, and ``plan --tune-cache`` pins it (digest, GPU type, device name, covered cells). ``tune --seed`` continues
a previous tuning run of the same GPU model and stack, so the tuning of a large matrix accumulates over several jobs.
``run`` then stages a private copy of the frozen cache and measures both arms with ``TE3NN_TRITON_AUTOTUNE=cache``
pointing at it; without a pinned cache it measures the architecture defaults (``TE3NN_TRITON_AUTOTUNE=0``). Nothing
tunes inside a measured process: the driver rejects a run whose tuning cache changed, and ``compare-pairs`` requires
both arms to have used the same tuning record.

A formal plan needs a Slurm allocation (``SLURM_JOB_ID``, recorded as the reports' ``allocation``); ``run`` refuses
to start one without it instead of failing after the first cell. On Tier-3 GPUs (``--gpu-type v100``, compute
capability 7.0 < 8.0, roadmap 1.2) only ``codegen`` and ``folded`` arms run; ``triton`` only with
``TE3NN_TRITON_ALLOW_SM70=1`` and then every cell is marked ``experimental``; ``luna``, ``oeq`` and ``fastest`` are
rejected. ``fastest`` arms (library dispatch) are informational: they are measured like any arm but never enter a gate.

The controller is standard-library only and imports no numerical library. It belongs to the frozen benchmark copy
whose driver it runs (``../tensor_product.py`` relative to this file); plans pin that driver and both manifests.

Usage::

    matrix.py plan --output PLAN.json --baseline-backend luna --baseline-root FROZEN --baseline-manifest MANIFEST \\
        --candidate-backend triton --candidate-root FROZEN --candidate-manifest MANIFEST [--gpu-type h100] \\
        [--gpu-memory 80] [--tune-cache FROZEN_TUNE] [cell options]
    matrix.py run --plan PLAN.json --output DIR --gpu-type 4090 [--gpu-memory-mib MIB] [--dry-run]
    matrix.py tune --plan PLAN.json --output DIR --gpu-type h100 [--seed PREVIOUS_TUNE] [--dry-run]
    matrix.py freeze-tune --tune-run DIR --output FROZEN_TUNE
    matrix.py stage-tune --tune-cache FROZEN_TUNE --output DIR [--gpu-type h100]
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

SCHEMA = 1
DRIVER = Path(__file__).resolve().parents[1] / "tensor_product.py"
# GPU_TYPE -> device-name model tokens (alternatives; whole tokens of the device name, ignoring case), compute
# capability, roadmap 1.2 tier, nominal memory sizes (GB, as the vendor names the variants) and whether the plans of
# the type include float64 cells by default (roadmap 1.3: A100/H100). Keep in sync with te3nn_gpu_spec in common.sh
# and with collect.py (tests compare them).
GPU_TYPES = {
    "4090": {"names": ("4090",), "capability": (8, 9), "tier": 1, "memory_gb": (24,), "fp64": False},
    "5090": {"names": ("5090",), "capability": (12, 0), "tier": 1, "memory_gb": (32,), "fp64": False},
    "h100": {"names": ("H100",), "capability": (9, 0), "tier": 1, "memory_gb": (80, 94), "fp64": True},
    "a100": {"names": ("A100",), "capability": (8, 0), "tier": 1, "memory_gb": (40, 80), "fp64": True},
    "a800": {"names": ("A800",), "capability": (8, 0), "tier": 2, "memory_gb": (40, 80), "fp64": False},
    "a30": {"names": ("A30",), "capability": (8, 0), "tier": 2, "memory_gb": (24,), "fp64": False},
    "h800": {"names": ("H800",), "capability": (9, 0), "tier": 2, "memory_gb": (80,), "fp64": False},
    "h20": {"names": ("H20",), "capability": (9, 0), "tier": 2, "memory_gb": (96,), "fp64": False},
    "v100": {"names": ("V100", "V100S"), "capability": (7, 0), "tier": 3, "memory_gb": (16, 32), "fp64": False},
}
# The child's GPU_TYPE (model token alternatives, matched against the CUDA device name) and the compute capabilities.
GPU_NAMES = {key: "|".join(spec["names"]) for key, spec in GPU_TYPES.items()}
GPU_CAPABILITIES = {key: spec["capability"] for key, spec in GPU_TYPES.items()}
FP64_GPUS = tuple(key for key, spec in GPU_TYPES.items() if spec["fp64"])
TIER1_MIN_CAPABILITY = (8, 0)
TIER3_ARMS = ("codegen", "folded")
TRITON_SM70_OVERRIDE = "TE3NN_TRITON_ALLOW_SM70"
ARMS = ("baseline", "candidate")
CELL_KEYS = ("layer", "num_features", "lmax", "graph", "workload", "dtype")
FAMILY_CELL_KEYS = {
    "conv-uvu-soc": CELL_KEYS,
    "conv-uvu-o3": ("case", "num_features", "lmax", "graph", "workload", "dtype"),
    "tp-o3": ("case", "num_features", "lmax", "mul2", "shared_weights", "batch", "workload", "dtype"),
    "conv-uvu-nosoc": ("num_features", "lmax", "lam_max", "truncate", "graph", "workload", "dtype"),
}
FORMAL = {"pairs": 5, "warmup": 20, "blocks": 5, "steps": 200}
PROBE = {"warmup": 1, "blocks": 1, "steps": 1}
JIT_CACHES = ("shared", "isolated")
CONV_BACKENDS = ("codegen", "folded", "triton", "luna", "oeq", "fastest")
# CUDA allocation failures, and the host allocator failing on the inputs (generated on the CPU, then copied).
OUT_OF_MEMORY = re.compile(
    r"OutOfMemoryError|CUDA out of memory|CUDA error: out of memory|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation"
    r"|DefaultCPUAllocator: can't allocate memory"
)
OUT_OF_MEMORY_TAIL = 5  # last non-empty lines of a failed run that may carry the out-of-memory error

# Memory model of `memory_lower_bound`. SpinGNN NequIP-SOC problem sizes (adapters/_spingnn_problems.spingnn_layer),
# all linear in U: (layer, lmax) -> (in1 dim / U, in2 dim, out dim / U, weight_numel / U); a test checks them against
# the builder. Graph sizes (nodes, edges) of adapters/_spingnn_problems.GRAPHS.
PROBLEM_SIZES = {
    (0, 1): (1, 22, 22, 12),
    (0, 2): (1, 47, 47, 17),
    (0, 3): (1, 82, 82, 22),
    (1, 1): (15, 22, 230, 104),
    (1, 2): (20, 47, 685, 211),
    (1, 3): (48, 82, 2371, 519),
}
GRAPH_SIZES = {"smoke": (16, 48), "spingnn-3408": (128, 3408), "omat-768": (768, 37304), "md-10k": (10000, 266250)}
MEMORY_MODEL = "lower-bound-v1"
# Multiples of (node and edge inputs, per-edge weights, node outputs) that a workload holds at its peak: the inputs,
# the returned derivatives, cotangents, force targets and the third-order meta cotangents of the driver's workloads.
WORKLOAD_MULTIPLES = {
    "inference": (1, 1, 1),
    "backward": (2, 2, 2),
    "double-backward": (4, 2, 2),
    "triple-backward": (6, 4, 2),
}
USABLE_MEMORY_FRACTION = 0.95  # of the nominal size: CUDA context, cuBLAS workspace, allocator granularity
AT_RISK_FRACTION = 0.5  # a lower bound above half the usable memory leaves little room for autograd intermediates
EXPECTATIONS = ("FITS", "AT_RISK", "INFEASIBLE", "UNKNOWN")
PREDICTED_POLICIES = ("refuse", "drop", "keep")

# Tuning (environment interface of the T-e3nn library; the driver records it per run).
AUTOTUNE_VARIABLE = "TE3NN_TRITON_AUTOTUNE"
TUNE_DIR_VARIABLE = "TE3NN_TUNE_DIR"
ALLOW_EXTERNAL_VARIABLE = "TE3NN_ALLOW_EXTERNAL"
TUNE_DEVICE_VARIABLE = "TE3NN_BENCH_TUNE_DEVICE"
FASTEST_CACHE_VARIABLE = "TE3NN_FASTEST_CACHE"  # 0 would keep fastest decisions in memory: never in measured processes
TUNE_MANIFEST = "tune.json"
TUNE_KIND = "te3nn_tune_cache"
AUTOTUNER_FILE = "te3nn/kernels/backends/triton/tune.py"  # the tree's autotuner (feature detection only)
AUTOTUNER_FILES = ("te3nn/kernels/backends/triton/tune.py", "e3nn/kernels/backends/triton/tune.py")
FASTEST_FILE = "fastest-v1.json"  # where backend="fastest" keeps its decisions in TE3NN_TUNE_DIR
# A tuning run's outcome per cell and arm: COMPLETED (its kernels ran with tuned tiles; for fastest, a decision was
# written), OUT_OF_MEMORY (the cell does not fit: a result), UNTUNED (it ran, but nothing was tuned), FAILED.
TUNE_RESULTS = ("COMPLETED", "OUT_OF_MEMORY")
REGENERATE = "regenerate the frozen tree, its manifest and the plan with this driver (benchmarks/cluster/README.md)"


class MatrixAborted(RuntimeError):
    """An invalid or incomplete measurement: the protocol stops the whole matrix."""


def tier(gpu_type):
    """Roadmap 1.2 tier of a GPU type: 1, 2 (Tier-2 alias: numerical gate and performance spot checks) or 3."""
    return GPU_TYPES[gpu_type]["tier"]


def arm_policy(plan, gpu_type, environ):
    """Arms that may run on ``gpu_type``: returns the experimental arms, raises ``ValueError`` for rejected ones."""
    if tier(gpu_type) != 3:
        return []
    major, minor = GPU_CAPABILITIES[gpu_type]
    prefix = "Tier-3: CC {}.{} < {}.{} ({})".format(major, minor, TIER1_MIN_CAPABILITY[0], TIER1_MIN_CAPABILITY[1], gpu_type)
    experimental = []
    for name in ARMS:
        backend = plan["arms"][name]["backend"]
        if backend in TIER3_ARMS:
            continue
        if backend == "triton" and environ.get(TRITON_SM70_OVERRIDE) == "1":
            experimental.append(name)
            continue
        if backend == "triton":
            raise ValueError(
                "{}: the triton arm falls back to folded below compute capability 8.0; plan codegen/folded arms or "
                "set {}=1 for the experimental Triton path".format(prefix, TRITON_SM70_OVERRIDE)
            )
        raise ValueError(
            "{}: the {} arm needs compute capability >= 8.0; only {} arms run on this GPU".format(
                prefix, backend, "/".join(TIER3_ARMS)
            )
        )
    return experimental


def formal_environment_error(plan, environ):
    """Why this environment cannot produce formal evidence (``None`` if it can)."""
    if plan["formal"] and not environ.get("SLURM_JOB_ID"):
        return (
            "a formal plan needs a Slurm allocation (SLURM_JOB_ID is unset; formal reports record it as their "
            "allocation): submit bench_matrix.sbatch, or run an informal plan (matrix.py plan --informal) here"
        )
    return None


def gigabytes_text(value):
    return "{:g}".format(value)


def usable_bytes(gigabytes):
    return USABLE_MEMORY_FRACTION * gigabytes * 2**30


def gpu_type_error(plan, gpu_type, memory_mib=None):
    """Why ``plan`` must not run on ``gpu_type`` (a device of ``memory_mib`` MiB if known); ``None`` if it may."""
    planned = plan.get("gpu_type")
    if planned is not None and planned != gpu_type:
        return (
            "the plan was written for GPU_TYPE={} (its dtypes, memory expectations and tuning are that card's); "
            "write a plan with --gpu-type {} for this GPU".format(planned, gpu_type)
        )
    tuning = plan["tuning"]
    if tuning["policy"] == "frozen" and tuning.get("gpu_type") != gpu_type:
        return "the plan's frozen tuning cache was tuned on GPU_TYPE={}, not {}: tune on this GPU (matrix.py tune)".format(
            tuning.get("gpu_type"), gpu_type
        )
    memory = plan.get("memory") or {}
    assumed = memory.get("gpu_memory_gb")
    if assumed is not None and memory_mib is not None and memory_mib < USABLE_MEMORY_FRACTION * assumed * 1024:
        return (
            "the plan assumes a {} GB GPU (its predicted-infeasible cells were judged for that size) but this device has "
            "{} MiB: write the plan with --gpu-memory {}".format(
                gigabytes_text(assumed), memory_mib, gigabytes_text(min(GPU_TYPES[gpu_type]["memory_gb"]))
            )
        )
    return None


def out_of_memory(log, run_dir=None):
    """Out-of-memory evidence (CUDA, or the host allocator on the inputs) of a failed measurement, or ``None``.

    Only the final lines of the child's ``stderr.log`` and of the controller log count (where the traceback ends with
    the exception that stopped the run), so a warning that merely mentions memory never turns a failure into an
    exclusion.
    """
    paths = ([] if run_dir is None else [Path(run_dir) / "stderr.log"]) + [log]
    for path in paths:
        if not path.is_file():
            continue
        lines = [line for line in path.read_text(errors="replace").splitlines() if line.strip()]
        for line in reversed(lines[-OUT_OF_MEMORY_TAIL:]):
            if OUT_OF_MEMORY.search(line):
                return {
                    "status": "OUT_OF_MEMORY",
                    "log": str(path),
                    "log_sha256": digest_file(path),
                    "line": line.strip()[:400],
                }
    return None


def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_driver(path=DRIVER):
    """The measurement driver this controller belongs to (standard library only at import time)."""
    spec = importlib.util.spec_from_file_location("te3nn_measurement_driver", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cell_id(cell):
    family = cell.get("family", "conv-uvu-soc")
    shape = {
        "conv-uvu-soc": "l{layer}-u{num_features}-lmax{lmax}-{graph}",
        "conv-uvu-o3": "{family}-{case}-u{num_features}-lmax{lmax}-{graph}",
        "tp-o3": "{case}-u{num_features}-lmax{lmax}-mul2{mul2}-shared{shared_weights:d}-batch{batch}",
        "conv-uvu-nosoc": "{family}-u{num_features}-lmax{lmax}-lam{lam_max}-truncate{truncate:d}-{graph}",
    }[family]
    return (shape + "-{workload}-{dtype}").format(**cell)


# --- memory expectations -------------------------------------------------------------------------------------------


def memory_lower_bound(cell, backend):
    """Bytes that a conv cell must hold on the GPU at once with ``backend`` (a lower bound), ``None`` if unknown.

    Counts the tensors the workload itself keeps alive at its peak: node and edge inputs, per-edge weights and node
    outputs, with the returned derivatives, cotangents, force targets and third-order cotangents
    (`WORKLOAD_MULTIPLES`), plus, for ``codegen`` (the v1.0 gather -> tensor product -> ``index_add``), one per-edge
    output and the gathered input. Autograd intermediates, cuBLAS workspaces and allocator overhead come on top, so a
    cell predicted ``INFEASIBLE`` cannot fit, while ``FITS`` is no guarantee.
    """
    if cell.get("family", "conv-uvu-soc") != "conv-uvu-soc":
        return None  # The SpinGNN size table does not describe the newer operator families.
    sizes = PROBLEM_SIZES.get((cell["layer"], cell["lmax"]))
    graph = GRAPH_SIZES.get(cell["graph"])
    multiples = WORKLOAD_MULTIPLES.get(cell["workload"])
    if sizes is None or graph is None or multiples is None:
        return None
    channels = cell["num_features"]
    in1, in2, out, weights = sizes[0] * channels, sizes[1], sizes[2] * channels, sizes[3] * channels
    nodes, edges = graph
    inputs, weight_copies, outputs = multiples
    elements = inputs * (nodes * in1 + edges * in2) + weight_copies * edges * weights + outputs * nodes * out
    if backend == "codegen":
        elements += edges * (out + in1)
    return elements * (8 if cell["dtype"] == "float64" else 4)


def memory_expectation(lower_bound, gigabytes):
    """``FITS``, ``AT_RISK``, ``INFEASIBLE`` (lower bound above the usable memory) or ``UNKNOWN``."""
    if lower_bound is None:
        return "UNKNOWN"
    usable = usable_bytes(gigabytes)
    if lower_bound > usable:
        return "INFEASIBLE"
    return "AT_RISK" if lower_bound > AT_RISK_FRACTION * usable else "FITS"


def cell_memory(cell, arms, variants):
    """The plan's memory record of one cell: lower bound per arm and the expectation per memory size and arm."""
    bounds = {name: memory_lower_bound(cell, arms[name]["backend"]) for name in ARMS}
    return {
        "lower_bound_bytes": bounds,
        "expectation": {
            gigabytes_text(size): {name: memory_expectation(bounds[name], size) for name in ARMS} for size in variants
        },
    }


def predicted(record, gigabytes):
    """Worst expectation of a cell's arms on a ``gigabytes`` GPU."""
    values = record["expectation"].get(gigabytes_text(gigabytes)) or {}
    for status in ("INFEASIBLE", "UNKNOWN", "AT_RISK"):
        if status in values.values():
            return status
    return "FITS"


def plan_memory(args, arms, cells, formal):
    """``(memory section, kept cells, problem)`` of ``plan --gpu-type``; ``problem`` is the refusal message."""
    spec = GPU_TYPES[args.gpu_type]
    assumed = args.gpu_memory if args.gpu_memory is not None else min(spec["memory_gb"])
    variants = sorted(set(spec["memory_gb"]) | {assumed})
    policy = args.predicted_infeasible or ("refuse" if formal else "keep")
    records = {cell_id(cell): cell_memory(cell, arms, variants) for cell in cells}
    infeasible = [cell for cell in cells if predicted(records[cell_id(cell)], assumed) == "INFEASIBLE"]
    memory = {
        "model": MEMORY_MODEL,
        "gpu_type": args.gpu_type,
        "gpu_memory_gb": assumed,
        "variants_gb": variants,
        "usable_fraction": USABLE_MEMORY_FRACTION,
        "at_risk_fraction": AT_RISK_FRACTION,
        "predicted_infeasible_policy": policy,
        "cells": records,
        "dropped": [],
    }
    problem = None
    if infeasible and policy == "refuse":
        lines = []
        for cell in infeasible[:10]:
            bounds = records[cell_id(cell)]["lower_bound_bytes"]
            worst = max(bounds, key=lambda name: bounds[name] or 0)
            lines.append("{} ({} needs >= {:.1f} GiB)".format(cell_id(cell), arms[worst]["label"], bounds[worst] / 2**30))
        problem = (
            "{} cell(s) cannot fit a {} GB {} ({:.1f} GiB usable): {}{}. Collect their out-of-memory evidence with a "
            "feasibility plan (--informal), drop them (--predicted-infeasible drop), keep them "
            "(--predicted-infeasible keep), or pass --gpu-memory for a larger card".format(
                len(infeasible),
                gigabytes_text(assumed),
                args.gpu_type,
                usable_bytes(assumed) / 2**30,
                "; ".join(lines),
                "; ..." if len(infeasible) > 10 else "",
            )
        )
    if infeasible and policy == "drop":
        dropped = {cell_id(cell) for cell in infeasible}
        memory["dropped"] = [dict(records[identifier], cell_id=identifier) for identifier in sorted(dropped)]
        cells = [cell for cell in cells if cell_id(cell) not in dropped]
        for identifier in dropped:
            del records[identifier]
    return memory, cells, problem


# --- tuning caches ---------------------------------------------------------------------------------------------------


def private_dir(path):
    """Create ``path`` (and missing parents) with the 0700 mode the library expects of a tuning cache."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    os.chmod(str(path), 0o700)
    return path


def copy_cache(source, target):
    """Copy the JSON files of a tuning cache (the cache content of `tune_cache_files`) into a new private ``target``."""
    private_dir(target)
    for path in sorted(Path(source).rglob("*.json")):
        if not path.is_file():
            continue
        destination = Path(target) / path.relative_to(source)
        for parent in reversed(destination.relative_to(target).parents):
            folder = Path(target) / parent
            if not folder.is_dir():
                private_dir(folder)
        shutil.copyfile(str(path), str(destination))
        os.chmod(str(destination), 0o600)


def load_tune_cache(path, driver):
    """The manifest (``tune.json``) of a tuning run or frozen tuning cache, verified against its ``cache/`` content."""
    path = Path(path)
    record = json.loads((path / TUNE_MANIFEST).read_text())
    if record.get("schema") != SCHEMA or record.get("kind") != TUNE_KIND:
        raise ValueError("{} is not a tuning cache (no {} of kind {})".format(path, TUNE_MANIFEST, TUNE_KIND))
    files = driver.tune_cache_files(path / "cache")
    if files != record.get("files") or driver.digest_json(files) != record.get("cache_sha256"):
        raise ValueError(
            "the tuning cache {} differs from its {} (edited after tuning?)".format(path / "cache", TUNE_MANIFEST)
        )
    return record


def tuning_section(path, driver):
    """``plan["tuning"]`` of a frozen tuning cache."""
    path = Path(path).resolve()
    record = load_tune_cache(path, driver)  # its coverage of the plan's cells is checked by `check_tuning`
    if "frozen_from" not in record:
        raise ValueError(
            "{} is a tuning run, not a frozen cache: freeze it first (matrix.py freeze-tune --tune-run {} --output "
            "validation/frozen/tune-<name>)".format(path, path)
        )
    if record.get("status") != "COMPLETE" or not record.get("files"):
        raise ValueError(
            "the frozen tuning cache {} is {} with {} file(s): only a COMPLETE, non-empty cache is pinned".format(
                path, record.get("status"), len(record.get("files") or {})
            )
        )
    return {
        "policy": "frozen",
        "path": str(path),
        "status": record.get("status"),
        "manifest_sha256": digest_file(path / TUNE_MANIFEST),
        "cache_sha256": record["cache_sha256"],
        "files": len(record["files"]),
        "gpu_type": record.get("gpu_type"),
        "device_name": (record.get("device") or {}).get("name"),
        "allow_external": record.get("allow_external"),
    }


def tuned_arms(plan, driver):
    """Arm names whose backend reads the tuning cache (triton, fastest), one per distinct backend and source tree."""
    seen, names = set(), []
    for name in ARMS:
        arm = plan["arms"][name]
        identity = (arm["backend"], arm["manifest_sha256"])
        if arm["backend"] in driver.TUNED_BACKENDS and identity not in seen:
            seen.add(identity)
            names.append(name)
    return names


def unit_sources(conv):
    """``{launch unit: source}`` of a report's ``conv`` record (``conv.triton_config`` of the executed kernels)."""
    config = ((conv or {}).get("triton") or {}).get("triton_config") or {}
    sources = {}
    for rows in (config.get("ops") or {}).values():
        for row in (rows or {}).values() if isinstance(rows, dict) else ():
            if isinstance(row, dict) and row.get("unit"):
                sources[str(row["unit"])] = row.get("source")
    return sources


def tuned_units(conv):
    """The launch units of a report that ran with a tuned tile (``source == "tuned"``), sorted."""
    return sorted(unit for unit, source in unit_sources(conv).items() if source == "tuned")


def expected_tuning(plan, record, driver):
    """``{cell id: {arm: {"units": [...], "selected_backend": ...}}}``: what each measured run must apply."""
    runs = {run_key(run): run for run in record.get("runs", []) if run["status"] == "COMPLETED"}
    expected = {}
    for cell in plan["cells"]:
        for name in tuned_arms(plan, driver):
            arm = plan["arms"][name]
            run = runs.get((cell_id(cell), arm["backend"], arm["manifest_sha256"]))
            if run is not None:
                entry = {"units": run.get("tuned_units") or []}
                if arm["backend"] == "fastest":
                    entry["selected_backend"] = run.get("selected_backend")
                expected.setdefault(cell_id(cell), {})[name] = entry
    return expected


def applied_tuning_error(expected, conv):
    """Why a measured report did not run the frozen configuration ``expected`` (``None`` if it did)."""
    if expected is None:
        return None
    conv = conv or {}
    if "selected_backend" in expected and conv.get("selected_backend") != expected["selected_backend"]:
        return "backend=fastest selected {!r}, the frozen decision is {!r}".format(
            conv.get("selected_backend"), expected["selected_backend"]
        )
    if not expected["units"]:
        return None
    if conv.get("last_impl") != "triton":
        return "the tuned configuration was not applied: the run executed {!r}, not Triton kernels".format(
            conv.get("last_impl")
        )
    sources = unit_sources(conv)
    missing = [unit for unit in expected["units"] if sources.get(unit) != "tuned"]
    if missing:
        return (
            "the frozen tuned configuration was not applied to {} launch unit(s) ({}: source {!r}); the cache does not "
            "match this device/stack or tree".format(len(missing), missing[0], sources.get(missing[0]))
        )
    return None


def check_tuning(plan, driver):
    """A pinned frozen cache must be unchanged and cover every cell of every tuned arm of the plan.

    Formal plans need a completed tuning run per cell and tuned arm; informal (feasibility) plans also accept a run
    that ran out of memory, since such cells are what they record as ``INFEASIBLE``.
    """
    tuning = plan["tuning"]
    if tuning["policy"] == "defaults":
        return
    record = load_tune_cache(tuning["path"], driver)
    if digest_file(Path(tuning["path"]) / TUNE_MANIFEST) != tuning["manifest_sha256"]:
        raise ValueError("the frozen tuning cache's {} changed since planning".format(TUNE_MANIFEST))
    if record["cache_sha256"] != tuning["cache_sha256"] or record.get("gpu_type") != tuning.get("gpu_type"):
        raise ValueError("the frozen tuning cache changed since planning")
    if plan.get("gpu_type") is not None and record.get("gpu_type") != plan["gpu_type"]:
        raise ValueError(
            "the frozen tuning cache was tuned on GPU_TYPE={}, the plan is for {}".format(
                record.get("gpu_type"), plan["gpu_type"]
            )
        )
    names = tuned_arms(plan, driver)
    if any(plan["arms"][name]["backend"] == "fastest" for name in names):
        if record.get("allow_external") != plan["protocol"]["allow_external"]:
            raise ValueError(
                "the fastest selections were tuned with {}={}, the plan measures with {}".format(
                    ALLOW_EXTERNAL_VARIABLE, record.get("allow_external"), plan["protocol"]["allow_external"]
                )
            )
    # A feasibility plan may contain the cells whose tuning ran out of memory: that is the evidence it collects.
    covering = ("COMPLETED",) if plan["formal"] else TUNE_RESULTS
    done = {
        (run["cell_id"], run["backend"], run["manifest_sha256"]) for run in record.get("runs", []) if run["status"] in covering
    }
    missing = [
        "{} ({})".format(cell_id(cell), plan["arms"][name]["label"])
        for cell in plan["cells"]
        for name in names
        if (cell_id(cell), plan["arms"][name]["backend"], plan["arms"][name]["manifest_sha256"]) not in done
    ]
    if missing:
        raise ValueError(
            "the frozen tuning cache does not cover {} planned run(s): {}{}; tune them with this plan's arms (matrix.py "
            "tune) and freeze the result".format(len(missing), ", ".join(missing[:5]), ", ..." if len(missing) > 5 else "")
        )
    if any(plan["arms"][name]["backend"] == "fastest" for name in names) and FASTEST_FILE not in record["files"]:
        raise ValueError("the frozen tuning cache has no backend=fastest decisions ({})".format(FASTEST_FILE))
    if tuning.get("expected") != expected_tuning(plan, record, driver):
        raise ValueError("the plan's expected tuned configurations differ from its frozen cache: write the plan again")


def tuning_environment(plan, output, env, driver, stage=True):
    """Set the tuning variables of every measured process (and stage the frozen cache into ``output/tuning``)."""
    tuning = plan["tuning"]
    cache = Path(output) / "tuning" / "cache"
    if tuning["policy"] == "frozen":
        if stage:
            copy_cache(Path(tuning["path"]) / "cache", cache)
            if driver.digest_json(driver.tune_cache_files(cache)) != tuning["cache_sha256"]:
                raise ValueError("the staged tuning cache differs from the frozen one")
        env[AUTOTUNE_VARIABLE] = "cache"
        env[TUNE_DEVICE_VARIABLE] = tuning["device_name"]
    else:
        if stage:
            private_dir(cache)
        env[AUTOTUNE_VARIABLE] = "0"  # architecture defaults: no cache is read or written
        env.pop(TUNE_DEVICE_VARIABLE, None)
    env[TUNE_DIR_VARIABLE] = str(cache)
    env[ALLOW_EXTERNAL_VARIABLE] = plan["protocol"]["allow_external"]
    # backend="fastest" reads (and would write: the driver's guard then fails the run) the frozen cache's decisions.
    env[FASTEST_CACHE_VARIABLE] = "1"
    return {"policy": tuning["policy"], "cache_sha256": tuning.get("cache_sha256"), "staged": str(cache)}


# --- plans -----------------------------------------------------------------------------------------------------------


def validate_plan(plan, driver):
    """Reject anything a run could not execute exactly as planned."""
    if plan.get("schema") != SCHEMA:
        raise ValueError("Unsupported plan schema")
    if Path(plan["driver"]).resolve() != DRIVER or plan["driver_sha256"] != digest_file(DRIVER):
        raise ValueError("The plan pins another driver than " + str(DRIVER))
    if plan["device"] not in ("cuda", "cpu"):
        raise ValueError("device must be cuda or cpu")
    family = plan.get("family", driver.CONV_FAMILY)
    if family not in FAMILY_CELL_KEYS:
        raise ValueError("Unknown family {!r}".format(family))
    protocol = plan["protocol"]
    for key in ("pairs", "warmup", "blocks", "steps", "seed", "timeout"):
        if not isinstance(protocol.get(key), int) or protocol[key] < (0 if key == "seed" else 1):
            raise ValueError("Invalid protocol value for " + key)
    if protocol.get("jit_caches") not in JIT_CACHES:
        raise ValueError("Invalid protocol value for jit_caches (one of {})".format(JIT_CACHES))
    if protocol.get("allow_external") not in ("0", "1"):
        raise ValueError(
            "Invalid protocol value for allow_external ({} of backend=fastest: 0 or 1)".format(ALLOW_EXTERNAL_VARIABLE)
        )
    if plan["formal"] and (any(protocol[key] < value for key, value in FORMAL.items()) or plan["device"] != "cuda"):
        raise ValueError("A formal plan needs CUDA and at least {}".format(FORMAL))
    if plan.get("gpu_type") is not None and plan["gpu_type"] not in GPU_TYPES:
        raise ValueError("Unknown gpu_type {!r}".format(plan["gpu_type"]))
    tuning = plan.get("tuning")
    if not isinstance(tuning, dict) or tuning.get("policy") not in ("defaults", "frozen"):
        raise ValueError("The plan has no tuning policy (defaults or frozen), it predates P3a: " + REGENERATE)
    if set(plan["arms"]) != set(ARMS):
        raise ValueError("A plan has exactly a baseline and a candidate arm")
    for name in ARMS:
        arm = plan["arms"][name]
        if arm["backend"] not in driver.family_backends(family):
            raise ValueError("Unknown backend {!r}".format(arm["backend"]))
        root, manifest = Path(arm["source_root"]), Path(arm["manifest"])
        if not ((root / "te3nn" / "__init__.py").is_file() or (root / "e3nn" / "__init__.py").is_file()):
            raise ValueError("{} source root has no te3nn/e3nn package: {}".format(name, root))
        if digest_file(manifest) != arm["manifest_sha256"]:
            raise ValueError("{} manifest changed since planning".format(name))
        recorded = json.loads(manifest.read_text())
        if recorded.get("driver_sha256") != plan["driver_sha256"] or recorded.get("root") != str(root.resolve()):
            raise ValueError("{} manifest was not made by this driver for {}".format(name, root))
        if arm.get("source") != source_identity(recorded):
            raise ValueError("{} source identity differs from its manifest".format(name))
    seen = set()
    cell_keys = set(FAMILY_CELL_KEYS[family])
    if family != driver.CONV_FAMILY:
        cell_keys.add("family")
    for cell in plan["cells"]:
        if set(cell) != cell_keys:
            raise ValueError("Cells have exactly the keys {}".format(tuple(sorted(cell_keys))))
        if (
            cell.get("family", driver.CONV_FAMILY) != family
            or cell["workload"] not in driver.WORKLOADS
            or cell["dtype"] not in ("float32", "float64")
        ):
            raise ValueError("Invalid cell {}".format(cell))
        problem = driver.problem_option_error(family, dict(cell, backend=plan["arms"]["baseline"]["backend"]))
        if problem:
            raise ValueError("Invalid cell {}: {}".format(cell, problem))
        if cell_id(cell) in seen:
            raise ValueError("Duplicate cell " + cell_id(cell))
        seen.add(cell_id(cell))
    if not plan["cells"]:
        raise ValueError("A plan needs at least one cell")
    check_tuning(plan, driver)
    return plan


def source_identity(manifest):
    """What collection needs to know about an arm's tree: revision, content digest and whether it is a v1.0 tree."""
    files = manifest.get("files", {})
    return {
        "head": manifest.get("head"),
        "tree_sha256": manifest.get("tree_sha256"),
        # v1.0 (release 0.5.0+spin) has no kernel layer and no o3.TensorProductConv: the P2 operator-gate baseline.
        "kernel_layer": "te3nn/kernels/__init__.py" in files or "e3nn/kernels/__init__.py" in files,
    }


def plan_cells(args, driver, family, dtypes):
    """Expand the axes that apply to this family; keep the original SOC cell representation."""
    from itertools import product

    axes = {
        "num_features": args.num_features,
        "lmax": args.lmax,
        "workload": args.workloads,
        "dtype": dtypes,
    }
    if family != driver.O3_TP_FAMILY:
        axes["graph"] = args.graphs or [driver.CONV_DEFAULTS["graph"]]
    if family == driver.CONV_FAMILY:
        axes["layer"] = args.layers or [driver.CONV_DEFAULTS["layer"]]
    elif family == driver.O3_TP_FAMILY:
        axes.update(batch=args.batch or [4096], mul2=args.mul2 or [1], shared_weights=[args.shared_weights or False])
    elif family == driver.NOSOC_CONV_FAMILY:
        axes.update(lam_max=args.lam_max or [1], truncate=[args.truncate or False])
    cases = (None,)
    if family in driver.MODEL_CASES:
        cases = args.cases or (next(iter(driver.MODEL_CASES[family])),)
    if family not in driver.MODEL_CASES and getattr(args, "cases", None) is not None:
        raise ValueError("--cases does not apply to " + family)
    family_axes = {
        "layers": (driver.CONV_FAMILY,),
        "graphs": tuple(key for key in FAMILY_CELL_KEYS if key != driver.O3_TP_FAMILY),
        "batch": (driver.O3_TP_FAMILY,),
        "mul2": (driver.O3_TP_FAMILY,),
        "shared_weights": (driver.O3_TP_FAMILY,),
        "lam_max": (driver.NOSOC_CONV_FAMILY,),
        "truncate": (driver.NOSOC_CONV_FAMILY,),
    }
    for name, accepted in family_axes.items():
        if family not in accepted and getattr(args, name, None) is not None:
            raise ValueError("--{} does not apply to {}".format(name.replace("_", "-"), family))
    keys = FAMILY_CELL_KEYS[family]
    # Preserve execution order for legacy plans, including which cell is admitted first after failures.
    if family == driver.CONV_FAMILY:
        keys = ("graph", "layer", "num_features", "lmax", "dtype", "workload")
    cells = []
    for case in cases:
        defaults = (
            driver.CONV_DEFAULTS
            if family == driver.CONV_FAMILY
            else driver.conv_options(argparse.Namespace(family=family, case=case))
        )
        varying = dict(axes)
        for name in ("num_features", "lmax"):
            if varying[name] is None:
                varying[name] = [defaults[name]]
        if case is not None:
            varying["case"] = [case]
        for values in product(*(varying[name] for name in keys)):
            cell = dict(zip(keys, values))
            if family != driver.CONV_FAMILY:
                cell["family"] = family
            cells.append(cell)
    return cells


def make_plan(args):
    driver = load_driver()
    family = getattr(args, "family", driver.CONV_FAMILY)
    arms = {}
    for name in ARMS:
        root, manifest = Path(getattr(args, name + "_root")).resolve(), Path(getattr(args, name + "_manifest")).resolve()
        backend = getattr(args, name + "_backend")
        arms[name] = {
            "label": getattr(args, name + "_label") or backend,
            "backend": backend,
            "source_root": str(root),
            "manifest": str(manifest),
            "manifest_sha256": digest_file(manifest),
            "source": source_identity(json.loads(manifest.read_text())),
        }
    tuning = {"policy": "defaults"}
    if args.tune_cache is not None:
        tuning = tuning_section(args.tune_cache, driver)
        if args.gpu_type is None:
            args.gpu_type = tuning["gpu_type"]  # a frozen cache belongs to one GPU type
    if args.gpu_memory is not None and (args.gpu_type is None or args.gpu_memory <= 0):
        print("PLAN_REJECTED --gpu-memory needs --gpu-type and a positive size in GB", file=sys.stderr)
        return 2
    if args.predicted_infeasible is not None and args.gpu_type is None:
        print("PLAN_REJECTED --predicted-infeasible needs --gpu-type (the memory expectations are per GPU)", file=sys.stderr)
        return 2
    dtypes = args.dtypes
    if dtypes is None:  # roadmap 1.3: A100/H100 cells include float64
        dtypes = ["float32", "float64"] if args.gpu_type in FP64_GPUS else ["float32"]
    cells = plan_cells(args, driver, family, dtypes)
    memory = None
    if args.gpu_type is not None:
        memory, cells, problem = plan_memory(args, arms, cells, not args.informal)
        if problem is not None:
            print("PLAN_REJECTED " + problem, file=sys.stderr)
            return 2
    plan = {
        "schema": SCHEMA,
        "name": args.name or family,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "driver": str(DRIVER),
        "driver_sha256": digest_file(DRIVER),
        "device": args.device,
        "formal": not args.informal,
        "gpu_type": args.gpu_type,
        "protocol": {
            "pairs": args.pairs,
            "warmup": args.warmup,
            "blocks": args.blocks,
            "steps": args.steps,
            "seed": args.seed,
            "timeout": args.timeout,
            "jit_caches": args.jit_caches,
            "allow_external": args.allow_external,
        },
        "tuning": tuning,
        "memory": memory,
        "arms": arms,
        "cells": cells,
    }
    if family != driver.CONV_FAMILY:
        plan["family"] = family
    if tuning["policy"] == "frozen":
        tuning["expected"] = expected_tuning(plan, load_tune_cache(tuning["path"], driver), driver)
    validate_plan(plan, driver)
    driver.write_json(args.output, plan)
    summary = {"plan": str(args.output), "cells": len(cells), "formal": plan["formal"]}
    if memory is not None:
        counts = {}
        for record in memory["cells"].values():
            status = predicted(record, memory["gpu_memory_gb"])
            counts[status] = counts.get(status, 0) + 1
        summary.update(gpu_type=args.gpu_type, gpu_memory_gb=memory["gpu_memory_gb"], predicted=counts)
        if memory["dropped"]:
            summary["dropped"] = len(memory["dropped"])
        for identifier, record in sorted(memory["cells"].items()):
            if predicted(record, memory["gpu_memory_gb"]) == "INFEASIBLE":
                print(
                    "PREDICTED_INFEASIBLE {} on {} GB".format(identifier, gigabytes_text(memory["gpu_memory_gb"])),
                    file=sys.stderr,
                )
    if tuning["policy"] == "frozen":
        summary["tuning"] = tuning["path"]
    print(json.dumps(summary))
    return 0


def run_command(plan, arm_name, cell, output, python, probe=False, tensor_output=None):
    """The driver ``run`` invocation of one measurement."""
    arm, protocol = plan["arms"][arm_name], plan["protocol"]
    repetitions = PROBE if probe else protocol
    command = [python, plan["driver"], "run", "--source-root", arm["source_root"], "--manifest", arm["manifest"]]
    family = plan.get("family", "conv-uvu-soc")
    command += ["--family", family, "--backend", arm["backend"], "--device", plan["device"]]
    for key in FAMILY_CELL_KEYS[family]:
        flag, value = key.replace("_", "-"), cell[key]
        if isinstance(value, bool):
            command.append(("--" if value else "--no-") + flag)
        else:
            command += ["--" + flag, str(value)]
    for key in ("warmup", "blocks", "steps"):
        command += ["--" + key, str(repetitions[key])]
    command += ["--seed", str(protocol["seed"]), "--timeout", str(protocol["timeout"]), "--output", str(output)]
    command += ["--jit-caches", protocol["jit_caches"]]
    if tensor_output is not None:
        command += ["--tensor-output", str(tensor_output)]
    return command


def execute(command, log, env):
    """Run one controller step; its output goes to ``log``; returns the exit status."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        handle.write("$ " + " ".join(shlex.quote(part) for part in command) + "\n")
        handle.flush()
        return subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, env=env).returncode


def numerical_record(status, log, diagnostics):
    """``cell.json["numerical"]``: the probe's verdict with its error magnitudes (``compare-tensors --diagnostics``)."""
    record = {"status": status, "log": str(log)}
    if diagnostics.is_file():
        value = json.loads(diagnostics.read_text())
        record.update(diagnostics=str(diagnostics), failed_tensors=value.get("failed_tensors"), worst=value.get("worst"))
    return record


def infeasible(record, arms, phase):
    """Mark ``record`` (an informal cell) out of GPU memory with the per-arm evidence."""
    evidence = {name: dict(arms.get(name, {"status": "COMPLETED"}), phase=phase) for name in ARMS}
    record.update(status="INFEASIBLE", infeasible={"reason": "out_of_memory", "arms": evidence})
    record.setdefault("numerical", {"status": "NOT_EVALUATED"})
    record["performance"] = {"status": "NOT_EVALUATED"}
    return record


# What a report records about its cell and arm, in the order it is compared with the plan (`report_cell_error`).
REPORT_FIELDS = (
    "family",
    "workload",
    "dtype",
    "layer",
    "num_features",
    "lmax",
    "graph",
    "backend",
    "source tree_sha256",
)


def report_cell_error(plan, name, cell, report):
    """Why ``report`` is not a measurement of ``cell`` by arm ``name`` of ``plan`` (``None`` if it is).

    Compares what the driver recorded (the workload description with its problem and graph, ``report["conv"]`` and
    the source manifest) with the planned cell and arm, field by field: a report placed in, or attributed to, another
    cell or arm is invalid evidence, whatever its own consistency. `run_cell` checks every report it produced and
    ``collect.py`` every report it counts.
    """
    arm = plan["arms"][name]
    workload = report.get("workload") or {}
    problem = workload.get("problem") or {}
    recorded = {
        "family": workload.get("family"),
        "workload": workload.get("workload"),
        "dtype": workload.get("dtype"),
        "layer": problem.get("layer"),
        "num_features": problem.get("num_features"),
        "lmax": problem.get("lmax"),
        "graph": (workload.get("graph") or {}).get("name"),
        "backend": (report.get("conv") or {}).get("backend"),
        "source tree_sha256": (report.get("source") or {}).get("tree_sha256"),
    }
    family = plan.get("family", "conv-uvu-soc")
    planned = dict(cell, family=family, backend=arm["backend"])
    planned["source tree_sha256"] = (arm.get("source") or {}).get("tree_sha256")
    fields = REPORT_FIELDS
    if family != "conv-uvu-soc":
        fields = ("family", *FAMILY_CELL_KEYS[family], "backend", "source tree_sha256")
        recorded.update({field: problem.get(field) for field in FAMILY_CELL_KEYS[family] if field not in recorded})
    for field in fields:
        if recorded[field] is None or recorded[field] != planned[field]:
            return "the report's {} is {!r}, the planned cell {} of the {} arm ({}) has {!r}".format(
                field, recorded[field], cell_id(cell), name, arm["label"], planned[field]
            )
    return None


def check_report(plan, name, cell, report_path):
    """A run's report must be of the planned cell and arm (else the matrix stops: invalid evidence)."""
    problem = report_cell_error(plan, name, cell, json.loads(Path(report_path).read_text()))
    if problem is not None:
        raise MatrixAborted("{} of {}: {}".format(Path(report_path).parent.name, name, problem))


def check_applied(plan, name, cell, report_path):
    """A measured run of a frozen-tuning plan must have used the frozen configuration (else the matrix stops)."""
    if plan["tuning"]["policy"] != "frozen":
        return
    expected = (plan["tuning"].get("expected") or {}).get(cell_id(cell), {}).get(name)
    problem = applied_tuning_error(expected, json.loads(Path(report_path).read_text()).get("conv"))
    if problem is not None:
        raise MatrixAborted("{} of {}: {}".format(Path(report_path).parent.name, name, problem))


def run_cell(driver, plan, cell, folder, env, python, executor, experimental=()):
    """Numerical probe, alternating AB/BA pairs and their comparison for one cell; returns ``cell.json``."""
    folder.mkdir(parents=True)
    record = {
        "schema": SCHEMA,
        "cell_id": cell_id(cell),
        "cell": cell,
        "arms": {name: dict(plan["arms"][name]) for name in ARMS},
        "formal": plan["formal"],
        "experimental": sorted(experimental),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "RUNNING",
    }

    def failed(name, status, log, run_dir, what):
        """A failed measurement: out-of-memory evidence (informal plans go on) or an aborted matrix."""
        evidence = out_of_memory(log, run_dir)
        if evidence is None:
            raise MatrixAborted("{} of {} exited with {}".format(what, name, status))
        evidence["exit_status"] = status
        if plan["formal"]:
            record["out_of_memory"] = dict(evidence, arm=name, phase=what)
            raise MatrixAborted(
                "{} of {} ran out of GPU memory: formal plans must not contain infeasible cells".format(what, name)
            )
        return evidence

    try:
        reports, memory = {}, {}
        for name in ARMS:
            run_dir = folder / "numerical" / name
            log = folder / "logs" / ("numerical-" + name + ".log")
            command = run_command(plan, name, cell, run_dir, python, True, folder / "numerical" / (name + "-tensors.pt"))
            status = executor(command, log, env)
            if status != 0:
                memory[name] = failed(name, status, log, run_dir, "numerical probe")
                continue
            check_report(plan, name, cell, run_dir / "report.json")
            check_applied(plan, name, cell, run_dir / "report.json")
            reports[name] = str(run_dir / "report.json")
        if memory:
            return infeasible(record, memory, "numerical probe")
        diagnostics = folder / "compare-tensors-diagnostics.json"
        command = [python, plan["driver"], "compare-tensors", "--baseline", reports["baseline"]]
        command += ["--candidate", reports["candidate"], "--output", str(folder / "compare-tensors.json")]
        command += ["--diagnostics", str(diagnostics)]
        log = folder / "logs" / "compare-tensors.log"
        status = executor(command, log, env)
        if status == 0:
            record["numerical"] = dict(
                numerical_record("NUMERICAL_PASS", log, diagnostics), result=str(folder / "compare-tensors.json")
            )
        elif "AssertionError" in log.read_text():
            record["numerical"] = numerical_record("NUMERICAL_FAIL", log, diagnostics)
        else:
            raise MatrixAborted("compare-tensors could not evaluate the numerical probe (exit {})".format(status))
        pairs = []
        for index in range(plan["protocol"]["pairs"]):
            order = list(ARMS) if index % 2 == 0 else list(reversed(ARMS))
            pair = {"order": order}
            for name in order:
                run_dir = folder / "pairs" / "{}-{}".format(index, name)
                log = folder / "logs" / "pair-{}-{}.log".format(index, name)
                status = executor(run_command(plan, name, cell, run_dir, python), log, env)
                if status != 0:
                    evidence = failed(name, status, log, run_dir, "measurement of pair {}".format(index))
                    return infeasible(record, {name: evidence}, "pair {}".format(index))
                check_report(plan, name, cell, run_dir / "report.json")
                check_applied(plan, name, cell, run_dir / "report.json")
                pair[name] = str(run_dir / "report.json")
            pairs.append(pair)
        driver.write_json(folder / "pairs.json", {"pairs": pairs})
        record["pairs"] = str(folder / "pairs.json")
        if plan["formal"]:
            command = [python, plan["driver"], "compare-pairs", "--pairs", str(folder / "pairs.json")]
            command += ["--output", str(folder / "compare-pairs.json")]
            status = executor(command, folder / "logs" / "compare-pairs.log", env)
            if status not in (0, 1):
                raise MatrixAborted("compare-pairs rejected the evidence as invalid (exit {})".format(status))
            record["performance"] = {"status": "PERFORMANCE_PASS" if status == 0 else "PERFORMANCE_REJECTED"}
        else:
            record["performance"] = {"status": "NOT_FORMAL"}
        record["status"] = "COMPLETE"
    except MatrixAborted as error:
        record.update(status="ABORTED", error=str(error))
        raise
    finally:
        record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        driver.write_json(folder / "cell.json", record)
    return record


def admit(plan, args, environ):
    """GPU type, memory and tier checks of ``run``/``tune``: ``(experimental arms, None)`` or ``(None, problem)``."""
    problem = gpu_type_error(plan, args.gpu_type, getattr(args, "gpu_memory_mib", None))
    if problem is not None:
        return None, problem
    try:
        return arm_policy(plan, args.gpu_type, environ), None
    except ValueError as error:
        return None, str(error)


def run_matrix(args, executor=execute, environ=None):
    """Execute (or with ``--dry-run`` validate and print) a plan; ``environ`` defaults to ``os.environ``."""
    environ = os.environ if environ is None else environ
    driver = load_driver()
    plan = validate_plan(json.loads(args.plan.read_text()), driver)
    experimental, problem = admit(plan, args, environ)
    fastest = [plan["arms"][name]["label"] for name in ARMS if plan["arms"][name]["backend"] == "fastest"]
    if problem is None and fastest and plan["tuning"]["policy"] != "frozen":
        problem = (
            "the fastest arm ({}) selects its backend at the first call and writes the decision to TE3NN_TUNE_DIR, which "
            "a measured process must not do: tune the plan's cells (matrix.py tune), freeze them and plan with "
            "--tune-cache".format(", ".join(fastest))
        )
    if problem is not None:
        print("MATRIX_REJECTED " + problem, file=sys.stderr)
        return 2
    env = dict(environ)
    if plan["device"] == "cuda":
        env["GPU_TYPE"] = GPU_NAMES[args.gpu_type]  # the driver matches it against the CUDA device name
    python = args.python or sys.executable
    if args.dry_run:
        for cell in plan["cells"]:
            for name in ARMS:
                command = run_command(plan, name, cell, args.output / "cells" / cell_id(cell) / name, python)
                print(" ".join(shlex.quote(part) for part in command))
        summary = {"dry_run": True, "cells": len(plan["cells"]), "runs_per_cell": 2 + 2 * plan["protocol"]["pairs"]}
        if experimental:
            summary["experimental"] = experimental
        if plan["tuning"]["policy"] == "frozen":
            summary["tuning"] = plan["tuning"]["path"]
        print(json.dumps(summary))  # dry runs happen on the login node: the allocation is checked by the real run
        return 0
    problem = formal_environment_error(plan, environ)
    if problem is not None:  # fail before the first cell, not at its compare-pairs
        print("MATRIX_REJECTED " + problem, file=sys.stderr)
        return 2
    args.output.mkdir(parents=True, exist_ok=False)
    driver.write_json(args.output / "plan.json", plan)
    tuning = tuning_environment(plan, args.output, env, driver)
    state = {
        "schema": SCHEMA,
        "plan": str(args.plan.resolve()),
        "plan_sha256": digest_file(args.plan),
        "gpu_type": args.gpu_type,
        "tier": tier(args.gpu_type),
        "gpu_memory_mib": getattr(args, "gpu_memory_mib", None),
        "experimental": experimental,
        "tuning": tuning,
        "allocation": environ.get("SLURM_JOB_ID"),
        "hostname": os.uname().nodename,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "RUNNING",
        "cells": [],
    }
    driver.write_json(args.output / "matrix.json", state, replace=True)
    try:
        for cell in plan["cells"]:
            folder = args.output / "cells" / cell_id(cell)
            record = run_cell(driver, plan, cell, folder, env, python, executor, experimental)
            state["cells"].append(
                {"cell_id": record["cell_id"], "status": record["status"], "numerical": record["numerical"]["status"]}
            )
            state["cells"][-1]["performance"] = record["performance"]["status"]
            driver.write_json(args.output / "matrix.json", state, replace=True)
    except MatrixAborted as error:
        state.update(status="ABORTED", error=str(error), finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        driver.write_json(args.output / "matrix.json", state, replace=True)
        print("MATRIX_ABORTED " + str(error), file=sys.stderr)
        return 1
    state.update(status="COMPLETE", finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    driver.write_json(args.output / "matrix.json", state, replace=True)
    print(json.dumps({"matrix": str(args.output / "matrix.json"), "status": "COMPLETE", "cells": len(state["cells"])}))
    return 0


# --- tune, freeze-tune, stage-tune -----------------------------------------------------------------------------------


def run_key(run):
    """What a tuning run covers: its cell, backend and source tree."""
    return (run["cell_id"], run["backend"], run["manifest_sha256"])


def tuning_identity(report):
    """The GPU and stack of a tuning run's report, which a seeded tuning run must share (``None`` if unknown)."""
    runtime = report.get("runtime") or {}
    gpu = runtime.get("gpu") or {}
    if not gpu:
        return None
    return {
        "device": {key: gpu.get(key) for key in ("name", "capability", "total_memory")},
        "runtime": {key: runtime.get(key) for key in ("python", "torch", "cuda", "e3nn", "libraries")},
    }


def load_seed(path, driver):
    """The record of a previous tuning run to continue, also when it was interrupted (``RUNNING``) or ``PARTIAL``.

    Its cache is taken as it is on disk: an interrupted job may have written entries after its last record update,
    which only adds what that job tuned. Raises ``ValueError`` with the reason for anything else.
    """
    path = Path(path).resolve()
    manifest = path / TUNE_MANIFEST
    if not manifest.is_file():
        raise ValueError(
            "the seed {} has no {} (not a tuning run, or its job ended before its first record): tune without a "
            "seed".format(path, TUNE_MANIFEST)
        )
    try:
        record = json.loads(manifest.read_text())
    except ValueError as error:
        raise ValueError("the seed's {} is unreadable ({}): tune without a seed".format(manifest, error)) from None
    if record.get("schema") != SCHEMA or record.get("kind") != TUNE_KIND:
        raise ValueError("{} is not a tuning run (no {} of kind {})".format(path, TUNE_MANIFEST, TUNE_KIND))
    if record.get("status") not in ("COMPLETE", "PARTIAL", "RUNNING"):
        raise ValueError("the seed {} is {}: never continued".format(path, record.get("status")))
    if not (path / "cache").is_dir():
        raise ValueError("the seed {} has no cache directory".format(path))
    if record.get("status") == "RUNNING":
        print(
            "TUNE_SEED {} was interrupted: continuing after its {} recorded run(s)".format(path, len(record.get("runs", [])))
        )
    return path, record


def tune_matrix(args, executor=execute, environ=None):
    """Pre-tune a plan's cells: one short driver run per cell and tuned arm with ``TE3NN_TRITON_AUTOTUNE=1``.

    The runs share one tuning cache (``OUTPUT/cache``), so every problem, graph bucket, dtype, operator and gradient
    mode that the matrix measures is tuned exactly as it will be looked up. ``tune.json`` is written atomically before
    the first run and after every run (status ``RUNNING``), so an interrupted job keeps its progress; ``--seed``
    continues a previous run of the same GPU type (also an interrupted or ``PARTIAL`` one: its cache is copied, its
    completed runs are kept and not repeated), so the tuning of a large matrix accumulates over several jobs; a seed of
    another device model or stack stops tuning (``SEED_MISMATCH``, never frozen). A run is ``COMPLETED`` only if its
    Triton kernels used tuned tiles (``conv.triton_config`` sources) or, for ``fastest``, a decision reached the cache;
    otherwise ``UNTUNED``. Failed runs (out of memory included) are recorded and the others go on; ``tune.json`` ends
    ``COMPLETE`` when every run completed or ran out of memory. Not a measurement.
    """
    environ = os.environ if environ is None else environ
    driver = load_driver()
    plan = validate_plan(json.loads(args.plan.read_text()), driver)
    _, problem = admit(plan, args, environ)
    names = tuned_arms(plan, driver)
    if problem is None and not names:
        problem = "the plan has no arm that reads the tuning cache (backends {})".format("/".join(driver.TUNED_BACKENDS))
    seed, seed_path = None, getattr(args, "seed", None)
    if problem is None and seed_path is not None:
        try:
            seed_path, seed = load_seed(seed_path, driver)
        except ValueError as error:
            problem = str(error)
    if problem is None and seed is not None:
        if seed.get("gpu_type") != args.gpu_type:
            problem = "the seed {} was tuned on GPU_TYPE={}, not {}".format(seed_path, seed.get("gpu_type"), args.gpu_type)
        elif seed.get("allow_external") != plan["protocol"]["allow_external"]:
            problem = "the seed was tuned with {}={}, the plan has {}".format(
                ALLOW_EXTERNAL_VARIABLE, seed.get("allow_external"), plan["protocol"]["allow_external"]
            )
    if problem is not None:
        print("TUNE_REJECTED " + problem, file=sys.stderr)
        return 2
    python = args.python or sys.executable
    cache = args.output / "cache"
    env = dict(environ)
    if plan["device"] == "cuda":
        env["GPU_TYPE"] = GPU_NAMES[args.gpu_type]
    env.update(
        {AUTOTUNE_VARIABLE: "1", TUNE_DIR_VARIABLE: str(cache), ALLOW_EXTERNAL_VARIABLE: plan["protocol"]["allow_external"]}
    )
    env.pop(TUNE_DEVICE_VARIABLE, None)
    env[FASTEST_CACHE_VARIABLE] = "1"  # the fastest decisions must reach the cache that is frozen
    seeded = {run_key(run): run for run in (seed or {}).get("runs", []) if run["status"] in TUNE_RESULTS}
    jobs = [
        (cell, name)
        for cell in plan["cells"]
        for name in names
        if (cell_id(cell), plan["arms"][name]["backend"], plan["arms"][name]["manifest_sha256"]) not in seeded
    ]
    if args.dry_run:
        for cell, name in jobs:
            command = run_command(plan, name, cell, args.output / "runs" / cell_id(cell) / name, python, probe=True)
            print(" ".join(shlex.quote(part) for part in command))
        summary = {"dry_run": True, "tune_runs": len(jobs), AUTOTUNE_VARIABLE: "1"}
        if seed is not None:
            summary["seeded_runs"] = len(seeded)
        print(json.dumps(summary))
        return 0
    args.output.mkdir(parents=True, exist_ok=False)
    if seed is None:
        private_dir(cache)
    else:
        copy_cache(seed_path / "cache", cache)
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    runs, identity, mismatch = [], None if seed is None else seed.get("identity"), None

    def publish(status):
        """``tune.json`` of the current state, atomically replaced (an interrupted job keeps its progress)."""
        rerun = {run_key(run) for run in runs}
        kept = [run for run in (seed or {}).get("runs", []) if run_key(run) not in rerun]
        files = driver.tune_cache_files(cache)
        record = {
            "schema": SCHEMA,
            "kind": TUNE_KIND,
            "status": status,
            "plan": str(args.plan.resolve()),
            "plan_sha256": digest_file(args.plan),
            "driver_sha256": plan["driver_sha256"],
            "gpu_type": args.gpu_type,
            "device": None if identity is None else identity["device"],
            "runtime": None if identity is None else identity["runtime"],
            "identity": identity,
            "allocation": environ.get("SLURM_JOB_ID"),
            "hostname": os.uname().nodename,
            "autotune": "1",
            "allow_external": plan["protocol"]["allow_external"],
            "started": started,
            "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "runs": kept + runs,
            "files": files,
            "cache_sha256": driver.digest_json(files),
        }
        if seed is not None:
            record["seed"] = {
                "path": str(seed_path),
                "status": seed.get("status"),
                "cache_sha256": seed.get("cache_sha256"),
                "runs_kept": len(kept),
            }
        if mismatch is not None:
            record["seed_mismatch"] = mismatch
        driver.write_json(args.output / TUNE_MANIFEST, record, replace=True)
        return record

    publish("RUNNING")
    for cell, name in jobs:
        arm = plan["arms"][name]
        run_dir = args.output / "runs" / cell_id(cell) / name
        log = args.output / "logs" / "{}-{}.log".format(cell_id(cell), name)
        status = executor(run_command(plan, name, cell, run_dir, python, probe=True), log, env)
        entry = {
            "cell_id": cell_id(cell),
            "cell": cell,
            "arm": name,
            "label": arm["label"],
            "backend": arm["backend"],
            "manifest_sha256": arm["manifest_sha256"],
            "autotuner": any(
                candidate in json.loads(Path(arm["manifest"]).read_text()).get("files", {}) for candidate in AUTOTUNER_FILES
            ),
            "exit_status": status,
            "log": str(log),
            "tuned_by": str(args.output.resolve()),
        }
        report_path = run_dir / "report.json"
        if status == 0 and report_path.is_file():
            report = json.loads(report_path.read_text())
            conv = report.get("conv", {})
            entry.update(
                status="COMPLETED",
                report=str(report_path),
                report_sha256=digest_file(report_path),
                first_step_seconds=conv.get("first_step_seconds"),
                last_impl=conv.get("last_impl"),
                selected_backend=conv.get("selected_backend"),
                triton=conv.get("triton"),
                tuned_units=tuned_units(conv),
            )
            if arm["backend"] == "triton" and not entry["tuned_units"]:
                entry.update(
                    status="UNTUNED",
                    reason="no launch unit ran a tuned tile (executed {!r}; does the tree's autotuner honour {}=1?)".format(
                        conv.get("last_impl"), AUTOTUNE_VARIABLE
                    ),
                )
            elif arm["backend"] == "fastest" and not (cache / FASTEST_FILE).is_file():
                entry.update(status="UNTUNED", reason="backend=fastest wrote no decision ({})".format(FASTEST_FILE))
            elif arm["backend"] == "fastest" and conv.get("last_impl") == "triton" and not entry["tuned_units"]:
                entry.update(status="UNTUNED", reason="backend=fastest selected Triton kernels without tuned tiles")
            observed = tuning_identity(report)
            if identity is None:
                identity = observed
            elif observed is not None and observed != identity:
                mismatch = {"expected": identity, "observed": observed}
        else:
            evidence = out_of_memory(log, run_dir)
            entry.update(status="OUT_OF_MEMORY" if evidence else "FAILED", out_of_memory=evidence)
        runs.append(entry)
        print("TUNE_RUN {} {} {}".format(entry["cell_id"], arm["label"], entry["status"]))
        if mismatch is not None:
            print("TUNE_SEED_MISMATCH the seed was tuned on another device or stack: {}".format(json.dumps(mismatch)))
            break
        publish("RUNNING")
    combined = publish("RUNNING")["runs"]
    complete = all(run["status"] in TUNE_RESULTS for run in combined)
    status = "SEED_MISMATCH" if mismatch is not None else "COMPLETE" if complete else "PARTIAL"
    record = publish(status)
    summary = {"tune": str(args.output / TUNE_MANIFEST), "status": status, "runs": len(runs), "files": len(record["files"])}
    if seed is not None:
        summary["seeded_runs"] = record["seed"]["runs_kept"]
    print(json.dumps(summary))
    return 0 if status == "COMPLETE" else 2 if mismatch is not None else 1


def freeze_tune(args):
    """Copy a complete tuning run (``tune.json`` and its cache) to a new frozen location, never over anything."""
    driver = load_driver()
    source = args.tune_run.resolve()
    record = load_tune_cache(source, driver)
    problem = None
    if record["status"] == "SEED_MISMATCH":
        problem = "the tuning run is SEED_MISMATCH (its seed came from another device or stack): never frozen"
    elif record["status"] != "COMPLETE":
        problem = "the tuning run is {}: continue it (tune.sbatch with SEED={}) until it is COMPLETE".format(
            record["status"], source
        )
    elif record.get("device") is None or not any(run["status"] == "COMPLETED" for run in record["runs"]):
        problem = "the tuning run has no completed run (no device record)"
    elif not record["files"]:
        problem = "the tuning run's cache is empty: nothing was tuned"
    elif args.output.exists():
        problem = "refusing to overwrite {}".format(args.output)
    if problem is not None:
        print("FREEZE_REJECTED " + problem, file=sys.stderr)
        return 2
    args.output.mkdir(parents=True)
    copy_cache(source / "cache", args.output / "cache")
    frozen = dict(
        record,
        frozen_from=str(source),
        frozen_from_sha256=digest_file(source / TUNE_MANIFEST),
        frozen=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )
    driver.write_json(args.output / TUNE_MANIFEST, frozen)
    load_tune_cache(args.output, driver)
    print(json.dumps({"frozen": str(args.output), "cache_sha256": record["cache_sha256"], "files": len(record["files"])}))
    return 0


def stage_tune(args):
    """A private working copy of a frozen tuning cache (Nsight profiles); prints the variables to export."""
    driver = load_driver()
    source = args.tune_cache.resolve()
    try:
        tuning = tuning_section(source, driver)
    except ValueError as error:
        print("STAGE_REJECTED {}".format(error), file=sys.stderr)
        return 2
    if args.gpu_type is not None and tuning.get("gpu_type") != args.gpu_type:
        print(
            "STAGE_REJECTED the cache was tuned on GPU_TYPE={}, not {}".format(tuning.get("gpu_type"), args.gpu_type),
            file=sys.stderr,
        )
        return 2
    copy_cache(source / "cache", args.output / "cache")
    if driver.digest_json(driver.tune_cache_files(args.output / "cache")) != tuning["cache_sha256"]:
        raise ValueError("the staged tuning cache differs from the frozen one")
    print("{}=cache".format(AUTOTUNE_VARIABLE))
    print("{}={}".format(TUNE_DIR_VARIABLE, args.output / "cache"))
    print("{}={}".format(TUNE_DEVICE_VARIABLE, tuning.get("device_name") or ""))
    print("{}={}".format(ALLOW_EXTERNAL_VARIABLE, tuning.get("allow_external") or "0"))
    print("{}=1".format(FASTEST_CACHE_VARIABLE))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="write a validated plan (login node)")
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--name")
    plan.add_argument("--family", choices=tuple(FAMILY_CELL_KEYS), default="conv-uvu-soc")
    for name in ARMS:
        plan.add_argument("--{}-backend".format(name), required=True, choices=CONV_BACKENDS + ("oeq-nondet",))
        plan.add_argument("--{}-root".format(name), required=True, help="frozen source root (contains e3nn/)")
        plan.add_argument("--{}-manifest".format(name), required=True, help="its snapshot manifest")
        plan.add_argument("--{}-label".format(name), help="display name (default: the backend)")
    plan.add_argument("--layers", type=int, nargs="+")
    plan.add_argument("--num-features", type=int, nargs="+")
    plan.add_argument("--lmax", type=int, nargs="+")
    plan.add_argument("--graphs", nargs="+")
    plan.add_argument("--cases", "--case", nargs="+")
    plan.add_argument("--batch", type=int, nargs="+")
    plan.add_argument("--mul2", type=int, nargs="+")
    plan.add_argument("--shared-weights", action="store_true", default=None)
    plan.add_argument("--no-shared-weights", action="store_false", dest="shared_weights")
    plan.add_argument("--lam-max", type=int, nargs="+")
    plan.add_argument("--truncate", action="store_true", default=None)
    plan.add_argument("--no-truncate", action="store_false", dest="truncate")
    plan.add_argument("--workloads", nargs="+", default=["inference", "backward", "double-backward", "triple-backward"])
    plan.add_argument("--dtypes", nargs="+", help="default float32; float32 float64 with --gpu-type a100/h100 (roadmap 1.3)")
    plan.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    plan.add_argument("--pairs", type=int, default=FORMAL["pairs"])
    plan.add_argument("--warmup", type=int, default=FORMAL["warmup"])
    plan.add_argument("--blocks", type=int, default=FORMAL["blocks"])
    plan.add_argument("--steps", type=int, default=FORMAL["steps"])
    plan.add_argument("--seed", type=int, default=1729)
    plan.add_argument("--timeout", type=int, default=3600, help="seconds per measured process")
    plan.add_argument(
        "--jit-caches",
        choices=JIT_CACHES,
        default=JIT_CACHES[0],
        help="shared (default): the job's JIT caches, compiled once per job; isolated: every process compiles cold",
    )
    plan.add_argument("--informal", action="store_true", help="feasibility probe: no compare-pairs, never a gate")
    plan.add_argument("--gpu-type", choices=sorted(GPU_TYPES), help="the GPU the plan is for (dtypes, memory, tuning)")
    plan.add_argument("--gpu-memory", type=float, help="nominal GB of that GPU (default: its smallest variant)")
    plan.add_argument(
        "--predicted-infeasible",
        choices=PREDICTED_POLICIES,
        help="cells whose memory lower bound exceeds the GPU: refuse (default of formal plans), drop, keep (informal)",
    )
    plan.add_argument(
        "--tune-cache", type=Path, help="frozen tuning cache (freeze-tune output; a tuning run must be frozen first)"
    )
    plan.add_argument(
        "--allow-external",
        choices=("0", "1"),
        default="1",
        help="TE3NN_ALLOW_EXTERNAL of the measured processes: whether backend=fastest also considers Luna/OEq",
    )
    plan.set_defaults(func=make_plan)
    run = commands.add_parser("run", help="execute a plan inside one allocation")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--gpu-type", choices=sorted(GPU_TYPES), required=True)
    run.add_argument(
        "--gpu-memory-mib", type=int, help="the device's memory (nvidia-smi memory.total), checked against the plan"
    )
    run.add_argument("--python", help="interpreter for the driver (default: this one)")
    run.add_argument("--dry-run", action="store_true", help="validate the plan and print the measurement commands")
    run.set_defaults(func=run_matrix)
    tune = commands.add_parser("tune", help="pre-tune a plan's cells into a fresh tuning cache (GPU job)")
    tune.add_argument("--plan", type=Path, required=True)
    tune.add_argument("--output", type=Path, required=True)
    tune.add_argument("--gpu-type", choices=sorted(GPU_TYPES), required=True)
    tune.add_argument("--gpu-memory-mib", type=int, help="the device's memory, checked against the plan")
    tune.add_argument("--seed", type=Path, help="continue a previous tuning run or frozen cache of this GPU type")
    tune.add_argument("--python", help="interpreter for the driver (default: this one)")
    tune.add_argument("--dry-run", action="store_true", help="validate the plan and print the tuning runs")
    tune.set_defaults(func=tune_matrix)
    freeze = commands.add_parser("freeze-tune", help="copy a complete tuning run to a frozen location (login node)")
    freeze.add_argument("--tune-run", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.set_defaults(func=freeze_tune)
    stage = commands.add_parser("stage-tune", help="private working copy of a frozen tuning cache (Nsight)")
    stage.add_argument("--tune-cache", type=Path, required=True)
    stage.add_argument("--output", type=Path, required=True)
    stage.add_argument("--gpu-type", choices=sorted(GPU_TYPES))
    stage.set_defaults(func=stage_tune)
    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
