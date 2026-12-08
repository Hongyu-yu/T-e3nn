"""Triton S-form kernels on CPU under the Triton interpreter.

``TRITON_INTERPRET`` must be set before triton is imported, so the checks (``_triton_interpret_checks.py``) run in
subprocesses with ``TRITON_INTERPRET=1`` (and a temporary ``TE3NN_CACHE_DIR``); this module never assumes the variable
in the pytest process. The interpreter executes every program in Python, so the checks are split into shards that run
in parallel (``TE3NN_INTERPRET_SHARDS``, default 3). The checks cover float32 and float64 themselves and run once, in
the float64 session of the suite. Skipped without triton.
"""
import ast
import importlib.util
import json
import os
import subprocess
import sys
import time

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKS_FILE = os.path.join(HERE, "_triton_interpret_checks.py")
# Deadline for all shards together. The interpreter is CPU-bound Python (every program runs in numpy), so on shared CI
# or development machines a shard that takes ~60 s when idle can take 3x as long (observed: ~200 s at load 4-9); 300 s
# keeps such runs green. A genuine hang still fails: at the deadline every unfinished shard is killed and each of its
# checks fails with "timeout after ... s" / "no result". Three shards (``TE3NN_INTERPRET_SHARDS``) keep the idle time low.
TIMEOUT = float(os.environ.get("TE3NN_INTERPRET_TIMEOUT", "300"))

# approximate interpreter seconds per check (single core, measured), used to balance the shards
COST = {
    "ops_spingnn_layer1": 5,
    "ops_spingnn_layer2": 16,
    "ops_o3xo3": 10,
    "ops_mixed": 5,
    "ops_odd_channels": 5,
    "conv_spingnn_layer1": 15,
    "conv_spingnn_layer2": 27,
    "conv_o3xo3": 26,
    "conv_mixed": 12,
    "conv_odd_channels": 5,
    "partial_requires_grad": 4,
    "determinism": 10,
    "edge_cases": 15,
    "graph_argument": 4,
    "graph_in_place_edit": 3,
    "noncontiguous_and_expanded": 2,
    "cd_fusion_and_launches": 4,
    "dispatch_modes": 3,
    "fallback_and_dtypes": 1,
    "fast_path_bitwise": 14,
    "merged_vs_per_group": 9,
    "batched_gradients": 6,
}


def _check_names():
    with open(CHECKS_FILE, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    return [
        node.name[len("check_") :]
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("check_")
    ]


NAMES = _check_names()

pytestmark = pytest.mark.skipif(importlib.util.find_spec("triton") is None, reason="triton is not installed")


def _shards(names, count):
    """Greedy longest-first balancing of the estimated costs over ``count`` shards."""
    shards = [[] for _ in range(max(1, count))]
    loads = [0.0] * len(shards)
    for name in sorted(names, key=lambda n: -COST.get(n, 5)):
        i = loads.index(min(loads))
        shards[i].append(name)
        loads[i] += COST.get(name, 5)
    return [s for s in shards if s]


@pytest.fixture(scope="module")
def interpreter_results(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("triton-interpret")
    env = dict(os.environ, TRITON_INTERPRET="1", TE3NN_CACHE_DIR=str(tmp / "cache"), OMP_NUM_THREADS="1")
    procs = []
    for i, names in enumerate(_shards(NAMES, int(os.environ.get("TE3NN_INTERPRET_SHARDS", "3")))):
        out = str(tmp / f"shard{i}.json")
        command = [sys.executable, CHECKS_FILE, "--json", out] + names
        proc = subprocess.Popen(
            command, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True
        )
        procs.append((proc, out, names))
    deadline = time.time() + TIMEOUT
    results = {}
    for proc, out, names in procs:
        try:
            log, _ = proc.communicate(timeout=max(1.0, deadline - time.time()))
        except subprocess.TimeoutExpired:
            proc.kill()
            log, _ = proc.communicate()
            log = f"timeout after {TIMEOUT} s\n" + log
        data = {}
        if os.path.exists(out):
            with open(out, encoding="utf-8") as f:
                data = json.load(f)
        for name in names:
            results[name] = data.get(name, {"ok": False, "error": f"no result (exit code {proc.returncode})"})
            results[name]["log"] = log[-3000:]
    return results


def test_check_list():
    assert NAMES and set(COST) == set(NAMES), sorted(set(COST) ^ set(NAMES))


@pytest.mark.parametrize("name", NAMES)
def test_interpreter(name, request):
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("the interpreter checks cover float32 and float64 themselves (run in the float64 session)")
    result = request.getfixturevalue("interpreter_results")[name]
    assert result["ok"], "\n".join([result.get("error", ""), result.get("traceback", ""), result.get("log", "")])
