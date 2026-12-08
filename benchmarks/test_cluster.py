"""CPU contracts of the cluster tooling: shell conventions, the matrix controller and the evidence collector.

No test submits, allocates or touches a GPU: the matrix controller runs with a synthetic executor that writes
protocol-valid reports, and the formal ``compare-pairs`` gate of the real driver judges them.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

CLUSTER = Path(__file__).resolve().with_name("cluster")
SCRIPTS = sorted(CLUSTER.glob("*.sh")) + sorted(CLUSTER.glob("*.sbatch"))
SBATCH = sorted(CLUSTER.glob("*.sbatch"))
REPO = CLUSTER.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


matrix = load("te3nn_cluster_matrix", CLUSTER / "matrix.py")
collect = load("te3nn_cluster_collect", CLUSTER / "collect.py")
driver = matrix.load_driver()
UUID = "GPU-f142680b-8e8e-6e5c-5579-255a012bb587"


# Library caches of every test in this module live in a private temporary directory, never in ~/.cache (the tuning
# cache, backend="fastest" decisions, generated Triton sources, Triton and Inductor caches). Tests that need another
# location set it themselves (monkeypatch), which this session-level default never overrides afterwards.
PRIVATE_CACHES = {
    "TE3NN_TUNE_DIR": "tune",
    "TE3NN_CACHE_DIR": "te3nn",
    "TRITON_CACHE_DIR": "triton",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
}


@pytest.fixture(autouse=True, scope="session")
def private_library_caches(tmp_path_factory):
    root = tmp_path_factory.mktemp("library-caches")
    saved = {name: os.environ.get(name) for name in PRIVATE_CACHES}
    for name, folder in PRIVATE_CACHES.items():
        os.environ[name] = str(root / folder)
    yield root
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def test_library_caches_are_private(private_library_caches):
    for name, folder in PRIVATE_CACHES.items():
        assert os.environ[name] == str(private_library_caches / folder)


# --- shell scripts ------------------------------------------------------------------------------------------------


def test_cluster_files_exist():
    names = {path.name for path in CLUSTER.iterdir()}
    assert {"README.md", "setup_env.sh", "common.sh", "gpu_tests.sbatch", "bench_matrix.sbatch"} <= names
    assert {"nsight_profile.sbatch", "collect.py", "matrix.py", "preflight.py", "profile_conv.py", "tune.sbatch"} <= names


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.name)
def test_shell_scripts_parse(script):
    subprocess.run(["bash", "-n", str(script)], check=True)


def test_shell_scripts_pass_shellcheck():
    shellcheck = os.environ.get("SHELLCHECK") or shutil.which("shellcheck")
    if not shellcheck:
        pytest.skip("shellcheck is not installed (set SHELLCHECK=/path/to/shellcheck)")
    subprocess.run([shellcheck, "-x"] + [str(path) for path in SCRIPTS], check=True, cwd=str(REPO))


def sbatch_header(path):
    """``#SBATCH`` directives before the first command, as slurm_budget.py reads them."""
    header = []
    for line in path.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            break
        header.append(line)
    return [line.split(None, 1)[1] for line in header if line.startswith("#SBATCH")]


@pytest.mark.parametrize("script", SBATCH, ids=lambda path: path.name)
def test_sbatch_scripts_follow_the_spingnn_conventions(script):
    directives = sbatch_header(script)
    keys = [directive.split("=", 1)[0] for directive in directives]
    assert len(keys) == len(set(keys)), "duplicate directives"
    assert all(re.fullmatch(r"--[a-z-]+=\S+", directive) for directive in directives), "one canonical --key=value"
    values = dict(directive.split("=", 1) for directive in directives)
    hours, minutes, seconds = (int(part) for part in values["--time"].split(":"))
    assert 0 < hours * 3600 + minutes * 60 + seconds <= 6 * 3600  # slurm_budget.py per-job limit
    assert values["--gres"] == "gpu:1" and values["--nodes"] == "1" and values["--ntasks"] == "1"
    assert not {"--array", "--gpus", "--gpus-per-node", "--exclusive"} & set(keys)
    assert values["--output"].startswith("validation/results/") and values["--error"].startswith("validation/results/")
    text = script.read_text()
    commands = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    assert commands[0] == "set -Eeuo pipefail"
    assert 'REPO_ROOT="${SLURM_SUBMIT_DIR:-' in text and "benchmarks/cluster/common.sh" in text
    for forbidden in (r"\bgit\b", r"\bcurl\b", r"\bwget\b", r"pip install", r"\bsbatch\s"):
        assert not re.search(forbidden, "\n".join(commands)), "compute nodes have no network or git: " + forbidden


def test_common_environment_has_no_network_or_git():
    lines = [line for line in (CLUSTER / "common.sh").read_text().splitlines() if not line.lstrip().startswith("#")]
    assert not re.search(r"\bgit\b|\bcurl\b|\bwget\b|pip install", "\n".join(lines))


def source_common(tmp_path, gpu_type, rows, env=None, body="te3nn_check_gpu\n", gcc="echo /nonexistent/libstdc++.so.6"):
    """Source common.sh with fake gcc/nvidia-smi (which records its arguments); ``env`` values of None are unset."""
    checkout = tmp_path / "checkout"
    (checkout / "e3nn").mkdir(parents=True, exist_ok=True)
    (checkout / "e3nn" / "__init__.py").touch()
    cluster = checkout / "benchmarks" / "cluster"
    cluster.mkdir(parents=True, exist_ok=True)
    (cluster.parent / "tensor_product.py").touch()
    shutil.copyfile(CLUSTER / "common.sh", cluster / "common.sh")
    env_dir = tmp_path / "env"
    (env_dir / "bin").mkdir(parents=True, exist_ok=True)
    python = env_dir / "bin" / "python"
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    script = (
        "set -Eeuo pipefail\n"
        "gcc() { " + gcc + "; }\n"
        'nvidia-smi() { printf \'%s\\n\' "$*" >"$FAKE_ARGS"; printf \'%s\' "$FAKE_ROWS"; }\n'
        "source benchmarks/cluster/common.sh\n" + body + 'echo "NAME=$TE3NN_GPU_NAME CAPABILITY=$TE3NN_GPU_CAPABILITY '
        'TIER=$TE3NN_GPU_TIER TOOLKIT=$TE3NN_CUDA_TOOLKIT PY=$PY"\n'
        'echo "PATH=$PATH"\n'
    )
    environ = {"PATH": os.environ["PATH"], "TMPDIR": str(tmp_path), "TE3NN_BENCH_ENV": str(env_dir), "FAKE_ROWS": rows}
    environ["REPO_ROOT"] = str(checkout)
    environ["FAKE_ARGS"] = str(tmp_path / "nvidia-smi-args")
    if gpu_type is not None:
        environ["GPU_TYPE"] = gpu_type
    for key, value in (env or {}).items():
        if value is None:
            environ.pop(key, None)
        else:
            environ[key] = value
    return subprocess.run(["bash", "-c", script], cwd=checkout, env=environ, capture_output=True, text=True)


@pytest.mark.parametrize(
    "gpu_type,row,name",
    [
        ("4090", "NVIDIA GeForce RTX 4090, GPU-1, 8.9, 590.44.01, 24564 MiB, [N/A]\n", "4090"),
        ("5090", "NVIDIA GeForce RTX 5090, GPU-2, 12.0, 595.71.05, 32607 MiB, [N/A]\n", "5090"),
        ("h100", "NVIDIA H100 80GB HBM3, GPU-3, 9.0, 570.86.15, 81559 MiB, Disabled\n", "H100"),
        ("a100", "NVIDIA A100-SXM4-80GB, GPU-4, 8.0, 570.86.15, 81920 MiB, Disabled\n", "A100"),
        ("v100", "Tesla V100-SXM2-32GB, GPU-5, 7.0, 535.183.01, 32768 MiB, [N/A]\n", "V100"),
    ],
)
def test_common_environment_maps_gpu_types(tmp_path, gpu_type, row, name):
    result = source_common(tmp_path, gpu_type, row)
    assert result.returncode == 0, result.stderr
    assert "NAME={} ".format(name) in result.stdout and "COMPILE_CACHE job=" + str(tmp_path) in result.stdout


@pytest.mark.parametrize(
    "gpu_type,rows",
    [
        (None, "NVIDIA GeForce RTX 4090, GPU-1, 8.9, 590, 24564 MiB, [N/A]\n"),
        ("v100", "Tesla V100-SXM2-32GB, GPU-1, 7.5, 590\n"),
        ("v100", "NVIDIA GeForce RTX 4090, GPU-1, 8.9, 590, 24564 MiB, [N/A]\n"),
        ("4090", "NVIDIA H100 80GB HBM3, GPU-3, 9.0, 570\n"),
        ("4090", "NVIDIA GeForce RTX 4090, GPU-1, 8.9, 590\nNVIDIA GeForce RTX 4090, GPU-2, 8.9, 590\n"),
        ("5090", "NVIDIA GeForce RTX 5090, GPU-2, 8.9, 595\n"),
    ],
)
def test_common_environment_rejects_wrong_gpus(tmp_path, gpu_type, rows):
    result = source_common(tmp_path, gpu_type, rows)
    assert result.returncode != 0 and "NAME=" not in result.stdout


def test_common_environment_queries_only_the_visible_gpu(tmp_path):
    row = "NVIDIA GeForce RTX 5090, GPU-2, 12.0, 595.71.05, 32607 MiB, [N/A]\n"
    result = source_common(tmp_path, "5090", row, env={"CUDA_VISIBLE_DEVICES": "1"})
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "nvidia-smi-args").read_text().split()[:2] == ["-i", "1"] and "visible=1" in result.stdout
    assert "CUDA_DEVICE_ORDER" in (CLUSTER / "common.sh").read_text()  # CUDA and nvidia-smi agree on the index
    result = source_common(tmp_path, "5090", row, env={"CUDA_VISIBLE_DEVICES": ""})
    assert result.returncode == 2 and "hides every GPU" in result.stderr
    result = source_common(tmp_path, "5090", row)
    assert result.returncode == 0 and "-i" not in (tmp_path / "nvidia-smi-args").read_text().split()


def test_common_environment_validates_the_toolchain(tmp_path):
    row = "NVIDIA GeForce RTX 4090, GPU-1, 8.9, 590.44.01, 24564 MiB, [N/A]\n"
    result = source_common(tmp_path, "4090", row, env={"CUDA_HOME": str(tmp_path / "missing")})
    assert result.returncode == 2 and "is not a CUDA toolkit" in result.stderr
    result = source_common(tmp_path, "4090", row, env={"GCC_HOME": str(tmp_path / "missing")})
    assert result.returncode == 2 and "has no executable bin/gcc" in result.stderr
    toolkit = tmp_path / "cuda"
    (toolkit / "bin").mkdir(parents=True)
    (toolkit / "bin" / "nvcc").write_text("#!/bin/sh\necho 'Cuda compilation tools, release 12.8, V12.8.93'\n")
    (toolkit / "bin" / "nvcc").chmod(0o755)
    result = source_common(tmp_path, "4090", row, env={"CUDA_HOME": str(toolkit)})
    assert result.returncode == 0, result.stderr
    path = [line for line in result.stdout.splitlines() if line.startswith("PATH=")][0][5:].split(":")
    assert path.index(str(toolkit / "bin")) < path.index("/usr/bin") and "TOOLKIT=1" in result.stdout
    # The gcc failure branch is live: a failing compiler stops the job instead of passing silently.
    result = source_common(tmp_path, "4090", row, gcc="return 1")
    assert result.returncode == 2 and "gcc -print-file-name failed" in result.stderr
    if not os.path.exists("/data/app/cuda/12.8/bin/nvcc"):
        result = source_common(tmp_path, "4090", row, body='te3nn_require_toolkit "the luna arm"\n')
        assert result.returncode == 2 and "the luna arm needs a CUDA toolkit" in result.stderr


def test_common_environment_tier3_lane(tmp_path):
    row = "Tesla V100-SXM2-32GB, GPU-5, 7.0, 535.183.01, 32768 MiB, [N/A]\n"
    result = source_common(tmp_path, "v100", row, body="te3nn_check_gpu\nte3nn_check_backends codegen folded none\n")
    assert result.returncode == 0, result.stderr
    assert "TIER=3" in result.stdout and "CAPABILITY=7.0" in result.stdout
    for backend in ("luna", "oeq"):
        result = source_common(tmp_path, "v100", row, body="te3nn_check_backends {}\n".format(backend))
        assert result.returncode == 2 and "Tier-3: CC 7.0 < 8.0 (v100): {} needs".format(backend) in result.stderr
    result = source_common(tmp_path, "v100", row, body="te3nn_check_backends triton\n")
    assert result.returncode == 2 and "TE3NN_TRITON_ALLOW_SM70=1" in result.stderr
    result = source_common(tmp_path, "v100", row, env={"TE3NN_TRITON_ALLOW_SM70": "1"}, body="te3nn_check_backends triton\n")
    assert result.returncode == 0 and "EXPERIMENTAL triton on v100" in result.stdout
    result = source_common(
        tmp_path, "4090", "NVIDIA GeForce RTX 4090, GPU-1, 8.9, 590, 24564 MiB, [N/A]\n", body="te3nn_check_backends luna\n"
    )
    assert result.returncode == 0 and "TIER=1" in result.stdout
    # V100 needs another base torch (sm_70): its default overlay is the cu126 one.
    result = source_common(tmp_path, "v100", row, env={"TE3NN_BENCH_ENV": None})
    assert result.returncode == 2 and "validation/env/te3nn-bench-cu126/bin/python" in result.stderr


@pytest.mark.parametrize("script", [CLUSTER / "setup_env.sh"] + SBATCH, ids=lambda path: path.name)
def test_directly_executed_scripts_are_executable(script):
    assert os.stat(str(script)).st_mode & 0o111 == 0o111, "chmod +x " + script.name
    assert script.read_text().startswith("#!/usr/bin/env bash\n")


# --- setup_env.sh -----------------------------------------------------------------------------------------------


def fake_checkout(tmp_path):
    """A checkout copy with setup_env.sh and a fake base interpreter whose 'venv' step stops the script (exit 42)."""
    repo = tmp_path / "repo"
    (repo / "e3nn").mkdir(parents=True)
    (repo / "e3nn" / "__init__.py").write_text("")
    (repo / "benchmarks" / "cluster").mkdir(parents=True)
    shutil.copy2(str(CLUSTER / "setup_env.sh"), str(repo / "benchmarks" / "cluster" / "setup_env.sh"))
    base = tmp_path / "base"
    (base / "bin").mkdir(parents=True)
    (tmp_path / "base-site").mkdir()
    (tmp_path / "home").mkdir()
    python = base / "bin" / "python"
    python.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-" ]; then cat >/dev/null; echo "$FAKE_SITE"; exit 0; fi\n'
        'if [ "$1" = "-m" ] && [ "$2" = venv ]; then echo "FAKE_VENV $3"; exit 42; fi\n'
        "exit 0\n"
    )
    python.chmod(0o755)
    return repo, base


def run_setup(tmp_path, env_dir, rebuild=False, **extra):
    repo, base = tmp_path / "repo", tmp_path / "base"
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path / "home"), "TE3NN_BASE_ENV": str(base)}
    env.update(FAKE_SITE=str(tmp_path / "base-site"), TE3NN_BENCH_ENV=str(env_dir), TE3NN_BENCH_ADAPTERS="none")
    env.update(extra)
    if rebuild:
        env["TE3NN_BENCH_ENV_REBUILD"] = "1"
    script = repo / "benchmarks" / "cluster" / "setup_env.sh"
    return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=60)


def test_setup_env_refuses_dangerous_overlay_directories(tmp_path):
    repo, base = fake_checkout(tmp_path)
    for target in (repo, tmp_path, base, tmp_path / "home", Path("/"), repo / ".."):
        result = run_setup(tmp_path, target, rebuild=True)
        assert result.returncode == 2 and "is or contains" in result.stderr, (target, result.stderr)
    assert (repo / "e3nn" / "__init__.py").is_file() and (base / "bin" / "python").is_file()


def test_setup_env_only_removes_its_own_overlays(tmp_path):
    fake_checkout(tmp_path)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("not an overlay")
    result = run_setup(tmp_path, foreign)
    assert result.returncode == 2 and "already exists" in result.stderr
    result = run_setup(tmp_path, foreign, rebuild=True)
    assert result.returncode == 2 and "no .te3nn-bench-overlay" in result.stderr and (foreign / "keep.txt").is_file()
    (foreign / ".te3nn-bench-overlay").write_text("te3nn-bench-overlay\n/somewhere/else\n")
    result = run_setup(tmp_path, foreign, rebuild=True)
    assert result.returncode == 2 and "names another directory" in result.stderr and (foreign / "keep.txt").is_file()
    overlay = tmp_path / "envs" / "te3nn-bench-cu128"
    result = run_setup(tmp_path, overlay)
    assert result.returncode == 42 and "FAKE_VENV" in result.stdout  # the marker is written before the venv
    marker = (overlay / ".te3nn-bench-overlay").read_text().splitlines()
    assert marker[:2] == ["te3nn-bench-overlay", str(overlay)]
    (overlay / "stale.txt").write_text("old overlay content")
    result = run_setup(tmp_path, overlay, rebuild=True)
    assert result.returncode == 42 and "SETUP_STEP rebuild removing " + str(overlay) in result.stdout
    assert not (overlay / "stale.txt").exists() and (overlay / ".te3nn-bench-overlay").is_file()


def test_setup_env_base_knobs(tmp_path):
    fake_checkout(tmp_path)
    result = run_setup(tmp_path, tmp_path / "overlay", TE3NN_BASE_TORCH="2.11.0+cpu")
    assert result.returncode == 2 and "CUDA build of torch 2.11" in result.stderr
    result = run_setup(tmp_path, tmp_path / "overlay", TE3NN_BASE_ARCH="70")
    assert result.returncode == 2 and "must look like sm_70" in result.stderr
    result = run_setup(tmp_path, tmp_path / "overlay", TE3NN_BENCH_ADAPTERS="luna cueq")
    assert result.returncode == 2 and "takes luna, oeq or none" in result.stderr
    result = run_setup(tmp_path, tmp_path / "overlay", TE3NN_BASE_TORCH="2.11.0+cu126", TE3NN_BASE_ARCH="sm_70")
    assert result.returncode == 42 and "torch 2.11.0+cu126, CUDA 12.6, sm_70" in result.stdout
    text = (CLUSTER / "setup_env.sh").read_text()
    assert 'location == root / pkg / "__init__.py"' in text  # not merely "under the checkout"


# --- matrix controller ------------------------------------------------------------------------------------------


def frozen_tree(tmp_path, name):
    """A frozen tree with its manifest; trees named ``v1*`` have no kernel layer (the v1.0 release)."""
    root = tmp_path / name
    (root / "e3nn").mkdir(parents=True)
    for module in ["__init__"] + ["m{}".format(i) for i in range(20)]:
        (root / "e3nn" / (module + ".py")).write_text("value = {!r}\n".format(name))
    if not name.startswith("v1"):
        (root / "e3nn" / "kernels").mkdir()
        (root / "e3nn" / "kernels" / "__init__.py").write_text("kernels = True\n")
    files = driver.source_files(root)
    manifest = tmp_path / (name + "-manifest.json")
    driver.write_json(
        manifest,
        {
            "schema": 1,
            "root": str(root.resolve()),
            "head": "a" * 40,
            "files": files,
            "tree_sha256": driver.digest_json(files),
            "driver_sha256": driver.digest_file(matrix.DRIVER),
        },
    )
    return root, manifest


def make_plan(tmp_path, *extra, baseline="luna", candidate="triton", baseline_tree="p2", roots=None):
    roots = roots or {arm: frozen_tree(tmp_path, arm) for arm in ("v1", "p2")}
    path = tmp_path / "plan.json"
    argv = ["plan", "--output", str(path), "--baseline-backend", baseline, "--candidate-backend", candidate]
    argv += ["--baseline-root", str(roots[baseline_tree][0]), "--baseline-manifest", str(roots[baseline_tree][1])]
    argv += ["--candidate-root", str(roots["p2"][0]), "--candidate-manifest", str(roots["p2"][1])]
    assert matrix.main(argv + list(extra)) == 0
    return path, json.loads(path.read_text()), roots


def test_plans_are_validated_and_pin_the_driver(tmp_path):
    path, plan, roots = make_plan(
        tmp_path, "--workloads", "backward", "triple-backward", "--graphs", "spingnn-3408", "omat-768"
    )
    assert plan["driver"] == str(matrix.DRIVER) and plan["driver_sha256"] == driver.digest_file(matrix.DRIVER)
    assert plan["formal"] is True and plan["protocol"]["pairs"] == 5 and plan["protocol"]["steps"] == 200
    assert [matrix.cell_id(cell) for cell in plan["cells"]] == [
        "l1-u16-lmax2-spingnn-3408-backward-float32",
        "l1-u16-lmax2-spingnn-3408-triple-backward-float32",
        "l1-u16-lmax2-omat-768-backward-float32",
        "l1-u16-lmax2-omat-768-triple-backward-float32",
    ]
    assert matrix.validate_plan(plan, driver) is plan
    assert set(driver.CONV_BACKENDS) == {"codegen", "folded", "triton", "luna", "oeq", "fastest"}
    assert matrix.CONV_BACKENDS == driver.CONV_BACKENDS
    for mutate in (
        lambda p: p["arms"]["baseline"].update(backend="cueq"),
        lambda p: p["arms"]["candidate"].update(manifest=str(roots["v1"][1])),
        lambda p: p.update(driver_sha256="0" * 64),
        lambda p: p["protocol"].update(steps=10),
        lambda p: p.update(device="cpu"),
        lambda p: p["cells"].append(dict(p["cells"][0])),
        lambda p: p["cells"][0].update(graph="md-100k"),
        lambda p: p["cells"][0].update(extra=1),
        lambda p: p.update(cells=[]),
    ):
        broken = json.loads(path.read_text())
        mutate(broken)
        with pytest.raises((ValueError, KeyError)):
            matrix.validate_plan(broken, driver)
    informal = make_plan(tmp_path / "informal", "--informal", "--device", "cpu", "--warmup", "1", "--steps", "1")[1]
    assert informal["formal"] is False and informal["device"] == "cpu"


def synthetic_report(
    folder, backend, cell, seconds_per_step, gpu_bytes, serial, env=None, selected=None, triton=None, manifest=None
):
    """A report that satisfies the driver's formal ``validate_report`` (cf. test_tensor_product.paired_fixture).

    Like the driver, it records the tuning environment that the controller passed (``env``), the source manifest of
    its arm (``manifest``, the ``--manifest`` of the command) and the problem, graph and dtype of its cell.
    """
    folder.mkdir(parents=True)
    samples = [
        {
            "phase": phase,
            "VmRSS": 100,
            "VmHWM": 120,
            "gpu_bytes": gpu_bytes,
            "pid": serial,
            "start_ticks": 1000 + serial,
            "gpu_uuid": UUID,
        }
        for phase in ("cold", "steady")
    ]
    driver.write_json(folder / "samples.json", samples)
    files = {"e3nn/__init__.py": "a" * 64, **{"e3nn/file{}.py".format(i): "a" * 64 for i in range(20)}}
    source = {"files": files, "tree_sha256": driver.digest_json(files), "driver_sha256": "b" * 64}
    if manifest is not None:
        source = json.loads(Path(manifest).read_text())  # the driver records the validated manifest of its tree
    problem = {key: int(cell[key]) for key in ("layer", "num_features", "lmax", "lam_max", "mul2", "batch") if key in cell}
    problem.update({key: cell[key] for key in ("case", "truncate", "shared_weights") if key in cell})
    workload = {
        "family": cell["family"],
        "workload": cell["workload"],
        "dtype": cell["dtype"],
        "seed": cell["seed"],
        "problem": problem,
    }
    if "graph" in cell:
        workload["graph"] = {"name": cell["graph"]}
    report = {
        "schema": 1,
        "status": "RECORDED",
        "passed": False,
        "run_complete": True,
        "errors": [],
        "returncode": 0,
        "mode": "measure",
        "workload": workload,
        "workload_sha256": driver.digest_json(workload),
        "source": source,
        "driver_sha256": source["driver_sha256"],
        "measurement": {
            "sample_interval_seconds": 0.2,
            "sampler": "independent_parent_process",
            "tuning": driver.tuning_record(env or {}),
        },
        "numerical": {"finite": True},
        "runtime": {"gpu": {"uuid": UUID, "name": "NVIDIA GeForce RTX 4090"}},
        "allocation": "4242",
        "hostname": "o1",
        "warmup": 20,
        "process": {"pid": serial, "start_ticks": 1000 + serial},
        "pid": serial,
        "started_monotonic_ns": serial * 100,
        "finished_monotonic_ns": serial * 100 + 50,
        "setup_seconds": 3.0,
        "blocks": [{"steps": 200, "wall_seconds": 200 * seconds_per_step} for _ in range(5)],
        "steady_allocator": {"peak_allocated_bytes": gpu_bytes // 2, "peak_reserved_bytes": gpu_bytes // 2 + 1},
        "conv": {
            "backend": backend,
            "implementation": "synthetic",
            "last_impl": selected or backend,
            "selected_backend": selected,
            "triton": triton,
            "first_step_seconds": 9.0,
        },
        "memory": {
            "scope": "child_pid_and_uuid",
            "window": "post_setup_through_measurement",
            "samples_sha256": driver.digest_file(folder / "samples.json"),
            **{phase: driver.summarize_samples(samples, phase) for phase in ("cold", "steady")},
        },
    }
    driver.write_json(folder / "report.json", report)


def tile_file(cell):
    return "triton-{}-{}-{}-{}.json".format(cell["layer"], cell["num_features"], cell["lmax"], cell["dtype"])


def synthetic_triton(cell, backend, selected, env):
    """``conv.triton`` like the library reports it: the launch unit of the cell, ``tuned`` iff its tile is cached."""
    if backend not in driver.TUNED_BACKENDS:
        return None
    if (selected or backend) != "triton" or cell["family"] != driver.CONV_FAMILY:
        return {}
    tune_dir = Path(env.get("TE3NN_TUNE_DIR") or "/nonexistent")
    tuned = env.get("TE3NN_TRITON_AUTOTUNE") != "0" and (tune_dir / tile_file(cell)).is_file()
    unit = "a.{}.l{}lmax{}.{}".format(cell["dtype"], cell["layer"], cell["lmax"], cell["num_features"])
    return {"triton_config": {"ops": {"a": {"group:0": {"unit": unit, "source": "tuned" if tuned else "arch-default"}}}}}


class SyntheticCluster:
    """Executes controller commands without processes: runs write reports, comparisons call the real driver."""

    def __init__(self, timing, memory, fail=None, numerical="pass", selected=None, tuner=None):
        self.timing, self.memory, self.fail, self.numerical = timing, memory, fail, numerical
        self.selected = selected or {}  # backend -> what backend="fastest" selects
        self.tuner = tuner  # tuner(cell, backend, tune_dir, mode): the library writing the tuning cache
        self.commands, self.serial, self.environments = [], 0, []

    def __call__(self, command, log, env):
        self.commands.append(command)
        self.environments.append(dict(env))
        log.parent.mkdir(parents=True, exist_ok=True)
        value = {command[i]: command[i + 1] for i in range(3, len(command) - 1) if command[i].startswith("--")}
        if command[2] == "run":
            self.serial += 1
            cell = {"family": value["--family"], "seed": int(value["--seed"])}
            for key in matrix.FAMILY_CELL_KEYS[cell["family"]]:
                flag = "--" + key.replace("_", "-")
                cell[key] = flag in command if key in ("truncate", "shared_weights") else value[flag]
            if self.fail is not None and self.fail(cell, value):
                message = self.fail(cell, value)
                if message is True:
                    message = "RuntimeError: Child exited with status 1"
                Path(value["--output"]).mkdir(parents=True)  # the child's stderr, as the driver keeps it
                (Path(value["--output"]) / "stderr.log").write_text(message + "\n")
                log.write_text("RuntimeError: Child exited with status 1\n")
                return 2
            backend = value["--backend"]
            before = driver.tuning_record(env)
            if self.tuner is not None:
                self.tuner(cell, backend, Path(env["TE3NN_TUNE_DIR"]), env.get("TE3NN_TRITON_AUTOTUNE"))
            folder, selected = Path(value["--output"]), self.selected.get(backend)
            triton = synthetic_triton(cell, backend, selected, env)
            synthetic_report(
                folder,
                backend,
                cell,
                self.timing[backend],
                self.memory[backend],
                self.serial,
                env,
                selected,
                triton,
                value["--manifest"],
            )
            changed = driver.tuning_change(before, driver.tuning_record(env))  # the driver's own guard
            if changed is not None:
                (folder / "stderr.log").write_text("RuntimeError: " + changed + "\n")
                return 2
            return 0
        if command[2] == "compare-tensors":
            if self.numerical == "fail":
                worst = {"tensor": "d2/x", "normwise_rel_error": 3e-6, "max_abs_error": 2e-5, "mismatched": 4}
                worst.update(rtol=1.3e-6, atol=1e-5)
                driver.write_json(Path(value["--diagnostics"]), {"failed_tensors": ["d2/x"], "worst": worst})
                log.write_text("AssertionError: Tensor-likes are not close!\n")
                return 2
            if self.numerical == "invalid":
                log.write_text("ValueError: Numerical workload/runtime mismatch\n")
                return 2
            driver.write_json(Path(value["--output"]), {"status": "PASS"})
            return 0
        try:
            driver.compare_pairs(argparse.Namespace(pairs=Path(value["--pairs"]), output=Path(value["--output"])))
        except SystemExit as error:
            return int(error.code)
        except ValueError as error:
            log.write_text("ValueError: {}\n".format(error))
            return 2
        return 0


ALLOCATION = {"SLURM_JOB_ID": "4242"}  # formal plans run inside a Slurm allocation


def run_plan(tmp_path, plan_path, cluster, name="run", gpu_type="4090", environ=ALLOCATION):
    args = argparse.Namespace(plan=plan_path, output=tmp_path / name, gpu_type=gpu_type, python="python", dry_run=False)
    return matrix.run_matrix(args, executor=cluster, environ=dict(environ)), args.output


def only(mapping):
    """The single value of a one-entry mapping (gate summaries are keyed by arm label and manifest)."""
    assert len(mapping) == 1, sorted(mapping)
    return next(iter(mapping.values()))


def test_matrix_runs_alternating_pairs_and_collects_a_passing_luna_bar(tmp_path):
    plan_path, plan, _ = make_plan(tmp_path, "--workloads", "backward", "double-backward")
    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.8e-3}, {"luna": 1000, "triton": 1000})
    status, output = run_plan(tmp_path, plan_path, cluster)
    assert status == 0
    kinds = [
        (command[2], command[command.index("--backend") + 1] if "--backend" in command else None)
        for command in cluster.commands
    ]
    per_cell = [("run", "luna"), ("run", "triton"), ("compare-tensors", None)]
    per_cell += [("run", arm) for pair in range(5) for arm in (["luna", "triton"] if pair % 2 == 0 else ["triton", "luna"])]
    assert kinds == (per_cell + [("compare-pairs", None)]) * 2
    probe = cluster.commands[0]
    assert probe[probe.index("--steps") + 1] == "1" and "--tensor-output" in probe
    formal = cluster.commands[3]
    assert [formal[formal.index(key) + 1] for key in ("--warmup", "--blocks", "--steps")] == ["20", "5", "200"]
    state = json.loads((output / "matrix.json").read_text())
    assert state["status"] == "COMPLETE" and [cell["performance"] for cell in state["cells"]] == ["PERFORMANCE_PASS"] * 2
    cell = json.loads((output / "cells" / "l1-u16-lmax2-spingnn-3408-backward-float32" / "cell.json").read_text())
    assert cell["numerical"]["status"] == "NUMERICAL_PASS" and cell["status"] == "COMPLETE"
    pairs = json.loads((output / "cells" / cell["cell_id"] / "pairs.json").read_text())["pairs"]
    assert [pair["order"] for pair in pairs] == [["baseline", "candidate"], ["candidate", "baseline"]] * 2 + [
        ["baseline", "candidate"]
    ]
    collected = collect.collect_matrix([output], driver)
    assert [row["verdict"] for row in collected["rows"]] == ["PASS", "PASS"]
    row = collected["rows"][0]
    assert row["luna_bar"]["time_ratio"] == pytest.approx(0.8) and row["luna_bar"]["memory_ratio"] == 1.0
    assert row["metrics"]["candidate"]["median_step_seconds"] == pytest.approx(0.8e-3)
    assert row["metrics"]["baseline"]["median_first_step_seconds"] == 9.0 and row["primary"] is True
    subjects = collected["summary"]["4090"]["subjects"]
    manifest = plan["arms"]["candidate"]["manifest_sha256"][:12]
    assert list(subjects) == ["triton@{0} vs luna@{0}".format(manifest)]  # arms keyed by label and source manifest
    subject = only(subjects)
    assert subject["luna_bar_gate"] == "INCOMPLETE" and subject["primary_cells_passing"] == 2
    assert subject["primary_set_size"] == 2 * 3 * 3 * 3 * 4 and subject["primary_cells_excluded"] == 0
    result = tmp_path / "collected.json"
    table = tmp_path / "luna-bar.md"
    assert collect.main(["matrix", "--results", str(output), "--json", str(result), "--markdown", str(table)]) == 0
    assert json.loads(result.read_text())["rows"][0]["verdict"] == "PASS"
    text = table.read_text()
    assert "| 4090 | 1 | 16 | 2 | spingnn-3408 | backward | float32 | luna vs triton | 1 | 0.8 | 0.800 |" in text
    assert "| Luna bar | triton@{0} vs luna@{0} | INCOMPLETE | 2/216 | 0 | - |".format(manifest) in text
    with pytest.raises(FileExistsError):  # summaries never overwrite earlier evidence
        collect.main(["matrix", "--results", str(output), "--json", str(result)])


def test_luna_bar_fails_slow_or_memory_hungry_subjects(tmp_path):
    plan_path, _, _ = make_plan(tmp_path, "--workloads", "inference")
    status, output = run_plan(
        tmp_path, plan_path, SyntheticCluster({"luna": 1e-3, "triton": 1.2e-3}, {"luna": 1000, "triton": 1000})
    )
    assert status == 0
    row = collect.collect_matrix([output], driver)["rows"][0]
    assert (
        row["verdict"] == "FAIL" and row["luna_bar"]["failures"] == ["time"] and row["performance"] == "PERFORMANCE_REJECTED"
    )
    plan_path, _, _ = make_plan(tmp_path / "memory", "--workloads", "inference")
    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 1060})
    status, output = run_plan(tmp_path / "memory", plan_path, cluster)
    row = collect.collect_matrix([output], driver)["rows"][0]
    assert row["verdict"] == "FAIL" and row["luna_bar"]["failures"] == ["memory"]
    assert row["performance"] == "PERFORMANCE_REJECTED"  # 6% memory regression also fails compare-pairs
    assert only(collect.collect_matrix([output], driver)["summary"]["4090"]["subjects"])["luna_bar_gate"] == "FAIL"


def test_numerical_failures_are_retained_and_invalid_probes_abort(tmp_path):
    plan_path, _, _ = make_plan(tmp_path, "--workloads", "inference", "backward")
    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900}, numerical="fail")
    status, output = run_plan(tmp_path, plan_path, cluster)
    assert status == 0  # numerical mismatches do not stop the matrix
    collected = collect.collect_matrix([output], driver)
    rows = collected["rows"]
    assert [row["numerical"] for row in rows] == ["NUMERICAL_FAIL"] * 2
    # Performance verdicts never absorb the separate numerical acceptance; failures are listed on their own.
    assert [row["verdict"] for row in rows] == ["PASS"] * 2 and rows[0]["luna_bar"]["failures"] == []
    failures = collected["summary"]["4090"]["numerical_failures"]
    assert len(failures) == 2 and "worst d2/x: normwise 3.00e-06, max abs 2.00e-05, 4 element(s) outside" in failures[0]
    assert rows[0]["numerical_detail"]["worst"]["tensor"] == "d2/x"
    assert "Numerical failures on 4090 (separate acceptance): l1-u16-lmax2" in collect.markdown(collected)
    cell = json.loads((output / "cells" / rows[0]["cell_id"] / "cell.json").read_text())
    assert cell["numerical"]["failed_tensors"] == ["d2/x"] and cell["numerical"]["worst"]["max_abs_error"] == 2e-5
    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900}, numerical="invalid")
    status, output = run_plan(tmp_path, plan_path, cluster, name="invalid")
    assert status == 1 and json.loads((output / "matrix.json").read_text())["status"] == "ABORTED"
    assert len(cluster.commands) == 3  # nothing was measured after the unusable numerical record


def test_an_invalid_measurement_stops_the_whole_matrix(tmp_path):
    plan_path, plan, _ = make_plan(tmp_path, "--workloads", "inference", "backward", "double-backward")

    def crash(cell, value):
        return cell["workload"] == "backward" and value["--backend"] == "triton" and value["--steps"] == "200"

    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900}, fail=crash)
    status, output = run_plan(tmp_path, plan_path, cluster)
    assert status == 1
    state = json.loads((output / "matrix.json").read_text())
    assert state["status"] == "ABORTED" and "exited with 2" in state["error"] and len(state["cells"]) == 1
    aborted = json.loads((output / "cells" / matrix.cell_id(plan["cells"][1]) / "cell.json").read_text())
    assert aborted["status"] == "ABORTED"
    assert not (output / "cells" / matrix.cell_id(plan["cells"][2])).exists()
    rows = collect.collect_matrix([output], driver)["rows"]
    assert [row["verdict"] for row in rows] == ["PASS", "INVALID", "INCOMPLETE"]
    subject = only(collect.collect_matrix([output], driver)["summary"]["4090"]["subjects"])
    assert subject["luna_bar_gate"] == "FAIL" and len(subject["failing_primary"]) == 2


def test_collect_rejects_reports_of_the_wrong_backend(tmp_path):
    plan_path, plan, _ = make_plan(tmp_path, "--workloads", "inference")
    status, output = run_plan(
        tmp_path, plan_path, SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1, "triton": 1})
    )
    assert status == 0
    report_path = output / "cells" / matrix.cell_id(plan["cells"][0]) / "pairs" / "2-candidate" / "report.json"
    report = json.loads(report_path.read_text())
    report["conv"]["backend"] = "folded"
    report_path.write_text(json.dumps(report))
    row = collect.collect_matrix([output], driver)["rows"][0]
    assert row["verdict"] == "INVALID" and "folded" in row["reason"]


def test_informal_plans_are_never_gates_and_comparisons_without_luna_have_no_bar(tmp_path):
    plan_path, _, _ = make_plan(tmp_path, "--workloads", "inference", "--informal", "--pairs", "1", "--steps", "2")
    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900})
    status, output = run_plan(tmp_path, plan_path, cluster)
    assert status == 0 and "compare-pairs" not in [command[2] for command in cluster.commands]
    collected = collect.collect_matrix([output], driver)
    assert collected["rows"][0]["verdict"] == "NOT_FORMAL" and collected["summary"]["4090"]["subjects"] == {}
    plan_path, _, _ = make_plan(tmp_path / "v1", "--workloads", "inference", baseline="codegen", candidate="triton")
    cluster = SyntheticCluster({"codegen": 1e-3, "triton": 0.5e-3}, {"codegen": 1000, "triton": 900})
    status, output = run_plan(tmp_path / "v1", plan_path, cluster)
    row = collect.collect_matrix([output], driver)["rows"][0]
    assert row["verdict"] == "NO_BAR" and row["performance"] == "PERFORMANCE_PASS"


def test_matrix_dry_run_prints_the_measurement_commands(tmp_path, capsys):
    plan_path, plan, _ = make_plan(tmp_path, "--workloads", "inference")
    assert json.loads(capsys.readouterr().out) == {"plan": str(plan_path), "cells": 1, "formal": True}
    argv = ["run", "--plan", str(plan_path), "--output", str(tmp_path / "dry"), "--gpu-type", "h100", "--dry-run"]
    assert matrix.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and "--backend luna" in lines[0] and "--backend triton" in lines[1]
    assert json.loads(lines[2]) == {"dry_run": True, "cells": 1, "runs_per_cell": 12}
    assert not (tmp_path / "dry").exists()
    assert {key: matrix.GPU_NAMES[key] for key in ("4090", "5090", "h100", "a100")} == {
        "4090": "4090",
        "5090": "5090",
        "h100": "H100",
        "a100": "A100",
    }
    assert matrix.GPU_NAMES["v100"] == "V100|V100S" and matrix.GPU_NAMES["h20"] == "H20"
    assert set(matrix.GPU_CAPABILITIES) == set(matrix.GPU_NAMES) and matrix.GPU_CAPABILITIES["v100"] == (7, 0)


def test_plans_pin_the_cache_policy_and_the_arm_sources(tmp_path, capsys):
    path, plan, roots = make_plan(tmp_path, "--workloads", "inference", baseline="codegen", baseline_tree="v1")
    assert plan["protocol"]["jit_caches"] == "shared"
    assert plan["arms"]["baseline"]["source"]["kernel_layer"] is False  # the v1.0 tree: no e3nn/kernels
    assert plan["arms"]["candidate"]["source"] == {
        "head": "a" * 40,
        "tree_sha256": json.loads(roots["p2"][1].read_text())["tree_sha256"],
        "kernel_layer": True,
    }
    for mutate in (
        lambda p: p["protocol"].update(jit_caches="global"),
        lambda p: p["arms"]["candidate"]["source"].update(kernel_layer=False),
    ):
        broken = json.loads(path.read_text())
        mutate(broken)
        with pytest.raises(ValueError):
            matrix.validate_plan(broken, driver)
    isolated = make_plan(tmp_path / "isolated", "--workloads", "inference", "--jit-caches", "isolated")[0]
    capsys.readouterr()
    argv = ["run", "--plan", str(isolated), "--output", str(tmp_path / "dry"), "--gpu-type", "4090", "--dry-run"]
    assert matrix.main(argv) == 0
    assert all("--jit-caches isolated" in line for line in capsys.readouterr().out.splitlines()[:2])


def test_formal_plans_fail_fast_without_an_allocation(tmp_path, capsys):
    plan_path, _, _ = make_plan(tmp_path, "--workloads", "inference")
    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900})
    status, output = run_plan(tmp_path, plan_path, cluster, environ={})
    assert status == 2 and cluster.commands == [] and not output.exists()
    assert "needs a Slurm allocation" in capsys.readouterr().err
    informal, _, _ = make_plan(tmp_path / "informal", "--workloads", "inference", "--informal", "--pairs", "1")
    status, output = run_plan(tmp_path, informal, cluster, name="workstation", environ={})
    assert status == 0 and json.loads((output / "matrix.json").read_text())["allocation"] is None


def test_tier3_gpus_run_only_codegen_and_folded_arms(tmp_path, capsys):
    v100 = dict(ALLOCATION)
    plan_path, _, _ = make_plan(tmp_path, "--workloads", "inference")  # luna vs triton
    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900})
    status, output = run_plan(tmp_path, plan_path, cluster, gpu_type="v100", environ=v100)
    assert status == 2 and cluster.commands == [] and not output.exists()
    assert "Tier-3: CC 7.0 < 8.0 (v100)" in capsys.readouterr().err
    args = argparse.Namespace(plan=plan_path, output=tmp_path / "dry", gpu_type="v100", python="python", dry_run=True)
    assert matrix.run_matrix(args, environ=v100) == 2  # dry runs apply the same rule
    fallback, _, roots = make_plan(
        tmp_path / "plan-fallback", "--workloads", "inference", baseline="codegen", candidate="folded"
    )
    cluster = SyntheticCluster({"codegen": 1e-3, "folded": 0.5e-3}, {"codegen": 1000, "folded": 900})
    status, output = run_plan(tmp_path, fallback, cluster, name="fallback", gpu_type="v100", environ=v100)
    assert status == 0 and json.loads((output / "matrix.json").read_text())["tier"] == 3
    collected = collect.collect_matrix([output], driver)
    assert collected["rows"][0]["verdict"] == "NO_BAR" and collected["summary"]["v100"]["tier"] == 3
    assert collected["summary"]["v100"]["gates"].startswith("not applicable")
    triton, _, _ = make_plan(tmp_path / "plan-triton", "--workloads", "inference", baseline="folded", roots=roots)
    cluster = SyntheticCluster({"folded": 1e-3, "triton": 0.5e-3}, {"folded": 1000, "triton": 900})
    assert run_plan(tmp_path, triton, cluster, name="refused", gpu_type="v100", environ=v100)[0] == 2
    status, output = run_plan(
        tmp_path, triton, cluster, name="experimental", gpu_type="v100", environ=dict(v100, TE3NN_TRITON_ALLOW_SM70="1")
    )
    assert status == 0 and json.loads((output / "matrix.json").read_text())["experimental"] == ["candidate"]
    cell = json.loads(next((output / "cells").glob("*/cell.json")).read_text())
    assert cell["experimental"] == ["candidate"]
    row = collect.collect_matrix([output], driver)["rows"][0]
    assert row["verdict"] == "EXPERIMENTAL" and row["experimental"] == ["candidate"]
    assert "| EXPERIMENTAL" in collect.markdown(collect.collect_matrix([output], driver))


OOM = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 16.47 GiB. GPU 0 has a total capacity of 23.53 GiB"


def test_feasibility_plans_record_out_of_memory_cells_and_go_on(tmp_path):
    plan_path, plan, _ = make_plan(
        tmp_path, "--workloads", "inference", "--graphs", "spingnn-3408", "md-10k", "--informal", "--pairs", "1"
    )

    def luna_oom(cell, value):
        return OOM if cell["graph"] == "md-10k" and value["--backend"] == "luna" else None

    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900}, fail=luna_oom)
    status, output = run_plan(tmp_path, plan_path, cluster)
    assert status == 0
    state = json.loads((output / "matrix.json").read_text())
    assert state["status"] == "COMPLETE" and [cell["status"] for cell in state["cells"]] == ["COMPLETE", "INFEASIBLE"]
    cell = json.loads((output / "cells" / matrix.cell_id(plan["cells"][1]) / "cell.json").read_text())
    arms = cell["infeasible"]["arms"]
    assert arms["baseline"]["status"] == "OUT_OF_MEMORY" and arms["baseline"]["line"] == OOM
    assert arms["baseline"]["log"].endswith("numerical/baseline/stderr.log") and arms["candidate"]["status"] == "COMPLETED"
    assert cell["performance"]["status"] == "NOT_EVALUATED"
    rows = collect.collect_matrix([output], driver)["rows"]
    assert [row["verdict"] for row in rows] == ["NOT_FORMAL", "INFEASIBLE"]
    assert rows[1]["reason"] == "luna out of GPU memory" and "(luna out of GPU memory)" in collect.markdown(
        collect.collect_matrix([output], driver)
    )
    Path(arms["baseline"]["log"]).write_text("edited\n")  # evidence is re-verified at collection
    assert collect.collect_matrix([output], driver)["rows"][1]["verdict"] == "INVALID"


def test_formal_plans_stop_at_out_of_memory_with_the_evidence(tmp_path):
    plan_path, plan, _ = make_plan(tmp_path, "--workloads", "inference", "backward")

    def triton_oom(cell, value):
        return OOM if cell["workload"] == "backward" and value["--backend"] == "triton" and value["--steps"] == "200" else None

    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900}, fail=triton_oom)
    status, output = run_plan(tmp_path, plan_path, cluster)
    assert status == 1
    state = json.loads((output / "matrix.json").read_text())
    assert state["status"] == "ABORTED" and "ran out of GPU memory" in state["error"]
    cell = json.loads((output / "cells" / matrix.cell_id(plan["cells"][1]) / "cell.json").read_text())
    assert cell["status"] == "ABORTED" and cell["out_of_memory"]["arm"] == "candidate"
    collected = collect.collect_matrix([output], driver)
    assert [row["verdict"] for row in collected["rows"]] == ["PASS", "INFEASIBLE"]
    gate = only(collected["summary"]["4090"]["subjects"])
    assert gate["luna_bar_gate"] == "FAIL"  # the subject needs more memory than Luna: never an exclusion
    assert gate["failing_primary"] == [matrix.cell_id(plan["cells"][1]) + " (INFEASIBLE: subject out of memory)"]


def small_primary_set(monkeypatch):
    monkeypatch.setitem(collect.PRIMARY, "layer", (1,))
    monkeypatch.setitem(collect.PRIMARY, "num_features", (16,))
    monkeypatch.setitem(collect.PRIMARY, "lmax", (2,))
    monkeypatch.setitem(collect.PRIMARY, "graph", ("spingnn-3408", "md-10k"))
    monkeypatch.setitem(collect.PRIMARY, "workload", ("inference",))


@pytest.mark.parametrize("oom_backend,gate", [("luna", "PASS"), ("triton", "FAIL")])
def test_gates_exclude_cells_only_when_the_reference_is_infeasible(tmp_path, monkeypatch, oom_backend, gate):
    small_primary_set(monkeypatch)
    feasibility, _, roots = make_plan(
        tmp_path, "--workloads", "inference", "--graphs", "spingnn-3408", "md-10k", "--informal", "--pairs", "1"
    )

    def oom(cell, value):
        return OOM if cell["graph"] == "md-10k" and value["--backend"] == oom_backend else None

    timing, memory = {"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900}
    assert run_plan(tmp_path, feasibility, SyntheticCluster(timing, memory, fail=oom), name="feasibility")[0] == 0
    formal, _, _ = make_plan(tmp_path / "plan-formal", "--workloads", "inference", roots=roots)
    assert run_plan(tmp_path, formal, SyntheticCluster(timing, memory), name="formal")[0] == 0
    summary = collect.collect_matrix([tmp_path / "feasibility", tmp_path / "formal"], driver)["summary"]["4090"]
    entry = only(summary["subjects"])
    assert entry["luna_bar_gate"] == gate and entry["primary_set_size"] == 2 and entry["primary_cells_passing"] == 1
    assert len(summary["infeasible"]) == 1
    if gate == "PASS":
        assert entry["primary_cells_excluded"] == 1 and "luna out of memory" in entry["excluded_primary"][0]
    else:
        assert entry["primary_cells_excluded"] == 0 and "subject out of memory" in entry["failing_primary"][0]


def test_p2_operator_gate_against_v1(tmp_path, monkeypatch):
    small_primary_set(monkeypatch)
    plan_path, plan, roots = make_plan(
        tmp_path, "--workloads", "inference", "--graphs", "spingnn-3408", "md-10k", baseline="codegen", baseline_tree="v1"
    )
    cluster = SyntheticCluster({"codegen": 1e-3, "triton": 0.5e-3}, {"codegen": 1000, "triton": 900})
    status, output = run_plan(tmp_path, plan_path, cluster)
    assert status == 0
    collected = collect.collect_matrix([output], driver)
    assert [row["operator_gate"]["status"] for row in collected["rows"]] == ["OPERATOR_PASS"] * 2
    assert [row["verdict"] for row in collected["rows"]] == ["NO_BAR"] * 2  # no Luna arm: no Luna bar
    entry = only(collected["summary"]["4090"]["operator_gates"])
    assert entry["operator_gate"] == "PASS" and entry["primary_cells_passing"] == 2 and entry["numerical_pass"] == 2
    assert entry["baseline"].startswith("codegen@" + plan["arms"]["baseline"]["manifest_sha256"][:12])
    assert "| P2 operator vs v1.0 |" in collect.markdown(collected)
    # 4% more GPU memory than v1.0 still passes compare-pairs (<= 5% regressions) but fails G3 (not above v1.0).
    hungry, _, _ = make_plan(
        tmp_path / "plan-hungry", "--workloads", "inference", baseline="codegen", baseline_tree="v1", roots=roots
    )
    cluster = SyntheticCluster({"codegen": 1e-3, "triton": 0.5e-3}, {"codegen": 1000, "triton": 1040})
    status, output = run_plan(tmp_path, hungry, cluster, name="hungry")
    row = collect.collect_matrix([output], driver)["rows"][0]
    assert row["performance"] == "PERFORMANCE_PASS" and row["operator_gate"]["failures"] == ["memory"]
    assert only(collect.collect_matrix([output], driver)["summary"]["4090"]["operator_gates"])["operator_gate"] == "FAIL"


def test_out_of_memory_patterns_agree():
    assert matrix.OUT_OF_MEMORY.pattern == collect.OUT_OF_MEMORY.pattern
    assert matrix.OUT_OF_MEMORY.flags == collect.OUT_OF_MEMORY.flags
    host = "RuntimeError: [enforce fail at alloc_cpu.cpp:121] DefaultCPUAllocator: can't allocate memory: 35 GB"
    for line in (OOM, "RuntimeError: CUDA error: out of memory", "CUDA_ERROR_OUT_OF_MEMORY", host):
        assert matrix.OUT_OF_MEMORY.search(line)
    for line in ("RuntimeError: Child exited with status 1", "UserWarning: this may run out of memory"):
        assert not matrix.OUT_OF_MEMORY.search(line)


def test_only_the_final_error_counts_as_out_of_memory(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    log = tmp_path / "controller.log"
    log.write_text("RuntimeError: Child exited with status 2\n")
    (run_dir / "stderr.log").write_text(OOM + "\n" + "\n".join("  frame {}".format(i) for i in range(10)) + "\nKeyError: x\n")
    assert matrix.out_of_memory(log, run_dir) is None  # an earlier OOM message, but another error stopped the run
    (run_dir / "stderr.log").write_text("Traceback (most recent call last):\n  frame\n" + OOM + "\n")
    evidence = matrix.out_of_memory(log, run_dir)
    assert evidence["line"] == OOM and evidence["log"] == str(run_dir / "stderr.log")


# --- Nsight, JUnit and preflight helpers --------------------------------------------------------------------------


def test_ncu_and_nsys_summaries(tmp_path):
    header = ["ID", "Kernel Name", "gpu__time_duration.sum", "launch__registers_per_thread"]
    header += ["sm__warps_active.avg.pct_of_peak_sustained_active", "smsp__thread_inst_executed_per_inst_executed.ratio"]
    header += ["dram__bytes_read.sum", "dram__bytes_write.sum", "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"]
    header += ["smsp__sass_inst_executed_op_local_ld.sum"]
    units = ["", "", "usecond", "register/thread", "%", "", "byte", "byte", "inst", "inst"]
    rows = [
        ["0", "uvu_conv_fwd", "10", "64", "50", "16", "1,000", "0", "100", "0"],
        ["1", "uvu_conv_bwd", "30", "128", "25", "32", "3,000", "1000", "300", "4"],
    ]
    path = tmp_path / "ncu.csv"
    path.write_text("\n".join(",".join('"{}"'.format(value) for value in row) for row in [header, units] + rows) + "\n")
    summary = collect.summarize_ncu(path)
    assert summary["kernels"] == 2 and summary["gpu_seconds"] == pytest.approx(40e-6)
    assert summary["H1_achieved_occupancy_pct"] == pytest.approx((10 * 50 + 30 * 25) / 40)
    assert summary["H1_lane_utilization"] == pytest.approx((10 * 0.5 + 30 * 1.0) / 40)
    assert summary["H1_max_registers_per_thread"] == 128 and summary["H1_local_spill_instructions"] == 4
    assert summary["H2_flops"] == 800 and summary["H3_H4_dram_bytes"] == 5000
    nsys = tmp_path / "nsys_cuda_gpu_kern_sum.csv"
    nsys.write_text(
        "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"
        '75.0,"3,000",3,1000,1000,900,1100,100,uvu_conv_bwd\n25.0,1000,1,1000,1000,1000,1000,0,uvu_conv_fwd\n'
    )
    assert collect.summarize_nsys(nsys, 2) == {
        "distinct_kernels": 2,
        "launches_per_step": 2.0,
        "gpu_kernel_seconds_per_step": pytest.approx(2e-6),
        "mean_kernel_seconds": pytest.approx(1e-6),
    }
    output = tmp_path / "summary.json"
    assert collect.main(["ncu", "--report", "luna=" + str(path), "--json", str(output)]) == 0
    assert json.loads(output.read_text())["luna"]["kernels"] == 2
    with pytest.raises(ValueError):
        collect.parse_reports(["luna"])


def junit_report(path, cases):
    """A pytest-style JUnit report; ``cases`` are ``(classname, skipped)``."""
    body = "".join(
        '<testcase classname="{}" name="test_{}" time="0.1">{}</testcase>'.format(
            name, index, '<skipped type="pytest.skip" message="needs a CUDA GPU"/>' if skipped else ""
        )
        for index, (name, skipped) in enumerate(cases)
    )
    skipped = sum(1 for _, flag in cases if flag)
    path.write_text(
        '<?xml version="1.0"?><testsuites><testsuite name="pytest" tests="{}" skipped="{}" failures="0" errors="0">'
        "{}</testsuite></testsuites>".format(len(cases), skipped, body)
    )
    return path


GPU_CASE = "tests.kernels.triton_gpu_test"
CPU_CASE = "tests.kernels.triton_interpret_test"


@pytest.mark.parametrize(
    "cases,required,status",
    [
        ([(GPU_CASE, False), (CPU_CASE, False)], 1, 0),
        ([(GPU_CASE, True), (GPU_CASE, True), (CPU_CASE, False), (CPU_CASE, False)], 1, 1),  # CPU tests alone: FAIL
        ([(CPU_CASE, False)], 0, 0),  # Tier-3 lanes may require no GPU test (their preflight runs the GPU checks)
        ([(GPU_CASE, False), (GPU_CASE, True)], 2, 1),
    ],
)
def test_junit_lane_requires_executed_gpu_tests(tmp_path, cases, required, status):
    path = junit_report(tmp_path / "junit.xml", cases)
    argv = ["junit", "--junit", str(path), "--require-executed", str(required)]
    assert collect.main(argv) == status
    counts = collect.junit_counts(path, collect.GPU_TESTS)
    assert counts["gpu_tests_executed"] == sum(1 for name, skipped in cases if name == GPU_CASE and not skipped)


def test_junit_lane_fails_on_failures(tmp_path):
    path = tmp_path / "junit.xml"
    path.write_text(
        '<?xml version="1.0"?><testsuites><testsuite name="pytest" tests="1" skipped="0" failures="1" errors="0">'
        '<testcase classname="{}" name="test_x"><failure message="boom"/></testcase></testsuite></testsuites>'.format(GPU_CASE)
    )
    assert collect.main(["junit", "--junit", str(path), "--require-executed", "1"]) == 1


preflight = load("te3nn_cluster_preflight", CLUSTER / "preflight.py")


@pytest.fixture
def child_settings(monkeypatch):
    """preflight applies the measurement child's torch settings: restore them for the other tests."""
    import sys
    import torch

    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)  # restored by monkeypatch
    monkeypatch.setattr(sys, "path", list(sys.path))
    state = (
        torch.are_deterministic_algorithms_enabled(),
        torch.get_num_threads(),
        torch.get_default_dtype(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.get_float32_matmul_precision(),
    )
    yield
    torch.use_deterministic_algorithms(state[0])
    torch.set_num_threads(state[1])
    torch.set_default_dtype(state[2])
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = state[3], state[4]
    torch.set_float32_matmul_precision(state[5])


def test_preflight_fails_closed_without_a_gpu(tmp_path, child_settings):
    import te3nn
    import torch

    if torch.cuda.is_available():
        pytest.skip("this contract covers machines without CUDA")
    output = tmp_path / "preflight.json"
    argv = ["--checkout", str(REPO), "--gpu-name", "4090", "--capability", "8.9", "--adapters", "none"]
    assert preflight.main(argv + ["--backends", "none", "--output", str(output)]) == 1
    record = json.loads(output.read_text())
    status = {entry["check"]: entry["status"] for entry in record["checks"]}
    own = Path(te3nn.__file__).resolve() == (REPO / "te3nn" / "__init__.py").resolve()  # e.g. editable or CI checkout
    assert record["status"] == "FAIL" and status["cuda_device"] == "FAIL" and status["arch_list"] == "FAIL"
    assert status["te3nn_source"] == ("PASS" if own else "FAIL") and status["child_settings"] == "PASS"
    assert record["settings"] == {
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "deterministic_algorithms": True,
        "tf32": False,
        "float32_matmul_precision": "highest",
        "default_dtype": "torch.float32",
        "threads": 1,
    }


def test_preflight_backend_checks_fail_closed_without_a_gpu(tmp_path, child_settings, monkeypatch):
    import torch

    if torch.cuda.is_available():
        pytest.skip("this contract covers machines without CUDA")
    output = tmp_path / "preflight.json"
    argv = ["--checkout", str(REPO), "--gpu-name", "V100", "--adapters", "luna", "--backends", "folded"]
    argv += ["--layer", "0", "--num-features", "2", "--lmax", "1", "--graph", "smoke", "--output", str(output)]
    assert preflight.main(argv) == 1
    status = {entry["check"]: entry for entry in json.loads(output.read_text())["checks"]}
    assert status["gate_problem"]["status"] == "PASS" and status["te3nn_backend:folded"]["status"] == "FAIL"
    assert "no usable CUDA device" in status["te3nn_backend:folded"]["error"]
    assert status["adapter:luna:order3"]["required"] is False and status["adapter:luna:order2"]["status"] == "FAIL"


def test_preflight_always_writes_its_evidence(tmp_path, child_settings, monkeypatch):
    output = tmp_path / "preflight.json"

    def broken(*args):
        raise RuntimeError("CUDA driver initialization failed")

    monkeypatch.setattr(preflight, "run_checks", broken)
    assert preflight.main(["--checkout", str(REPO), "--gpu-name", "4090", "--output", str(output)]) == 1
    record = json.loads(output.read_text())
    assert record["status"] == "FAIL" and record["checks"][-1]["check"] == "preflight"
    assert "CUDA driver initialization failed" in record["checks"][-1]["error"] and record["checks"][-1]["traceback"]


def test_preflight_requires_the_checkouts_own_e3nn(tmp_path):
    root = tmp_path / "checkout"
    assert preflight.te3nn_location_error(root, root / "e3nn" / "__init__.py") is None
    overlay = root / "validation" / "env" / "te3nn-bench-cu128" / "lib" / "python3.10" / "site-packages"
    problem = preflight.te3nn_location_error(root, overlay / "e3nn" / "__init__.py")
    assert problem is not None and "not from the checkout's" in problem  # inside the checkout, still foreign
    fake = tmp_path / "broken"
    (fake / "e3nn").mkdir(parents=True)
    (fake / "e3nn" / "__init__.py").write_text("raise ImportError('broken e3nn')\n")
    output = tmp_path / "preflight.json"
    command = [sys.executable, str(CLUSTER / "preflight.py"), "--checkout", str(fake), "--gpu-name", "4090"]
    command += ["--adapters", "none", "--backends", "none", "--output", str(output)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120, env=dict(os.environ, PYTHONPATH=""))
    assert result.returncode == 1 and output.is_file()
    status = {entry["check"]: entry for entry in json.loads(output.read_text())["checks"]}
    assert status["import_e3nn"]["status"] == "FAIL" and "broken e3nn" in status["import_e3nn"]["error"]
    assert status["te3nn_source"]["status"] == "FAIL"


@pytest.mark.parametrize(
    "archs,capability,support",
    [
        (["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], (8, 9), ("compatible-sass", "sm_86")),  # 4090, cu128
        (["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], (12, 0), ("sass", "sm_120")),  # 5090, cu128
        (["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"], (7, 0), (None, None)),  # V100, cu128: no sm_70
        (["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"], (7, 0), ("sass", "sm_70")),  # V100, cu126
        (["sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"], (12, 0), (None, None)),  # 5090, cu126
        (["sm_80", "sm_90", "compute_90"], (12, 0), ("ptx-jit", "compute_90")),
    ],
)
def test_preflight_arch_list_check(archs, capability, support):
    assert preflight.arch_support(archs, capability) == support
    if support[0] is None:
        message = preflight.arch_diagnosis("2.11.0+cu128", archs, "Tesla V100-SXM2-32GB", capability)
        assert "no kernel image" in message and "+cu126" in message and "_cuda_getArchFlags" in message


def test_profile_tool_exposes_the_driver_options():
    profile = load("te3nn_cluster_profile", CLUSTER / "profile_conv.py")
    with pytest.raises(SystemExit) as caught:
        profile.main(["--help"])
    assert caught.value.code == 0


# --- P3a: A100/H100 lanes, memory expectations, frozen tuning, the informational fastest arm ------------------------


def gpu_row(name, capability, memory="81920 MiB", mig="Disabled", uuid="GPU-9"):
    """One row of the jobs' nvidia-smi query (name, uuid, compute_cap, driver_version, memory.total, mig.mode)."""
    return "{}, {}, {}, 570.86.15, {}, {}\n".format(name, uuid, capability, memory, mig)


SHOW = (
    'te3nn_check_gpu\necho "UNSCOPED=${TE3NN_TUNE_DIR:-unset}"\nte3nn_job_tune_dir\n'
    'echo "DEVICE=$TE3NN_GPU_DEVICE MEM=$TE3NN_GPU_MEMORY_MIB NAMES=$TE3NN_GPU_NAMES TUNE=$TE3NN_TUNE_DIR"\n'
)


def test_gpu_types_agree_across_the_tools(tmp_path):
    body = "".join('echo "SPEC {} $(te3nn_gpu_spec {})"\n'.format(key, key) for key in matrix.GPU_TYPES)
    result = source_common(tmp_path, "4090", gpu_row("NVIDIA GeForce RTX 4090", "8.9"), body=body)
    assert result.returncode == 0, result.stderr
    specs = dict(line.split(" ", 2)[1:] for line in result.stdout.splitlines() if line.startswith("SPEC "))
    assert 'TE3NN_GPU_TYPES="{}"'.format(" ".join(matrix.GPU_TYPES)) in (CLUSTER / "common.sh").read_text()
    for key, spec in matrix.GPU_TYPES.items():
        expected = "{} {}.{} {} {}".format(
            "|".join(spec["names"]),
            spec["capability"][0],
            spec["capability"][1],
            spec["tier"],
            ",".join(map(str, spec["memory_gb"])),
        )
        assert specs[key] == expected
        assert collect.gpu_tier(key) == matrix.tier(key)
    assert set(collect.FP64_GPUS) == set(matrix.FP64_GPUS) == {"h100", "a100"}
    assert set(collect.TIER2_GPUS) == {key for key in matrix.GPU_TYPES if matrix.tier(key) == 2}
    assert collect.TUNED_BACKENDS == driver.TUNED_BACKENDS and collect.INFORMATIONAL_BACKENDS == driver.INFORMATIONAL_BACKENDS
    names = ["NVIDIA A100-SXM4-40GB", "NVIDIA RTX A3000 Laptop GPU", "NVIDIA H200", "Tesla V100S-PCIE-32GB", "NVIDIA H20"]
    for expected in ("A100", "A30", "H20", "V100|V100S", "RTX 4090"):
        assert [preflight.gpu_name_matches(expected, name) for name in names] == [
            driver.gpu_name_matches(expected, name) for name in names
        ]


@pytest.mark.parametrize(
    "gpu_type,name,capability,memory",
    [
        ("a100", "NVIDIA A100-SXM4-40GB", "8.0", "40960 MiB"),
        ("a100", "NVIDIA A100 80GB PCIe", "8.0", "81920 MiB"),
        ("a800", "NVIDIA A800-SXM4-80GB", "8.0", "81920 MiB"),
        ("a30", "NVIDIA A30", "8.0", "24576 MiB"),
        ("h100", "NVIDIA H100 PCIe", "9.0", "81559 MiB"),
        ("h100", "NVIDIA H100 NVL", "9.0", "95830 MiB"),
        ("h800", "NVIDIA H800", "9.0", "81559 MiB"),
        ("h20", "NVIDIA H20", "9.0", "97871 MiB"),
        ("v100", "Tesla V100S-PCIE-32GB", "7.0", "32768 MiB"),
    ],
)
def test_common_environment_accepts_the_data_center_models(tmp_path, gpu_type, name, capability, memory):
    result = source_common(
        tmp_path, gpu_type, gpu_row(name, capability, memory, "[N/A]" if gpu_type == "v100" else "Disabled"), body=SHOW
    )
    assert result.returncode == 0, result.stderr
    assert "DEVICE={} MEM={} ".format(name, memory.split()[0]) in result.stdout
    assert "TIER={} ".format(matrix.tier(gpu_type)) in result.stdout
    tune = [line for line in result.stdout.splitlines() if line.startswith("DEVICE=")][0].split("TUNE=")[1]
    assert tune.startswith(str(tmp_path)) and os.stat(tune).st_mode & 0o777 == 0o700  # job-local, private, empty
    assert not os.listdir(tune)
    assert "UNSCOPED=unset" in result.stdout  # common.sh never sets the tuning cache of a job by itself


@pytest.mark.parametrize(
    "gpu_type,row,message",
    [
        ("a100", gpu_row("NVIDIA A800-SXM4-80GB", "8.0"), "this card is GPU_TYPE=a800"),
        ("h100", gpu_row("NVIDIA H800", "9.0"), "this card is GPU_TYPE=h800"),
        ("a100", gpu_row("NVIDIA A30", "8.0", "24576 MiB"), "this card is GPU_TYPE=a30"),
        ("h20", gpu_row("NVIDIA H200", "9.0", "143771 MiB"), "does not match GPU_TYPE=h20 (model H20, sm 9.0)"),
        ("h20", gpu_row("NVIDIA GH200 480GB", "9.0", "97871 MiB"), "does not match GPU_TYPE=h20"),
        ("a30", gpu_row("NVIDIA RTX A3000 Laptop GPU", "8.6", "6144 MiB", "[N/A]"), "does not match GPU_TYPE=a30"),
        ("a100", gpu_row("NVIDIA A100-SXM4-80GB", "9.0"), "does not match GPU_TYPE=a100"),
        ("a100", gpu_row("NVIDIA A100-SXM4-80GB", "8.0", mig="Enabled"), "MIG mode is enabled"),
        ("h100", gpu_row("NVIDIA H100 80GB HBM3", "9.0", memory="[N/A]"), "no memory.total"),
    ],
)
def test_common_environment_rejects_other_models_with_clear_errors(tmp_path, gpu_type, row, message):
    result = source_common(tmp_path, gpu_type, row, body=SHOW)
    assert result.returncode == 2 and message in result.stderr and "DEVICE=" not in result.stdout, result.stderr


def test_common_environment_refuses_mig_instances(tmp_path):
    row = gpu_row("NVIDIA A100-SXM4-40GB", "8.0", "40960 MiB")
    visible = {"CUDA_VISIBLE_DEVICES": "MIG-5d0f1d3a-6c34-5c1a-9f4e-0a4e9b9a3f00"}
    result = source_common(tmp_path, "a100", row, env=visible, body=SHOW)
    assert result.returncode == 2 and "selects a MIG instance" in result.stderr
    result = source_common(tmp_path, "a101", row)
    assert result.returncode == 2 and "Tier-2 aliases: a800 a30 h800 h20" in result.stderr


def test_plans_for_a100_and_h100_include_float64_cells(tmp_path):
    roots = {arm: frozen_tree(tmp_path, arm) for arm in ("v1", "p2")}
    _, plan, _ = make_plan(tmp_path / "a100", "--workloads", "inference", "backward", "--gpu-type", "a100", roots=roots)
    assert [(cell["dtype"], cell["workload"]) for cell in plan["cells"]] == [
        ("float32", "inference"),
        ("float32", "backward"),
        ("float64", "inference"),
        ("float64", "backward"),
    ]
    assert plan["gpu_type"] == "a100" and plan["memory"]["gpu_memory_gb"] == 40 and plan["memory"]["variants_gb"] == [40, 80]
    assert plan["tuning"] == {"policy": "defaults"} and plan["protocol"]["allow_external"] == "1"
    _, h100, _ = make_plan(tmp_path / "h100", "--workloads", "inference", "--gpu-type", "h100", roots=roots)
    assert [cell["dtype"] for cell in h100["cells"]] == ["float32", "float64"] and h100["memory"]["variants_gb"] == [80, 94]
    for gpu_type in ("4090", "a800", "h20"):  # roadmap 1.3: float64 cells by default on A100/H100 only
        _, other, _ = make_plan(tmp_path / gpu_type, "--workloads", "inference", "--gpu-type", gpu_type, roots=roots)
        assert [cell["dtype"] for cell in other["cells"]] == ["float32"]
    _, explicit, _ = make_plan(
        tmp_path / "explicit", "--workloads", "inference", "--gpu-type", "h100", "--dtypes", "float64", roots=roots
    )
    assert [cell["dtype"] for cell in explicit["cells"]] == ["float64"]
    _, legacy, _ = make_plan(tmp_path / "legacy", "--workloads", "inference", roots=roots)
    assert legacy["gpu_type"] is None and legacy["memory"] is None and [c["dtype"] for c in legacy["cells"]] == ["float32"]
    assert collect.primary_size("a100") == collect.primary_size("h100") == 432 and collect.primary_size("a800") == 216


def test_memory_model_matches_the_problem_builder():
    from te3nn import o3

    driver.load_adapters()
    problems = importlib.import_module(driver.ADAPTER_PACKAGE + "._spingnn_problems")
    for (layer, lmax), sizes in matrix.PROBLEM_SIZES.items():
        for channels in (1, 3):
            irreps_in1, irreps_in2, irreps_out, instructions = problems.spingnn_layer(layer, channels, lmax)
            tp = o3.TensorProduct(
                irreps_in1,
                irreps_in2,
                irreps_out,
                instructions,
                shared_weights=False,
                internal_weights=False,
                compile_left_right=False,
            )
            dims = (tp.irreps_in1.dim, tp.irreps_in2.dim, tp.irreps_out.dim, tp.weight_numel)
            assert dims == (sizes[0] * channels, sizes[1], sizes[2] * channels, sizes[3] * channels), (layer, lmax)
    graphs = {
        name: (
            spec["frames"] * spec["cells"][0] * spec["cells"][1] * spec["cells"][2],
            spec["frames"] * spec["edges_per_frame"],
        )
        for name, spec in problems.GRAPHS.items()
    }
    assert graphs == matrix.GRAPH_SIZES
    assert set(matrix.WORKLOAD_MULTIPLES) == set(driver.WORKLOADS)


def memory_cell(**changes):
    cell = {"layer": 1, "num_features": 32, "lmax": 3, "graph": "md-10k", "workload": "backward", "dtype": "float32"}
    cell.update(changes)
    return cell


def test_memory_lower_bounds_and_expectations():
    nodes, edges = matrix.GRAPH_SIZES["md-10k"]
    in1, in2, out, weights = 48 * 32, 82, 2371 * 32, 519 * 32
    assert edges * weights * 4 / 2**30 == pytest.approx(16.47, abs=0.01)  # the README's per-edge weights at U=32
    fused = 4 * (2 * (nodes * in1 + edges * in2) + 2 * edges * weights + 2 * nodes * out)
    assert matrix.memory_lower_bound(memory_cell(), "triton") == fused == matrix.memory_lower_bound(memory_cell(), "luna")
    assert matrix.memory_lower_bound(memory_cell(), "codegen") == fused + 4 * edges * (out + in1)  # per-edge output
    assert matrix.memory_lower_bound(memory_cell(dtype="float64"), "folded") == 2 * fused
    assert matrix.memory_lower_bound(memory_cell(lmax=4), "triton") is None  # outside the size table
    expectations = {gb: matrix.memory_expectation(fused, gb) for gb in (24, 40, 80)}
    assert expectations == {24: "INFEASIBLE", 40: "INFEASIBLE", 80: "AT_RISK"}  # ~38.9 GiB of 22.8/38/76 usable
    small = matrix.memory_lower_bound(
        memory_cell(graph="spingnn-3408", num_features=16, lmax=2, workload="triple-backward"), "triton"
    )
    assert matrix.memory_expectation(small, 40) == "FITS" and matrix.memory_expectation(None, 40) == "UNKNOWN"
    inference = matrix.memory_lower_bound(memory_cell(num_features=64, dtype="float64", workload="inference"), "triton")
    assert matrix.memory_expectation(inference, 80) == "INFEASIBLE"  # 77.6 GiB even without derivatives


def test_formal_plans_refuse_or_drop_cells_predicted_not_to_fit(tmp_path, capsys):
    roots = {arm: frozen_tree(tmp_path, arm) for arm in ("v1", "p2")}
    cells = ["--layers", "1", "--num-features", "32", "--lmax", "3", "--graphs", "spingnn-3408", "md-10k"]
    cells += ["--workloads", "backward", "--dtypes", "float32", "--gpu-type", "a100"]
    path = tmp_path / "refused.json"
    argv = ["plan", "--output", str(path), "--baseline-backend", "luna", "--candidate-backend", "triton"]
    for arm in ("baseline", "candidate"):
        argv += ["--{}-root".format(arm), str(roots["p2"][0]), "--{}-manifest".format(arm), str(roots["p2"][1])]
    assert matrix.main(argv[:2] + [str(path)] + argv[3:] + cells) == 2 and not path.exists()
    error = capsys.readouterr().err
    assert "PLAN_REJECTED 1 cell(s) cannot fit a 40 GB a100" in error and "l1-u32-lmax3-md-10k-backward-float32" in error
    assert "--informal" in error and "--predicted-infeasible drop" in error
    _, dropped, _ = make_plan(tmp_path / "drop", *cells, "--predicted-infeasible", "drop", roots=roots)
    assert [matrix.cell_id(cell) for cell in dropped["cells"]] == ["l1-u32-lmax3-spingnn-3408-backward-float32"]
    assert [entry["cell_id"] for entry in dropped["memory"]["dropped"]] == ["l1-u32-lmax3-md-10k-backward-float32"]
    _, larger, _ = make_plan(tmp_path / "80", *cells, "--gpu-memory", "80", roots=roots)
    record = larger["memory"]["cells"]["l1-u32-lmax3-md-10k-backward-float32"]
    assert record["expectation"] == {
        "40": {"baseline": "INFEASIBLE", "candidate": "INFEASIBLE"},
        "80": {"baseline": "AT_RISK", "candidate": "AT_RISK"},
    }
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert summary["predicted"] == {"FITS": 1, "AT_RISK": 1} and summary["gpu_memory_gb"] == 80
    _, feasibility, _ = make_plan(tmp_path / "informal", *cells, "--informal", "--pairs", "1", roots=roots)
    assert len(feasibility["cells"]) == 2 and feasibility["memory"]["predicted_infeasible_policy"] == "keep"
    assert "PREDICTED_INFEASIBLE l1-u32-lmax3-md-10k-backward-float32 on 40 GB" in capsys.readouterr().err
    assert matrix.main(argv[:2] + [str(tmp_path / "x.json")] + argv[3:] + ["--gpu-memory", "80"]) == 2  # needs --gpu-type


def test_runs_refuse_plans_for_another_gpu_or_more_memory(tmp_path, capsys):
    roots = {arm: frozen_tree(tmp_path, arm) for arm in ("v1", "p2")}
    plan_path, _, _ = make_plan(tmp_path, "--workloads", "inference", "--gpu-type", "a100", "--gpu-memory", "80", roots=roots)
    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900})
    status, output = run_plan(tmp_path, plan_path, cluster, gpu_type="h100")
    assert status == 2 and cluster.commands == [] and "written for GPU_TYPE=a100" in capsys.readouterr().err
    args = argparse.Namespace(plan=plan_path, output=tmp_path / "small", gpu_type="a100", python="python", dry_run=False)
    args.gpu_memory_mib = 40960
    assert matrix.run_matrix(args, executor=cluster, environ=dict(ALLOCATION)) == 2 and cluster.commands == []
    assert "assumes a 80 GB GPU" in capsys.readouterr().err and not args.output.exists()
    args.output, args.gpu_memory_mib = tmp_path / "large", 81920
    assert matrix.run_matrix(args, executor=cluster, environ=dict(ALLOCATION)) == 0
    state = json.loads((args.output / "matrix.json").read_text())
    assert state["gpu_memory_mib"] == 81920 and state["tuning"]["policy"] == "defaults"
    measured = [env for command, env in zip(cluster.commands, cluster.environments) if command[2] == "run"]
    assert {env["TE3NN_TRITON_AUTOTUNE"] for env in measured} == {"0"}  # architecture defaults, no cache read
    assert {env["TE3NN_TUNE_DIR"] for env in measured} == {str(args.output / "tuning" / "cache")}
    assert all(env["GPU_TYPE"] == "A100" and "TE3NN_BENCH_TUNE_DEVICE" not in env for env in measured)
    rows = collect.collect_matrix([args.output], driver)["rows"]
    assert rows[0]["memory_expectation"]["expectation"]["80"] == {"baseline": "FITS", "candidate": "FITS"}


def tune_writer(cell, backend, tune_dir, mode):
    """The library's autotuner (and fastest selection) in the synthetic cluster: it writes only when asked to tune."""
    if mode == "1":
        (tune_dir / tile_file(cell)).write_text(json.dumps({"cell": cell, "tile": [16, 8, 4]}))  # fastest times triton
        if backend == "fastest":
            decisions = tune_dir / matrix.FASTEST_FILE
            entries = json.loads(decisions.read_text()) if decisions.is_file() else {}
            entries[matrix.cell_id(cell)] = "triton"
            decisions.write_text(json.dumps(entries, sort_keys=True))


def tuned(tmp_path, *extra, baseline="luna", candidate="triton", tuner=tune_writer, roots=None, gpu_type="h100"):
    """A tuning run of a plan on ``gpu_type``: ``(status, tune run directory, roots, cluster)``."""
    plan_path, _, roots = make_plan(
        tmp_path / "plan-tune",
        "--workloads",
        "inference",
        "backward",
        "--gpu-type",
        gpu_type,
        *extra,
        baseline=baseline,
        candidate=candidate,
        roots=roots,
    )
    cluster = SyntheticCluster(
        {"luna": 1e-3, "triton": 0.5e-3, "fastest": 0.4e-3, "codegen": 2e-3},
        {"luna": 1000, "triton": 900, "fastest": 900, "codegen": 2000},
        tuner=tuner,
        selected={"fastest": "triton"},
    )
    args = argparse.Namespace(plan=plan_path, output=tmp_path / "tune-run", gpu_type=gpu_type, python="python", dry_run=False)
    return matrix.tune_matrix(args, executor=cluster, environ=dict(ALLOCATION)), args.output, roots, cluster


def test_tune_runs_every_planned_cell_of_the_tuned_arms(tmp_path):
    status, run, roots, cluster = tuned(tmp_path)
    assert status == 0
    record = json.loads((run / "tune.json").read_text())
    assert record["status"] == "COMPLETE" and record["gpu_type"] == "h100" and record["autotune"] == "1"
    assert [(entry["cell_id"], entry["backend"], entry["status"]) for entry in record["runs"]] == [
        ("l1-u16-lmax2-spingnn-3408-{}-{}".format(workload, dtype), "triton", "COMPLETED")
        for dtype in ("float32", "float64")
        for workload in ("inference", "backward")
    ]
    assert record["device"]["name"] == "NVIDIA GeForce RTX 4090" and record["allow_external"] == "1"
    assert record["files"] == driver.tune_cache_files(run / "cache") and len(record["files"]) == 2
    assert {command[command.index("--backend") + 1] for command in cluster.commands} == {"triton"}  # luna reads no cache
    assert all(command[command.index("--steps") + 1] == "1" for command in cluster.commands)
    assert {(env["TE3NN_TRITON_AUTOTUNE"], env["TE3NN_TUNE_DIR"]) for env in cluster.environments} == {
        ("1", str(run / "cache"))
    }
    assert os.stat(str(run / "cache")).st_mode & 0o777 == 0o700


def test_frozen_tuning_caches_are_pinned_staged_and_measured_in_cache_mode(tmp_path, capsys):
    status, run, roots, _ = tuned(tmp_path)
    frozen = tmp_path / "frozen" / "tune-h100"
    assert status == 0 and matrix.main(["freeze-tune", "--tune-run", str(run), "--output", str(frozen)]) == 0
    assert matrix.main(["freeze-tune", "--tune-run", str(run), "--output", str(frozen)]) == 2  # never overwrites
    record = json.loads((frozen / "tune.json").read_text())
    assert (
        record["frozen_from"] == str(run.resolve())
        and record["cache_sha256"] == json.loads((run / "tune.json").read_text())["cache_sha256"]
    )
    capsys.readouterr()
    plan_path, plan, _ = make_plan(
        tmp_path / "plan", "--workloads", "inference", "backward", "--tune-cache", str(frozen), roots=roots
    )
    assert plan["gpu_type"] == "h100" and plan["tuning"]["policy"] == "frozen"  # the cache's GPU type
    assert (
        plan["tuning"]["cache_sha256"] == record["cache_sha256"] and plan["tuning"]["device_name"] == "NVIDIA GeForce RTX 4090"
    )
    assert json.loads(capsys.readouterr().out)["tuning"] == str(frozen.resolve())
    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900}, tuner=tune_writer)
    status, output = run_plan(tmp_path, plan_path, cluster, gpu_type="h100")
    assert status == 0
    staged = output / "tuning" / "cache"
    assert driver.digest_json(driver.tune_cache_files(staged)) == record["cache_sha256"]
    measured = [env for command, env in zip(cluster.commands, cluster.environments) if command[2] == "run"]
    assert {(env["TE3NN_TRITON_AUTOTUNE"], env["TE3NN_TUNE_DIR"]) for env in measured} == {("cache", str(staged))}
    assert {env["TE3NN_BENCH_TUNE_DEVICE"] for env in measured} == {"NVIDIA GeForce RTX 4090"}
    collected = collect.collect_matrix([output], driver)
    assert {row["verdict"] for row in collected["rows"]} == {"PASS"}
    keys = collected["rows"][0]["arms"]
    assert (
        keys["candidate"]["key"].endswith("+tune-" + record["cache_sha256"][:12]) and "+tune-" not in keys["baseline"]["key"]
    )
    assert collected["rows"][0]["metrics"]["candidate"]["tuning"] == ["cache:" + record["cache_sha256"][:12]]
    comparison = json.loads((output / "cells" / collected["rows"][0]["cell_id"] / "compare-pairs.json").read_text())
    assert comparison["tuning"]["cache_sha256"] == record["cache_sha256"] and comparison["tuning"]["autotune"] == "cache"
    # Reports must carry the plan's frozen cache; collection re-checks every one of them.
    report_path = output / "cells" / collected["rows"][0]["cell_id"] / "pairs" / "1-candidate" / "report.json"
    report = json.loads(report_path.read_text())
    report["measurement"]["tuning"]["cache_sha256"] = "0" * 64
    report_path.write_text(json.dumps(report))
    row = collect.collect_matrix([output], driver)["rows"][0]
    assert row["verdict"] == "INVALID" and "not the plan's frozen cache" in row["reason"]
    status, _ = run_plan(tmp_path, plan_path, cluster, name="a100", gpu_type="a100")
    assert status == 2 and "written for GPU_TYPE=h100" in capsys.readouterr().err
    (frozen / "cache" / sorted(record["files"])[0]).write_text("{}")  # a frozen cache edited after planning
    with pytest.raises(ValueError, match="differs from its tune.json"):
        matrix.validate_plan(json.loads(plan_path.read_text()), driver)


def test_frozen_tuning_caches_must_cover_the_planned_cells(tmp_path):
    status, run, roots, _ = tuned(tmp_path)
    frozen = tmp_path / "frozen"
    assert matrix.main(["freeze-tune", "--tune-run", str(run), "--output", str(frozen)]) == 0
    with pytest.raises(ValueError, match="does not cover 2 planned run"):
        make_plan(
            tmp_path / "wider",
            "--workloads",
            "inference",
            "--graphs",
            "omat-768",
            "spingnn-3408",
            "--tune-cache",
            str(frozen),
            roots=roots,
        )
    with pytest.raises(ValueError, match="does not cover"):  # a fastest arm needs its own frozen selections
        make_plan(
            tmp_path / "fastest", "--workloads", "inference", "--tune-cache", str(frozen), candidate="fastest", roots=roots
        )
    status, run, _, _ = tuned(tmp_path / "f", candidate="fastest", roots=roots)
    assert status == 0 and matrix.main(["freeze-tune", "--tune-run", str(run), "--output", str(tmp_path / "frozen-f")]) == 0
    with pytest.raises(ValueError, match="TE3NN_ALLOW_EXTERNAL=1"):  # fastest selections depend on the candidates
        make_plan(
            tmp_path / "noext",
            "--workloads",
            "inference",
            "--allow-external",
            "0",
            "--tune-cache",
            str(tmp_path / "frozen-f"),
            candidate="fastest",
            roots=roots,
        )


def test_tuning_inside_a_measured_process_aborts_the_matrix(tmp_path):
    status, run, roots, _ = tuned(tmp_path)
    frozen = tmp_path / "frozen"
    assert matrix.main(["freeze-tune", "--tune-run", str(run), "--output", str(frozen)]) == 0
    plan_path, _, _ = make_plan(tmp_path / "plan", "--workloads", "inference", "--tune-cache", str(frozen), roots=roots)

    def rogue(cell, backend, tune_dir, mode):  # e.g. a fastest decision missing from the frozen cache
        if backend == "triton":
            (tune_dir / "late-{}.json".format(len(os.listdir(str(tune_dir))))).write_text("{}")

    status, output = run_plan(
        tmp_path,
        plan_path,
        SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1, "triton": 1}, tuner=rogue),
        gpu_type="h100",
    )
    assert status == 1 and json.loads((output / "matrix.json").read_text())["status"] == "ABORTED"
    log = next((output / "cells").glob("*/numerical/candidate/stderr.log")).read_text()
    assert "tuning or backend selection inside a measured process" in log


def test_out_of_memory_tuning_runs_are_results_but_failures_are_never_frozen(tmp_path, capsys):
    failures = {"kind": MemoryError}

    def failing(cell, backend, tune_dir, mode):
        tune_writer(cell, backend, tune_dir, mode)
        if cell["dtype"] == "float64" and cell["workload"] == "backward":
            raise failures["kind"]

    class Failing(SyntheticCluster):
        def __call__(self, command, log, env):
            try:
                return super().__call__(command, log, env)
            except (MemoryError, RuntimeError) as error:
                folder = Path(command[command.index("--output") + 1])
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "stderr.log").write_text((OOM if isinstance(error, MemoryError) else "KeyError: x") + "\n")
                log.write_text("RuntimeError: Child exited with status 1\n")
                return 2

    plan_path, _, roots = make_plan(tmp_path / "plan-tune", "--workloads", "inference", "backward", "--gpu-type", "h100")
    cluster = Failing({"triton": 0.5e-3, "luna": 1e-3}, {"triton": 1, "luna": 1}, tuner=failing)
    args = argparse.Namespace(plan=plan_path, output=tmp_path / "tune-run", gpu_type="h100", python="python", dry_run=False)
    assert matrix.tune_matrix(args, executor=cluster, environ=dict(ALLOCATION)) == 0
    record = json.loads((args.output / "tune.json").read_text())
    assert record["status"] == "COMPLETE"  # running out of memory is a result: the cell does not fit
    failed = [entry for entry in record["runs"] if entry["status"] != "COMPLETED"]
    assert [entry["cell_id"] for entry in failed] == ["l1-u16-lmax2-spingnn-3408-backward-float64"]
    assert failed[0]["status"] == "OUT_OF_MEMORY" and failed[0]["out_of_memory"]["line"] == OOM
    frozen = tmp_path / "frozen"
    assert matrix.main(["freeze-tune", "--tune-run", str(args.output), "--output", str(frozen)]) == 0
    make_plan(tmp_path / "covered", "--workloads", "inference", "--tune-cache", str(frozen), roots=roots)  # covered cells only
    with pytest.raises(ValueError, match="l1-u16-lmax2-spingnn-3408-backward-float64"):
        make_plan(tmp_path / "uncovered", "--workloads", "backward", "--tune-cache", str(frozen), roots=roots)
    # A feasibility plan may contain the cell whose tuning ran out of memory: it records that evidence.
    _, feasibility, _ = make_plan(
        tmp_path / "feasibility",
        "--workloads",
        "backward",
        "--informal",
        "--pairs",
        "1",
        "--tune-cache",
        str(frozen),
        roots=roots,
    )
    assert [cell["dtype"] for cell in feasibility["cells"]] == ["float32", "float64"]
    failures["kind"] = RuntimeError  # a crash is no result: the run is PARTIAL and never frozen
    args.output = tmp_path / "tune-crash"
    assert matrix.tune_matrix(args, executor=cluster, environ=dict(ALLOCATION)) == 1
    assert json.loads((args.output / "tune.json").read_text())["status"] == "PARTIAL"
    capsys.readouterr()
    assert matrix.main(["freeze-tune", "--tune-run", str(args.output), "--output", str(tmp_path / "f2")]) == 2
    assert "is PARTIAL: continue it" in capsys.readouterr().err and not (tmp_path / "f2").exists()


def test_untuned_runs_never_become_a_frozen_cache(tmp_path, capsys):
    status, run, roots, _ = tuned(tmp_path, tuner=None)  # the tree tuned nothing (e.g. no autotuner)
    record = json.loads((run / "tune.json").read_text())
    assert status == 1 and record["status"] == "PARTIAL" and record["files"] == {}
    assert {entry["status"] for entry in record["runs"]} == {"UNTUNED"} and "tuned tile" in record["runs"][0]["reason"]
    assert matrix.main(["freeze-tune", "--tune-run", str(run), "--output", str(tmp_path / "frozen")]) == 2
    assert "PARTIAL" in capsys.readouterr().err
    status, run, _, _ = tuned(tmp_path / "ok", roots=roots)
    with pytest.raises(ValueError, match="is a tuning run, not a frozen cache"):  # pin only frozen caches
        make_plan(tmp_path / "unfrozen", "--workloads", "inference", "--tune-cache", str(run), roots=roots)


def test_measurements_must_apply_the_frozen_tuned_tiles(tmp_path, capsys):
    status, run, roots, _ = tuned(tmp_path)
    frozen = tmp_path / "frozen"
    assert status == 0 and matrix.main(["freeze-tune", "--tune-run", str(run), "--output", str(frozen)]) == 0
    plan_path, plan, _ = make_plan(tmp_path / "plan", "--workloads", "inference", "--tune-cache", str(frozen), roots=roots)
    expected = plan["tuning"]["expected"]["l1-u16-lmax2-spingnn-3408-inference-float32"]["candidate"]
    assert (
        expected == {"units": ["a.float32.l1lmax2.16"]}
        and "baseline" not in plan["tuning"]["expected"]["l1-u16-lmax2-spingnn-3408-inference-float32"]
    )

    class Defaults(SyntheticCluster):  # the library ignored the cache (another device, stack or tree)
        def __call__(self, command, log, env):
            return super().__call__(command, log, dict(env, TE3NN_TRITON_AUTOTUNE="0"))

    timing, memory = {"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900}
    status, output = run_plan(tmp_path, plan_path, Defaults(timing, memory), gpu_type="h100")
    state = json.loads((output / "matrix.json").read_text())
    assert status == 1 and state["status"] == "ABORTED" and "was not applied to 1 launch unit" in state["error"]
    status, output = run_plan(tmp_path, plan_path, SyntheticCluster(timing, memory), name="applied", gpu_type="h100")
    assert status == 0 and {row["verdict"] for row in collect.collect_matrix([output], driver)["rows"]} == {"PASS"}
    report_path = next((output / "cells").glob("*/pairs/1-candidate/report.json"))
    report = json.loads(report_path.read_text())
    report["conv"]["triton"]["triton_config"]["ops"]["a"]["group:0"]["source"] = "arch-default"
    report_path.write_text(json.dumps(report))
    row = collect.collect_matrix([output], driver)["rows"][0]
    assert row["verdict"] == "INVALID" and "candidate report: the frozen tuned configuration was not applied" in row["reason"]
    broken = json.loads(plan_path.read_text())
    broken["tuning"]["expected"] = {}
    with pytest.raises(ValueError, match="expected tuned configurations differ"):
        matrix.validate_plan(broken, driver)


def test_interrupted_tuning_keeps_its_progress_and_continues(tmp_path, capsys):
    class Killed(SyntheticCluster):
        def __call__(self, command, log, env):
            if command[command.index("--dtype") + 1] == "float64":
                raise KeyboardInterrupt  # the job is killed (time limit) during its third run
            return super().__call__(command, log, env)

    plan_path, _, roots = make_plan(tmp_path / "plan", "--workloads", "inference", "backward", "--gpu-type", "h100")
    args = argparse.Namespace(plan=plan_path, output=tmp_path / "killed", gpu_type="h100", python="python", dry_run=False)
    with pytest.raises(KeyboardInterrupt):
        matrix.tune_matrix(args, executor=Killed({"triton": 1}, {"triton": 1}, tuner=tune_writer), environ={})
    record = json.loads((args.output / "tune.json").read_text())
    assert record["status"] == "RUNNING" and [run["status"] for run in record["runs"]] == ["COMPLETED"] * 2
    cluster = SyntheticCluster({"triton": 1}, {"triton": 1}, tuner=tune_writer)
    resumed = argparse.Namespace(plan=plan_path, output=tmp_path / "resumed", gpu_type="h100", python="python", dry_run=False)
    resumed.seed = args.output
    assert matrix.tune_matrix(resumed, executor=cluster, environ={}) == 0
    assert "was interrupted: continuing after its 2 recorded run(s)" in capsys.readouterr().out
    assert len(cluster.commands) == 2 and json.loads((resumed.output / "tune.json").read_text())["status"] == "COMPLETE"
    empty = tmp_path / "empty"
    empty.mkdir()
    resumed.output, resumed.seed = tmp_path / "again", empty
    assert matrix.tune_matrix(resumed, executor=cluster, environ={}) == 2 and not resumed.output.exists()
    assert "has no tune.json" in capsys.readouterr().err


def test_tune_needs_a_tuned_arm_and_the_planned_gpu(tmp_path, capsys):
    roots = {arm: frozen_tree(tmp_path, arm) for arm in ("v1", "p2")}
    plan_path, _, _ = make_plan(
        tmp_path / "untuned", "--workloads", "inference", baseline="luna", candidate="codegen", roots=roots
    )
    args = argparse.Namespace(plan=plan_path, output=tmp_path / "t1", gpu_type="4090", python="python", dry_run=False)
    assert matrix.tune_matrix(args, executor=SyntheticCluster({}, {}), environ={}) == 2 and not args.output.exists()
    assert "no arm that reads the tuning cache" in capsys.readouterr().err
    plan_path, _, _ = make_plan(tmp_path / "h100", "--workloads", "inference", "--gpu-type", "h100", roots=roots)
    args = argparse.Namespace(plan=plan_path, output=tmp_path / "t2", gpu_type="a100", python="python", dry_run=False)
    assert matrix.tune_matrix(args, executor=SyntheticCluster({}, {}), environ={}) == 2
    assert "written for GPU_TYPE=h100" in capsys.readouterr().err
    argv = ["tune", "--plan", str(plan_path), "--output", str(tmp_path / "dry"), "--gpu-type", "h100", "--dry-run"]
    assert matrix.main(argv) == 0 and not (tmp_path / "dry").exists()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and all("--backend triton" in line and "--steps 1" in line for line in lines[:2])
    assert json.loads(lines[-1]) == {"dry_run": True, "tune_runs": 2, "TE3NN_TRITON_AUTOTUNE": "1"}


def test_stage_tune_prints_the_profile_environment(tmp_path, capsys):
    status, run, _, _ = tuned(tmp_path)
    frozen = tmp_path / "frozen"
    assert status == 0 and matrix.main(["freeze-tune", "--tune-run", str(run), "--output", str(frozen)]) == 0
    argv = ["stage-tune", "--tune-cache", str(run), "--output", str(tmp_path / "nsight" / "tuning"), "--gpu-type", "h100"]
    capsys.readouterr()
    assert matrix.main(argv) == 2 and "not a frozen cache" in capsys.readouterr().err  # frozen caches only
    argv[2] = str(frozen)
    assert matrix.main(argv) == 0
    lines = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    assert lines == {
        "TE3NN_TRITON_AUTOTUNE": "cache",
        "TE3NN_TUNE_DIR": str(tmp_path / "nsight" / "tuning" / "cache"),
        "TE3NN_BENCH_TUNE_DEVICE": "NVIDIA GeForce RTX 4090",
        "TE3NN_ALLOW_EXTERNAL": "1",
        "TE3NN_FASTEST_CACHE": "1",
    }
    assert (
        driver.tune_cache_files(tmp_path / "nsight" / "tuning" / "cache")
        == json.loads((run / "tune.json").read_text())["files"]
    )
    argv[4], argv[-1] = str(tmp_path / "other"), "a100"
    assert matrix.main(argv) == 2 and "tuned on GPU_TYPE=h100" in capsys.readouterr().err
    text = (CLUSTER / "nsight_profile.sbatch").read_text()
    assert "stage-tune --tune-cache" in text and "export TE3NN_TRITON_AUTOTUNE=0" in text


def test_fastest_arms_are_informational_and_never_gates(tmp_path):
    status, run, roots, _ = tuned(tmp_path, "--dtypes", "float32", candidate="fastest")
    frozen = tmp_path / "frozen"
    assert status == 0 and matrix.main(["freeze-tune", "--tune-run", str(run), "--output", str(frozen)]) == 0
    plan_path, plan, _ = make_plan(
        tmp_path / "plan",
        "--workloads",
        "inference",
        "backward",
        "--dtypes",
        "float32",
        "--tune-cache",
        str(frozen),
        candidate="fastest",
        roots=roots,
    )
    cluster = SyntheticCluster(
        {"luna": 1e-3, "fastest": 0.4e-3}, {"luna": 1000, "fastest": 900}, selected={"fastest": "triton"}, tuner=tune_writer
    )
    status, output = run_plan(tmp_path, plan_path, cluster, gpu_type="h100")
    assert status == 0
    collected = collect.collect_matrix([output], driver)
    rows = collected["rows"]
    assert [row["verdict"] for row in rows] == ["INFORMATIONAL"] * 2 and rows[0]["performance"] == "PERFORMANCE_PASS"
    assert rows[0]["luna_bar"]["time_ratio"] == pytest.approx(0.4) and "Luna-bar criterion met" in rows[0]["reason"]
    assert rows[0]["metrics"]["candidate"]["selected_backend"] == ["triton"] and rows[0]["arms"]["candidate"]["informational"]
    assert collected["summary"]["h100"]["subjects"] == {} and collected["summary"]["h100"]["operator_gates"] == {}
    assert "| luna vs fastest->triton |" in collect.markdown(collected)
    v1 = make_plan(
        tmp_path / "plan-v1",
        "--workloads",
        "inference",
        "--dtypes",
        "float32",
        "--tune-cache",
        str(frozen),
        baseline="codegen",
        baseline_tree="v1",
        candidate="fastest",
        roots=roots,
    )[0]
    cluster = SyntheticCluster(
        {"codegen": 1e-3, "fastest": 0.4e-3}, {"codegen": 1000, "fastest": 900}, selected={"fastest": "folded"}
    )
    status, output = run_plan(tmp_path, v1, cluster, name="v1-other-decision", gpu_type="h100")
    state = json.loads((output / "matrix.json").read_text())  # not the frozen decision: an invalid measurement
    assert status == 1 and "backend=fastest selected 'folded', the frozen decision is 'triton'" in state["error"]
    cluster.selected = {"fastest": "triton"}
    status, output = run_plan(tmp_path, v1, cluster, name="v1", gpu_type="h100")
    row = collect.collect_matrix([output], driver)["rows"][0]
    assert status == 0 and row["verdict"] == "INFORMATIONAL" and "operator_gate" not in row  # never the P2 operator gate
    untuned = make_plan(tmp_path / "plan-untuned", "--workloads", "inference", candidate="fastest", roots=roots)[0]
    status, output = run_plan(tmp_path, untuned, SyntheticCluster({}, {}), name="untuned")
    assert status == 2 and not output.exists()  # a fastest arm can only be measured with frozen selections
    with pytest.raises(ValueError, match="the fastest arm needs compute capability >= 8.0"):
        matrix.arm_policy({"arms": {"baseline": {"backend": "codegen"}, "candidate": {"backend": "fastest"}}}, "v100", {})


def test_tier2_aliases_report_spot_checks_only(tmp_path):
    plan_path, _, _ = make_plan(tmp_path, "--workloads", "inference", "--gpu-type", "a800")
    status, output = run_plan(
        tmp_path,
        plan_path,
        SyntheticCluster({"luna": 1e-3, "triton": 0.8e-3}, {"luna": 1000, "triton": 1000}),
        gpu_type="a800",
    )
    assert status == 0 and json.loads((output / "matrix.json").read_text())["tier"] == 2
    collected = collect.collect_matrix([output], driver)
    assert collected["rows"][0]["verdict"] == "PASS"  # the per-cell spot check keeps its verdict
    summary = collected["summary"]["a800"]
    assert summary["tier"] == 2 and summary["subjects"] == {} and summary["gates"].startswith("spot checks")
    assert "SPOT_CHECKS (Tier-2)" in collect.markdown(collected)


def test_jobs_pass_the_device_memory_and_tune_from_the_frozen_copy():
    bench = (CLUSTER / "bench_matrix.sbatch").read_text()
    assert '--gpu-memory-mib "$TE3NN_GPU_MEMORY_MIB"' in bench and "the fastest arm with TE3NN_ALLOW_EXTERNAL=1" in bench
    tune = (CLUSTER / "tune.sbatch").read_text()
    assert '"$PY" "$TOOL" tune --plan "$PLAN"' in tune and 'TOOL="$(dirname -- "$DRIVER")/cluster/matrix.py"' in tune
    assert "validation/results/te3nn-v2/<GPU_TYPE>/tune/<RUN_ID>" in tune
    assert '--gpu-name "$TE3NN_GPU_NAMES"' in (CLUSTER / "gpu_tests.sbatch").read_text()


def test_seeded_tuning_accumulates_over_jobs(tmp_path, capsys):
    status, first, roots, _ = tuned(tmp_path / "first", "--dtypes", "float32")
    assert status == 0
    plan_path, _, _ = make_plan(tmp_path / "second", "--workloads", "inference", "backward", "--gpu-type", "h100", roots=roots)
    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1, "triton": 1}, tuner=tune_writer)
    args = argparse.Namespace(plan=plan_path, output=tmp_path / "second-run", gpu_type="h100", python="python", dry_run=False)
    args.seed = first
    assert matrix.tune_matrix(args, executor=cluster, environ=dict(ALLOCATION)) == 0
    record = json.loads((args.output / "tune.json").read_text())
    assert record["status"] == "COMPLETE" and record["seed"]["runs_kept"] == 2 and len(record["runs"]) == 4
    rerun = {command[command.index("--dtype") + 1] for command in cluster.commands}
    assert rerun == {"float64"}  # the seed's completed float32 runs are not repeated
    seeded = json.loads((first / "tune.json").read_text())["files"]
    assert set(seeded) < set(record["files"]) and all(record["files"][name] == seeded[name] for name in seeded)
    frozen = tmp_path / "frozen"
    assert matrix.main(["freeze-tune", "--tune-run", str(args.output), "--output", str(frozen)]) == 0
    make_plan(
        tmp_path / "plan", "--workloads", "inference", "backward", "--tune-cache", str(frozen), roots=roots
    )  # covers all

    class OtherDevice(SyntheticCluster):  # the seed was tuned on another card or stack
        def __call__(self, command, log, env):
            status = super().__call__(command, log, env)
            if command[2] == "run" and status == 0:
                path = Path(command[command.index("--output") + 1]) / "report.json"
                report = json.loads(path.read_text())
                report["runtime"]["gpu"]["name"] = "NVIDIA H100 PCIe"
                path.write_text(json.dumps(report))
            return status

    plan3, _, _ = make_plan(tmp_path / "third", "--workloads", "double-backward", "--gpu-type", "h100", roots=roots)
    args = argparse.Namespace(plan=plan3, output=tmp_path / "third-run", gpu_type="h100", python="python", dry_run=False)
    args.seed = first
    assert (
        matrix.tune_matrix(
            args, executor=OtherDevice({"luna": 1, "triton": 1}, {"luna": 1, "triton": 1}, tuner=tune_writer), environ={}
        )
        == 2
    )
    record = json.loads((args.output / "tune.json").read_text())
    assert record["status"] == "SEED_MISMATCH" and record["seed_mismatch"]["observed"]["device"]["name"] == "NVIDIA H100 PCIe"
    assert len([run for run in record["runs"] if run["tuned_by"] == str(args.output.resolve())]) == 1  # stopped at once
    assert matrix.main(["freeze-tune", "--tune-run", str(args.output), "--output", str(tmp_path / "x")]) == 2
    assert "never frozen" in capsys.readouterr().err
    args = argparse.Namespace(
        plan=plan3, output=tmp_path / "fourth", gpu_type="a100", python="python", dry_run=True, seed=first
    )
    assert matrix.tune_matrix(args, executor=cluster, environ={}) == 2  # plan for h100 run on an a100 lane
    text = (CLUSTER / "tune.sbatch").read_text()
    assert 'seed=(--seed "$SEED")' in text


def test_fastest_arms_never_enter_a_gate_whatever_their_verdict(tmp_path, monkeypatch):
    small_primary_set(monkeypatch)
    status, run, roots, _ = tuned(tmp_path, "--dtypes", "float32", candidate="fastest")
    frozen = tmp_path / "frozen"
    assert status == 0 and matrix.main(["freeze-tune", "--tune-run", str(run), "--output", str(frozen)]) == 0
    plan_path, _, _ = make_plan(
        tmp_path / "plan",
        "--workloads",
        "inference",
        "--dtypes",
        "float32",
        "--tune-cache",
        str(frozen),
        candidate="fastest",
        roots=roots,
    )
    cluster = SyntheticCluster(
        {"luna": 1e-3, "fastest": 0.4e-3}, {"luna": 1000, "fastest": 900}, selected={"fastest": "triton"}
    )
    status, output = run_plan(tmp_path, plan_path, cluster, gpu_type="h100")
    report_path = next((output / "cells").glob("*/pairs/2-candidate/report.json"))
    report = json.loads(report_path.read_text())
    report["conv"]["backend"] = "triton"  # evidence that fails validation: the row is INVALID, not INFORMATIONAL
    report_path.write_text(json.dumps(report))
    collected = collect.collect_matrix([output], driver)
    assert status == 0 and collected["rows"][0]["verdict"] == "INVALID"
    assert collected["summary"]["h100"]["subjects"] == {}  # the fastest arm is excluded by identity


# --- guards of the verdicts ----------------------------------------------------------------------------------------
# Review round 1 removed these checks of collect.py and matrix.py one at a time while the tests above stayed green.
# Every test below fails when the check it names is removed, and asserts the reason, not only the rejection (a
# neighbouring check often rejects the same evidence with another reason).


def rewrite(path, change):
    """Apply ``change`` to the JSON document at ``path``: evidence edited after it was written."""
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


def pair_reports(output, pattern="*"):
    return sorted((output / "cells").glob("*/pairs/{}/report.json".format(pattern)))


DEFAULT_TIMING = {"luna": 1e-3, "codegen": 1e-3, "folded": 1e-3, "triton": 0.8e-3}


def measure(tmp_path, *extra, timing=None, memory=None, gpu_type="4090", **arms):
    """A complete run of an inference-only plan on the synthetic cluster: ``(plan, run directory)``."""
    plan_path, plan, _ = make_plan(tmp_path, "--workloads", "inference", *extra, **arms)
    timing = dict(DEFAULT_TIMING, **(timing or {}))
    memory = dict({backend: 1000 for backend in timing}, **(memory or {}))
    status, output = run_plan(tmp_path, plan_path, SyntheticCluster(timing, memory), gpu_type=gpu_type)
    assert status == 0
    return plan, output


def collected_row(output):
    return collect.collect_matrix([output], driver)["rows"][0]


@pytest.mark.parametrize(
    "family,options,axes,backend",
    [
        (
            "conv-uvu-o3",
            ("--cases", "small-u", "--num-features", "16", "--lmax", "2", "--graphs", "omat-768"),
            {"case": "small-u", "graph": "omat-768"},
            "oeq-nondet",
        ),
        (
            "tp-o3",
            ("--cases", "tp-uvu", "--num-features", "32", "--lmax", "3", "--mul2", "4", "--batch", "4096"),
            {"case": "tp-uvu", "mul2": 4, "batch": 4096},
            "oeq-nondet",
        ),
        (
            "tp-o3",
            ("--cases", "tp-uvw", "--num-features", "16", "--lmax", "2", "--shared-weights", "--batch", "37304"),
            {"case": "tp-uvw", "batch": 37304, "shared_weights": True},
            "luna",
        ),
        (
            "conv-uvu-nosoc",
            ("--lmax", "2", "--num-features", "32", "--lam-max", "2", "--truncate", "--graphs", "spingnn-3408"),
            {"lam_max": 2, "truncate": True, "graph": "spingnn-3408"},
            "folded",
        ),
    ],
)
def test_matrix_runs_new_workloads_and_collects_their_axes(tmp_path, family, options, axes, backend):
    plan, output = measure(tmp_path, "--family", family, *options, baseline=backend, timing={backend: 1e-3})
    cell = plan["cells"][0]
    assert plan["family"] == cell["family"] == family
    assert {key: cell[key] for key in axes} == axes
    results = collect.collect_matrix([output], driver)
    row = results["rows"][0]
    assert row["cell_id"] == matrix.cell_id(cell)
    assert row["family"] == family and row["cell"] == cell and row["primary"] is False
    assert row["arms"]["baseline"]["backend"] == backend
    assert row["verdict"] == ("PASS" if backend == "luna" else "NO_BAR")
    assert row["numerical"] == "NUMERICAL_PASS" and row["performance"] == "PERFORMANCE_PASS"
    assert results["summary"]["4090"]["subjects"] == {}
    assert "| {} | {} |".format(family, row["cell_id"]) in collect.markdown(results)

    axis = next(key for key in axes if key != "graph")
    path = pair_reports(output, "0-baseline")[0]

    def wrong_axis(report):
        report["workload"]["problem"][axis] = "another value"
        report["workload_sha256"] = driver.digest_json(report["workload"])

    rewrite(path, wrong_axis)
    invalid = collected_row(output)
    assert invalid["verdict"] == "INVALID" and "the report's {} is".format(axis) in invalid["reason"]


def dual_bar_runs(tmp_path, candidate_time, candidate_memory, *, gpu_types=None, options=None, other_reference=None):
    roots = {"p2": frozen_tree(tmp_path, "p2")}
    if other_reference:
        roots["other"] = frozen_tree(tmp_path, "other")
    timing = {"luna": 1e-3, "oeq": 0.7e-3, "oeq-nondet": 1.3e-3, "triton": candidate_time}
    memory = {"luna": 1000, "oeq": 1200, "oeq-nondet": 900, "triton": candidate_memory}
    result = {}
    for backend in collect.DUAL_BAR_BACKENDS:
        extra = (options or {}).get(backend, ())
        gpu_type = (gpu_types or {}).get(backend, "4090")
        _, result[backend] = measure(
            tmp_path / backend,
            "--family",
            "conv-uvu-o3",
            "--cases",
            "small-u",
            *extra,
            baseline=backend,
            baseline_tree="other" if other_reference == backend else "p2",
            roots=roots,
            gpu_type=gpu_type,
            timing=timing,
            memory=memory,
        )
    return result


@pytest.mark.parametrize(
    "candidate_time,candidate_memory,expected",
    [(0.7e-3, 900, []), (0.8e-3, 950, ["time", "memory"]), (0.8e-3, 900, ["time"]), (0.7e-3, 950, ["memory"])],
)
def test_dual_bar_compares_time_and_memory_against_independent_minima(tmp_path, candidate_time, candidate_memory, expected):
    outputs = dual_bar_runs(tmp_path, candidate_time, candidate_memory)
    results = collect.collect_matrix([tmp_path, *outputs.values()], driver)
    (verdict,) = results["dual_bar"]
    assert verdict["status"] == ("FAIL" if expected else "PASS") and verdict["failures"] == expected
    assert verdict["time"]["reference"] == "oeq" and verdict["time"]["ratio"] == pytest.approx(candidate_time / 0.7e-3)
    assert verdict["time"]["candidate"] == pytest.approx(candidate_time) and verdict["time"]["limit"] == pytest.approx(0.7e-3)
    assert verdict["memory"]["reference"] == "oeq-nondet" and verdict["memory"]["ratio"] == candidate_memory / 900
    assert len(results["rows"]) == len(verdict["runs"]) == 3
    assert all(row["dual_bar"] == verdict for row in results["rows"])
    assert results["summary"]["4090"]["dual_bar_verdicts"] == {verdict["status"]: 1}
    (luna,) = [row for row in results["rows"] if row["arms"]["baseline"]["backend"] == "luna"]
    assert luna["verdict"] == "PASS" and luna["luna_bar"]["memory_ratio"] == candidate_memory / 1000
    assert "| Dual bar |" in collect.markdown(results)


@pytest.mark.parametrize("change", ["gpu", "seed", "source", "informal", "report"])
def test_dual_bar_requires_matching_formal_evidence_from_each_backend(tmp_path, change):
    gpu_types = {"oeq-nondet": "5090"} if change == "gpu" else None
    options = {"oeq-nondet": ("--seed", "123")} if change == "seed" else None
    if change == "informal":
        options = {"oeq-nondet": ("--informal", "--pairs", "1")}
    other_reference = "oeq-nondet" if change == "source" else None
    outputs = dual_bar_runs(tmp_path, 0.5e-3, 800, gpu_types=gpu_types, options=options, other_reference=other_reference)
    if change == "report":
        rewrite(pair_reports(outputs["oeq-nondet"], "0-baseline")[0], lambda report: report.update(setup_seconds=20))
    results = collect.collect_matrix(outputs.values(), driver)
    assert all(verdict["status"] == "INCOMPLETE" for verdict in results["dual_bar"])
    assert any(verdict["missing_references"] == ["oeq-nondet"] for verdict in results["dual_bar"])
    (nondet,) = [row for row in results["rows"] if row["arms"]["baseline"]["backend"] == "oeq-nondet"]
    if change == "report":
        assert nondet["dual_bar"] == {"status": "INVALID", "reason": "missing or changed pair evidence"}
    elif change == "informal":
        assert "dual_bar" not in nondet and nondet["verdict"] == "NOT_FORMAL"
    else:
        assert nondet["dual_bar"]["missing_references"] == ["luna", "oeq"]


def frozen_cache(tmp_path, *extra, **arms):
    """A tuning run on h100, frozen: ``(frozen cache, roots)``."""
    status, run, roots, _ = tuned(tmp_path, *extra, **arms)
    frozen = tmp_path / "frozen"
    assert status == 0 and matrix.main(["freeze-tune", "--tune-run", str(run), "--output", str(frozen)]) == 0
    return frozen, roots


def one_cell_primary_set(monkeypatch):
    small_primary_set(monkeypatch)
    monkeypatch.setitem(collect.PRIMARY, "graph", ("spingnn-3408",))


GATE_CELL = "l1-u16-lmax2-spingnn-3408-inference-float32"


@pytest.mark.parametrize(
    "seconds,gpu_bytes,verdict,failures",
    [
        (1e-3, 1050, "PASS", []),  # as fast as Luna with exactly 1.05 x its memory: both bounds are inclusive
        (1.05e-3, 1000, "FAIL", ["time"]),  # the time bound has no tolerance
        (1e-3, 1051, "FAIL", ["memory"]),
    ],
)
def test_luna_bar_bounds_are_inclusive_and_time_has_no_tolerance(tmp_path, seconds, gpu_bytes, verdict, failures):
    _, output = measure(tmp_path, timing={"triton": seconds}, memory={"triton": gpu_bytes})
    row = collected_row(output)
    assert row["verdict"] == verdict and row["luna_bar"]["failures"] == failures
    assert row["luna_bar"]["time_ok"] is ("time" not in failures)
    assert row["luna_bar"]["memory_ok"] is ("memory" not in failures)


def test_luna_bar_needs_the_process_gpu_memory_of_both_arms(tmp_path):
    _, output = measure(tmp_path)
    for path in pair_reports(output, "*-baseline"):
        rewrite(path, lambda report: report["memory"]["steady"].pop("gpu_peak_bytes"))
    row = collected_row(output)
    assert row["verdict"] == "INVALID" and row["reason"] == "missing process GPU memory" and "luna_bar" not in row


def test_luna_bar_needs_exactly_one_luna_arm(tmp_path):
    _, output = measure(tmp_path, candidate="luna")
    collected = collect.collect_matrix([output], driver)
    assert collected["rows"][0]["verdict"] == "NO_BAR" and "luna_bar" not in collected["rows"][0]
    assert collected["summary"]["4090"]["subjects"] == {}


def drop_tuning_record(report):
    del report["measurement"]["tuning"]


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda report: report.update(warmup=19), "Insufficient warmup or measured work"),
        (lambda report: report.update(allocation=None), "Formal comparison requires a Slurm GPU allocation"),
        (lambda report: report.update(status="INVALID"), "Incomplete or invalid measurement report"),
        (drop_tuning_record, "Formal conv measurement without a tuning record"),
    ],
)
def test_collect_revalidates_every_report_with_the_drivers_formal_rules(tmp_path, change, reason):
    _, output = measure(tmp_path)
    rewrite(pair_reports(output, "4-baseline")[0], change)
    collected = collect.collect_matrix([output], driver)
    row = collected["rows"][0]
    assert row["verdict"] == "INVALID" and row["reason"].startswith("evidence: " + reason)
    assert only(collected["summary"]["4090"]["subjects"])["luna_bar_gate"] == "FAIL"  # an invalid primary cell


def test_collect_rejects_reports_of_another_workload(tmp_path):
    _, output = measure(tmp_path)
    pristine = {path: path.read_text() for path in pair_reports(output)}
    assert len(pristine) == 10 and collected_row(output)["verdict"] == "PASS"

    def other(key, value):
        def change(report):
            report["workload"][key] = value
            report["workload_sha256"] = driver.digest_json(report["workload"])  # a self-consistent report

        return change

    cases = [
        ("0-candidate", other("workload", "backward"), "report workload differs from the planned cell"),  # another pass
        ("*", other("family", "tri-weighted"), "report workload differs from the planned cell"),  # every report alike
        ("3-baseline", other("seed", 7), "arms measured different workloads"),  # the planned cell, other inputs
    ]
    for pattern, change, reason in cases:
        for path, text in pristine.items():
            path.write_text(text)
        for path in pair_reports(output, pattern):
            rewrite(path, change)
        row = collected_row(output)
        assert (row["verdict"], row["reason"]) == ("INVALID", "evidence: " + reason), pattern


def test_collect_requires_the_plans_tuning_mode_in_every_report(tmp_path):
    _, output = measure(tmp_path)  # a plan without a frozen cache measures the architecture defaults
    rewrite(pair_reports(output, "1-candidate")[0], lambda report: report["measurement"]["tuning"].update(autotune="cache"))
    row = collected_row(output)
    assert row["verdict"] == "INVALID" and "TE3NN_TRITON_AUTOTUNE=cache, the plan measures the defaults (0)" in row["reason"]
    frozen, roots = frozen_cache(tmp_path / "tuned")
    plan_path, plan, _ = make_plan(tmp_path / "plan", "--workloads", "inference", "--tune-cache", str(frozen), roots=roots)
    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900})
    status, output = run_plan(tmp_path, plan_path, cluster, name="frozen-run", gpu_type="h100")
    assert status == 0 and {row["verdict"] for row in collect.collect_matrix([output], driver)["rows"]} == {"PASS"}
    # The frozen cache's digest alone is not enough: with TE3NN_TRITON_AUTOTUNE=0 the library never read it.
    rewrite(pair_reports(output, "1-baseline")[0], lambda report: report["measurement"]["tuning"].update(autotune="0"))
    row = collected_row(output)
    assert (
        row["verdict"] == "INVALID"
        and "TE3NN_TRITON_AUTOTUNE=0 and cache " + plan["tuning"]["cache_sha256"][:12] in row["reason"]
    )


def test_infeasibility_evidence_is_reverified_digest_pattern_and_line(tmp_path):
    plan_path, plan, _ = make_plan(tmp_path, "--workloads", "inference", "--graphs", "md-10k", "--informal", "--pairs", "1")
    cluster = SyntheticCluster(
        {"luna": 1e-3, "triton": 0.5e-3},
        {"luna": 1000, "triton": 900},
        fail=lambda cell, value: OOM if value["--backend"] == "luna" else None,
    )
    status, output = run_plan(tmp_path, plan_path, cluster)
    cell_path = output / "cells" / matrix.cell_id(plan["cells"][0]) / "cell.json"
    log = Path(json.loads(cell_path.read_text())["infeasible"]["arms"]["baseline"]["log"])
    original = log.read_text()
    row = collected_row(output)
    assert status == 0 and (row["verdict"], row["reason"]) == ("INFEASIBLE", "luna out of GPU memory")
    log.write_text(original + "a line added later\n")  # the matched line is still there: only the digest notices
    row = collected_row(output)
    assert row["verdict"] == "INVALID" and "out-of-memory log changed" in row["reason"]
    log.write_text(original)
    # A recorded line that is in the log but is no out-of-memory error, and an out-of-memory line that is not in the log.
    for line in ("Tried to allocate 16.47 GiB", "torch.OutOfMemoryError: CUDA out of memory. (rewritten)"):
        assert (line in original) == (not collect.OUT_OF_MEMORY.search(line))
        rewrite(cell_path, lambda record: record["infeasible"]["arms"]["baseline"].update(line=line))
        row = collected_row(output)
        assert row["verdict"] == "INVALID" and "out-of-memory line not found" in row["reason"], line
    rewrite(cell_path, lambda record: record["infeasible"]["arms"]["baseline"].update(line=OOM))
    assert collected_row(output)["verdict"] == "INFEASIBLE"
    rewrite(cell_path, lambda record: record["infeasible"]["arms"]["baseline"].pop("log_sha256"))
    assert collected_row(output)["verdict"] == "INVALID"  # evidence without a digest is no evidence


def test_reports_marked_experimental_never_enter_a_gate(tmp_path):
    _, output = measure(tmp_path)
    note = "Tier-3: CC 7.0 < 8.0: experimental triton arm (TE3NN_TRITON_ALLOW_SM70=1)"
    rewrite(pair_reports(output, "2-candidate")[0], lambda report: report["conv"].update(experimental=note))
    collected = collect.collect_matrix([output], driver)
    row = collected["rows"][0]
    assert row["verdict"] == "EXPERIMENTAL" and row["experimental"] == ["candidate"] and "luna_bar" not in row
    assert collected["summary"]["4090"]["subjects"] == {}


def test_gates_are_formed_from_formal_rows_with_gate_verdicts_only(tmp_path):
    _, output = measure(tmp_path)
    rows = collect.collect_matrix([output], driver)["rows"]
    assert only(collect.summarize(rows)["4090"]["subjects"])["primary_cells_passing"] == 1
    # Whatever the arms of a row say: neither an informal row nor one of these verdicts ever reaches a gate.
    for change in ({"formal": False}, {"verdict": "NOT_FORMAL"}, {"verdict": "EXPERIMENTAL"}, {"verdict": "INFORMATIONAL"}):
        summary = collect.summarize([dict(row, **change) for row in rows])["4090"]
        assert summary["subjects"] == {} and summary["operator_gates"] == {}, change


def test_invalid_cells_of_informal_plans_never_fail_a_gate(tmp_path):
    plan_path, _, _ = make_plan(tmp_path, "--workloads", "inference", "backward", "--informal", "--pairs", "1")
    cluster = SyntheticCluster(
        {"luna": 1e-3, "triton": 0.5e-3},
        {"luna": 1000, "triton": 900},
        fail=lambda cell, value: cell["workload"] == "backward" and value["--backend"] == "triton",
    )
    status, output = run_plan(tmp_path, plan_path, cluster)
    collected = collect.collect_matrix([output], driver)
    assert status == 1 and [row["verdict"] for row in collected["rows"]] == ["NOT_FORMAL", "INVALID"]
    assert collected["summary"]["4090"]["subjects"] == {}


def test_operator_gate_needs_a_v1_codegen_baseline_and_a_v2_candidate(tmp_path):
    roots = {arm: frozen_tree(tmp_path, arm) for arm in ("v1", "p2")}
    cases = {
        "v2-codegen": dict(baseline="codegen", roots=roots),  # codegen of a tree with the kernel layer is not v1.0
        "v1-folded": dict(baseline="folded", baseline_tree="v1", roots=roots),  # v1.0 is measured with codegen
        "v1-v1": dict(baseline="codegen", candidate="codegen", baseline_tree="v1", roots=dict(roots, p2=roots["v1"])),
    }
    for name, arms in cases.items():
        _, output = measure(tmp_path / name, timing={"triton": 0.5e-3}, memory={"triton": 900}, **arms)
        collected = collect.collect_matrix([output], driver)
        assert collected["rows"][0]["verdict"] == "NO_BAR" and "operator_gate" not in collected["rows"][0], name
        assert collected["summary"]["4090"]["operator_gates"] == {}, name
    _, output = measure(tmp_path / "gate", timing={"triton": 0.5e-3}, baseline="codegen", baseline_tree="v1", roots=roots)
    row = collected_row(output)
    assert [row["arms"][name]["v1_reference"] for name in matrix.ARMS] == [True, False]
    assert row["operator_gate"]["status"] == "OPERATOR_PASS"


def test_operator_gate_requires_the_accepted_comparison_and_its_memory_ratio(tmp_path):
    roots = {arm: frozen_tree(tmp_path, arm) for arm in ("v1", "p2")}
    arms = dict(baseline="codegen", baseline_tree="v1", roots=roots)
    # G3 is inclusive: the same process GPU peak as v1.0 passes.
    _, equal = measure(tmp_path / "equal", timing={"triton": 0.5e-3}, memory={"triton": 1000}, **arms)
    row = collected_row(equal)
    assert row["operator_gate"]["status"] == "OPERATOR_PASS" and row["operator_gate"]["median_ratios"]["gpu"] == 1.0
    # A 5 % gain is no accepted comparison (>= 10 %): the cell fails the operator gate on performance alone.
    _, slow = measure(tmp_path / "slow", timing={"triton": 0.95e-3}, memory={"triton": 1000}, **arms)
    collected = collect.collect_matrix([slow], driver)
    assert collected["rows"][0]["performance"] == "PERFORMANCE_REJECTED"
    assert collected["rows"][0]["operator_gate"] == dict(
        collected["rows"][0]["operator_gate"], status="OPERATOR_FAIL", failures=["performance"]
    )
    assert only(collected["summary"]["4090"]["operator_gates"])["operator_gate"] == "FAIL"
    # Without the recorded ratios of compare-pairs there is no evidence of G3, whatever cell.json says.
    (equal / "cells" / GATE_CELL / "compare-pairs.json").unlink()
    row = collected_row(equal)
    assert row["performance"] == "PERFORMANCE_PASS" and row["operator_gate"]["failures"] == ["memory"]


def test_a_primary_cell_passes_a_gate_only_if_all_its_formal_measurements_pass(tmp_path, monkeypatch):
    one_cell_primary_set(monkeypatch)
    roots = {arm: frozen_tree(tmp_path, arm) for arm in ("v1", "p2")}
    _, fast = measure(tmp_path / "fast", roots=roots)
    entry = only(collect.collect_matrix([fast], driver)["summary"]["4090"]["subjects"])
    assert (entry["luna_bar_gate"], entry["primary_set_size"], entry["primary_cells_passing"]) == ("PASS", 1, 1)
    _, slow = measure(tmp_path / "slow", timing={"triton": 1.2e-3}, roots=roots)  # the same arms, measured again
    entry = only(collect.collect_matrix([fast, slow], driver)["summary"]["4090"]["subjects"])
    assert (entry["luna_bar_gate"], entry["cells"], entry["primary_cells_passing"]) == ("FAIL", 2, 0)
    assert entry["failing_primary"] == [GATE_CELL + " (FAIL, PASS)"]


def test_a_gate_with_only_excluded_cells_is_not_a_pass(tmp_path, monkeypatch):
    one_cell_primary_set(monkeypatch)
    plan_path, _, _ = make_plan(tmp_path, "--workloads", "inference")
    cluster = SyntheticCluster(
        {"luna": 1e-3, "triton": 0.5e-3},
        {"luna": 1000, "triton": 900},
        fail=lambda cell, value: OOM if value["--backend"] == "luna" and value["--steps"] == "200" else None,
    )
    status, output = run_plan(tmp_path, plan_path, cluster)
    collected = collect.collect_matrix([output], driver)
    assert status == 1 and collected["rows"][0]["verdict"] == "INFEASIBLE"  # the reference ran out of memory
    entry = only(collected["summary"]["4090"]["subjects"])
    assert (entry["luna_bar_gate"], entry["primary_cells_excluded"], entry["primary_cells_passing"]) == ("INCOMPLETE", 1, 0)
    assert entry["failing_primary"] == []


def test_a100_and_h100_gates_include_the_float64_cells(tmp_path, monkeypatch):
    one_cell_primary_set(monkeypatch)
    _, output = measure(tmp_path, "--gpu-type", "h100", gpu_type="h100")
    collected = collect.collect_matrix([output], driver)
    assert [(row["cell"]["dtype"], row["primary"]) for row in collected["rows"]] == [("float32", True), ("float64", True)]
    entry = only(collected["summary"]["h100"]["subjects"])
    assert (entry["luna_bar_gate"], entry["primary_set_size"], entry["primary_cells_passing"]) == ("PASS", 2, 2)
    cell = collected["rows"][1]["cell"]
    assert collect.is_primary(cell, "a100") and not collect.is_primary(cell, "4090")  # float64: A100/H100 only
    assert not collect.is_primary(dict(cell, dtype="float32", num_features=128), "a100")
    assert collect.primary_cells("4090") == [GATE_CELL] and len(collect.primary_cells("a100")) == 2


def test_tier3_gpus_form_no_operator_gate_either(tmp_path):
    arms = dict(baseline="codegen", baseline_tree="v1", candidate="folded")
    _, output = measure(tmp_path, timing={"folded": 0.5e-3}, gpu_type="v100", **arms)
    collected = collect.collect_matrix([output], driver)
    summary = collected["summary"]["v100"]
    assert collected["rows"][0]["verdict"] == "NO_BAR" and collected["rows"][0]["arms"]["baseline"]["v1_reference"]
    assert summary["operator_gates"] == {} and summary["subjects"] == {} and summary["gates"].startswith("not applicable")


def test_junit_lane_fails_on_errors(tmp_path):
    path = tmp_path / "junit.xml"
    path.write_text(
        '<?xml version="1.0"?><testsuites><testsuite name="pytest" tests="2" skipped="0" failures="0" errors="1">'
        '<testcase classname="{0}" name="test_x"/><testcase classname="{0}" name="test_y"><error message="boom"/>'
        "</testcase></testsuite></testsuites>".format(GPU_CASE)
    )
    assert collect.junit_counts(path, collect.GPU_TESTS)["gpu_tests_executed"] == 2
    assert collect.main(["junit", "--junit", str(path), "--require-executed", "1"]) == 1


# --- matrix.py: formal-plan refusals, plan and tuning-cache consistency ---------------------------------------------


@pytest.mark.parametrize("key,value", [("pairs", 4), ("warmup", 19), ("blocks", 4), ("steps", 199)])
def test_formal_plans_need_the_full_protocol(tmp_path, key, value):
    with pytest.raises(ValueError, match="A formal plan needs CUDA and at least"):
        make_plan(tmp_path, "--workloads", "inference", "--" + key, str(value))
    assert not (tmp_path / "plan.json").exists()
    informal = make_plan(tmp_path / "informal", "--workloads", "inference", "--informal", "--" + key, str(value))[1]
    assert informal["protocol"][key] == value and informal["formal"] is False


def test_plans_are_rejected_with_their_reason(tmp_path):
    path, plan, roots = make_plan(tmp_path, "--workloads", "inference", "--gpu-type", "4090")

    def rejected(change, reason):
        broken = json.loads(path.read_text())
        change(broken)
        with pytest.raises(ValueError, match=reason):
            matrix.validate_plan(broken, driver)

    rejected(lambda p: p.update(schema=2), "Unsupported plan schema")
    rejected(lambda p: p.update(driver=str(roots["p2"][0] / "tensor_product.py")), "The plan pins another driver")
    rejected(lambda p: p.update(driver_sha256="0" * 64), "The plan pins another driver")
    rejected(lambda p: p.update(device="cpu"), "A formal plan needs CUDA")
    rejected(lambda p: p["protocol"].update(allow_external="yes"), "Invalid protocol value for allow_external")
    rejected(lambda p: p.update(gpu_type="3090"), "Unknown gpu_type '3090'")
    rejected(lambda p: p.update(tuning={"policy": "tuned"}), "The plan has no tuning policy")
    rejected(lambda p: p.pop("tuning"), "The plan has no tuning policy")
    rejected(lambda p: p["cells"].append(dict(p["cells"][0])), "Duplicate cell " + GATE_CELL)
    rejected(lambda p: p.update(cells=[]), "A plan needs at least one cell")
    rejected(
        lambda p: p["arms"]["candidate"].update(source_root=str(tmp_path)), "candidate source root has no te3nn/e3nn package"
    )
    rejected(lambda p: p["arms"]["candidate"]["source"].update(head="b" * 40), "candidate source identity differs")
    assert matrix.validate_plan(json.loads(path.read_text()), driver)["cells"] == plan["cells"]
    manifest = roots["p2"][1]
    original = manifest.read_text()
    rewrite(manifest, lambda record: record.update(note="edited after planning"))  # same driver, root and identity
    rejected(lambda p: None, "baseline manifest changed since planning")
    manifest.write_text(original)
    # Manifests of another driver, or of another root, never make a plan.
    other = frozen_tree(tmp_path / "other-driver", "p2")
    rewrite(other[1], lambda record: record.update(driver_sha256="0" * 64))
    with pytest.raises(ValueError, match="baseline manifest was not made by this driver for"):
        make_plan(tmp_path / "plan-other-driver", "--workloads", "inference", roots=dict(roots, p2=other))
    swapped = dict(roots, p2=(roots["p2"][0], roots["v1"][1]))
    with pytest.raises(ValueError, match="baseline manifest was not made by this driver for"):
        make_plan(tmp_path / "plan-other-root", "--workloads", "inference", roots=swapped)


def test_invalid_pair_evidence_aborts_the_matrix(tmp_path):
    plan_path, plan, _ = make_plan(tmp_path, "--workloads", "inference", "backward")

    class OtherGPU(SyntheticCluster):  # one process ran on another GPU than its memory samples: invalid pair evidence
        def __call__(self, command, log, env):
            status = super().__call__(command, log, env)
            if command[2] == "run" and Path(command[command.index("--output") + 1]).name == "2-candidate":
                path = Path(command[command.index("--output") + 1]) / "report.json"
                rewrite(path, lambda report: report["runtime"]["gpu"].update(uuid="GPU-other"))
            return status

    cluster = OtherGPU({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900})
    status, output = run_plan(tmp_path, plan_path, cluster)
    state = json.loads((output / "matrix.json").read_text())
    assert status == 1 and state["status"] == "ABORTED" and state["cells"] == []
    assert state["error"] == "compare-pairs rejected the evidence as invalid (exit 2)"
    assert cluster.commands[-1][2] == "compare-pairs"  # nothing ran after it: never recorded as a rejected performance
    cell = json.loads((output / "cells" / matrix.cell_id(plan["cells"][0]) / "cell.json").read_text())
    assert cell["status"] == "ABORTED" and "performance" not in cell
    assert [row["verdict"] for row in collect.collect_matrix([output], driver)["rows"]] == ["INVALID", "INCOMPLETE"]


def test_tier3_override_admits_only_triton(tmp_path):
    def plan(backend):
        return {"arms": {"baseline": {"backend": "codegen"}, "candidate": {"backend": backend}}}

    override = {"TE3NN_TRITON_ALLOW_SM70": "1"}
    assert matrix.arm_policy(plan("triton"), "v100", override) == ["candidate"]
    assert matrix.arm_policy(plan("folded"), "v100", override) == []
    for backend in ("fastest", "luna", "oeq"):  # the override is for the Triton experiment, not for other arms
        with pytest.raises(ValueError, match="the {} arm needs compute capability >= 8.0".format(backend)):
            matrix.arm_policy(plan(backend), "v100", override)
    assert matrix.arm_policy(plan("fastest"), "h100", override) == []


def test_measured_and_tuning_processes_get_the_plans_tuning_environment(tmp_path):
    plan_path, _, _ = make_plan(tmp_path, "--workloads", "inference", "--allow-external", "0")
    outer = dict(ALLOCATION, TE3NN_FASTEST_CACHE="0", TE3NN_ALLOW_EXTERNAL="1", TE3NN_BENCH_TUNE_DEVICE="NVIDIA H100 PCIe")
    outer.update(TE3NN_TRITON_AUTOTUNE="1", TE3NN_TUNE_DIR=str(tmp_path / "callers-cache"))  # the caller's shell
    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900})
    status, output = run_plan(tmp_path, plan_path, cluster, environ=outer)
    assert status == 0 and len(cluster.environments) == 14
    for env in cluster.environments:
        assert (env["TE3NN_TRITON_AUTOTUNE"], env["TE3NN_TUNE_DIR"]) == ("0", str(output / "tuning" / "cache"))
        assert (env["TE3NN_FASTEST_CACHE"], env["TE3NN_ALLOW_EXTERNAL"]) == ("1", "0")
        assert "TE3NN_BENCH_TUNE_DEVICE" not in env  # no frozen cache: no device it belongs to
    args = argparse.Namespace(plan=plan_path, output=tmp_path / "tune", gpu_type="4090", python="python", dry_run=False)
    cluster = SyntheticCluster({"triton": 1e-3}, {"triton": 1000}, tuner=tune_writer)
    assert matrix.tune_matrix(args, executor=cluster, environ=outer) == 0 and len(cluster.environments) == 1
    env = cluster.environments[0]
    assert (env["TE3NN_TRITON_AUTOTUNE"], env["TE3NN_TUNE_DIR"]) == ("1", str(args.output / "cache"))
    assert (env["TE3NN_FASTEST_CACHE"], env["TE3NN_ALLOW_EXTERNAL"]) == ("1", "0")
    assert "TE3NN_BENCH_TUNE_DEVICE" not in env and not (tmp_path / "callers-cache").exists()


@pytest.mark.parametrize("run_dir", ["candidate", "3-candidate"])  # the numerical probe, a measured process of a pair
def test_every_probe_and_pair_run_must_apply_the_frozen_tiles(tmp_path, run_dir):
    frozen, roots = frozen_cache(tmp_path)
    plan_path, _, _ = make_plan(
        tmp_path / "plan", "--workloads", "inference", "--dtypes", "float32", "--tune-cache", str(frozen), roots=roots
    )

    class OneDefault(SyntheticCluster):  # one process ran an architecture default although the cache was staged
        def __call__(self, command, log, env):
            status = super().__call__(command, log, env)
            if command[2] == "run" and Path(command[command.index("--output") + 1]).name == run_dir:
                path = Path(command[command.index("--output") + 1]) / "report.json"
                rewrite(path, lambda r: r["conv"]["triton"]["triton_config"]["ops"]["a"]["group:0"].update(source="default"))
            return status

    cluster = OneDefault({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900})
    status, output = run_plan(tmp_path, plan_path, cluster, gpu_type="h100")
    state = json.loads((output / "matrix.json").read_text())
    assert status == 1 and state["status"] == "ABORTED"
    assert state["error"].startswith(run_dir + " of candidate: the frozen tuned configuration was not applied to 1 launch")
    last = cluster.commands[-1]
    assert last[2] == "run" and Path(last[last.index("--output") + 1]).name == run_dir  # the matrix stopped at that run


def test_applied_tuning_errors_name_what_was_not_applied():
    def conv(source="tuned", last_impl="triton", selected=None):
        config = {"ops": {"a": {"group:0": {"unit": "u0", "source": source}}}}
        return {"last_impl": last_impl, "selected_backend": selected, "triton": {"triton_config": config}}

    expected = {"units": ["u0"]}
    assert matrix.applied_tuning_error(expected, conv()) is None and matrix.applied_tuning_error(None, None) is None
    # The recorded configuration may still name tuned tiles when the run fell back to another path.
    assert "the run executed 'folded', not Triton kernels" in matrix.applied_tuning_error(expected, conv(last_impl="folded"))
    assert "(u0: source 'arch-default')" in matrix.applied_tuning_error(expected, conv(source="arch-default"))
    assert "(u0: source None)" in matrix.applied_tuning_error(expected, {"last_impl": "triton"})
    decision = dict(expected, selected_backend="triton")
    assert matrix.applied_tuning_error(decision, conv(selected="triton")) is None
    assert "selected 'luna', the frozen decision is 'triton'" in matrix.applied_tuning_error(decision, conv(selected="luna"))
    external = {"units": [], "selected_backend": "luna"}  # a frozen decision for an external library: no tiles to apply
    assert matrix.applied_tuning_error(external, {"last_impl": "luna", "selected_backend": "luna"}) is None


def test_only_completed_tuning_runs_define_what_must_be_applied():
    cells = [dict(memory_cell(), workload=workload) for workload in ("inference", "backward")]
    first, second = (matrix.cell_id(cell) for cell in cells)
    arms = {
        "baseline": {"backend": "luna", "manifest_sha256": "m"},
        "candidate": {"backend": "fastest", "manifest_sha256": "m"},
    }
    run = {"backend": "fastest", "manifest_sha256": "m", "status": "COMPLETED", "selected_backend": "triton"}
    runs = [
        dict(run, cell_id=first, tuned_units=["u0"]),
        dict(run, cell_id=second, status="OUT_OF_MEMORY", selected_backend=None),  # no evidence of a configuration
        dict(run, cell_id=second, manifest_sha256="another tree", tuned_units=["u1"]),
    ]
    expected = matrix.expected_tuning({"cells": cells, "arms": arms}, {"runs": runs}, driver)
    assert expected == {first: {"candidate": {"units": ["u0"], "selected_backend": "triton"}}}


def test_fastest_tuning_runs_need_a_decision_and_tuned_tiles(tmp_path):
    def no_decision(cell, backend, tune_dir, mode):  # tuned tiles, but the selection never reached the cache
        (tune_dir / tile_file(cell)).write_text("{}")

    def no_tiles(cell, backend, tune_dir, mode):  # a decision for Triton kernels that ran the architecture defaults
        (tune_dir / matrix.FASTEST_FILE).write_text(json.dumps({matrix.cell_id(cell): "triton"}))

    roots = {arm: frozen_tree(tmp_path, arm) for arm in ("v1", "p2")}
    cases = (
        ("decision", no_decision, "wrote no decision"),
        ("tiles", no_tiles, "selected Triton kernels without tuned tiles"),
    )
    for name, tuner, reason in cases:
        status, run, _, _ = tuned(tmp_path / name, "--dtypes", "float32", candidate="fastest", tuner=tuner, roots=roots)
        record = json.loads((run / "tune.json").read_text())
        assert status == 1 and record["status"] == "PARTIAL" and len(record["runs"]) == 2, name
        assert all(entry["status"] == "UNTUNED" and reason in entry["reason"] for entry in record["runs"]), name


def test_frozen_caches_of_fastest_arms_need_the_decisions_file(tmp_path):
    status, run, roots, _ = tuned(tmp_path, "--dtypes", "float32", candidate="fastest")
    assert status == 0
    (run / "cache" / matrix.FASTEST_FILE).unlink()  # the decisions were lost and the manifest was made to match
    files = driver.tune_cache_files(run / "cache")
    rewrite(run / "tune.json", lambda record: record.update(files=files, cache_sha256=driver.digest_json(files)))
    frozen = tmp_path / "frozen"
    assert files and matrix.main(["freeze-tune", "--tune-run", str(run), "--output", str(frozen)]) == 0
    with pytest.raises(ValueError, match="the frozen tuning cache has no backend=fastest decisions"):
        make_plan(
            tmp_path / "plan",
            "--workloads",
            "inference",
            "--dtypes",
            "float32",
            "--tune-cache",
            str(frozen),
            candidate="fastest",
            roots=roots,
        )


def test_only_tuning_runs_with_a_device_and_a_cache_are_frozen(tmp_path, capsys):
    plan_path, _, _ = make_plan(tmp_path / "plan-tune", "--workloads", "inference", "--gpu-type", "h100")
    cluster = SyntheticCluster({}, {}, fail=lambda cell, value: OOM)  # nothing fits: results, but nothing was tuned
    args = argparse.Namespace(plan=plan_path, output=tmp_path / "oom", gpu_type="h100", python="python", dry_run=False)
    assert matrix.tune_matrix(args, executor=cluster, environ={}) == 0
    record = json.loads((args.output / "tune.json").read_text())
    assert record["status"] == "COMPLETE" and record["device"] is None
    assert [run["status"] for run in record["runs"]] == ["OUT_OF_MEMORY"] * 2
    capsys.readouterr()
    assert matrix.main(["freeze-tune", "--tune-run", str(args.output), "--output", str(tmp_path / "f1")]) == 2
    assert "the tuning run has no completed run (no device record)" in capsys.readouterr().err
    status, run, _, _ = tuned(tmp_path / "ok")
    for path in sorted((run / "cache").glob("*.json")):
        path.unlink()  # a complete run whose cache was emptied, with a manifest made to match
    rewrite(run / "tune.json", lambda record: record.update(files={}, cache_sha256=driver.digest_json({})))
    capsys.readouterr()
    assert status == 0 and matrix.main(["freeze-tune", "--tune-run", str(run), "--output", str(tmp_path / "f2")]) == 2
    assert "the tuning run's cache is empty: nothing was tuned" in capsys.readouterr().err
    assert not (tmp_path / "f1").exists() and not (tmp_path / "f2").exists()


def test_frozen_caches_only_serve_their_gpu_type_and_source_trees(tmp_path):
    frozen, roots = frozen_cache(tmp_path)  # tuned on h100 with the triton arm of roots["p2"]
    with pytest.raises(ValueError, match="the frozen tuning cache was tuned on GPU_TYPE=h100, the plan is for a100"):
        make_plan(
            tmp_path / "a100", "--workloads", "inference", "--gpu-type", "a100", "--tune-cache", str(frozen), roots=roots
        )
    _, plan, _ = make_plan(tmp_path / "h100", "--workloads", "inference", "--tune-cache", str(frozen), roots=roots)
    assert matrix.gpu_type_error(plan, "h100") is None
    untyped = dict(plan, gpu_type=None)  # a plan that names no GPU type still measures its cache's GPU type only
    assert matrix.gpu_type_error(untyped, "h100") is None
    assert "tuning cache was tuned on GPU_TYPE=h100, not a100" in matrix.gpu_type_error(untyped, "a100")
    rebuilt = dict(roots, p2=frozen_tree(tmp_path / "rebuilt", "p2"))  # the same backend of another frozen tree
    with pytest.raises(ValueError, match=r"does not cover 2 planned run\(s\)"):
        make_plan(tmp_path / "rebuilt-plan", "--workloads", "inference", "--tune-cache", str(frozen), roots=rebuilt)


def test_frozen_caches_are_verified_against_their_manifest_and_the_plan(tmp_path):
    frozen, roots = frozen_cache(tmp_path)
    plan_path, plan, _ = make_plan(tmp_path / "plan", "--workloads", "inference", "--tune-cache", str(frozen), roots=roots)
    manifest = frozen / "tune.json"
    pristine = manifest.read_text()

    def rejected(reason, change=None, tuning=None):
        """``validate_plan`` rejects the plan (with ``tuning`` edited) after ``change`` edited the cache's manifest."""
        if change is not None:
            rewrite(manifest, change)
        broken = json.loads(plan_path.read_text())
        broken["tuning"].update(tuning or {})
        with pytest.raises(ValueError, match=reason):
            matrix.validate_plan(broken, driver)
        manifest.write_text(pristine)

    rejected("is not a tuning cache", lambda record: record.update(kind="notes"))
    rejected("is not a tuning cache", lambda record: record.update(schema=0))
    # The recorded file list and the recorded digest are both compared with the cache directory.
    rejected("differs from its tune.json", lambda record: record.update(files={}))
    rejected("differs from its tune.json", lambda record: record.update(cache_sha256="0" * 64))
    rejected("tune.json changed since planning", lambda record: record.update(note="edited after planning"))
    # The plan pins the manifest, the cache digest and the GPU type separately.
    rejected("the frozen tuning cache changed since planning", tuning={"cache_sha256": "0" * 64})
    rejected("the frozen tuning cache changed since planning", tuning={"gpu_type": "a100"})
    rejected("expected tuned configurations differ", tuning={"expected": {}})
    assert matrix.validate_plan(json.loads(plan_path.read_text()), driver)["tuning"] == plan["tuning"]
    # Only a COMPLETE, non-empty frozen cache is pinned (a frozen copy edited afterwards).
    arguments = ("--workloads", "inference", "--tune-cache", str(frozen))
    rewrite(manifest, lambda record: record.update(status="PARTIAL"))
    with pytest.raises(ValueError, match=r"is PARTIAL with 2 file\(s\)"):
        make_plan(tmp_path / "partial", *arguments, roots=roots)
    for path in sorted((frozen / "cache").glob("*.json")):
        path.unlink()
    manifest.write_text(pristine)
    rewrite(manifest, lambda record: record.update(files={}, cache_sha256=driver.digest_json({})))
    with pytest.raises(ValueError, match=r"is COMPLETE with 0 file\(s\)"):
        make_plan(tmp_path / "empty", *arguments, roots=roots)


def test_staged_tuning_caches_are_verified_against_the_frozen_digest(tmp_path, monkeypatch):
    frozen, roots = frozen_cache(tmp_path)
    plan_path, _, _ = make_plan(tmp_path / "plan", "--workloads", "inference", "--tune-cache", str(frozen), roots=roots)
    copy_cache = matrix.copy_cache

    def lossy(source, target):  # a copy that lost a file (quota, a concurrent cleanup)
        copy_cache(source, target)
        sorted(Path(target).glob("*.json"))[0].unlink()

    monkeypatch.setattr(matrix, "copy_cache", lossy)
    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900})
    with pytest.raises(ValueError, match="the staged tuning cache differs from the frozen one"):
        run_plan(tmp_path, plan_path, cluster, gpu_type="h100")
    assert cluster.commands == []  # nothing is measured with another configuration than the frozen one
    with pytest.raises(ValueError, match="the staged tuning cache differs from the frozen one"):
        matrix.main(["stage-tune", "--tune-cache", str(frozen), "--output", str(tmp_path / "staged")])


def test_seeds_must_match_the_plan_and_be_tuning_runs(tmp_path, capsys):
    status, first, roots, _ = tuned(tmp_path / "first", "--dtypes", "float32")
    assert status == 0

    def refused(name, plan_path, gpu_type="h100"):
        args = argparse.Namespace(plan=plan_path, output=tmp_path / name, gpu_type=gpu_type, python="python", dry_run=False)
        args.seed = first
        cluster = SyntheticCluster({"luna": 1, "triton": 1}, {"luna": 1, "triton": 1}, tuner=tune_writer)
        capsys.readouterr()
        assert matrix.tune_matrix(args, executor=cluster, environ={}) == 2
        assert cluster.commands == [] and not args.output.exists()
        return capsys.readouterr().err

    arguments = ("--workloads", "inference", "backward")
    internal, _, _ = make_plan(tmp_path / "internal", *arguments, "--gpu-type", "h100", "--allow-external", "0", roots=roots)
    assert "TUNE_REJECTED the seed was tuned with TE3NN_ALLOW_EXTERNAL=1, the plan has 0" in refused("t1", internal)
    untyped, _, _ = make_plan(tmp_path / "untyped", *arguments, roots=roots)  # a plan for any GPU type, tuned on an a100
    assert "was tuned on GPU_TYPE=h100, not a100" in refused("t2", untyped, gpu_type="a100")
    typed, _, _ = make_plan(tmp_path / "typed", *arguments, "--gpu-type", "h100", roots=roots)
    rewrite(first / "tune.json", lambda record: record.update(status="SEED_MISMATCH"))
    assert "is SEED_MISMATCH: never continued" in refused("t3", typed)
    rewrite(first / "tune.json", lambda record: record.update(status="COMPLETE", kind="notes"))
    assert "is not a tuning run (no tune.json of kind te3nn_tune_cache)" in refused("t4", typed)


def test_a_seeds_failed_runs_are_tuned_again(tmp_path):
    plan_path, _, _ = make_plan(
        tmp_path / "plan", "--workloads", "inference", "backward", "--dtypes", "float32", "--gpu-type", "h100"
    )
    crashing = SyntheticCluster(
        {"triton": 1}, {"triton": 1}, tuner=tune_writer, fail=lambda cell, value: cell["workload"] == "backward"
    )
    args = argparse.Namespace(plan=plan_path, output=tmp_path / "partial", gpu_type="h100", python="python", dry_run=False)
    assert matrix.tune_matrix(args, executor=crashing, environ={}) == 1
    record = json.loads((args.output / "tune.json").read_text())
    assert record["status"] == "PARTIAL" and [run["status"] for run in record["runs"]] == ["COMPLETED", "FAILED"]
    healthy = SyntheticCluster({"triton": 1}, {"triton": 1}, tuner=tune_writer)
    resumed = argparse.Namespace(plan=plan_path, output=tmp_path / "resumed", gpu_type="h100", python="python", dry_run=False)
    resumed.seed = args.output
    assert matrix.tune_matrix(resumed, executor=healthy, environ={}) == 0
    assert [command[command.index("--workload") + 1] for command in healthy.commands] == ["backward"]  # only the failure
    record = json.loads((resumed.output / "tune.json").read_text())
    assert record["status"] == "COMPLETE" and record["seed"]["runs_kept"] == 1
    assert sorted((run["cell"]["workload"], run["status"]) for run in record["runs"]) == [
        ("backward", "COMPLETED"),
        ("inference", "COMPLETED"),
    ]


def test_tune_cache_help_says_what_plan_accepts(capsys):
    with pytest.raises(SystemExit):
        matrix.main(["plan", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "a tuning run must be frozen first" in text and "complete tune run" not in text  # cf. `tuning_section`


def test_out_of_memory_evidence_excludes_only_on_its_gpu_type_and_for_its_reference_arm(tmp_path, monkeypatch):
    small_primary_set(monkeypatch)  # spingnn-3408 and md-10k
    cells = ("--workloads", "inference", "--graphs", "spingnn-3408", "md-10k")
    feasibility, _, roots = make_plan(tmp_path, *cells, "--informal", "--pairs", "1")
    timing, memory = {"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900}

    def luna_oom(cell, value):
        return OOM if cell["graph"] == "md-10k" and value["--backend"] == "luna" else None

    assert run_plan(tmp_path, feasibility, SyntheticCluster(timing, memory, fail=luna_oom), name="feasibility-4090")[0] == 0
    formal, plan, _ = make_plan(tmp_path / "plan-formal", "--workloads", "inference", roots=roots)
    for gpu_type in ("4090", "5090"):
        cluster = SyntheticCluster(timing, memory)
        assert run_plan(tmp_path, formal, cluster, name="formal-" + gpu_type, gpu_type=gpu_type)[0] == 0
    rebuilt = dict(roots, p2=frozen_tree(tmp_path / "rebuilt", "p2"))  # the same backends of another frozen tree
    other, _, _ = make_plan(tmp_path / "plan-rebuilt", "--workloads", "inference", roots=rebuilt)
    assert run_plan(tmp_path, other, SyntheticCluster(timing, memory), name="formal-rebuilt")[0] == 0
    runs = [tmp_path / name for name in ("feasibility-4090", "formal-4090", "formal-5090", "formal-rebuilt")]
    summary = collect.collect_matrix(runs, driver)["summary"]
    same = "triton@{0} vs luna@{0}".format(plan["arms"]["baseline"]["manifest_sha256"][:12])
    assert (
        sorted(summary) == ["4090", "5090"]
        and len(summary["4090"]["subjects"]) == 2
        and list(summary["5090"]["subjects"]) == [same]
    )

    def gate(entry):
        return entry["luna_bar_gate"], entry["primary_cells_passing"], entry["primary_cells_excluded"]

    assert gate(summary["4090"]["subjects"][same]) == ("PASS", 1, 1)  # this Luna ran out of memory on a 4090
    another_tree = [entry for key, entry in summary["4090"]["subjects"].items() if key != same]
    assert gate(another_tree[0]) == ("INCOMPLETE", 1, 0)  # no evidence about the Luna of the other frozen tree
    assert gate(summary["5090"]["subjects"][same]) == ("INCOMPLETE", 1, 0)  # nor about a 5090
    assert len(summary["4090"]["infeasible"]) == 1 and summary["5090"]["infeasible"] == []


# --- a report counts only for the cell and arm it is of -------------------------------------------------------------

OTHER_CELL = {
    "family": lambda report: report["workload"].update(family="tri-weighted"),
    "workload": lambda report: report["workload"].update(workload="backward"),
    "dtype": lambda report: report["workload"].update(dtype="float64"),
    "layer": lambda report: report["workload"]["problem"].update(layer=0),
    "num_features": lambda report: report["workload"]["problem"].update(num_features=32),
    "lmax": lambda report: report["workload"]["problem"].update(lmax=3),
    "graph": lambda report: report["workload"]["graph"].update(name="omat-768"),
    "backend": lambda report: report["conv"].update(backend="folded"),
}
NEW_REPORT_FIELDS = ("dtype", "layer", "num_features", "lmax", "graph", "source tree_sha256")


def misattribute(report, field, other_tree):
    """Turn ``report`` into a self-consistent report of another cell or arm, differing in ``field`` only."""
    if field == "source tree_sha256":
        report["source"] = json.loads(Path(other_tree).read_text())  # the validated manifest of another frozen tree
    else:
        OTHER_CELL[field](report)
        report["workload_sha256"] = driver.digest_json(report["workload"])


def test_every_report_field_has_a_misattribution_case():
    assert set(matrix.REPORT_FIELDS) == set(OTHER_CELL) | {"source tree_sha256"}
    assert set(matrix.CELL_KEYS) < set(matrix.REPORT_FIELDS)  # every axis of a cell is compared


@pytest.mark.parametrize("run_dir", ["candidate", "3-candidate"])  # the numerical probe, a measured process of a pair
@pytest.mark.parametrize("field", matrix.REPORT_FIELDS)
def test_the_matrix_stops_at_a_report_of_another_cell_or_arm(tmp_path, field, run_dir):
    plan_path, _, roots = make_plan(tmp_path, "--workloads", "inference")

    class Misattributed(SyntheticCluster):  # one process wrote a valid report, but not of the planned cell and arm
        def __call__(self, command, log, env):
            status = super().__call__(command, log, env)
            if command[2] == "run" and Path(command[command.index("--output") + 1]).name == run_dir:
                path = Path(command[command.index("--output") + 1]) / "report.json"
                rewrite(path, lambda report: misattribute(report, field, roots["v1"][1]))
                driver.validate_report(json.loads(path.read_text()), formal=run_dir != "candidate")  # valid by itself
            return status

    cluster = Misattributed({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900})
    status, output = run_plan(tmp_path, plan_path, cluster)
    state = json.loads((output / "matrix.json").read_text())
    assert status == 1 and state["status"] == "ABORTED" and state["cells"] == []
    assert state["error"].startswith("{} of candidate: the report's {} is ".format(run_dir, field))
    assert "the planned cell {} of the candidate arm (triton) has ".format(GATE_CELL) in state["error"]
    last = cluster.commands[-1]
    assert last[2] == "run" and Path(last[last.index("--output") + 1]).name == run_dir  # the matrix stopped at that run
    assert collected_row(output)["verdict"] == "INVALID"


@pytest.mark.parametrize("field", NEW_REPORT_FIELDS)
def test_collect_rejects_reports_of_another_cell_or_arm(tmp_path, field):
    _, output = measure(tmp_path)
    assert collected_row(output)["verdict"] == "PASS"
    # Every report of the cell alike: self-consistent, consistent with each other, only attributed to the wrong cell.
    for path in pair_reports(output):
        rewrite(path, lambda report: misattribute(report, field, tmp_path / "v1-manifest.json"))
        driver.validate_report(json.loads(path.read_text()))
    collected = collect.collect_matrix([output], driver)
    row = collected["rows"][0]
    assert row["verdict"] == "INVALID" and "metrics" not in row and "luna_bar" not in row
    assert row["reason"].startswith("evidence: baseline report: the report's {} is ".format(field))
    assert "the planned cell {} of the baseline arm (luna) has ".format(GATE_CELL) in row["reason"]
    assert only(collected["summary"]["4090"]["subjects"])["luna_bar_gate"] == "FAIL"


def test_collect_rejects_reports_placed_in_another_cell(tmp_path):
    plan_path, plan, _ = make_plan(tmp_path, "--workloads", "inference", "--lmax", "1", "2")
    cluster = SyntheticCluster({"luna": 1e-3, "triton": 0.5e-3}, {"luna": 1000, "triton": 900})
    status, output = run_plan(tmp_path, plan_path, cluster)
    first, second = (output / "cells" / matrix.cell_id(cell) for cell in plan["cells"])
    assert status == 0 and [row["verdict"] for row in collect.collect_matrix([output], driver)["rows"]] == ["PASS", "PASS"]
    (second / "pairs.json").write_text((first / "pairs.json").read_text())  # the lmax=2 cell counts the lmax=1 runs
    rows = collect.collect_matrix([output], driver)["rows"]
    assert [row["verdict"] for row in rows] == ["PASS", "INVALID"]
    assert rows[1]["reason"].startswith("evidence: baseline report: the report's lmax is 1, the planned cell l1-u16-lmax2-")
    # The candidate's runs counted for the baseline arm: another backend (and, in general, another source tree).
    rewrite(first / "pairs.json", lambda value: [pair.update(baseline=pair["candidate"]) for pair in value["pairs"]])
    row = collect.collect_matrix([output], driver)["rows"][0]
    assert row["verdict"] == "INVALID" and "baseline report ran 'triton'" in row["reason"]


def test_report_cell_check_reads_what_the_driver_records(tmp_path):
    import torch
    from te3nn import o3

    root, manifest = frozen_tree(tmp_path, "p2")
    other_root, other_manifest = frozen_tree(tmp_path, "v1")
    cell = {"layer": 0, "num_features": 2, "lmax": 1, "graph": "smoke", "workload": "backward", "dtype": "float64"}
    arm = {"backend": "folded", "label": "folded", "source": matrix.source_identity(json.loads(manifest.read_text()))}
    plan = {"arms": {"baseline": arm, "candidate": arm}}
    args = argparse.Namespace(family=driver.CONV_FAMILY, device="cpu", seed=1729, backend="folded", **cell)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # like the measurement child
    try:
        handle, step, description = driver.make_workload(args, torch, o3)
        step()
        conv = driver.conv_report(argparse.Namespace(device="cpu"), handle, description, handle.last_impl(), 0.0, {})
    finally:
        torch.set_default_dtype(previous)
    # The driver's own records, as they are read back from report.json: workload, conv and the validated manifest.
    report = {"workload": description, "conv": conv, "source": driver.validate_source(root, manifest)}
    report = json.loads(json.dumps(report, allow_nan=False))
    assert matrix.report_cell_error(plan, "candidate", cell, report) is None
    changes = dict(layer=1, num_features=3, lmax=2, graph="spingnn-3408", workload="inference", dtype="float32")
    for key, value in changes.items():
        problem = matrix.report_cell_error(plan, "candidate", dict(cell, **{key: value}), report)
        assert problem.startswith("the report's {} is {!r}, the planned cell ".format(key, cell[key])), key
        assert problem.endswith("of the candidate arm (folded) has {!r}".format(value)), key
    triton = {"arms": dict(plan["arms"], candidate=dict(arm, backend="triton"))}
    assert "the report's backend is 'folded'" in matrix.report_cell_error(triton, "candidate", cell, report)
    assert matrix.report_cell_error(triton, "baseline", cell, report) is None
    other = dict(arm, source=matrix.source_identity(json.loads(other_manifest.read_text())))
    problem = matrix.report_cell_error({"arms": dict(plan["arms"], candidate=other)}, "candidate", cell, report)
    assert "the report's source tree_sha256 is " + repr(report["source"]["tree_sha256"]) in problem
    for missing in ("workload", "conv", "source"):  # a report without the record is no evidence for any cell
        partial = {key: value for key, value in report.items() if key != missing}
        assert matrix.report_cell_error(plan, "candidate", cell, partial).startswith("the report's ")
