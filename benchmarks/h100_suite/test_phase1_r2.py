"""CPU regressions for the Phase 1 launchers. Run with the fork interpreter."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
import torch
import weakref

import audit_utils as audit
import neutral_fixtures as fixtures
import run_4way_conv as conv
import run_4way_e2e_mlip as e2e
import run_4way_tp as tp
import run_m5_hopper as m5
import run_soc_fp64_h100 as soc
import run_w4c_bench as w4c
import bench_e2e_mlip as bench_e2e

UUID = "12345678-abcd-1234-abcd-123456789abc"


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    # The kernels suite installs private test caches at collection. Launchers require a clean parent.
    for key in ("TE3NN_CACHE_DIR", "TE3NN_TUNE_DIR"):
        monkeypatch.delenv(key, raising=False)
    torch.set_num_threads(1)


@pytest.fixture(scope="module")
def fixture_file(tmp_path_factory):
    root = tmp_path_factory.mktemp("r2-fixture")
    path = root / "tiny.pt"
    torch.save(fixtures.build_fixture("C1", "tiny-8", "float64"), path)
    return path


def test_snapshot_loads_real_fixture(tmp_path, fixture_file):
    snapshot = tmp_path / "snapshot"
    shutil.copytree(conv.REPO / "te3nn", snapshot / "te3nn", ignore=shutil.ignore_patterns("__pycache__"))
    suite = snapshot / "benchmarks/h100_suite"
    suite.mkdir(parents=True)
    shutil.copytree(conv.REPO / "benchmarks/adapters", snapshot / "benchmarks/adapters")
    for name in ("run_w4c_bench.py", "neutral_fixtures.py", "audit_utils.py"):
        shutil.copy(conv.HERE / name, suite)
    # Execute the real bootstrap; exercise load_neutral_fixture through a CPU probe in the bound driver.
    with (suite / "run_w4c_bench.py").open("r+") as stream:
        source = stream.read()
        pos = source.rindex('if __name__ == "__main__":')
        stream.seek(0)
        stream.write(
            source[:pos]
            + """
import te3nn as e3nn, neutral_fixtures, torch
f = torch.load(sys.argv[1], weights_only=True)
spec = build_case_spec("C1")
load_neutral_fixture(sys.argv[1], "C1", "tiny-8", "float64", *spec[:3], f["problem"]["weight_numel"], "cpu")
print(json.dumps([e3nn.__file__, neutral_fixtures.__file__]))
"""
        )
        stream.truncate()
    proc = conv.run_snapshot_worker(NS(snapshot_root=snapshot), [str(fixture_file)], audit.clean_benchmark_env(), 90)
    assert proc.returncode == 0, proc.stderr
    assert list(map(Path, json.loads(proc.stdout))) == [snapshot / "te3nn/__init__.py", suite / "neutral_fixtures.py"]


def test_launcher_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "")
    configs = []

    def capture(command, **kwargs):
        env = kwargs["env"]
        configs.append((env["NVIDIA_TF32_OVERRIDE"], env["CUBLAS_WORKSPACE_CONFIG"]))
        return subprocess.CompletedProcess(command, 1, "", "done")

    monkeypatch.setattr(subprocess, "run", capture)
    e2e.run_cell("o3-l2", "tiny-8", "fp64", "codegen", "forces", tmp_path, NS(warmup=1, repeats=2, timeout=20))
    m5._run_candidate(
        NS(
            paper_raw=tmp_path,
            out_dir=tmp_path,
            arm="stream",
            profile="h100",
            task="forces",
            repeats=2,
            allocation_id="local-test",
            timeout=20,
        ),
        10000,
    )
    assert configs == [("0", ":4096:8")] * 2


def test_fixture_mutations(fixture_file):
    base = torch.load(fixture_file, weights_only=True)
    for change in (
        lambda f: f["graph"].pop("sender_perm"),
        lambda f: f.update(seed=f["seed"] + 1),
        lambda f: f["problem"].update(irreps_out="1x0e"),
        lambda f: f["references"].pop("o3_6"),
    ):
        f = copy.deepcopy(base)
        change(f)
        with pytest.raises((ValueError, KeyError)):
            fixtures.validate_fixture(f)
    f = copy.deepcopy(base)
    f["problem"]["irreps_out"] = "1x0ee"
    f["problem_identity_sha256"] = fixtures.fixture_identity(f)
    with pytest.raises(ValueError, match="unmerged"):
        fixtures.validate_fixture(f)
    # Force several independent edge batches without a production-sized allocation.
    src, dst = (base["graph"][k].repeat(24) for k in ("src", "dst"))
    tensors = {k: v.repeat(24, 1) if k in ("y", "w", "ry", "rw", "sy", "sw") else v for k, v in base["tensors"].items()}
    from te3nn import o3

    with torch.random.fork_rng(devices=[]):
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            kernel = o3.TensorProduct(
                *w4c.build_case_spec("C1"), shared_weights=False, internal_weights=False, backend="codegen"
            )
        finally:
            torch.set_default_dtype(previous)
    frozen = fixtures.frozen_reference(kernel, src, dst, 8, tensors, "cpu")
    direct = fixtures.reference_chain(kernel, {"src": src, "dst": dst, "num_nodes": 8}, tensors)
    assert all(
        (frozen[f"{order}_{i}"] - v).abs().max() < 1e-12 for order, outputs in direct.items() for i, v in enumerate(outputs)
    )


def test_upstream_launcher_and_si(fixture_file, tmp_path):
    for compiled in (False, True):
        output = tmp_path / f"{compiled}.json"
        cmd = [
            sys.executable,
            str(conv.HERE / "run_upstream_e3nn_worker.py"),
            "--device",
            "cpu",
            "--fixture",
            str(fixture_file),
            "--output",
            str(output),
            "--warmup",
            "2",
            "--repeats",
            "4",
            "--order",
            "3",
            "--allocation-id",
            "cpu-proof",
            "--expected-uuid",
            UUID,
        ]
        if compiled:
            cmd += ["--compile", "--compile-backend", "eager"]
        proc = conv.capture_worker(cmd, audit.clean_benchmark_env(), 120)
        row = conv.parse_worker_result(proc, "__UPSTREAM_E3NN_JSON__")
        assert row == json.loads(output.read_text())
        assert row["status"] == "PASS" and row["allocation_id"] == "cpu-proof"
        assert len(row["steady"]["wall_ms"]) == 4 and row["warmup"] == 2
        assert row["ref_sha256"] and len(row["accuracy_tensors"]) == 7
        assert max(v["max_abs_error"] for v in row["accuracy_tensors"]) < 1e-12
        if compiled:
            assert set(row["compile"]["gradient_status"].values()) == {"PASS"}


def test_parent_identity_timeout_and_resume(monkeypatch, tmp_path, fixture_file):
    args = NS(
        upstream_python=audit.DEFAULT_UPSTREAM_PYTHON,
        upstream_wheel=audit.DEFAULT_UPSTREAM_WHEEL,
        snapshot_root=conv.REPO,
        gpu_uuid=UUID,
        allocation_id="paired",
        warmup=1,
        repeats=2,
        worker_timeout=10,
    )
    row = dict(
        status="PASS",
        accuracy_status="PASS",
        determinism_status="PASS",
        timing_status="RECORDED",
        gpu_uuid=UUID,
        allocation_id="other",
        pre_cell_mem_allocated=0,
        fixture_sha256=audit.sha256_file(fixture_file),
    )
    monkeypatch.setattr(conv, "capture_worker", lambda *a: subprocess.CompletedProcess([], 0, json.dumps(row), ""))
    payload = conv.paired_worker(args, ("C1", "tiny-8", "float64", 3), conv.ARMS[1], fixture_file, tmp_path / "row")
    assert payload["status"] == "HOLD" and payload["allocation_id"] == "other"
    assert not conv.worker_is_complete(dict(row, timing_status="HOLD"))
    assert not conv.worker_is_complete(dict(row, status="ERROR"))
    assert conv.worker_is_complete(row)
    monkeypatch.undo()
    proc = conv.capture_worker([sys.executable, "-c", "import time; time.sleep(2)"], audit.clean_benchmark_env(), 0.01)
    assert conv.parse_worker_result(proc, w4c.RESULT_MARKER)["status"] == "TIMEOUT"


def test_tp_formal_cli(tmp_path):
    def launch(*argv, python=sys.executable):
        proc = subprocess.run(
            [str(python), *map(str, argv)],
            cwd="/tmp",
            env=audit.clean_benchmark_env(),
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert proc.returncode == 0, proc.stderr

    path = tmp_path / "tp.pt"
    bundle = tp.build_shared_bundle(
        dict(family="uvu", dtype="float64", lmax=2, batch=4, num_features=64, shared_weights=False), path
    )
    manifest = tmp_path / "manifest.json"
    launch(tp.DRIVER, "snapshot", "--source-root", conv.REPO, "--revision-root", conv.REPO, "--output", manifest)
    for order in (0, 1):
        a, b, out = (tmp_path / f"{label}_{order}" for label in ("a.pt", "b.pt", "run"))
        launch(
            tp.DRIVER,
            "run",
            "--family",
            "tp-o3",
            "--case",
            "tp-uvu",
            "--source-root",
            conv.REPO,
            "--manifest",
            manifest,
            "--num-features",
            64,
            "--batch",
            4,
            "--lmax",
            2,
            "--dtype",
            "float64",
            "--device",
            "cpu",
            "--backend",
            "codegen",
            "--workload",
            ("inference", "backward")[order],
            "--tensor-input",
            path,
            "--tensor-output",
            a,
            "--warmup",
            1,
            "--steps",
            3,
            "--blocks",
            2,
            "--output",
            out,
        )
        launch(
            tp.UPSTREAM,
            "--standalone",
            "--warmup",
            1,
            "--blocks",
            2,
            "--steps",
            3,
            "--problem-file",
            path,
            "--num-features",
            64,
            "--tp-family",
            "uvu",
            "--batch",
            4,
            "--lmax",
            2,
            "--order",
            order,
            "--dtype",
            "float64",
            "--device",
            "cpu",
            "--output",
            tmp_path / "b.json",
            "--tensor-output",
            b,
            python=audit.DEFAULT_UPSTREAM_PYTHON,
        )
        ar = json.loads((out / "report.json").read_text())
        br = json.loads((tmp_path / "b.json").read_text())
        assert ar["determinism_status"] == br["determinism_status"] == "PASS"
        assert len(ar["blocks"]) == 2 and ar["timing_status"] == "CPU_SMOKE_ONLY"
        assert ar["timing_protocol"] == br["timing_protocol"] == "block_elapsed_per_step"
        assert (br["warmup"], br["blocks"], br["steps"]) == (ar["warmup"], len(ar["blocks"]), 3)
        assert [b["steps"] for b in br["timing_blocks"]] == [b["steps"] for b in ar["blocks"]] == [3, 3]
        assert br["cpu_stage_wall_ms"] == [1000 * b["wall_seconds"] / 3 for b in br["timing_blocks"]]
        assert br["output_dim"] == 2240 and br["instructions"] == 11
        assert bundle["archive_sha256"] == br["fixture_sha256"] == ar["workload"]["shared_tensor_fixture_sha256"]
        for artifact in (a, b):
            assert tp.compare_shared_reference(torch, bundle, artifact, order, "float64")["status"] == "PASS"


def test_first_step_determinism():
    first = {"energy": torch.zeros(1), "forces": torch.zeros(2, 3)}
    for repeat in (
        first,
        dict(first, forces=torch.ones(2, 3)),
        dict(first, forces=torch.zeros(3, 2)),
        {"energy": first["energy"]},
    ):
        result = bench_e2e.repeat_verdict(audit.output_signature(first), [audit.output_signature(repeat)] * 2)
        assert result["bitwise_uint8_equal"] == (repeat is first)
        assert result["first_output_sha256"] == audit.output_signature(first)
        assert result["repeat_output_sha256"] == [audit.output_signature(repeat)] * 2


def test_g2_real_run_descriptor():
    from triton.compiler.compiler import CompiledKernel

    kernel = object.__new__(CompiledKernel)
    kernel.name, kernel.hash = "ordinary_A", "test-hash"
    kernel._run = lambda: 42
    with w4c.launched_triton_kernels() as launches:
        assert kernel.run() == 42
    assert launches == {("ordinary_A", "test-hash"): kernel}
    artifact = dict(
        name=kernel.name,
        compiled_hash=kernel.hash,
        ptx_available=True,
        ptx_sha256="ptx",
        ptx_atomic_count=0,
        ptx_bar_sync_count=0,
        n_spills=0,
        metadata_shared_bytes=0,
        cubin=dict(
            cubin_sha256="c",
            sass_sha256="s",
            sass_instruction_count=1,
            sass_unparsed_count=0,
            sass_atomic_count=0,
            sass_bar_sync_count=0,
            sass_stl_count=0,
            sass_ldl_count=0,
            local_bytes=0,
            stack_bytes=0,
            shared_bytes=0,
        ),
    )
    row = dict(
        case="C1",
        order=3,
        pre_cell_mem_allocated=0,
        kernels=[artifact],
        num_a6_kernels=1,
        num_bcd3_kernels=1,
        launched_kernels=[dict(name=kernel.name, compiled_hash=kernel.hash)],
    )
    assert conv.validate_live_cubin_report(row)["status"] == "HOLD"
    complete = dict(row, order=0)
    assert conv.validate_live_cubin_report(complete)["status"] == "PASS"
    assert conv.validate_live_cubin_report(dict(complete, kernels=[artifact, artifact.copy()]))["status"] == "HOLD"
    artifact["cubin"]["sass_stl_count"] = 3
    assert conv.validate_live_cubin_report(row)["status"] == "FAIL"


def test_m5_identity_and_failed_artifacts(monkeypatch, tmp_path):
    path = tmp_path / "forces.pt"
    energy, force = torch.tensor(1.0), torch.zeros(10000, 3)
    torch.save((energy, force), path)
    base = dict(
        status="FIT",
        gpu_uuid=UUID,
        allocation_id="job",
        weight_sha256="a" * 64,
        base_graph_sha256=m5.BASE_GRAPH_SHA256,
        expansion_sha256=m5.FROZEN_EXPANSIONS,
        tensor_output=str(path),
    )
    args = NS(arm="stream", task="forces", out_dir=tmp_path, allocation_id="job", profile="h100")
    for broken in (
        {},
        {"gpu_uuid": None},
        {"weight_sha256": None},
        {"allocation_id": "wrong"},
        {"expansion_sha256": {"10000": m5.BASE_GRAPH_SHA256, "50000": "b" * 64}},
    ):
        monkeypatch.setattr(m5, "_run_candidate", lambda a, n: dict(base, **broken) if a.arm == "stream" else base.copy())
        if broken:
            with pytest.raises(SystemExit):
                m5.verify_fourway_10k(args)
        else:
            assert m5.verify_fourway_10k(args)["status"] == "PASS"
    force[0, 0] = float("nan")
    torch.save((energy, force), path)
    monkeypatch.setattr(m5, "_run_candidate", lambda *a: base.copy())
    with pytest.raises(SystemExit):
        m5.verify_fourway_10k(args)
    row = json.loads((tmp_path / "m5_fourway_10k.json").read_text())
    for arm in row["arms"].values():
        assert arm["accuracy"]["forces"]["nonfinite_count"] == 1
        assert arm["accuracy"]["forces"]["max_abs_error"] is None and arm["accuracy_status"] == "FAIL"


def test_nonfinite_tp_json(tmp_path):
    candidate = tmp_path / "out.pt"
    torch.save((torch.tensor([float("nan"), float("inf")]),), candidate)
    bundle = {"expected": {"o0": (torch.ones(2),)}, "archive_sha256": "test", "problem_identity_sha256": "test"}
    row = tp.compare_shared_reference(torch, bundle, candidate, 0, "float32")
    assert row["status"] == "FAIL"
    report = tmp_path / "report.json"
    audit.atomic_write_json(report, row)
    tensor = json.loads(report.read_text())["tensors"][0]
    assert tensor["tensor"] == "o0_0" and tensor["nonfinite_count"] == 2 and tensor["max_abs_error"] is None
    audit.atomic_write_json(report, {"accuracy_status": "FAIL", "max_abs_error": float("nan")})
    assert json.loads(report.read_text())["max_abs_error"] is None


@pytest.mark.parametrize(
    "pulse_mib,initial_collision,nested,ambiguous",
    [
        (65, False, False, False),
        (67, False, False, False),
        (0, True, False, False),
        (65, True, True, False),
        (65, True, True, True),
    ],
)
def test_process_probe_and_g3_report(monkeypatch, pulse_mib, initial_collision, nested, ambiguous):
    # Exercise the production ctypes reader, including the three queries around the allocation.
    size = 64 * 2**20
    observed = []
    live = {12500: size * 2}

    cache_ops = []

    def synchronize(index):
        assert index == 0
        cache_ops.append("sync")

    class Runtime:
        def cudaMalloc(self, ptr, nbytes):
            assert nbytes.value == size
            assert cache_ops == ["device", "sync"]
            ptr._obj.value = 1234
            cache_ops.append("malloc")
            live[12500] += pulse_mib * 2**20
            if ambiguous:
                live[71] += pulse_mib * 2**20
            return 0

        def cudaFree(self, ptr):
            assert ptr.value == 1234
            cache_ops.append("free")
            live[12500] -= pulse_mib * 2**20
            if ambiguous:
                live[71] -= pulse_mib * 2**20
            return 0

    class Library:
        def nvmlInit_v2(self):
            return 0

        def nvmlShutdown(self):
            return 0

        def nvmlDeviceGetHandleByUUID(self, name, handle):
            observed.append(name.decode())
            return 0

        def nvmlDeviceGetComputeRunningProcesses_v3(self, handle, count, rows):
            count._obj.value = len(live)
            if rows is None:
                return 7
            for row, (pid, used) in zip(rows, live.items()):
                row.pid, row.bytes = pid, used
            return 0

    monkeypatch.setattr(w4c.ctypes, "CDLL", lambda name: Library())
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: NS(uuid=UUID))
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(torch.cuda, "set_device", lambda i: cache_ops.append("device") if i == 0 else pytest.fail())
    monkeypatch.setattr(w4c, "_load_cudart", Runtime)
    monkeypatch.setattr(w4c, "_nspid_values", lambda: (71, 5) if nested else (71,))
    monkeypatch.setattr(w4c.os, "getpid", lambda: 5 if nested else 71)
    if initial_collision:
        live[71] = size
    read, close, info = w4c.make_nvml_reader(0, exclusive_device=not nested)
    failed = ambiguous or not 64 <= pulse_mib <= 66
    if failed:
        live[71] = size
    baseline = read()
    if nested:
        live[12500] += 200 * 2**20
    elif failed:
        live[12500] += 4 * 2**20
    samples = [read() for _ in range(200)]
    row = {
        "steps": 200,
        "nvml_baseline_bytes": baseline,
        "nvml_samples_bytes": samples,
        "nvml_after_sync_bytes": read(),
        "valid_nvml_samples": sum(v is not None for v in samples),
        "all_200_samples_valid": all(v is not None for v in samples),
        **info(),
    }
    assert cache_ops == ["device", "sync", "malloc", "sync", "free", "sync"]
    assert row["exclusive_device_probe"]["allocator"] == "cudaMalloc"
    assert observed == ["GPU-" + UUID]
    if failed:
        assert conv.validate_nvml_o3_report(row)["status"] == "HOLD"
        assert baseline is None and samples == [None] * 200 and row["nvml_after_sync_bytes"] is None
        assert row["nvml_scope_counts"] == {"diagnostic": 202}
        assert row["exclusive_device_probe"]["verified"] is False
        assert row["exclusive_device_probe"]["attempted"] is True
        close()
        return
    assert row["exclusive_device_probe"]["attempted"] is True
    assert row["nvml_scope"] == "per_process_container_verified"
    assert row["exclusive_device_probe"]["host_pid"] == 12500
    if nested:
        assert baseline == size * 2 and samples == [baseline + 200 * 2**20] * 200
        assert row["nvml_after_sync_bytes"] == live[12500]
        assert conv.validate_nvml_o3_report(row)["status"] == "FAIL"
        close()
        return
    assert conv.validate_nvml_o3_report(row)["status"] == "PASS"
    forged = dict(
        row,
        nvml_scope="process_pid",
        nvml_scope_counts={"process_pid": 202},
        exclusive_device_probe={"attempted": True, "verified": False},
    )
    assert conv.validate_nvml_o3_report(forged)["status"] == "HOLD"
    row["nvml_samples_bytes"][-1] += 4 * 2**20
    assert conv.validate_nvml_o3_report(row)["status"] == "FAIL"
    assert conv.validate_nvml_o3_report(dict(row, nvml_scope="exclusive_device_used"))["status"] == "HOLD"
    live[w4c.os.getpid()] = size
    assert read() is None
    del live[12500]
    assert read() is None
    assert info()["nvml_scope_counts"]["diagnostic"] == 2
    close()


def test_conv_main_enters_g3_and_si(monkeypatch, tmp_path, fixture_file):
    # The controller, parsers, cold-cache scopes, six serial launches and final reports are real.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: NS(uuid=UUID))
    monkeypatch.setattr(conv, "cells_for_profile", lambda *args: [("C1", "omat-768", "float32", 0)])
    monkeypatch.setattr(conv, "fixture_path", lambda *args: fixture_file)
    caches, serial = [], []
    fixture_sha = audit.sha256_file(fixture_file)

    def capture(cmd, env, timeout):
        args = cmd
        if "-c" in cmd:
            import ast

            script = next(
                n
                for n in ast.walk(ast.parse(cmd[-1]))
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute) and n.targets[0].attr == "argv"
            )
            args = ast.literal_eval(script.value)

        def arg(k):
            return args[args.index(k) + 1]

        marker = "" if "--worker" not in args else w4c.RESULT_MARKER
        which = arg("--worker") if marker else "bench"
        if "--compile" in args:
            cache = Path(env["HOME"])
            assert cache.is_dir() and not any(cache.iterdir())
            caches.append(cache)
        if which == "nvml_o3_200":
            row = dict(
                status="OK",
                steps=200,
                valid_nvml_samples=200,
                all_200_samples_valid=True,
                nvml_baseline_bytes=1024,
                nvml_after_sync_bytes=1024,
                nvml_samples_bytes=[1024] * 200,
                nvml_scope="process_pid",
                nvml_scope_counts={"process_pid": 202},
                exclusive_device_probe=dict(
                    attempted=True,
                    verified=True,
                    host_pid=11,
                    probe_bytes=64 * 2**20,
                    allocator="cudaMalloc",
                    source="usedGpuMemory",
                    before_bytes=1024,
                    during_bytes=1024 + 64 * 2**20,
                    after_bytes=1024,
                ),
            )
        elif which == "o2_parity":
            row = dict(
                status="OK",
                repeat_total_diff_bytes=0,
                raw_tensor_sha256={"o3_" + k: "a" * 64 for k in ("g", "x", "y", "w", "rx", "ry", "rw")},
            )
            if "--compare-pt" in args:
                assert env["TE3NN_TRITON_BACKWARD_STREAMS"] == "0"
                serial.append((arg("--case"), arg("--dtype")))
                row["vs_forkjoin_total_diff_bytes"] = 0
        elif which == "cubin_audit":
            row = {"status": "HOLD"}
        else:
            order = int(arg("--order"))
            names = (
                ("output",),
                ("dx", "dy", "dw"),
                ("dg", "dx", "dy", "dw"),
                ("d_g", "d_x", "d_y", "d_w", "d_rx", "d_ry", "d_rw"),
            )[order]
            if not marker:
                names = [f"o{order}_{i}" for i in range(len(names))]
            row = dict(
                status="OK" if marker else "PASS",
                gpu_uuid=UUID,
                allocation_id="job",
                pre_cell_mem_allocated=0,
                e3nn_file=str(conv.REPO / "te3nn/__init__.py"),
                timing_status="RECORDED",
                accuracy_status="PASS",
                determinism_status="PASS",
                fixture_sha256=fixture_sha,
                ref_sha256="d" * 64,
                operator_sha256="b" * 64,
                problem_identity_sha256="test-problem",
                accuracy_tensors=[
                    dict(tensor=name, passed=True, max_abs_error=0.0, numel=1, nonfinite_count=0) for name in names
                ],
            )
            if marker and arg("--backend") == "luna" and arg("--graph") == "tiny-8":
                row.update(status="FAIL", accuracy_status="FAIL")
            if marker and arg("--backend") == "oeq_det" and arg("--graph") == "acc-32":
                row["accuracy_tensors"] = []
        return subprocess.CompletedProcess(cmd, 0, marker + json.dumps(row), "")

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(conv, "capture_worker", capture)
    monkeypatch.setattr(sys, "argv", ["conv", "--si-compile", "--out-dir", str(tmp_path), "--allocation-id", "job"])
    conv.main()
    r = json.loads((tmp_path / "fourway_h100.json").read_text())
    large = r["cells"]["C1|omat-768|float32|o0"]
    assert large["te3nn_auto"]["strict_equivalence_pass"]
    assert large["upstream_e3nn_050"]["strict_equivalence_pass"]
    assert not large["luna"]["strict_equivalence_pass"]
    assert not large["oeq_det"]["strict_equivalence_pass"]
    assert r["g3"]["status"] == "PASS" and len(set(serial)) == 6
    assert len(set(caches)) == len(r["si_compile"]) == 18
    assert all(v["status"] == "PASS" for v in r["si_compile"].values())
    assert all(v["status"] == "PASS" for v in r["small_graph_fp64_gate"].values())


def test_soc_formal_matrix(monkeypatch, tmp_path, fixture_file):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: NS(uuid=UUID))
    monkeypatch.setattr(conv, "fixture_path", lambda *a: fixture_file)
    launches = []

    def worker(args, worker, case, dtype, order, graph, extra=()):
        assert args.worker_timeout == 37
        if worker == "cubin_audit":
            assert case.endswith("l3")
            return {"status": "HOLD"}
        assert "--fixture" in extra and str(fixture_file) in extra and case.endswith("l2")
        arm = extra[extra.index("--backend") + 1]
        launches.append((graph, order, arm))
        return dict(
            status="OK",
            gpu_uuid=UUID,
            allocation_id="job",
            fixture_sha256="f" * 64,
            accuracy_status="PASS",
            timing_status="RECORDED",
            determinism_status="PASS",
            ref_sha256="c" * 64,
        )

    monkeypatch.setattr(conv, "run_legacy_worker", worker)
    monkeypatch.setattr(
        conv,
        "capture_worker",
        lambda cmd, env, timeout: subprocess.CompletedProcess(
            cmd, 0, ("__SOC_TR_JSON__" if "--backend" in cmd else "") + json.dumps({"status": "PASS", "gpu_uuid": UUID}), ""
        ),
    )
    monkeypatch.setattr(sys, "argv", ["soc", "--out-dir", str(tmp_path), "--allocation-id", "job", "--worker-timeout", "37"])
    soc.main()
    report = json.loads((tmp_path / "soc_fp64_h100.json").read_text())
    assert len(launches) == 21 and report["paired_comparisons"] == 14
    next(iter(report["cells"].values()))["luna"]["gpu_uuid"] = "other"
    assert len(soc.valid_pairs(report, "job", UUID)) == 13


@pytest.mark.parametrize("arm", ("te3nn_codegen", "te3nn_auto", "luna", "oeq_det"))
def test_actual_codegen_worker_success_row(fixture_file, monkeypatch, capsys, arm):
    from contextlib import ExitStack
    from unittest.mock import patch

    cpu = torch.device("cpu")
    args = NS(case="C1", graph="tiny-8", dtype="float64", fixture=fixture_file, backend=arm, order=3, warmup=2, repeats=4)
    if arm != "te3nn_codegen":
        build = w4c.build_runner

        def cpu_backend(requested, *params):
            apply, _, meta = build("te3nn_codegen", *params)
            return apply, NS(last_impl="triton"), meta

        monkeypatch.setattr(w4c, "build_runner", cpu_backend)
    # Keep the real sampling context while substituting only the GPU handle and byte source.
    sampler = w4c.process_peak
    readings = iter((700, 900)) if arm != "luna" else iter(())

    def reader(index, exclusive_device):
        assert index == 0
        return (
            lambda: next(readings, 400 if arm != "luna" else None),
            lambda: None,
            lambda: {"nvml_scope": "diagnostic" if arm == "luna" else "process_pid"},
        )

    monkeypatch.setattr(w4c, "make_nvml_reader", reader)
    monkeypatch.setattr(w4c, "process_peak", lambda _, exclusive: sampler(NS(type="cuda", index=0), exclusive))

    # All mathematical operations, including the full codegen adjoint chain, run on CPU.
    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self):
            pass

        def elapsed_time(self, other):
            return 1.0

    with ExitStack() as stack:
        stack.enter_context(patch.object(torch, "device", lambda *a: cpu))
        for name in ("synchronize", "set_device", "reset_peak_memory_stats"):
            stack.enter_context(patch.object(torch.cuda, name, lambda *a: None))
        for name in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
            stack.enter_context(patch.object(torch.cuda, name, lambda *a: 0))
        stack.enter_context(patch.object(torch.cuda, "Event", Event))
        stack.enter_context(patch.object(torch.cuda, "is_available", lambda: True))
        stack.enter_context(patch.object(torch.cuda, "get_device_properties", lambda i: NS(uuid=UUID, name="CPU double")))
        w4c.worker_bench(args)
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith(w4c.RESULT_MARKER))
    row = json.loads(line[len(w4c.RESULT_MARKER) :])
    if arm == "luna":
        assert row["process_nvml_peak_bytes"] is None and row["nvml_error"]
    else:
        assert row["process_nvml_peak_bytes"] == 900 and row["nvml_scope"] == "process_pid"
    assert row["accuracy_status"] == "PASS" and row["determinism_status"] == "PASS"
    assert len(row["accuracy_tensors"]) == 7 and row["resolved_backend"]
    assert len(row["raw_stage_gpu_ms"]) == len(row["raw_cum_gpu_ms"]) == args.repeats


def test_e2e_fixture_resume_key(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: NS(uuid=UUID))
    monkeypatch.setattr(e2e, "MODELS", ("o3-l2",))
    monkeypatch.setattr(e2e, "MODES", ("forces",))
    refdir = tmp_path / "ref/o3-l2_smoke_fp64"
    refdir.mkdir(parents=True)
    path = refdir / "upstream-e3nn-050-bundle.pt"
    frozen = {"inputs": {"pos": torch.zeros(1)}, "state_dict": {}, "parameter_names": []}
    torch.save(frozen, path)
    wrong = {"luna"}
    calls = []

    def cell(model, graph, dtype, arm, mode, ref_dir, args):
        calls.append(arm)
        return dict(
            status="PASS",
            accuracy_status="PASS",
            determinism_status="PASS",
            timing_status="RECORDED",
            gpu_uuid="another-card" if arm in wrong else UUID,
            allocation_id="job",
            pre_cell_mem_allocated=0,
            fixture_sha256=audit.sha256_file(path),
            input_sha256=audit.mlip_input_digest(frozen["inputs"], []),
        )

    monkeypatch.setattr(e2e, "run_cell", cell)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "e2e",
            "--graph",
            "smoke",
            "--dtype",
            "fp64",
            "--allocation-id",
            "job",
            "--out-dir",
            str(tmp_path),
            "--ref-root",
            str(tmp_path / "ref"),
            "--resume",
        ],
    )
    e2e.main()
    report = json.loads((tmp_path / "e2e_mlip_4way.json").read_text())
    assert next(iter(report["cells"].values()))["resume_key"]["fixture_sha256"] == audit.sha256_file(path)
    (key,) = report["cells"]
    assert report["cells"][key]["status"] == "HOLD"
    assert report["cells"][key]["arms"]["luna"]["identity_status"] == "HOLD"
    wrong.clear()
    e2e.main()
    report = json.loads((tmp_path / "e2e_mlip_4way.json").read_text())
    assert report["cells"][key]["status"] == "PASS"
    report["cells"][key]["arms"]["luna"]["timing_status"] = "CPU_SMOKE_ONLY"
    audit.atomic_write_json(tmp_path / "e2e_mlip_4way.json", report)
    calls.clear()
    e2e.main()
    assert set(calls) == {"codegen", *e2e.ARMS}
    for field, value in (
        ("allocation_id", "other"),
        ("pre_cell_mem_allocated", 4),
        ("input_sha256", "different"),
        ("fixture_sha256", None),
    ):
        report = json.loads((tmp_path / "e2e_mlip_4way.json").read_text())
        report["cells"][key]["arms"]["oeq"][field] = value
        audit.atomic_write_json(tmp_path / "e2e_mlip_4way.json", report)
        calls.clear()
        e2e.main()
        assert set(calls) == {"codegen", *e2e.ARMS}
    torch.save(dict(frozen, inputs={"pos": torch.ones(1)}), path)
    with pytest.raises(ValueError, match="resume provenance"):
        e2e.main()


def test_e2e_env_a_worker_modes(tmp_path, monkeypatch, capsys):
    exp2 = e2e._experiment_modules()
    bundle = tmp_path / "upstream-e3nn-050-bundle.pt"
    e2e._cpu_bundle("o3-l3", "fp64", "smoke", bundle)
    frozen = torch.load(bundle, map_location="cpu", weights_only=True)
    input_digest = audit.mlip_input_digest(frozen["inputs"], ((k, frozen["state_dict"][k]) for k in frozen["parameter_names"]))
    upstream = e2e._crosscheck_env_b(bundle, "inference", audit.DEFAULT_UPSTREAM_PYTHON, allocation_id="test-job")
    assert upstream["fixture_sha256"] == audit.sha256_file(bundle) and upstream["input_sha256"] == input_digest
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setenv("PHASE1_ALLOCATION_ID", "test-job")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: NS(uuid=UUID))
    workload_class = exp2.Workload
    monkeypatch.setattr(exp2, "Workload", lambda graph, dtype: workload_class(graph, dtype, "cpu"))
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda module: module)
    for name in ("set_device", "synchronize", "empty_cache", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda *args: None)
    for name in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda *args: 0)

    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self):
            pass

        def elapsed_time(self, other):
            return 1.0

    monkeypatch.setattr(torch.cuda, "Event", Event)
    args = NS(
        arm="codegen",
        graph="smoke",
        model="o3-l3",
        dtype="fp64",
        warmup=1,
        repeats=2,
        bundle=bundle,
        ref_dir=tmp_path,
        modes="inference,forces,force_training",
    )
    bench_e2e.worker_run(args)
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith(bench_e2e.RESULT_MARKER))
    row = json.loads(line[len(bench_e2e.RESULT_MARKER) :])
    assert row["input_sha256"] == input_digest and row["fixture_sha256"] == upstream["fixture_sha256"]
    assert (row["gpu_uuid"], row["allocation_id"], row["pre_cell_mem_allocated"]) == (UUID, "test-job", 0)
    for mode, count in (("inference", 2), ("forces", 3), ("force_training", 24)):
        trial = row["modes"][mode]
        assert trial["verification"]["status"] == "ok", trial
        det = trial["determinism"]
        baseline = det["first_output_sha256"]
        assert len(baseline) == count and len(det["repeat_output_sha256"]) == 4
        assert det["bitwise_uint8_equal"] == all(sig == baseline for sig in det["repeat_output_sha256"])


def test_serial_artifacts_from_parity_worker(monkeypatch, tmp_path, capsys):
    from te3nn.kernels.backends.triton import eager

    real_device = torch.device
    cpu = real_device("cpu")
    monkeypatch.setattr(torch, "device", lambda *args: cpu)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *args: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args: None)
    build = w4c.build_runner

    def cpu_runner(backend, *args):
        apply, _, meta = build("te3nn_codegen", *args)
        return apply, NS(last_impl="triton"), meta

    monkeypatch.setattr(w4c, "build_runner", cpu_runner)
    ref = tmp_path / "fj.pt"
    rows = {}
    for mode in ("forkjoin", "serial"):
        serial = mode == "serial"
        monkeypatch.setattr(eager, "_FORK_WORKERS", {} if serial else {"test": 1})
        if serial:
            monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "0")
        w4c.worker_o2_parity(
            NS(
                mode_label=mode,
                dtype="float64",
                case="C1",
                graph="tiny-8",
                graph_cache_dir=tmp_path,
                order=3,
                save_pt=None if serial else ref,
                compare_pt=ref if serial else None,
            )
        )
        line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith(w4c.RESULT_MARKER))
        rows[mode] = json.loads(line[len(w4c.RESULT_MARKER) :])
    assert rows["serial"]["raw_tensor_sha256"] == rows["forkjoin"]["raw_tensor_sha256"]
    assert rows["serial"]["compare_tensor_sha256"] == rows["forkjoin"]["artifact_sha256"]
    assert len(rows["serial"]["raw_tensor_sha256"]) == 7 and rows["serial"]["vs_forkjoin_total_diff_bytes"] == 0


def test_focused_c8_environment_and_historical_resume(tmp_path, monkeypatch):
    import run_w4c_focused as focused

    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: NS(major=9, minor=0, name="CPU double", uuid=UUID))
    graph_cache = tmp_path / "graphs"
    path = tmp_path / "w4c_focused_results.json"

    def worker(cmd, env, timeout_s):
        assert env["NVIDIA_TF32_OVERRIDE"] == "0"
        if "--graph" in cmd:
            return {"status": "OK", "graph": cmd[cmd.index("--graph") + 1]}
        return {"status": "HOLD"}

    monkeypatch.setattr(focused, "run_subproc", worker)
    monkeypatch.setattr(
        sys,
        "argv",
        ["focused", "--resume", "--include-c8-768", "--out-dir", str(tmp_path), "--graph-cache-dir", str(graph_cache)],
    )
    focused.main()
    fresh = json.loads(path.read_text())
    assert set(fresh["resume_key"]) == {
        "graph_digests",
        "gpu_uuid",
        "device_name",
        "compute_capability",
        "git_head",
        "source_sha256",
        "warmup",
        "repeats",
        "exclusive_single_gpu",
    }
    assert fresh["resume_key"]["graph_digests"] == {
        name: audit.sha256_file(graph_cache / f"graph_{name}.pt") for name in ("omat-448", "omat-768", "tiny-8", "acc-32")
    }
    fresh["cells"] = {"C8|float32|o0": {"luna": {"status": "OK", "graph": "omat-768", "old": True}}}
    audit.atomic_write_json(path, fresh)
    focused.main()
    cells = json.loads(path.read_text())["cells"]
    for graph in ("omat-448", "omat-768"):
        for order in range(3):
            rows = cells[f"C8|{graph}|float32|o{order}"]
            assert {row["graph"] for row in rows.values()} == {graph}
    assert cells["C8|omat-768|float32|o0"]["luna"]["old"]
    assert not cells["C8|omat-448|float32|o0"]["luna"].get("old")
    baseline = path.read_bytes()
    monkeypatch.setattr(focused, "run_subproc", lambda *a, **kw: pytest.fail("ran worker on resume mismatch"))
    with monkeypatch.context() as m:
        m.setattr(torch.cuda, "get_device_properties", lambda _: NS(major=9, minor=0, name="CPU double", uuid="different"))
        with pytest.raises(ValueError, match="resume_key"):
            focused.main()
    with monkeypatch.context() as m:
        original = focused.sha256_file
        m.setattr(focused, "sha256_file", lambda p: "different" if p == Path(focused.BASE_SCRIPT) else original(p))
        with pytest.raises(ValueError, match="resume_key"):
            focused.main()
    other_cache = tmp_path / "relabeled"
    shutil.copytree(graph_cache, other_cache)
    graph = focused.build_or_load_graph("omat-768", other_cache)
    graph["src"] = graph["num_nodes"] - 1 - graph["src"]
    torch.save(graph, other_cache / "graph_omat-768.pt")
    with monkeypatch.context() as m:
        m.setattr(sys, "argv", sys.argv + ["--graph-cache-dir", str(other_cache)])
        with pytest.raises(ValueError, match="resume_key"):
            focused.main()
    monkeypatch.setattr(sys, "argv", sys.argv + ["--repeats", "1"])
    with pytest.raises(ValueError, match="resume_key"):
        focused.main()
    assert path.read_bytes() == baseline


@pytest.mark.parametrize("error", ["torch.OutOfMemoryError: allocating", "RuntimeError: CUDA out of memory."])
def test_conv_unmarked_oom(error):
    row = conv.parse_worker_result(subprocess.CompletedProcess([], 1, "", error), w4c.RESULT_MARKER)
    assert row["status"] == "OOM" and error in row["stderr_tail"]
    other = conv.parse_worker_result(subprocess.CompletedProcess([], 1, "", "MemoryError: socket"), w4c.RESULT_MARKER)
    assert other["status"] == "ERROR"


@pytest.mark.parametrize("backend,shared", [("luna", False), ("oeq", True)])
def test_shared_fixture_external_tp_metadata(tmp_path, monkeypatch, backend, shared):
    from benchmarks import test_tensor_product as existing
    from te3nn import o3
    import importlib

    library = existing.fake_luna() if backend == "luna" else existing.fake_oeq(transposed_weights=True)
    monkeypatch.setattr(existing.ADAPTERS.load(backend), "import_library", lambda: library)
    adapters = importlib.import_module(existing.bench.ADAPTER_PACKAGE + "._tensor_product")
    monkeypatch.setattr(adapters, "require_device", lambda torch, device, allow_cpu=False: torch.device(device))
    path = tmp_path / "tp.pt"
    bundle = tp.build_shared_bundle(
        dict(family="uvu", dtype="float64", lmax=1, batch=4, num_features=2, shared_weights=shared), path
    )
    args = existing.conv_args(
        family="tp-o3",
        case="tp-uvu",
        mul2=1,
        batch=4,
        num_features=2,
        lmax=1,
        shared_weights=shared,
        backend=backend,
        tensor_input=path,
    )
    handle, step, description = existing.bench.make_conv_workload(args, torch, o3)
    assert handle.last_impl() == backend and description["problem"]["shared_weights"] is shared
    for value, expected in zip(step(), bundle["expected"]["o1"], strict=True):
        torch.testing.assert_close(value, expected, rtol=1e-9, atol=1e-10)


def test_sass_atomic_variants_and_unreadable_disassembly(tmp_path, monkeypatch):
    from triton.compiler.compiler import CompiledKernel

    compiled = object.__new__(CompiledKernel)
    compiled.name, compiled.hash = "sample", "bound"
    compiled.n_regs, compiled.n_spills = 12, 0
    compiled.metadata = NS(shared=0)
    compiled.asm = {"cubin": b"sample", "ptx": "ret;"}

    paths = {key: tmp_path / key for key in ("ptx", "cubin", "sass")}
    for p in paths.values():
        p.write_text("test")
    kernel = dict(paths, name="kernel", spills=0, smem_bytes=0)
    monkeypatch.setattr(w4c, "CUOBJDUMP", str(paths["cubin"]))

    def dump(cmd, **kwargs):
        return "REG:12 STACK:0 LOCAL:0 SHARED:0" if "--dump-resource-usage" in cmd else paths["sass"].read_text()

    monkeypatch.setattr(subprocess, "check_output", dump)

    def live_status():
        records = w4c.inspect_compiled_triton_kernels(objects=[compiled])
        report = dict(
            pre_cell_mem_allocated=0,
            order=0,
            kernels=records,
            launched_kernels=[{"name": compiled.name, "compiled_hash": compiled.hash}],
        )
        return conv.validate_live_cubin_report(report)["status"]

    for op in ("ATOMG.E.ADD.STRONG.GPU", "REDG.E.ADD", "ATOM.E", "ATOMS", "RED", "REDS.E.ADD"):
        paths["sass"].write_text(f" /*0130*/ @!P2 {op} R0, [R1], R2 ;")
        row = conv.audit_kernel_artifacts(kernel)
        assert row["status"] == live_status() == "FAIL" and row["sass_atomics"] == 1
    for text in ("", "cuobjdump header only", "/*0100*/ ???;", "/*0100*/ GARBAGE R0;"):
        paths["sass"].write_text(text)
        assert conv.audit_kernel_artifacts(kernel)["status"] == live_status() == "HOLD"
    paths["sass"].write_text("  /*0000*/ MOV R1, c[0x0][0x28] ;")
    assert conv.audit_kernel_artifacts(kernel)["status"] == live_status() == "PASS"


@pytest.mark.parametrize("scope", ["process_pid", "process_nspid", "per_process_container_verified"])
def test_every_g3_scope_requires_physical_pulse(scope):
    base = 100 * 2**20
    row = dict(
        steps=200,
        valid_nvml_samples=200,
        all_200_samples_valid=True,
        nvml_baseline_bytes=base,
        nvml_samples_bytes=[base] * 200,
        nvml_after_sync_bytes=base,
        nvml_scope=scope,
        nvml_scope_counts={scope: 202},
    )
    assert conv.validate_nvml_o3_report(row)["status"] == "HOLD"
    valid = dict(
        verified=True,
        attempted=True,
        host_pid=12500,
        before_bytes=base,
        during_bytes=base + 64 * 2**20,
        after_bytes=base,
        probe_bytes=64 * 2**20,
        allocator="cudaMalloc",
        source="usedGpuMemory",
    )
    assert conv.validate_nvml_o3_report(dict(row, exclusive_device_probe=valid))["status"] == "PASS"
    for invalid in (
        {"verified": False},
        {"attempted": False},
        {"before_bytes": 0},
        {"during_bytes": base + 67 * 2**20},
        {"during_bytes": base},
        {"after_bytes": base + 1},
        {"host_pid": 0},
        {"probe_bytes": 1},
    ):
        report = dict(row, exclusive_device_probe=dict(valid, **invalid))
        assert conv.validate_nvml_o3_report(report)["status"] == "HOLD"


def test_upstream_conv_peak_lifecycle():
    import run_upstream_e3nn_worker as upstream

    events = []
    refs = []

    def no_outputs():
        assert all(ref() is None for ref in refs)

    class Tensor:
        def detach(self):
            return self

        def cpu(self):
            return torch.ones(1)

    def run(record_events=False):
        no_outputs()
        events.append("timed" if record_events else "step")
        values = tuple(Tensor() for _ in range(7))
        refs.extend(weakref.ref(v) for v in values)
        return (values, {"stage_gpu_ms": 1, "cum_gpu_ms": 2}) if record_events else values

    def empty():
        no_outputs()
        events.append("empty")

    def peak(_):
        assert sum(ref() is not None for ref in refs) == 7
        events.append("peak")
        return 3 * 2**20

    cuda = NS(
        synchronize=lambda _: events.append("sync"),
        empty_cache=empty,
        reset_peak_memory_stats=lambda _: events.append("reset"),
        max_memory_allocated=peak,
        Event=lambda **kw: NS(record=lambda: None, elapsed_time=lambda _: 1.0),
    )
    outputs, _, _, timings, hashes, allocated = upstream._measure_convolution(NS(cuda=cuda), NS(type="cuda"), run, 3, 2)
    no_outputs()
    assert all(t.device.type == "cpu" for t in outputs)
    assert allocated == 3 and len(timings) == len(hashes) == 2
    assert events.count("timed") == events.count("step") == 3
    assert events[-6:] == ["sync", "empty", "reset", "step", "sync", "peak"]


def test_tp_matrix_forwards_same_timing_flags(tmp_path, monkeypatch):
    row = dict(family="uvu", dtype="float64", lmax=2, batch=4, num_features=64, shared_weights=False, orders=(0,))
    monkeypatch.setattr(tp, "build_matrix", lambda: [row])
    monkeypatch.setattr(
        tp,
        "build_shared_bundle",
        lambda *args: dict(
            seed=1, archive_sha256="a", tensor_sha256={}, problem_identity_sha256="b", expected={"o0": (torch.zeros(1, 1),)}
        ),
    )
    captured = []

    def run(command, **kwargs):
        if "snapshot" not in command:
            captured.append(tuple(int(command[command.index(flag) + 1]) for flag in ("--warmup", "--blocks", "--steps")))
        return subprocess.CompletedProcess(command, 1, "", "mock")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(
        sys, "argv", ["tp", "--device", "cpu", "--out-dir", str(tmp_path), "--warmup", "2", "--blocks", "3", "--steps", "4"]
    )
    tp.main()
    assert captured == [(2, 3, 4)] * 4


def test_standalone_tp_block_boundaries():
    import run_upstream_e3nn_worker as upstream

    clock = []

    class Event:
        def record(self):
            clock.append("record")

        def elapsed_time(self, end):
            return 6.0

    cuda = NS(Event=lambda **kwargs: Event(), synchronize=lambda device: clock.append("sync"))
    _, blocks = upstream._time_tp_blocks(NS(cuda=cuda), NS(type="cuda"), lambda: clock.append("step"), 2, 3, 4)
    assert clock == ["step", "sync", "step", "sync"] + (["record"] + ["step"] * 4 + ["record", "sync"]) * 3
    assert [1000 * block["cuda_seconds"] / block["steps"] for block in blocks] == [1.5] * 3
