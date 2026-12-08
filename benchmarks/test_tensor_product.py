"""Regression contracts for bounded operator measurements and strict evidence."""

import argparse
import copy
import gc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest

spec = importlib.util.spec_from_file_location("tp_benchmark", Path(__file__).with_name("tensor_product.py"))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
BARE_UUID = "f142680b-8e8e-6e5c-5579-255a012bb587"
GPU_UUID = "GPU-" + BARE_UUID
OTHER_UUID = "GPU-f142680b-8e8e-6e5c-5579-255a012bb588"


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


def test_atomic_report_refuses_overwrite_and_nonfinite(tmp_path):
    path = tmp_path / "report.json"
    bench.write_json(path, {"status": "RECORDED"})
    with pytest.raises(FileExistsError):
        bench.write_json(path, {"status": "PASS"})
    assert json.loads(path.read_text()) == {"status": "RECORDED"}
    with pytest.raises(ValueError):
        bench.write_json(tmp_path / "bad.json", {"time": float("nan")})


def test_atomic_report_cleanup_supports_legacy_unlink(tmp_path, monkeypatch):
    original_unlink = Path.unlink

    def legacy_unlink(path):
        return original_unlink(path)

    monkeypatch.setattr(Path, "unlink", legacy_unlink)
    path = tmp_path / "report.json"
    bench.write_json(path, {"phase": "cold"}, replace=True)
    bench.write_json(path, {"phase": "steady"}, replace=True)
    assert json.loads(path.read_text()) == {"phase": "steady"}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_phase_write_rejects_nonfinite_without_losing_previous_state(tmp_path, bad_value):
    path = tmp_path / "phase.json"
    bench.write_json(path, {"phase": "steady"}, replace=True)
    previous = path.read_bytes()
    with pytest.raises(ValueError):
        bench.write_json(path, {"phase": "complete", "memory": bad_value}, replace=True)
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("failure", ["fsync", "publish"])
def test_atomic_write_failure_preserves_destination_and_cleans_temporary(tmp_path, monkeypatch, replace, failure):
    path = tmp_path / "phase.json"
    previous = b'{"phase": "cold"}\n' if replace else None
    if previous is not None:
        path.write_bytes(previous)

    def fail(*args):
        raise OSError("injected persistence failure")

    operation = "fsync" if failure == "fsync" else "replace" if replace else "link"
    monkeypatch.setattr(bench.os, operation, fail)
    with pytest.raises(OSError, match="injected persistence failure"):
        bench.write_json(path, {"phase": "steady"}, replace=replace)
    if replace:
        assert path.read_bytes() == previous
        assert list(tmp_path.iterdir()) == [path]
    else:
        assert not path.exists()
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("replace", [False, True])
def test_atomic_write_syncs_before_publishing(tmp_path, monkeypatch, replace):
    path = tmp_path / "phase.json"
    fsync = bench.os.fsync
    operation = "replace" if replace else "link"
    publish = getattr(bench.os, operation)
    events = []

    def sync(fd):
        events.append("fsync")
        return fsync(fd)

    def publish_after_sync(source, destination):
        assert events == ["fsync"]
        events.append("publish")
        return publish(source, destination)

    monkeypatch.setattr(bench.os, "fsync", sync)
    monkeypatch.setattr(bench.os, operation, publish_after_sync)
    bench.write_json(path, {"phase": "steady"}, replace=replace)
    assert events == ["fsync", "publish"]
    assert json.loads(path.read_text()) == {"phase": "steady"}


def test_phase_writes_do_not_accumulate_encoder_cycles_with_gc_disabled(tmp_path):
    def encoder_functions():
        return {
            id(value)
            for value in gc.get_objects()
            if isinstance(value, types.FunctionType) and value.__module__ == "json.encoder"
        }

    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        before = encoder_functions()
        collections = [generation["collections"] for generation in gc.get_stats()]
        for block in range(128):
            phase = "block-{}".format(block)
            bench.write_json(tmp_path / "phase.json", {"phase": phase, "uuid": GPU_UUID}, replace=True)
            bench.write_json(tmp_path / "ack.json", {"phase": phase}, replace=True)
            bench.write_json(
                tmp_path / "checkpoint.json",
                {"phase": phase, "completed_steps": block * 100, "allocator": {"allocated_bytes": 4096}},
                replace=True,
            )
            if block in (63, 127):
                retained = encoder_functions() - before
                assert not retained, "Repeated status writes retained {} encoder functions".format(len(retained))
        assert [generation["collections"] for generation in gc.get_stats()] == collections
        # Positive control: the observer must detect the old recursive encoder's
        # unreachable cycles while collection stays disabled.
        with (tmp_path / "pretty-control.json").open("w") as handle:
            json.dump({"phase": "control", "allocator": {"allocated_bytes": 4096}}, handle, indent=2)
        assert encoder_functions() > before
    finally:
        gc.collect()
        if was_enabled:
            gc.enable()


def test_import_guard_supports_legacy_path_and_rejects_siblings(tmp_path, monkeypatch):
    def unsupported_relative_check(*args):
        raise AssertionError("is_relative_to is unavailable on supported older Python")

    monkeypatch.setattr(Path, "is_relative_to", unsupported_relative_check, raising=False)
    package = tmp_path / "e3nn"
    modules = {"e3nn": argparse.Namespace(__file__=str(package / "__init__.py"))}
    monkeypatch.setattr(bench, "sys", argparse.Namespace(modules=modules))
    assert bench.assert_imports(tmp_path) == {"e3nn": str(package / "__init__.py")}
    modules["e3nn.foreign"] = argparse.Namespace(__file__=str(tmp_path / "e3nn-other" / "foreign.py"))
    with pytest.raises(ValueError, match="Foreign e3nn import"):
        bench.assert_imports(tmp_path)


def test_source_guard_rejects_nonanchor_mutation(tmp_path):
    package = tmp_path / "e3nn"
    package.mkdir()
    for name in ["__init__"] + ["source_{}".format(i) for i in range(20)]:
        (package / (name + ".py")).write_text("value = 1\n")
    files = bench.source_files(tmp_path)
    manifest = tmp_path / "manifest.json"
    bench.write_json(
        manifest,
        {
            "schema": 1,
            "root": str(tmp_path),
            "head": "a" * 40,
            "files": files,
            "tree_sha256": bench.digest_json(files),
            "driver_sha256": bench.digest_file(bench.__file__),
        },
    )
    bench.validate_source(tmp_path, manifest)
    (package / "source_19.py").write_text("value = 2\n")
    with pytest.raises(ValueError, match="manifest mismatch"):
        bench.validate_source(tmp_path, manifest)


@pytest.mark.parametrize("problem", ["wrong_uuid", "missing", "extra_context", "duplicate", "pid_reused"])
def test_process_sampling_fails_closed(monkeypatch, problem):
    identity = {"pid": 7, "start_ticks": 100}
    monkeypatch.setattr(
        bench, "process_identity", lambda pid: {**identity, "start_ticks": 101} if problem == "pid_reused" else identity
    )
    monkeypatch.setattr(bench, "host_sample", lambda pid: {"VmRSS": 12, "VmHWM": 15})
    row = {"pid": 7, "uuid": GPU_UUID, "bytes": 1024}
    rows = [] if problem == "missing" else [{**row, "uuid": OTHER_UUID}] if problem == "wrong_uuid" else [row]
    if problem == "extra_context":
        rows.append({**row, "uuid": OTHER_UUID})
    if problem == "duplicate":
        rows.append(dict(row))
    monkeypatch.setattr(bench, "gpu_rows", lambda: rows)
    with pytest.raises(ValueError):
        bench.sample_process(identity, GPU_UUID)


@pytest.mark.parametrize("representation", [BARE_UUID, GPU_UUID, BARE_UUID.upper(), "GPU-" + BARE_UUID.upper()])
def test_real_torch_nvml_uuid_formats_match(monkeypatch, representation):
    identity = {"pid": 7, "start_ticks": 100}
    raw_line = "7, {}, 512".format(GPU_UUID)
    monkeypatch.setattr(bench, "process_identity", lambda pid: identity)
    monkeypatch.setattr(bench, "host_sample", lambda pid: {"VmRSS": 12, "VmHWM": 15})
    monkeypatch.setattr(bench.subprocess, "run", lambda *args, **kwargs: argparse.Namespace(stdout=raw_line + "\n"))
    sample = bench.sample_process(identity, representation)
    assert sample["gpu_uuid"] == GPU_UUID
    assert sample["gpu_bytes"] == 512 * 1024 * 1024
    assert sample["gpu_row"]["raw_line"] == raw_line
    assert sample["gpu_row"]["uuid_raw"] == GPU_UUID


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        0,
        "GPU-A",
        "GPU-GPU-" + BARE_UUID,
        "MIG-" + BARE_UUID,
        BARE_UUID.replace("-", ""),
        "{" + BARE_UUID + "}",
        BARE_UUID + " ",
        "gpu-" + BARE_UUID,
    ],
)
def test_uuid_normalization_rejects_other_identifiers(invalid):
    with pytest.raises(ValueError, match="Invalid physical GPU UUID"):
        bench.normalize_gpu_uuid(invalid)


def test_wrong_uuid_retains_actual_nvml_row(monkeypatch):
    identity = {"pid": 7, "start_ticks": 100}
    raw_line = "7, {}, 512".format(OTHER_UUID)
    monkeypatch.setattr(bench, "process_identity", lambda pid: identity)
    monkeypatch.setattr(bench, "host_sample", lambda pid: {"VmRSS": 12, "VmHWM": 15})
    monkeypatch.setattr(bench.subprocess, "run", lambda *args, **kwargs: argparse.Namespace(stdout=raw_line + "\n"))
    with pytest.raises(bench.GPUProcessEvidenceError) as caught:
        bench.sample_process(identity, BARE_UUID)
    assert caught.value.diagnostics["observed_rows"][0]["raw_line"] == raw_line
    assert caught.value.diagnostics["expected_uuid"] == GPU_UUID


@pytest.mark.parametrize("family", bench.FAMILIES)
@pytest.mark.parametrize("workload", ["inference", "backward", "double-backward"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_real_workloads_reuse_inputs_and_release_graph(family, workload, dtype):
    import torch
    from te3nn import o3

    args = argparse.Namespace(
        family=family,
        mul=3,
        ell=2,
        outputs="all",
        weights="shared",
        alias_inputs=False,
        dtype=dtype,
        device="cpu",
        seed=1729,
        batch=2,
        workload=workload,
    )
    _, step, description = bench.make_workload(args, torch, o3)
    first, second = step(), step()
    assert all(value.grad_fn is None for value in second)
    assert all(torch.isfinite(value).all() for value in second)
    assert all(value.shape == repeated.shape and torch.equal(value, repeated) for value, repeated in zip(first, second))
    if workload != "inference":
        assert all(value.norm() > 0 for value in first[1:])
    _, other_step, other_description = bench.make_workload(copy.copy(args), torch, o3)
    assert description == other_description
    assert all(torch.equal(value, repeated) for value, repeated in zip(first, other_step()))


@pytest.mark.parametrize("weights", ["shared", "unshared"])
def test_alias_input_double_backward_and_weight_participation(weights):
    import torch
    from te3nn import o3

    args = argparse.Namespace(
        family="tri-weighted",
        mul=3,
        ell=1,
        outputs="all",
        weights=weights,
        alias_inputs=True,
        dtype="float64",
        device="cpu",
        seed=1729,
        batch=2,
        workload="double-backward",
    )
    _, step, description = bench.make_workload(args, torch, o3)
    values = step()
    assert len(values) == 4  # output, shared-input force, input loss gradient, weight loss gradient
    assert description["input_digests"]["input2"]["alias_of"] == "input1"
    assert all(torch.isfinite(value).all() and value.norm() > 0 for value in values)


def test_cpu_preflight_cannot_be_formal_acceptance():
    report = {
        "schema": 1,
        "status": "RECORDED",
        "passed": False,
        "run_complete": True,
        "errors": [],
        "returncode": 0,
        "mode": "measure",
        "workload": {},
        "workload_sha256": bench.digest_json({}),
        "source": {"files": {str(i): "a" * 64 for i in range(20)}, "driver_sha256": "b" * 64},
        "driver_sha256": "b" * 64,
        "numerical": {"finite": True},
        "runtime": {},
        "allocation": None,
    }
    report["source"]["tree_sha256"] = bench.digest_json(report["source"]["files"])
    with pytest.raises(ValueError, match="Slurm GPU"):
        bench.validate_report(report)


def paired_fixture(tmp_path, ratio=0.8):
    pairs = []
    serial = 0
    files = {"e3nn/__init__.py": "a" * 64, **{"e3nn/file{}.py".format(i): "a" * 64 for i in range(20)}}
    for index in range(5):
        order = ["baseline", "candidate"] if index % 2 == 0 else ["candidate", "baseline"]
        pair = {"order": order}
        for arm in order:
            serial += 1
            folder = tmp_path / "{}-{}".format(index, arm)
            folder.mkdir()
            samples = [
                {
                    "phase": phase,
                    "VmRSS": 100,
                    "VmHWM": 120,
                    "gpu_bytes": 1000,
                    "pid": serial,
                    "start_ticks": 1000 + serial,
                    "gpu_uuid": "GPU-A",
                }
                for phase in ("cold", "steady")
            ]
            bench.write_json(folder / "samples.json", samples)
            report = {
                "schema": 1,
                "status": "RECORDED",
                "passed": False,
                "run_complete": True,
                "errors": [],
                "returncode": 0,
                "mode": "measure",
                "workload": {},
                "workload_sha256": bench.digest_json({}),
                "source": {"files": files, "tree_sha256": bench.digest_json(files), "driver_sha256": "b" * 64},
                "driver_sha256": "b" * 64,
                "measurement": {"sample_interval_seconds": 0.2, "sampler": "independent_parent_process"},
                "numerical": {"finite": True},
                "runtime": {"gpu": {"uuid": "GPU-A"}},
                "allocation": "job",
                "hostname": "node",
                "warmup": 20,
                "process": {"pid": serial, "start_ticks": 1000 + serial},
                "pid": serial,
                "started_monotonic_ns": serial * 100,
                "finished_monotonic_ns": serial * 100 + 50,
                "blocks": [{"steps": 200, "wall_seconds": ratio if arm == "candidate" else 1.0} for _ in range(5)],
                "memory": {
                    "scope": "child_pid_and_uuid",
                    "window": "post_setup_through_measurement",
                    "samples_sha256": bench.digest_file(folder / "samples.json"),
                    **{phase: bench.summarize_samples(samples, phase) for phase in ("cold", "steady")},
                },
            }
            path = folder / "report.json"
            bench.write_json(path, report)
            pair[arm] = str(path)
        pairs.append(pair)
    path = tmp_path / "pairs.json"
    bench.write_json(path, {"pairs": pairs})
    return argparse.Namespace(pairs=path, output=tmp_path / "comparison.json"), pairs


def numerical_fixture(tmp_path, monkeypatch, baseline, candidate):
    import torch

    _, pairs = paired_fixture(tmp_path)
    paths = [Path(pairs[0][arm]) for arm in ("baseline", "candidate")]
    artifacts = {}
    for path, tensor in zip(paths, (baseline, candidate)):
        artifact = path.with_name("tensors.pt")
        artifact.write_bytes(b"Controlled tensor loader fixture")
        report = json.loads(path.read_text())
        report["numerical"]["artifact"] = {"path": str(artifact), "sha256": bench.digest_file(artifact)}
        path.write_text(json.dumps(report))
        artifacts[str(artifact)] = (tensor,)

    def load_fixture(path, map_location, weights_only):
        # Protocol tests remain collectable on Torch 1.11, without enabling unsafe loading.
        assert map_location == "cpu" and weights_only is True
        return artifacts[path]

    monkeypatch.setattr(torch, "load", load_fixture)
    return argparse.Namespace(baseline=paths[0], candidate=paths[1], output=tmp_path / "numerical.json")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_numerical_comparison_records_explicit_tolerances(tmp_path, monkeypatch, dtype):
    import torch

    baseline = torch.tensor([0.0, 1.0], dtype=getattr(torch, dtype))
    args = numerical_fixture(tmp_path, monkeypatch, baseline, baseline.clone())
    bench.compare_tensors(args)
    report = json.loads(args.output.read_text())
    expected = {"rtol": 1.3e-6, "atol": 1e-5} if dtype == "float32" else {"rtol": 1e-9, "atol": 1e-10}
    assert report["tensor_tolerances"] == [{"dtype": "torch." + dtype, **expected}]
    assert report["tolerance"] == "explicit_dtype_tolerances_v1"
    assert report["comparator_sha256"] == bench.digest_file(bench.__file__)


@pytest.mark.parametrize("dtype,delta", [("float32", 2e-5), ("float64", 1e-8)])
@pytest.mark.parametrize("magnitude", [0.0, 1.0])
def test_numerical_comparison_rejects_relaxed_gate(tmp_path, monkeypatch, dtype, delta, magnitude):
    import torch

    baseline = torch.tensor([magnitude], dtype=getattr(torch, dtype))
    candidate = baseline + delta
    args = numerical_fixture(tmp_path, monkeypatch, baseline, candidate)
    with pytest.raises(AssertionError):
        bench.compare_tensors(args)
    assert not args.output.exists()


@pytest.mark.parametrize("candidate_dtype", ["float32", "int64"])
def test_numerical_comparison_rejects_dtype_mismatch(tmp_path, monkeypatch, candidate_dtype):
    import torch

    baseline = torch.ones(1, dtype=torch.float64)
    candidate = torch.ones(1, dtype=getattr(torch, candidate_dtype))
    args = numerical_fixture(tmp_path, monkeypatch, baseline, candidate)
    with pytest.raises(ValueError, match="matching float32 or float64"):
        bench.compare_tensors(args)


def test_formal_pairs_require_measured_benefit(tmp_path):
    args, _ = paired_fixture(tmp_path, ratio=1.0)
    with pytest.raises(SystemExit):
        bench.compare_pairs(args)
    assert json.loads(args.output.read_text())["status"] == "PERFORMANCE_REJECTED"


def test_formal_pairs_accept_only_performance(tmp_path):
    args, _ = paired_fixture(tmp_path)
    bench.compare_pairs(args)
    result = json.loads(args.output.read_text())
    assert result["status"] == "PERFORMANCE_PASS"
    assert result["requires_separate_numerical_acceptance"] is True


@pytest.mark.parametrize("problem", ["window", "uuid", "workload", "source", "samples", "warmup", "blocks", "pid"])
def test_formal_pairs_reject_invalid_evidence(tmp_path, problem):
    args, pairs = paired_fixture(tmp_path)
    path = Path(pairs[1]["candidate"])
    report = json.loads(path.read_text())
    if problem == "window":
        report["started_monotonic_ns"] = 1
    elif problem == "uuid":
        report["runtime"]["gpu"]["uuid"] = "GPU-B"
    elif problem == "workload":
        report["workload"] = {"batch": 1}
        report["workload_sha256"] = bench.digest_json(report["workload"])
    elif problem == "source":
        report["source"]["files"]["e3nn/file1.py"] = "c" * 64
        report["source"]["tree_sha256"] = bench.digest_json(report["source"]["files"])
    elif problem == "samples":
        (path.parent / "samples.json").write_text("[]\n")
    elif problem == "warmup":
        report["warmup"] = 19
    elif problem == "blocks":
        report["blocks"].pop()
    else:
        report["process"]["pid"] = 1
        report["pid"] = 1
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        bench.compare_pairs(args)


# --- conv-uvu-soc: SpinGNN convolution family, its options, adapters and graphs ---------------------------------

ADAPTERS = bench.load_adapters()
PROBLEMS = importlib.import_module(bench.ADAPTER_PACKAGE + "._spingnn_problems")
EXISTING_FAMILIES = ("tri-unweighted", "tri-weighted", "uvuv-scalar-left", "uvuv-scalar-right", "uvuv-scalar-output")


def conv_args(**overrides):
    values = dict(
        family=bench.CONV_FAMILY,
        workload="backward",
        seed=1729,
        dtype="float64",
        device="cpu",
        backend="codegen",
        num_features=1,
        lmax=1,
        layer=1,
        graph="smoke",
    )
    values.update(overrides)
    return argparse.Namespace(**values)


@pytest.fixture
def float64_default():
    """The child sets the measured dtype as default before building; T-e3nn builds Wigner buffers in it."""
    import torch

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def relative_error(a, b):
    scale = b.abs().max().item() if b.numel() else 0.0
    difference = (a - b).abs().max().item() if a.numel() else 0.0
    return difference / scale if scale > 0 else difference


def parse_workload(*argv):
    parser = argparse.ArgumentParser()
    bench.add_workload(parser)
    args = parser.parse_args(["--source-root", "src", "--manifest", "manifest.json"] + list(argv))
    bench.validate_conv_args(parser, args)
    return args


def test_named_operators_extend_the_family_and_workload_lists():
    assert bench.FAMILIES == EXISTING_FAMILIES + ("conv-uvu-soc", "conv-uvu-o3", "tp-o3", "conv-uvu-nosoc")
    assert bench.WORKLOADS == ("inference", "backward", "double-backward", "triple-backward")
    assert set(bench.CONV_DEFAULTS) == set(bench.CONV_SMOKE) == set(bench.CONV_OPTIONS)
    assert bench.CONV_BACKENDS == ("codegen", "folded", "triton", "luna", "oeq", "fastest")
    assert bench.BACKENDS == bench.CONV_BACKENDS + ("oeq-nondet",)
    assert bench.INFORMATIONAL_BACKENDS == ("fastest",) and bench.TUNED_BACKENDS == ("triton", "fastest")
    assert set(bench.CONV_GRAPHS) == set(PROBLEMS.GRAPHS)


def test_generic_defaults_are_the_parser_defaults():
    args = parse_workload("--family", "tri-weighted", "--workload", "inference")
    assert {name: getattr(args, name) for name in bench.GENERIC_DEFAULTS} == bench.GENERIC_DEFAULTS
    assert all(getattr(args, name) is None for name in bench.CONV_OPTIONS)


@pytest.mark.parametrize(
    "argv",
    [
        ("--family", "tri-weighted", "--workload", "inference", "--backend", "folded"),
        ("--family", "uvuv-scalar-left", "--workload", "backward", "--graph", "smoke"),
        ("--family", "tri-unweighted", "--workload", "inference", "--num-features", "4"),
        ("--family", "uvuv-scalar-output", "--workload", "triple-backward"),
        ("--family", "conv-uvu-soc", "--workload", "inference", "--batch", "2"),
        ("--family", "conv-uvu-soc", "--workload", "inference", "--mul", "3"),
        ("--family", "conv-uvu-soc", "--workload", "inference", "--alias-inputs"),
        ("--family", "conv-uvu-soc", "--workload", "inference", "--weights", "unshared"),
        ("--family", "conv-uvu-soc", "--workload", "inference", "--outputs", "all"),
        ("--family", "conv-uvu-soc", "--workload", "inference", "--lmax", "0"),
        ("--family", "conv-uvu-soc", "--workload", "inference", "--num-features", "0"),
        ("--family", "conv-uvu-soc", "--workload", "inference", "--backend", "cueq"),
        ("--family", "conv-uvu-soc", "--workload", "inference", "--layer", "2"),
        ("--family", "conv-uvu-soc", "--workload", "inference", "--graph", "md-100k"),
    ],
)
def test_conv_option_validation_fails_closed(argv):
    with pytest.raises(SystemExit):
        parse_workload(*argv)


def test_conv_options_default_to_the_gate_configuration():
    args = parse_workload("--family", "conv-uvu-soc", "--workload", "triple-backward")
    assert {name: getattr(args, name) for name in bench.CONV_OPTIONS} == bench.CONV_DEFAULTS
    assert bench.CONV_DEFAULTS == {"backend": "codegen", "num_features": 16, "lmax": 2, "layer": 1, "graph": "spingnn-3408"}
    args = parse_workload(
        "--family", "conv-uvu-soc", "--workload", "backward", "--backend", "luna", "--num-features", "32", "--lmax", "3"
    )
    assert (args.backend, args.num_features, args.lmax, args.layer, args.graph) == ("luna", 32, 3, 1, "spingnn-3408")


@pytest.mark.parametrize(
    "case, shapes",
    [
        ("small-u", ((16, 2), (16, 3))),
        ("nequip-std", ((32, 2), (32, 3), (64, 2), (64, 3))),
        ("sevennet-0", ((128, 2), (128, 3))),
        ("nequip-xl", ((64, 3), (128, 3), (64, 4), (128, 4))),
    ],
)
def test_o3_conv_cli_accepts_all_documented_shapes(case, shapes):
    for features, lmax in shapes:
        args = parse_workload(
            "--family",
            "conv-uvu-o3",
            "--workload",
            "inference",
            "--case",
            case,
            "--num-features",
            str(features),
            "--lmax",
            str(lmax),
            "--backend",
            "oeq-nondet",
        )
        assert bench.conv_options(args) == {
            "backend": "oeq-nondet",
            "case": case,
            "num_features": features,
            "lmax": lmax,
            "graph": "spingnn-3408",
        }


@pytest.mark.parametrize(
    "family, options",
    [
        ("conv-uvu-o3", ["--case", "nequip-xl", "--lmax", "2"]),
        ("conv-uvu-o3", ["--case", "tp-uvw"]),
        ("conv-uvu-o3", ["--lam-max", "2"]),
        ("conv-uvu-nosoc", ["--lmax", "3"]),
        ("conv-uvu-nosoc", ["--case", "small-u"]),
        ("tp-o3", ["--graph", "smoke"]),
        ("tp-o3", ["--case", "tp-uvu", "--mul2", "3"]),
        ("tp-o3", ["--case", "tp-uvw", "--mul2", "4"]),
        ("tp-o3", ["--case", "tp-uvw", "--num-features", "128"]),
        ("tri-weighted", ["--verification-order", "3"]),
    ],
)
def test_named_family_rejects_incompatible_options(family, options):
    with pytest.raises(SystemExit):
        parse_workload("--family", family, "--workload", "inference", *options)


def test_tp_and_nosoc_options_round_trip():
    tp = parse_workload(
        "--family",
        "tp-o3",
        "--workload",
        "triple-backward",
        "--case",
        "tp-uvw",
        "--shared-weights",
        "--batch",
        "37304",
        "--lmax",
        "3",
        "--num-features",
        "64",
        "--verification-order",
        "3",
    )
    assert (tp.case, tp.batch, tp.mul2, tp.shared_weights, tp.verification_order) == ("tp-uvw", 37304, 1, True, 3)
    nosoc = parse_workload(
        "--family",
        "conv-uvu-nosoc",
        "--workload",
        "inference",
        "--num-features",
        "32",
        "--lam-max",
        "2",
        "--truncate",
    )
    for args in (tp, nosoc):
        options = bench.conv_options(args)
        assert (
            bench.conv_options(
                parse_workload("--family", args.family, "--workload", args.workload, *bench.option_arguments(options))
            )
            == options
        )


def child_launch(tmp_path, monkeypatch, *argv):
    """Command and environment that ``run`` gives its child; the child itself is never started."""
    import sys

    root = tmp_path / "src"
    (root / "e3nn").mkdir(parents=True)
    for name in ["__init__"] + ["module_{}".format(i) for i in range(20)]:
        (root / "e3nn" / (name + ".py")).write_text("value = 1\n")
    files = bench.source_files(root)
    manifest = tmp_path / "manifest.json"
    bench.write_json(
        manifest,
        {
            "schema": 1,
            "root": str(root.resolve()),
            "head": "a" * 40,
            "files": files,
            "tree_sha256": bench.digest_json(files),
            "driver_sha256": bench.digest_file(bench.__file__),
        },
    )
    launched = {}

    class NotStarted(Exception):
        pass

    def popen(command, stdout, stderr, env):
        launched.update(command=command, env=env)
        raise NotStarted

    output = tmp_path / "run"
    monkeypatch.setattr(bench.subprocess, "Popen", popen)
    monkeypatch.delenv("TE3NN_CACHE_DIR", raising=False)
    head = ["tensor_product.py", "run", "--source-root", str(root), "--manifest", str(manifest), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", head + ["--device", "cpu"] + list(argv))
    with pytest.raises(NotStarted):
        bench.main()
    return launched["command"], launched["env"], output.resolve(), root, manifest


def test_existing_family_child_command_and_environment_are_unchanged(tmp_path, monkeypatch):
    import sys

    command, env, control, root, manifest = child_launch(
        tmp_path, monkeypatch, "--family", "tri-weighted", "--workload", "double-backward"
    )
    values = {
        "source_root": root,
        "manifest": manifest,
        "family": "tri-weighted",
        "batch": 4096,
        "mul": 32,
        "ell": 2,
        "outputs": "single",
        "weights": "shared",
        "workload": "double-backward",
        "seed": 1729,
        "dtype": "float32",
        "device": "cpu",
        "mode": "measure",
        "warmup": 20,
        "blocks": 5,
        "steps": 200,
        "profile_steps": 3,
    }
    expected = [sys.executable, str(Path(bench.__file__).resolve()), "_child", "--control", str(control)]
    for name, value in values.items():
        expected.extend(["--" + name.replace("_", "-"), str(value)])
    assert command == expected
    assert "TE3NN_CACHE_DIR" not in env
    assert env["TRITON_CACHE_DIR"] == str(control / "triton") and env["OMP_NUM_THREADS"] == "1"


def test_conv_child_command_forwards_conv_options(tmp_path, monkeypatch):
    import os

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "job" / "triton"))  # a job cache of common.sh
    command, env, control, _, _ = child_launch(
        tmp_path, monkeypatch, "--family", "conv-uvu-soc", "--workload", "triple-backward", "--backend", "folded"
    )
    tail = command[command.index("--profile-steps") + 2 :]
    expected = ["--backend", "folded", "--num-features", "16", "--lmax", "2", "--layer", "1", "--graph", "spingnn-3408"]
    assert tail == expected + ["--jit-caches", "shared"]
    # Shared (default): the environment's job caches reach the child unchanged, nothing is redirected per process.
    assert env["TRITON_CACHE_DIR"] == str(tmp_path / "job" / "triton") and "TE3NN_CACHE_DIR" not in env
    assert env.get("TORCHINDUCTOR_CACHE_DIR") == os.environ.get("TORCHINDUCTOR_CACHE_DIR")


def test_conv_isolated_jit_caches_are_private_to_the_process(tmp_path, monkeypatch):
    monkeypatch.setenv("LUNAEQ_CACHE_DIR", str(tmp_path / "job" / "lunaeq"))
    command, env, control, _, _ = child_launch(
        tmp_path, monkeypatch, "--family", "conv-uvu-soc", "--workload", "inference", "--jit-caches", "isolated"
    )
    assert command[-2:] == ["--jit-caches", "isolated"]
    assert {name: env[name] for name in bench.JIT_CACHE_VARIABLES} == {
        name: str(control / folder) for name, folder in bench.CONV_CACHE_FOLDERS.items()
    }
    assert set(bench.CONV_CACHE_FOLDERS) == set(bench.JIT_CACHE_VARIABLES)


def test_jit_cache_policy_is_a_conv_option():
    assert parse_workload("--family", "conv-uvu-soc", "--workload", "inference").jit_caches == "shared"
    assert parse_workload("--family", "tri-weighted", "--workload", "inference").jit_caches is None
    with pytest.raises(SystemExit):
        parse_workload("--family", "tri-weighted", "--workload", "inference", "--jit-caches", "isolated")
    with pytest.raises(SystemExit):
        parse_workload("--family", "conv-uvu-soc", "--workload", "inference", "--jit-caches", "global")


@pytest.mark.parametrize("capability", [(8, 0), (8, 9), (9, 0), (12, 0)])
def test_tier1_gpus_run_every_conv_arm(capability):
    assert all(bench.conv_tier_policy(backend, capability, {}) is None for backend in bench.CONV_BACKENDS)


def test_tier3_gpus_run_only_codegen_and_folded():
    v100 = (7, 0)
    assert bench.conv_tier_policy("codegen", v100, {}) is None and bench.conv_tier_policy("folded", v100, {}) is None
    for backend in ("luna", "oeq"):
        for environ in ({}, {"TE3NN_TRITON_ALLOW_SM70": "1"}):
            with pytest.raises(ValueError, match=r"Tier-3: CC 7\.0 < 8\.0.*needs compute capability >= 8\.0"):
                bench.conv_tier_policy(backend, v100, environ)
    with pytest.raises(ValueError, match=r"Tier-3: CC 7\.0 < 8\.0.*TE3NN_TRITON_ALLOW_SM70=1"):
        bench.conv_tier_policy("triton", v100, {})
    note = bench.conv_tier_policy("triton", v100, {"TE3NN_TRITON_ALLOW_SM70": "1"})
    assert "experimental" in note and "TE3NN_TRITON_ALLOW_SM70=1" in note
    with pytest.raises(ValueError, match=r"CC 6\.1"):  # the override covers sm_7x only, like the library gate
        bench.conv_tier_policy("triton", (6, 1), {"TE3NN_TRITON_ALLOW_SM70": "1"})


def test_existing_families_never_touch_conv_code(monkeypatch):
    import torch
    from te3nn import o3

    def forbidden(*args, **kwargs):
        raise AssertionError("an existing family used conv-uvu-soc code")

    monkeypatch.setattr(bench, "load_adapters", forbidden)
    monkeypatch.setattr(bench, "make_conv_workload", forbidden)
    keys = {"family", "batch", "mul", "ell", "outputs", "weights", "alias_inputs", "workload", "seed", "dtype"}
    keys |= {"irreps_in1", "irreps_in2", "irreps_out", "instructions", "weight_numel", "input_digests"}
    for family in EXISTING_FAMILIES:
        args = argparse.Namespace(
            family=family,
            mul=2,
            ell=1,
            outputs="single",
            weights="shared",
            alias_inputs=False,
            dtype="float32",
            device="cpu",
            seed=1729,
            batch=2,
            workload="double-backward",
        )
        _, step, description = bench.make_workload(args, torch, o3)
        assert set(description) == keys
        assert all(torch.isfinite(value).all() for value in step())


@pytest.mark.parametrize("workload,count", [("inference", 1), ("backward", 4), ("double-backward", 6), ("triple-backward", 9)])
def test_conv_smoke_codegen_and_folded_agree_on_cpu(float64_default, workload, count):
    import torch
    from te3nn import o3

    results = {}
    for backend in ("codegen", "folded"):
        handle, step, description = bench.make_workload(conv_args(backend=backend, workload=workload), torch, o3)
        first, second = step(), step()
        assert len(first) == count
        assert all(value.grad_fn is None and torch.isfinite(value).all() for value in second)
        assert all(torch.equal(value, repeated) for value, repeated in zip(first, second))
        if workload != "inference":
            assert all(value.norm() > 0 for value in first[1:])
        assert (handle.backend, handle.last_impl(), handle.implementation) == (backend, backend, "o3.TensorProductConv")
        results[backend] = first, description
    (reference, described), (folded, folded_described) = results["codegen"], results["folded"]
    assert described == folded_described  # the backend never enters the workload, so arms are comparable
    assert all(relative_error(value, expected) <= 1e-12 for value, expected in zip(folded, reference))
    graph, problem = described["graph"], described["problem"]
    assert (graph["name"], graph["num_nodes"], graph["num_edges"], graph["average_degree"]) == ("smoke", 16, 48, 3.0)
    assert (problem["layer"], problem["num_features"], problem["lmax"], problem["edge_scale"]) == (1, 1, 1, 1.0)
    assert problem["num_paths"] == len(problem["instructions"]) and described["graph_reuse"] == "built_once_outside_timing"
    assert described["adapter_files"] == ADAPTERS.source_digests()
    assert set(described["adapter_files"]) >= {"adapters/__init__.py", "adapters/luna.py", "adapters/oeq.py"}
    assert described["input_digests"]["weight"]["shape"] == [48, problem["weight_numel"]]


def test_conv_float32_workload_and_inline_v1_reference_backend():
    """A source tree without o3.TensorProductConv (v1.0 baseline) measures the same gather/TP/index_add inline."""
    import torch
    from te3nn import o3

    v1 = types.SimpleNamespace(TensorProduct=o3.TensorProduct, Irreps=o3.Irreps)
    handle, step, description = bench.make_workload(conv_args(dtype="float32", layer=0), torch, v1)
    inline = step()
    assert handle.implementation == "inline-v1-reference" and handle.last_impl() == "codegen"
    assert all(value.dtype == torch.float32 for value in inline)
    library, library_step, library_description = bench.make_workload(conv_args(dtype="float32", layer=0), torch, o3)
    assert library.implementation == "o3.TensorProductConv" and description == library_description
    assert all(torch.equal(value, expected) for value, expected in zip(inline, library_step()))


def test_conv_triton_backend_degrades_gracefully(float64_default):
    import torch
    from te3nn import o3
    from te3nn.kernels import dispatch

    args = conv_args(backend="triton", layer=0)
    if "triton" not in dispatch.list_backends() or not dispatch.get_backend("triton").is_available():
        with pytest.raises(ValueError, match="unavailable"):
            bench.make_workload(args, torch, o3)
        return
    handle, step, _ = bench.make_workload(args, torch, o3)
    step()
    assert handle.last_impl() in ("folded", "interpreter")  # CPU: the interpreter only under TRITON_INTERPRET=1


def test_conv_report_records_and_guards_the_executed_path(float64_default):
    import torch
    from te3nn import o3

    handle, step, description = bench.make_workload(conv_args(backend="folded", workload="inference", layer=0), torch, o3)
    step()
    caches = {"TRITON_CACHE_DIR": {"path": None, "state": "unset"}}
    cpu = argparse.Namespace(device="cpu")
    report = bench.conv_report(cpu, handle, description, "folded", 0.25, caches)
    assert (report["backend"], report["resolved_backend"], report["last_impl"]) == ("folded", "folded", "folded")
    assert report["implementation"] == "o3.TensorProductConv" and len(report["ir_key"]) == 64
    assert report["first_step_seconds"] == 0.25 and report["jit_caches"] == caches
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="execution path changed"):
        bench.conv_report(cpu, handle, description, "codegen", 0.25, caches)
    fallback = bench.ConvHandle("triton", "o3.TensorProductConv", lambda: "folded", "conv.last_impl", {})
    with pytest.raises(ValueError, match="did not execute Triton"):
        bench.conv_report(argparse.Namespace(device="cuda"), fallback, description, "folded", None, caches)
    gated = bench.ConvHandle(
        "triton", "o3.TensorProductConv", lambda: "folded", "conv.last_impl", {}, fallback=lambda: "sm_70 < sm_80"
    )
    with pytest.raises(ValueError, match="fallback_reason='sm_70 < sm_80'"):
        bench.conv_report(argparse.Namespace(device="cuda"), gated, description, "folded", None, caches)
    extra = {"jit_cache_policy": "shared", "experimental": None, "setup_allocator": {"peak_allocated_bytes": 1}}
    recorded = bench.conv_report(cpu, gated, description, "folded", 0.5, caches, **extra)
    assert recorded["fallback_reason"] == "sm_70 < sm_80" and all(recorded[key] == value for key, value in extra.items())
    assert report["fallback_reason"] in (None, "")  # folded backend: no fallback (None where the tree has no gate)
    changed = dict(description, adapter_files={"adapters/__init__.py": "0" * 64})
    with pytest.raises(ValueError, match="Adapter source changed"):
        bench.conv_report(cpu, handle, changed, "folded", None, caches)


def test_jit_cache_states(tmp_path, monkeypatch):
    for name in bench.JIT_CACHE_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "kernel.so").write_text("x")
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("LUNAEQ_CACHE_DIR", str(tmp_path / "full"))
    monkeypatch.setenv("TE3NN_CACHE_DIR", str(tmp_path / "empty"))
    states = {name: value["state"] for name, value in bench.jit_cache_states().items()}
    assert states == {
        "TRITON_CACHE_DIR": "absent",
        "TORCHINDUCTOR_CACHE_DIR": "unset",
        "TE3NN_CACHE_DIR": "empty",
        "LUNAEQ_CACHE_DIR": "populated",
        "TORCH_EXTENSIONS_DIR": "unset",
    }
    control = tmp_path / "run"
    (control / "triton").mkdir(parents=True)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(control / "triton"))
    scopes = {name: value["scope"] for name, value in bench.jit_cache_states(control).items()}
    assert scopes == {
        "TRITON_CACHE_DIR": "process",
        "TORCHINDUCTOR_CACHE_DIR": "default",
        "TE3NN_CACHE_DIR": "shared",
        "LUNAEQ_CACHE_DIR": "shared",
        "TORCH_EXTENSIONS_DIR": "default",
    }


def test_tensor_digest_hashes_the_bytes_without_copying():
    import hashlib
    import torch

    tensor = torch.randn(3, 5, generator=torch.Generator().manual_seed(0))
    assert bench.digest_tensor(tensor) == hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
    assert bench.digest_tensor(tensor.t()) == hashlib.sha256(tensor.t().contiguous().numpy().tobytes()).hexdigest()


@pytest.mark.parametrize("name", ["smoke", "spingnn-3408", "omat-768"])
def test_benchmark_graphs_are_fixed_sorted_symmetric_neighbour_lists(name):
    import hashlib

    graph, again = PROBLEMS.benchmark_graph(name), PROBLEMS.benchmark_graph(name)
    stats, spec = graph["stats"], PROBLEMS.GRAPHS[name]
    assert stats == again["stats"]
    atoms = spec["cells"][0] * spec["cells"][1] * spec["cells"][2]
    assert stats["num_nodes"] == graph["num_nodes"] == spec["frames"] * atoms
    assert stats["num_edges"] == spec["frames"] * spec["edges_per_frame"]
    assert stats["average_degree"] == stats["num_edges"] / stats["num_nodes"]
    src, dst = graph["src"], graph["dst"]
    key = dst * graph["num_nodes"] + src
    assert bool((key[1:] > key[:-1]).all())  # sorted by (dst, src), no repeated edge
    assert not bool((src == dst).any()) and bool((src // atoms == dst // atoms).all())  # frames stay disjoint
    edges = set(zip(src.tolist(), dst.tolist()))
    assert all((d, s) in edges for s, d in edges)
    digest = hashlib.sha256(src.numpy().astype("<i8").tobytes() + dst.numpy().astype("<i8").tobytes()).hexdigest()
    assert stats["sha256"] == digest and stats["sorted_by"] == "dst,src"


def test_benchmark_graph_sizes():
    sizes = {
        name: (
            spec["frames"] * spec["cells"][0] * spec["cells"][1] * spec["cells"][2],
            spec["frames"] * spec["edges_per_frame"],
        )
        for name, spec in PROBLEMS.GRAPHS.items()
    }
    assert sizes == {"smoke": (16, 48), "spingnn-3408": (128, 3408), "omat-768": (768, 37304), "md-10k": (10000, 266250)}
    with pytest.raises(ValueError, match="unknown benchmark graph"):
        PROBLEMS.benchmark_graph("md-100k")


def test_problem_builder_copy_matches_the_kernel_tests():
    """The benchmark keeps its own copy (it never imports tests); this test keeps the copy honest."""
    path = Path(__file__).resolve().parents[1] / "tests" / "kernels" / "_problems.py"
    spec = importlib.util.spec_from_file_location("kernel_test_problems", path)
    tests_problems = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tests_problems)
    for num_features, lmax in ((2, 1), (16, 2), (4, 3)):
        copied = PROBLEMS.spingnn_soc_tps(num_features=num_features, lmax=lmax)
        original = tests_problems.spingnn_soc_tps(num_features=num_features, lmax=lmax)
        assert [[str(irreps) for irreps in layer[:3]] + [layer[3]] for layer in copied] == [
            [str(irreps) for irreps in layer[:3]] + [layer[3]] for layer in original
        ]
    assert [len(PROBLEMS.spingnn_layer(layer, 16, 2)[3]) for layer in (0, 1)] == [17, 211]
    with pytest.raises(ValueError):
        PROBLEMS.spingnn_layer(2, 16, 2)


# Fake external libraries with the verified API surfaces of LunaEquivariance 0.2.0 / openequivariance 0.7.0. They
# compute with T-e3nn's own TensorProduct on the *erased* irreps and enforce the libraries' graph-order contracts.


def float64_tensor_product(*args, **kwargs):
    import torch
    from te3nn import o3

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        return o3.TensorProduct(*args, **kwargs)
    finally:
        torch.set_default_dtype(previous)


def fake_luna(output_scale=1.0, honour_normalization=True, float32_scale=1.0):
    import torch

    class TensorProductConv(torch.nn.Module):
        def __init__(
            self,
            irreps_in1,
            irreps_in2=None,
            irreps_out=None,
            instructions=None,
            in1_var=None,
            in2_var=None,
            out_var=None,
            irrep_normalization=None,
            path_normalization=None,
            internal_weights=None,
            shared_weights=None,
            *,
            dtype=None,
            mode=None,
        ):
            super().__init__()
            normalization = dict(irrep_normalization=irrep_normalization, path_normalization=path_normalization)
            tp = float64_tensor_product(
                irreps_in1,
                irreps_in2,
                irreps_out,
                instructions,
                internal_weights=internal_weights,
                shared_weights=shared_weights,
                **(normalization if honour_normalization else {}),
            )
            self.tp = tp.to(dtype)
            self.instructions, self.weight_numel = self.tp.instructions, self.tp.weight_numel

        @staticmethod
        def create_graph(src, dst, num_nodes=None):
            assert bool((dst[1:] >= dst[:-1]).all()), "LunaEquivariance needs destination-sorted edges"
            return types.SimpleNamespace(src=src, dst=dst, num_nodes=num_nodes)

        def forward(self, x, edge_attr, weight=None, *, graph):
            edge = self.tp(x.index_select(0, graph.src), edge_attr, weight)
            scale = output_scale * (float32_scale if edge.dtype == torch.float32 else 1.0)
            return edge.new_zeros(graph.num_nodes, edge.shape[1]).index_add(0, graph.dst, edge) * scale

    class TensorProduct(TensorProductConv):
        def forward(self, x, y, weight):
            assert weight.ndim == (1 if self.tp.shared_weights else 2)
            scale = output_scale * (float32_scale if x.dtype == torch.float32 else 1.0)
            return self.tp(x, y, weight) * scale

    return types.SimpleNamespace(TensorProductConv=TensorProductConv, TensorProduct=TensorProduct, __file__="fake-luna")


def fake_oeq(transposed_weights=False):
    import numpy
    import torch

    class TPProblem:
        def __init__(
            self,
            irreps_in1,
            irreps_in2,
            irreps_out,
            instructions,
            in1_var=None,
            in2_var=None,
            out_var=None,
            irrep_normalization="component",
            path_normalization="element",
            internal_weights=False,
            shared_weights=None,
            label=None,
            irrep_dtype=numpy.float32,
            weight_dtype=numpy.float32,
            layout="mul_ir",
        ):
            dtype = torch.float64 if irrep_dtype is numpy.float64 else torch.float32
            tp = float64_tensor_product(
                irreps_in1,
                irreps_in2,
                irreps_out,
                instructions,
                irrep_normalization=irrep_normalization,
                path_normalization=path_normalization,
                internal_weights=internal_weights,
                shared_weights=True if shared_weights is None else shared_weights,
            )
            self.tp = tp.to(dtype)
            self.instructions = self.tp.instructions

    class TensorProductConv(torch.nn.Module):
        def __init__(self, problem, *, deterministic=False, kahan=False, torch_op=True, use_opaque=False):
            super().__init__()
            self.tp, self.deterministic = problem.tp, deterministic
            self.weight_numel = problem.tp.weight_numel

        def reorder_weights_from_e3nn(self, weights, has_batch_dim=True):
            return weights.flip(-1) if transposed_weights else weights.clone()

        def forward(self, X, Y, W, rows, cols, sender_perm=None):
            if self.deterministic:
                key = rows * X.shape[0] + cols
                assert bool((key[1:] >= key[:-1]).all()), "deterministic mode needs row-major sorted edges"
                pairs = list(zip(rows.tolist(), cols.tolist()))
                triples = sorted(((c, r, i) for i, (r, c) in enumerate(pairs)), key=lambda t: (t[0], t[1]))
                assert sender_perm.tolist() == [t[2] for t in triples], "sender_perm is not CoordGraph.transpose_perm"
            else:
                assert sender_perm is None
            weight = W.flip(-1) if transposed_weights else W
            edge = self.tp(X.index_select(0, cols), Y, weight)
            return edge.new_zeros(X.shape[0], edge.shape[1]).index_add(0, rows, edge)

    class TensorProduct(TensorProductConv):
        def __init__(self, problem, *, torch_op):
            assert torch_op
            super().__init__(problem)

        def reorder_weights_from_e3nn(self, weights, has_batch_dim):
            assert has_batch_dim is (not self.tp.shared_weights)
            assert weights.ndim == (2 if has_batch_dim else 1)
            return super().reorder_weights_from_e3nn(weights, has_batch_dim)

        def forward(self, x, y, weight):
            assert weight.ndim == (1 if self.tp.shared_weights else 2)
            return self.tp(x, y, weight.flip(-1) if transposed_weights else weight)

    return types.SimpleNamespace(
        TPProblem=TPProblem, TensorProductConv=TensorProductConv, TensorProduct=TensorProduct, __file__="fake-oeq"
    )


def scrambled_smoke_graph():
    import torch

    graph = PROBLEMS.benchmark_graph("smoke")
    order = torch.randperm(graph["src"].shape[0], generator=torch.Generator().manual_seed(5))
    return graph["src"][order], graph["dst"][order], graph["num_nodes"]


def o3_problems():
    return importlib.import_module(bench.ADAPTER_PACKAGE + "._o3_problems")


@pytest.mark.parametrize("mode,paths", (("uvu", 11), ("uvu-even", 15)))
def test_uvu_wave1_benchmark_paths(mode, paths):
    left, right, out, instructions = o3_problems().tp_o3(64, 2, mode)
    assert len(instructions) == len(out) == paths
    for i, j, k, connection, weighted in instructions:
        assert connection == "uvu" and weighted and out[k].ir in left[i].ir * right[j].ir
    if mode == "uvu-even":
        assert all(ir.p == 1 for operand in (left, right, out) for _, ir in operand)


@pytest.mark.parametrize("lmax", (2, 3, 4))
def test_o3_builder_has_standard_parity_and_no_time_reversal(lmax):
    from te3nn import o3

    input1, input2, output, instructions = o3_problems().conv_o3(16, lmax)
    assert input2 == o3.Irreps.spherical_harmonics(lmax)
    assert all(mul == 16 and ir.t == 1 for irreps in (input1, output) for mul, ir in irreps)
    assert all(ir.p == (-1) ** ir.l for irreps in (input1, input2, output) for _, ir in irreps)
    assert len({k for _, _, k, _, _ in instructions}) == len(output) == len(instructions)
    for i, j, k, mode, weighted in instructions:
        assert mode == "uvu" and weighted and output[k].ir in input1[i].ir * input2[j].ir


def test_nosoc_builder_truncates_lattice_and_spin_degrees():
    from te3nn import o3

    full = o3_problems().conv_nosoc(16, 2, 2)
    truncated = o3_problems().conv_nosoc(16, 2, 2, truncate=True)
    assert full[1] == o3.DIrreps.spherical_harmonics_products(2, 2)
    assert all(isinstance(irreps, o3.DIrreps) for irreps in truncated[:3])
    assert all(ir.l + ir.lam <= 3 for irreps in truncated[:3] for _, ir in irreps)
    assert len(truncated[3]) < len(full[3])


@pytest.mark.parametrize("family", (bench.O3_CONV_FAMILY, bench.NOSOC_CONV_FAMILY))
def test_named_convs_match_folded_with_fp64_derivatives(float64_default, family):
    import torch
    from te3nn import o3

    args = conv_args(family=family, workload="triple-backward")
    _, reference, details = bench.make_workload(args, torch, o3)
    args.backend = "folded"
    handle, folded, other_details = bench.make_workload(args, torch, o3)
    assert details == other_details and details["graph"]["name"] == "smoke"
    assert handle.last_impl() == "folded"
    folded_outputs, reference_outputs = folded(), reference()
    assert len(folded_outputs) == len(reference_outputs)
    for actual, expected in zip(folded_outputs, reference_outputs):
        torch.testing.assert_close(actual, expected, **bench.NUMERICAL_TOLERANCES["torch.float64"])


def test_oeq_nondet_uses_no_sender_permutation(float64_default):
    import torch

    src, dst, nodes = scrambled_smoke_graph()
    problem = o3_problems().conv_o3(2, 1)
    options = dict(allow_cpu=True, library=fake_oeq(transposed_weights=True), order=3)
    deterministic, nondeterministic = (
        ADAPTERS.create(backend, *problem, torch.float64, "cpu", src, dst, nodes, **options)
        for backend in ("oeq", "oeq-nondet")
    )
    assert deterministic.info["binding"]["deterministic"] is True
    assert nondeterministic.info["binding"]["deterministic"] is False
    assert nondeterministic.info["verification"]["status"] == "PASS"
    assert nondeterministic.info["binding"]["weight_layout"] == "reordered"
    x = torch.randn(nodes, problem[0].dim)
    y = torch.randn(src.numel(), problem[1].dim)
    weight = torch.randn(src.numel(), nondeterministic.front_end["weight_numel"])
    torch.testing.assert_close(nondeterministic(x, y, weight), deterministic(x, y, weight), atol=1e-10, rtol=1e-9)


@pytest.mark.parametrize("mode, shared, mul2", [("uvu", False, 1), ("uvu", False, 4), ("uvw", False, 1), ("uvw", True, 1)])
@pytest.mark.parametrize("backend", ADAPTERS.ADAPTERS)
def test_fake_standalone_tp_matches_three_derivative_orders(float64_default, monkeypatch, mode, shared, mul2, backend):
    import torch
    from te3nn import o3

    library = fake_luna() if backend == "luna" else fake_oeq(transposed_weights=True)
    monkeypatch.setattr(ADAPTERS.load(backend), "import_library", lambda: library)
    adapters = importlib.import_module(bench.ADAPTER_PACKAGE + "._tensor_product")
    monkeypatch.setattr(adapters, "require_device", lambda torch, device, allow_cpu=False: torch.device(device))
    args = conv_args(
        family=bench.O3_TP_FAMILY,
        case="tp-" + mode,
        mul2=mul2,
        batch=4,
        shared_weights=shared,
        workload="triple-backward",
    )
    _, reference, reference_description = bench.make_workload(args, torch, o3)
    args.backend = backend
    handle, actual, description = bench.make_workload(args, torch, o3)
    assert handle.last_impl() == backend and description == reference_description
    assert "graph" not in description
    assert description["problem"]["shared_weights"] is shared
    weight_shape = [description["problem"]["weight_numel"]]
    assert description["input_digests"]["weight"]["shape"] == (weight_shape if shared else [args.batch] + weight_shape)
    verification = handle.details["verification"]
    assert verification["status"] == "PASS" and verification["verified_order"] == 3
    assert len(verification["tensors"]) == 10 and all(row["passed"] for row in verification["tensors"])
    actual_outputs, reference_outputs = actual(), reference()
    assert len(actual_outputs) == len(reference_outputs)
    for value, expected in zip(actual_outputs, reference_outputs):
        torch.testing.assert_close(value, expected, rtol=1e-9, atol=1e-10)


def test_standalone_adapter_check_rejects_bad_fp64_and_fp32(float64_default):
    import torch

    problem = o3_problems().tp_o3(2, 1, "uvw")
    kwargs = dict(shared_weights=True, allow_cpu=True)
    with pytest.raises(ADAPTERS.AdapterMismatch, match="float64 reference"):
        ADAPTERS.create_tp("luna", *problem, torch.float64, "cpu", library=fake_luna(output_scale=1.01), **kwargs)
    with pytest.raises(ADAPTERS.AdapterMismatch, match=r"torch\.float32 standalone instance check") as failure:
        ADAPTERS.create_tp("luna", *problem, torch.float32, "cpu", library=fake_luna(float32_scale=1.01), **kwargs)
    assert failure.value.details["status"] == "FAIL"
    with pytest.raises(ADAPTERS.AdapterUnavailable, match="one standalone TensorProduct algorithm"):
        ADAPTERS.create_tp("oeq-nondet", *problem, torch.float64, "cpu", **kwargs)


def test_standalone_folded_convolution_only_backend_is_unavailable():
    import torch
    from te3nn import o3

    args = conv_args(family=bench.O3_TP_FAMILY, backend="folded")
    with pytest.raises(ADAPTERS.AdapterUnavailable, match="convolution kernels only"):
        bench.make_workload(args, torch, o3)


def test_standalone_triton_records_actual_implementation(float64_default):
    import torch
    from te3nn import o3

    args = conv_args(family=bench.O3_TP_FAMILY, backend="triton", batch=2, workload="inference")
    handle, step, description = bench.make_workload(args, torch, o3)
    step()
    assert handle.backend == "triton" and handle.last_impl() == "codegen"
    assert handle.fallback_reason()
    assert description["family"] == "tp-o3" and "graph" not in description


def test_standalone_per_sample_weights_over_gpu_capacity_fail_before_allocating_inputs(monkeypatch):
    import torch
    from te3nn import o3

    args = conv_args(family=bench.O3_TP_FAMILY, case="tp-uvw", batch=100, device="cuda")
    problem = (None, None, {"weight_numel": 8}, None, (1, 1, 1))
    monkeypatch.setattr(bench, "make_product", lambda *values: problem)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: types.SimpleNamespace(total_memory=4096))

    def unexpected_allocation(*args, **kwargs):
        pytest.fail("Attempted to allocate inputs whose weights exceed GPU capacity")

    monkeypatch.setattr(torch, "randn", unexpected_allocation)
    with pytest.raises(torch.OutOfMemoryError, match="weights alone require 6400 bytes"):
        bench.make_workload(args, torch, o3)


@pytest.fixture
def quick_o3(monkeypatch):
    monkeypatch.setitem(sys.modules, "tensor_product", bench)
    spec = importlib.util.spec_from_file_location("quick_o3", Path(__file__).with_name("quick_o3_bench.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_quick_o3_cases_and_filters_select_requested_shapes(quick_o3):
    args = argparse.Namespace(
        family=["tp-o3"],
        case=["tp-uvw"],
        num_features=["64"],
        lmax=["3"],
        mul2=None,
        batch=["37304"],
        lam_max=None,
        graph=None,
        shared_weights=["true"],
        truncate=False,
    )
    assert list(quick_o3.selection(args)) == [
        dict(family="tp-o3", case="tp-uvw", num_features=64, lmax=3, mul2=1, batch=37304, shared_weights=True),
    ]
    args = argparse.Namespace(
        family=None,
        case=None,
        num_features=None,
        lmax=None,
        mul2=None,
        batch=None,
        lam_max=["2"],
        graph=["omat-768"],
        shared_weights=None,
        truncate=True,
    )
    selected = list(quick_o3.selection(args))
    assert {row["num_features"] for row in selected} == {16, 32}
    assert all(row["family"] == "conv-uvu-nosoc" and row["truncate"] for row in selected)
    assert any(row.get("case") == "nequip-xl" and row["lmax"] == 4 for row in quick_o3.cases())


@pytest.mark.parametrize("dtype", ("torch.float32", "torch.float64"))
def test_quick_o3_comparison_keeps_elementwise_tolerance_and_flags_nonfinite(quick_o3, dtype):
    import torch

    tolerance = bench.NUMERICAL_TOLERANCES[dtype]
    tensor_dtype = getattr(torch, dtype.split(".")[-1])
    wanted = (torch.tensor([0.0, 1.0], dtype=tensor_dtype),)
    for factor, mismatched in ((0.5, 0), (2.0, 1)):
        difference = factor * tolerance["atol"]
        got = (torch.tensor([difference, 1.0], dtype=tensor_dtype),)
        record = quick_o3.compare(torch, wanted, got, tolerance)
        assert record["mismatched"] == mismatched
        assert record["max_rel_diff"] == pytest.approx(difference)
        assert record["max_abs_diff"] == pytest.approx(difference)
    assert quick_o3.compare(torch, wanted, (torch.tensor([float("inf"), 1.0], dtype=tensor_dtype),), tolerance) == {
        "max_rel_diff": None,
        "max_abs_diff": None,
        "mismatched": 1,
    }
    nonfinite = torch.tensor([float("inf"), -float("inf"), float("nan")], dtype=tensor_dtype)
    assert quick_o3.compare(torch, (nonfinite,), (nonfinite,), tolerance)["mismatched"] == 3
    with pytest.raises(ValueError, match="shapes differ"):
        quick_o3.compare(torch, wanted, (torch.zeros(3),), tolerance)


def test_quick_o3_measure_requires_matching_inputs_and_records_fallback(quick_o3, monkeypatch):
    import torch

    def workload(args, *_):
        implementation = "folded" if args.backend == "triton" else args.backend
        handle = bench.ConvHandle(args.backend, "fake", lambda: implementation, "fake", {})
        return handle, lambda: (torch.ones(2),), {"input_digests": {"x": args.seed}}

    monkeypatch.setattr(bench, "make_workload", workload)
    opts = argparse.Namespace(
        device="cpu", dtype="float32", seed=7, workload="inference", verification_order=2, warmup=1, steps=2
    )
    shape = {"family": "conv-uvu-o3"}
    reference_row, reference = quick_o3.measure(torch, None, shape, "codegen", opts, None, None)
    assert reference_row["status"] == "reference" and len(reference_row["samples_ms"]) == 2
    assert reference_row["bitwise_deterministic"] is True
    fallback, _ = quick_o3.measure(torch, None, shape, "triton", opts, reference, None)
    assert fallback["status"] == "fallback" and fallback["mismatched"] == 0
    no_reference, _ = quick_o3.measure(torch, None, shape, "folded", opts, None, None)
    assert no_reference["status"] == "no-reference"
    opts.seed = 8
    with pytest.raises(ValueError, match="inputs do not match"):
        quick_o3.measure(torch, None, shape, "folded", opts, reference, None)


def test_quick_o3_measure_checks_raw_bytes_and_repeat_finiteness(quick_o3, monkeypatch):
    import torch

    def workload(args, *_):
        handle = bench.ConvHandle(args.backend, "fake", lambda: args.backend, "fake", {})
        results = iter([0.0, -0.0 if args.seed == 0 else float("inf")])
        return handle, lambda: (torch.tensor([next(results)]),), {"input_digests": {}}

    monkeypatch.setattr(bench, "make_workload", workload)
    opts = argparse.Namespace(
        device="cpu", dtype="float32", seed=0, workload="inference", verification_order=2, warmup=0, steps=1
    )
    reference = (bench.digest_json({}), (torch.tensor([0.0]),))
    row, _ = quick_o3.measure(torch, None, {"family": "tp-o3"}, "triton", opts, reference, None)
    assert row["mismatched"] == 0 and row["bitwise_deterministic"] is False
    assert row["status"] == "nondeterministic"
    row, unstable_reference = quick_o3.measure(torch, None, {"family": "tp-o3"}, "codegen", opts, None, None)
    assert row["status"] == "nondeterministic" and unstable_reference is None
    opts.seed = 1
    row, _ = quick_o3.measure(torch, None, {"family": "tp-o3"}, "triton", opts, reference, None)
    assert row["status"] == "mismatch" and row["finite"] is False


def test_quick_o3_cuda_allocator_is_checked_before_construction(quick_o3, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 4)
    monkeypatch.setattr(bench, "make_workload", lambda *args: pytest.fail("Constructed workload on a nonempty allocator"))
    opts = argparse.Namespace(device="cuda", dtype="float32", seed=0, workload="inference", verification_order=2)
    with pytest.raises(ValueError, match="allocator is not empty"):
        quick_o3.measure(torch, None, {"family": "tp-o3"}, "triton", opts, None, None)


def test_quick_o3_cuda_peak_is_sampled_for_the_cell_process(quick_o3, tmp_path, monkeypatch):
    control = tmp_path / "triton"
    gpu_uuid = "GPU-39467e84-7dfe-43cc-92e0-eba1cbc39eba"
    identity = {"pid": 189, "start_ticks": 873}

    class Child:
        pid = identity["pid"]

        def __enter__(self):
            bench.write_json(control / "phase.json", {"phase": "steady", "uuid": gpu_uuid})
            return self

        def __exit__(self, *_):
            pass

        def poll(self):
            return None

        def wait(self):
            assert json.loads((control / "ack.json").read_text()) == {"phase": "complete"}
            bench.write_json(control / "row.json", {"status": "pass", "peak_mib": 12.0})
            return 0

    def complete(_):
        assert json.loads((control / "ack.json").read_text()) == {"phase": "steady"}
        bench.write_json(control / "phase.json", {"phase": "complete", "uuid": gpu_uuid}, replace=True)

    samples = iter((4, 14))

    def sample(actual_identity, actual_uuid):
        assert actual_identity == identity and actual_uuid == gpu_uuid
        return {"gpu_bytes": next(samples) * 2**20}

    monkeypatch.setattr(quick_o3.subprocess, "Popen", lambda *args, **kwargs: Child())
    monkeypatch.setattr(quick_o3.time, "sleep", complete)
    monkeypatch.setattr(bench, "process_identity", lambda pid: dict(identity, pid=pid))
    monkeypatch.setattr(bench, "sample_process", sample)
    opts = argparse.Namespace(
        device="cuda", dtype="float32", seed=0, workload="inference", verification_order=2, warmup=1, steps=1, source_root=None
    )
    row = quick_o3.run_cell(control, {"family": "tp-o3"}, "triton", opts, tmp_path / "reference.pt")
    assert row["peak_mib"] == 12.0
    assert row["nvml_peak_mib"] == 14.0 and row["nvml_sample_count"] == 2


def test_quick_o3_cells_use_distinct_processes_and_one_host_reference(quick_o3, tmp_path, monkeypatch):
    # The spawned interpreter needs the checkout because its script directory is benchmarks/.
    root = Path(quick_o3.__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(root), os.getenv("PYTHONPATH")))))
    opts = argparse.Namespace(
        device="cpu", dtype="float32", seed=0, workload="inference", verification_order=2, warmup=0, steps=1, source_root=None
    )
    shape = dict(family="tp-o3", case="tp-uvw", num_features=16, lmax=2, mul2=1, batch=3, shared_weights=True)
    reference = tmp_path / "reference.pt"
    rows = [
        quick_o3.run_cell(tmp_path / backend, shape, backend, opts, reference) for backend in ("codegen", "folded", "triton")
    ]
    assert len({row["pid"] for row in rows} | {os.getpid()}) == 4
    assert rows[0]["status"] == "reference"
    assert rows[0]["deterministic_algorithms"] and rows[0]["cublas_workspace_config"] == ":4096:8"
    assert rows[1]["status"] == "error"
    assert rows[2]["status"] in ("fallback", "pass") and rows[2]["mismatched"] == 0
    assert rows[0]["input_sha256"] == rows[2]["input_sha256"]
    assert all(row["nvml_peak_mib"] is None for row in rows)


def test_adapters_require_te3nn(monkeypatch):
    import te3nn

    assert ADAPTERS.require_te3nn()["version"] == te3nn.__version__
    monkeypatch.setattr(te3nn, "__version__", "")
    with pytest.raises(ADAPTERS.AdapterUnavailable, match=r"not a valid T-e3nn installation"):
        ADAPTERS.require_te3nn()


@pytest.mark.parametrize("name", ADAPTERS.ADAPTERS)
def test_adapter_libraries_fail_clearly(name, monkeypatch):
    module = ADAPTERS.load(name)
    monkeypatch.setattr(module, "distribution_version", lambda distribution: None)
    with pytest.raises(ADAPTERS.AdapterUnavailable, match="not installed.*setup_env.sh"):
        module.import_library()
    monkeypatch.setattr(module, "distribution_version", lambda distribution: "9.9.9")
    with pytest.raises(ADAPTERS.AdapterUnavailable, match="verified against"):
        module.import_library()


@pytest.mark.parametrize("backend", ADAPTERS.ADAPTERS)
def test_external_backends_refuse_to_run_without_cuda(float64_default, backend):
    import torch
    from te3nn import o3

    with pytest.raises(ADAPTERS.AdapterUnavailable, match="CUDA"):
        bench.make_workload(conv_args(backend=backend, layer=0), torch, o3)


def test_adapter_graph_orders_follow_the_library_contracts():
    import torch

    generator = torch.Generator().manual_seed(3)
    src, dst = torch.randint(0, 5, (30,), generator=generator), torch.randint(0, 5, (30,), generator=generator)
    order = ADAPTERS.edge_order(torch, src, dst, 5)
    assert order.tolist() == sorted(range(30), key=lambda e: int(dst[e]))
    order = ADAPTERS.edge_order(torch, src, dst, 5, by_source=True)
    assert order.tolist() == sorted(range(30), key=lambda e: (int(dst[e]), int(src[e])))
    rows, cols = dst[order], src[order]
    triples = sorted(((int(c), int(r), i) for i, (r, c) in enumerate(zip(rows, cols))), key=lambda t: (t[0], t[1]))
    assert ADAPTERS.transpose_permutation(torch, rows, cols, 5).tolist() == [t[2] for t in triples]
    assert ADAPTERS.edge_order(torch, rows, cols, 5, by_source=True) is not None  # roles swapped: unsorted
    assert ADAPTERS.edge_order(torch, src[order], dst[order], 5, by_source=True) is None


def test_adapter_path_weights_survive_none_normalization():
    erased = types.SimpleNamespace(instructions=[(0, 0, 0, "uvu", True, 0.75), (0, 1, 0, "uvu", True, 2.0)])
    assert ADAPTERS.library_instructions(erased) == [(0, 0, 0, "uvu", True, 0.5625), (0, 1, 0, "uvu", True, 4.0)]
    assert ADAPTERS.check_path_weights("fake", erased, [0.75, 2.0]) == 0.0
    with pytest.raises(ADAPTERS.AdapterMismatch, match="path weights"):
        ADAPTERS.check_path_weights("fake", erased, [0.75, 2.0 * (1 + 1e-12)])
    with pytest.raises(ADAPTERS.AdapterMismatch, match="normalized paths"):
        ADAPTERS.check_path_weights("fake", erased, [0.75])
    with pytest.raises(ADAPTERS.AdapterUnavailable):
        ADAPTERS.library_instructions(types.SimpleNamespace(instructions=[(0, 0, 0, "uvu", True, -1.0)]))


@pytest.mark.parametrize(
    "name,library", [("luna", fake_luna()), ("oeq", fake_oeq()), ("oeq", fake_oeq(transposed_weights=True))]
)
@pytest.mark.parametrize("order", [2, 3])
def test_adapters_verify_and_bind_fake_libraries(name, library, order):
    import torch

    problem = PROBLEMS.spingnn_layer(0, 2, 1)
    src, dst, num_nodes = scrambled_smoke_graph()
    adapter = ADAPTERS.create(
        name, *problem, torch.float64, "cpu", src, dst, num_nodes, order=order, allow_cpu=True, library=library
    )
    verification = adapter.info["verification"]
    assert verification["status"] == "PASS" and verification["order"] == order
    assert verification["graph"].get("symmetric", False) == (name == "oeq")
    assert verification["reference_device"] == "cpu"  # the float64 reference never runs on the measured device
    assert [row["tensor"] for row in verification["tensors"]][:4] == ["output", "d1/x", "d1/edge_attr", "d1/weight"]
    assert len(verification["tensors"]) == 1 + 3 * order and all(row["passed"] for row in verification["tensors"])
    instance = adapter.info["instance_check"]
    assert instance["status"] == "PASS" and instance["dtype"] == "torch.float64" and instance["reference_device"] == "cpu"
    assert instance["checked_edges"] == instance["graph_edges"] == src.shape[0] and instance["nodes"] == num_nodes
    assert instance["normwise_rel_error"] <= 1e-12 and instance["within_dtype_tolerance"] is True
    assert adapter.info["binding"]["edge_permutation"] is True and adapter.info["path_weight_max_rel_error"] <= 1e-15
    assert adapter.last_impl == name and adapter.front_end["weight_numel"] == adapter.info["conv"]["weight_numel"]
    json.dumps(adapter.info, allow_nan=False)
    reference = float64_tensor_product(*problem, shared_weights=False, internal_weights=False)
    generator = torch.Generator().manual_seed(9)
    inputs = [
        torch.randn(num_nodes, reference.irreps_in1.dim, dtype=torch.float64, generator=generator),
        torch.randn(src.shape[0], reference.irreps_in2.dim, dtype=torch.float64, generator=generator),
        torch.randn(src.shape[0], reference.weight_numel, dtype=torch.float64, generator=generator),
    ]
    cotangents = [torch.randn(num_nodes, reference.irreps_out.dim, dtype=torch.float64, generator=generator)]

    def expected(x, edge_attr, weight):
        return ADAPTERS.reference_conv(reference, x, edge_attr, weight, src, dst, num_nodes)

    for (label, value), (_, wanted) in zip(
        ADAPTERS.derivative_probe(torch, adapter, inputs, cotangents, 1),
        ADAPTERS.derivative_probe(torch, expected, inputs, cotangents, 1),
    ):
        assert relative_error(value, wanted) <= 1e-12, label


def test_adapters_refuse_disagreeing_libraries():
    import torch

    problem = PROBLEMS.spingnn_layer(0, 2, 1)
    src, dst, num_nodes = scrambled_smoke_graph()
    with pytest.raises(ADAPTERS.AdapterMismatch, match="disagrees with the T-e3nn float64 reference"):
        ADAPTERS.create(
            "luna", *problem, torch.float64, "cpu", src, dst, num_nodes, allow_cpu=True, library=fake_luna(1 + 1e-7)
        )
    with pytest.raises(ADAPTERS.AdapterMismatch, match="path weights"):
        ADAPTERS.create(
            "luna",
            *problem,
            torch.float64,
            "cpu",
            src,
            dst,
            num_nodes,
            allow_cpu=True,
            library=fake_luna(honour_normalization=False),
        )
    first_order_only = fake_luna()
    original = first_order_only.TensorProductConv.forward

    def detached_backward(self, x, edge_attr, weight=None, *, graph):
        class FirstOrder(torch.autograd.Function):
            @staticmethod
            def forward(ctx, a, b, c):
                ctx.save_for_backward(a, b, c)
                return original(self, a, b, c, graph=graph)

            @staticmethod
            def backward(ctx, grad):
                with torch.enable_grad():
                    inputs = [t.detach().requires_grad_(True) for t in ctx.saved_tensors]
                    output = original(self, *inputs, graph=graph)
                    return torch.autograd.grad(output, inputs, grad)  # no create_graph: not differentiable again

        return FirstOrder.apply(x, edge_attr, weight)

    first_order_only.TensorProductConv.forward = detached_backward
    with pytest.raises(ADAPTERS.AdapterMismatch):
        ADAPTERS.create("luna", *problem, torch.float64, "cpu", src, dst, num_nodes, allow_cpu=True, library=first_order_only)


def test_adapter_mismatches_carry_their_error_magnitudes():
    import torch

    problem = PROBLEMS.spingnn_layer(0, 2, 1)
    src, dst, num_nodes = scrambled_smoke_graph()
    with pytest.raises(ADAPTERS.AdapterMismatch) as caught:
        ADAPTERS.create(
            "luna", *problem, torch.float64, "cpu", src, dst, num_nodes, allow_cpu=True, library=fake_luna(1 + 1e-7)
        )
    rows = caught.value.details
    assert rows[0]["tensor"] == "output" and not rows[0]["passed"]
    assert rows[0]["max_rel_error"] == pytest.approx(1e-7, rel=1e-3) and rows[0]["max_abs_error"] > 0


def test_measured_float32_instance_is_checked_on_the_real_graph():
    import torch

    problem = PROBLEMS.spingnn_layer(0, 2, 1)
    src, dst, num_nodes = scrambled_smoke_graph()
    adapter = ADAPTERS.create("luna", *problem, torch.float32, "cpu", src, dst, num_nodes, allow_cpu=True, library=fake_luna())
    instance = adapter.info["instance_check"]
    assert instance["status"] == "PASS" and instance["dtype"] == "torch.float32"
    assert 0 < instance["normwise_rel_error"] <= 1e-6 and instance["normwise_rtol"] == 1e-4
    assert isinstance(instance["within_dtype_tolerance"], bool) and adapter.info["conv"]["dtype"] == "torch.float32"
    assert adapter.info["verification"]["dtype"] == "torch.float64"  # the float64 build is verified, then freed
    # A float32 build that is wrong (layout, binding) fails although the float64 build passed its probe.
    with pytest.raises(ADAPTERS.AdapterMismatch, match="on the real graph") as caught:
        ADAPTERS.create(
            "luna", *problem, torch.float32, "cpu", src, dst, num_nodes, allow_cpu=True, library=fake_luna(float32_scale=1.01)
        )
    assert caught.value.details["status"] == "FAIL" and caught.value.details["normwise_rel_error"] > 1e-3


def test_instance_check_selects_a_node_prefix_of_scattered_edges(monkeypatch):
    import torch

    src, dst, num_nodes = scrambled_smoke_graph()
    k, edges = ADAPTERS._instance_nodes(torch, dst, num_nodes, 10)
    assert bool((dst[edges] < k).all()) and int((dst < k).sum()) == edges.numel() >= 10
    assert int((dst < k - 1).sum()) < 10  # the smallest such prefix
    assert edges.numel() and int(edges[-1]) - int(edges[0]) + 1 != edges.numel()  # scattered: indexed writes
    monkeypatch.setitem(ADAPTERS.INSTANCE_CHECK, "max_edges", 10)
    problem = PROBLEMS.spingnn_layer(0, 2, 1)
    adapter = ADAPTERS.create("oeq", *problem, torch.float64, "cpu", src, dst, num_nodes, allow_cpu=True, library=fake_oeq())
    instance = adapter.info["instance_check"]
    assert instance["status"] == "PASS" and instance["nodes"] == k and instance["checked_edges"] == edges.numel()
    empty = torch.zeros(0, dtype=torch.int64)
    assert ADAPTERS.check_instance(torch, None, None, empty, empty, 3, torch.float32, "cpu")["status"] == "SKIPPED"


@pytest.mark.parametrize("dtype,delta", [("float32", 2e-5), ("float64", 1e-8)])
def test_numerical_failures_record_their_error_magnitudes(tmp_path, monkeypatch, dtype, delta):
    import torch

    baseline = torch.tensor([1.0, 2.0, 0.0], dtype=getattr(torch, dtype))
    candidate = baseline.clone()
    candidate[1] += delta
    args = numerical_fixture(tmp_path, monkeypatch, baseline, candidate)
    args.diagnostics = tmp_path / "diagnostics.json"
    with pytest.raises(AssertionError):
        bench.compare_tensors(args)
    assert not args.output.exists()  # the gate's own contract is unchanged
    record = json.loads(args.diagnostics.read_text())
    assert record["status"] == "NUMERICAL_FAIL" and record["failed_tensors"] == ["tensor0"]
    worst = record["worst"]
    assert worst["mismatched"] == 1 and worst["numel"] == 3 and worst["dtype"] == "torch." + dtype
    assert worst["max_abs_error"] == pytest.approx(delta, rel=1e-2) and worst["max_rel_error"] == pytest.approx(
        delta / 2, rel=1e-2
    )
    assert worst["normwise_rel_error"] == pytest.approx(delta / 2, rel=1e-2)
    assert (worst["rtol"], worst["atol"]) == tuple(
        bench.NUMERICAL_TOLERANCES["torch." + dtype][key] for key in ("rtol", "atol")
    )


def test_numerical_diagnostics_label_conv_tensors_and_skip_invalid_comparisons(tmp_path, monkeypatch):
    import torch

    baseline = torch.tensor([0.0, 1.0], dtype=torch.float64)
    args = numerical_fixture(tmp_path, monkeypatch, baseline, baseline.clone())
    args.diagnostics = tmp_path / "pass.json"
    bench.compare_tensors(args)
    assert json.loads(args.diagnostics.read_text())["status"] == "NUMERICAL_PASS" and args.output.exists()
    reports = [{"workload": {"family": "conv-uvu-soc", "workload": "backward"}}] * 2
    tensors = [tuple(torch.ones(2, dtype=torch.float64) for _ in range(4))] * 2
    record = bench.write_tensor_diagnostics(torch, tmp_path / "conv.json", reports, tensors)
    assert [row["tensor"] for row in record["tensors"]] == ["output", "d1/x", "d1/edge_attr", "d1/weight"]
    mixed = [tensors[0], (torch.ones(2, dtype=torch.float32),) * 4]
    assert bench.write_tensor_diagnostics(torch, tmp_path / "mixed.json", reports, mixed) is None
    assert not (tmp_path / "mixed.json").exists()


@pytest.mark.parametrize("name", ADAPTERS.ADAPTERS)
def test_driver_measures_adapters_exactly_like_te3nn_backends(name, monkeypatch, float64_default):
    import torch
    from te3nn import o3

    module = ADAPTERS.load(name)
    library = fake_luna() if name == "luna" else fake_oeq()
    monkeypatch.setattr(module, "import_library", lambda: library)
    monkeypatch.setattr(ADAPTERS, "require_device", lambda torch, device, allow_cpu=False: torch.device(device))
    handle, step, description = bench.make_workload(conv_args(backend=name, workload="double-backward", layer=0), torch, o3)
    reference, reference_step, reference_description = bench.make_workload(
        conv_args(backend="codegen", workload="double-backward", layer=0), torch, o3
    )
    assert description == reference_description
    assert handle.details["ir_key"] == reference.details["ir_key"]  # same lowered problem as the T-e3nn arms
    assert all(relative_error(value, expected) <= 1e-12 for value, expected in zip(step(), reference_step()))
    assert (handle.implementation, handle.last_impl(), handle.last_impl_source) == ("adapter:" + name, name, "adapter")
    report = bench.conv_report(argparse.Namespace(device="cpu"), handle, description, name, 0.5, {})
    assert report["verification"]["status"] == "PASS" and report["library"]["distribution"] == module.DISTRIBUTION
    import te3nn

    assert report["te3nn"]["version"] == te3nn.__version__ and report["resolved_backend"] == name
    json.dumps(report, allow_nan=False)


def test_formal_pairs_keep_one_conv_backend_per_arm(tmp_path):
    args, pairs = paired_fixture(tmp_path)
    identity = {
        "baseline": {"backend": "luna", "implementation": "adapter:luna", "last_impl": "luna"},
        "candidate": {"backend": "triton", "implementation": "o3.TensorProductConv", "last_impl": "triton"},
    }
    for pair in pairs:
        for arm in ("baseline", "candidate"):
            path = Path(pair[arm])
            report = json.loads(path.read_text())
            report["conv"] = dict(identity[arm], first_step_seconds=1.0)
            path.write_text(json.dumps(report))
    bench.compare_pairs(args)
    assert json.loads(args.output.read_text())["conv_arms"] == identity
    path = Path(pairs[3]["baseline"])
    report = json.loads(path.read_text())
    report["conv"]["last_impl"] = "folded"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Conv backend drift within arm"):
        bench.compare_pairs(argparse.Namespace(pairs=args.pairs, output=tmp_path / "drift.json"))


def test_existing_pair_comparisons_have_no_conv_fields(tmp_path):
    args, _ = paired_fixture(tmp_path)
    bench.compare_pairs(args)
    assert "conv_arms" not in json.loads(args.output.read_text())


# --- P3a: A100/H100 lanes, tuning provenance, the informational fastest arm ----------------------------------------


@pytest.mark.parametrize(
    "expected,name,match",
    [
        ("A100", "NVIDIA A100-SXM4-40GB", True),
        ("A100", "NVIDIA A100-PCIE-40GB", True),
        ("A100", "NVIDIA A100 80GB PCIe", True),
        ("A100", "NVIDIA A800-SXM4-80GB", False),
        ("A800", "NVIDIA A800-SXM4-80GB", True),
        ("A30", "NVIDIA A30", True),
        ("A30", "NVIDIA RTX A3000 Laptop GPU", False),
        ("H100", "NVIDIA H100 80GB HBM3", True),
        ("H100", "NVIDIA H100 PCIe", True),
        ("H100", "NVIDIA H100 NVL", True),
        ("H100", "NVIDIA H800", False),
        ("H800", "NVIDIA H800", True),
        ("H20", "NVIDIA H20", True),
        ("H20", "NVIDIA H200", False),
        ("H20", "NVIDIA GH200 480GB", False),
        ("V100|V100S", "Tesla V100S-PCIE-32GB", True),
        ("V100|V100S", "Tesla V100-SXM2-32GB", True),
        ("V100", "Quadro GV100", False),
        ("4090", "NVIDIA GeForce RTX 4090", True),
        ("h100", "NVIDIA H100 PCIe", True),  # case-insensitive, so GPU_TYPE=h100 also works for direct runs
        ("RTX 4090", "NVIDIA GeForce RTX 4090", True),
        ("", "NVIDIA H100 PCIe", False),
    ],
)
def test_gpu_names_match_whole_model_tokens(expected, name, match):
    assert bench.gpu_name_matches(expected, name) is match


def test_fastest_arms_are_tier1_only():
    with pytest.raises(ValueError, match=r"Tier-3: CC 7\.0 < 8\.0.*fastest arm.*needs compute capability >= 8\.0"):
        bench.conv_tier_policy("fastest", (7, 0), {"TE3NN_TRITON_ALLOW_SM70": "1"})
    assert bench.conv_tier_policy("fastest", (9, 0), {}) is None


def test_tuning_record_digests_the_json_cache_content(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    default = bench.tuning_record({})
    assert default["autotune"] == "cache" and default["tune_dir_source"] == "library_default"
    assert default["tune_dir"] == str((tmp_path / "home" / ".cache" / "te3nn" / "tune").resolve())
    cache = tmp_path / "tune"
    environ = {"TE3NN_TUNE_DIR": str(cache), "TE3NN_TRITON_AUTOTUNE": "cache", "TE3NN_ALLOW_EXTERNAL": "1"}
    absent = bench.tuning_record(environ)
    assert (absent["state"], absent["cache_sha256"], absent["allow_external"]) == ("absent", None, "1")
    cache.mkdir()
    empty = bench.tuning_record(environ)
    assert empty["state"] == "empty" and empty["cache_sha256"] == bench.digest_json({})
    (cache / "sub").mkdir()
    (cache / "sub" / "a.json").write_text('{"be": 16}')
    populated = bench.tuning_record(environ)
    assert populated["state"] == "populated" and populated["files"] == 1
    (cache / "sub" / "a.json.lock").write_text("")  # locks and temporary files are not cache content
    assert bench.tuning_record(environ) == populated and bench.tuning_change(populated, bench.tuning_record(environ)) is None
    (cache / "sub" / "a.json").write_text('{"be": 32}')
    changed = bench.tuning_record(environ)
    assert changed["cache_sha256"] != populated["cache_sha256"]
    assert "tuning or backend selection inside a measured process" in bench.tuning_change(populated, changed)
    tuning = dict(populated, autotune="1")  # the tune step writes the cache on purpose
    assert bench.tuning_change(tuning, dict(changed, autotune="1")) is None


def test_frozen_tuning_cache_belongs_to_one_gpu_model():
    name = "NVIDIA H100 80GB HBM3"
    assert bench.check_tune_device(name, {}) is None
    assert bench.check_tune_device(name, {bench.TUNE_DEVICE_VARIABLE: name}) == name
    with pytest.raises(ValueError, match="tuned on 'NVIDIA H100 PCIe'"):
        bench.check_tune_device(name, {bench.TUNE_DEVICE_VARIABLE: "NVIDIA H100 PCIe"})


def test_configuration_records_are_json():
    import collections
    import dataclasses

    Config = collections.namedtuple("Config", "block_edges block_channels num_warps")

    @dataclasses.dataclass
    class Tile:
        be: int
        ratio: float

    value = {"a": Config(16, 8, 4), 2: [Tile(8, float("nan")), None], "z": object}
    record = bench.jsonable(value)
    assert record["a"] == {"block_edges": 16, "block_channels": 8, "num_warps": 4}
    assert record["2"][0] == {"be": 8, "ratio": "nan"} and record["2"][1] is None and record["z"].startswith("<class")
    json.dumps(record, allow_nan=False)


def test_conv_report_records_the_selection_and_kernel_configuration(float64_default):
    import torch
    from te3nn import o3

    _, _, description = bench.make_workload(conv_args(backend="folded", workload="inference", layer=0), torch, o3)
    state = {"selected": "triton", "kernel": {"triton_config": {"a": {"be": 16}}, "variant": "be=16;0123"}}
    handle = bench.ConvHandle(
        "fastest",
        "o3.TensorProductConv",
        lambda: state["selected"],
        "conv.last_impl",
        {"resolved_backend": "fastest"},
        selected=lambda: state["selected"],
        kernel=lambda: state["kernel"],
    )
    cpu = argparse.Namespace(device="cpu")
    kernel = copy.deepcopy(state["kernel"])
    report = bench.conv_report(
        cpu, handle, description, "triton", 0.5, {}, selection_after_warmup="triton", kernel_after_warmup=kernel
    )
    assert (report["selected_backend"], report["triton"], report["informational"]) == ("triton", kernel, True)
    state["kernel"]["triton_config"]["a"]["be"] = 32
    with pytest.raises(ValueError, match="Triton kernel configuration changed during measurement"):
        bench.conv_report(
            cpu, handle, description, "triton", 0.5, {}, selection_after_warmup="triton", kernel_after_warmup=kernel
        )
    state["selected"] = "folded"
    with pytest.raises(ValueError, match="selection changed during measurement: 'triton' -> 'folded'"):
        bench.conv_report(cpu, handle, description, "folded", 0.5, {}, selection_after_warmup="triton")
    folded, step, _ = bench.make_workload(conv_args(backend="folded", workload="inference", layer=0), torch, o3)
    step()
    selected = folded.selected_backend()  # the backend name, where the tree exposes conv.selected_backend
    plain = bench.conv_report(
        cpu, folded, description, "folded", 0.5, {}, selection_after_warmup=selected, kernel_after_warmup=None
    )
    assert plain["triton"] is None and plain["informational"] is False  # folded reads no tuning cache
    assert plain["selected_backend"] in (None, "folded")


def test_triton_record_is_provenance_only(float64_default):
    import collections
    import torch
    from te3nn import o3
    from te3nn.kernels.ir import lower_tensor_product

    _, step, _ = bench.make_workload(conv_args(backend="folded", workload="inference", layer=0), torch, o3)
    problem = PROBLEMS.spingnn_layer(0, 1, 1)
    ir = lower_tensor_product(o3.TensorProduct(*problem, shared_weights=False, internal_weights=False))
    Config = collections.namedtuple("Config", "block_edges num_warps")

    class Tuned(torch.nn.Module):
        triton_config = Config(16, 4)

    class Broken(torch.nn.Module):
        @property
        def triton_config(self):
            raise RuntimeError("not resolved yet")

    record = bench.triton_record(Tuned(), ir)
    assert record["triton_config"] == {"block_edges": 16, "num_warps": 4}
    assert ("variant" in record) != ("variant_error" in record)  # the variant needs triton; its absence is recorded
    assert "RuntimeError" in bench.triton_record(Broken(), ir)["triton_config_error"]
    assert "triton_config" not in bench.triton_record(torch.nn.Module(), ir)  # trees without the attribute


def test_conv_fastest_backend_degrades_gracefully(float64_default):
    import torch
    from te3nn import o3

    args = conv_args(backend="fastest", workload="backward", layer=0)
    try:
        handle, step, _ = bench.make_workload(args, torch, o3)
    except ValueError as error:  # a source tree without backend="fastest"
        assert "--backend fastest is unavailable in this e3nn source tree" in str(error)
        return
    assert all(torch.isfinite(value).all() for value in step())
    assert handle.selected_backend() is None or isinstance(handle.selected_backend(), str)
    assert isinstance(handle.kernel_config(), dict)  # fastest reads the tuning cache: its configuration is recorded


def conv_pairs(tmp_path, tunings):
    """``paired_fixture`` turned into conv-uvu-soc reports with ``measurement.tuning`` from ``tunings(arm, index)``."""
    args, pairs = paired_fixture(tmp_path)
    workload = {"family": bench.CONV_FAMILY, "workload": "inference"}
    for index, pair in enumerate(pairs):
        for arm in ("baseline", "candidate"):
            path = Path(pair[arm])
            report = json.loads(path.read_text())
            report.update(workload=workload, workload_sha256=bench.digest_json(workload))
            tuning = tunings(arm, index)
            if tuning is not None:
                report["measurement"]["tuning"] = tuning
            path.write_text(json.dumps(report))
    return args


FROZEN_TUNING = {
    "autotune": "cache",
    "tune_dir": "/job/tuning/cache",
    "tune_dir_source": "environment",
    "state": "populated",
    "files": 3,
    "cache_sha256": "c" * 64,
    "allow_external": "1",
}


@pytest.mark.parametrize(
    "tuning,error",
    [
        (None, "without a tuning record"),
        (dict(FROZEN_TUNING, autotune="1"), "tuning inside a measured process"),
        (dict(FROZEN_TUNING, tune_dir_source="library_default"), "without an explicit TE3NN_TUNE_DIR"),
        (dict(FROZEN_TUNING, autotune="yes"), "TE3NN_TRITON_AUTOTUNE='yes'"),
    ],
)
def test_formal_conv_evidence_never_tunes_in_a_measured_process(tmp_path, tuning, error):
    args = conv_pairs(tmp_path, lambda arm, index: tuning)
    with pytest.raises(ValueError, match=error):
        bench.compare_pairs(args)


@pytest.mark.parametrize("tuning", [FROZEN_TUNING, dict(FROZEN_TUNING, autotune="0", state="empty", files=0)])
def test_formal_conv_pairs_accept_frozen_or_default_configurations(tmp_path, tuning):
    args = conv_pairs(tmp_path, lambda arm, index: tuning)
    bench.compare_pairs(args)
    result = json.loads(args.output.read_text())
    assert result["status"] == "PERFORMANCE_PASS" and result["tuning"] == tuning


def test_formal_conv_pairs_require_identical_frozen_configurations(tmp_path):
    other = dict(FROZEN_TUNING, cache_sha256="d" * 64)
    args = conv_pairs(tmp_path, lambda arm, index: other if arm == "candidate" and index == 3 else FROZEN_TUNING)
    with pytest.raises(ValueError, match="Paired arms used different tuning configurations"):
        bench.compare_pairs(args)


def test_formal_pairs_keep_the_selection_and_triton_configuration_per_arm(tmp_path):
    args, pairs = paired_fixture(tmp_path)
    kernel = {"triton_config": {"a": {"be": 16, "bu": 8, "warps": 4}}, "variant": "be=16,bu=8,warps=4;0123"}
    identity = {
        "baseline": {"backend": "luna", "implementation": "adapter:luna", "last_impl": "luna", "selected_backend": None},
        "candidate": {"backend": "fastest", "implementation": "o3.TensorProductConv", "last_impl": "triton"},
    }
    identity["baseline"]["triton"] = None
    identity["candidate"].update(selected_backend="triton", triton=kernel)
    for pair in pairs:
        for arm in ("baseline", "candidate"):
            path = Path(pair[arm])
            report = json.loads(path.read_text())
            report["conv"] = dict(copy.deepcopy(identity[arm]), first_step_seconds=1.0)
            path.write_text(json.dumps(report))
    bench.compare_pairs(args)
    assert json.loads(args.output.read_text())["conv_arms"] == identity
    path = Path(pairs[2]["candidate"])
    report = json.loads(path.read_text())
    report["conv"]["triton"]["triton_config"]["a"]["be"] = 32  # another configuration in one process of the arm
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Conv backend drift within arm"):
        bench.compare_pairs(argparse.Namespace(pairs=args.pairs, output=tmp_path / "drift.json"))


def test_conv_runs_keep_the_tuning_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("TE3NN_TUNE_DIR", str(tmp_path / "frozen-copy"))
    monkeypatch.setenv("TE3NN_TRITON_AUTOTUNE", "cache")
    for policy in ("shared", "isolated"):  # the tuning cache is configuration, never a per-process JIT cache
        folder = tmp_path / policy
        folder.mkdir()
        _, env, _, _, _ = child_launch(
            folder, monkeypatch, "--family", "conv-uvu-soc", "--workload", "inference", "--jit-caches", policy
        )
        assert env["TE3NN_TUNE_DIR"] == str(tmp_path / "frozen-copy") and env["TE3NN_TRITON_AUTOTUNE"] == "cache"


# --- guards of the evidence rules -----------------------------------------------------------------------------------
# Review round 1 asked that every check of validate_report, validate_tuning and compare-pairs is pinned by a test
# that fails when the check is removed. The tests assert the reason: a neighbouring check often rejects the same
# evidence for another one.

INVALID_REPORT = "Incomplete or invalid measurement report"
INSUFFICIENT = "Insufficient warmup or measured work"
NO_ALLOCATION = "Formal comparison requires a Slurm GPU allocation"
MISMATCH = "Paired allocation/runtime/workload mismatch"


def rewrite(path, change):
    """Apply ``change`` to the JSON document at ``path``: evidence edited after it was written."""
    value = json.loads(Path(path).read_text())
    change(value)
    Path(path).write_text(json.dumps(value))


def drop_source_file(report):
    """A self-consistent source record of only 20 - 1 files of the 21 of ``paired_fixture``."""
    for name in ("e3nn/file0.py", "e3nn/file1.py"):
        del report["source"]["files"][name]
    report["source"]["tree_sha256"] = bench.digest_json(report["source"]["files"])


def other_driver(report):
    report.update(driver_sha256="c" * 64)
    report["source"].update(driver_sha256="c" * 64)  # a self-consistent report of another driver


def other_workload(report):
    report["workload"] = {"batch": 1}
    report["workload_sha256"] = bench.digest_json(report["workload"])


def other_source(report):
    report["source"]["files"]["e3nn/file1.py"] = "c" * 64
    report["source"]["tree_sha256"] = bench.digest_json(report["source"]["files"])


REPORT_DEFECTS = {
    "schema": (lambda r: r.update(schema=2), INVALID_REPORT),
    "status": (lambda r: r.update(status="INVALID"), INVALID_REPORT),
    "passed": (lambda r: r.update(passed=True), INVALID_REPORT),  # a run never declares itself a pass
    "run_complete": (lambda r: r.update(run_complete=False), INVALID_REPORT),
    "errors": (lambda r: r.update(errors=["Child exited with status 1"]), INVALID_REPORT),
    "returncode": (lambda r: r.update(returncode=1), INVALID_REPORT),
    "mode": (lambda r: r.update(mode="profile"), INVALID_REPORT),
    "workload-digest": (lambda r: r.update(workload_sha256="0" * 64), "Workload digest mismatch"),
    "tree-digest": (lambda r: r["source"]["files"].update({"e3nn/late.py": "c" * 64}), "Incomplete source evidence"),
    "source-files": (drop_source_file, "Incomplete source evidence"),
    "source-driver": (lambda r: r["source"].update(driver_sha256="c" * 64), "Incomplete source evidence"),
    "finite": (lambda r: r["numerical"].update(finite=False), "Missing finite numerical probe"),
    "allocation": (lambda r: r.update(allocation=None), NO_ALLOCATION),
    "gpu-uuid": (lambda r: r["runtime"]["gpu"].pop("uuid"), NO_ALLOCATION),
    "warmup": (lambda r: r.update(warmup=19), INSUFFICIENT),
    "blocks": (lambda r: r["blocks"].pop(), INSUFFICIENT),
    "steps": (lambda r: r["blocks"][2].update(steps=199), INSUFFICIENT),
    "zero-time": (lambda r: r["blocks"][1].update(wall_seconds=0.0), "Invalid timing"),
    "infinite-time": (lambda r: r["blocks"][1].update(wall_seconds=float("inf")), "Invalid timing"),
    "pid": (lambda r: r["process"].update(pid=r["pid"] + 1), "Memory process identity mismatch"),
    "memory-scope": (lambda r: r["memory"].update(scope="node"), "Memory process identity mismatch"),
    "window": (lambda r: r.update(finished_monotonic_ns=r["started_monotonic_ns"]), "Invalid execution time window"),
}


@pytest.mark.parametrize("defect", sorted(REPORT_DEFECTS))
def test_report_validation_names_every_defect(tmp_path, defect):
    change, error = REPORT_DEFECTS[defect]
    _, pairs = paired_fixture(tmp_path)
    report = json.loads(Path(pairs[0]["baseline"]).read_text())
    assert len(report["source"]["files"]) == 21
    bench.validate_report(report)
    change(report)
    with pytest.raises(ValueError, match=error):
        bench.validate_report(report)


def test_informal_validation_relaxes_only_the_formal_rules(tmp_path):
    _, pairs = paired_fixture(tmp_path)
    report = json.loads(Path(pairs[0]["baseline"]).read_text())
    conv = {"family": bench.CONV_FAMILY, "workload": "inference"}
    report.update(allocation=None, warmup=1, blocks=[{"steps": 1, "wall_seconds": 0.5}])  # a numerical probe on a CPU
    report.update(workload=conv, workload_sha256=bench.digest_json(conv), runtime={})
    bench.validate_report(report, formal=False)
    with pytest.raises(ValueError, match=NO_ALLOCATION):
        bench.validate_report(report)
    report.update(allocation="job", runtime={"gpu": {"uuid": "GPU-A"}})
    with pytest.raises(ValueError, match=INSUFFICIENT):
        bench.validate_report(report)
    report.update(warmup=20, blocks=[{"steps": 200, "wall_seconds": 0.5}] * 5)
    with pytest.raises(ValueError, match="Formal conv measurement without a tuning record"):
        bench.validate_report(report)  # the conv family: formal evidence records its tuning
    report["measurement"]["tuning"] = dict(FROZEN_TUNING)
    bench.validate_report(report)
    for defect in ("status", "errors", "workload-digest", "source-files", "finite", "zero-time", "pid", "window"):
        broken = copy.deepcopy(report)
        REPORT_DEFECTS[defect][0](broken)
        with pytest.raises(ValueError, match=REPORT_DEFECTS[defect][1]):
            bench.validate_report(broken, formal=False)


@pytest.mark.parametrize("missing", ["autotune", "cache_sha256"])
def test_tuning_records_need_the_mode_and_the_cache_digest(missing):
    tuning = {key: value for key, value in FROZEN_TUNING.items() if key != missing}
    with pytest.raises(ValueError, match="Formal conv measurement without a tuning record"):
        bench.validate_tuning(tuning)
    with pytest.raises(ValueError, match="Formal conv measurement without a tuning record"):
        bench.validate_tuning("cache")
    bench.validate_tuning(dict(FROZEN_TUNING))


def test_architecture_defaults_need_no_tuning_directory():
    # TE3NN_TRITON_AUTOTUNE=0 reads no cache: the directory (here the library default, absent) is irrelevant.
    defaults = dict(FROZEN_TUNING, autotune="0", tune_dir_source="library_default", state="absent", files=0)
    bench.validate_tuning(dict(defaults, cache_sha256=None))
    with pytest.raises(ValueError, match="without an explicit TE3NN_TUNE_DIR"):
        bench.validate_tuning(dict(defaults, autotune="cache"))


def set_memory(path, gpu_bytes=None, rss=None, **identity):
    """Rewrite the raw samples of the report at ``path`` (and their digest and summaries) consistently."""
    path = Path(path)
    samples = json.loads((path.parent / "samples.json").read_text())
    for sample in samples:
        sample.update(identity)
        if gpu_bytes is not None:
            sample["gpu_bytes"] = gpu_bytes
        if rss is not None:
            sample["VmRSS"] = rss
    (path.parent / "samples.json").write_text(json.dumps(samples))

    def change(report):
        report["memory"]["samples_sha256"] = bench.digest_file(path.parent / "samples.json")
        for phase in ("cold", "steady"):
            report["memory"][phase] = bench.summarize_samples(samples, phase)

    rewrite(path, change)


def reuse_process(path):
    """The process of the report at ``path`` becomes the one of the first measurement (pid 1), consistently."""
    set_memory(path, pid=1, start_ticks=1001)
    rewrite(path, lambda r: (r.update(pid=1), r["process"].update(pid=1, start_ticks=1001)))


PAIR_DEFECTS = {
    "window": (lambda path: rewrite(path, lambda r: r.update(started_monotonic_ns=1)), "disagrees with execution windows"),
    "samples-digest": (lambda path: (path.parent / "samples.json").write_text("[]\n"), "Memory samples changed"),
    "sample-pid": (lambda path: set_memory(path, pid=99), "Raw memory process/UUID identity mismatch"),
    "sample-start": (lambda path: set_memory(path, start_ticks=99), "Raw memory process/UUID identity mismatch"),
    "sample-uuid": (lambda path: set_memory(path, gpu_uuid="GPU-B"), "Raw memory process/UUID identity mismatch"),
    "summary": (
        lambda path: rewrite(path, lambda r: r["memory"]["steady"].update(gpu_peak_bytes=1)),
        "Memory summary disagrees with raw samples",
    ),
    "process-reuse": (reuse_process, "A process was reused across measurements"),
    "allocation": (lambda path: rewrite(path, lambda r: r.update(allocation="another-job")), MISMATCH),
    "hostname": (lambda path: rewrite(path, lambda r: r.update(hostname="another-node")), MISMATCH),
    "runtime": (lambda path: rewrite(path, lambda r: r["runtime"].update(torch="2.10.0")), MISMATCH),
    "workload": (lambda path: rewrite(path, other_workload), MISMATCH),
    "warmup": (lambda path: rewrite(path, lambda r: r.update(warmup=21)), MISMATCH),
    "steps": (lambda path: rewrite(path, lambda r: [block.update(steps=201) for block in r["blocks"]]), MISMATCH),
    "memory-window": (lambda path: rewrite(path, lambda r: r["memory"].update(window="process_lifetime")), MISMATCH),
    "driver": (lambda path: rewrite(path, other_driver), MISMATCH),
    "measurement": (lambda path: rewrite(path, lambda r: r["measurement"].update(sample_interval_seconds=0.5)), MISMATCH),
    "source": (lambda path: rewrite(path, other_source), "Source drift within arm"),
}


@pytest.mark.parametrize("defect", sorted(PAIR_DEFECTS))
def test_formal_pairs_name_every_inconsistency(tmp_path, defect):
    change, error = PAIR_DEFECTS[defect]
    args, pairs = paired_fixture(tmp_path)
    change(Path(pairs[2]["candidate"]))  # the sixth of ten processes
    with pytest.raises(ValueError, match=error):
        bench.compare_pairs(args)
    assert not args.output.exists()


def test_formal_pairs_need_five_alternating_pairs_of_formal_reports(tmp_path):
    args, pairs = paired_fixture(tmp_path)
    bench.write_json(tmp_path / "four.json", {"pairs": pairs[:4]})
    with pytest.raises(ValueError, match="At least five independent pairs are required"):
        bench.compare_pairs(argparse.Namespace(pairs=tmp_path / "four.json", output=tmp_path / "four-result.json"))
    same_order = [dict(pair, order=["baseline", "candidate"]) for pair in pairs]
    bench.write_json(tmp_path / "ab.json", {"pairs": same_order})
    with pytest.raises(ValueError, match="Pairs must alternate AB/BA"):
        bench.compare_pairs(argparse.Namespace(pairs=tmp_path / "ab.json", output=tmp_path / "ab-result.json"))
    for pair in pairs:  # consistent with each other, but no formal evidence: every report lacks its allocation
        for arm in ("baseline", "candidate"):
            rewrite(pair[arm], lambda r: r.update(allocation=None))
    with pytest.raises(ValueError, match=NO_ALLOCATION):
        bench.compare_pairs(args)
    assert not args.output.exists()


def compared(args):
    """The status of ``compare-pairs`` (it exits with 1 after writing a rejected comparison)."""
    try:
        bench.compare_pairs(args)
    except SystemExit as error:
        assert error.code == 1
    result = json.loads(args.output.read_text())
    assert result["passed"] is (result["status"] == "PERFORMANCE_PASS")
    return result["status"]


@pytest.mark.parametrize(
    "ratio,status",
    [(0.9, "PERFORMANCE_PASS"), (0.91, "PERFORMANCE_REJECTED"), (0.95, "PERFORMANCE_REJECTED")],  # 1 / 1.10 = 0.909
)
def test_formal_pairs_need_a_ten_percent_median_time_gain(tmp_path, ratio, status):
    args, _ = paired_fixture(tmp_path, ratio=ratio)
    assert compared(args) == status


@pytest.mark.parametrize(
    "gpu_bytes,status", [(900, "PERFORMANCE_PASS"), (910, "PERFORMANCE_REJECTED")]  # the same speed, less GPU memory
)
def test_formal_pairs_accept_a_ten_percent_median_memory_gain(tmp_path, gpu_bytes, status):
    args, pairs = paired_fixture(tmp_path, ratio=1.0)
    for pair in pairs:
        set_memory(pair["candidate"], gpu_bytes=gpu_bytes)
    assert compared(args) == status


@pytest.mark.parametrize("quantity", ["time", "gpu"])
def test_formal_pairs_need_the_gain_in_every_pair(tmp_path, quantity):
    args, pairs = paired_fixture(tmp_path, ratio=0.8 if quantity == "time" else 1.0)
    for index, pair in enumerate(pairs):
        if quantity == "gpu":
            set_memory(pair["candidate"], gpu_bytes=1001 if index == 4 else 800)
        elif index == 4:  # one pair without a gain: the median still shows 20 %
            rewrite(pair["candidate"], lambda r: [block.update(wall_seconds=1.01) for block in r["blocks"]])
    assert compared(args) == "PERFORMANCE_REJECTED"
    result = json.loads(args.output.read_text())
    assert result["median_ratios"][quantity] == pytest.approx(0.8) and result["pair_ratios"][4][quantity] > 1


@pytest.mark.parametrize(
    "memory,status",
    [
        ({"gpu_bytes": 1050}, "PERFORMANCE_PASS"),  # a 20 % time gain with a 5 % regression: the bound is inclusive
        ({"gpu_bytes": 1060}, "PERFORMANCE_REJECTED"),
        ({"rss": 105}, "PERFORMANCE_PASS"),
        ({"rss": 106}, "PERFORMANCE_REJECTED"),  # host memory regressions count as well
    ],
)
def test_formal_pairs_bound_the_median_regressions(tmp_path, memory, status):
    args, pairs = paired_fixture(tmp_path)
    for pair in pairs:
        set_memory(pair["candidate"], **memory)
    assert compared(args) == status


CONV_ARMS = {
    "baseline": {
        "backend": "luna",
        "implementation": "adapter:luna",
        "last_impl": "luna",
        "selected_backend": None,
        "triton": None,
    },
    "candidate": {
        "backend": "fastest",
        "implementation": "o3.TensorProductConv",
        "last_impl": "triton",
        "selected_backend": "triton",
        "triton": {"variant": "be=16,bu=8,warps=4;0123"},
    },
}


@pytest.mark.parametrize(
    "key,value",
    [
        ("backend", "triton"),
        ("implementation", "inline-v1-reference"),
        ("last_impl", "folded"),
        ("selected_backend", "folded"),
        ("triton", {"variant": "be=32,bu=8,warps=4;0123"}),
    ],
)
def test_formal_pairs_reject_any_drift_within_a_conv_arm(tmp_path, key, value):
    args, pairs = paired_fixture(tmp_path)
    for pair in pairs:
        for arm in ("baseline", "candidate"):
            rewrite(pair[arm], lambda r: r.update(conv=dict(copy.deepcopy(CONV_ARMS[arm]), first_step_seconds=1.0)))
    bench.compare_pairs(args)
    assert json.loads(args.output.read_text())["conv_arms"] == CONV_ARMS
    rewrite(pairs[4]["candidate"], lambda r: r["conv"].update({key: value}))  # the last process of the arm
    with pytest.raises(ValueError, match="Conv backend drift within arm"):
        bench.compare_pairs(argparse.Namespace(pairs=args.pairs, output=tmp_path / "drift.json"))
    assert not (tmp_path / "drift.json").exists()


def test_formal_conv_pairs_compare_every_tuning_record_with_the_first(tmp_path):
    other = dict(FROZEN_TUNING, cache_sha256="d" * 64)
    args = conv_pairs(tmp_path, lambda arm, index: other if (arm, index) == ("candidate", 0) else FROZEN_TUNING)
    with pytest.raises(ValueError, match="Paired arms used different tuning configurations"):
        bench.compare_pairs(args)  # already the second process differs


def test_a_run_whose_tuning_cache_changed_is_invalid(tmp_path, monkeypatch):
    import sys

    cache = tmp_path / "tune"
    cache.mkdir()
    (cache / "tile.json").write_text('{"be": 16}')
    monkeypatch.setenv("TE3NN_TUNE_DIR", str(cache))
    monkeypatch.setenv("TE3NN_TRITON_AUTOTUNE", "cache")
    conv = ("--family", "conv-uvu-soc", "--workload", "inference")
    _, _, _, root, manifest = child_launch(tmp_path, monkeypatch, *conv)

    class Child:  # a child that tuned (or selected a backend) and wrote the result into the tuning cache
        pid, returncode = os.getpid(), 0

        def __init__(self, command, stdout, stderr, env):
            path = Path(env["TE3NN_TUNE_DIR"])
            (path / "late-{}.json".format(len(list(path.iterdir())))).write_text("{}")

        def poll(self):
            return self.returncode

    monkeypatch.setattr(bench.subprocess, "Popen", Child)

    def run(name, *argv):
        output = tmp_path / name
        head = ["tensor_product.py", "run", "--source-root", str(root), "--manifest", str(manifest), "--output", str(output)]
        monkeypatch.setattr(sys, "argv", head + ["--device", "cpu"] + list(argv))
        with pytest.raises(RuntimeError) as error:  # the child never closed its measurement window either
            bench.main()
        return str(error.value), json.loads((output / "report.json").read_text())

    error, report = run("measured", *conv)
    assert "tuning or backend selection inside a measured process" in error
    assert report["status"] == "INVALID" and report["errors"][-1].startswith("The tuning cache changed during the run")
    assert report["measurement"]["tuning"]["files"] == 1  # the record of the cache before the child started
    monkeypatch.setenv("TE3NN_TRITON_AUTOTUNE", "1")  # the tune step writes the cache on purpose
    error, report = run("tuning", *conv)
    assert "tuning cache changed" not in error and report["measurement"]["tuning"]["autotune"] == "1"
    error, report = run("generic", "--family", "tri-weighted", "--workload", "inference")
    assert "tuning cache changed" not in error and "tuning" not in report["measurement"]  # the other families: unchanged


@pytest.mark.parametrize("flag, value", [("--steps", "0"), ("--steps", "-1"), ("--warmup", "-1")])
def test_quick_conv_bench_rejects_empty_measurements(flag, value):
    """``--steps 0`` would take the median of no timings: argparse rejects it before any work."""
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quick_conv_bench.py")
    result = subprocess.run(
        [sys.executable, script, "--device", "cpu", "--backends", "folded", "--graph", "smoke", flag, value],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 2 and "must be an integer >=" in result.stderr, result.stderr
