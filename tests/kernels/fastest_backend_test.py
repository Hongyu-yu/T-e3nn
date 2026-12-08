"""``backend="fastest"`` (`te3nn.kernels.dispatch.FastestRunner`) on the CPU with an injected timer.

The candidates are ``folded`` (always), ``triton`` (only where it would run compiled kernels: never on this CPU) and,
with ``TE3NN_ALLOW_EXTERNAL=1``, the fake LunaEquivariance / openequivariance modules of ``external_backend_test``
(a permissive device check lets them run on the CPU). The timer is replaced, so the selection is deterministic.
"""
import json
import os
import pickle
import stat
import sys

import pytest
import torch

from te3nn import o3
from te3nn.kernels import Graph, dispatch
from te3nn.kernels.backends import external

import external_backend_test as fakes
from _problems import default_dtype, relerr, spingnn_soc_tps

graph_inputs, make_conv = fakes.graph_inputs, fakes.make_conv
cpu_allowed, install = fakes.cpu_allowed, fakes.install  # fixtures (fake libraries, CPU allowed)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """float64 session only; a private TE3NN_TUNE_DIR, no process decisions, external libraries not allowed."""
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("dtype-independent checks with explicit dtypes (run in the float64 session)")
    monkeypatch.setenv(dispatch.TUNE_DIR_ENV, str(tmp_path / "tune"))
    monkeypatch.delenv(dispatch.ALLOW_EXTERNAL_ENV, raising=False)
    monkeypatch.delenv(dispatch.FASTEST_CACHE_ENV, raising=False)
    dispatch.clear_fastest_decisions()
    external.clear_cache()
    yield
    dispatch.clear_fastest_decisions()
    external.clear_cache()


class Timer:
    """Fixed timings per candidate; records which candidates were timed (and runs each once)."""

    def __init__(self, **times):
        self.times = times
        self.calls = []

    def __call__(self, run, device, name):
        self.calls.append(name)
        run()
        return self.times[name]


@pytest.fixture
def timer():
    timer = Timer(folded=3e-3, luna=1e-3, oeq=2e-3)
    previous = dispatch.set_fastest_timer(timer)
    yield timer
    dispatch.set_fastest_timer(previous)


@pytest.fixture
def externals(monkeypatch, install):
    """Both fake libraries installed and allowed as candidates; ``externals(name, **options)`` replaces one."""
    monkeypatch.setenv(dispatch.ALLOW_EXTERNAL_ENV, "1")
    install("luna")
    install("oeq")
    return install


def cache_file(tmp_path):
    return tmp_path / "tune" / dispatch.FASTEST_CACHE_FILE


def entries(tmp_path):
    return json.loads(cache_file(tmp_path).read_text())["entries"]


# --- selection --------------------------------------------------------------------------------------------------------


def test_cached_oeq_winner_uses_native_backend_for_an_asymmetric_graph(timer, externals, tmp_path):
    timer.times["oeq"] = 5e-4
    conv, folded = make_conv("fastest"), make_conv("folded")
    x, y, w, src, dst = graph_inputs(conv)
    assert relerr(conv(x, y, w, src, dst), folded(x, y, w, src, dst)) <= 1e-12
    assert conv.selected_backend == conv.last_impl == "oeq"
    symmetric_selection = conv._runner.selection
    timings, stored = list(timer.calls), entries(tmp_path)

    asymmetric_src = src.clone()
    edge = torch.nonzero(src != dst)[0].item()
    asymmetric_src[edge] = dst[edge]
    out = conv(x, y, w, asymmetric_src, dst)
    assert relerr(out, folded(x, y, w, asymmetric_src, dst)) <= 1e-12
    assert conv.selected_backend == conv.last_impl == "folded"
    assert "reciprocal edge multiplicities" in conv.fallback_reason
    assert conv._runner.selection["rejected"]["oeq"] == conv.fallback_reason

    assert relerr(conv(x, y, w, src, dst), folded(x, y, w, src, dst)) <= 1e-12
    assert conv.selected_backend == conv.last_impl == "oeq" and conv.fallback_reason == ""
    assert conv._runner.selection is symmetric_selection and conv._runner.selection["rejected"] == {}
    assert timer.calls == timings and entries(tmp_path) == stored


def test_cpu_has_one_candidate_and_needs_no_timing(timer, tmp_path):
    conv, folded = make_conv("fastest"), make_conv("folded")
    assert conv.backend == "fastest" and conv.selected_backend is None and conv.last_impl is None
    x, y, w, src, dst = graph_inputs(conv)
    assert torch.equal(conv(x, y, w, src, dst), folded(x, y, w, src, dst))
    assert conv.selected_backend == "folded" and conv.last_impl == "folded" and conv.fallback_reason is None
    assert conv.triton_config is None and folded.triton_config is None
    assert timer.calls == []
    selection = conv._runner.selection
    assert selection["ranking"] == ["folded"] and selection["fields"]["candidates"] == ["folded"]
    assert "TE3NN_ALLOW_EXTERNAL=1" in selection["skipped"]["luna"] and "triton" in selection["skipped"]
    # the decision is cached in a private directory
    directory = tmp_path / "tune"
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(cache_file(tmp_path).stat().st_mode) == 0o600
    assert [entry["backend"] for entry in entries(tmp_path).values()] == ["folded"]


def test_picks_the_fastest_verified_candidate(timer, externals, tmp_path):
    conv, folded = make_conv("fastest"), make_conv("folded")
    x, y, w, src, dst = graph_inputs(conv, seed=1)
    x.requires_grad_(True)
    out = conv(x, y, w, src, dst)
    assert conv.selected_backend == "luna" and conv.last_impl == "luna"
    assert relerr(out, folded(x, y, w, src, dst)) <= 1e-12
    (grad,) = torch.autograd.grad(out.square().sum(), x)  # the selected runner is in the caller's autograd graph
    assert relerr(grad, torch.autograd.grad(folded(x, y, w, src, dst).square().sum(), x)[0]) <= 1e-12
    assert sorted(timer.calls) == ["folded", "luna", "oeq"]
    selection = conv._runner.selection
    assert selection["ranking"] == ["luna", "oeq", "folded"] and selection["traceable"] == "folded"
    assert selection["timings"] == {"folded": 3e-3, "luna": 1e-3, "oeq": 2e-3} and selection["rejected"] == {}
    assert all(error <= 1e-12 for error in selection["max_rel_errors"].values())
    fields = selection["fields"]
    assert fields["candidates"] == ["folded", "luna", "oeq"] and fields["grad"] is True and fields["graph"] is False
    assert (fields["edges_bucket"], fields["nodes_bucket"], fields["dtype"]) == (16, 8, "torch.float64")
    import te3nn

    assert fields["versions"]["luna"] == "0.2.0" and fields["versions"]["te3nn"] == te3nn.__version__
    # deterministic once decided: later calls, other modules of the problem, a fresh process (the cache) reuse it
    for _ in range(2):
        conv(x, y, w, src, dst)
    second = make_conv("fastest")
    second(x, y, w, src, dst)
    dispatch.clear_fastest_decisions()
    third = make_conv("fastest")
    third(x, y, w, src, dst)
    assert len(timer.calls) == 3 and second.selected_backend == third.selected_backend == "luna"
    assert third.last_impl == "luna" and len(entries(tmp_path)) == 1


def test_candidates_that_disagree_with_folded_are_rejected(timer, externals):
    externals("luna", scale=1 + 1e-7)  # refused by its own float64 probe
    externals("oeq", large_scale=1 + 1e-6)  # right on the 7-node probe, wrong on larger graphs: fastest's own check
    timer.times.update(oeq=1e-6)
    conv = make_conv("fastest")
    x, y, w, src, dst = graph_inputs(conv, num_nodes=10, seed=2)
    out = conv(x, y, w, src, dst)
    assert conv.selected_backend == "folded" and timer.calls == []  # one verified candidate: nothing to time
    rejected = conv._runner.selection["rejected"]
    assert "ExternalBackendMismatch" in rejected["luna"] and "max relative error" in rejected["oeq"]
    assert torch.equal(out, make_conv("folded")(x, y, w, src, dst))


def test_external_candidates_need_the_opt_in(timer, install):
    install("luna")
    conv = make_conv("fastest")
    x, y, w, src, dst = graph_inputs(conv)
    conv(x, y, w, src, dst)
    assert conv.selected_backend == "folded" and timer.calls == []
    assert conv._runner.selection["skipped"]["luna"].endswith("TE3NN_ALLOW_EXTERNAL=1")


def test_keys_buckets_gradient_mode_and_graph_reuse(timer, externals):
    conv = make_conv("fastest")
    x, y, w, src, dst = graph_inputs(conv, num_edges=13)  # 15 edges: bucket 16
    conv(x, y, w, src, dst)
    assert len(timer.calls) == 3
    conv(*graph_inputs(conv, num_edges=14, seed=4))  # 16 edges: same bucket
    assert len(timer.calls) == 3
    conv(*graph_inputs(conv, num_edges=30, seed=5))  # 32 edges: bucket 32
    assert len(timer.calls) == 6
    with torch.no_grad():
        conv(x, y, w, src, dst)
    x.requires_grad_(True)
    conv(x, y, w, src, dst)  # inference and gradient calls are separate decisions
    conv(x, y, w, graph=Graph(src, dst, x.shape[0]))  # so are calls with a reused Graph
    assert len(timer.calls) == 12
    keys = {key[3:] for key in conv._runner._choices}
    assert keys == {(16, 8, False, False), (32, 8, False, False), (16, 8, True, False), (16, 8, True, True)}


def test_float32_decisions(timer, externals):
    conv, folded = make_conv("fastest"), make_conv("folded")
    x, y, w, src, dst = graph_inputs(conv, dtype=torch.float32, seed=6)
    out = conv(x, y, w, src, dst)
    assert out.dtype == torch.float32 and conv.selected_backend == "luna"
    selection = conv._runner.selection
    assert selection["fields"]["dtype"] == "torch.float32" and all(e <= 1e-5 for e in selection["max_rel_errors"].values())
    assert relerr(out, folded(x, y, w, src, dst)) <= 1e-5


def test_failing_candidates_are_rejected_with_evidence(externals, monkeypatch):
    def timer(run, device, name):
        if name == "oeq":
            raise RuntimeError("timer exploded")
        return {"folded": 2.0, "luna": 3.0}[name]

    previous = dispatch.set_fastest_timer(timer)
    try:
        conv = make_conv("fastest")
        conv(*graph_inputs(conv, seed=7))
    finally:
        dispatch.set_fastest_timer(previous)
    selection = conv._runner.selection
    assert conv.selected_backend == "folded" and selection["ranking"] == ["folded", "luna"]
    assert "timer exploded" in selection["rejected"]["oeq"]


# --- the decision cache ---------------------------------------------------------------------------------------------------


def test_cache_invalidation_and_corruption(timer, externals, tmp_path, monkeypatch, caplog):
    import te3nn

    conv = make_conv("fastest")
    args = graph_inputs(conv, seed=8)
    conv(*args)
    assert len(timer.calls) == 3
    # a corrupt file is ignored (with a warning) and replaced by a valid one
    cache_file(tmp_path).write_text("{not json")
    dispatch.clear_fastest_decisions()
    make_conv("fastest")(*args)
    assert len(timer.calls) == 6 and "ignoring the decision cache" in caplog.text and len(entries(tmp_path)) == 1
    # a tampered entry (its fields no longer hash to its key, or an unknown backend) is ignored
    data = json.loads(cache_file(tmp_path).read_text())
    (digest,) = data["entries"]
    data["entries"][digest]["backend"] = data["entries"][digest]["ranking"][0] = "codegen"
    cache_file(tmp_path).write_text(json.dumps(data))
    dispatch.clear_fastest_decisions()
    tampered = make_conv("fastest")
    tampered(*args)
    assert len(timer.calls) == 9 and tampered.selected_backend == "luna"
    # another T-e3nn version (or library version, device, candidate set) is another key
    monkeypatch.setattr(te3nn, "__version__", "1.0.1")
    dispatch.clear_fastest_decisions()
    make_conv("fastest")(*args)
    assert len(timer.calls) == 12 and len(entries(tmp_path)) == 2
    monkeypatch.delenv(dispatch.ALLOW_EXTERNAL_ENV)
    dispatch.clear_fastest_decisions()
    only_folded = make_conv("fastest")
    only_folded(*args)
    assert only_folded.selected_backend == "folded" and len(entries(tmp_path)) == 3


def test_cache_can_be_disabled_and_unsafe_directories_are_refused(timer, externals, tmp_path, monkeypatch, caplog):
    conv = make_conv("fastest")
    args = graph_inputs(conv, seed=9)
    monkeypatch.setenv(dispatch.FASTEST_CACHE_ENV, "0")
    conv(*args)
    assert not (tmp_path / "tune").exists()
    monkeypatch.delenv(dispatch.FASTEST_CACHE_ENV)
    loose = tmp_path / "loose"
    loose.mkdir()
    os.chmod(loose, 0o777)
    monkeypatch.setenv(dispatch.TUNE_DIR_ENV, str(loose))
    dispatch.clear_fastest_decisions()
    make_conv("fastest")(*args)
    assert stat.S_IMODE(loose.stat().st_mode) == 0o700 and (loose / dispatch.FASTEST_CACHE_FILE).exists()
    shared = tmp_path / "shared"
    shared.mkdir()
    os.chmod(shared, 0o777)
    link = tmp_path / "link"
    link.symlink_to(shared)
    monkeypatch.setenv(dispatch.TUNE_DIR_ENV, str(link))
    dispatch.clear_fastest_decisions()
    refused = make_conv("fastest")
    refused(*args)
    assert refused.selected_backend == "luna" and not (shared / dispatch.FASTEST_CACHE_FILE).exists()
    assert "kept in memory only" in caplog.text
    # a decision file that other users can write to is not trusted
    os.chmod(loose / dispatch.FASTEST_CACHE_FILE, 0o666)
    assert dispatch._read_decisions(str(loose / dispatch.FASTEST_CACHE_FILE)) == {}


# --- tracing, module semantics ------------------------------------------------------------------------------------------


class _Forward(torch.nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, x, y, w, src, dst):
        return self.conv(x, y, w, src, dst)


@pytest.mark.skipif(not hasattr(torch, "export"), reason="needs torch.export")
def test_tracing_never_times_and_uses_traceable_decisions(timer, externals):
    conv = make_conv("fastest")
    x, y, w, src, dst = graph_inputs(conv, seed=10)
    expected = make_conv("folded")(x, y, w, src, dst)
    # no decision yet: the traced program uses folded and nothing is measured or recorded
    exported = torch.export.export(_Forward(conv), (x, y, w, src, dst))
    targets = [str(n.target) for n in exported.graph.nodes if n.op == "call_function"]
    assert targets == ["te3nn.sform_a.default"] and timer.calls == [] and conv._runner._choices == {}
    assert conv.selected_backend == "folded" and torch.equal(exported.module()(x, y, w, src, dst), expected)
    # an eager decision for an external library: traced programs use the fastest traceable candidate of it
    conv(x, y, w, src, dst)
    assert conv.selected_backend == "luna" and len(timer.calls) == 3
    exported = torch.export.export(_Forward(conv), (x, y, w, src, dst))
    assert len(timer.calls) == 3 and conv.selected_backend == "folded"
    assert torch.equal(exported.module()(x, y, w, src, dst), expected)
    # torch.compile (whole graph) under the same rule, also for other sizes (the latest decision of the device)
    torch._dynamo.reset()
    try:
        compiled = torch.compile(_Forward(conv), backend="eager", fullgraph=True)
        assert torch.equal(compiled(x, y, w, src, dst), expected)
        other = graph_inputs(conv, num_edges=40, seed=11)
        assert relerr(compiled(*other), make_conv("folded")(*other)) <= 1e-12
    finally:
        torch._dynamo.reset()
    assert len(timer.calls) == 3
    conv(x, y, w, src, dst)  # eager again: the decision is still the external library
    assert conv.selected_backend == "luna" and conv.last_impl == "luna"


def test_state_dict_and_pickle(timer, externals):
    f_in, edge, mid, ins = spingnn_soc_tps(num_features=2, lmax=1)[0]
    with default_dtype(torch.float64):
        conv = o3.TensorProductConv(f_in, edge, mid, ins, backend="fastest", edge_scale=0.5, chunk_size=4)
        codegen = o3.TensorProductConv(f_in, edge, mid, ins, backend="codegen", edge_scale=0.5)
    sd, sd_codegen = conv.state_dict(), codegen.state_dict()
    assert list(sd) == list(sd_codegen) and all(torch.equal(sd[k], sd_codegen[k]) for k in sd)
    conv.load_state_dict(sd_codegen, strict=True)
    codegen.load_state_dict(sd, strict=True)
    args = graph_inputs(conv, seed=12)
    out = conv(*args)
    assert relerr(out, codegen(*args)) <= 1e-12 and conv.selected_backend == "luna"
    assert conv._runner.selection["fields"]["chunk_size"] == 4
    dispatch.clear_fastest_decisions()
    clone = pickle.loads(pickle.dumps(conv))  # decisions are not pickled: the cache provides them
    assert clone.selected_backend is None
    assert torch.equal(clone(*args), out) and clone.selected_backend == "luna" and len(timer.calls) == 3


def test_problems_and_inputs_fastest_cannot_run():
    f_in, edge, mid, ins = spingnn_soc_tps(num_features=2, lmax=1)[0]
    with pytest.raises(NotImplementedError, match="shared_weights=False"):
        o3.TensorProductConv(f_in, edge, mid, ins, shared_weights=True, backend="fastest")
    conv = make_conv("fastest")
    x, y, w, src, dst = graph_inputs(conv)
    with pytest.raises(ValueError, match="per-edge weights"):
        conv._runner(conv.tp, x, y, None, src, dst, x.shape[0])
    half = make_conv("fastest")
    out = half(x.float(), y.float(), w.float(), src, dst)  # float32: folded only on this machine
    assert out.dtype == torch.float32 and half.selected_backend == "folded"
    assert make_conv("folded").selected_backend == "folded" and make_conv("codegen").selected_backend == "codegen"


def test_default_timer_counts_warmup_and_repeats():
    calls = []
    seconds = dispatch.default_timer(lambda: calls.append(1), torch.device("cpu"), "folded")
    assert seconds >= 0.0 and len(calls) == dispatch.FASTEST_WARMUP + dispatch.FASTEST_REPEATS
    assert dispatch._bucket(0) == 0 and [dispatch._bucket(n) for n in (1, 2, 3, 3408, 4096)] == [1, 2, 4, 4096, 4096]


def test_registry_documents_fastest():
    assert "fastest" in dispatch.list_backends() and "fastest" in dispatch.available_backends()
    expected_auto = "triton" if "triton" in dispatch.available_backends() else "folded"
    assert dispatch.AUTO_CANDIDATES == ("triton", "folded", "codegen")
    assert dispatch.resolve_backend("auto") == expected_auto
    assert dispatch.FASTEST_CANDIDATES == ("folded", "triton", "luna", "oeq")
    assert dispatch.tune_dir().endswith("tune") and "LunaEquivariance" not in sys.modules


def test_cached_decisions_are_never_rewritten_and_read_only_mode(timer, externals, tmp_path, monkeypatch):
    conv = make_conv("fastest")
    args = graph_inputs(conv, seed=13)
    conv(*args)
    path = cache_file(tmp_path)
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    for _ in range(2):  # later processes load the decision: the file is not touched
        dispatch.clear_fastest_decisions()
        make_conv("fastest")(*args)
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before and len(timer.calls) == 3
    # a decision another process stored first is kept as it is (no second write of the same key)
    record = dict(next(iter(entries(tmp_path).values())), created=0.0)
    dispatch._store_decision(next(iter(entries(tmp_path))), record)
    assert path.read_bytes() == before[0]
    # read-only: cached decisions are used, a new key is measured and kept in memory, nothing is written
    monkeypatch.setenv(dispatch.FASTEST_CACHE_ENV, "read")
    dispatch.clear_fastest_decisions()
    reader = make_conv("fastest")
    reader(*args)
    assert reader.selected_backend == "luna" and len(timer.calls) == 3
    reader(*graph_inputs(conv, num_edges=40, seed=14))  # another bucket: measured, not stored
    assert len(timer.calls) == 6 and path.read_bytes() == before[0]
    monkeypatch.setenv(dispatch.TUNE_DIR_ENV, str(tmp_path / "missing"))
    dispatch.clear_fastest_decisions()
    make_conv("fastest")(*args)
    assert not (tmp_path / "missing").exists() and len(timer.calls) == 9


def test_readable_tune_directory_is_not_chmodded(timer, tmp_path, monkeypatch):
    shared = tmp_path / "readable"
    shared.mkdir()
    os.chmod(shared, 0o755)  # others may read, not write: the Triton caches' policy leaves it alone
    monkeypatch.setenv(dispatch.TUNE_DIR_ENV, str(shared))
    conv = make_conv("fastest")
    conv(*graph_inputs(conv))
    assert stat.S_IMODE(shared.stat().st_mode) == 0o755 and (shared / dispatch.FASTEST_CACHE_FILE).exists()


def test_concurrent_writers_lose_no_decision(tmp_path):
    import subprocess
    import textwrap

    program = textwrap.dedent(
        """
        import sys, time
        from te3nn.kernels import dispatch
        for i in range(int(sys.argv[2])):
            fields = {"schema": "x", "writer": sys.argv[1], "i": i, "candidates": ["folded"]}
            record = {"backend": "folded", "ranking": ["folded"], "traceable": "folded", "fields": fields}
            record["created"] = time.time()
            dispatch._store_decision(dispatch._digest(fields), record)
        """
    )
    env = dict(os.environ, TE3NN_TUNE_DIR=str(tmp_path / "tune"), OMP_NUM_THREADS="1")
    writers = [
        subprocess.Popen([sys.executable, "-c", program, str(n), "25"], env=env, stderr=subprocess.PIPE) for n in range(3)
    ]
    for writer in writers:
        assert writer.wait(timeout=600) == 0, writer.stderr.read().decode()[-2000:]
    assert len(entries(tmp_path)) == 75


def test_hostile_decision_files_mean_no_cache(timer, tmp_path, caplog):
    directory = tmp_path / "tune"
    directory.mkdir(mode=0o700)
    cache_file(tmp_path).write_text("[" * 200000 + "]" * 200000)  # nesting beyond the JSON decoder's recursion
    os.chmod(cache_file(tmp_path), 0o600)
    conv = make_conv("fastest")
    conv(*graph_inputs(conv))
    assert conv.selected_backend == "folded" and "ignoring the decision cache" in caplog.text


def test_choices_follow_the_triton_variant(monkeypatch):
    """A changed Triton variant (set_config, set_merge, a new autotuner selection) invalidates in-process decisions."""
    variants = {"value": "v1"}
    decided = []
    original = dispatch.FastestRunner._decide

    def decide(self, *args, **kwargs):
        decided.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(dispatch.FastestRunner, "_candidates", lambda self, device, dtype: (["folded", "triton"], {}))
    monkeypatch.setattr(dispatch.FastestRunner, "_triton_variant", lambda self, *args: variants["value"])
    monkeypatch.setattr(dispatch.FastestRunner, "_decide", decide)
    monkeypatch.setenv(dispatch.FASTEST_CACHE_ENV, "0")
    if "triton" not in dispatch.available_backends():
        pytest.skip("needs triton (the triton candidate runs folded on the CPU and is rejected)")
    conv = make_conv("fastest")
    args = graph_inputs(conv)
    conv(*args)
    conv(*args)
    assert len(decided) == 1 and conv._runner.selection["fields"]["triton_variant"] == "v1"
    variants["value"] = "v2"
    conv(*args)
    assert len(decided) == 2 and conv._runner.selection["fields"]["triton_variant"] == "v2"
    assert "it ran" in conv._runner.selection["rejected"]["triton"] and conv.selected_backend == "folded"
