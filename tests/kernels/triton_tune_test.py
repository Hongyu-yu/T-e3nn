"""Architecture profiles, per-architecture default tiles and the on-device autotuner of the Triton backend (v2 P3a).

In-process tests need neither a GPU nor triton (profiles, tile tables, variants, the tuning cache and the tuner's
selection logic are host-side Python; the tuner is driven with an injected runner, timer and compile inspector). The
interpreter tests run in a subprocess with ``TRITON_INTERPRET=1`` set before triton is imported
(``python triton_tune_test.py --interpret <check>``): there the tuner validates real kernel outputs of every candidate
tile against the default tiles, rejects a deliberately corrupted candidate, and the tuned variant runs the operators and
their derivatives. What only a GPU can confirm (CUDA-event timing, ``n_regs`` / ``n_spills`` of compiled kernels,
the speed of the selections) is in ``triton_gpu_test.py`` territory and is not tested here.
"""
import importlib.util
import json
import os
import stat
import subprocess
import sys
import textwrap

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from te3nn.kernels.backends.triton import arch, codegen, launch, tune  # noqa: E402
from te3nn.kernels.ir import lower_tensor_product  # noqa: E402

from _problems import spingnn_tp  # noqa: E402

HAS_TRITON = importlib.util.find_spec("triton") is not None
F32, F64 = torch.float32, torch.float64


def _float64_only():
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("dtype-independent check (runs in the float64 session)")


def _body(l1, l2, l3, scale=1.0):
    from te3nn import o3

    return codegen.body_from_tensor(o3.wigner_3j(l1, l2, l3, dtype=torch.float64) * scale)


_IRS = {}


def _ir(layer=1, nf=2, lmax=1, scale=0.37):
    """A small SpinGNN convolution IR (layer 0 / 1 as in `_problems`), with a scale of its own (no shared state)."""
    key = (layer, nf, lmax, scale)
    if key not in _IRS:
        _IRS[key] = lower_tensor_product(spingnn_tp(layer, nf, lmax=lmax, dtype=torch.float64)).with_scale(scale)
    return _IRS[key]


@pytest.fixture
def tune_env(tmp_path, monkeypatch):
    """A private tuning cache directory, the default mode, and clean in-memory state."""
    monkeypatch.setenv(tune.DIR_ENV, str(tmp_path / "tune"))
    monkeypatch.delenv(tune.MODE_ENV, raising=False)
    # The synthetic CUDA profiles exercise native tuning; interpreter calls bypass it.
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    tune.reset()
    yield tmp_path / "tune"
    tune.reset()


H100 = arch.profile_for_capability((9, 0), device_name="NVIDIA H100 80GB HBM3 (test)")
A100 = arch.profile_for_capability((8, 0), device_name="NVIDIA A100-SXM4-80GB (test)")


# ---------------------------------------------------------------------------------------------------------------------
# architecture profiles


def test_profiles_from_capability():
    _float64_only()
    a100, h100 = arch.profile_for_capability((8, 0)), arch.profile_for_capability((9, 0))
    assert (a100.name, a100.family, a100.tile_class, a100.fp64_fast) == ("sm_80", "ampere", "sm_80", True)
    assert (h100.name, h100.family, h100.tile_class, h100.fp64_fast) == ("sm_90", "hopper", "sm_90", True)
    assert a100.smem_per_sm == 164 * 1024 and h100.smem_per_sm == 228 * 1024 and h100.max_threads_per_sm == 2048
    assert a100.warp_size == h100.warp_size == 32 and a100.sm_count is None and a100.max_warps_per_sm == 64
    for cap, name in (((8, 6), "sm_86"), ((10, 0), "sm_100"), ((7, 0), "sm_70")):
        profile = arch.profile_for_capability(cap)
        assert profile.name == name and profile.tile_class == "legacy" and profile.vendor == "nvidia"
    assert arch.profile_for_capability((8, 9)).tile_class == "sm_89"
    assert arch.profile_for_capability((12, 0)).tile_class == "sm_120"
    assert arch.profile_for_capability((8, 9)).max_threads_per_sm == 1536 and not arch.profile_for_capability((8, 9)).fp64_fast
    # the float64 class follows the part: H800 / H20 are sm_90 with cut-down float64 units, A800 / A30 keep it
    assert not arch.profile_for_capability((9, 0), "NVIDIA H800").fp64_fast
    assert not arch.profile_for_capability((9, 0), "NVIDIA H20").fp64_fast
    assert arch.profile_for_capability((8, 0), "NVIDIA A800 80GB PCIe").fp64_fast
    # unknown capabilities: limits of the closest known one of the same major, legacy tiles; unknown majors: generic
    sm87x = arch.profile_for_capability((8, 8))
    assert sm87x.name == "sm_88" and sm87x.tile_class == "legacy" and sm87x.smem_per_sm == 164 * 1024
    future = arch.profile_for_capability((13, 0))
    assert future.name == "sm_130" and future.family == "generic" and future.tile_class == "legacy"
    # AMD: 64-wide CDNA wavefronts (target features ignored), RDNA treated as 32-wide, legacy tiles
    mi300, mi250 = arch.profile_for_gfx("gfx942:sramecc+:xnack-"), arch.profile_for_gfx("gfx90a")
    assert (mi300.name, mi300.family, mi300.warp_size, mi300.tile_class, mi300.fp64_fast) == (
        "gfx942",
        "cdna3",
        64,
        "legacy",
        True,
    )
    assert (mi250.family, mi250.warp_size, mi250.smem_per_sm) == ("cdna2", 64, 64 * 1024)
    assert arch.profile_for_gfx("gfx1100").warp_size == 32 and arch.profile_for_gfx("gfx1100").family == "generic"
    assert arch.tile_class((8, 0)) == "sm_80" and arch.tile_class((9, 0)) == "sm_90" and arch.tile_class(None) == "legacy"
    # occupancy estimate: register file, thread and block limits
    assert h100.occupancy(128, 4) == 16 and h100.occupancy(64, 4) == 32 and h100.occupancy(32, 4) == 64
    assert arch.profile_for_capability((8, 9)).occupancy(32, 4) == 48
    assert h100.occupancy(64, 4, smem=100 * 1024) == 8


def test_profile_for_device(monkeypatch):
    _float64_only()
    assert arch.profile_for_device("cpu").name == "cpu" and arch.device_tile_class("cpu") == "legacy"
    assert arch.device_tile_class(None) == "legacy"

    class Props:
        name, major, minor = "NVIDIA H100 80GB HBM3", 9, 0
        multi_processor_count, shared_memory_per_multiprocessor, shared_memory_per_block_optin = 132, 233472, 232448
        regs_per_multiprocessor, max_threads_per_multi_processor, warp_size, L2_cache_size = 65536, 2048, 32, 50 << 20

    monkeypatch.setattr(arch, "_DEVICE_PROFILES", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: Props())
    profile = arch.profile_for_device("cuda:1")
    assert profile.tile_class == "sm_90" and profile.sm_count == 132 and profile.l2_bytes == 50 << 20
    assert profile.device_name == "NVIDIA H100 80GB HBM3" and arch.profile_for_device(torch.device("cuda", 1)) is profile
    monkeypatch.setattr(torch.version, "hip", "6.2", raising=False)
    Props.gcnArchName, Props.warp_size = "gfx942:sramecc+:xnack-", 64
    rocm = arch.profile_for_device("cuda:2")
    assert rocm.vendor == "amd" and rocm.name == "gfx942" and rocm.warp_size == 64 and rocm.tile_class == "legacy"

    def broken(index):
        raise RuntimeError("no CUDA (fake tensors while exporting)")

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_properties", broken)
    assert arch.profile_for_device("cuda:3").tile_class == "legacy"  # no properties: generic, never an error


# ---------------------------------------------------------------------------------------------------------------------
# default tiles per architecture


_UNIT_BODIES = {}


def _spingnn_units(layers=(0, 1), lmaxs=(1, 2, 3), nfs=(16, 32, 64)):
    """``(body, U)`` of every group and merged-class envelope of the SpinGNN convolutions (the bodies do not depend on
    ``nf``: built once at ``nf = 2``, combined with every ``U``)."""
    from te3nn.kernels.backends.triton import merged

    for lmax in lmaxs:
        for layer in layers:
            if (layer, lmax) not in _UNIT_BODIES:
                plan = launch.Plan(lower_tensor_product(spingnn_tp(layer, 2, lmax=lmax, dtype=torch.float64)))
                bodies = [gp.body for gp in plan.groups]
                bodies += [merged.envelope(cls) for kind in plan.classes.values() for cls in kind]
                _UNIT_BODIES[layer, lmax] = bodies
            for body in _UNIT_BODIES[layer, lmax]:
                for nf in nfs:
                    yield body, nf


def test_legacy_tiles_unchanged():
    """Without an architecture (and on every device without a table of its own) use the P2 defaults."""
    _float64_only()
    big, mid, small = _body(3, 3, 3), _body(2, 2, 2), _body(1, 1, 0)
    assert launch.default_tiles("a", F32, big, 64) == (8, 64, 4) and launch.default_tiles("b", F32, big, 16) == (32, 16, 4)
    assert launch.default_tiles("a", F64, big, 64) == (4, 64, 4) and launch.default_tiles("b", F64, mid, 64) == (8, 64, 4)
    assert launch.default_tiles("cd", F32, big, 32) == (16, 32, 4) and launch.default_tiles("cd", F64, big, 64) == (4, 64, 4)
    assert launch.default_tiles("a", F64, small, 1) == (32, 1, 1)
    others = ["legacy", (8, 6), (10, 0), "gfx942", "cpu"]
    for body, mul in set(_spingnn_units(lmaxs=(3,), nfs=(16, 64))):
        for op in codegen.OPS:
            for dtype in (F32, F64):
                legacy = launch.default_tiles(op, dtype, body, mul)
                assert all(launch.default_tiles(op, dtype, body, mul, arch=a) == legacy for a in others)


def test_arch_tiles_are_valid_and_resolved_from_the_device(monkeypatch):
    """sm_80 / sm_90 tables: powers of two, BU = next_pow2(U) for CD and at most it for A / B, CD tiles of at most 1024
    elements, at least one element per thread; launches resolve them from the device (`_unit_tiles`), the variant
    hashes every table."""
    _float64_only()
    for tile_class in ("sm_80", "sm_90"):
        for body, mul in set(_spingnn_units()):
            for op in codegen.OPS:
                for dtype in (F32, F64):
                    be, bu, warps = launch.default_tiles(op, dtype, body, mul, arch=tile_class)
                    assert all(launch._is_pow2(v) for v in (be, bu, warps))
                    full = launch._next_pow2(mul)
                    assert (bu == full) if op == "cd" else (bu <= full)
                    assert op != "cd" or be * bu <= 1024
                    assert be * bu >= 32 * warps or warps == 1
    body = _body(3, 3, 3)
    config = launch.TritonConfig()
    monkeypatch.setattr(arch, "device_tile_class", lambda device: "sm_90" if str(device).startswith("cuda") else "legacy")
    assert launch._unit_tiles("a", F64, body, 64, config, torch.device("cuda", 0)) == launch.default_tiles(
        "a", F64, body, 64, arch="sm_90"
    )
    assert launch._unit_tiles("a", F64, body, 64, config, None) == launch.default_tiles("a", F64, body, 64)
    forced = launch.TritonConfig(arch="sm_80")  # a forced table wins over the device's
    assert launch._unit_tiles("b", F32, body, 16, forced, torch.device("cuda", 0)) == launch.default_tiles(
        "b", F32, body, 16, arch="sm_80"
    )
    ir = _ir(scale=0.123)
    plan = launch.get_plan(ir)
    base = launch._make_variant(plan, config)
    policy = dict(launch._ARCH_POLICIES)
    policy["sm_90"] = policy["sm_90"]._replace(max_block_edges=8)
    monkeypatch.setattr(launch, "_ARCH_POLICIES", policy)
    assert launch._make_variant(plan, config) != base  # a changed table changes every variant (compile caches)


def test_tiles_with_tuned_overrides_and_config_validation():
    _float64_only()
    big, small = _body(3, 3, 3), _body(1, 1, 1)
    unit = launch.unit_key("a", F64, big, 64)
    assert unit == launch.unit_key("a", F64, _body(3, 3, 3, scale=0.25), 64)  # the pattern, not the constants
    assert unit != launch.unit_key("a", F32, big, 64) != launch.unit_key("b", F64, big, 64)
    cd_unit = launch.unit_key("cd", F64, big, 64)
    config = launch.TritonConfig(tuned=tuple(sorted([(unit, 16, 32, 2), (cd_unit, 16, 16, 8)])))
    assert launch.tiles("a", F64, big, 64, config) == (16, 32, 2)
    assert launch.tiles("cd", F64, big, 64, config) == (16, 16, 8)
    assert launch.tiles("a", F64, small, 64, config) == launch.default_tiles("a", F64, small, 64)  # other units
    assert launch.tiles("a", F32, big, 64, config) == launch.default_tiles("a", F32, big, 64)  # other dtype
    assert launch.tiles("a", F64, big, 64, config._replace(num_warps=4)) == (16, 32, 4)  # set fields win
    spec = launch._spec(config)
    assert spec.startswith("be=auto,bu=auto,warps=auto,tune=") and launch.parse_variant(spec + ";merge=off;0123") == config
    forced = launch.TritonConfig(block_edges=8, arch="sm_90")
    assert launch.parse_variant(launch._spec(forced) + ";x") == forced and launch._spec(forced).endswith(",arch=sm_90")
    staged = launch.TritonConfig(arch="sm_89", num_stages=4, node_group_budget=12)
    assert launch.parse_variant(launch._spec(staged) + ";x") == staged
    assert launch.parse_variant("be=4,bu=auto,warps=8,future=1;0123456789abcdef") == launch.TritonConfig(4, None, 8)
    assert launch.variant_fields("be=4,bu=auto,warps=8,arch=sm_80;m;d") == dict(be="4", bu="auto", warps="8", arch="sm_80")
    for bad in (
        launch.TritonConfig(arch="sm_86"),
        launch.TritonConfig(num_stages=5),
        launch.TritonConfig(num_stages=True),
        launch.TritonConfig(node_group_budget=10),
        launch.TritonConfig(tuned=((unit, 3, 16, 4),)),
        launch.TritonConfig(tuned=(("a.d.xyz.4", 16, 16, 4),)),
        launch.TritonConfig(tuned=((unit, 16, 16, 4), (unit, 8, 16, 4))),
        launch.TritonConfig(tuned=[(unit, 16, 16, 4)]),
    ):
        with pytest.raises(ValueError):
            launch.set_config(bad, problem="some-key")
    for bad in ("be=auto,bu=auto,warps=auto,arch=sm_75;x", "be=auto,bu=auto,warps=auto,tune=a.d.0.4.3x1x1;x"):
        with pytest.raises(ValueError):
            launch.parse_variant(bad)
    assert launch.get_config("some-key") == launch.TritonConfig()


# ---------------------------------------------------------------------------------------------------------------------
# variants with a device context


def test_default_behaviour_without_cache_is_unchanged(tune_env, monkeypatch):
    """Without a cached selection (or in mode 0) the variant of a device context is the base variant, the one the
    operators got before (same format; its digest also covers the per-architecture tables)."""
    _float64_only()
    ir = _ir(scale=0.211)
    base = launch.variant(ir)
    assert base.startswith("be=auto,bu=auto,warps=auto;") and launch.variant(ir.key, device=None) == base
    for mode in ("", "cache", "0", "1", "bogus"):
        monkeypatch.setenv(tune.MODE_ENV, mode)
        tune.reset()
        assert launch.variant(ir.key, "cpu", F64, 3408, 128) == base  # CPU / interpreter: never tuned at run time
    monkeypatch.setattr(arch, "profile_for_device", lambda device: H100)
    monkeypatch.setenv(tune.MODE_ENV, "cache")
    tune.reset()
    hopper_base = launch.variant(ir, "cuda:0")
    assert hopper_base != base and launch.parse_variant(hopper_base) == launch.parse_variant(base)
    assert launch.variant(ir.key, "cuda:0", F32, 3408, 128) == hopper_base  # no cache file
    assert not os.path.exists(str(tune_env)) or not os.listdir(str(tune_env))  # nothing written in cache mode


def _store_selection(ir, profile, dtype, num_edges, num_nodes, selection):
    plan = launch.get_plan(ir)
    entry = {"selected": selection, "default": {}, "edges": num_edges, "nodes": num_nodes, "ir": ir.key}
    key = tune._entry_key(tune.structure_key(plan), tune._dtype_name(dtype), tune.bucket(num_edges, num_nodes))
    return tune._store(profile, {key: entry})


def _units(ir, op, dtype):
    plan = launch.get_plan(ir)
    return [launch.unit_key(op, dtype, body, mul) for body, mul in tune.launch_units(plan, op, launch.variant(ir))]


def test_cached_selection_enters_the_variant(tune_env, monkeypatch):
    _float64_only()
    ir = _ir(scale=0.223)
    monkeypatch.setattr(arch, "profile_for_device", lambda device: H100)
    base = launch.variant(ir, "cuda:0")
    unit = _units(ir, "a", F64)[0]
    path = _store_selection(ir, H100, F64, 3408, 128, {unit: (16, 2, 1)})
    assert path and stat.S_IMODE(os.stat(str(tune_env)).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(path).st_mode) & 0o077 == 0
    tuned = launch.variant(ir.key, "cuda:0", F64, 3408, 128)
    config = launch.parse_variant(tuned)
    assert tuned != base and config.tuned == ((unit, 16, 2, 1),) and config.block_edges is None
    assert launch.variant(ir.key, "cuda:0", F64, 3000, 120) == tuned  # same bucket (e12n7)
    assert launch.variant(ir.key, "cuda:0", F64, 5000, 128) == base  # another bucket: not tuned
    assert launch.variant(ir.key, "cuda:0", F32, 3408, 128) == base  # another dtype
    report = tune.describe(ir, tuned, F64, "cuda:0")
    rows = {u: (tile, flag) for u, tile, flag in report["units"]["a"]}
    assert report["tuned"] and rows[unit] == ((16, 2, 1), True) and report["arch"] == "sm_90"
    monkeypatch.setenv(tune.MODE_ENV, "0")
    assert launch.variant(ir.key, "cuda:0", F64, 3408, 128) == base  # mode 0 ignores the cache
    monkeypatch.setenv(tune.MODE_ENV, "cache")
    launch.set_config(launch.TritonConfig(block_edges=8), problem=ir)  # the user's own configuration wins
    try:
        assert launch.parse_variant(launch.variant(ir.key, "cuda:0", F64, 3408, 128)).tuned is None
    finally:
        launch.set_config(None, problem=ir)
    # a selection equal to the defaults adds nothing; units the plan does not have are ignored
    default = launch.tiles("a", F64, *tune.launch_units(launch.get_plan(ir), "a", base)[0], arch="sm_90")
    _store_selection(ir, H100, F64, 3408, 128, {unit: default, "a.d.000000000000.2": (8, 2, 1)})
    assert launch.variant(ir.key, "cuda:0", F64, 3408, 128) == base


def test_variant_under_torch_compile(tune_env, monkeypatch):
    """The context variant is a constant of compiled graphs (no graph break with fullgraph=True); symbolic sizes are
    never inspected (the largest cached bucket is used while tracing); set_config makes compiled callables retrace."""
    _float64_only()
    ir = _ir(scale=0.227)
    monkeypatch.setattr(arch, "profile_for_device", lambda device: H100)
    unit = _units(ir, "b", F64)[0]
    _store_selection(ir, H100, F64, 100, 128, {unit: (8, 2, 1)})
    _store_selection(ir, H100, F64, 3408, 128, {unit: (64, 2, 2)})
    resolved = []
    original = tune._resolve_variant

    def spy(*args):
        resolved.append((args[6], original(*args)))  # (tracing, variant)
        return resolved[-1][1]

    monkeypatch.setattr(tune, "_resolve_variant", spy)

    def f(x):
        return x * len(launch.variant(ir.key, x.device, x.dtype, x.shape[0], 128))

    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm.code)
        return gm.forward

    torch._dynamo.reset()
    try:
        compiled = torch.compile(f, backend=backend, fullgraph=True, dynamic=True)
        x = torch.randn(7, dtype=F64)
        compiled(x)
        tracing, traced = resolved[-1]
        assert tracing and launch.parse_variant(traced).tuned == ((unit, 64, 2, 2),)  # the largest E bucket (e12)
        f(torch.randn(100, dtype=F64))  # eager: the call's own bucket (e7n7)
        assert not resolved[-1][0] and launch.parse_variant(resolved[-1][1]).tuned == ((unit, 8, 2, 1),)
        compiled(torch.randn(9, dtype=F64))
        assert len(graphs) == 1
        launch.set_config(launch.TritonConfig(num_warps=2), problem=ir)
        try:
            compiled(x)
            assert len(graphs) == 2
        finally:
            launch.set_config(None, problem=ir)
    finally:
        torch._dynamo.reset()


# ---------------------------------------------------------------------------------------------------------------------
# candidates, buckets, structure


def test_candidates_and_static_pruning():
    _float64_only()
    for op, dtype, body, mul in (
        ("a", F32, _body(3, 3, 3), 64),
        ("b", F64, _body(2, 2, 2), 16),
        ("cd", F64, _body(3, 3, 3), 32),
    ):
        for profile in (H100, A100, arch.profile_for_gfx("gfx942")):
            default = launch.default_tiles(op, dtype, body, mul, arch=profile)
            found = tune.candidates(op, dtype, body, mul, profile, avg_degree=26.6)
            assert found[0] == default and len(found) == len(set(found)) and len(found) <= tune.DEFAULT_LIMIT
            assert found == tune.candidates(op, dtype, body, mul, profile, avg_degree=26.6)  # deterministic
            full = launch._next_pow2(mul)
            budget = launch._budget("edge" if op == "cd" else "node", dtype, body, launch._policy(profile.tile_class))
            for be, bu, warps in found[1:]:
                assert all(launch._is_pow2(v) for v in (be, bu, warps)) and warps in tune.WARPS
                assert min(full, 8) <= bu <= full
                threads = profile.warp_size * warps
                assert threads <= be * bu <= 2 * budget * threads
                assert op == "cd" and be * bu <= 1024 or op != "cd" and be <= 64  # BE <= 2 x the mean degree
            distances = [sum(abs(a.bit_length() - b.bit_length()) for a, b in zip(t, default)) for t in found[1:]]
            assert distances == sorted(distances)  # nearest first
    assert len(tune.candidates("a", F32, _body(1, 1, 1), 64, H100, limit=5)) == 5
    assert tune.candidates("a", F64, _body(1, 1, 0), 1, H100)[0] == (32, 1, 1)


def test_bucket_and_structure_key():
    _float64_only()
    assert tune.bucket(3408, 128) == "e12n7" and tune.bucket(4096, 128) == "e12n7" and tune.bucket(4097, 129) == "e13n8"
    assert tune.bucket(1, 1) == "e0n0" and tune.bucket(-1, 128) is None and tune.bucket(None, 1) is None
    a, b = _ir(scale=0.31), _ir(scale=0.53)
    assert a.key != b.key and tune.structure_key(a) == tune.structure_key(b)  # constants do not matter
    assert tune.structure_key(_ir(nf=3, scale=0.31)) != tune.structure_key(a)
    assert tune.structure_key(_ir(layer=0, scale=0.31)) != tune.structure_key(a)


# ---------------------------------------------------------------------------------------------------------------------
# the persistent cache


def test_cache_roundtrip_invalidation_export_import(tune_env, tmp_path, monkeypatch, caplog):
    _float64_only()
    ir = _ir(scale=0.241)
    unit = _units(ir, "a", F32)[0]
    _store_selection(ir, H100, F32, 3408, 128, {unit: (16, 2, 1)})
    _store_selection(ir, A100, F32, 3408, 128, {unit: (32, 2, 1)})
    assert tune.lookup(ir, "cuda", F32, 3408, 128, profile=H100) == {unit: (16, 2, 1)}
    assert tune.lookup(ir, "cuda", F32, 3408, 128, profile=A100) == {unit: (32, 2, 1)}  # one file per environment
    assert tune.lookup(ir, "cuda", F64, 3408, 128, profile=H100) is None
    assert tune.lookup(ir, "cuda", F32, None, None, profile=H100) == {unit: (16, 2, 1)}  # unknown sizes
    files = sorted(os.listdir(str(tune_env)))
    assert len([n for n in files if n.endswith(".json")]) == 2
    # any version in the environment changes: another file, the old selection is not used
    monkeypatch.setattr(codegen, "CODEGEN_VERSION", codegen.CODEGEN_VERSION + "-next")
    assert tune.lookup(ir, "cuda", F32, 3408, 128, profile=H100) is None
    monkeypatch.undo()
    monkeypatch.setenv(tune.DIR_ENV, str(tune_env))
    monkeypatch.setattr(torch, "__version__", "9.9.9")
    assert tune.lookup(ir, "cuda", F32, 3408, 128, profile=H100) is None
    monkeypatch.undo()
    monkeypatch.setenv(tune.DIR_ENV, str(tune_env))
    tune.reset()
    assert tune.lookup(ir, "cuda", F32, 3408, 128, profile=H100) == {unit: (16, 2, 1)}
    # export (this device / all) and import into an empty cache; malformed entries are dropped, files never trusted
    bundle = str(tmp_path / "bundle.json")
    assert tune.export_cache(bundle, profile=H100) == 1 and tune.export_cache(bundle, all_environments=True) == 2
    with open(bundle) as f:
        data = json.load(f)
    data["files"][0]["entries"]["junk|float32|e1n1"] = {"selected": {unit: [3, 2, 1]}}
    data["files"][0]["entries"]["junk2|float32|e1n1"] = {"selected": {"../../etc": [16, 2, 1]}}
    with open(bundle, "w") as f:
        json.dump(data, f)
    monkeypatch.setenv(tune.DIR_ENV, str(tmp_path / "other"))
    tune.reset()
    assert tune.lookup(ir, "cuda", F32, 3408, 128, profile=H100) is None
    assert tune.import_cache(bundle) == 2
    assert tune.lookup(ir, "cuda", F32, 3408, 128, profile=H100) == {unit: (16, 2, 1)}
    assert tune.lookup(ir, "cuda", F32, 3408, 128, profile=A100) == {unit: (32, 2, 1)}
    # a corrupted cache file is ignored with a warning, then rewritten by the next store
    path = tune.cache_path(H100)
    with open(path, "w") as f:
        f.write("{not json")
    tune.reset()
    with caplog.at_level("WARNING"):
        assert tune.lookup(ir, "cuda", F32, 3408, 128, profile=H100) is None
    assert any("tuning cache" in r.getMessage() for r in caplog.records)
    _store_selection(ir, H100, F32, 3408, 128, {unit: (8, 2, 1)})
    assert tune.lookup(ir, "cuda", F32, 3408, 128, profile=H100) == {unit: (8, 2, 1)}


def test_unusable_cache_directory(tmp_path, monkeypatch, caplog):
    _float64_only()
    if not hasattr(os, "getuid"):
        pytest.skip("POSIX permissions")
    target = tmp_path / "shared"
    target.mkdir()
    os.chmod(str(target), 0o777)
    link = tmp_path / "link"
    os.symlink(str(target), str(link))
    monkeypatch.setenv(tune.DIR_ENV, str(link))
    tune.reset()
    ir = _ir(scale=0.243)
    with caplog.at_level("WARNING"):
        assert _store_selection(ir, H100, F32, 10, 4, {}) is None  # a symlink to a world-writable directory
    assert any("not usable" in r.getMessage() for r in caplog.records) and not os.listdir(str(target))
    tune.reset()


def test_modes(monkeypatch):
    _float64_only()
    for value, expected in (("", "cache"), ("cache", "cache"), ("1", "1"), ("on", "1"), ("0", "0"), ("off", "0")):
        monkeypatch.setenv(tune.MODE_ENV, value)
        assert tune.mode() == expected
    monkeypatch.setenv(tune.MODE_ENV, "sometimes")
    assert tune.mode() == "cache"
    monkeypatch.delenv(tune.MODE_ENV)
    assert tune.mode() == "cache"
    monkeypatch.delenv(tune.DIR_ENV, raising=False)
    assert tune.tune_dir() == os.path.join(os.path.expanduser("~"), ".cache", "te3nn", "tune")


def _tree(path):
    """``{relative path: (mtime_ns, size, mode, inode)}`` of a directory tree (and the directory itself)."""
    found = {}
    for root, dirs, files in os.walk(str(path)):
        for name in [""] + dirs + files:
            full = os.path.join(root, name)
            st = os.lstat(full)
            found[os.path.relpath(full, str(path))] = (st.st_mtime_ns, st.st_size, st.st_mode, st.st_ino)
    return found


def test_cache_and_mode_0_are_read_only(tune_env, tmp_path, monkeypatch):
    """Modes ``cache`` and ``0`` (and every query) never create or change a file of the tuning directory: hits, misses
    (other dtype, other bucket, unknown sizes), lookups, `resolved_configs` / `describe`, mode ``1`` queries; a
    missing directory is not created. Only `tune_problem` (mode 1 at first use, the CLI) and imports write."""
    _float64_only()
    ir = _ir(scale=0.255)
    monkeypatch.setattr(arch, "profile_for_device", lambda device: H100)
    unit = _units(ir, "a", F64)[0]
    _store_selection(ir, H100, F64, 3408, 128, {unit: (16, 2, 1)})  # an existing cache (as mode 1 / the CLI leave it)

    def forbidden(*args, **kwargs):
        raise AssertionError("tuned during a read-only call")

    monkeypatch.setattr(tune, "tune_problem", forbidden)
    before = _tree(tune_env)
    for mode in ("cache", "0", "", "1"):
        monkeypatch.setenv(tune.MODE_ENV, mode)
        tune.reset()
        if mode != "1":
            for dtype, edges in ((F64, 3408), (F32, 3408), (F64, 99999), (F64, None)):
                launch.variant(ir.key, "cuda:0", dtype, edges, 128)
        tune.lookup(ir, "cuda:0", F64, 3408, 128)
        info = launch.resolved_configs(ir, F64, "cuda:0", 3999, 128)
        tune.describe(ir, dtype=F64, device="cuda:0")
        if mode != "0":
            assert info["ops"]["a"] and any(r["source"] == "tuned" for r in info["ops"]["a"].values())
    assert _tree(tune_env) == before
    missing = tmp_path / "missing"
    monkeypatch.setenv(tune.DIR_ENV, str(missing))
    monkeypatch.setenv(tune.MODE_ENV, "cache")
    tune.reset()
    assert launch.variant(ir.key, "cuda:0", F64, 3408, 128) == launch.variant(ir, "cuda:0")
    launch.resolved_configs(ir, F64, "cuda:0", 3408, 128)
    assert not missing.exists()


def test_mode_1_tuning_failure_falls_back_once(tune_env, monkeypatch, caplog):
    """A failing tuning (CUDA OOM, a compile error) never aborts the caller: one warning, the architecture defaults,
    and no retry for that (problem, device, dtype, bucket) in this process."""
    _float64_only()
    ir = _ir(scale=0.259)
    monkeypatch.setattr(arch, "profile_for_device", lambda device: H100)
    base = launch.variant(ir, "cuda:0")
    calls = []

    def failing(*args, **kwargs):
        calls.append(args)
        raise RuntimeError("CUDA out of memory (test)")

    monkeypatch.setattr(tune, "tune_problem", failing)
    monkeypatch.setenv(tune.MODE_ENV, "1")
    with caplog.at_level("WARNING"):
        for _ in range(3):
            assert launch.variant(ir.key, "cuda:0", F64, 3408, 128) == base
        tune.EPOCH["n"] += 1  # even with the memo invalidated: not retried
        assert launch.variant(ir.key, "cuda:0", F64, 3408, 128) == base
    assert len(calls) == 1
    assert sum("failed" in r.getMessage() for r in caplog.records) == 1
    assert launch.variant(ir.key, "cuda:0", F64, 99999, 128) == base and len(calls) == 2  # another bucket: tried


def test_structure_key_covers_the_merge_policy(tune_env, monkeypatch):
    """Tiles tuned for merged launches are not applied to per-group launches (and vice versa)."""
    from te3nn.kernels.backends.triton import merged

    _float64_only()
    ir = _ir(scale=0.263)
    monkeypatch.setattr(arch, "profile_for_device", lambda device: H100)
    merged_key = tune.structure_key(ir)
    unit = _units(ir, "a", F64)[0]
    _store_selection(ir, H100, F64, 3408, 128, {unit: (16, 2, 1)})
    assert launch.parse_variant(launch.variant(ir.key, "cuda:0", F64, 3408, 128)).tuned
    merged.set_merge(merged.MergePolicy(enabled=False), problem=ir)
    try:
        assert tune.structure_key(ir) != merged_key
        assert launch.parse_variant(launch.variant(ir.key, "cuda:0", F64, 3408, 128)).tuned is None
        assert launch.resolved_configs(ir, F64, "cuda:0", 3408, 128)["variant"] == launch.variant(ir, "cuda:0")
    finally:
        merged.set_merge(None, problem=ir)
    assert tune.structure_key(ir) == merged_key


def test_hostile_cache_file(tune_env, monkeypatch, caplog):
    """A damaged or hostile cache file (deep nesting, wrong types) is "no usable entry", with a warning."""
    _float64_only()
    ir = _ir(scale=0.265)
    monkeypatch.setattr(arch, "profile_for_device", lambda device: H100)
    base = launch.variant(ir, "cuda:0")
    os.makedirs(str(tune_env), mode=0o700, exist_ok=True)
    path = tune.cache_path(H100)
    for text in ("[" * 200000 + "]" * 200000, '{"format": "%s", "env": 3, "entries": []}' % tune.FORMAT, "null"):
        with open(path, "w") as f:
            f.write(text)
        tune.reset()
        with caplog.at_level("WARNING"):
            assert tune.lookup(ir, "cuda:0", F64, 3408, 128) is None
            assert launch.variant(ir.key, "cuda:0", F64, 3408, 128) == base
    assert any("tuning cache" in r.getMessage() for r in caplog.records)


def test_resolved_configs(tune_env, monkeypatch):
    _float64_only()
    ir = _ir(scale=0.257)
    info = launch.resolved_configs(ir, F32)
    assert info["variant"] == launch.variant(ir) and info["arch"] == "legacy" and info["supported"]
    plan = launch.get_plan(ir)
    for op in tune.OPS:
        rows = info["ops"][op]
        assert len(rows) == len(tune.launch_units(plan, op, info["variant"]))
        assert all(r["source"] == "arch-default" for r in rows.values())
        assert all(label.startswith(("class:", "group:")) for label in rows)
    monkeypatch.setattr(arch, "profile_for_device", lambda device: H100)
    unit = _units(ir, "b", F32)[0]
    _store_selection(ir, H100, F32, 3408, 128, {unit: (8, 2, 1)})
    tuned = launch.resolved_configs(ir, F32, "cuda:0", 3408, 128)
    assert tuned["arch"] == "sm_90" and tuned["variant"] == launch.variant(ir.key, "cuda:0", F32, 3408, 128)
    rows = [r for r in tuned["ops"]["b"].values() if r["unit"] == unit]
    assert rows and rows[0]["source"] == "tuned" and (rows[0]["be"], rows[0]["bu"], rows[0]["warps"]) == (8, 2, 1)
    launch.set_config(launch.TritonConfig(block_edges=4), problem=ir)
    try:
        user = launch.resolved_configs(ir, F32, "cuda:0", 3408, 128)
        assert all(r["source"] == "user" and r["be"] == 4 for rows in user["ops"].values() for r in rows.values())
    finally:
        launch.set_config(None, problem=ir)
    json.dumps(tuned)  # JSON-ready


def test_mode_1_tunes_at_first_eager_use_only(tune_env, monkeypatch):
    """Mode 1 tunes once per (problem, device, dtype, bucket) at the first eager use and stores the selection; never
    while tracing, never in the other modes, never on CPU devices."""
    _float64_only()
    ir = _ir(scale=0.251)
    monkeypatch.setattr(arch, "profile_for_device", lambda device: H100)
    base = launch.variant(ir, "cuda:0")
    unit = _units(ir, "cd", F64)[0]
    calls = []

    def fake_tune(plan, device, dtype, num_edges, num_nodes, profile=None, **kwargs):
        calls.append((plan.key, str(device), dtype, num_edges, num_nodes))
        selection = {unit: (16, 2, 1)}
        _store_selection(ir, H100, dtype, num_edges, num_nodes, selection)
        return tune.TuneResult(plan.key, "", str(device), "", "", num_edges, num_nodes, selection, {}, {}, [], "", None)

    monkeypatch.setattr(tune, "tune_problem", fake_tune)
    for mode in ("cache", "0"):
        monkeypatch.setenv(tune.MODE_ENV, mode)
        assert launch.variant(ir.key, "cuda:0", F64, 3408, 128) == base and not calls
    monkeypatch.setenv(tune.MODE_ENV, "1")
    assert tune.tuned_variant(ir.key, base, "cuda:0", "torch.float64", -1, -1, True, tune.EPOCH["n"]) == base
    assert launch.variant(ir.key, "cpu", F64, 3408, 128) == base and not calls  # tracing / CPU: nothing tuned
    tuned = launch.variant(ir.key, "cuda:0", F64, 3408, 128)
    assert len(calls) == 1 and calls[0][1:] == ("cuda:0", F64, 3408, 128)
    assert launch.parse_variant(tuned).tuned == ((unit, 16, 2, 1),)
    assert launch.variant(ir.key, "cuda:0", F64, 3000, 128) == tuned and len(calls) == 1  # cached from now on
    monkeypatch.setenv(tune.MODE_ENV, "cache")
    tune.reset()
    assert launch.variant(ir.key, "cuda:0", F64, 3408, 128) == tuned and len(calls) == 1  # read back from the file


# ---------------------------------------------------------------------------------------------------------------------
# the tuner, with injected runner / timer / inspector (no kernels run)


class _Fake:
    """Injected runner, timer and compile inspector for `tune.tune_problem`.

    Outputs are fixed random tensors per operator; the candidate tile ``corrupt`` of a unit gets perturbed outputs, the
    tiles in ``spills`` report register spills, and the time of a variant is 1 minus the gains of its tuned tiles."""

    def __init__(self, ir, dtype, gains, corrupt=(), spills=(), noise=0.0, error=1e-6):
        plan = launch.get_plan(ir)
        gen = torch.Generator().manual_seed(1)
        self.outputs = {
            "a": (torch.randn(8, ir.dim_out, generator=gen, dtype=F64).to(dtype),),
            "b": (torch.randn(8, ir.dim_in1, generator=gen, dtype=F64).to(dtype),),
            "cd": (
                torch.randn(40, ir.dim_in2, generator=gen, dtype=F64).to(dtype),
                torch.randn(40, ir.weight_numel, generator=gen, dtype=F64).to(dtype),
            ),
        }
        self.plan, self.gains, self.corrupt, self.spills, self.noise = plan, gains, set(corrupt), set(spills), noise
        self.error = error
        self.last = None
        self.runs = 0

    def _tuned(self, variant):
        config = launch.parse_variant(variant)
        return {} if not config.tuned else {u: (be, bu, w) for u, be, bu, w in config.tuned}

    def runner(self, real_run):
        def run(op, variant):
            self.runs += 1
            self.last = variant
            tuned = self._tuned(variant)
            out = self.outputs[op]
            if any((u, t) in self.corrupt for u, t in tuned.items()):
                return tuple(o * (1 + self.error) for o in out)
            if tuned and self.noise:
                return tuple(o * (1 + self.noise) for o in out)
            return out

        return run

    def timer(self, fn, trial):
        fn()
        return 1.0 - sum(self.gains.get((u, t), 0.0) for u, t in self._tuned(self.last).items())

    def inspect(self, plan, op, dtype, variant, index, device):
        tuned = self._tuned(variant)
        return tune.CompileInfo(96, 4 if any((u, t) in self.spills for u, t in tuned.items()) else 0, 0)


def test_tuner_selection_validation_and_pruning(tune_env, monkeypatch):
    _float64_only()
    ir = _ir(layer=1, nf=16, scale=0.261)
    plan = launch.get_plan(ir)
    base = launch.variant(ir)
    E, N = 128, 8
    monkeypatch.setattr(arch, "profile_for_device", lambda device: H100)  # the CPU device plays an H100

    def first_unit(op, dtype, limit):
        # The injected failures must address the tiles the real operator will benchmark on this device.
        body, mul = tune.launch_units(plan, op, base, dtype=dtype, device=torch.device("cpu"))[0]
        row = next(iter(tune.resolved_configs(plan, dtype, device="cpu", variant=base)["ops"][op].values()))
        default = (row["be"], row["bu"], row["warps"])
        return row["unit"], tune.candidates(op, dtype, body, mul, H100, default=default, avg_degree=E / N, limit=limit)

    units = {op: first_unit(op, F64, 6) for op in tune.OPS}
    (ua, ca), (ub, cb), (ucd, ccd) = units["a"], units["b"], units["cd"]
    gains = {
        (ua, ca[1]): 0.10,  # the fastest valid tile of A's first unit
        (ua, ca[2]): 0.30,  # faster still, but its outputs are wrong
        (ua, ca[3]): 0.50,  # faster still, but it spills
        (ub, cb[1]): 0.01,  # 1 %: below the 2 % margin, the default stays
        (ucd, ccd[1]): 0.05,  # a tie: the earlier candidate wins
        (ucd, ccd[2]): 0.05,
    }
    fake = _Fake(ir, F64, gains, corrupt=[(ua, ca[2])], spills=[(ua, ca[3])], noise=1e-15)
    kwargs = dict(timer=fake.timer, inspect=fake.inspect, runner=fake.runner, profile=H100, limit=6)
    result = tune.tune_problem(ir, "cpu", F64, E, N, **kwargs)
    status = {(t.unit, t.tile): t.status for t in result.trials if t.status != "selected"}
    assert status[ua, ca[2]] == "rejected: mismatch" and status[ua, ca[3]] == "rejected: spills"
    assert status[ua, ca[1]] == "ok" and status[ua, ca[0]] == "default"
    assert {(t.unit, t.tile) for t in result.rejected} == {(ua, ca[2]), (ua, ca[3])}
    assert result.selected[ua] == ca[1] and result.selected[ub] == cb[0] and result.selected[ucd] == ccd[1]
    assert set(result.selected) == set(result.defaults) and all(result.defaults[u] == c[0] for u, c in units.values())
    assert result.times["a"][1] < result.times["a"][0] and result.bucket == "e7n3"
    config = launch.parse_variant(result.variant)
    assert dict((u, (be, bu, w)) for u, be, bu, w in config.tuned) == {ua: ca[1], ucd: ccd[1]}
    # deterministic: the same measurements select the same tiles
    again = tune.tune_problem(ir, "cpu", F64, E, N, store=False, **kwargs)
    assert again.selected == result.selected and again.variant == result.variant and again.path is None
    # stored: the cached selection is what the runners' variants use
    assert result.path and os.path.exists(result.path)
    assert launch.variant(ir.key, "cuda:0", F64, E, N) == result.variant
    with open(result.path) as f:
        entry = next(iter(json.load(f)["entries"].values()))
    assert entry["ir"] == ir.key and [ua, list(ca[2]), "rejected: mismatch"] in entry["rejected"]
    # float32: the repository tolerance (outputs scaled to unit max-norm) accepts rounding and 1e-6, rejects 1e-4
    ua, ca = first_unit("a", F32, 4)
    fake32 = _Fake(ir, F32, {(ua, ca[1]): 0.1}, corrupt=[(ua, ca[2])], noise=1e-6, error=1e-4)
    result32 = tune.tune_problem(
        ir,
        "cpu",
        F32,
        E,
        N,
        ops=("a",),
        timer=fake32.timer,
        inspect=fake32.inspect,
        runner=fake32.runner,
        profile=H100,
        limit=4,
        store=False,
    )
    status32 = {(t.unit, t.tile): t.status for t in result32.trials}
    assert status32[ua, ca[1]] in ("ok", "selected") and result32.selected[ua] == ca[1]
    assert status32[ua, ca[2]] == "rejected: mismatch"
    launch.set_config(launch.TritonConfig(block_edges=8), problem=ir)
    try:
        with pytest.raises(ValueError, match="block sizes of its own"):
            tune.tune_problem(ir, "cpu", F64, E, N, **kwargs)
    finally:
        launch.set_config(None, problem=ir)


def test_validate():
    _float64_only()
    ref = (torch.randn(5, 7, dtype=F64) * 50, None)
    assert tune.validate((ref[0] * (1 + 1e-14), None), ref, F64)[0]
    assert not tune.validate((ref[0] * (1 + 1e-11), None), ref, F64)[0]
    assert not tune.validate((ref[0][:4], None), ref, F64)[0] and not tune.validate((ref[0], ref[0]), ref, F64)[0]
    bad = ref[0].clone()
    bad[0, 0] = float("nan")
    assert not tune.validate((bad, None), ref, F64)[0]
    r32 = (ref[0].float(),)
    assert tune.validate((r32[0] + r32[0].abs().max() * 2e-6,), r32, F32)[0]  # within atol (scaled by max |r|)
    assert not tune.validate((r32[0] + r32[0].abs().max() * 2e-5,), r32, F32)[0]
    assert not tune.validate((r32[0].double(),), r32, F32)[0]  # dtype mismatch


def test_cli_cache_commands(tune_env, tmp_path, monkeypatch, capsys):
    _float64_only()
    ir = _ir(scale=0.271)
    unit = _units(ir, "a", F32)[0]
    devices = []
    monkeypatch.setattr(arch, "profile_for_device", lambda device: devices.append(str(device)) or H100)
    _store_selection(ir, H100, F32, 3408, 128, {unit: (16, 2, 1)})
    assert tune.main(["show"]) == 0 and "units" in capsys.readouterr().out
    assert tune.main(["path"]) == 0 and capsys.readouterr().out.strip() == tune.cache_path(H100)
    bundle = str(tmp_path / "b.json")
    assert tune.main(["export", bundle]) == 0 and "exported 1 entries" in capsys.readouterr().out
    # path and export name the device whose cache they use (cpu: the interpreter's), as tune does
    del devices[:]
    assert tune.main(["path", "--device", "cpu"]) == 0 and capsys.readouterr().out.strip() == tune.cache_path(H100)
    assert tune.main(["export", bundle, "--device", "cpu"]) == 0 and "exported 1 entries" in capsys.readouterr().out
    assert devices == ["cpu", "cpu"]
    monkeypatch.setenv(tune.DIR_ENV, str(tmp_path / "imported"))
    tune.reset()
    assert tune.main(["import", bundle]) == 0 and "imported 1 entries" in capsys.readouterr().out
    assert tune.lookup(ir, "cuda", F32, 3408, 128, profile=H100) == {unit: (16, 2, 1)}
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    assert tune.main(["tune", "--device", "cpu"]) == 2  # CPU only with the interpreter
    assert tune.main([]) == 2


def test_spingnn_problem_matches_the_test_builder():
    _float64_only()
    for layer, nf, lmax in ((1, 2, 1), (2, 3, 2)):
        ours = tune.spingnn_problem(layer, nf, lmax)
        reference = lower_tensor_product(spingnn_tp(layer - 1, nf, lmax=lmax, dtype=torch.float64))
        assert ours.key == reference.key


# ---------------------------------------------------------------------------------------------------------------------
# interpreter checks (subprocess)


def _interpret_tuning():
    """Real kernels in the interpreter: every candidate's outputs are validated against the default tiles (float64 and
    float32); a corrupted candidate is rejected; the selection runs the operators and their derivatives, matching the
    folded backend; with the cache the runners' variant carries the selection."""
    from te3nn.kernels import Graph
    from te3nn.kernels import ops as p1
    from te3nn.kernels.backends.triton import ops as tops

    from _problems import relerr

    tune.reset()
    arch.profile_for_device = lambda device: H100  # the CPU device plays an H100 (its tile table and cache file)
    report = {}
    for layer, dtype, ops in ((1, F64, tune.OPS), (0, F32, ("a", "cd"))):  # merged classes / per-group launches
        ir = _ir(layer=layer, nf=8, lmax=1, scale=0.29 + layer)
        p1.register_problem(ir)
        plan = launch.get_plan(ir)
        base = launch.variant(ir)
        E, N = 24, 4
        corrupted = {}

        def runner(real_run):
            def run(op, variant):
                out = real_run(op, variant)
                config = launch.parse_variant(variant)
                if config.tuned and any(t[0] in corrupted and tuple(t[1:]) == corrupted[t[0]] for t in config.tuned):
                    return tuple(None if o is None else o * (1 + 1e-3) for o in out)
                return out

            return run

        for op in ops:  # the second candidate of every op's first unit is corrupted
            body, mul = tune.launch_units(plan, op, base)[0]
            corrupted[launch.unit_key(op, dtype, body, mul)] = tune.candidates(op, dtype, body, mul, H100, None, E / N, 3)[1]

        def timer(fn, trial):  # a deterministic preference: larger BE first
            return 1.0 / (1 + trial.tile[0]) if trial.status == "ok" else 1.0

        result = tune.tune_problem(
            ir, "cpu", dtype, E, N, ops=ops, timer=timer, inspect=lambda *a: None, runner=runner, profile=H100, limit=3
        )
        oks = [t for t in result.trials if t.status == "ok"]
        rejected = [(t.unit, t.tile) for t in result.rejected]
        assert sorted(rejected) == sorted(corrupted.items()), (rejected, corrupted)
        assert oks and all(t.error is not None and t.error <= 1.0 for t in oks)
        assert any(result.selected[u] != result.defaults[u] for u in result.selected)
        # the stored selection becomes the runners' variant; it runs A, B, CD and the derivatives like folded
        tune.reset()
        variant = launch.variant(ir.key, "cpu", dtype, E, N)
        assert variant == result.variant and launch.parse_variant(variant).tuned
        gen = torch.Generator().manual_seed(3)
        src, dst = torch.randint(0, N, (E,), generator=gen), torch.randint(0, N, (E,), generator=gen)
        graph = Graph(src, dst, N)
        tensors = (src, dst, graph.dst_perm, graph.dst_rowptr, graph.src_perm, graph.src_rowptr)
        x = torch.randn(N, ir.dim_in1, generator=gen, dtype=F64).to(dtype).requires_grad_(True)
        y = torch.randn(E, ir.dim_in2, generator=gen, dtype=F64).to(dtype).requires_grad_(True)
        w = torch.randn(E, ir.weight_numel, generator=gen, dtype=F64).to(dtype).requires_grad_(True)
        errors = []
        for v in (variant, base):  # forward, first and (float64) second derivatives
            out = tops.sform_a(x, y, w, *tensors, N, ir.problem, v)
            grads = torch.autograd.grad(torch.tanh(out).sum(), (x, y, w), create_graph=dtype == F64)
            second = torch.autograd.grad(sum(g.square().sum() for g in grads), (x, y, w)) if dtype == F64 else ()
            errors.append([out.detach()] + [g.detach() for g in grads] + list(second))
        folded = p1.sform_a(x, y, w, src, dst, N, ir.problem, 0)
        tol = 1e-12 if dtype == F64 else 2e-5
        assert relerr(errors[0][0], folded) <= tol
        worst = max(relerr(a, b) for a, b in zip(errors[0], errors[1]))
        assert worst <= tol, worst
        report[str(dtype)] = dict(trials=len(result.trials), rejected=len(rejected), tuned_vs_default=worst)
    return report


def _interpret_arch_tiles():
    """The sm_80 / sm_90 default tiles (forced with TritonConfig.arch) give the legacy results to rounding (float64
    <= 1e-12; bitwise where the tiles are the same), on a problem whose tables differ (U = 64)."""
    from te3nn.kernels import Graph
    from te3nn.kernels.backends.triton import ops as tops

    from _problems import relerr

    ir = lower_tensor_product(spingnn_tp(1, 64, lmax=1, dtype=torch.float64)).with_scale(0.33)
    from te3nn.kernels import ops as p1

    p1.register_problem(ir)
    E, N = 9, 3
    gen = torch.Generator().manual_seed(5)
    src, dst = torch.randint(0, N, (E,), generator=gen), torch.randint(0, N, (E,), generator=gen)
    graph = Graph(src, dst, N)
    tensors = (src, dst, graph.dst_perm, graph.dst_rowptr, graph.src_perm, graph.src_rowptr)
    x = torch.randn(N, ir.dim_in1, generator=gen, dtype=F64)
    y = torch.randn(E, ir.dim_in2, generator=gen, dtype=F64)
    w = torch.randn(E, ir.weight_numel, generator=gen, dtype=F64)
    g = torch.randn(N, ir.dim_out, generator=gen, dtype=F64)
    results, report = {}, {}
    for tile_class in ("legacy", "sm_80", "sm_90"):
        launch.set_config(None if tile_class == "legacy" else launch.TritonConfig(arch=tile_class), problem=ir)
        try:
            v = launch.variant(ir)
            results[tile_class] = (
                tops.sform_a(x, y, w, *tensors, N, ir.problem, v),
                tops.sform_b(g, y, w, *tensors, N, ir.problem, v),
            ) + tuple(tops.sform_cd(g, x, y, w, *tensors, N, ir.problem, v))
        finally:
            launch.set_config(None, problem=ir)
    for tile_class in ("sm_80", "sm_90"):
        worst = max(relerr(a, b) for a, b in zip(results[tile_class], results["legacy"]))
        assert worst <= 1e-12, (tile_class, worst)
        report[tile_class] = worst
    return report


INTERPRET_CHECKS = {"tuning": _interpret_tuning, "arch_tiles": _interpret_arch_tiles}


@pytest.mark.skipif(not HAS_TRITON, reason="triton is not installed")
@pytest.mark.parametrize("name", sorted(INTERPRET_CHECKS))
def test_interpreter(name, tmp_path):
    _float64_only()
    env = dict(
        os.environ,
        TRITON_INTERPRET="1",
        TE3NN_CACHE_DIR=str(tmp_path / "cache"),
        TE3NN_TUNE_DIR=str(tmp_path / "tune"),
        OMP_NUM_THREADS="1",
    )
    env.pop(tune.MODE_ENV, None)
    command = [sys.executable, os.path.abspath(__file__), "--interpret", name]
    proc = subprocess.run(command, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    log = proc.stdout.decode("utf-8", "replace")
    assert proc.returncode == 0, log[-4000:]
    assert "INTERPRET-OK" in log, log[-4000:]


@pytest.mark.skipif(not HAS_TRITON, reason="triton is not installed")
def test_cli_tune_in_the_interpreter(tmp_path):
    """``python -m te3nn.kernels.backends.triton.tune tune`` end to end on a tiny SpinGNN problem in the interpreter
    (wall-clock timer): it prints the table and writes the cache."""
    _float64_only()
    env = dict(
        os.environ,
        TRITON_INTERPRET="1",
        TE3NN_CACHE_DIR=str(tmp_path / "cache"),
        TE3NN_TUNE_DIR=str(tmp_path / "tune"),
        OMP_NUM_THREADS="1",
    )
    command = [sys.executable, "-m", "te3nn.kernels.backends.triton.tune", "tune", "--layers", "1", "--nf", "2"]
    command += ["--lmax", "1", "--edges", "10", "--nodes", "4", "--dtypes", "float64", "--ops", "a", "--device", "cpu"]
    command += ["--timer", "wall", "--reps", "1", "--warmup", "0", "--limit", "2", "--json", str(tmp_path / "r.json")]
    proc = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    log = proc.stdout.decode("utf-8", "replace")
    assert proc.returncode == 0, log[-4000:]
    assert "speedup" in log and "spingnn L1 nf=2 lmax=1" in log
    assert any(n.endswith(".json") for n in os.listdir(str(tmp_path / "tune")))
    with open(str(tmp_path / "r.json")) as f:
        assert json.load(f)[0]["bucket"] == "e4n2"


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--interpret":
        if os.environ.get("TRITON_INTERPRET") != "1":
            sys.exit(textwrap.dedent("run with TRITON_INTERPRET=1"))
        details = INTERPRET_CHECKS[sys.argv[2]]()
        print(json.dumps(details, default=str))
        print("INTERPRET-OK")
