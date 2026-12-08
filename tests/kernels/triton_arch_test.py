"""Architecture boundaries for the Hopper node and source-stationary schedules."""

import pytest
import torch

from te3nn.kernels.backends.triton import launch, static_bcd, static_bcd2, static_bcd3, static_node, static_node3
from triton_wave2_static_test import _luna_problem, _plan


@pytest.mark.parametrize("generator", (static_bcd, static_bcd3))
def test_shared_gradient_loads_only_on_hopper(generator):
    # Both paths read the same gradient component in the same edge block.
    plan = _plan(("32x0e", "1x0e", "32x0e", [(0, 0, 0, "uvu", True)] * 2))
    for arch in ("sm_89", "sm_90", "sm_120", None):
        (source,) = generator.sources(plan, torch.float64, 32, tile_class=arch)
        assert source.text.count("g0 = tl.load(grow") == (0 if arch == "sm_90" else 2)
        assert source.text.count("g0_0 = tl.load(grow") == (1 if arch == "sm_90" else 0)


@pytest.mark.parametrize("tile_class", ("sm_89", "sm_90", "sm_120"))
def test_bcd_source_cache_and_hopper_geometry(tile_class):
    pytest.importorskip("triton")  # resolving a launch imports the generated JIT function
    plan = _plan(_luna_problem(2))
    config = launch.TritonConfig(arch=tile_class)
    variant = launch._make_variant(plan, config)
    device = torch.device("cpu")
    hopper = tile_class == "sm_90"
    assert static_node.operator_tiles(plan, "a", torch.float32, config)[:3] == (1, 128, 4)
    assert len(static_bcd._bundles(plan, torch.float32, tile_class)) == (3 if hopper else 1)
    for generator, seeds in ((static_bcd, ()), (static_bcd2, (True,) * 3)):
        for dtype in (torch.float32, torch.float64):
            entries, parts, *_ = plan.resolve_bcd(dtype, variant, (True,) * 3, device, True, seeds=seeds)
            sources = generator.sources(plan, dtype, 32, tile_class)
            assert parts == sum(s.part_count for s in sources)
            assert [entry.meta["BU"] for entry in entries] == [s.bu for s in sources]
            assert len(entries) == (3 if hopper or dtype == torch.float64 else 1)
            if hopper:
                expected = [64, 64, 64] if dtype == torch.float32 else ([32, 64, 64] if not seeds else [32, 32, 64])
                assert [s.bu for s in sources] == expected
                assert all(entry.num_warps == 1 for entry in entries)
            else:
                assert sources == generator.sources(plan, dtype, 32)
    a6 = plan.resolve_a6(torch.float32, variant, (True,) * 7, True, False, device, True, 320, 1704)
    source = static_node3.source(plan, 16)
    assert (len(a6) if hopper else a6.grid_tail[0]) == source.num_packs
    entries = a6 if hopper else (a6,)
    assert source.cost == sum(
        group.mul * len(group.body.nonzeros) * len(plan.ir.groups[group.index].paths) for group in plan.groups
    )
    assert all((e.meta["BU"], e.num_warps) == ((128, 4) if hopper else (32, 1)) for e in entries)


@pytest.mark.parametrize("case", (4, 6, 7, 8))
def test_high_angular_hopper_tiles_and_o3_roles(case):
    plan = _plan(_luna_problem(case))
    for tile_class in ("sm_89", "sm_90", "sm_120"):
        config = launch.TritonConfig(arch=tile_class)
        if case in (6, 8):
            expected = ((1, 32, 1) if case == 8 else (1, 64, 2)) if tile_class == "sm_90" else (1, 128, 4)
            assert static_node.operator_tiles(plan, "a", torch.float32, config)[:3] == expected
        if case in (7, 8) and tile_class == "sm_90":
            variant = launch._make_variant(plan, config)
            assert plan.operator_node_budget("a", config, launch.merged.parse_merge(variant), torch.float32) == 24
        if case == 4:
            expected = (1, 64, 2) if tile_class == "sm_90" else (1, 128, 4)
            assert static_node.operator_tiles(plan, "a", torch.float64, config)[:3] == expected
        if case == 7:
            expected = (1, 32, 1)
            assert static_node.operator_tiles(plan, "a", torch.float32, config)[:3] == expected
        if case in (4, 6):
            sources = static_bcd3.sources(plan, torch.float32, 32, tile_class)
            if tile_class == "sm_90":
                assert any(s.role == "all" and s.x_part == 1 for s in sources)
                assert all(s.role in ("all", "x", "y") for s in sources)
            else:
                assert sources == static_bcd3.sources(plan, torch.float32)
            assert static_bcd3.tiles(plan, torch.float32) == (32, 1)


@pytest.mark.parametrize("case,ordered,bu,budget", ((2, False, 64, 8), (4, True, 64, 8), (4, False, 64, 8), (6, True, 64, 8)))
def test_hopper_a6_fp64_audited_limits(case, ordered, bu, budget):
    pytest.importorskip("triton")
    plan = _plan(_luna_problem(case))
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_90"))
    entries = plan.resolve_a6(torch.float64, variant, (True,) * 7, True, ordered, torch.device("cpu"), True, 768, 37304)
    source = static_node3.source(plan, budget)
    assert len(entries) == source.num_packs
    assert all((e.meta["BU"], e.num_warps, e.node_grid(768)) == (bu, bu // 32, (*e.grid_tail, 768)) for e in entries)
    assert sum(e.cost for e in entries) == source.cost


def test_hopper_operator_overrides_and_fp64_budget():
    plan = _plan(_luna_problem(8))
    cfg = launch.TritonConfig(arch="sm_90", block_edges=2, block_channels=32, num_warps=4)
    assert static_node.operator_tiles(plan, "a", torch.float32, cfg)[:3] == (2, 32, 4)
    key = launch.unit_key("a", torch.float32, static_node.envelope(plan, "a"), max(c.mul for c in plan.classes["a"]))
    tuned = launch.TritonConfig(arch="sm_90", tuned=((key, 2, 32, 2),))
    assert static_node.operator_tiles(plan, "a", torch.float32, tuned)[:3] == (2, 32, 2)
    for case in (2, 4):
        plan = _plan(_luna_problem(case))
        policy = launch.merged.parse_merge(launch._make_variant(plan, cfg))
        assert plan.operator_node_budget("a", cfg, policy, torch.float64) == 16
        assert plan.operator_node_budget("a", cfg, policy, torch.float64, multi=True) == 8
        default = launch.TritonConfig(arch="sm_90")
        assert static_node.operator_tiles(plan, "a", torch.float64, default)[:3] == (1, 64, 1 if case == 2 else 2)


@pytest.mark.parametrize("case", (2, 4))
def test_hopper_fp64_product_rule_warp_overrides(case):
    plan = _plan(_luna_problem(case))
    dtype = torch.float64
    channels = max(cls.mul for cls in plan.classes["a"])
    key = launch.unit_key("a", dtype, static_node.envelope(plan, "a"), channels)
    default = launch.TritonConfig(arch="sm_90")
    tuned = default._replace(tuned=((key, 1, 64, 1),))
    for config, bu, warps in (
        (default, 64, 2),
        (default._replace(num_warps=1), 64, 1),
        (tuned, 64, 1),
        (tuned._replace(num_warps=2), 64, 2),
        (tuned._replace(num_warps=4), 64, 2),
        (default._replace(tuned=(("unrelated", 1, 64, 1),)), 64, 2),
        (default._replace(block_channels=128), 128, 4),
    ):
        assert static_node.product_rule_tiles(plan, dtype, config) == (1, bu, warps, True, False)


@pytest.mark.parametrize("tile_class", ("sm_89", "sm_90", "sm_120"))
@pytest.mark.parametrize("case,legacy_tile", ((6, (1, 128, 4)), (7, (1, 32, 1)), (8, (1, 128, 4))))
def test_high_angular_tuned_and_explicit_launch_tiles(tile_class, case, legacy_tile):
    pytest.importorskip("triton")
    plan = _plan(_luna_problem(case))
    dtype = torch.float32
    key = launch.unit_key("a", dtype, static_node.envelope(plan, "a"), max(c.mul for c in plan.classes["a"]))
    cfg = launch.TritonConfig(arch=tile_class, tuned=((key, 1, 64, 1),))
    override = cfg._replace(block_edges=2, block_channels=128, num_warps=4)
    for config, selected in ((cfg, (1, 64, 1)), (override, (2, 128, 4))):
        entry = plan._static_node_entry("a", dtype, config, torch.device("cpu"), budget=24)
        expected = selected if tile_class == "sm_90" else legacy_tile
        assert (entry.meta["BE"], entry.meta["BU"], entry.num_warps) == expected


def test_hopper_grid_axes_for_mixed_width_and_large_nodes():
    pytest.importorskip("triton")
    plan = _plan(_luna_problem(7))
    config = launch.TritonConfig(arch="sm_90")
    device = torch.device("cpu")
    variant = launch._make_variant(plan, config)
    for dtype in (torch.float32, torch.float64):
        a = plan._static_node_entry("a", dtype, config, device, 24)
        a3 = plan.resolve_a3(dtype, variant, (True,) * 3, device, True, True)
        for entry in (a, a3):
            assert entry.grid_tail[0] > 1 and entry.grid_tail[1] == 1
            assert entry.node_grid(448) == (448, *entry.grid_tail)
            assert entry.for_nodes(65537).node_grid(65537) == (65537, *entry.grid_tail)

        bcd = plan.resolve_bcd(dtype, variant, (True,) * 3, device, True)[0]
        bcd2 = plan.resolve_bcd(dtype, variant, (True,) * 3, device, True, seeds=(True,) * 3)[0]
        a6 = plan.resolve_a6(dtype, variant, (True,) * 7, True, True, device, True, 448, 20386)
        bcd3 = plan.resolve_bcd3(dtype, variant, (True,) * 7, (True,) * 6, device, True)[0]
        for entries, node_major in ((bcd, dtype == torch.float64), (bcd2, dtype == torch.float64), (a6, False), (bcd3, False)):
            for entry in entries:
                assert entry.meta["NODE_MAJOR"] is node_major
                expected = (448, *entry.grid_tail) if node_major else (*entry.grid_tail, 448)
                assert entry.node_grid(448) == expected
                large = entry.for_nodes(65537)
                assert large.node_grid(65537) == (65537, *entry.grid_tail)
                assert large.meta["NODE_MAJOR"]


@pytest.mark.parametrize("case,expected", ((1, 64), (2, 32), (4, 32)))
def test_hopper_bcd3_six_path_vector_tile(case, expected):
    plan = _plan(_luna_problem(case))
    width, paths = next((w, ps) for w, ps in static_bcd._bundles(plan, tile_class="sm_90") if ps[0].body.dim1 == 3)
    assert len(paths) == 6
    assert static_bcd.hopper_tile(plan, torch.float32, "bcd3", width, paths) == expected


@pytest.mark.parametrize("case,bundles", ((2, 3), (4, 4)))
def test_hopper_bcd_stream_count(monkeypatch, case, bundles):
    pytest.importorskip("triton")
    plan = _plan(_luna_problem(case))
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_90"))
    dtype = torch.get_default_dtype()
    expected = 2 if dtype == torch.float64 and case == 2 else bundles
    observed = []

    def fork_join(device, submitters, tensors, *, stream_groups):
        assert len(submitters) == bundles
        assert sorted(i for group in stream_groups for i in group) == list(range(bundles))
        observed.append(len(stream_groups))
        return True

    monkeypatch.delenv("TE3NN_TRITON_BACKWARD_STREAMS", raising=False)
    monkeypatch.setattr(plan, "bind_static_bcd", lambda entries, *args: entries)
    monkeypatch.setattr(launch._eager_launch, "fork_join", fork_join)
    ir = plan.ir
    inputs = [torch.zeros(1, width, dtype=dtype) for width in (ir.dim_out, ir.dim_in1, ir.dim_in2, ir.weight_numel)]
    edge = torch.tensor([0])
    launch.run_bcd(
        *inputs,
        edge,
        edge,
        edge,
        torch.tensor([0, 1]),
        1,
        ir.problem,
        (True, False, False),
        variant=variant,
        plan=plan,
        interpret=True,
    )
    assert observed == [expected]


@pytest.mark.parametrize("capability", [(8, 9), (12, 0), (9, 0)])
def test_tuning_filename_keeps_nonhopper_policy(tmp_path, capability):
    from te3nn.kernels.backends.triton import arch, tune

    profile = arch.profile_for_capability(capability)
    env = tune.env_info(profile)
    legacy = "d847fadcead87509"  # fe66c4bc tile-policy digest; other environment fields remain machine-specific.
    legacy_path = tmp_path / f"triton-tiles-{tune._env_hash(dict(env, tiles=legacy))}.json"
    path = tune.cache_path(profile, str(tmp_path))
    if capability == (9, 0):
        assert env["tiles"] == launch._policy_digest("sm_90") != legacy
        assert path != str(legacy_path)
    else:
        assert env["tiles"] == legacy
        assert path == str(legacy_path)


@pytest.mark.parametrize(
    "case,dtype,expected_packs,expected_tiles",
    (
        (2, torch.float32, 5, 1),
        (4, torch.float32, 7, 4),
        (6, torch.float32, 10, 2),
        (8, torch.float32, 20, 3),
        (2, torch.float64, 9, 2),
        (4, torch.float64, 13, 4),
    ),
)
@pytest.mark.parametrize("ordered", (False, True))
def test_hopper_a3_split_packs_and_large_grid_fallback(case, dtype, expected_packs, expected_tiles, ordered):
    pytest.importorskip("triton")
    plan = _plan(_luna_problem(case))
    config = launch.TritonConfig(arch="sm_90")
    variant = launch._make_variant(plan, config)
    device = torch.device("cpu")
    seeds = (True, True, True)
    budget = plan.operator_node_budget("a", config, launch.merged.parse_merge(variant), dtype, multi=True, device=device)
    _, bu, warps, scalar, _ = static_node.product_rule_tiles(plan, dtype, config, device)
    terms = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    sources = plan.operator_node_sources(
        "a", budget, scalar_edge=scalar, dtype=dtype, terms=terms, factored=True, swizzled=True, split=True
    )
    assert isinstance(sources, tuple) and len(sources) == expected_packs
    assert len({s.key for s in sources}) == expected_packs
    assert len({s.name for s in sources}) == expected_packs
    assert all("@triton.jit(noinline=True" not in s.text for s in sources)
    assert all("tl.program_id(0 if NODE_MAJOR else 1)" in s.text for s in sources)
    unsplit = plan.operator_node_sources("a", budget, scalar_edge=scalar, dtype=dtype, terms=terms, factored=True, split=False)
    assert isinstance(unsplit, tuple) and len(unsplit) == 1 and isinstance(unsplit[0], static_node.Source)

    entries = plan.resolve_a3(dtype, variant, seeds, device, ordered, True)
    assert isinstance(entries, tuple) and len(entries) == expected_packs
    assert len({e.kernel for e in entries}) == expected_packs
    total_cost = sum(group.mul * len(group.body.nonzeros) * len(plan.ir.groups[group.index].paths) for group in plan.groups)
    assert sum(e.cost for e in entries) == total_cost
    for i, entry in enumerate(entries):
        assert entry.swizzled is True
        assert entry.meta["NODE_MAJOR"] is False
        assert entry.meta["ORDERED"] is ordered
        assert entry.meta["BU"] == bu and entry.num_warps == warps
        assert entry.grid_tail == (expected_tiles,)
        assert entry.node_grid(768) == (expected_tiles, 768)
        assert entry.unit.endswith(f":p{i}")
        large = entry.for_nodes(65537)
        assert large.swizzled is False
        assert large.meta["NODE_MAJOR"] is True
        assert large.eager is None
        assert large.node_grid(65537) == (65537, expected_tiles)


def test_hopper_a3_split_scope_boundaries_and_single_pack_fallback():
    pytest.importorskip("triton")
    device = torch.device("cpu")
    seeds = (True, True, True)
    # Non-Hopper architectures keep singleton non-swizzled A3.
    for tile_class in ("sm_89", "sm_120"):
        for case, dtype in ((2, torch.float32), (6, torch.float32), (4, torch.float64)):
            plan = _plan(_luna_problem(case))
            variant = launch._make_variant(plan, launch.TritonConfig(arch=tile_class))
            entry = plan.resolve_a3(dtype, variant, seeds, device, False, True)
            assert isinstance(entry, launch._Launch)
            assert entry.swizzled is False
            assert "NODE_MAJOR" not in entry.meta
    # High-angular FP64 (C6/C8, angular >= 9) stays singleton unsplit on sm_90.
    for case in (6, 8):
        plan = _plan(_luna_problem(case))
        variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_90"))
        entry = plan.resolve_a3(torch.float64, variant, seeds, device, True, True)
        assert isinstance(entry, launch._Launch)
        assert entry.swizzled is False
        assert "NODE_MAJOR" not in entry.meta
        assert entry.meta["ORDERED"] is True
    # Single-pack uniform problem on sm_90 falls back cleanly to unswizzled singleton with ORDERED preserved.
    tiny = _plan(("32x0e", "1x0e", "32x0e", [(0, 0, 0, "uvu", True)]))
    variant = launch._make_variant(tiny, launch.TritonConfig(arch="sm_90"))
    entry = tiny.resolve_a3(torch.float32, variant, seeds, device, True, True)
    assert isinstance(entry, launch._Launch)
    assert entry.swizzled is False
    assert "NODE_MAJOR" not in entry.meta
    assert entry.meta["ORDERED"] is True
    tiny_sources = static_node.operator_sources(
        tiny, "a", 16, scalar_edge=True, dtype=torch.float32, terms=((1, 0, 0),), factored=True, swizzled=True, split=True
    )
    assert isinstance(tiny_sources, tuple) and len(tiny_sources) == 1
    assert "NODE_MAJOR" not in tiny_sources[0].text
    # Direct mixed-width multi-pack operator_sources(..., split=True, swizzled=True) forwards swizzled=True.
    mixed = _plan(_luna_problem(7))
    mixed_sources = static_node.operator_sources(
        mixed, "a", 24, scalar_edge=True, dtype=torch.float32, terms=((1, 0, 0),), factored=True, swizzled=True, split=True
    )
    assert isinstance(mixed_sources, tuple) and len(mixed_sources) == 1
    assert "NODE_MAJOR" in mixed_sources[0].text
    assert "tl.program_id(0 if NODE_MAJOR else 2)" in mixed_sources[0].text


@pytest.mark.parametrize(
    "needs,expected_calls",
    (
        ((True, False, False, False), 10),
        ((False, True, True, True), 5),
        ((True, True, True, True), 15),
    ),
    ids=("hgo_only", "bcd2_only", "full"),
)
def test_hopper_bind_o2_lpt_schedule_partial_masks(monkeypatch, needs, expected_calls):
    pytest.importorskip("triton")
    plan = _plan(_luna_problem(6))
    variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_90"))
    device = torch.device("cpu")
    seeds = (True, True, True)

    class FakeEager:
        def bind_operands(self, grid, scalars, dev, indices):
            return (grid, scalars, indices)

    fake = FakeEager()
    real_a3 = plan.resolve_a3(torch.float32, variant, seeds, device, False, True)
    real_bcd, real_parts, real_costs = plan.resolve_bcd(torch.float32, variant, (True, True, True), device, True, seeds=seeds)
    monkeypatch.setattr(plan, "resolve_a3", lambda *args, **kwargs: tuple(e._replace(eager=fake) for e in real_a3))
    monkeypatch.setattr(
        plan,
        "resolve_bcd",
        lambda *args, **kwargs: (tuple(e._replace(eager=fake) for e in real_bcd), real_parts, real_costs),
    )

    calls, schedule, parts = launch._bind_o2(plan, torch.float32, variant, seeds, needs, device, False, True, 768, 37304)
    assert len(calls) == expected_calls
    assert parts == (real_parts if any(needs[1:]) else 0)
    assert "stream_groups" in schedule
    groups = schedule["stream_groups"]
    assert len(groups) == 4
    assert sorted(idx for group in groups for idx in group) == list(range(expected_calls))


def test_hopper_split_ma_resolution_bind_and_tune_stats(monkeypatch):
    import types

    from te3nn.kernels.backends.triton import eager as eager_mod
    from te3nn.kernels.backends.triton import tune

    pytest.importorskip("triton")
    device = torch.device("cpu")

    # 1. sm_90 C6 FP32 (10 split packs, BU=64, warps=2, grid_tail=(2,)) and
    #    C8 FP32 (20 split packs, BU=32, warps=1, grid_tail=(3,)).
    for case, expected_packs, expected_bu, expected_warps, expected_tiles in (
        (6, 10, 64, 2, 2),
        (8, 20, 32, 1, 3),
    ):
        plan = _plan(_luna_problem(case))
        variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_90"))
        total_cost = sum(
            group.mul * len(group.body.nonzeros) * len(plan.ir.groups[group.index].paths) for group in plan.groups
        )
        for ordered in (False, True):
            zero_fill, entries = plan.resolve("a", torch.float32, variant, device=device, ordered=ordered, interpret=True)
            assert zero_fill is False
            assert isinstance(entries, tuple) and len(entries) == expected_packs
            assert len({e.kernel for e in entries}) == expected_packs
            assert sum(e.cost for e in entries) == total_cost
            for i, entry in enumerate(entries):
                kname = entry.kernel.fn.__name__
                assert kname.startswith("sform_ma_") and kname.endswith(f"_p{i}")
                assert entry.swizzled is True
                assert entry.meta["NODE_MAJOR"] is False
                assert entry.meta["ORDERED"] is ordered
                assert entry.meta["BU"] == expected_bu
                assert entry.num_warps == expected_warps
                assert entry.grid_tail == (expected_tiles,)
                assert entry.node_grid(768) == (expected_tiles, 768)
                assert entry.unit.endswith(f":p{i}")

    # Scope boundaries: C2/C4 FP32, C6/C8 FP64, C7 mixed-width, and sm_89/sm_120 remain 1-entry unsplit.
    for case in (2, 4, 7):
        plan = _plan(_luna_problem(case))
        variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_90"))
        _, entries = plan.resolve("a", torch.float32, variant, device=device, ordered=False, interpret=True)
        assert len(entries) == 1 and entries[0].swizzled is False and "NODE_MAJOR" not in entries[0].meta
    for case in (6, 8):
        plan = _plan(_luna_problem(case))
        variant = launch._make_variant(plan, launch.TritonConfig(arch="sm_90"))
        _, entries = plan.resolve("a", torch.float64, variant, device=device, ordered=False, interpret=True)
        assert len(entries) == 1 and entries[0].swizzled is False and "NODE_MAJOR" not in entries[0].meta
        for tile_class in ("sm_89", "sm_120"):
            other_variant = launch._make_variant(plan, launch.TritonConfig(arch=tile_class))
            _, other_entries = plan.resolve("a", torch.float32, other_variant, device=device, ordered=False, interpret=True)
            assert len(other_entries) == 1 and other_entries[0].swizzled is False and "NODE_MAJOR" not in other_entries[0].meta

    # 2 & 3. for_nodes(70000) fallback + bind_static_a 4-stream LPT vs serial override.
    c6_plan = _plan(_luna_problem(6))
    c6_variant = launch._make_variant(c6_plan, launch.TritonConfig(arch="sm_90"))
    _, c6_entries = c6_plan.resolve("a", torch.float32, c6_variant, device=device, ordered=False, interpret=True)

    bound_calls = []
    serial_calls = []

    class FakeEager:
        def __init__(self, idx):
            self.idx = idx

        def bind_operands(self, grid, scalars, dev, indices):
            bound_calls.append((self.idx, grid, scalars, indices))

            def call(*tensors):
                serial_calls.append((self.idx, len(tensors)))

            return call

    eager_entries = tuple(e._replace(eager=FakeEager(i)) for i, e in enumerate(c6_entries))
    for entry in eager_entries:
        large = entry.for_nodes(70000)
        assert large.swizzled is False
        assert large.meta["NODE_MAJOR"] is True
        assert large.eager is None
        assert large.node_grid(70000) == (70000, 2)
    assert launch.bind_static_a((False, eager_entries), 70000, device) is None

    fork_events = []

    def fake_fork_join(dev, calls, tensors, *, worker_indices=None, stream_groups=None):
        fork_events.append((dev, len(calls), len(tensors), stream_groups))
        return True

    monkeypatch.setattr(eager_mod, "fork_join", fake_fork_join)
    monkeypatch.delenv("TE3NN_TRITON_BACKWARD_STREAMS", raising=False)
    submit = launch.bind_static_a((False, eager_entries), 768, device)
    assert submit is not None
    assert len(bound_calls) == 10
    assert all(indices == (0, 1, 2, 3, 4, 5, 6, 4, 0) for _, _, _, indices in bound_calls)

    dummy = (1, 2, 3, 4, 5, 6, 7)
    submit(*dummy)
    assert len(fork_events) == 1
    assert len(serial_calls) == 0
    _, n_calls, n_tensors, stream_groups = fork_events[0]
    assert n_calls == 10 and n_tensors == 7
    assert len(stream_groups) == 4
    assert sorted(idx for g in stream_groups for idx in g) == list(range(10))

    monkeypatch.setenv("TE3NN_TRITON_BACKWARD_STREAMS", "0")
    submit(*dummy)
    assert len(fork_events) == 1  # no additional fork_join calls
    assert [idx for idx, _ in serial_calls] == list(range(10))

    # 4. tune.compiled_stats aggregates all split packs & flags incomplete pack stats;
    #    tune.tune_problem explicitly rejects incomplete compile stats before timing.
    def _make_fake_compiled(entry, *, n_regs, n_spills, shared=0):
        names = list(entry.kernel.arg_names)
        constants = {(names.index(k),): v for k, v in entry.meta.items() if k in names}
        meta_ns = types.SimpleNamespace(num_warps=entry.num_warps, shared=shared)
        for k, v in entry.meta.items():
            if k not in names:
                setattr(meta_ns, k, v)
        return types.SimpleNamespace(
            metadata=meta_ns,
            src=types.SimpleNamespace(constants=constants),
            module=object(),
            n_regs=n_regs,
            n_spills=n_spills,
        )

    def _mock_entries_with_caches(spills_by_pack, drop_pack=None):
        mocked = []
        for i, entry in enumerate(c6_entries):
            if i == drop_pack:
                caches = {0: ({},)}
            else:
                compiled = _make_fake_compiled(entry, n_regs=80 + i, n_spills=spills_by_pack.get(i, 0), shared=0)
                caches = {0: ({f"k{i}": compiled},)}
            fake_kernel = types.SimpleNamespace(arg_names=list(entry.kernel.arg_names), device_caches=caches)
            mocked.append(entry._replace(kernel=fake_kernel))
        return tuple(mocked)

    # (a) p0=0 spills, p9=4 spills -> CompileInfo(n_regs=89, n_spills=4, shared=0, complete=True)
    spilling_entries = _mock_entries_with_caches({9: 4})
    monkeypatch.setattr(c6_plan, "resolve", lambda *args, **kwargs: (False, spilling_entries))
    info_spill = tune.compiled_stats(c6_plan, "a", torch.float32, c6_variant, 0, device)
    assert info_spill == tune.CompileInfo(89, 4, 0, True)

    # (b) p0=0 spills, p1 unmatched -> complete=False AND tune_problem rejects before timing!
    incomplete_entries = _mock_entries_with_caches({}, drop_pack=1)
    monkeypatch.setattr(c6_plan, "resolve", lambda *args, **kwargs: (False, incomplete_entries))
    info_inc = tune.compiled_stats(c6_plan, "a", torch.float32, c6_variant, 0, device)
    assert info_inc is not None
    assert info_inc.n_spills == 0
    assert info_inc.complete is False

    def _run_tune_with_real_compiled_stats(mocked_entries):
        monkeypatch.setattr(c6_plan, "resolve", lambda *args, **kwargs: (False, mocked_entries))
        timed_statuses = []

        def fake_timer(fn, trial):
            timed_statuses.append(trial.status)
            return 1.0

        def fake_runner(_default_run):
            ref = (torch.zeros((4, c6_plan.ir.dim_out), dtype=torch.float32),)
            return lambda op, var: ref

        res = tune.tune_problem(
            c6_plan,
            device=device,
            dtype=torch.float32,
            num_edges=8,
            num_nodes=4,
            ops=("a",),
            timer=fake_timer,
            inspect=tune.compiled_stats,
            runner=fake_runner,
            limit=3,
            store=False,
        )
        return res, timed_statuses

    res_inc, timed_inc = _run_tune_with_real_compiled_stats(incomplete_entries)
    assert any(t.status == "rejected: incomplete compile stats" for t in res_inc.trials)
    assert "ok" not in timed_inc

    # (c) All 10 packs expose empty {} device_caches -> NOT None; complete=False and rejected before timing!
    empty_cache_entries = tuple(
        entry._replace(kernel=types.SimpleNamespace(arg_names=list(entry.kernel.arg_names), device_caches={}))
        for entry in c6_entries
    )
    monkeypatch.setattr(c6_plan, "resolve", lambda *args, **kwargs: (False, empty_cache_entries))
    info_empty = tune.compiled_stats(c6_plan, "a", torch.float32, c6_variant, 0, device)
    assert info_empty == tune.CompileInfo(None, None, None, False)
    res_empty, timed_empty = _run_tune_with_real_compiled_stats(empty_cache_entries)
    assert any(t.status == "rejected: incomplete compile stats" for t in res_empty.trials)
    assert "ok" not in timed_empty

    # (d) p0 reports 4 spills and p1 has a cached future raising an exception -> spills preserved,
    #     complete=False, and tune_problem rejects with "rejected: spills" before timing!
    class FailingFuture:
        def result(self):
            raise RuntimeError("async compile failure")

    failing_entries = list(_mock_entries_with_caches({0: 4}))
    p1 = failing_entries[1]
    failing_entries[1] = p1._replace(
        kernel=types.SimpleNamespace(arg_names=list(p1.kernel.arg_names), device_caches={0: ({"bad": FailingFuture()},)})
    )
    failing_entries = tuple(failing_entries)
    monkeypatch.setattr(c6_plan, "resolve", lambda *args, **kwargs: (False, failing_entries))
    info_fail = tune.compiled_stats(c6_plan, "a", torch.float32, c6_variant, 0, device)
    assert info_fail is not None
    assert info_fail.n_spills == 4
    assert info_fail.complete is False
    res_fail, timed_fail = _run_tune_with_real_compiled_stats(failing_entries)
    rejected_spills = [t for t in res_fail.trials if t.status == "rejected: spills"]
    assert len(rejected_spills) >= 1 and all(t.n_spills == 4 for t in rejected_spills)
    assert "ok" not in timed_fail

    # (e) Malformed per-artifact counters (p0.n_spills=4 + p1.n_spills=None, n_regs=None,
    #     shared=None, bool, negative, unparseable string) preserve observed maxima, set
    #     complete=False, and NEVER reach candidate timing in tune_problem!
    def _replace_pack_compiled(base_entries, pack_idx, *, n_regs=81, n_spills=0, shared=0):
        out = list(base_entries)
        ent = c6_entries[pack_idx]
        bad_c = _make_fake_compiled(ent, n_regs=n_regs, n_spills=n_spills, shared=shared)
        out[pack_idx] = ent._replace(
            kernel=types.SimpleNamespace(arg_names=list(ent.kernel.arg_names), device_caches={0: ({f"k{pack_idx}": bad_c},)})
        )
        return tuple(out)

    # e1: p0.n_spills=4 + p1.n_spills=None -> preserves n_spills=4, complete=False, rejected: spills
    entries_spill_none = _replace_pack_compiled(_mock_entries_with_caches({0: 4}), 1, n_spills=None)
    monkeypatch.setattr(c6_plan, "resolve", lambda *args, **kwargs: (False, entries_spill_none))
    info_sn = tune.compiled_stats(c6_plan, "a", torch.float32, c6_variant, 0, device)
    assert info_sn is not None and info_sn.n_spills == 4 and info_sn.complete is False
    res_sn, timed_sn = _run_tune_with_real_compiled_stats(entries_spill_none)
    assert any(t.status == "rejected: spills" and t.n_spills == 4 for t in res_sn.trials)
    assert "ok" not in timed_sn

    # e2: n_regs=None, shared=None, bool, negative, string counters -> complete=False, rejected before timing
    for bad_kwargs in (
        {"n_regs": None},
        {"shared": None},
        {"n_spills": False},
        {"n_regs": True},
        {"n_spills": -1},
        {"n_spills": "bad"},
        {"shared": "16"},
    ):
        bad_entries = _replace_pack_compiled(_mock_entries_with_caches({}), 1, **bad_kwargs)
        monkeypatch.setattr(c6_plan, "resolve", lambda *args, **kwargs: (False, bad_entries))
        info_bad = tune.compiled_stats(c6_plan, "a", torch.float32, c6_variant, 0, device)
        assert info_bad is not None and info_bad.complete is False, f"expected complete=False for {bad_kwargs}"
        res_bad, timed_bad = _run_tune_with_real_compiled_stats(bad_entries)
        assert any(t.status == "rejected: incomplete compile stats" for t in res_bad.trials)
        assert "ok" not in timed_bad

    # e3: Absent shared attribute, AttributeError-raising metadata.shared property, missing
    #     n_regs/n_spills, and AttributeError-raising device_caches property -> complete=False, 0 timing calls.
    p1_ent = c6_entries[1]
    p1_names = list(p1_ent.kernel.arg_names)
    p1_constants = {(p1_names.index(k),): v for k, v in p1_ent.meta.items() if k in p1_names}

    def _p1_meta_opts():
        return {k: v for k, v in p1_ent.meta.items() if k not in p1_names}

    class RaisingSharedMeta:
        num_warps = p1_ent.num_warps

        def __init__(self):
            for k, v in _p1_meta_opts().items():
                setattr(self, k, v)

        @property
        def shared(self):
            raise AttributeError("broken shared getter")

    absent_shared_meta = types.SimpleNamespace(num_warps=p1_ent.num_warps, **_p1_meta_opts())
    for bad_compiled in (
        types.SimpleNamespace(
            metadata=absent_shared_meta,
            src=types.SimpleNamespace(constants=p1_constants),
            module=object(),
            n_regs=81,
            n_spills=0,
        ),
        types.SimpleNamespace(
            metadata=RaisingSharedMeta(),
            src=types.SimpleNamespace(constants=p1_constants),
            module=object(),
            n_regs=81,
            n_spills=0,
        ),
        types.SimpleNamespace(
            metadata=types.SimpleNamespace(num_warps=p1_ent.num_warps, shared=0, **_p1_meta_opts()),
            src=types.SimpleNamespace(constants=p1_constants),
            module=object(),
            n_spills=0,
        ),
        types.SimpleNamespace(
            metadata=types.SimpleNamespace(num_warps=p1_ent.num_warps, shared=0, **_p1_meta_opts()),
            src=types.SimpleNamespace(constants=p1_constants),
            module=object(),
            n_regs=81,
        ),
    ):
        entries_attr = list(_mock_entries_with_caches({}))
        entries_attr[1] = p1_ent._replace(
            kernel=types.SimpleNamespace(arg_names=p1_names, device_caches={0: ({"k1": bad_compiled},)})
        )
        entries_attr = tuple(entries_attr)
        monkeypatch.setattr(c6_plan, "resolve", lambda *args, **kwargs: (False, entries_attr))
        info_attr = tune.compiled_stats(c6_plan, "a", torch.float32, c6_variant, 0, device)
        assert info_attr is not None and info_attr.complete is False
        res_attr, timed_attr = _run_tune_with_real_compiled_stats(entries_attr)
        assert any(t.status == "rejected: incomplete compile stats" for t in res_attr.trials)
        assert "ok" not in timed_attr

    class RaisingCachesKernel:
        arg_names = p1_names

        @property
        def device_caches(self):
            raise AttributeError("broken device_caches getter")

    class RaisingValuesMap:
        def values(self):
            raise RuntimeError("broken values()")

    # Missing metadata on compiled artifact -> fails closed (unmatched / incomplete), 0 timing calls.
    no_meta_compiled = types.SimpleNamespace(
        src=types.SimpleNamespace(constants=p1_constants), module=object(), n_regs=81, n_spills=0
    )
    entries_nometa = list(_mock_entries_with_caches({0: 4}))
    entries_nometa[1] = p1_ent._replace(
        kernel=types.SimpleNamespace(arg_names=p1_names, device_caches={0: ({"k1": no_meta_compiled},)})
    )
    entries_nometa = tuple(entries_nometa)

    for bad_kernel in (
        RaisingCachesKernel(),
        types.SimpleNamespace(arg_names=p1_names, device_caches=123),
        types.SimpleNamespace(arg_names=p1_names, device_caches=RaisingValuesMap()),
    ):
        entries_rc = list(_mock_entries_with_caches({0: 4}))
        entries_rc[1] = p1_ent._replace(kernel=bad_kernel)
        entries_rc = tuple(entries_rc)
        monkeypatch.setattr(c6_plan, "resolve", lambda *args, **kwargs: (False, entries_rc))
        info_rc = tune.compiled_stats(c6_plan, "a", torch.float32, c6_variant, 0, device)
        assert info_rc is not None and info_rc.n_spills == 4 and info_rc.complete is False
        res_rc, timed_rc = _run_tune_with_real_compiled_stats(entries_rc)
        assert any(t.status == "rejected: spills" and t.n_spills == 4 for t in res_rc.trials)
        assert "ok" not in timed_rc

    monkeypatch.setattr(c6_plan, "resolve", lambda *args, **kwargs: (False, entries_nometa))
    info_nm = tune.compiled_stats(c6_plan, "a", torch.float32, c6_variant, 0, device)
    assert info_nm is not None and info_nm.n_spills == 4 and info_nm.complete is False
    res_nm, timed_nm = _run_tune_with_real_compiled_stats(entries_nometa)
    assert any(t.status == "rejected: spills" and t.n_spills == 4 for t in res_nm.trials)
    assert "ok" not in timed_nm

    # (f) Single-entry (unsplit C4) path enforces the exact same _read_int_counter + complete=False
    #     fail-closed guard against negative, bool, string, float, None, and absent/raising counters!
    c4_plan = _plan(_luna_problem(4))
    c4_variant = launch._make_variant(c4_plan, launch.TritonConfig(arch="sm_90"))
    _, (c4_entry,) = c4_plan.resolve("a", torch.float32, c4_variant, device=device, ordered=False, interpret=True)
    c4_names = list(c4_entry.kernel.arg_names)
    c4_constants = {(c4_names.index(k),): v for k, v in c4_entry.meta.items() if k in c4_names}
    c4_opts = {k: v for k, v in c4_entry.meta.items() if k not in c4_names}

    for bad_single_kwargs in (
        {"n_regs": -1, "n_spills": 0, "shared": 0},
        {"n_regs": True, "n_spills": 0, "shared": 0},
        {"n_regs": 64, "n_spills": "0", "shared": 0},
        {"n_regs": 64, "n_spills": 0.0, "shared": 0},
        {"n_regs": 64, "n_spills": None, "shared": 0},
        {"n_regs": 64, "n_spills": 0, "shared": None},
    ):
        bad_single_c = _make_fake_compiled(c4_entry, **bad_single_kwargs)
        bad_single_entry = c4_entry._replace(
            kernel=types.SimpleNamespace(arg_names=c4_names, device_caches={0: ({"k0": bad_single_c},)})
        )
        monkeypatch.setattr(c4_plan, "resolve", lambda *args, _e=bad_single_entry, **kwargs: (False, (_e,)))
        info_s = tune.compiled_stats(c4_plan, "a", torch.float32, c4_variant, 0, device)
        assert info_s is not None and info_s.complete is False, f"single-entry must fail closed for {bad_single_kwargs}"
        timed_s = []
        res_s = tune.tune_problem(
            c4_plan,
            device=device,
            dtype=torch.float32,
            num_edges=8,
            num_nodes=4,
            ops=("a",),
            timer=lambda fn, trial, _t=timed_s: (_t.append(trial.status), 1.0)[1],
            inspect=tune.compiled_stats,
            runner=lambda _r: (lambda op, var: (torch.zeros((4, c4_plan.ir.dim_out), dtype=torch.float32),)),
            limit=3,
            store=False,
        )
        assert any(t.status == "rejected: incomplete compile stats" for t in res_s.trials)
        assert "ok" not in timed_s

    # Single-entry absent shared attribute also fails closed (complete=False, 0 timing calls).
    absent_c4_c = types.SimpleNamespace(
        metadata=types.SimpleNamespace(num_warps=c4_entry.num_warps, **c4_opts),
        src=types.SimpleNamespace(constants=c4_constants),
        module=object(),
        n_regs=64,
        n_spills=0,
    )
    absent_c4_entry = c4_entry._replace(
        kernel=types.SimpleNamespace(arg_names=c4_names, device_caches={0: ({"k0": absent_c4_c},)})
    )
    monkeypatch.setattr(c4_plan, "resolve", lambda *args, **kwargs: (False, (absent_c4_entry,)))
    info_c4_abs = tune.compiled_stats(c4_plan, "a", torch.float32, c4_variant, 0, device)
    assert info_c4_abs is not None and info_c4_abs.complete is False

    # (g) Absent device_caches interface across all packs (e.g., interpreter) still returns None.
    no_cache_entries = tuple(
        entry._replace(kernel=types.SimpleNamespace(arg_names=list(entry.kernel.arg_names))) for entry in c6_entries
    )
    monkeypatch.setattr(c6_plan, "resolve", lambda *args, **kwargs: (False, no_cache_entries))
    assert tune.compiled_stats(c6_plan, "a", torch.float32, c6_variant, 0, device) is None
