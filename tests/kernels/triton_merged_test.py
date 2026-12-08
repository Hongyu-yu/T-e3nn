"""Cross-group merged launches of the Triton S-form kernels (`te3nn.kernels.backends.triton.merged`), no interpreter,
no GPU: target classes and their table sections, launch units and counts (SpinGNN layer 2: 15 -> 3 per operator),
zero-fill, the merge policy and its variant section, and the generated merged sources (parsed back with `ast`: every
group's section rebuilds its CG body exactly). The merged kernels' numerics are checked under the Triton interpreter
(``_triton_interpret_checks.py``: ``merged_vs_per_group`` and every convolution check, which run merged launches by
default) and on GPUs (``triton_gpu_test.py``). Skipped without triton.
"""
import ast
import importlib.util
import inspect
import os

import pytest
import torch

if importlib.util.find_spec("triton") is None:
    pytest.skip("triton is not installed", allow_module_level=True)

from te3nn.kernels.backends import triton as tbackend  # noqa: E402
from te3nn.kernels.backends.triton import codegen, launch, merged  # noqa: E402
from te3nn.kernels.ir import lower_tensor_product  # noqa: E402

import _triton_interpret_checks as checks  # noqa: E402  (problem builders only; importing has no side effects)
from _problems import spingnn_tp  # noqa: E402

pytestmark = pytest.mark.skipif(not tbackend.is_available(), reason="the triton backend needs torch.library.triton_op")

_TARGET = {"a": lambda p: p.i_out, "b": lambda p: p.i_in1, "c": lambda p: p.i_in2}
_PROBLEMS = {}


def _float64_only():
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("dtype-independent check (runs in the float64 session)")


def _ir(name):
    """IRs of the test problems (edge scales of their own, so that no other test shares their plans)."""
    if name not in _PROBLEMS:
        if name.startswith("spingnn"):
            _, layer, nf, lmax = name.split("-")
            tp = spingnn_tp(int(layer), int(nf), lmax=int(lmax), dtype=torch.float64)
            _PROBLEMS[name] = lower_tensor_product(tp).with_scale(0.43)
        else:
            builder = {"o3xo3": checks.o3xo3, "mixed": checks.mixed, "odd": checks.odd_channels}[name]
            _PROBLEMS[name] = builder()[0]._runner.ir.with_scale(0.43)
    return _PROBLEMS[name]


NAMES = ["spingnn-1-2-2", "spingnn-0-2-2", "spingnn-1-1-1", "o3xo3", "mixed", "odd"]


@pytest.mark.parametrize("name", NAMES)
def test_classes_partition_the_targets(name):
    """Per kind, the classes partition the groups; every target block belongs to exactly one class, together with all
    of its writers; the class sections hold the channel counts, the path ranges (target-major, in group order) and
    the target offsets."""
    _float64_only()
    ir = _ir(name)
    plan = launch.get_plan(ir)
    blocks = {"a": ir.out, "b": ir.in1, "c": ir.in2}
    for kind in merged.KINDS:
        classes = plan.classes[kind]
        assert sorted(g for cls in classes for g in cls.groups) == list(range(len(ir.groups)))
        owner = {}
        for cls in classes:
            assert list(cls.groups) == sorted(cls.groups)
            signatures = {merged.target_signature(ir, ir.groups[g], kind) for g in cls.groups}
            assert signatures == {cls.signature}
            if kind != "c":  # A and B classes have one channel count, CD classes keep one per group
                assert len(set(cls.muls)) == 1
            assert cls.muls == tuple(ir.groups[g].mul1 for g in cls.groups)
            assert cls.nonzeros == sum(len(plan.groups[g].body.nonzeros) for g in cls.groups)
            assert [s.body for s in cls.slots] == [plan.groups[g].body for g in cls.groups]
            m, nt, s = len(cls.groups), cls.num_targets, cls.offset
            assert plan.itab[s : s + m] == list(cls.muls)
            pointers = plan.itab[s + m : s + m + nt * m + 1]
            offsets = plan.itab[s + m + nt * m + 1 : s + m + nt * m + 1 + nt]
            order = plan.itab[s + m + nt * m + 1 + nt : s + m + nt * m + 1 + nt + pointers[-1]]
            assert pointers[0] == 0 and pointers == sorted(pointers)
            targets = [b for b, block in enumerate(blocks[kind]) if block.offset in offsets and block.size > 0]
            for t, offset in enumerate(offsets):
                (block,) = [b for b in targets if blocks[kind][b].offset == offset]
                assert block not in owner, f"target {block} in two classes"
                owner[block] = cls
                writers = 0
                for slot, g in enumerate(cls.groups):
                    paths = order[pointers[t * m + slot] : pointers[t * m + slot + 1]]
                    expected = [q for q in ir.groups[g].paths if _TARGET[kind](ir.paths[q]) == block]
                    if kind == "c":
                        expected.sort(key=lambda q: ir.paths[q].weight_offset)
                    assert paths == expected
                    writers += bool(paths)
                assert writers >= 1
                assert cls.shared or writers == 1
        for group in ir.groups:  # every writer of a target is in the target's class
            for q in group.paths:
                assert ir.groups.index(group) in owner[_TARGET[kind](ir.paths[q])].groups


def test_class_signatures():
    """``A`` by l3, ``B`` by l1, ``CD`` by l2 (``(l, p, t)`` bodies); ``(l, lam)`` for O(3) x O(3) bodies."""
    _float64_only()
    ir = _ir("spingnn-1-2-2")
    plan = launch.get_plan(ir)
    for kind, position in (("a", 3), ("b", 1), ("c", 2)):
        assert [cls.signature for cls in plan.classes[kind]] == [("l", 0), ("l", 1), ("l", 2)]
        for cls in plan.classes[kind]:
            assert {ir.body_keys[ir.groups[g].body][position] for g in cls.groups} == {cls.signature[1]}
    o3xo3 = launch.get_plan(_ir("o3xo3"))
    signatures = {cls.signature for cls in o3xo3.classes["a"]}
    assert signatures == {("l,lam", l, lam) for l in (0, 1) for lam in (0, 1)}, signatures


def test_spingnn_launch_counts():
    """SpinGNN layer 2 (lmax = 2): 15 launches per operator per group, 3 merged; no zero-fill (no memset launch) for
    any operator with merging, B and CD zero-fill per group. Layer 1: B merges its three groups."""
    _float64_only()
    plan = launch.get_plan(_ir("spingnn-1-2-2"))
    off = merged.MergePolicy(enabled=False)
    assert len(plan.groups) == 15
    assert merged.launch_counts(plan, off) == {"a": 15, "b": 15, "cd": 15}
    assert merged.launch_counts(plan) == {"a": 3, "b": 3, "cd": 3}
    assert [merged.zero_fill(plan, op, merged.MergePolicy()) for op in codegen.OPS] == [False, False, False]
    assert [merged.zero_fill(plan, op, off) for op in codegen.OPS] == [False, True, True]
    layer1 = launch.get_plan(_ir("spingnn-0-2-2"))
    assert merged.launch_counts(layer1) == {"a": 3, "b": 1, "cd": 3}
    assert merged.launch_counts(layer1, off) == {"a": 3, "b": 3, "cd": 3}
    lmax3 = launch.get_plan(lower_tensor_product(spingnn_tp(1, 1, lmax=3, dtype=torch.float64)).with_scale(0.43))
    assert len(lmax3.groups) == 34 and merged.launch_counts(lmax3) == {"a": 4, "b": 4, "cd": 4}
    assert max(cls.nonzeros for kind in merged.KINDS for cls in lmax3.classes[kind]) <= merged.DEFAULT_MAX_NONZEROS


def test_policy_threshold_and_units():
    """Classes of one group and classes above ``max_nonzeros`` launch per group (in group order, accumulating, with
    zero-fill when they share targets); merging off is exactly the per-group plan."""
    _float64_only()
    plan = launch.get_plan(_ir("spingnn-1-2-2"))
    sizes = [cls.nonzeros for cls in plan.classes["b"]]
    assert sizes == [9, 50, 78]
    policy = merged.MergePolicy(True, 50)
    units = merged.launch_units(plan, "b", policy)
    kinds = [(kind, unit.groups if kind == "class" else unit.index) for kind, unit in units]
    big = plan.classes["b"][2].groups
    assert kinds == [("class", plan.classes["b"][0].groups), ("class", plan.classes["b"][1].groups)] + [
        ("group", g) for g in big
    ]
    assert merged.zero_fill(plan, "b", policy)  # the per-group class shares its in1 targets
    assert not merged.zero_fill(plan, "a", policy)  # (out blocks have one writer each)
    off = merged.launch_units(plan, "cd", merged.MergePolicy(enabled=False))
    assert [unit for _, unit in off] == plan.groups
    none = merged.MergePolicy(True, 0)
    assert all(kind == "group" for kind, _ in merged.launch_units(plan, "a", none))
    layer1 = launch.get_plan(_ir("spingnn-0-2-2"))
    assert all(kind == "group" for kind, _ in merged.launch_units(layer1, "a", merged.MergePolicy()))  # one group each


def test_set_merge_and_variants():
    """The policy is part of the variant (``merge=<max_nonzeros>:<digest>`` / ``merge=off``) and is read back from it;
    `set_merge` updates the variants (per problem or default); without a merge section a variant runs per group."""
    _float64_only()
    ir = lower_tensor_product(spingnn_tp(1, 1, lmax=1, dtype=torch.float64)).with_scale(0.47)  # a problem of its own
    base = launch.variant(ir)
    config_part, merge_part, digest = base.split(";")
    assert config_part == "be=auto,bu=auto,warps=auto" and merge_part.startswith(f"merge={merged.DEFAULT_MAX_NONZEROS}:")
    assert len(digest) == 16 and launch.parse_variant(base) == launch.TritonConfig()
    assert merged.parse_merge(base) == merged.MergePolicy()
    assert merged.get_merge(ir) == merged.MergePolicy()
    try:
        merged.set_merge(merged.MergePolicy(enabled=False), problem=ir)
        off = launch.variant(ir.key)
        assert off != base and off.split(";")[1] == "merge=off" and merged.parse_merge(off) == merged.MergePolicy(False)
        assert merged.get_merge(ir.problem) == merged.MergePolicy(False)
        merged.set_merge(merged.MergePolicy(True, 7))  # the default does not apply to a problem with its own
        try:
            assert launch.variant(ir) == off
        finally:
            merged.set_merge(None)
        merged.set_merge(merged.MergePolicy(True, 7), problem=ir)
        seven = launch.variant(ir)
        assert seven.split(";")[1].startswith("merge=7:") and merged.parse_merge(seven) == merged.MergePolicy(True, 7)
    finally:
        merged.set_merge(None, problem=ir)
    assert launch.variant(ir) == base
    assert merged.parse_merge("be=auto,bu=auto,warps=auto;0123456789abcdef") == merged.MergePolicy(False)  # traced before
    for bad in ("be=auto,bu=auto,warps=auto;merge=x:1;0123", "be=auto,bu=auto,warps=auto;merge=-1;0123"):
        with pytest.raises(ValueError):
            merged.parse_merge(bad)
    with pytest.raises(TypeError):
        merged.set_merge({"enabled": True})
    for bad in (merged.MergePolicy(True, -1), merged.MergePolicy(True, 1.5), merged.MergePolicy(True, True)):
        with pytest.raises(ValueError):
            merged.set_merge(bad)
    plan = launch.get_plan(ir)
    config = launch.TritonConfig()
    assert launch._make_variant(plan, config) == base
    with pytest.MonkeyPatch.context() as m:  # the merged templates, sources and tiles enter the variant
        m.setattr(codegen, "MERGED_VERSION", codegen.MERGED_VERSION + "-test")
        assert launch._make_variant(plan, config) != base
    with pytest.MonkeyPatch.context() as m:
        m.setattr(plan, "_merged_sources", {k: v + "# edited\n" for k, v in plan._merged_sources.items()})
        assert launch._make_variant(plan, config) != base
    assert launch._make_variant(plan, config) == base
    wide = launch.get_plan(lower_tensor_product(spingnn_tp(1, 16, lmax=2, dtype=torch.float64)).with_scale(0.49))
    wide_base = launch._make_variant(wide, config)
    with pytest.MonkeyPatch.context() as m:  # other tiles of the merged kernels (U = 16: the envelope sizes them)
        m.setattr(merged, "envelope", lambda cls: cls.slots[0].body)
        assert launch._make_variant(wide, config) != wide_base


def _for_loops(function):
    """``{slot index: For node}`` of the group sections ``for jq in range(q<i>, q<i+1>)``."""
    loops = {}
    for node in ast.walk(function):
        if (
            isinstance(node, ast.For)
            and isinstance(node.iter, ast.Call)
            and (getattr(node.iter.func, "id", "") == "range" or getattr(node.iter.func, "attr", "") == "range")
        ):
            bounds = [a.id for a in node.iter.args if isinstance(a, ast.Name)]
            if len(bounds) == 2 and all(b.startswith("q") and b[1:].isdigit() for b in bounds):
                i, j = (int(b[1:]) for b in bounds)
                assert j == i + 1 and i not in loops
                loops[i] = node
    return loops


def _terms(node):
    """``c * name + c * name + ...`` -> ``[(c, name)]``."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _terms(node.left) + _terms(node.right)
    if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "fma":
        coefficient, operand, prior = node.args
        assert isinstance(coefficient, ast.Call) and getattr(coefficient.func, "attr", "") == "full"
        return _terms(prior) + [(ast.literal_eval(coefficient.args[1]), operand.id)]
    assert isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult) and isinstance(node.right, ast.Name)
    return [(ast.literal_eval(node.left), node.right.id)]


def _dense_of_section(op, loop, shape):
    """The CG body computed by one group section of a merged kernel, rebuilt from its FMA expressions."""
    body = torch.zeros(shape, dtype=torch.float64)
    for node in ast.walk(loop):
        if not (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)):
            continue
        name = node.targets[0].id
        if op in ("a", "b") and name.startswith("t") and name[1:].replace("_", "").isdigit():
            i, k = (int(s) for s in name[1:].split("_"))
            for c, operand in _terms(node.value):
                j = int(operand[1:])
                assert operand.startswith("y") and body[i, j, k] == 0
                body[i, j, k] = c
        if op == "cd" and name.startswith("m") and name[1:].isdigit():
            j = int(name[1:])
            for c, operand in _terms(node.value):
                i, k = (int(s) for s in operand[1:].split("_"))
                assert operand.startswith("p") and body[i, j, k] == 0
                body[i, j, k] = c
    return body


def _stores(function):
    return [n for n in ast.walk(function) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "store"]


@pytest.mark.parametrize("name", NAMES)
def test_merged_sources(name):
    """Every merged source parses, is deterministic, has the merged signature (no PATH_COEF / ACCUMULATE: coefficient
    modes are static, targets have one writer), no atomics and one store per output component (CD: per dy component,
    plus one dw store per group section); each group section rebuilds its body bitwise and reads per-path
    coefficients exactly when its group has no common one."""
    _float64_only()
    ir = _ir(name)
    plan = launch.get_plan(ir)
    count = 0
    for op in codegen.OPS:
        for cls in merged.merged_classes(plan, op, merged.MergePolicy(True, 10**6)):
            count += 1
            source = plan.merged_source(op, cls)
            assert source == codegen.generate_merged_source(op, [(s.body, s.path_coef) for s in cls.slots])
            assert "atomic" not in source
            (function,) = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
            assert function.name == codegen.merged_kernel_name(op, cls.slots) and function.name.startswith("sform_m" + op)
            args = [a.arg for a in function.args.args]
            assert args[-4:] == (["BE", "BU", "COMPUTE_DY", "COMPUTE_DW"] if op == "cd" else args[-4:])
            assert "PATH_COEF" not in args and "ACCUMULATE" not in args and args[-2:] != ["PATH_COEF", "ACCUMULATE"]
            loops = _for_loops(function)
            assert sorted(loops) == list(range(len(cls.slots)))
            for i, slot in enumerate(cls.slots):
                body = slot.body
                dense = _dense_of_section(op, loops[i], (body.dim1, body.dim2, body.dim3))
                assert torch.equal(dense, body.dense()), (op, i)
                reads_coef = "ctab_ptr" in ast.unparse(loops[i]) if hasattr(ast, "unparse") else None
                if reads_coef is not None:
                    assert reads_coef == slot.path_coef
            stores = _stores(function)
            target_dim = {"a": cls.slots[0].body.dim3, "b": cls.slots[0].body.dim1, "cd": cls.slots[0].body.dim2}[op]
            assert len(stores) == target_dim + (len(cls.slots) if op == "cd" else 0)
    assert count == sum(len(merged.merged_classes(plan, op, merged.MergePolicy(True, 10**6))) for op in codegen.OPS)


def test_merged_source_validation():
    _float64_only()
    small = codegen.body_from_tensor(torch.ones(1, 3, 3, dtype=torch.float64))
    other = codegen.body_from_tensor(torch.ones(3, 1, 5, dtype=torch.float64))
    with pytest.raises(ValueError):  # target dimensions differ (3 vs 5)
        codegen.generate_merged_source("a", [(small, False), (other, False)])
    with pytest.raises(ValueError):
        codegen.generate_merged_source("a", [])
    with pytest.raises(ValueError):
        codegen.generate_merged_source("c", [(small, False)])
    assert codegen.merged_key("b", [(small, False)]) != codegen.merged_key("b", [(small, True)])
    assert codegen.merged_key("a", [(small, False), (small, False)]) != codegen.merged_key("a", [(small, False)])


def test_load_merged_kernel(tmp_path, monkeypatch):
    """Merged kernels are loaded like the per-group ones: from the generated text in the cache directory, cached."""
    _float64_only()
    monkeypatch.setenv("TE3NN_CACHE_DIR", str(tmp_path / "kernels"))
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    body = codegen.body_from_tensor(torch.full((3, 3, 1), 0.3125, dtype=torch.float64))  # bodies no other test loads
    other = codegen.body_from_tensor(torch.full((1, 3, 1), -0.625, dtype=torch.float64))
    slots = [(body, False), (other, True)]
    kernel = codegen.load_merged_kernel("a", slots)
    assert codegen.load_merged_kernel("a", slots) is kernel and type(kernel).__name__ == "JITFunction"
    assert kernel.fn.__name__ == codegen.merged_kernel_name("a", slots)
    assert os.path.dirname(inspect.getsourcefile(kernel.fn)) == str(tmp_path / "kernels")
    assert inspect.getsource(kernel.fn) in codegen.generate_merged_source("a", slots)


def test_merged_launches_mocked(monkeypatch):
    """With the kernel launch mocked (CPU): one launch per unit, merged launches with the class grid (``NT`` = targets
    of the class) and no PATH_COEF / ACCUMULATE switches; per-group launches keep them."""
    import triton.runtime.jit as tjit

    _float64_only()
    from te3nn.kernels import Graph
    from te3nn.kernels.backends.triton import ops as tops

    launched = []
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    monkeypatch.setattr(tjit.JITFunction, "run", lambda self, *a, **k: launched.append((self.fn.__name__, k)))
    monkeypatch.setattr(launch, "impl_reason", lambda device, ir=None: ("triton", ""))
    monkeypatch.setattr(launch, "impl_for", lambda device, ir=None: "triton")
    from te3nn.kernels import ops as p1

    ir = _ir("spingnn-1-1-1")
    key = p1.register_problem(ir)
    plan = launch.get_plan(ir)
    src, dst = torch.tensor([0, 1, 2, 2, 1]), torch.tensor([1, 0, 0, 2, 2])
    graph = Graph(src, dst, 3)
    gt = (src, dst, graph.dst_perm, graph.dst_rowptr, graph.src_perm, graph.src_rowptr)
    x, y = torch.randn(3, ir.dim_in1), torch.randn(5, ir.dim_in2)
    w, g = torch.randn(5, ir.weight_numel), torch.randn(3, ir.dim_out)
    for policy, expected in ((None, 2), (merged.MergePolicy(enabled=False), 5)):
        merged.set_merge(policy, problem=key)
        try:
            for op, call in (
                ("a", lambda: tops.sform_a(x, y, w, *gt, 3, key)),
                ("b", lambda: tops.sform_b(g, y, w, *gt, 3, key)),
                ("cd", lambda: tops.sform_cd(g, x, y, w, *gt, 3, key)),
            ):
                launched.clear()
                call()
                assert len(launched) == expected, (op, launched)
                for (name, kwargs), (kind, unit) in zip(launched, merged.launch_units(plan, op, merged.get_merge(key))):
                    assert name.startswith("sform_m" if kind == "class" else "sform_")
                    assert ("PATH_COEF" in kwargs) == (kind == "group") and ("ACCUMULATE" in kwargs) == (kind == "group")
                    grid = kwargs["grid"]
                    if kind == "class":
                        assert grid[1] == unit.num_targets
                        assert grid[0] == (3 if op != "cd" else -(-5 // kwargs["BE"]))
        finally:
            merged.set_merge(None, problem=key)
