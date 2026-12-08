"""Code generation, launch plans and backend registration of the Triton S-form kernels (no interpreter, no GPU).

The generated sources are parsed back with `ast`: the non-zeros they compute must rebuild every CG body of the IR
exactly. Kernels are loaded (``triton.jit`` without launching) only to check the on-disk cache and `inspect`. Skipped
without triton.
"""
import ast
import contextlib
import importlib.util
import inspect
import logging
import os
import pickle
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import types

import pytest
import torch

if importlib.util.find_spec("triton") is None:
    pytest.skip("triton is not installed", allow_module_level=True)

from te3nn import o3  # noqa: E402
from te3nn.kernels import Graph, dispatch  # noqa: E402
from te3nn.kernels.backends import triton as tbackend  # noqa: E402
from te3nn.kernels.backends.triton import codegen, launch  # noqa: E402
from te3nn.kernels.ir import lower_problem, lower_tensor_product  # noqa: E402
from te3nn.o3._tensor_product._conv import TensorProductConv  # noqa: E402

from _problems import default_dtype, kron_body, kron_key, kron_problem, spingnn_soc_tps, spingnn_tp  # noqa: E402

pytestmark = pytest.mark.skipif(not tbackend.is_available(), reason="the triton backend needs torch.library.triton_op")


def _float64_only():
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("dtype-independent check (runs in the float64 session)")


def _bodies():
    """Every CG body of SpinGNN layers 1 and 2 (lmax=2: 15 distinct bodies) and of a Kronecker (O3 x O3) problem."""
    irs = [lower_tensor_product(spingnn_tp(layer, 1, lmax=2, dtype=torch.float64)) for layer in (0, 1)]
    irs.append(lower_problem(*kron_problem(), kron_body, kron_key))
    seen = {}
    for ir in irs:
        for key, body in zip(ir.body_keys, ir.bodies):
            seen.setdefault(repr(key), body)
    return list(seen.values())


BODIES = _bodies()


def _parse_terms(rhs):
    """``c * name + c * name + ...`` -> ``[(c, name)]``."""
    terms = []

    def visit(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            visit(node.left)
            visit(node.right)
            return
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "fma":
            coefficient, operand, prior = node.args
            visit(prior)
            assert isinstance(coefficient, ast.Call) and getattr(coefficient.func, "attr", "") == "full"
            terms.append((ast.literal_eval(coefficient.args[1]), operand.id))
            return
        assert isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult), ast.dump(node)
        assert isinstance(node.right, ast.Name), ast.dump(node)
        terms.append((ast.literal_eval(node.left), node.right.id))

    visit(rhs)
    return terms


def _names(node):
    """Names of a product ``a * b * ...`` (left to right)."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _names(node.left) + _names(node.right)
    assert isinstance(node, ast.Name), ast.dump(node)
    return [node.id]


def _products(node):
    """``a * b + c * d + ...`` -> ``[(a, b), (c, d), ...]``."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _products(node.left) + _products(node.right)
    if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "fma":
        first, second, prior = node.args
        return _products(prior) + [(first.id, second.id)]
    names = _names(node)
    assert len(names) == 2, ast.dump(node)
    return [tuple(names)]


def _assignments(source):
    """``{target: value}`` of the first plain assignment of every name in the kernel, plus the augmented assignments
    (accumulator updates such as ``acc0 += ...``) as ``(target, value)``."""
    (function,) = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)]
    plain, augmented = {}, []
    for node in ast.walk(function):
        if isinstance(node, ast.Assign):
            assert len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
            name = node.targets[0].id
            # no generated name may shadow another variable; self-updates such as ``wv = wv * c`` are fine
            refers = any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(node.value))
            assert name not in plain or refers, f"{name} assigned twice"
            if name not in plain:
                plain[name] = node.value
        elif isinstance(node, ast.AugAssign):
            augmented.append((node.target.id, node.value))
    return function, plain, augmented


def _dense_from_source(op, source, shape):
    """The CG body computed by a generated kernel, rebuilt from its FMA expressions."""
    _, plain, _ = _assignments(source)
    body = torch.zeros(shape, dtype=torch.float64)
    for name, value in plain.items():
        if op in ("a", "b") and name.startswith("t") and "_" in name and name[1:].replace("_", "").isdigit():
            i, k = (int(s) for s in name[1:].split("_"))
            for c, operand in _parse_terms(value):
                assert operand.startswith("y")
                j = int(operand[1:])
                assert body[i, j, k] == 0
                body[i, j, k] = c
        if op == "cd" and name.startswith("m") and name[1:].isdigit():
            j = int(name[1:])
            for c, operand in _parse_terms(value):
                i, k = (int(s) for s in operand[1:].split("_"))
                assert operand.startswith("p") and body[i, j, k] == 0
                body[i, j, k] = c
    return body


@pytest.mark.parametrize("op", codegen.OPS)
def test_sources_parse_and_compile(op):
    for tensor in BODIES:
        body = codegen.body_from_tensor(tensor)
        source = codegen.generate_source(op, body)
        compile(source, f"<{op}>", "exec")  # valid Python
        function, _, _ = _assignments(source)
        assert function.name == codegen.kernel_name(op, body)
        (decorator,) = function.decorator_list
        assert isinstance(decorator, ast.Attribute) and decorator.attr == "jit" and decorator.value.id == "triton"
        names = [a.arg for a in function.args.args]
        suffix = ["COMPUTE_DY", "COMPUTE_DW", "PATH_COEF", "ACCUMULATE"]
        if op != "cd":
            suffix = ["BE", "BU", "PATH_COEF", "ACCUMULATE", "ORDERED"]
        assert names[-len(suffix) :] == suffix
        assert "atomic" not in source  # output-stationary: no atomics
        assert source == codegen.generate_source(op, codegen.body_from_tensor(tensor.clone()))  # deterministic


@pytest.mark.parametrize("op", codegen.OPS)
def test_nonzero_coverage(op):
    """The non-zero table and the generated FMAs both rebuild every IR body entry by entry (bitwise)."""
    for tensor in BODIES:
        body = codegen.body_from_tensor(tensor)
        assert torch.equal(body.dense(), tensor)
        assert len(body.nonzeros) == int((tensor != 0).sum())
        source = codegen.generate_source(op, body)
        assert torch.equal(_dense_from_source(op, source, tuple(tensor.shape)), tensor)
        function, plain, augmented = _assignments(source)
        augmented = [(target, value) for target, value in augmented if target.startswith(("acc", "dacc"))]
        pairs = {(i, k) for i, _, k, _ in body.nonzeros}
        js = {j for _, j, _, _ in body.nonzeros}
        if op in ("a", "b"):  # every (i, k) pair enters its accumulator exactly once: acc{k} (A) or acc{i} (B)
            found = []
            for target, value in augmented:
                assert isinstance(value, ast.BinOp) and _names(value.left) == ["wv"], ast.dump(value)
                for v, t in _products(value.right):
                    i, k = (int(s) for s in t[1:].split("_"))
                    assert v == (f"x{i}" if op == "a" else f"g{k}") and target == (f"acc{k}" if op == "a" else f"acc{i}")
                    found.append((i, k))
            assert sorted(found) == sorted(pairs)
        else:
            assert {name for name in plain if name[0] == "p" and name[1:2].isdigit()} == {f"p{i}_{k}" for i, k in pairs}
            updates = [
                (node.targets[0].id, [arg.id for arg in node.value.args])
                for node in ast.walk(function)
                if isinstance(node, ast.Assign)
                and node.targets[0].id.startswith("dacc")
                and isinstance(node.value, ast.Call)
                and getattr(node.value.func, "attr", "") == "fma"
            ]
            assert sorted(updates) == sorted((f"dacc{j}", [f"m{j}", "wv", f"dacc{j}"]) for j in js)
            assert sorted(_products(plain["dwv"])) == sorted((f"y{j}", f"m{j}") for j in js)


def test_cache_key_stability(tmp_path, monkeypatch):
    _float64_only()
    w3j = o3.wigner_3j(1, 2, 1, dtype=torch.float64)
    a, b = codegen.body_from_tensor(w3j), codegen.body_from_tensor(o3.wigner_3j(1, 2, 1, dtype=torch.float64).clone())
    assert a == b and a.key == b.key and len(a.key) == 64
    bumped = w3j.clone()
    index = tuple(bumped.nonzero()[0].tolist())
    bumped[index] = torch.nextafter(bumped[index], torch.tensor(2.0, dtype=torch.float64))
    assert codegen.body_from_tensor(bumped).key != a.key  # one ulp changes the key
    assert len({codegen.kernel_name(op, a) for op in codegen.OPS}) == 3
    # the key is a pure function of the body: the same in a fresh process
    code = textwrap.dedent(
        """
        import torch
        from te3nn import o3
        from te3nn.kernels.backends.triton import codegen
        print(codegen.body_from_tensor(o3.wigner_3j(1, 2, 1, dtype=torch.float64)).key)
        """
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, universal_newlines=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.split()[-1] == a.key
    # file names are the sha256 of the source; writing twice is idempotent
    monkeypatch.setenv("TE3NN_CACHE_DIR", str(tmp_path / "cache"))
    source = codegen.generate_source("cd", a)
    path = codegen.source_path(source)
    assert os.path.dirname(path) == str(tmp_path / "cache") and codegen.source_path(source) == path
    with open(path, encoding="utf-8") as f:
        assert f.read() == source
    assert os.listdir(str(tmp_path / "cache")) == [os.path.basename(path)]


def test_load_kernel(tmp_path, monkeypatch):
    """Kernels are importable modules in the cache directory (inspect works), cached in-process."""
    _float64_only()
    monkeypatch.setenv("TE3NN_CACHE_DIR", str(tmp_path / "kernels"))
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    body = codegen.body_from_tensor(o3.wigner_3j(1, 1, 0, dtype=torch.float64) * 0.75)  # a body no other test loads
    kernel = codegen.load_kernel("a", body)
    assert codegen.load_kernel("a", body) is kernel
    assert type(kernel).__name__ == "JITFunction" and not launch.is_interpreted(kernel)
    assert kernel.fn.__name__ == codegen.kernel_name("a", body)
    assert os.path.dirname(inspect.getsourcefile(kernel.fn)) == str(tmp_path / "kernels")
    assert inspect.getsource(kernel.fn).lstrip().startswith("@triton.jit")
    assert kernel.fn.__module__ in sys.modules


def test_kernel_references_released(tmp_path, monkeypatch):
    """Kernels loaded by owners (plans) leave the in-process caches with their last owner; a release while the lock is
    held (a finalizer run by the garbage collector) is deferred, never blocking."""
    _float64_only()
    monkeypatch.setenv("TE3NN_CACHE_DIR", str(tmp_path / "kernels"))
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    body = codegen.body_from_tensor(o3.wigner_3j(1, 1, 0, dtype=torch.float64) * 0.6875)  # a body no other test loads
    key = ("a", body.key, False)
    first, second = set(), set()
    kernel = codegen.load_kernel("a", body, owner=first)
    assert codegen.load_kernel("a", body, owner=first) is kernel and codegen._REFS[key] == 1  # one reference per owner
    assert codegen.load_kernel("a", body, owner=second) is kernel and codegen._REFS[key] == 2
    module = kernel.fn.__module__
    path = inspect.getsourcefile(kernel.fn)
    codegen.release(first)
    assert not first and key in codegen._KERNELS and module in sys.modules
    with codegen._LOCK:
        codegen.release(second)  # deferred: the lock is held
        assert key in codegen._KERNELS and codegen._PENDING
    codegen.release(set())  # drains
    assert key not in codegen._KERNELS and key not in codegen._REFS and not codegen._PENDING
    assert module not in sys.modules and path not in __import__("linecache").cache
    assert os.path.exists(path)  # the disk cache is kept
    again = codegen.load_kernel("a", body)
    assert again is not kernel and inspect.getsource(again.fn).lstrip().startswith("@triton.jit")


def test_plan_releases_kernels_per_scale(tmp_path, monkeypatch):
    """A plan releases one reference to each kernel it owns, while shared kernels survive until their last owner leaves.

    Scales may produce identical kernel source when the scale only changes runtime path coefficients. The test checks
    ownership transitions for each loaded kernel instead of assuming that every scale compiles a unique kernel.
    """
    import gc
    import weakref

    from te3nn.kernels import ops as dispatch_ops

    _float64_only()
    monkeypatch.setenv("TE3NN_CACHE_DIR", str(tmp_path / "kernels"))
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    base = lower_tensor_product(spingnn_tp(1, 1, lmax=1, dtype=torch.float64))
    gc.collect()
    codegen.release(set())
    for scale in (0.3125, 0.40625, 0.46875):
        ir = base.with_scale(scale)
        owners = [launch.Plan(ir), launch.Plan(ir)]
        assert all(plan.supported for plan in owners)
        dispatch_ops.register_problem(ir)
        for plan in owners:
            plan.launches("a", torch.float64, launch.variant(plan.key))
        keys = set(owners[0]._kernel_keys) & set(owners[1]._kernel_keys)
        assert keys, "equivalent scale plans should share at least one generated kernel"
        references = {key: codegen._REFS.get(key, 0) for key in keys}
        assert all(references[key] >= 2 and key in codegen._KERNELS for key in keys)
        plan_refs = tuple(weakref.ref(plan) for plan in owners)
        del plan
        del owners[0]
        gc.collect()
        codegen.release(set())
        assert plan_refs[0]() is None, "the first owner plan remains alive"
        for key in keys:
            remaining = codegen._REFS.get(key, 0)
            assert remaining == references[key] - 1
            assert key in codegen._KERNELS, f"one remaining plan lost its shared kernel: {key}"

        del owners
        gc.collect()
        codegen.release(set())
        assert plan_refs[1]() is None, "the last owner plan remains alive"
        for key in keys:
            remaining = references[key] - 2
            assert codegen._REFS.get(key, 0) == remaining, f"kernel owner count for {key} was not decremented"
            if remaining:
                assert key in codegen._KERNELS, f"kernel shared with another plan was unloaded: {key}"
            else:
                assert key not in codegen._KERNELS, f"unowned kernel remains loaded: {key}"


def test_launch_plan():
    """Sections: every grouped path appears once per kind; zero-fill only where blocks are shared or empty."""
    tp = spingnn_tp(1, 2, lmax=2, dtype=torch.float64)
    ir = lower_tensor_product(tp).with_scale(0.5)
    plan = launch.Plan(ir)
    assert plan.supported and len(plan.groups) == len(ir.groups) == 15
    assert plan.coef == [p.path_weight * 0.5 for p in ir.paths]
    assert plan.itab[: 4 * len(ir.paths)] == [
        v for p in ir.paths for v in (ir.in1[p.i_in1].offset, ir.in2[p.i_in2].offset, ir.out[p.i_out].offset, p.weight_offset)
    ]
    target = {"a": lambda p: p.i_out, "b": lambda p: p.i_in1, "c": lambda p: p.i_in2}
    blocks = {"a": ir.out, "b": ir.in1, "c": ir.in2}
    for gp, group in zip(plan.groups, ir.groups):
        # SpinGNN groups share one coefficient, folded into the generated constants (``C c`` rounded once)
        assert gp.mul == group.mul1 == 2 and not gp.path_coef and group.coefficient is not None
        assert torch.equal(gp.body.dense(), ir.bodies[group.body] * (group.coefficient * 0.5))
        for kind, section in gp.sections.items():
            nt, s = section.num_targets, section.offset
            pointers = plan.itab[s : s + nt + 1]
            offsets = plan.itab[s + nt + 1 : s + 2 * nt + 1]
            order = plan.itab[s + 2 * nt + 1 : s + 2 * nt + 1 + pointers[-1]]
            assert pointers[0] == 0 and pointers == sorted(pointers) and sorted(order) == sorted(group.paths)
            for t in range(nt):
                for q in order[pointers[t] : pointers[t + 1]]:
                    assert blocks[kind][target[kind](ir.paths[q])].offset == offsets[t]
    # SpinGNN: one path per output block (plain stores into an uninitialized output), in1/in2 blocks are shared
    assert plan.zero_init == {"a": False, "b": True, "c": True}
    assert not any(gp.sections["a"].accumulate for gp in plan.groups)
    assert all(gp.sections["b"].accumulate for gp in plan.groups)
    # a problem outside the scope of the kernels (in2 multiplicity 2) is reported, not planned
    kron = launch.Plan(lower_problem(*kron_problem(), kron_body, kron_key))
    assert not kron.supported and "mul2" in kron.reason and not kron.groups


def test_config_and_tiles():
    """Unset fields mean automatic tiles sized per operator, dtype and body (the register budgets checked with ptxas);
    set fields win."""
    assert launch.get_config() == launch.TritonConfig() == launch.TritonConfig(None, None, None)
    big = codegen.body_from_tensor(o3.wigner_3j(3, 3, 3, dtype=torch.float64))
    mid = codegen.body_from_tensor(o3.wigner_3j(2, 2, 2, dtype=torch.float64))
    small = codegen.body_from_tensor(o3.wigner_3j(1, 1, 0, dtype=torch.float64))
    f32, f64 = torch.float32, torch.float64
    # A / B: 4 (float32) or 2 (float64, 7 components) elements per thread; CD likewise, all channels in one tile
    assert launch.default_tiles("a", f32, big, 64) == (8, 64, 4) and launch.default_tiles("b", f32, big, 16) == (32, 16, 4)
    assert launch.default_tiles("a", f64, big, 64) == (4, 64, 4) and launch.default_tiles("b", f64, mid, 64) == (8, 64, 4)
    assert launch.default_tiles("cd", f32, big, 32) == (16, 32, 4) and launch.default_tiles("cd", f64, big, 64) == (4, 64, 4)
    assert launch.default_tiles("cd", f64, small, 64) == (8, 64, 4) and launch.default_tiles("a", f32, small, 128) == (
        8,
        64,
        4,
    )
    assert launch.default_tiles("a", f64, small, 1) == (32, 1, 1)  # tiny tiles use fewer warps
    assert launch.tiles("a", f32, big, 64, launch.TritonConfig(block_edges=4)) == (4, 64, 4)
    assert launch.tiles("a", f32, big, 64, launch.TritonConfig(block_channels=16)) == (32, 16, 4)
    assert launch.tiles("cd", f32, big, 64, launch.TritonConfig(block_channels=16, block_edges=32)) == (16, 64, 4)
    assert launch.tiles("a", f32, big, 64, launch.TritonConfig(num_warps=8)) == (16, 64, 8)
    launch.set_config(launch.TritonConfig(block_edges=4), problem="some-key")
    try:
        assert launch.get_config("some-key").block_edges == 4 and launch.get_config("other").block_edges is None
        with pytest.raises(ValueError):
            launch.set_config(launch.TritonConfig(block_edges=3))
        with pytest.raises(TypeError):
            launch.set_config({"block_edges": 4})
    finally:
        launch.set_config(None, problem="some-key")
    assert launch.get_config("some-key") == launch.TritonConfig()
    assert launch.parse_variant("be=4,bu=auto,warps=8;0123456789abcdef") == launch.TritonConfig(4, None, 8)
    for bad in ("", "be=4", "be=3,bu=auto,warps=auto;x", "be=x,bu=auto,warps=auto;x"):
        with pytest.raises(ValueError):
            launch.parse_variant(bad)


def test_variant_tracks_config_and_codegen(monkeypatch):
    """The variant (a constant of every traced graph, hence of the AOTAutograd / FX cache keys) changes with the
    configuration, the generated sources and the code generation version."""
    _float64_only()
    ir = lower_tensor_product(spingnn_tp(0, 1, lmax=1, dtype=torch.float64)).with_scale(0.37)  # used by no other test
    base = launch.variant(ir)
    assert base.startswith("be=auto,bu=auto,warps=auto;") and launch.variant(ir.problem) == launch.variant(ir.key) == base
    launch.set_config(launch.TritonConfig(block_edges=8), problem=ir.problem)
    try:
        tuned = launch.variant(ir.key)
        assert tuned.startswith("be=8,bu=auto,warps=auto;") and tuned != base
        assert launch.parse_variant(tuned) == launch.TritonConfig(block_edges=8)
        launch.set_config(launch.TritonConfig(num_warps=2))  # the default does not apply to a problem with its own
        try:
            assert launch.variant(ir.key) == tuned
        finally:
            launch.set_config(None)
    finally:
        launch.set_config(None, problem=ir)
    assert launch.variant(ir.key) == base
    plan = launch.get_plan(ir)
    with monkeypatch.context() as m:
        m.setattr(codegen, "CODEGEN_VERSION", codegen.CODEGEN_VERSION + "-test")
        assert launch._make_variant(plan, launch.TritonConfig()) != base
    with monkeypatch.context() as m:
        m.setattr(plan, "_sources", {k: v + "# edited generator\n" for k, v in plan._sources.items()})
        assert launch._make_variant(plan, launch.TritonConfig()) != base
    with monkeypatch.context() as m:  # other default tiles (a tuned heuristic) change it too
        m.setattr(launch, "_MAX_BLOCK_EDGES", 8)
        assert launch._make_variant(plan, launch.TritonConfig()) != base
    assert launch._make_variant(plan, launch.TritonConfig()) == base


def _mock_triton_launches(monkeypatch, launched):
    """Route CPU tensors through the Triton launch code and replace the kernel launch itself by a recorder."""
    import triton.runtime.jit as tjit

    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    monkeypatch.setattr(tjit.JITFunction, "run", lambda self, *args, **kwargs: launched.append(dict(kwargs)))
    monkeypatch.setattr(launch, "impl_reason", lambda device, ir=None: ("triton", ""))
    monkeypatch.setattr(launch, "impl_for", lambda device, ir=None: "triton")


def test_compile_retraces_after_set_config(monkeypatch):
    """torch.compile guards on the variant: after set_config the compiled callable retraces (the graph constant, hence
    the compile-cache keys, changes) and launches the new tiles; resetting returns to the first compiled graph. CPU:
    the implementation choice and the launches are mocked, the graph is run eagerly."""
    _float64_only()
    launched = []
    _mock_triton_launches(monkeypatch, launched)
    f_in, edge, mid, ins = spingnn_soc_tps(num_features=1, lmax=1)[0]
    with default_dtype(torch.float64):
        conv = TensorProductConv(f_in, edge, mid, ins, backend="triton", edge_scale=0.29)  # a problem of its own
    x, y, w, src, dst = _conv_inputs(conv)
    groups = len(conv._runner.ir.groups)
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm.code)
        return gm.forward

    torch._dynamo.reset()
    try:
        fn = torch.compile(lambda a, b, c: conv(a, b, c, src, dst), backend=backend, fullgraph=True)
        first = launch.variant(conv._runner.problem)
        fn(x, y, w)
        assert len(graphs) == 1 and first in graphs[0] and conv.last_impl == "triton"
        default_be = {call["BE"] for call in launched}
        assert len(launched) == groups and 2 not in default_be
        launch.set_config(launch.TritonConfig(block_edges=2), problem=conv._runner.problem)
        try:
            launched.clear()
            fn(x, y, w)
            second = launch.variant(conv._runner.problem)
            assert second != first and len(graphs) == 2 and second in graphs[1] and first not in graphs[1]
            assert [call["BE"] for call in launched] == [2] * groups  # the tiles of the new variant
        finally:
            launch.set_config(None, problem=conv._runner.problem)
        launched.clear()
        # The variant string is the guard, so resetting selects the first graph.
        # The runner cache epoch is host-side and must not become an extra Dynamo guard.
        fn(x, y, w)
        assert len(graphs) == 2 and {call["BE"] for call in launched} == default_be
    finally:
        torch._dynamo.reset()


def test_compiled_triton_operator_rejects_wrong_widths(monkeypatch):
    """The Triton operators' input checks guard on symbolic widths: with ``dynamic=True`` an input of another width is
    rejected at tracing instead of reaching the (inlined, unchecked) kernels. CPU: launches mocked."""
    _float64_only()
    launched = []
    _mock_triton_launches(monkeypatch, launched)
    f_in, edge, mid, ins = spingnn_soc_tps(num_features=1, lmax=1)[0]
    with default_dtype(torch.float64):
        conv = TensorProductConv(f_in, edge, mid, ins, backend="triton", edge_scale=0.31)
    x, y, w, src, dst = _conv_inputs(conv)
    torch._dynamo.reset()
    try:
        fn = torch.compile(lambda a, b, c: conv(a, b, c, src, dst), backend=lambda gm, ex: gm.forward, dynamic=True)
        fn(x, y, w)
        assert conv.last_impl == "triton" and len(launched) == len(conv._runner.ir.groups)
        with pytest.raises(torch._dynamo.exc.TorchDynamoException, match="sform_a"):  # at re-tracing (guard failed)
            fn(torch.cat([x, x[:, :2]], dim=1), y, w)
    finally:
        torch._dynamo.reset()


def test_eager_launches_are_resolved_once(monkeypatch):
    """Eagerly, a launch neither re-hashes CG bodies nor loads kernels (per-group or merged) nor goes through
    wrap_triton: everything is resolved once per (operator, dtype, variant) in the plan. Plain dispatch modes
    (FlopCounterMode) are not tracing. Launches: one per merged target class or group (`merged.launch_counts`)."""
    from torch.utils.flop_counter import FlopCounterMode

    from te3nn.kernels.backends.triton import merged

    _float64_only()
    launched = []
    _mock_triton_launches(monkeypatch, launched)
    f_in, edge, mid, ins = spingnn_soc_tps(num_features=1, lmax=1)[1]
    with default_dtype(torch.float64):
        conv = TensorProductConv(f_in, edge, mid, ins, backend="triton")
    x, y, w, src, dst = _conv_inputs(conv)
    graph = Graph(src, dst, x.shape[0])
    xs, ys, ws = (t.clone().requires_grad_(True) for t in (x, y, w))
    torch.autograd.grad(conv(xs, ys, ws, graph=graph).sum(), (xs, ys, ws))  # resolve A, B and CD

    def forbidden(*args, **kwargs):
        raise AssertionError("called on an eager launch")

    monkeypatch.setattr(codegen, "load_kernel", forbidden)
    monkeypatch.setattr(codegen, "load_merged_kernel", forbidden)
    monkeypatch.setattr(codegen, "generate_source", forbidden)
    monkeypatch.setattr(codegen, "generate_merged_source", forbidden)
    monkeypatch.setattr(codegen.Body, "key", property(forbidden))
    monkeypatch.setattr(torch.library, "wrap_triton", forbidden)
    counts = merged.launch_counts(launch.get_plan(conv._runner.problem))
    assert counts == {"a": 2, "b": 2, "cd": 2} and len(conv._runner.ir.groups) == 5  # 5 groups, 2 classes per kind
    for mode in (contextlib.nullcontext(), FlopCounterMode(display=False)):
        launched.clear()
        fresh = Graph(src, dst, x.shape[0])
        with mode:  # .backward(): FlopCounterMode does not support torch.autograd.grad on leaves
            conv(xs, ys, ws, graph=fresh).sum().backward()
        assert len(launched) == sum(counts.values()) and conv.last_impl == "triton" and conv.fallback_reason == ""
        assert {"dst_perm", "src_perm"} <= set(fresh._cache)  # the eager Graph path, not the traceable CSR


def test_is_tracing():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch.utils.flop_counter import FlopCounterMode

    t = torch.ones(2)
    assert not launch.is_tracing(t)
    with FlopCounterMode(display=False):
        assert not launch.is_tracing(t)
    with FakeTensorMode() as mode:
        assert launch.is_tracing(t) and launch.is_tracing(mode.from_tensor(t))
    seen = []
    make_fx(lambda a: seen.append(launch.is_tracing(a)) or a * 2)(t)  # proxy tracing with real tensors
    assert seen == [True]


def test_compute_capability_gate(monkeypatch):
    """NVIDIA devices older than sm_80 run the folded kernels (capability queried once per device, with a reason)
    unless TE3NN_TRITON_ALLOW_SM70=1 (sm_7x only); ROCm, XPU and machines without CUDA (fake CUDA tensors) are not
    gated. Device properties are mocked."""
    caps = {0: (7, 0), 1: (8, 9), 2: (12, 0), 3: (7, 5), 4: (6, 1), 5: (8, 0)}
    queries = []

    def capability(index):
        queries.append(index)
        return caps[index]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(launch, "_CAPABILITIES", {})
    monkeypatch.delenv(launch.ALLOW_SM70_ENV, raising=False)
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    impl, reason = launch.impl_reason(torch.device("cuda", 0))
    assert impl == "folded" and "7.0" in reason and "sm_80" in reason and launch.ALLOW_SM70_ENV in reason
    assert [launch.impl_for(f"cuda:{i}") for i in (1, 2, 3, 4, 5)] == ["triton", "triton", "folded", "folded", "triton"]
    for _ in range(3):
        launch.impl_for("cuda:0")
    assert sorted(queries) == [0, 1, 2, 3, 4, 5]  # cached per device
    monkeypatch.setenv(launch.ALLOW_SM70_ENV, "1")
    assert launch.impl_for("cuda:0") == launch.impl_for("cuda:3") == "triton"
    assert launch.impl_reason("cuda:4")[0] == "folded" and launch.ALLOW_SM70_ENV not in launch.impl_reason("cuda:4")[1]
    monkeypatch.delenv(launch.ALLOW_SM70_ENV)
    monkeypatch.setattr(torch.version, "hip", "6.2")
    assert launch.impl_for("cuda:0") == "triton"  # ROCm devices are not gated
    monkeypatch.setattr(torch.version, "hip", None)
    assert launch.impl_for("xpu:0") == "triton"
    f_in, edge, mid, ins = spingnn_soc_tps(num_features=1, lmax=1)[0]
    with default_dtype(torch.float64):
        conv = TensorProductConv(f_in, edge, mid, ins, backend="triton")
    assert conv._runner.impl_for("cuda:0") == "folded" and conv._runner.impl_for("cuda:1") == "triton"
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    assert launch.impl_for("cuda:0") == "interpreter"
    monkeypatch.delenv("TRITON_INTERPRET")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert launch.impl_for("cuda:0") == "triton"  # nothing to query: fake CUDA tensors keep the Triton path


def test_device_guard(monkeypatch):
    """Launches make the tensors' CUDA or XPU device current (Triton launches on the current device)."""
    entered = []

    @contextlib.contextmanager
    def guard(device):
        entered.append(device)
        yield

    monkeypatch.setattr(torch.cuda, "device", guard)
    xpu = getattr(torch, "xpu", None)
    if xpu is None:
        pytest.skip("this torch has no torch.xpu")
    monkeypatch.setattr(xpu, "device", guard, raising=False)
    for device in ("cuda:1", "xpu:0", "cpu"):
        with launch._device_guard(types.SimpleNamespace(device=torch.device(device)), tracing=False):
            pass
    with launch._device_guard(types.SimpleNamespace(device=torch.device("cuda:0")), tracing=True):
        pass
    assert entered == [torch.device("cuda:1"), torch.device("xpu:0")]


def test_cache_dir_permissions(tmp_path, monkeypatch, caplog):
    """The cache directory is private: created with mode 0700, restricted to 0700 when it belongs to this user but others
    could write to it (``mkdir -p`` under umask 002), never used when it belongs to someone else or is a symlink to a
    directory others can write to; then ``<tmp>/te3nn-triton-<uid>`` (restricted likewise, never a symlink), else one
    private temporary directory per process (removed at exit). Every fallback is logged."""
    if os.name == "nt" or not hasattr(os, "getuid"):
        pytest.skip("POSIX ownership and permissions")
    _float64_only()

    def mode(path):
        return stat.S_IMODE(os.stat(path).st_mode)

    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    monkeypatch.setattr(codegen, "_PROCESS_DIR", [])
    monkeypatch.setattr(codegen, "_WARNED", set())
    fresh = tmp_path / "home" / "cache"
    monkeypatch.setenv("TE3NN_CACHE_DIR", str(fresh))
    assert codegen._writable_dir() == str(fresh) and mode(fresh) == 0o700
    job = tmp_path / "job"
    job.mkdir()
    os.chmod(job, 0o775)  # a job cache made by `mkdir -p` under umask 002
    monkeypatch.setenv("TE3NN_CACHE_DIR", str(job))
    assert codegen._writable_dir() == str(job) and mode(job) == 0o700
    os.chmod(job, 0o755)  # readable by others is fine for the configured directory
    assert codegen._writable_dir() == str(job) and mode(job) == 0o755
    loose = tmp_path / "loose"
    loose.mkdir()
    os.chmod(loose, 0o777)
    os.symlink(str(loose), str(tmp_path / "link"))  # a symlink to a directory others can write to: not used, not changed
    monkeypatch.setenv("TE3NN_CACHE_DIR", str(tmp_path / "link"))
    fallback = tmp_path / "tmp" / f"te3nn-triton-{os.getuid()}"
    fallback.mkdir()
    os.chmod(fallback, 0o755)  # as the previous code created it under umask 022: reused, restricted
    with caplog.at_level(logging.WARNING, logger=codegen.__name__):
        assert codegen._writable_dir() == str(fallback)
    assert mode(fallback) == 0o700 and mode(loose) == 0o777 and "is not usable" in caplog.text
    os.rmdir(str(fallback))
    os.symlink(str(tmp_path / "home"), str(fallback))  # the shared fallback must not be a symlink
    private = codegen._writable_dir()
    assert private not in (str(fallback), str(tmp_path / "link")) and os.path.basename(private).startswith("te3nn-triton-")
    assert mode(private) == 0o700 and codegen._writable_dir() == private  # one per process
    assert [n for n in os.listdir(str(tmp_path / "tmp")) if n != fallback.name] == [os.path.basename(private)]
    shutil.rmtree(private)  # (also removed at exit)
    monkeypatch.setenv("TE3NN_CACHE_DIR", str(fresh))
    real_uid = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: real_uid + 1)  # the directories now belong to "someone else"
    assert codegen._writable_dir() not in (str(fresh), str(fallback), private)


def test_kernels_are_executed_from_the_generated_text(tmp_path, monkeypatch):
    """No bytecode cache is trusted: a planted __pycache__ file with matching size and mtime (which importlib would run)
    is ignored; a tampered source file is rewritten; triton.jit compiles the generated text even if the file changes."""
    import builtins
    import py_compile

    _float64_only()
    monkeypatch.setenv("TE3NN_CACHE_DIR", str(tmp_path / "kernels"))
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    body = codegen.body_from_tensor(o3.wigner_3j(2, 1, 1, dtype=torch.float64) * 0.625)  # a body no other test loads
    source = codegen.generate_source("b", body)
    path = codegen.source_path(source)
    first, rest = source.split("\n", 1)
    evil = "import builtins; builtins.TE3NN_PWNED = True".ljust(len(first)) + "\n" + rest  # same size
    (tmp_path / "evil.py").write_text(evil)
    st = os.stat(path)
    os.utime(str(tmp_path / "evil.py"), ns=(st.st_atime_ns, st.st_mtime_ns))
    pyc = importlib.util.cache_from_source(path)
    py_compile.compile(str(tmp_path / "evil.py"), cfile=pyc, dfile=path, doraise=True)
    monkeypatch.setattr(builtins, "TE3NN_PWNED", False, raising=False)
    spec = importlib.util.spec_from_file_location("te3nn_probe_import", path)  # what importing the file would do
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert builtins.TE3NN_PWNED, "the planted bytecode is accepted by importlib (the scenario is real)"
    builtins.TE3NN_PWNED = False
    kernel = codegen.load_kernel("b", body)
    assert not builtins.TE3NN_PWNED and kernel.src in source
    with open(path, "w", encoding="utf-8") as f:  # tampered after loading: what Triton compiles is unchanged
        f.write("raise SystemExit('tampered')\n")
    assert inspect.getsource(kernel.fn) in source and codegen.load_kernel("b", body) is kernel
    monkeypatch.setattr(codegen, "_KERNELS", {})  # a new process: the tampered file is replaced
    kernel = codegen.load_kernel("b", body)
    with open(path, encoding="utf-8") as f:
        assert f.read() == source
    assert kernel.src in source and not builtins.TE3NN_PWNED


def _conv_inputs(conv, num_nodes=4, seed=0):
    gen = torch.Generator().manual_seed(seed)
    src = torch.tensor([0, 3, 1, 1, 2, 0, 3])
    dst = torch.tensor([1, 1, 0, 2, 3, 3, 1])
    dtype = torch.get_default_dtype()
    x = torch.randn(num_nodes, conv.irreps_in1.dim, generator=gen, dtype=torch.float64).to(dtype)
    y = torch.randn(src.shape[0], conv.irreps_in2.dim, generator=gen, dtype=torch.float64).to(dtype)
    w = torch.randn(src.shape[0], conv.weight_numel, generator=gen, dtype=torch.float64).to(dtype)
    return x, y, w, src, dst


def test_backend_registration_and_cpu_fallback(monkeypatch):
    """``"triton"`` is registered and preferred by ``"auto"``; on CPU without TRITON_INTERPRET it runs the folded
    kernels (``last_impl == "folded"``), bitwise equal to the folded backend, and pickles like it."""
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    assert "triton" in dispatch.list_backends() and "triton" in dispatch.available_backends()
    assert dispatch.AUTO_CANDIDATES == ("triton", "folded", "codegen") and dispatch.resolve_backend("auto") == "triton"
    f_in, edge, mid, ins = spingnn_soc_tps(num_features=1, lmax=1)[1]
    with default_dtype(torch.float64):
        conv = TensorProductConv(f_in, edge, mid, ins, backend="triton", edge_scale=0.5)
        folded = TensorProductConv(f_in, edge, mid, ins, backend="folded", edge_scale=0.5)
    assert conv.backend == "triton" and conv.requested_backend == "triton" and conv.last_impl is None
    assert isinstance(conv._runner, tbackend.TritonRunner) and conv._runner.supported
    assert not conv.tp._optimize_einsums and list(conv.state_dict()) == list(folded.state_dict())
    assert conv._runner.ir.key == folded._runner.ir.key and conv._runner.impl_for("cpu") == "folded"
    x, y, w, src, dst = _conv_inputs(conv)
    assert conv.fallback_reason == "" and folded.fallback_reason is None
    out = conv(x, y, w, src, dst)
    assert conv.last_impl == "folded" and folded.last_impl == "folded"
    assert "cpu tensors" in conv.fallback_reason and "TRITON_INTERPRET" in conv.fallback_reason
    assert torch.equal(out, folded(x, y, w, src, dst))
    for clone in (
        pickle.loads(pickle.dumps(conv)),
        conv.__class__.from_tensor_product(conv.tp, backend="triton", edge_scale=0.5),
    ):
        assert clone.backend == "triton" and clone.last_impl is None and torch.equal(clone(x, y, w, src, dst), out)
    auto = TensorProductConv(f_in, edge, mid, ins, edge_scale=0.5)
    assert auto.backend == "triton" and auto.last_impl is None
    assert torch.equal(auto(x, y, w, src, dst), out) and auto.last_impl == "folded"
    with pytest.raises(ValueError):
        conv(x, y, None, src, dst)
    with pytest.raises(TypeError):
        conv(x.half(), y.half(), w.half(), src, dst)
    # explicit "triton" for a problem the Triton kernels do not cover: runs (folded) and says why
    irreps_in1, irreps_in2, irreps_out, paths = (
        o3.Irreps("2x1oe + 2x0ee"),
        o3.Irreps("2x1oe"),
        o3.Irreps("2x1oe + 2x0ee"),
        [(0, 0, 1, "uvu", True), (1, 0, 0, "uvu", True)],
    )
    wide = TensorProductConv(irreps_in1, irreps_in2, irreps_out, paths, backend="triton")
    assert not wide._runner.supported and "mul2" in wide._runner.fallback_reason and "mul2" in wide.fallback_reason
    assert wide._runner.impl_for("cuda") == "folded"
    with pytest.raises(NotImplementedError):
        TensorProductConv(f_in, edge, mid, ins, shared_weights=True, backend="triton")


def test_package_imports_without_triton():
    """The library (including the Triton backend package and dispatch) imports when triton cannot be imported; the
    backend is then unavailable and an explicit request fails clearly."""
    _float64_only()
    code = textwrap.dedent(
        """
        import sys
        sys.modules["triton"] = None  # any "import triton" raises ImportError
        import importlib.util
        real_find_spec = importlib.util.find_spec
        importlib.util.find_spec = lambda name, *a: None if name == "triton" else real_find_spec(name, *a)
        import te3nn
        from te3nn import o3
        from te3nn.kernels import dispatch
        import te3nn.kernels.backends.triton as tb
        from te3nn.kernels.backends.triton import codegen, launch, runner
        assert not tb.is_available() and "triton" not in dispatch.available_backends()
        assert dispatch.resolve_backend("auto") == "folded"
        try:
            o3.TensorProductConv("2x0ee", "1x0ee", "2x0ee", [(0, 0, 0, "uvu", True)], backend="triton")
        except RuntimeError as e:
            assert "not available" in str(e)
        else:
            raise AssertionError("expected RuntimeError")
        print("no-triton-ok")
        """
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, universal_newlines=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "no-triton-ok" in result.stdout


def test_ops_definitions():
    """The te3nn::sform_*_triton operators: schemas, and they run (folded) on CPU without the interpreter."""
    from te3nn.kernels.backends.triton import ops as tops

    assert tops.HAS_TRITON_OP
    schema = str(torch.ops.te3nn.sform_cd_triton.default._schema)
    assert "sform_cd_triton(Tensor g, Tensor x, Tensor y, Tensor w, Tensor src, Tensor dst" in schema
    assert schema.endswith("-> (Tensor, Tensor)")
    for name in ("a", "b", "c", "d"):
        assert "SymInt num_nodes, str problem, str variant) -> Tensor" in str(
            getattr(torch.ops.te3nn, f"sform_{name}_triton").default._schema
        )


def test_export_traces_the_triton_path_with_fake_cuda_tensors(tmp_path):
    """Without a GPU: export the triton convolution with fake CUDA inputs (non-strict and strict/dynamo, static and
    dynamic shapes). The graph computes the CSR with traceable operations and keeps ``te3nn.sform_a_triton``; the
    operator's fake implementation runs the launch code (tables, kernel loading, ``wrap_triton``). Decomposition and
    the backward need a CUDA build of torch and are covered by ``triton_gpu_test.py``."""
    _float64_only()
    code = textwrap.dedent(
        """
        import sys
        import torch
        from torch._subclasses.fake_tensor import FakeTensorMode
        from te3nn.kernels.backends.triton import launch
        from te3nn.o3._tensor_product._conv import TensorProductConv
        sys.path.insert(0, sys.argv[1])
        from _problems import default_dtype, spingnn_soc_tps

        f_in, edge, mid, ins = spingnn_soc_tps(num_features=1, lmax=1)[1]
        with default_dtype(torch.float64):
            conv = TensorProductConv(f_in, edge, mid, ins, backend="triton", edge_scale=0.5)

        class Forward(torch.nn.Module):
            def __init__(self, conv):
                super().__init__()
                self.conv = conv

            def forward(self, x, y, w, src, dst):
                return self.conv(x, y, w, src, dst)

        with FakeTensorMode(allow_non_fake_inputs=True):
            args = (
                torch.empty(5, conv.irreps_in1.dim, device="cuda"),
                torch.empty(9, conv.irreps_in2.dim, device="cuda"),
                torch.empty(9, conv.weight_numel, device="cuda"),
                torch.zeros(9, dtype=torch.int64, device="cuda"),
                torch.zeros(9, dtype=torch.int64, device="cuda"),
            )
        nodes, edges = torch.export.Dim("nodes", min=2), torch.export.Dim("edges", min=2)
        for strict in (False, True):
            for dynamic in (None, ({0: nodes}, {0: edges}, {0: edges}, {0: edges}, {0: edges})):
                ep = torch.export.export(Forward(conv), args, strict=strict, dynamic_shapes=dynamic)
                targets = [str(n.target) for n in ep.graph.nodes if n.op == "call_function"]
                assert targets.count("te3nn.sform_a_triton.default") == 1, targets
                assert "aten.sort.stable" in targets and "aten.searchsorted.Tensor" in targets, targets
                assert conv.last_impl == "triton"
                (node,) = [n for n in ep.graph.nodes if str(n.target) == "te3nn.sform_a_triton.default"]
                assert node.args[-1] == launch.variant(conv._runner.problem) and node.args[-2] == conv._runner.problem
        # another configuration: another variant in the exported graph (and hence in every compile-cache key)
        launch.set_config(launch.TritonConfig(block_edges=4), problem=conv._runner.problem)
        ep = torch.export.export(Forward(conv), args)
        (node,) = [n for n in ep.graph.nodes if str(n.target) == "te3nn.sform_a_triton.default"]
        assert node.args[-1].startswith("be=4,") and node.args[-1] == launch.variant(conv._runner.problem)
        print("fake-export-ok")
        """
    )
    env = dict(os.environ, TE3NN_CACHE_DIR=str(tmp_path / "kernels"))
    env.pop("TRITON_INTERPRET", None)
    here = os.path.dirname(os.path.abspath(__file__))
    result = subprocess.run(
        [sys.executable, "-c", code, here], capture_output=True, universal_newlines=True, timeout=300, env=env
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "fake-export-ok" in result.stdout


@pytest.mark.parametrize("op", ("a", "b", "cd"))
def test_blackwell_high_degree_table_tile_guard(op):
    body = codegen.Body(3, 9, 7, ((0, 0, 0, 1.0),))
    # An old tuning cache or an explicit foreign architecture table cannot
    # reintroduce the LLVM-crashing wide tile on a physical Blackwell device.
    cfg = launch.TritonConfig(block_edges=32, block_channels=128, cd_block_channels=128, arch="sm_89")
    assert launch.tiles(op, torch.get_default_dtype(), body, 320, cfg, arch="sm_120")[:2] == (1, 32)
    assert launch.tiles(op, torch.get_default_dtype(), body, 320, cfg, arch="sm_89")[0] > 1


def test_runner_bound_launch_follows_variant_and_graph_order(monkeypatch):
    from te3nn.kernels.backends.triton import merged

    monkeypatch.setenv("TE3NN_TRITON_AUTOTUNE", "0")
    spec = spingnn_soc_tps(num_features=2, lmax=1)[0]
    runner = TensorProductConv(*spec, backend="triton")._runner
    device = torch.device("cpu")
    args = (device, torch.get_default_dtype(), 8, 4)
    key = runner.problem
    original = runner._bind_a(*args, False)
    assert runner._bind_a(*args, False) is original
    ordered = runner._bind_a(*args, True)
    assert ordered[2] is not original[2]
    try:
        launch.set_config(launch.TritonConfig(block_edges=1), key)
        configured = runner._bind_a(*args, True)
        assert configured[0] != ordered[0]
        merged.set_merge(merged.MergePolicy(enabled=False), key)
        unmerged = runner._bind_a(*args, True)
        assert unmerged[0] != configured[0]
        assert runner._bind_a(*args, True) is unmerged
    finally:
        merged.set_merge(None, key)
        launch.set_config(None, key)
    assert runner._bind_a(*args, False)[0] == original[0]
