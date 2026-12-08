"""CPU and interpreter contracts of the standalone Triton tensor product."""

import importlib.util
import os

import pytest
import torch

from te3nn import o3
from te3nn.kernels.tp_ir import decode_problem, lower_tensor_product

from _problems import default_dtype, derivative_chain, interaction_tp_spec, relerr, spingnn_soc_tps


TOLERANCES = {
    torch.float32: {"rtol": 1.3e-6, "atol": 1e-5},
    torch.float64: {"rtol": 1e-9, "atol": 1e-10},
}


def make_products(mode, shared, dtype, device="cpu", *, internal=False):
    """Unequal input irrep dimensions, multiple paths per output, and an unreachable output block."""
    left = o3.Irreps("3x0ee + 3x1oo + 3x1ee")
    right = o3.Irreps("2x0ee + 2x1oo + 2x1ee")
    output = o3.Irreps("3x0ee + 3x1oo + 3x1ee + 1x2eo")
    paths = [
        (i, j, k, mode, True, (i + j + k + 2) / 5)
        for i, (_, a) in enumerate(left)
        for j, (_, b) in enumerate(right)
        for k, (_, c) in enumerate(output)
        if c in a * b
    ]
    with default_dtype(dtype):
        products = tuple(
            o3.TensorProduct(left, right, output, paths, shared_weights=shared, internal_weights=internal, backend=backend).to(
                device=device, dtype=dtype
            )
            for backend in ("codegen", "triton")
        )
    return products


def make_inputs(tp, dtype, device="cpu", batch=7):
    generator = torch.Generator(device="cpu").manual_seed(2709)
    shapes = [(batch, irreps.dim) for irreps in (tp.irreps_in1, tp.irreps_in2)]
    shapes.append((tp.weight_numel,) if tp.shared_weights else (batch, tp.weight_numel))
    return tuple(torch.randn(shape, dtype=dtype, generator=generator).to(device) / 3 for shape in shapes)


def check_derivatives(expected, actual, dtype):
    assert len(expected) == len(actual)
    for wanted, got in zip(expected, actual):
        torch.testing.assert_close(got, wanted, **TOLERANCES[dtype])
        if dtype == torch.float64:
            assert relerr(got, wanted) <= 1e-12


@pytest.mark.parametrize("mode", ("uvu", "uvw"))
@pytest.mark.parametrize("shared,internal", ((True, True), (True, False), (False, False)))
def test_standalone_native_layout_and_strict_state_dict(mode, shared, internal):
    codegen, triton = make_products(mode, shared, torch.float64, internal=internal)
    ir = lower_tensor_product(triton)
    assert decode_problem(ir.problem) == ir
    assert ir.weight_numel == triton.weight_numel == codegen.weight_numel
    assert ir.shared_weights == triton.shared_weights == shared
    assert triton.internal_weights == codegen.internal_weights == internal
    assert triton.state_dict().keys() == codegen.state_dict().keys()
    codegen.load_state_dict(triton.state_dict(), strict=True)
    triton.load_state_dict(codegen.state_dict(), strict=True)
    for name, expected in codegen.state_dict().items():
        assert torch.equal(triton.state_dict()[name], expected)
    x, y, w = make_inputs(codegen, torch.float64)
    w = None if internal else w
    scripted_codegen, scripted_triton = (torch.jit.script(module) for module in (codegen, triton))
    assert torch.equal(scripted_codegen(x, y, w), scripted_triton(x, y, w))


def test_default_backend_retains_existing_unweighted_mode():
    tp = o3.TensorProduct("2x0ee", "2x0ee", "2x0ee", [(0, 0, 0, "uuu", False)])
    assert tp.backend == "codegen"
    x, y = torch.randn(11, 2), torch.randn(11, 2)
    assert torch.equal(tp(x, y), torch.jit.script(tp)(x, y))
    torch.testing.assert_close(tp(x, y), x * y)
    weighted = o3.TensorProduct("2x0ee", "1x0ee", "2x0ee", [(0, 0, 0, "uvu", True)])
    expected = "triton" if importlib.util.find_spec("triton") is not None else "codegen"
    assert weighted.backend == expected


@pytest.mark.parametrize("case", ("soc", "cg_nonzeros"))
def test_standalone_auto_skips_large_problems(monkeypatch, case):
    from te3nn.kernels.backends.triton import is_available, tp_runner

    if not is_available():
        pytest.skip("the Triton backend is unavailable")
    prepared = []
    monkeypatch.setattr(tp_runner, "prepare", prepared.append)
    spec = spingnn_soc_tps(16, 2)[1] if case == "soc" else ("3e", "3e", "3e", [(0, 0, 0, "uvu", True)] * 64)
    automatic = o3.TensorProduct(*spec, shared_weights=False, internal_weights=False, backend="auto")
    assert automatic.backend == "codegen" and not automatic._triton_problem
    assert not prepared
    explicit = o3.TensorProduct(*spec, shared_weights=False, internal_weights=False, backend="triton")
    assert explicit.backend == "triton" and prepared[0].problem == explicit._triton_problem
    assert len(prepared[0].paths) == (211 if case == "soc" else 64)
    assert sum(len(path.cg_nonzeros) for path in prepared[0].paths) > 1024


@pytest.mark.parametrize("mode", ("uvu", "uvw"))
@pytest.mark.parametrize("shared_weights", (True, False))
def test_standalone_auto_keeps_standard_lmax3(mode, shared_weights):
    from te3nn.kernels.backends.triton import is_available

    if not is_available():
        pytest.skip("the Triton backend is unavailable")
    edge = o3.Irreps.spherical_harmonics(3)
    features = o3.Irreps([(4, ir) for _, ir in edge])
    left, right, out, instructions = interaction_tp_spec(features, edge, features)
    paths = [(i, j, k, mode, True) for i, j, k, _, _ in instructions]
    tp = o3.TensorProduct(left, right, out, paths, shared_weights=shared_weights, backend="auto")
    assert len(paths) == 23 and tp.backend == "triton" and tp._triton_problem


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1", reason="the interpreter has a separate native test")
def test_triton_cpu_fallback_matches_codegen_with_broadcasted_weights():
    codegen, triton = make_products("uvw", False, torch.float64)
    x, y, w = make_inputs(codegen, torch.float64)
    for weights in (w[:1], w.T.contiguous().T):
        assert torch.equal(triton(x, y, weights), codegen(x, y, weights))
        assert triton.last_impl == "codegen"


@pytest.mark.skipif(not hasattr(torch, "func"), reason="torch.func is unavailable")
@pytest.mark.parametrize("mode,shared", (("uvu", False), ("uvw", True)))
def test_functorch_fallback_matches_codegen(monkeypatch, mode, shared):
    from te3nn.kernels.backends.triton import is_available, tp_runner

    if not is_available():
        pytest.skip("the Triton backend is unavailable")
    # Keep the CPU backend eligible so it cannot mask an absent transform check.
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    codegen, triton = make_products(mode, shared, torch.float64)
    x, y, w = make_inputs(codegen, torch.float64, batch=2)
    assert tp_runner.unsupported_reason(x, y, w, shared_weights=shared) is None

    jacobian = torch.func.jacrev(triton, argnums=(0, 1, 2))(x, y, w)
    check_derivatives(torch.func.jacrev(codegen, argnums=(0, 1, 2))(x, y, w), jacobian, torch.float64)
    assert triton.last_impl == "codegen" and "functorch" in triton.fallback_reason

    # The mapped axis is additional to the required per-sample weight batch axis.
    batch_dims = (0, 0, None if shared else 0)
    batched = (x[:, None], y[:, None], w if shared else w[:, None])
    expected = torch.func.vmap(codegen, in_dims=batch_dims)(*batched)
    actual = torch.func.vmap(triton, in_dims=batch_dims)(*batched)
    torch.testing.assert_close(actual, expected, **TOLERANCES[torch.float64])
    assert triton.last_impl == "codegen" and "functorch" in triton.fallback_reason


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1" or importlib.util.find_spec("triton") is None,
    reason="needs TRITON_INTERPRET=1 set before importing Triton",
)
@pytest.mark.parametrize("mode,shared", (("uvu", False), ("uvw", True)))
def test_cpu_interpreter_derivative_closure(mode, shared):
    codegen, triton = make_products(mode, shared, torch.float64)
    operands = make_inputs(codegen, torch.float64, batch=5)
    check_derivatives(derivative_chain(codegen, *operands), derivative_chain(triton, *operands), torch.float64)
    assert triton.last_impl == "interpreter"


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("dtype,schedule", ((torch.float32, "1"), (torch.float64, "1"), (torch.float64, "register")))
def test_unshared_uvw_weight_tiles_with_tails(device, dtype, schedule, monkeypatch):
    from te3nn.kernels.backends.triton import is_available, tp_launch

    if not is_available():
        pytest.skip("Triton standalone operators are unavailable")
    interpreted = os.environ.get("TRITON_INTERPRET") == "1"
    if device == "cpu" and not interpreted:
        pytest.skip("needs TRITON_INTERPRET=1 set before importing Triton")
    if device == "cuda":
        if interpreted or not torch.cuda.is_available():
            pytest.skip("needs native CUDA Triton")
        supported, reason = tp_launch.device_support(torch.device(device, torch.cuda.current_device()))
        if not supported:
            pytest.skip(reason)
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(tp_launch, "_UVW_TILED", schedule)

    if schedule == "register":
        # Exercise both contraction orders, a partial W tile, and a partial batch tile.
        problem = ("7x0e + 7x1o", "1x1o", "32x1o + 33x0e", [(0, 0, 0, "uvw", True), (1, 0, 1, "uvw", True, 0.6)])
    else:
        problem = ("7x1o", "3x1o", "67x2e + 64x0e", [(0, 0, 0, "uvw", True), (0, 0, 1, "uvw", True, 0.6)])
    with default_dtype(dtype):
        codegen, triton = (
            o3.TensorProduct(
                *problem,
                backend=backend,
                shared_weights=False,
                internal_weights=False,
            ).to(device=device)
            for backend in ("codegen", "triton")
        )
    operands = make_inputs(codegen, dtype, device, batch=2)
    ir = lower_tensor_product(triton)
    assert tp_launch._plan("d", ir.problem, dtype, interpreted, uvw_schedule=schedule).kind == "uvw-weight"
    if schedule == "register":
        assert tp_launch._plan("a", ir.problem, dtype, interpreted, uvw_schedule=schedule).kind == "uvw-register"
        assert tp_launch._plan("c", ir.problem, dtype, interpreted, uvw_schedule=schedule).kind == "uvw-second-register"
        monkeypatch.setattr(tp_launch, "_UVW_TILED", "auto")
        assert tp_launch._uvw_schedule(ir, dtype, False) == "register"
        assert tp_launch._uvw_schedule(ir, dtype, True) == "0"
        assert tp_launch._uvw_schedule(ir, torch.float32, False) == "0"
        monkeypatch.setattr(tp_launch, "_UVW_TILED", schedule)

    def derivatives(module):
        x, y, w = (operand.detach().requires_grad_() for operand in operands)
        out = module(x, y, w)
        first = torch.autograd.grad(out.tanh().sum(), (x, y, w), create_graph=True)
        second = torch.autograd.grad(sum(grad.square().sum() for grad in first), (x, y, w))
        return (out, *first, *second)

    expected = derivatives(codegen)
    actual = derivatives(triton)
    assert triton.last_impl == ("interpreter" if interpreted else "triton")
    check_derivatives(expected, actual, dtype)
    for first, repeat in zip(actual, derivatives(triton)):
        assert torch.equal(first.contiguous().view(torch.uint8), repeat.contiguous().view(torch.uint8))


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1" or importlib.util.find_spec("triton") is None,
    reason="needs TRITON_INTERPRET=1 set before importing Triton",
)
def test_cpu_interpreter_combined_adjoint_preserves_fourth_mixed_derivatives():
    with default_dtype(torch.float64):
        codegen, triton = (
            o3.TensorProduct(
                "1x0e", "1x0e", "1x0e", [(0, 0, 0, "uvu", True)], internal_weights=False, shared_weights=True, backend=b
            )
            for b in ("codegen", "triton")
        )
    operands = make_inputs(codegen, torch.float64, batch=3)

    def derivatives(module):
        x, y, w = (value.detach().requires_grad_() for value in operands)
        out = module(x, y, w)
        values = (out,)
        objective = out.square().sum()
        for index in range(4):
            grad = torch.autograd.grad(objective, (x, y, w), create_graph=index < 3)
            values += grad
            objective = sum(value.sum() for value in grad)
        return values

    check_derivatives(derivatives(codegen), derivatives(triton), torch.float64)


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") == "1" or importlib.util.find_spec("triton") is None,
    reason="torch.export requires the compiled Triton kernel wrapper",
)
def test_export_with_fake_cuda_tensors_and_dynamic_batch():
    from torch._subclasses.fake_tensor import FakeTensorMode

    _, triton = make_products("uvw", False, torch.float64)
    with FakeTensorMode():
        operands = (
            torch.empty(7, triton.irreps_in1.dim, device="cuda", dtype=torch.float64),
            torch.empty(7, triton.irreps_in2.dim, device="cuda", dtype=torch.float64),
            torch.empty(7, triton.weight_numel, device="cuda", dtype=torch.float64),
        )
    batch = torch.export.Dim("batch", min=2)
    exported = torch.export.export(triton, operands, dynamic_shapes=({0: batch}, {0: batch}, {0: batch}), strict=True)
    native = [node for node in exported.graph.nodes if str(node.target) == "te3nn.tp_triton.default"]
    assert len(native) == 1 and native[0].args[-1] == 0


def test_meta_device_init_does_not_poison_wigner_cache():
    """Constructing default TensorProduct under ``torch.device('meta')`` or ``torch.inference_mode()`` must not crash
    or poison the process-global Wigner/CG LRU caches."""
    from te3nn.o3 import _wigner

    _wigner._so3_clebsch_gordan.cache_clear()
    _wigner._su2_clebsch_gordan.cache_clear()
    with torch.device("meta"):
        meta_l1 = o3.FullyConnectedTensorProduct("2x0e + 1x1o", "1x0e + 1x1o", "2x0e + 1x1o")
        meta_l2 = o3.FullyConnectedTensorProduct("2x0e + 1x1o + 1x2e", "1x0e + 1x1o", "2x0e + 1x1o + 1x2e")
        assert meta_l1.weight.device.type == "meta"
        assert meta_l2.weight.device.type == "meta"
        assert all(buf.device.type == "meta" for buf in meta_l2.buffers())

    for degrees in ((0, 0, 0), (1, 1, 0), (1, 1, 1), (1, 1, 2)):
        so3_cg = _wigner._so3_clebsch_gordan(*degrees)
        su2_cg = _wigner._su2_clebsch_gordan(*degrees)
        assert so3_cg.device.type == "cpu" and not so3_cg.is_inference()
        assert su2_cg.device.type == "cpu" and not su2_cg.is_inference()

    cpu_tp = o3.FullyConnectedTensorProduct("2x0e + 1x1o + 1x2e", "1x0e + 1x1o", "2x0e + 1x1o + 1x2e")
    x = torch.randn(3, cpu_tp.irreps_in1.dim)
    y = torch.randn(3, cpu_tp.irreps_in2.dim)
    out = cpu_tp(x, y)
    assert out.shape == (3, cpu_tp.irreps_out.dim) and out.device.type == "cpu"

    _wigner._so3_clebsch_gordan.cache_clear()
    _wigner._su2_clebsch_gordan.cache_clear()
    with torch.inference_mode():
        _ = o3.wigner_3j(1, 1, 2)
    assert not _wigner._so3_clebsch_gordan(1, 1, 2).is_inference()
    assert not _wigner._su2_clebsch_gordan(1, 1, 2).is_inference()


def test_bound_forward_observer_reads_final_launcher_weight(monkeypatch):
    from functools import lru_cache
    from types import SimpleNamespace

    knobs = pytest.importorskip("triton").knobs
    from tp_triton_gpu_test import _observe_bound_forward

    source = torch.empty(3)
    final = []
    observed_weights, launched_names = [], []

    def final_launcher(name, grid, args, state=None):
        launched_names.append(name.split("_")[2])
        if name.split("_")[2] == "a":
            assert args[2].data_ptr() == final[-1].data_ptr()

    class FakeLaunch:
        def __init__(self, name):
            self.name = name

        def __call__(self, grid, args, state=None):
            final_launcher(self.name, grid, args, state)

    fake = SimpleNamespace()

    def prepare(kernel, *args):
        return FakeLaunch(kernel.__name__)

    fake._prepared = prepare

    @lru_cache(maxsize=4)
    def bind(*args):
        def forward(x, y, weight):
            class Metadata:
                def get(self):
                    return {"name": "te3nn_tp_a_probe"}

            knobs.runtime.launch_enter_hook(Metadata())
            cloned_weight = weight.clone()
            final.append(cloned_weight)
            fake._prepared(SimpleNamespace(__name__="te3nn_tp_a_probe"))(1, (x, y, cloned_weight, torch.empty(1)))
            return x

        return forward

    fake.bind_forward = bind

    _observe_bound_forward(monkeypatch, fake, lambda weight: observed_weights.append(weight.data_ptr()))
    fake.bind_forward()(torch.empty(1), torch.empty(1), source)
    for partial in ("b", "c", "d"):
        fake._prepared(SimpleNamespace(__name__=f"te3nn_tp_{partial}_probe"))(
            1, (torch.empty(1), torch.empty(1), source, torch.empty(1))
        )
    assert launched_names == ["a", "b", "c", "d"]
    assert observed_weights == [final[0].data_ptr()]
    assert observed_weights[0] != source.data_ptr()
