"""Public names of the v2 P1 additions, lazy import of the kernel layer, and `TensorProductConv` backend resolution
for (l, p, t) irreps (unchanged; ``backend="folded"`` only skips the einsum optimization of the front end, checkpoints
stay interchangeable)."""
import copy
import importlib
import io
import pickle
import subprocess
import sys
import textwrap

import pytest
import torch

from te3nn import get_optimization_defaults, nn, o3
from te3nn.kernels import dispatch
from te3nn.kernels.ir import lower_tensor_product

from _problems import default_dtype, relerr, spingnn_soc_tps

O3_NAMES = {
    "TensorProductConv": "te3nn.o3._tensor_product._conv",
    "DIrrep": "te3nn.o3._decoupled",
    "DIrreps": "te3nn.o3._decoupled",
    "DecoupledTensorProduct": "te3nn.o3._decoupled",
    "FullyConnectedDecoupledTensorProduct": "te3nn.o3._decoupled",
    "DecoupledLinear": "te3nn.o3._decoupled",
    "Couple": "te3nn.o3._decoupled",
    "decoupled_clebsch_gordan": "te3nn.o3._decoupled",
    "BipolarSphericalHarmonics": "te3nn.o3._bipolar",
    "bipolar_spherical_harmonics": "te3nn.o3._bipolar",
}
NN_NAMES = {"DecoupledGate": "te3nn.nn._decoupled_gate"}


def test_public_names():
    for module, names in ((o3, O3_NAMES), (nn, NN_NAMES)):
        for name, origin in names.items():
            assert getattr(module, name) is getattr(importlib.import_module(origin), name), name
            assert name in module.__all__, name
        assert len(set(module.__all__)) == len(module.__all__)
    assert "TensorProductConv" in dir(o3)
    # every name of __all__ resolves (the star import also loads listed subpackages such as te3nn.o3.irrep)
    namespace = {}
    exec("from te3nn.o3 import *\nfrom te3nn.nn import *", namespace)
    assert set(o3.__all__) | set(nn.__all__) <= set(namespace)
    with pytest.raises(AttributeError):
        o3.TensorProductConvolution


def test_import_is_lazy_and_acyclic():
    """``import te3nn`` does not load the kernel layer (its custom operators cost ~0.1 s); every import order works."""
    if torch.get_default_dtype() != torch.float64:
        pytest.skip("dtype-independent check (runs in the float64 session)")
    checks = textwrap.dedent(
        """
        from te3nn import o3, nn, kernels
        from te3nn.o3 import TensorProductConv
        from te3nn.nn import DecoupledGate
        assert TensorProductConv is sys.modules["te3nn.o3._tensor_product._conv"].TensorProductConv
        print("import-ok")
        """
    )
    programs = [
        'import te3nn\nassert "te3nn.kernels" not in sys.modules, "import te3nn loaded the kernel layer"\n',
        "import te3nn.kernels.ops\n",  # kernel layer first
        "import te3nn.o3._tensor_product._conv\n",  # convolution module first
    ]
    for program in programs:
        result = subprocess.run(
            [sys.executable, "-c", "import sys\n" + program + checks],
            capture_output=True,
            universal_newlines=True,
            timeout=300,
        )
        assert result.returncode == 0, result.stderr[-2000:]
        assert "import-ok" in result.stdout


def _layer(layer=0):
    return spingnn_soc_tps(num_features=1, lmax=1)[layer]


def test_o3t_backend_resolution_defaults_to_fastest_native():
    f_in, edge, mid, ins = _layer()
    expected_auto = "triton" if "triton" in dispatch.available_backends() else "folded"
    auto = o3.TensorProductConv(f_in, edge, mid, ins)
    assert auto.backend == expected_auto and auto.requested_backend == "auto"
    assert isinstance(auto.tp, o3.TensorProduct)
    codegen = o3.TensorProductConv(f_in, edge, mid, ins, backend="codegen")
    folded = o3.TensorProductConv(f_in, edge, mid, ins, backend="folded")
    assert codegen.backend == "codegen" and isinstance(codegen._runner, dispatch.CodegenRunner)
    assert codegen.tp.backend == "codegen"
    assert codegen.tp._optimize_einsums == get_optimization_defaults()["optimize_einsums"]
    assert folded.tp._optimize_einsums is False
    assert folded.backend == "folded" and isinstance(folded._runner, dispatch.FoldedRunner)
    assert dispatch.AUTO_CANDIDATES == ("triton", "folded", "codegen")
    assert dispatch.resolve_backend("auto") == expected_auto
    # problems the kernel backends cannot run: "auto" falls back to codegen, an explicit "folded" raises
    uvw = [(0, 0, 0, "uvw", True)]
    assert o3.TensorProductConv("2x0ee", "1x0ee", "3x0ee", uvw).backend == "codegen"
    with pytest.raises(NotImplementedError):
        o3.TensorProductConv("2x0ee", "1x0ee", "3x0ee", uvw, backend="folded")
    with pytest.raises(NotImplementedError):
        o3.TensorProductConv(f_in, edge, mid, ins, shared_weights=True, backend="folded")
    with pytest.raises(ValueError):
        o3.TensorProductConv(f_in, edge, mid, ins, backend="no-such-backend")


def _graph_inputs(conv, seed=0):
    src, dst = torch.tensor([0, 3, 1, 1, 2, 0]), torch.tensor([1, 1, 0, 2, 3, 3])
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(4, conv.irreps_in1.dim, generator=gen, dtype=torch.float64)
    y = torch.randn(6, conv.irreps_in2.dim, generator=gen, dtype=torch.float64)
    w = torch.randn(6, conv.weight_numel, generator=gen, dtype=torch.float64)
    return x, y, w, src, dst


def test_folded_front_end_checkpoints_are_interchangeable():
    """``backend="folded"``: the front end is generated without einsum optimization (it is never evaluated) and is
    otherwise identical to the codegen one: instructions with normalization, weight layout, lowered IR and state dict
    (including the ``wigner_3j`` constants of the generated code), so checkpoints load strictly in both directions."""
    f_in, edge, mid, ins = _layer(1)
    with default_dtype(torch.float64):
        codegen = o3.TensorProductConv(f_in, edge, mid, ins, backend="codegen", edge_scale=0.5)
        folded = o3.TensorProductConv(f_in, edge, mid, ins, backend="folded", edge_scale=0.5, chunk_size=3)
    assert codegen.tp._optimize_einsums and not folded.tp._optimize_einsums
    assert folded.instructions == codegen.instructions and folded.weight_numel == codegen.weight_numel
    sd_folded, sd_codegen = folded.state_dict(), codegen.state_dict()
    assert list(sd_folded) == list(sd_codegen) and any("_w3j_" in k for k in sd_codegen)
    assert all(sd_folded[k].dtype == sd_codegen[k].dtype and torch.equal(sd_folded[k], sd_codegen[k]) for k in sd_folded)
    assert lower_tensor_product(folded.tp).key == lower_tensor_product(codegen.tp).key
    x, y, w, src, dst = _graph_inputs(folded)
    out, expected = folded(x, y, w, src, dst), codegen(x, y, w, src, dst)
    assert relerr(out, expected) <= 1e-12
    assert relerr(folded.tp(x[src], y, w), codegen.tp(x[src], y, w)) <= 1e-12  # the front end itself still runs
    # strict loading in both directions; the outputs do not change
    folded.load_state_dict(sd_codegen, strict=True)
    codegen.load_state_dict(sd_folded, strict=True)
    assert torch.equal(folded(x, y, w, src, dst), out) and torch.equal(codegen(x, y, w, src, dst), expected)
    shared = o3.TensorProductConv.from_tensor_product(codegen.tp, backend="folded", edge_scale=0.5, chunk_size=3)
    assert shared.tp is codegen.tp and shared._runner.ir.key == folded._runner.ir.key
    assert torch.equal(shared(x, y, w, src, dst), out)
    for clone in (pickle.loads(pickle.dumps(folded)), copy.deepcopy(folded)):
        assert clone.backend == "folded" and torch.equal(clone(x, y, w, src, dst), out)


def test_plain_tensor_product_checkpoint_loads_strictly_into_folded():
    """A state dict saved from a codegen convolution around a plain `o3.TensorProduct` (default code generation, here
    with eight ``wigner_3j`` constants) loads with ``strict=True`` into a folded convolution of the same problem."""
    f_in, edge, mid, ins = spingnn_soc_tps(num_features=1, lmax=2)[1]
    with default_dtype(torch.float64):
        tp = o3.TensorProduct(f_in, edge, mid, ins, shared_weights=False, internal_weights=False)
        folded = o3.TensorProductConv(f_in, edge, mid, ins, backend="folded", chunk_size=4)
    reference = o3.TensorProductConv.from_tensor_product(tp, backend="codegen")
    buffer = io.BytesIO()
    torch.save(reference.state_dict(), buffer)
    buffer.seek(0)
    state = torch.load(buffer)
    assert sum("_w3j_" in k for k in state) == 8
    result = folded.load_state_dict(state, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    x, y, w, src, dst = _graph_inputs(folded, seed=1)
    assert relerr(folded(x, y, w, src, dst), reference(x, y, w, src, dst)) <= 1e-12
