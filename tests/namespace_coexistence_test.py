"""Namespace isolation and side-by-side coexistence tests for ``te3nn`` vs upstream ``e3nn``."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

import te3nn


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_te3nn_version_and_public_subpackages():
    """``te3nn`` exposes ``__version__ == '2.0.0'`` and all required public subpackages."""
    assert te3nn.__version__ == "2.0.0"

    pkg_root = Path(te3nn.__file__).resolve().parent
    assert pkg_root.name == "te3nn"

    for name in ("o3", "nn", "kernels", "io", "math", "util"):
        submod = getattr(te3nn, name)
        assert submod.__name__ == f"te3nn.{name}"
        submod_path = Path(submod.__file__).resolve()
        assert pkg_root in submod_path.parents, f"{submod.__name__} resolved outside {pkg_root}: {submod_path}"


def test_import_te3nn_is_lazy_and_never_touches_e3nn():
    """Importing ``te3nn`` in a clean interpreter keeps ``te3nn.kernels`` lazy and never loads ``e3nn``."""
    code = textwrap.dedent(
        """
        import sys
        import te3nn

        assert te3nn.__version__ == "2.0.0"
        assert "te3nn.kernels" not in sys.modules, "import te3nn eagerly loaded te3nn.kernels"
        assert "e3nn" not in sys.modules, "import te3nn touched sys.modules['e3nn']"
        assert not any(k == "e3nn" or k.startswith("e3nn.") for k in sys.modules)
        assert te3nn.kernels.__name__ == "te3nn.kernels"
        assert "e3nn" not in sys.modules
        print("OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "OK" in proc.stdout


def test_te3nn_exports_no_top_level_e3nn_package():
    """The ``te3nn`` source tree and distribution metadata expose no top-level ``e3nn`` package."""
    assert not (REPO_ROOT / "e3nn").exists(), "Legacy top-level e3nn/ directory still exists in repo root"

    try:
        from setuptools import find_packages

        found = find_packages(where=str(REPO_ROOT), include=["te3nn", "te3nn.*"])
        assert "te3nn" in found
        assert all(p == "te3nn" or p.startswith("te3nn.") for p in found)
        assert not any(p == "e3nn" or p.startswith("e3nn.") for p in found)
    except ImportError:
        pass

    try:
        dist = importlib.metadata.distribution("te3nn")
    except importlib.metadata.PackageNotFoundError:
        dist = None

    if dist is not None:
        assert dist.version == "2.0.0"
        top_level = dist.read_text("top_level.txt")
        if top_level is not None:
            tops = {line.strip() for line in top_level.splitlines() if line.strip()}
            assert "te3nn" in tops
            assert "e3nn" not in tops, f"te3nn distribution exports top-level e3nn: {tops}"
        if dist.files is not None:
            for f in dist.files:
                parts = Path(str(f)).parts
                assert not (parts and parts[0] == "e3nn"), f"te3nn distribution installs file under e3nn/: {f}"


@pytest.mark.parametrize("order", ["e3nn_first", "te3nn_first"])
def test_coexistence_with_synthetic_e3nn_subprocess(tmp_path, order):
    """``import e3nn`` and ``import te3nn`` remain fully isolated regardless of import order."""
    fake_pkg = tmp_path / "e3nn"
    fake_pkg.mkdir()
    (fake_pkg / "__init__.py").write_text(
        '__version__ = "0.5.0-synthetic"\nfrom . import o3\n',
        encoding="utf-8",
    )
    (fake_pkg / "o3.py").write_text(
        "class Irreps:\n"
        "    pass\n"
        "class TensorProduct:\n"
        "    pass\n"
        "class FullyConnectedTensorProduct:\n"
        "    pass\n",
        encoding="utf-8",
    )

    first_imports = "import e3nn; import te3nn" if order == "e3nn_first" else "import te3nn; import e3nn"
    code = textwrap.dedent(
        f"""
        import pathlib, sys
        {first_imports}

        assert e3nn.__version__ == "0.5.0-synthetic"
        assert te3nn.__version__ == "2.0.0"
        assert pathlib.Path(e3nn.__file__).resolve() != pathlib.Path(te3nn.__file__).resolve()
        assert e3nn.o3.Irreps is not te3nn.o3.Irreps
        assert e3nn.o3.TensorProduct is not te3nn.o3.TensorProduct
        assert e3nn.o3.FullyConnectedTensorProduct is not te3nn.o3.FullyConnectedTensorProduct

        e3nn_mods = {{id(m) for k, m in sys.modules.items() if (k == "e3nn" or k.startswith("e3nn.")) and m is not None}}
        te3nn_mods = {{id(m) for k, m in sys.modules.items() if (k == "te3nn" or k.startswith("te3nn.")) and m is not None}}
        assert e3nn_mods.isdisjoint(te3nn_mods)

        import torch
        tp = te3nn.o3.FullyConnectedTensorProduct("2x0e + 1x1o", "1x0e + 1x1o", "2x0e + 1x1o")
        out = tp(torch.randn(4, 5), torch.randn(4, 4))
        assert out.shape == (4, 5)
        print("COEXIST-SYNTH-OK")
        """
    )
    env = dict(os.environ)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(REPO_ROOT)] + ([prev_pp] if prev_pp else []))
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "COEXIST-SYNTH-OK" in proc.stdout


def test_coexistence_with_installed_upstream_e3nn():
    """Live side-by-side coexistence with real upstream ``e3nn`` in the same Python process."""
    if importlib.util.find_spec("e3nn") is None:
        pytest.skip("Upstream e3nn is not installed in this environment")

    import e3nn

    e3nn_file = Path(e3nn.__file__).resolve()
    te3nn_file = Path(te3nn.__file__).resolve()
    assert e3nn_file != te3nn_file
    assert e3nn_file.parent != te3nn_file.parent
    assert REPO_ROOT not in e3nn_file.parents, f"e3nn resolved inside T-e3nn repo: {e3nn_file}"

    # Distinct classes across both namespaces
    assert e3nn.o3.Irreps is not te3nn.o3.Irreps
    assert e3nn.o3.TensorProduct is not te3nn.o3.TensorProduct
    assert e3nn.o3.FullyConnectedTensorProduct is not te3nn.o3.FullyConnectedTensorProduct

    # Disjoint sys.modules entries
    e3nn_mods = {id(m) for k, m in sys.modules.items() if (k == "e3nn" or k.startswith("e3nn.")) and m is not None}
    te3nn_mods = {id(m) for k, m in sys.modules.items() if (k == "te3nn" or k.startswith("te3nn.")) and m is not None}
    assert e3nn_mods and te3nn_mods
    assert e3nn_mods.isdisjoint(te3nn_mods)

    # Identical forward + Torch JIT execution in both packages without collision
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.get_default_dtype()
    ir1, ir2, ir_out = "4x0e + 2x1o + 1x2e", "1x0e + 1x1o + 1x2e", "4x0e + 2x1o + 1x2e"
    tp_up = e3nn.o3.FullyConnectedTensorProduct(ir1, ir2, ir_out).to(device=device, dtype=dtype)
    tp_te = te3nn.o3.FullyConnectedTensorProduct(ir1, ir2, ir_out).to(device=device, dtype=dtype)
    tp_te.load_state_dict(tp_up.state_dict())

    gen = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(16, te3nn.o3.Irreps(ir1).dim, generator=gen, dtype=dtype).to(device)
    y = torch.randn(16, te3nn.o3.Irreps(ir2).dim, generator=gen, dtype=dtype).to(device)
    out_up = tp_up(x, y)
    out_te = tp_te(x, y)
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    assert torch.allclose(out_up, out_te, atol=tol, rtol=tol)

    # Torch JIT compilation in both packages in the same process
    jit_up = e3nn.util.jit.compile(tp_up)
    jit_te = te3nn.util.jit.compile(tp_te)
    assert torch.allclose(jit_up(x, y), jit_te(x, y), atol=tol, rtol=tol)

    # Native S-form TensorProductConv (Triton on CUDA sm>=80, folded on CPU) with zero op/kernel collision
    in1 = te3nn.o3.Irreps("4x0ee + 4x1oe + 4x1eo")
    in2 = te3nn.o3.Irreps("1x0ee + 1x1oe")
    out_blocks, ins = [], []
    for i1, (m1, r1) in enumerate(in1):
        for i2, (_, r2) in enumerate(in2):
            for r3 in r1 * r2:
                if r3.l <= 1:
                    ins.append((i1, i2, len(out_blocks), "uvu", True))
                    out_blocks.append((m1, r3))
    out_ir, perm, _ = te3nn.o3.Irreps(out_blocks).sort()
    ins = [(a, b, perm[c], mode, hw) for a, b, c, mode, hw in ins]

    conv = te3nn.o3.TensorProductConv(in1, in2, out_ir, ins, shared_weights=False, backend="auto").to(
        device=device, dtype=dtype
    )
    src = torch.randint(0, 8, (24,), generator=gen).to(device)
    dst = torch.randint(0, 8, (24,), generator=gen).to(device)
    graph = te3nn.kernels.Graph(src, dst, 8)
    xc = torch.randn(8, in1.dim, generator=gen, dtype=dtype).to(device)
    yc = torch.randn(24, in2.dim, generator=gen, dtype=dtype).to(device)
    wc = torch.randn(24, conv.weight_numel, generator=gen, dtype=dtype).to(device)
    out_conv = conv(xc, yc, wc, graph=graph)
    assert out_conv.shape == (8, out_ir.dim)
    assert torch.isfinite(out_conv).all()
