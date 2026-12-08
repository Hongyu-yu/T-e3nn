<div align="center">

# T-e3nn

### Pure-Triton, Unified Magnetic-Symmetry & Accelerated Equivariant Tensor Library for PyTorch

[![CI](https://github.com/Hongyu-yu/T-e3nn/actions/workflows/tests.yml/badge.svg)](https://github.com/Hongyu-yu/T-e3nn/actions/workflows/tests.yml)
[![PRB 2024 (SpinGNN++)](https://img.shields.io/badge/PRB%202024-SpinGNN%2B%2B-blue)](https://link.aps.org/doi/10.1103/PhysRevB.110.104427)
[![PyTorch 2.11+](https://img.shields.io/badge/PyTorch-2.11%2B-ee4c2c)](https://pytorch.org/)
[![Triton 3.6](https://img.shields.io/badge/Triton-3.6-76b900)](https://triton-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[**Quickstart**](docs/guide/quickstart.md) · [**Magnetic Symmetry**](docs/guide/magnetic_symmetry.md) · [**Performance & Deployment**](docs/guide/performance_and_deployment.md) · [**Agent Skill**](skills/te3nn/SKILL.md) · [**Install**](INSTALL.md) · [**Changelog**](ChangeLog.md) · [**Cite**](CITATION.bib)

</div>

---

**T-e3nn** (`pip` distribution `te3nn==2.0.0`, `import te3nn`) is a pure-Python + Triton equivariant tensor-product and graph-convolution library for atomistic machine learning, interatomic potentials, electronic-structure Hamiltonians, and magnetic materials.

It follows the familiar [`e3nn`](https://github.com/e3nn/e3nn) API and `state_dict` conventions while living in its own `te3nn` namespace—so you can install and import `te3nn` side-by-side with upstream `e3nn` in the same Python environment with zero conflicts.

## Key Features

- **Zero-Build Native Triton Acceleration** — Default `backend="auto"` runs compiled **Triton S-form kernels** on NVIDIA `sm>=80` GPUs (no C++/CUDA extension compilation required), with transparent pure-PyTorch `folded`/`codegen` fallback on V100 (`sm_70`) and CPU.
- **Exact Precision & Arbitrary-Order Autograd** — Bitwise-deterministic native convolutions (zero atomics), strict IEEE FP32/FP64 (TF32 disabled), and closed higher-order `torch.autograd` derivatives ($o_0$–$o_3+$) for conservative forces, stresses, phonons, and spin torques.
- **Unified Three-Regime Magnetic Symmetry** — Supports standard non-magnetic $O(3)$, spin-orbit-coupled $O(3)\times\mathbb{Z}_2^T$ (with collinear-safe polynomial `BipolarSphericalHarmonics`), and decoupled non-SOC $O(3)_{\mathrm{lat}}\times O(3)_{\mathrm{spin}}$ (`DIrreps`), connected by parameter-free orthogonal `o3.Couple` for hybrid potentials.
- **Memory Fusions & 10M+ Atom Single-GPU Scaling** — Opt-in radial/linear tail fusions (**M3/M4**), paged streaming conservative forces (**M5**, scaling to **24M atoms on H100** and **32M atoms on H200**), full-model hot operators (`IndexedLinear`, grouped `Linear`, fused `Gate`, `spherical_harmonics_batched`), `torch.compile(fullgraph=True)`, AOTInductor (`.pt2`), and CUDA Graph replay.

---

## Unified Symmetry Regimes at a Glance

| Regime | Symmetry Group | Irrep Syntax | Core Operators | Native Triton Fast Path |
| :--- | :--- | :--- | :--- | :--- |
| **Non-Magnetic** | $O(3)$ | `"16x0e + 16x1o + 16x2e"` | `o3.TensorProductConv`, `o3.TensorProduct`, `o3.Linear`, `nn.Gate` | Static S-form conv & standalone TP (`uvu`/`uvw`, $o_0$–$o_3+$) |
| **Magnetic SOC** | $O(3)\times\mathbb{Z}_2^T$ | `"8x0ee + 8x1eo + 8x1oe"` | `(l, p, t)` irreps, R1–R5 T-odd activation guards, `o3.BipolarSphericalHarmonics` | Label-erased native Triton with `0.0` time-reversal error |
| **Decoupled Non-SOC** | $O(3)_{\mathrm{lat}}\times O(3)_{\mathrm{spin}}$ | `"8x0e\|0e + 8x0e\|1o + 8x1o\|1o"` | `o3.DIrreps`, `o3.DecoupledTensorProduct`, `o3.DecoupledLinear`, `nn.DecoupledGate` | Factorized lattice-then-spin dual-factor `(y_lat, y_spin)` kernels |
| **Hybrid (Non-SOC + SOC)** | $O(3)_{\mathrm{lat}}\times O(3)_{\mathrm{spin}} \to O(3)\times\mathbb{Z}_2^T$ | `o3.Couple(ir_out, jmax=2)` | Parameter-free orthogonal Clebsch–Gordan coupling + zero-init perturbative SOC readout | Exact `0.0` epoch-0 SOC leakage with non-zero SOC gradient |

---

## Performance Highlights

Geometric-mean speedups over matched workloads (reference time / T-e3nn time) against official PyPI `e3nn==0.5.0`, OpenEquivariance (`oeq` 0.7.0, deterministic), and LunaEquivariance (`luna` 0.2.0, atomics + fast math):

| Workload | Headline Result | Hardware |
| :--- | :--- | :--- |
| **Non-Magnetic Graph Convolution** | **55.25×** vs upstream `e3nn` · **3.09×** vs OEq · **0.826×** vs Luna | H100 (80 GB) |
| **Non-Magnetic Graph Convolution** | **51.13×** vs upstream `e3nn` · **3.61×** vs OEq · **0.808×** vs Luna | H200 (141 GB) |
| **End-to-End Non-Magnetic MLIP** | **1.70×** vs upstream `e3nn` · **1.099×** vs OEq · **1.071×** vs Luna | H100 (80 GB) |
| **Decoupled Non-SOC Convolution** | **1.538×** faster than expanded Kronecker (`W3_dual` over 34 pairs, lower peak VRAM on 34/34) | H100 (80 GB) |
| **Native FP64 Magnetic SOC** | **`0.0`** observed time-reversal error, `0` spills / `0` atomics / `0 B` SMEM (`o0`–`o3`) | H100 (80 GB) |
| **Single-GPU Streaming Forces (M5)** | **≥ 24M atoms** on H100 (**158.1×** upstream) · **≥ 32M atoms** on H200 (**118.8×** upstream) | H100 / H200 |

<details>
<summary><b>Benchmark methodology, consumer GPU numbers & detailed scope</b></summary>

- **H100 (80 GB) non-magnetic convolution**: 36 core cells (upstream completed 35 and OOM'd on C4 FP64 `o3`). Three separate historical C8/OMat-768 cells give 73.17× / 3.09× / 0.705×; T-e3nn beats OEq on 39/39 cells. A Hopper scheduling follow-up adds **1.0574×** median paired speedup (−5.43% latency, 0.00% VRAM delta) on the 12-cell `omat-768` matrix (C8 `o0` 1.444×, C6 `o0` 1.126×) across 7 verification gates.
- **H200 (141 GB) non-magnetic convolution**: 24 four-way cells; all 6 focused `o3` cubin and fork-join/serial checks pass with lower peak allocation than Luna and 0.0 MiB NVML drift over 200-step checks.
- **Consumer GPUs (RTX 4090 / 5090)**: On the four focused FP32 `o3` cells, Luna/T-e3nn is **1.008×** on RTX 5090 and **0.967×** on RTX 4090 (48 GB). On RTX 4090, the balanced ABBA minimum is 0.9929× and geometric mean is 1.0125× (15/15 above 0.98×; upstream OOM'd on C4 FP64 `o2`).
- **Standalone `o3.TensorProduct` (H100)**: Accuracy and bitwise repeatability pass on **101/101 completed** cells (all four arms OOM'd on the final FP64 unshared `uvw` backward stress case; OEq failed repeatability on 20/50 completed backward cells and Luna on 14/50).
- **End-to-end MLIP (H100)**: 12 pairs vs upstream and OEq, 10 pairs vs Luna (Luna timed out on two FP32 inference cells). Force-training repeat hashes vary for `triton`, `codegen`, and upstream.
- **Self-contained verification**: `python3 docs/paper/cpc/test_run/cpc_test_run.py --require-native` checks `O(3)`, SOC, decoupled `DIrreps`, collinear smoothness, and `0`-byte repeatability (144.50 s cold / 10.80 s warm in the archived `te3nn==1.0.0` H100 transcript: [`cpc_test_run_v1.0.0_h100.txt`](docs/paper/cpc/data/cpc_test_run_v1.0.0_h100.txt)).

</details>

---

## Installation

Install PyTorch for your hardware first, then install `te3nn` (see [INSTALL.md](INSTALL.md) for full details and offline setups):

```bash
# 1. Install PyTorch
# CUDA 12.8 — RTX 4090 / 5090 / A100 / H100 / H200 (recommended; bundles triton 3.6.0)
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128

# Or CUDA 12.6 — Tesla V100 (sm_70, automatic folded fallback)
# pip install torch==2.11.0+cu126 --index-url https://download.pytorch.org/whl/cu126

# Or CPU-only (no Triton required)
# pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu

# 2. Install T-e3nn (v2.0.0)
pip install git+https://github.com/Hongyu-yu/T-e3nn.git@v2.0.0
```

For local development, clone the repository and run `pip install -e .`. Optional external comparison backends (`backend="luna"`, `"oeq"`, or `"fastest"` with `TE3NN_ALLOW_EXTERNAL=1`, NVIDIA `sm>=80`) coexist cleanly with `te3nn`:

```bash
pip install --no-deps LunaEquivariance==0.2.0 openequivariance==0.7.0
```

---

## Quickstart

Every snippet below is self-contained and runs out of the box on both **CUDA** (`sm>=80` native Triton) and **CPU** (automatic `folded`/`codegen` fallback).

### 1. Drop-In $O(3)$ Graph Convolution & Standalone Tensor Product

```python
import torch
from te3nn import o3
from te3nn.kernels import Graph

# (a) Fused O(3) graph convolution — native Triton on CUDA sm>=80, folded on CPU/V100
irreps_in = o3.Irreps("16x0e + 16x1o + 16x2e")
irreps_sh = o3.Irreps.spherical_harmonics(lmax=2)
instructions, irreps_out = [], []
for i, (mul, ir1) in enumerate(irreps_in):
    for j, (_, ir2) in enumerate(irreps_sh):
        for ir3 in ir1 * ir2:
            if ir3.l <= 2:
                instructions.append((i, j, len(irreps_out), "uvu", True))
                irreps_out.append((mul, ir3))

conv = o3.TensorProductConv(
    irreps_in, irreps_sh, o3.Irreps(irreps_out), instructions, edge_scale=1.0 / (6.0 ** 0.5)
)

N, E = 32, 192
graph = Graph(torch.randint(0, N, (E,)), torch.randint(0, N, (E,)), N)
x = irreps_in.randn(N, -1).requires_grad_(True)
edge_vec = torch.randn(E, 3, requires_grad=True)
y = o3.spherical_harmonics(irreps_sh, edge_vec, normalize=True, normalization="component")
w = torch.randn(E, conv.weight_numel, requires_grad=True)

out = conv(x, y, w, graph=graph)
forces = -torch.autograd.grad(out.pow(2).sum(), edge_vec, create_graph=True)[0]
forces.pow(2).sum().backward()  # 2nd-order force-training gradients

# (b) Standalone TensorProduct — drop-in API & strict state_dict compatibility with e3nn
tp = o3.FullyConnectedTensorProduct("16x0e + 16x1o", "0e + 1o", "16x0e + 16x1o")
tp_out = tp(tp.irreps_in1.randn(64, -1), tp.irreps_in2.randn(64, -1))
print(f"Conv: {tuple(out.shape)} ({conv.last_impl}) | TP: {tuple(tp_out.shape)} ({tp.last_impl})")
```

### 2. Magnetic SOC ($O(3)\times\mathbb{Z}_2^T$) with Collinear-Safe `BipolarSphericalHarmonics`

Use `(l, p, t)` irreps (`"1eo"` for axial T-odd spins, `"1oe"` for polar T-even bonds) and polynomial `BipolarSphericalHarmonics` that stay smooth and finite even at strictly collinear spin alignment ($\theta = 0$):

```python
import torch
from te3nn import o3, nn
from te3nn.kernels import Graph

bsh = o3.BipolarSphericalHarmonics(
    lmax_a=1, lmax_b=1,
    parity_a=-1, parity_b=1,
    time_reversal_a=1, time_reversal_b=-1,
    normalize_a=True, normalize_b=False,
    jmax=2,
)
irreps_in = o3.Irreps("8x0ee + 8x1eo")
instructions, irreps_out = [], []
for i, (mul, ir1) in enumerate(irreps_in):
    for j, (_, ir2) in enumerate(bsh.irreps_out):
        for ir3 in ir1 * ir2:
            if ir3.l <= 1:
                instructions.append((i, j, len(irreps_out), "uvu", True))
                irreps_out.append((mul, ir3))

conv_soc = o3.TensorProductConv(irreps_in, bsh.irreps_out, o3.Irreps(irreps_out), instructions)

N, E = 16, 64
g = Graph(torch.randint(0, N, (E,)), torch.randint(0, N, (E,)), N)
r_ij = torch.randn(E, 3)
s_j = torch.tensor([[0.0, 0.0, 1.0]]).expand(E, 3).clone().requires_grad_(True)  # collinear (theta=0)
out = conv_soc(irreps_in.randn(N, -1), bsh(r_ij, s_j), torch.randn(E, conv_soc.weight_numel), graph=g)
spin_field = -torch.autograd.grad(out.pow(2).sum(), s_j)[0]
assert torch.isfinite(spin_field).all()

# Rule R3 guard: odd activations (tanh) are allowed on T-odd scalars; SiLU raises ValueError
act = nn.Activation("4x0ee + 4x0eo", [torch.nn.functional.silu, torch.tanh])
print(f"SOC out: {tuple(out.shape)} | spin_field finite: True | act: {act.irreps_out}")
```

### 3. Decoupled Non-SOC ($O(3)_{\mathrm{lat}}\times O(3)_{\mathrm{spin}}$) & Hybrid `Couple` Readout

Build a decoupled non-SOC backbone using `DIrreps` (`"<l><p>|<lam><t>"`), then couple lattice and spin channels via parameter-free orthogonal `o3.Couple` into a zero-initialized perturbative SOC readout:

```python
import torch
from te3nn import o3
from te3nn.kernels import Graph

ir_in = o3.DIrreps("8x0e|0e + 8x0e|1o")
ir_edge = o3.DIrreps("0e|0e + 0e|1o + 1o|0e + 1o|1o")
ir_out = o3.DIrreps("8x0e|0e + 8x0e|1o + 8x1o|1o")
instr = [
    (i, j, k, "uvu", True)
    for i, (_, a) in enumerate(ir_in)
    for j, (_, b) in enumerate(ir_edge)
    for k, (_, c) in enumerate(ir_out)
    if c in a * b
]

conv_nosoc = o3.TensorProductConv(ir_in, ir_edge, ir_out, instr)
nosoc_head = o3.DecoupledLinear(ir_out, "1x0e|0e")
couple = o3.Couple(ir_out, jmax=2)
soc_head = o3.FullyConnectedTensorProduct(couple.irreps_out, couple.irreps_out, "1x0ee")
with torch.no_grad():
    soc_head.weight.zero_()  # exact 0.0 SOC leakage at epoch 0; non-zero weight grad

N, E = 16, 64
g = Graph(torch.randint(0, N, (E,)), torch.randint(0, N, (E,)), N)
x = ir_in.randn(N, -1)
y_lat = o3.spherical_harmonics([0, 1], torch.randn(E, 3), normalize=True, normalization="component")
y_spin = o3.spherical_harmonics([0, 1], torch.randn(E, 3), normalize=False, normalization="component")
w = torch.randn(E, conv_nosoc.weight_numel)

# Portable block-expanded edge tensor works on CPU, V100, and CUDA;
# on CUDA (sm>=80) with Triton active, pass (y_lat, y_spin) directly to avoid expanding y_edge:
y_edge = torch.cat(
    [(y_lat[:, sl_l, None] * y_spin[:, None, sl_s]).reshape(E, -1)
     for sl_l in (slice(0, 1), slice(1, 4)) for sl_s in (slice(0, 1), slice(1, 4))],
    dim=-1,
)
h = conv_nosoc(x, y_edge, w, graph=g)
h_soc = couple(h)
energy = (nosoc_head(h) + soc_head(h_soc, h_soc)).sum()
energy.backward()
print(f"Hybrid energy: {energy.item():.4f} | SOC head grad norm: {soc_head.weight.grad.norm().item():.3e}")
```

<details>
<summary><b>4. Advanced: Memory Fusions (M3 / M4), Streaming Forces (M5) & Hot Operators</b></summary>

```python
import torch
from te3nn import o3
from te3nn.kernels import Graph

conv = o3.TensorProductConv(
    "4x0e + 4x1o", "0e + 1o", "4x0e + 4x1o",
    [(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 0, "uvu", True)],
)
N, E, H = 20, 80, 16
g = Graph(torch.randint(0, N, (E,)), torch.randint(0, N, (E,)), N)
x = conv.irreps_in1.randn(N, -1)
y = conv.irreps_in2.randn(E, -1)

# M3: Fused radial last layer — never materializes [E, weight_numel]
m3 = o3.TensorProductConvRadial(conv, chunk_size=32)
out_m3 = m3(x, y, torch.randn(E, H), torch.randn(H, conv.weight_numel), torch.randn(conv.weight_numel), graph=g)

# M4: Fused linear tail — avoids wide intermediate node activations (ideal for non-SOC lam=2)
lin2 = o3.Linear(conv.irreps_out, "4x0e + 4x1o")
m4 = o3.TensorProductConvLinear(conv, lin2, block_size=16)
out_m4 = m4(x, y, torch.randn(E, conv.weight_numel), graph=g)

# M5: Paged streaming for single-GPU conservative forces
radial = torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.SiLU(), torch.nn.Linear(16, conv.weight_numel))
def edge_fn(disp, edge_ids):
    return o3.spherical_harmonics("0e + 1o", disp, normalize=True, normalization="component"), disp.norm(dim=-1, keepdim=True)
stream = o3.StreamingConvolution(conv, edge_fn, radial, max_edges=32, max_nodes=8)
energy, forces = stream.energy_and_forces(x, torch.randn(N, 3), g, node_energy=lambda h: h[:, :4].pow(2).sum(-1))

# Hot ops: species-indexed self-connection + batched spherical harmonics
idx_lin = o3.IndexedLinear("4x0e + 4x1o", "4x0e + 4x1o", num_species=3)
plan = idx_lin.prepare(torch.randint(0, 3, (N,)))
y_self = idx_lin(x, plan)
sh_bank = o3.spherical_harmonics_batched(2, [torch.randn(E, 3), torch.randn(E, 3)], normalize=True, normalization="component")
print(f"M3: {tuple(out_m3.shape)} | M4: {tuple(out_m4.shape)} | M5 forces: {tuple(forces.shape)} | IndexedLinear: {tuple(y_self.shape)} | SH bank: {tuple(sh_bank.shape)}")
```

</details>

---

## Documentation & Resources

| Resource | Description |
| :--- | :--- |
| [**Quickstart & Migration Guide**](docs/guide/quickstart.md) | Installation, `backend` selection, runtime introspection (`last_impl`, `fallback_reason`), and `e3nn` checkpoint compatibility |
| [**Magnetic Symmetry Guide**](docs/guide/magnetic_symmetry.md) | Time reversal $T$, rules R1–R5, `BipolarSphericalHarmonics`, decoupled `DIrreps` / non-SOC, and zero-init `Couple` hybrids |
| [**Performance & Deployment Guide**](docs/guide/performance_and_deployment.md) | `Graph` reuse, autotuner CLI, `TE3NN_TRITON_NOSOC`, backward streams, M3/M4/M5, `torch.export` / AOTInductor (`.pt2`), CUDA Graphs, env vars |
| [**Reusable Agent Skill (`skills/te3nn`)**](skills/te3nn/SKILL.md) | Copy-pasteable API recipes and symmetry/performance pitfalls for coding agents and developers |
| [**Verification & Benchmark Archive**](docs/paper/cpc/data) | [`cpc_test_run.py`](docs/paper/cpc/test_run/cpc_test_run.py) (`--require-native`), [`replay_hopper_followup.py`](docs/paper/cpc/test_run/replay_hopper_followup.py) (pass explicit `--baseline-ref`/`--candidate-ref` on the public history), and archived JSON receipts under [`docs/paper/cpc/data/`](docs/paper/cpc/data) & [`docs/paper/experiments/`](docs/paper/experiments) (portable `benchmarks/h100_suite/*.py` launchers omit cluster-specific paths recorded in historical `driver_sha256` metadata) |

---

## Citing

If you use T-e3nn in your research, please cite the T-e3nn software repository, the **SpinGNN++** time-reversal equivariant potential paper, and upstream **`e3nn`** (see [`CITATION.bib`](CITATION.bib)). *A companion preprint will be added here once posted to arXiv.*

```bibtex
@software{yu2026te3nn,
    author = {Yu, Hongyu and Gong, Xingao and Xiang, Hongjun},
    title = {{T-e3nn}: Unified Magnetic-Symmetry and Accelerated Equivariant Tensor-Product Library for Materials},
    version = {2.0.0},
    year = {2026},
    url = {https://github.com/Hongyu-yu/T-e3nn}
}

@article{yu2024spingnnpp,
    title = {Physics-informed time-reversal equivariant neural network potential for magnetic materials},
    author = {Yu, Hongyu and Liu, Boyu and Zhong, Yang and Hong, Liangliang and Ji, Junyi and Xu, Changsong and Gong, Xingao and Xiang, Hongjun},
    journal = {Physical Review B},
    volume = {110},
    number = {10},
    pages = {104427},
    year = {2024},
    doi = {10.1103/PhysRevB.110.104427}
}

@misc{geiger2022e3nn,
    doi = {10.48550/ARXIV.2207.09453},
    url = {https://arxiv.org/abs/2207.09453},
    author = {Geiger, Mario and Smidt, Tess},
    title = {e3nn: Euclidean Neural Networks},
    publisher = {arXiv},
    year = {2022}
}
```

---

## License & Acknowledgments

T-e3nn is released under the [MIT License](LICENSE) and builds upon [e3nn](https://github.com/e3nn/e3nn) (Copyright (c) 2020, The Regents of the University of California, through Lawrence Berkeley National Laboratory, EPFL, Free University of Berlin, and Kostiantyn Lapchevskyi; see [LICENSE](LICENSE)).
