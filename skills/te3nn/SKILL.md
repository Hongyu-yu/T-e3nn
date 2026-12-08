---
name: te3nn
description: Build, optimize, debug, and deploy O(3), time-reversal magnetic SOC (O(3) x Z2^T), decoupled non-SOC (O(3)_lat x O(3)_spin), and hybrid equivariant neural networks with T-e3nn (pure-Triton e3nn drop-in). Use when writing or migrating e3nn/T-e3nn models, choosing TensorProductConv vs TensorProduct vs M3/M4/M5 memory fusions, designing magnetic MLIPs with BipolarSphericalHarmonics or DIrreps/Couple, troubleshooting equivariance/T-odd activation/VRAM issues, or deploying with torch.compile, AOTInductor, or CUDA Graphs.
---

# T-e3nn Skill

Use this skill whenever working with **T-e3nn** (`import te3nn`, distribution `te3nn==2.0.0`), whether for standard non-magnetic $O(3)$ MLIPs or magnetic SOC / non-SOC / hybrid potentials.

## Quick Decision Tree

1. **Which symmetry group do I need?**
   - **Non-magnetic atomistic ($O(3)$):** Use standard `o3.Irreps("16x0e + 16x1o + ...")` (default `t=1`).
   - **Magnetic with SOC ($O(3)\times\mathbb{Z}_2^T$ — DMI, anisotropy, Kitaev):** Use `o3.Irreps` with explicit 3-tuples `(l, p, t)` (bonds `"1oe"`, spins `"1eo"`, energy `"0ee"`) + smooth **`o3.BipolarSphericalHarmonics`** for edge attributes.
   - **Magnetic without SOC ($O(3)_{\mathrm{lat}}\times O(3)_{\mathrm{spin}}$ — Heisenberg, biquadratic, bond-angle superexchange):** Use **`o3.DIrreps`** (`"16x0e|0e + 16x1o|1o"`), `o3.TensorProductConv` (with dual-factor `(y_lat, y_spin)`), `o3.DecoupledLinear`, `nn.DecoupledGate`.
   - **Hybrid (dominant exchange + weak SOC):** Build a non-SOC backbone in `DIrreps` -> orthogonal **`o3.Couple`** -> zero-initialized thin SOC `FullyConnectedTensorProduct` readout (exact `0.0` epoch-0 SOC leakage).

2. **Which tensor-product operator do I need?**
   - **Graph message passing (`gather -> TP -> scatter_add`):** Always prefer **`o3.TensorProductConv(..., backend="auto")`** with a reused **`te3nn.kernels.Graph`** across layers.
   - **Batched / per-node / standalone TP (`uvu`, `uvw`, `mul2 > 1`, shared/unshared):** Use **`o3.TensorProduct(..., backend="auto")`** or **`o3.FullyConnectedTensorProduct`**.
   - **OOM from `[E, weight_numel]` radial weights:** Opt into **M3 `o3.TensorProductConvRadial(conv, chunk_size=2048)`** (3.16–12× less VRAM; explicit memory-for-latency tradeoff).
   - **Wide intermediate conv output (especially non-SOC $\lambda=2$, 41,616 dims):** Opt into **M4 `o3.TensorProductConvLinear(conv, linear_2, block_size=1024)`** (saves VRAM and speeds up wide non-SOC backward; keep separate `conv + Linear` for narrow $O(3)$/SOC).
   - **Frozen-model conservative forces beyond the edge-memory limit:** Opt into **M5 `o3.StreamingConvolution(conv, edge_features, radial, max_edges=8192, max_nodes=1024)`**. H100 and H200 demonstrated fits of 24M and 32M atoms, respectively.
   - **Species self-connections & multi-vector SH:** Replace one-hot FCTP with **`o3.IndexedLinear`** (call `.prepare(species)` when topology is static) and use **`o3.spherical_harmonics_batched`**.

3. **Which deployment / tuning knob do I need?**
   - **Default training (`sm>=80`):** Keep `backend="auto"` (uses zero-`record_stream` event-synchronized fork-join on eligible $O(3)$ adjoints. H100/H200 `o3` checks recorded 0 B NVML drift over 200 steps and zero differing output bytes versus serial; set `TE3NN_TRITON_BACKWARD_STREAMS=0` only if forcing serial debugging).
   - **Decoupled non-SOC $\lambda=2$ training:** Prefer dual-factor `(y_lat, y_spin)` inputs with default static two-stage `W3_dual` Triton kernels. On H100 these give a 1.538× geometric-mean speedup over `Kron` and lower allocator peaks on 34/34 pairs. Compiler/cubin summaries report zero register spills and zero local and stack bytes in all 34 dual cells. The live-launch audit is `HOLD` in every cell: the emitted-kernel lists are empty, and shared-memory details cover only a subset of compiled kernels in 29/34 rows.
   - **Tiny-graph FP32 inference (`<5k` edges):** Capture a **CUDA Graph** (after 2–3 eager warmups) to eliminate ~92.5% of Python host dispatch overhead, or export **AOTInductor `.pt2`** via `torch.export`.
   - **Fixed production shape tuning:** Run `python -m te3nn.kernels.backends.triton.tune tune ...` once per GPU architecture.

For deterministic workloads, check repeats at the operator and model boundaries. H100 `o3.TensorProduct` passed accuracy and bitwise checks in 101/101 completed cells. End-to-end non-magnetic `force_training` showed repeat-hash transitions for both `triton` and `codegen`, as well as upstream. [Benchmark archives](../../docs/paper/cpc/data)

## Canonical Minimal Patterns

### Pattern A: Fused Graph Conv + Reused `Graph` + Runtime Check

```python
import torch
from te3nn import o3
from te3nn.kernels import Graph

conv = o3.TensorProductConv(
    "8x0e + 8x1o", "0e + 1o", "8x0e + 8x1o",
    [(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 0, "uvu", True)],
    edge_scale=1.0 / (6.0 ** 0.5),
)
g = Graph(torch.randint(0, 16, (64,)), torch.randint(0, 16, (64,)), 16)
out = conv(conv.irreps_in1.randn(16, -1), conv.irreps_in2.randn(64, -1), torch.randn(64, conv.weight_numel), graph=g)
print(out.shape, conv.backend, conv.last_impl, conv.fallback_reason)
```

### Pattern B: Non-SOC Dual-Factor + Orthogonal `Couple` Hybrid

```python
import torch
from te3nn import o3
from te3nn.kernels import Graph

ir_in = o3.DIrreps("4x0e|0e + 4x0e|1o")
ir_edge = o3.DIrreps("0e|0e + 0e|1o + 1o|0e + 1o|1o")
ir_out = o3.DIrreps("4x0e|0e + 4x1o|1o")
instr = [(i, j, k, "uvu", True) for i, (_, a) in enumerate(ir_in) for j, (_, b) in enumerate(ir_edge) for k, (_, c) in enumerate(ir_out) if c in a * b]

conv = o3.TensorProductConv(ir_in, ir_edge, ir_out, instr)
couple = o3.Couple(ir_out, jmax=2)
g = Graph(torch.randint(0, 8, (24,)), torch.randint(0, 8, (24,)), 8)
y_lat = o3.spherical_harmonics([0, 1], torch.randn(24, 3), normalize=True, normalization="component")
y_spin = o3.spherical_harmonics([0, 1], torch.randn(24, 3), normalize=False, normalization="component")
y_edge = torch.cat(
    [(y_lat[:, sl_l, None] * y_spin[:, None, sl_s]).reshape(24, -1)
     for sl_l in (slice(0, 1), slice(1, 4)) for sl_s in (slice(0, 1), slice(1, 4))],
    dim=-1,
)
# On CUDA (sm>=80) with Triton active, pass (y_lat, y_spin) directly instead of y_edge
h_soc = couple(conv(ir_in.randn(8, -1), y_edge, torch.randn(24, conv.weight_numel), graph=g))
print(h_soc.shape, couple.irreps_out)
```

## Critical Anti-Patterns (Never Do These!)

1. **NEVER apply non-even/non-odd activations (`SiLU`, `GELU`, `sigmoid`) to T-odd (`0eo`, `0oo`, `0e|0o`) scalars** — violates rule R3 and raises `ValueError`. Use odd (`tanh`) or even (`abs`, `x**2`) activations, or restrict gates to `0ee` / `0e|0e`.
2. **NEVER use normalized spin cross products ($\widehat{\mathbf{s}_i\times\mathbf{s}_j}$) as SOC edge attributes** — discontinuous at collinear alignment ($\theta=0$) with $1/\theta$ torque divergence. Always use **`o3.BipolarSphericalHarmonics`** with `normalize_b=False`.
3. **NEVER call PyTorch `record_stream()` on custom side-stream backward tensors in un-synced multi-step loops** — triggers PyTorch caching-allocator bloat (up to 21.9× NVML VRAM). T-e3nn's built-in event-synchronized fork-join avoids `record_stream()` completely (`+0.00 MiB` drift); set `TE3NN_TRITON_BACKWARD_STREAMS=0` to force serial execution.
4. **NEVER feed erased `(l, p)` irreps back into `Linear`, `Gate`, `simplify()`, or external auto-path generators** — violates R1/R2 and silently breaks time-reversal symmetry.
5. **Use `--no-deps` when installing optional external backends in offline or pinned environments** — `te3nn` lives in its own distribution and import namespace (so upstream `e3nn` never overwrites it), but `pip install --no-deps` avoids unintended transitive dependency upgrades (`INSTALL.md`).
6. **NEVER run `torch.jit.script` on `TensorProductConv`** — use `torch.compile(fullgraph=True)`, `torch.export`, AOTInductor `.pt2`, or CUDA Graph replay (`o3.TensorProduct` standalone remains TorchScript-compatible).
7. **NEVER assume `DIrreps.sort()` matches `Irreps.sort()`** — `DIrrep` puts natural parities first (`0e|0e < 0o|0o`), opposite to `Irrep` tuple order. Always wire `DecoupledLinear` into `gate.irreps_in`.

## Reference Files

Read these targeted references as needed:
- [`references/api_and_recipes.md`](references/api_and_recipes.md): Full verified API signatures and copy-pasteable recipes for $O(3)$, SOC, Non-SOC, Hybrid, Standalone TP, M3/M4/M5, Hot Ops, Autotuner, and AOTI/CUDA Graph deployment.
- [`references/symmetry_and_pitfalls.md`](references/symmetry_and_pitfalls.md): Deep dive into R1–R5 rules, T-odd activation guard, collinear cross-product trap, non-reciprocal OEq trap, multi-stream `record_stream` trap, V100 `cu126` & TF32 discipline, and complete env-var table.
