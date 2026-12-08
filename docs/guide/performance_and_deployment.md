# Performance, Memory Fusions & Deployment Guide

This guide covers how to get peak speed, minimal GPU memory footprint, and production deployment performance out of T-e3nn across standard $O(3)$, magnetic SOC, and decoupled non-SOC workloads.

For native convolution, H100 (80 GB) core speedups are 55.25× against the official PyPI `e3nn==0.5.0` (35 completed pairs), 3.09× against deterministic OEq 0.7.0 and 0.826× against Luna 0.2.0 (36 pairs each). The corresponding H200 (141 GB) results are 51.13×, 3.61× and 0.808× over 24 pairs. For a complete H100 non-magnetic MLIP, the paired geometric means favor T-e3nn against all three. Whole-model force-training hashes changed across repeats on Triton, in-package `codegen` and upstream. [Benchmark archives](../paper/cpc/data)

---

## 1. Reuse `te3nn.kernels.Graph` Across Layers

Every `TensorProductConv` layer on the Triton backend needs destination and source CSR views (`dst_perm`, `dst_rowptr`, `src_perm`, `src_rowptr`). Build **one `Graph` per frame/batch** and pass `graph=graph` to all convolution layers so CSR sorting happens only once:

```python
import torch
from te3nn import o3
from te3nn.kernels import Graph

num_nodes, num_edges = 64, 512
src = torch.randint(0, num_nodes, (num_edges,))
dst = torch.randint(0, num_nodes, (num_edges,))

# Build once; CSR views are computed lazily and shared by every layer
graph = Graph(src, dst, num_nodes)
# Optional: degree-descending scheduling for unbalanced graphs (output order unchanged)
graph_sched = Graph(src, dst, num_nodes, schedule_by_degree=True)

# Batch multiple frames cleanly via disjoint union
g_batch = Graph.disjoint_union([graph, graph])
print("Batched nodes/edges:", g_batch.num_nodes, g_batch.num_edges)
```

- **In-place edge mutation safety:** `Graph` tracks `(edge_src._version, edge_dst._version)` and automatically invalidates cached CSR views if you mutate edge tensors in place (e.g., `edge_dst.copy_(...)`). Avoid bypassing PyTorch version counters via `.data` or raw NumPy/DLPack writes.
- **Skipping validation sync:** If your dataloader already guarantees `0 <= edge_src, edge_dst < num_nodes`, pass `Graph(src, dst, num_nodes, validate=False)` to avoid the range-check device synchronization.

---

## 2. Numerical Precision & Determinism Discipline

- **Bitwise determinism by default:** Native `triton` and `folded` S-form kernels assign a unique program per output slice and iterate edges in stable CSR order with **zero atomic adds**, guaranteeing bitwise reproducibility on the same device through 3rd-order derivatives.
- **TF32 disabled by default:** Native FP32 Triton kernels use `input_precision="ieee"` (exact IEEE-754 FP32 arithmetic) so forces and higher-order derivatives stay well within strict tolerances (`fp32: rtol=1.3e-6, atol=1e-5`; `fp64: rtol=1e-9, atol=1e-10`). When benchmarking or validating strict MLIP gradients in PyTorch, disable TF32 globally too:

```python
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
```

---

## 3. On-Device Autotuning (`te3nn.kernels.backends.triton.tune`)

T-e3nn ships with architecture-specific tile tables for `sm_80` (A100/A800/A30), `sm_89` (RTX 4090), `sm_90` (H100/H800/H20), and `sm_120` (RTX 5090). For production training on a fixed workload shape, run the on-device autotuner **once per GPU architecture**:

```bash
# Tune SpinGNN-style layer 2 (nf=16, lmax=2) across FP32 and FP64
python -m te3nn.kernels.backends.triton.tune tune \
    --layers 2 --nf 16 --lmax 2 --edges 3408 --nodes 128 \
    --dtypes float32,float64 --ops a,b,cd

# Inspect active tuned tiles, register counts, and cache path
python -m te3nn.kernels.backends.triton.tune show
python -m te3nn.kernels.backends.triton.tune path

# Freeze / share tuned tiles across cluster nodes
python -m te3nn.kernels.backends.triton.tune export tuned_tiles.json
python -m te3nn.kernels.backends.triton.tune import tuned_tiles.json
```

Every autotuner candidate is **numerically verified against the default configuration** and spill-filtered before timing with CUDA events, so an inaccurate fast tile can never be selected. By default (`TE3NN_TRITON_AUTOTUNE=cache`), runtime reads existing tuned tiles without triggering surprise tuning overhead; set `TE3NN_TRITON_AUTOTUNE=1` to auto-tune lazily on first use, or `=0` to force architecture defaults.

---

## 4. Non-SOC Kernel Selection (`TE3NN_TRITON_NOSOC`)

For decoupled $O(3)_{\mathrm{lat}} \times O(3)_{\mathrm{spin}}$ convolutions, T-e3nn provides two Triton contraction strategies:

On H100, the dual-factor path is 1.538× faster in geometric mean over 34 matched timings. All 34 dual timings have lower allocator peaks. Compiler/cubin summaries report zero register spills and zero local and stack bytes in all 34 dual cells. The live-launch audit is `HOLD` in every cell: the emitted-kernel lists are empty, and shared-memory details cover only a subset of compiled kernels in 29/34 rows. The historical RTX 5090 kernel comparisons follow.

| Strategy | Best For | Cold JIT ($\lambda \le 2$, 225 paths) | Steady-State Speed & Spills | Edge Input Width ($\lambda \le 2$) |
|---|---|---|---|---|
| **Static Two-Stage Factorized** (`factorized` or dual-factor `(y_lat, y_spin)`, default) | Production training, fast iteration, FP32 & FP64 $\lambda \le 2$ | **1.63–3.77× faster** than Kronecker on full $\lambda=2$ (**0 spills** in the archived RTX 5090 dual kernels) | **1.34–4.51× faster** than Kronecker on FP64 `o0–o2` & FP32 `o0/o1` (`0.90–2.21×` FP32 `o2`); lower VRAM on **34/34** paired cells | **18 floats/edge** (4.5× smaller than expanded 81) |
| **Kronecker** (`kron`) | Legacy comparison on expanded edge tensors | Slower cold compile | 68–70 FP64 register spills on $\lambda=2$ | 81 floats/edge (expanded) |

- **Default (`TE3NN_TRITON_NOSOC=auto`):** Passing a dual-factor tuple `(y_lat, y_spin)` selects the static two-stage "lattice-then-spin" Triton kernels (`W3_dual`). The archived FP64 dual cells report zero spills.
- **Explicit override:** Set `TE3NN_TRITON_NOSOC=kron` or `factorized` before constructing the module if you need to force a specific strategy. Inspect the active mode via `conv.nosoc_variant`.

---

## 5. Multi-Stream Backward & Zero-`record_stream` Event-Synchronized Fork–Join

> **How T-e3nn avoids PyTorch's `record_stream` VRAM bloat:** In unsynchronized training loops, NVML process peak ratios against serial backward reach **21.87×** on RTX 4090 (1,502 to 32,846 MiB, or 32.08 GiB at peak) and **19.06×** on RTX 5090 (1,664 to 31,720 MiB). The smallest individual ratio is 1.67×.

In T-e3nn, eligible $O(3)$ higher-order adjoints ($o_1$ disjoint `static_bcd` bundles, $o_2$ `A3 || static_bcd2`, and $o_3$ `A6 || static_bcd3`) use an **event-synchronized zero-`record_stream` two-stream fork–join schedule**: the worker stream waits on a `start_event` from the caller stream, launches its independent kernels, and records an `end_event` that the caller stream waits on **before returning to PyTorch** — with **zero `record_stream()` calls**. In four RTX 5090 `o2` runs, fork–join used 68 MiB more NVML process memory than serial while matching serial PyTorch allocator peaks (1.0000×). NVML drift from step 50 to 200 was 0.00 MiB. H100 and H200 `o3` residency checks measured 0 B drift over 200 steps, and the separate fork–join/serial output checks found zero differing bytes. Set `TE3NN_TRITON_BACKWARD_STREAMS=0` if you explicitly want to force single-stream serial execution (for debugging or profiling).

---

## 6. Opt-In Memory Fusions (M3, M4) & Streaming Conservative Forces (M5)

All three memory primitives are **explicitly opt-in** because each targets a distinct memory–latency regime:

### 6.1 M3: `o3.TensorProductConvRadial` (Radial Last-Layer Fusion)

Eliminates the `[num_edges, conv.weight_numel]` radial weight matrix by projecting hidden radial features `h [E, H]` through `(L [H, W], bias [W])` inline inside bounded edge tiles (`chunk_size`, default `2048`).
- **When to use:** Memory-bound training or large-batch inference where the radial weight tensor causes OOM. Delivers **3.16–12.00×** (median **5.53×**) lower peak GPU memory vs Luna/OEq across 120 verified workloads, at a deliberate latency tradeoff (1.24–14.11× slower).

```python
import torch
from te3nn import o3
from te3nn.kernels import Graph

conv = o3.TensorProductConv(
    "8x0e + 8x1o", "0e + 1o", "8x0e + 8x1o",
    [(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 0, "uvu", True)],
)
m3 = o3.TensorProductConvRadial(conv, chunk_size=32)

N, E, H = 16, 64, 16
g = Graph(torch.randint(0, N, (E,)), torch.randint(0, N, (E,)), N)
x = conv.irreps_in1.randn(N, -1)
y = conv.irreps_in2.randn(E, -1)
h = torch.randn(E, H, requires_grad=True)
L = torch.randn(H, conv.weight_numel, requires_grad=True)
bias = torch.randn(conv.weight_numel, requires_grad=True)

out_m3 = m3(x, y, h, L, bias, graph=g)
out_ref = conv(x, y, h @ L + bias, graph=g)
assert torch.allclose(out_m3, out_ref, rtol=1e-5, atol=1e-5)
print("M3 max diff:", (out_m3 - out_ref).abs().max().item(), "| impl:", m3.last_impl)
```

### 6.2 M4: `o3.TensorProductConvLinear` (Tail Projection Fusion)

Fuses `linear_2(conv(x, y, w))` in intermediate feature blocks (`block_size`, default `1024`) without materializing the full `[N, conv.irreps_out.dim]` intermediate or its cotangent. Preserves `conv.` and `linear_2.` `state_dict` keys exactly.
- **When to use:** Very wide intermediate convolutions — especially **non-SOC $\lambda \le 2$** (41,616 intermediate channels), where M4 reduces force-training peak memory by **26.4%** (`2,443 -> 1,799 MiB`; `1.32×` faster on RTX 4090) and accelerates first backward **2.23×** on RTX 4090 and **1.50×** on RTX 5090 (`-4.8%` peak memory). For narrow standard $O(3)$/SOC layers, keep separate `conv` + `Linear` (faster due to lower launch overhead).

```python
import torch
from te3nn import o3
from te3nn.kernels import Graph

conv = o3.TensorProductConv(
    "4x0e + 4x1o", "0e + 1o", "4x0e + 4x1o + 4x1o + 4x0e",
    [(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 2, "uvu", True), (1, 1, 3, "uvu", True)],
)
lin2 = o3.Linear(conv.irreps_out, "4x0e + 4x1o")
m4 = o3.TensorProductConvLinear(conv, lin2, block_size=16)

N, E = 12, 48
g = Graph(torch.randint(0, N, (E,)), torch.randint(0, N, (E,)), N)
x = conv.irreps_in1.randn(N, -1)
y = conv.irreps_in2.randn(E, -1)
w = torch.randn(E, conv.weight_numel)

out_m4 = m4(x, y, w, graph=g)
out_ref = lin2(conv(x, y, w, graph=g))
assert torch.allclose(out_m4, out_ref, rtol=1e-5, atol=1e-5)
print("M4 max diff:", (out_m4 - out_ref).abs().max().item(), "| impl:", m4.last_impl)
```

### 6.3 M5: `o3.StreamingConvolution` (Single-GPU Conservative Forces)

Streams destination-CSR pages with tile-local node remapping and recomputes edge attributes + radial MLPs one tile at a time (`max_edges`, `max_nodes`).
- **When to use:** Frozen-feature force evaluation when materializing all edge features exceeds the device budget. The H100 stream completed 24,000,000 atoms (639M edges, 41.1 GiB allocated / 71.1 GiB reserved). The H200 stream completed 32,000,000 atoms (852M edges, 54.8 / 94.7 GiB). Both counts are verified lower bounds.
- The historical RTX 4090 (48 GB) test used a 24,576 MiB allocator cap on 48,510 MiB physical memory. On H200 the largest verified Luna fit was 1,438,964 atoms, with distinct allocation errors at 1,439,208 and 1,439,453. [Per-size force records](../paper/cpc/data/exp4_m5_scaling.json)

```python
import torch
from te3nn import o3
from te3nn.kernels import Graph

conv = o3.TensorProductConv(
    "4x0e + 4x1o", "0e + 1o", "4x0e + 4x1o",
    [(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 0, "uvu", True)],
)
radial = torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.SiLU(), torch.nn.Linear(16, conv.weight_numel))

def edge_features(disp, edge_ids):
    sh = o3.spherical_harmonics("0e + 1o", disp, normalize=True, normalization="component")
    dist = disp.norm(dim=-1, keepdim=True)
    return sh, dist

stream = o3.StreamingConvolution(conv, edge_features, radial, max_edges=32, max_nodes=8)

N, E = 24, 96
g = Graph(torch.randint(0, N, (E,)), torch.randint(0, N, (E,)), N)
x = conv.irreps_in1.randn(N, -1)
pos = torch.randn(N, 3)

# Streaming inference
out = stream(x, pos, g)
# Streaming conservative energy & forces (node_energy takes [block_nodes, dim_out] -> [block_nodes])
energy, forces = stream.energy_and_forces(x, pos, g, node_energy=lambda h: h[:, :4].pow(2).sum(-1))
print("M5 energy:", energy.item(), "| forces shape:", forces.shape)
```

---

## 7. Full-Model Hot Operators

Amdahl's law matters once the convolution is fast. T-e3nn accelerates the remaining MLIP hot spots:

- **`o3.IndexedLinear(irreps_in, irreps_out, num_species)`**: Replaces one-hot `FullyConnectedTensorProduct` species self-connections with a species-grouped batched GEMM (up to **5.70× faster** FP64 at 10k nodes / **4.35× faster** FP32 at 50k nodes, and **2× less** backward memory at 50k nodes). Call `plan = self_conn.prepare(species)` once when atom ordering is fixed, and use `self_conn.weight_from_fctp(fctp.weight)` to convert existing FCTP checkpoints losslessly!
- **Grouped `o3.Linear`**: Automatically batches compatible independent contractions on CUDA for `<= 4,096` rows (up to **1.62× faster** on RTX 4090 / **1.47×** on RTX 5090 forward at 768 nodes) while preserving strict R2 `(l, p, t)` isolation.
- **Fused `nn.Gate`**: Optimized slice/gating execution (up to **1.94× faster**) with strict R3 T-odd activation guards.
- **`o3.spherical_harmonics_batched(l, vectors, normalize=..., normalization=...)`**: Evaluates spherical harmonics on a bank of vectors `(..., V, 3)` or sequence of tensors in one compiler-visible polynomial pass (up to **11.08× faster** under `torch.compile`).

```python
import torch
from te3nn import o3

# 1. IndexedLinear with reusable species plan
idx_lin = o3.IndexedLinear("8x0e + 8x1o", "8x0e + 8x1o", num_species=4)
species = torch.randint(0, 4, (32,))
plan = idx_lin.prepare(species)
x = idx_lin.irreps_in.randn(32, -1)
y_idx = idx_lin(x, plan)

# 2. Batched spherical harmonics over 4 vector types simultaneously
vecs = [torch.randn(64, 3) for _ in range(4)]
sh_bank = o3.spherical_harmonics_batched(2, vecs, normalize=True, normalization="component")
print("IndexedLinear:", y_idx.shape, "| SH bank:", sh_bank.shape)
```

---

## 8. Deployment: `torch.compile`, `torch.export`, AOTInductor (`.pt2`) & CUDA Graphs

The upstream Inductor ablation compiled the gather, official PyPI `e3nn==0.5.0` tensor product and destination accumulation. On H100, all 12 `o0/o1` cells passed with one graph break each. C4 FP32 `o1` still used 14,086 MiB. All six `o2` cells failed because this AOTAutograd path did not support double backward. [Compilation results](../paper/cpc/data/compile_e3nn_si_h100.json)

### 8.1 Eliminating Python Host Dispatch Overhead on Small Graphs

On small graphs (e.g., `spingnn-3408`, 128 atoms, 3,408 edges), eager Python dispatch spends ~`62–65 µs` on the CPU while the GPU kernel executes in ~`30–43 µs`. Use **CUDA Graph replay** for fixed-shape MD / inference loops, or **AOTInductor (`.pt2`)** for standalone C++ / LAMMPS deployment:
- **CUDA Graph replay:** Cuts host submission time by **92.5–92.8%** (down to `4.4–4.8 µs`), bringing total wall time on `spingnn-3408` FP32 inference to **21.23 µs (4090) / 18.85 µs (5090)** on standard $O(3)$ and **49.07 µs (4090) / 38.57 µs (5090)** on SOC — faster than *eager* Luna (`28.47 / 29.79 µs` $O(3)$; `51.69 / 43.38 µs` SOC) and *eager* OpenEquivariance (`94.80 / 114.87 µs` $O(3)$; `443.7 / 607.4 µs` SOC).
- **AOTInductor C++ `.pt2`:** Across the archived ordinary $O(3)$ and SOC inference runs, the C++ packages span **0.534–1.443 MB** and reduce host submission time by **31.5–38.1%** relative to eager Python. They run without a Python interpreter.

```python
import torch
from te3nn import o3

class ConvStep(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = o3.TensorProductConv(
            "4x0e + 4x1o", "0e + 1o", "4x0e + 4x1o",
            [(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 0, "uvu", True)],
        )

    def forward(self, x, y, w, src, dst):
        return self.conv(x, y, w, src, dst)

model = ConvStep().eval()
x = model.conv.irreps_in1.randn(16, -1)
y = model.conv.irreps_in2.randn(48, -1)
w = torch.randn(48, model.conv.weight_numel)
src = torch.randint(0, 16, (48,))
dst = torch.randint(0, 16, (48,))

# 1. torch.export (for AOTInductor .pt2 packaging)
ep = torch.export.export(model, (x, y, w, src, dst))
assert torch.allclose(ep.module()(x, y, w, src, dst), model(x, y, w, src, dst))
print("torch.export OK!")

# 2. CUDA Graph replay pattern (runs on CUDA sm>=80)
if torch.cuda.is_available():
    m_gpu = model.cuda()
    xg, yg, wg, sg, dg = (t.cuda() for t in (x, y, w, src, dst))
    for _ in range(3):  # warmup JIT + caching allocator before capture
        _ = m_gpu(xg, yg, wg, sg, dg)
    torch.cuda.synchronize()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        out_static = m_gpu(xg, yg, wg, sg, dg)
    cg.replay()
    torch.cuda.synchronize()
    print("CUDA Graph replay OK:", out_static.shape)
```

> **Note:** Always run 2–3 eager warmup iterations before `torch.cuda.graph(...)` capture so Triton JIT compilation and CSR view construction finish before capture begins. External backends (`luna`, `oeq`) are eager-only and cannot enter `torch.export` or `fullgraph=True`.

---

## 9. Complete Environment Variable Reference

| Environment Variable | Default | Valid Values & Effect |
|---|---|---|
| `TE3NN_CACHE_DIR` | `~/.cache/te3nn/triton` | Directory for generated Triton source cache (owner-checked, mode `0700`). |
| `TE3NN_TUNE_DIR` | `~/.cache/te3nn/tune` | Directory for autotuner JSON caches and `fastest-v1.json` decisions (mode `0700`). |
| `TE3NN_TRITON_AUTOTUNE` | `cache` | `cache` (read existing tuned tiles only, else arch defaults), `1` (tune lazily on first use & cache), `0` (ignore cache, force arch defaults). |
| `TE3NN_TRITON_BACKWARD_STREAMS` | auto (zero-`record_stream` fork-join) | Graph conv backward streams: default uses zero-`record_stream` event-synchronized 2-stream fork-join on eligible $O(3)$ adjoints (`+0.00 MiB` NVML drift, `0` diff bytes); set `0` to force single-stream serial execution. |
| `TE3NN_TRITON_NOSOC` | `auto` | Expanded non-SOC Triton kernel policy (read at construction): `auto` (`kron` for $\lambda\le 1$, `factorized` for $\lambda=2$), `kron`, or `factorized`. |
| `TE3NN_TRITON_FASTPATH` | `1` | `1` enables eager direct-launch fast path bypassing `triton_op` dispatch; `0` disables it (tracing/compile always uses `triton_op`). |
| `TE3NN_TRITON_COMPILED_LAUNCH` | `1` | `1` caches compiled Triton launchers for aligned CUDA tensors; `0` disables compiled-launch cache. |
| `TE3NN_TRITON_ALLOW_SM70` | `0` | `1` opts NVIDIA `sm_7x` (e.g., V100) into experimental Triton execution instead of the default `folded` fallback. |
| `TE3NN_TP_TRITON_FASTPATH` | `1` | Standalone `o3.TensorProduct` Triton eager fast path (`0` disables). |
| `TE3NN_TP_TRITON_BACKWARD_STREAMS` | `1` | Standalone `o3.TensorProduct` side-stream first backward for batches $\ge 16{,}384$ (`0` disables). |
| `TE3NN_TP_TRITON_MERGE_BACKWARD` | `1` | Standalone `o3.TensorProduct` merged terminal B/C/D grid for eligible small UVU backward (`0` disables). |
| `TE3NN_ALLOW_EXTERNAL` | `0` | `1` permits `backend="fastest"` to include installed `luna` / `oeq` adapters as candidates. |
| `TE3NN_FASTEST_CACHE` | `1` | `1` (read+write `fastest-v1.json`), `read` (read-only), `0` (in-memory only). |
| `TRITON_INTERPRET` | `0` | `1` runs Triton kernels on CPU via the Triton interpreter (testing/debugging only; not traceable). |
