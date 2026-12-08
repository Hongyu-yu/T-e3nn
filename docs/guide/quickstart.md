# Quickstart & Migration Guide

T-e3nn (`import te3nn`, `te3nn==2.0.0`) coexists side-by-side with upstream `e3nn` and provides `e3nn`-compatible APIs that accelerate standard non-magnetic $O(3)$ equivariant models with pure-Triton S-form kernels while adding complete magnetic symmetry for spin-orbit-coupled ($O(3)\times\mathbb{Z}_2^T$) and decoupled non-SOC ($O(3)_{\mathrm{lat}}\times O(3)_{\mathrm{spin}}$) systems.

> **Namespace note:** T-e3nn installs under its dedicated `te3nn` distribution and import namespace (`te3nn==2.0.0`) without exporting a top-level `e3nn` package, allowing `import te3nn` and `import e3nn` to coexist cleanly in the same environment.

---

## 1. Installation

Install PyTorch **before** installing T-e3nn. See [INSTALL.md](../../INSTALL.md) for the complete hardware matrix (CUDA 12.8 for RTX 4090/5090/A100/H100, CUDA 12.6 for V100 Tier-3, CPU-only, and optional external adapters).

```bash
# Tier-1 CUDA 12.8 (RTX 4090 / 5090 / A100 / H100; bundles triton==3.6.0)
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/Hongyu-yu/T-e3nn.git
cd T-e3nn
pip install -e .
```

Importing `te3nn` remains lazy: `import te3nn` does **not** import `te3nn.kernels` or `triton` until you construct a kernel-backed operator (`o3.TensorProductConv`, `o3.TensorProduct`, etc.).

---

## 2. Standard Non-Magnetic $O(3)$ — Zero-Friction Acceleration

### 2.1 Graph Convolution (`o3.TensorProductConv`)

Replace the traditional `gather -> o3.TensorProduct -> scatter_add` pattern with `o3.TensorProductConv`. It never materializes the `[num_edges, irreps_out.dim]` edge tensor and supports arbitrary-order `torch.autograd` derivatives (energies, forces, stress, force-training second derivatives, and Hessian/third derivatives):

```python
import torch
from te3nn import o3
from te3nn.kernels import Graph

irreps_in = o3.Irreps("16x0e + 16x1o + 16x2e")
irreps_sh = o3.Irreps.spherical_harmonics(lmax=2)

# Build standard UVU convolution instructions (identical to e3nn)
instructions = []
irreps_mid = []
for i, (mul, ir_in) in enumerate(irreps_in):
    for j, (_, ir_sh) in enumerate(irreps_sh):
        for ir_out in ir_in * ir_sh:
            if ir_out.l <= 2:
                k = len(irreps_mid)
                irreps_mid.append((mul, ir_out))
                instructions.append((i, j, k, "uvu", True))

conv = o3.TensorProductConv(
    irreps_in,
    irreps_sh,
    o3.Irreps(irreps_mid),
    instructions,
    edge_scale=1.0 / (6.0 ** 0.5),
    backend="auto",  # default: triton (CUDA sm>=80) -> folded -> codegen
)

num_nodes, num_edges = 32, 192
src = torch.randint(0, num_nodes, (num_edges,))
dst = torch.randint(0, num_nodes, (num_edges,))
graph = Graph(src, dst, num_nodes)

x = irreps_in.randn(num_nodes, -1).requires_grad_(True)
edge_vec = torch.randn(num_edges, 3, requires_grad=True)
y = o3.spherical_harmonics(irreps_sh, edge_vec, normalize=True, normalization="component")
w = torch.randn(num_edges, conv.weight_numel, requires_grad=True)

out = conv(x, y, w, graph=graph)
# First-order forces + second-order force-training derivatives work out of the box
grad_r = torch.autograd.grad(out.pow(2).sum(), edge_vec, create_graph=True)[0]
loss = grad_r.pow(2).sum()
loss.backward()

print("out shape:", out.shape, "| backend:", conv.backend, "| last_impl:", conv.last_impl)
```

### 2.2 Standalone `o3.TensorProduct`

Existing `e3nn` code using `o3.TensorProduct` or `o3.FullyConnectedTensorProduct` automatically gets native Triton acceleration on CUDA `sm>=80` via `backend="auto"` (default), with zero weight-reorder copies and strict `state_dict` compatibility:

```python
import torch
from te3nn import o3

tp = o3.FullyConnectedTensorProduct("16x0e + 16x1o", "0e + 1o", "16x0e + 16x1o")
x = tp.irreps_in1.randn(64, -1)
y = tp.irreps_in2.randn(64, -1)
out = tp(x, y)
print("TP out:", out.shape, "| backend:", tp.backend, "| last_impl:", tp.last_impl)
```

---

## 3. Backend Selection & Runtime Introspection

### 3.1 Available Backends for `o3.TensorProductConv`

| `backend=` | Behavior | Differentiation | Compile / Export |
|---|---|---|---|
| `"auto"` *(default)* | Resolves in order `("triton", "folded", "codegen")`. Runs compiled Triton on CUDA `sm>=80` (ROCm / XPU dispatch paths implemented in code, unbenchmarked on real hardware); falls back cleanly to `folded` on CPU, V100 (`sm_70`), or no-Triton installs, and to `codegen` for non-UVU / shared-weight problems. | Arbitrary-order `torch.autograd` | `torch.compile(fullgraph=True)`, `torch.export`, AOTInductor |
| `"triton"` | Native compiled Triton S-form kernels (`uvu`, `mul2 == 1`, per-edge weights). Falls back to `folded` on CPU / `sm<80` (unless `TE3NN_TRITON_ALLOW_SM70=1`) and records why in `fallback_reason`. | Arbitrary-order `torch.autograd` | `torch.compile(fullgraph=True)`, `torch.export`, AOTInductor |
| `"folded"` | Pure-PyTorch chunked S-form kernels (`uvu`, per-edge weights). Never materializes `[E, dim_out]`; bitwise deterministic on CPU and any GPU (including V100). | Arbitrary-order `torch.autograd` | `torch.compile(fullgraph=True)`, `torch.export`, AOTInductor |
| `"codegen"` | Reference FX-generated `o3.TensorProduct` between gather and `index_add`. Supports all connection modes, shared/internal weights, and `torch.func` transforms. | `torch.autograd` + `torch.func` (`grad`, `jacrev`) | `torch.compile`, `torch.export` |
| `"luna"` / `"oeq"` | Opt-in external adapters (`LunaEquivariance==0.2.0` / `openequivariance==0.7.0`, CUDA `sm>=80`, install with `--no-deps`). Runs label-erased explicit path tables with mandatory FP64 first-use verification on CPU. | Up to verified order (<= 3) | Eager only (graph break in `torch.compile`, refused by `torch.export`) |
| `"fastest"` | Opt-in runtime selector: verifies and benchmarks `folded`, `triton` (plus `luna`/`oeq` if `TE3NN_ALLOW_EXTERNAL=1`) on first eager call per `(device, dtype, size bucket, grad mode, graph reuse)` and caches the winner in `TE3NN_TUNE_DIR/fastest-v1.json`. | Depends on winner | Uses fastest traceable winner (`folded`/`triton`) when tracing |

### 3.2 Available Backends for Standalone `o3.TensorProduct`

`o3.TensorProduct(..., backend="auto" | "codegen" | "triton")`:
- `"auto"` *(default)*: Selects native `"triton"` when Triton is installed and `compile_left_right=True`, covering weighted `uvu` (`mul2 >= 1`) and `uvw` (`shared_weights=True` or `False`). Automatically falls back to `"codegen"` on CPU, `sm<80` GPUs, unweighted/unsupported modes, non-contiguous weights, or TorchScript (`torch.jit.script`).
- `"codegen"`: Forces the classic FX codegen implementation.
- `"triton"`: Explicitly requests the native Triton standalone TP path (still exposes `tp.last_impl` and `tp.fallback_reason` if a call runs on CPU/unsupported shape).

### 3.3 Inspecting What Actually Ran

Always inspect `last_impl` and `fallback_reason` after a forward pass to confirm execution on your device:

```python
import torch
from te3nn import o3

conv = o3.TensorProductConv(
    "4x0e + 4x1o", "0e + 1o", "4x0e + 4x1o",
    [(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 0, "uvu", True)],
    backend="auto",
)
x = conv.irreps_in1.randn(5, -1)
y = conv.irreps_in2.randn(4, -1)
w = torch.randn(4, conv.weight_numel)
src, dst = torch.tensor([0, 1, 2, 3]), torch.tensor([1, 2, 3, 4])

_ = conv(x, y, w, src, dst)
print("conv.backend        :", conv.backend)
print("conv.last_impl      :", conv.last_impl)
print("conv.fallback_reason:", conv.fallback_reason)
```

For `backend="fastest"`, inspect `conv.selected_backend` and `conv.selection`. For Triton tile diagnostics, inspect `conv.triton_config` (returns the active tile configuration and source: `"tuned"`, `"user"`, or `"arch-default"`).

---

## 4. Migrating from Upstream `e3nn` & T-e3nn v1.0

### 4.1 Upgrading from Upstream `e3nn`

**1. Irrep tuple unpacking:** Every `Irrep` in T-e3nn is a 3-tuple `(l, p, t)` where `t = 1` (`"e"`) is the default for non-magnetic quantities. Strings like `"1o"` parse identically to `"1oe"` (`(1, -1, 1)`). Update any 2-tuple unpacking:

```python
from te3nn import o3

irreps = o3.Irreps("4x0e + 4x1o")
for mul, (l, p, t) in irreps:  # instead of: for mul, (l, p) in irreps
    assert t == 1
```

**2. Wrapping an existing `o3.TensorProduct` into `TensorProductConv`:** Use `TensorProductConv.from_tensor_product(tp)` to share the exact same underlying `tp` module, weights, and buffers without copying:

```python
import torch
from te3nn import o3

tp = o3.TensorProduct(
    "4x0e + 4x1o", "0e + 1o", "4x0e + 4x1o",
    [(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 0, "uvu", True)],
    shared_weights=False,
    internal_weights=False,
)
conv = o3.TensorProductConv.from_tensor_product(tp, edge_scale=0.5)
assert conv.tp is tp
```

### 4.2 Checkpoint Compatibility Across Backends & Releases

All `TensorProductConv` backends (`codegen`, `folded`, `triton`, `luna`, `oeq`, `fastest`) and both standalone `TensorProduct` backends (`codegen`, `triton`) share **strictly identical `state_dict()` keys, normalization constants, and weight layouts**:

```python
import torch
from te3nn import o3

kwargs = dict(
    irreps_in1="4x0e + 4x1o",
    irreps_in2="0e + 1o",
    irreps_out="4x0e + 4x1o",
    instructions=[(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 0, "uvu", True)],
)
conv_ref = o3.TensorProductConv(**kwargs, backend="codegen")
conv_fast = o3.TensorProductConv(**kwargs, backend="folded")
conv_fast.load_state_dict(conv_ref.state_dict(), strict=True)

# Standalone TensorProduct also exchanges state_dicts strictly across backends
tp_codegen = o3.FullyConnectedTensorProduct("4x0e + 4x1o", "0e + 1o", "4x0e + 4x1o", backend="codegen")
tp_auto = o3.FullyConnectedTensorProduct("4x0e + 4x1o", "0e + 1o", "4x0e + 4x1o", backend="auto")
tp_auto.load_state_dict(tp_codegen.state_dict(), strict=True)
print("Strict state_dict transfer OK")
```

### 4.3 TorchScript vs. PyTorch 2 Export (`torch.compile` / `torch.export`)

- **Standalone `o3.TensorProduct`**: Remains 100% TorchScript-compatible (`te3nn.util.jit.compile`). When scripted, it transparently uses the FX codegen graph while keeping identical parameters.
- **`o3.TensorProductConv`**: Cannot be TorchScript-scripted (`torch.jit.script`). Deploy it with `torch.compile(fullgraph=True)`, `torch.export`, **AOTInductor (`.pt2`)**, or **CUDA Graph replay** (see [Performance & Deployment Guide](performance_and_deployment.md)).
- **Decoupled & Bipolar modules** (`DecoupledTensorProduct`, `DecoupledLinear`, `DecoupledGate`, `Couple`, `BipolarSphericalHarmonics`): Compile with `torch.compile(fullgraph=True)` and support TorchScript tracing via `@compile_mode("trace")`.

---

## Next Steps

- **Magnetic physics & symmetry API:** [Magnetic Symmetry Guide](magnetic_symmetry.md)
- **Tuning, memory fusions (M3/M4/M5), hot ops & deployment:** [Performance & Deployment Guide](performance_and_deployment.md)
