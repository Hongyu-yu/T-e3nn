# T-e3nn Symmetry Contracts & Engineering Pitfalls

## 1. Time-Reversal Boundary Rules (R1–R5)

| Rule | Requirement | Failure Mode When Violated |
|---|---|---|
| **R1** | Frontend-only path selection. Numerical kernels and external adapters receive explicit path tables and never regenerate paths from erased irreps. | In the FP64 PyTorch prototype, regenerating paths on erased SpinGNN SOC irreps expands 211 paths to 7,991 and breaks $T$-equivariance (`error ~ 8.3`). |
| **R2** | `erase_labels` is restricted to the IR-to-kernel boundary of explicit tensor-product paths. `Linear`, `IndexedLinear`, `Gate`, `Norm`, and `.simplify()` always operate on full `(l, p, t)` labels. | In the same prototype, mixing `0ee` and `0eo` after erasing `t` causes `~0.11` $T$-equivariance error. |
| **R3** | Radial MLP inputs / TP weights must be `(0, e, e)` invariants (`\|r_ij\|`, `s_i . s_j`, `\|s_i\|`). Activations on P-odd (`p=-1`) or T-odd (`t=-1`) scalars must be strictly even or odd. | `nn.Activation` / `nn.DecoupledGate` raise `ValueError("...time reversal is violated...")`. |
| **R4** | Validate every model/backend against true `(l, p, t)` labels via `equivariance_error(do_parity=True, do_time_reversal=True)` (and independent `D_from_matrices(R_lat, R_spin)` for non-SOC). | Silent symmetry bugs in custom layers or external adapters. |
| **R5** | `TPProblemIR` hashes `(p, t)` metadata; external adapters (`luna`, `oeq`) verify numerically in FP64 against CPU `folded` before first use. | Cache collisions across differently graded problems or silently divergent external libraries. |

---

## 2. Physics & API Pitfalls

### Pitfall 1: Collinear Cross-Product Singularity
- **Trap:** Computing `spherical_harmonics(l, s_i x s_j, normalize=True)` or `normalize(r_ij x s_i)` for SOC edge attributes.
- **Why it breaks:** At collinear spin alignment ($\theta \to 0$), the normalized vector jumps discontinuously to 0 at $\theta=0$, the magnetic field/torque derivative diverges as $1/\theta$ (`1.60e8` at $\theta = 10^{-8}$ rad), and the Hessian diverges as $1/\theta^2$ (`2.57e16`).
- **Fix:** Use `o3.BipolarSphericalHarmonics(..., normalize_a=True, normalize_b=False, scale_b=1.0/s0)`. It is strictly polynomial in spin, finite at $\theta=0$ and $\mathbf{s}=\mathbf{0}$, and cuts near-collinear torque MAE by 769–4,427×.

### Pitfall 2: `bipolar_spherical_harmonics` vs. `bond_spin` / `spin_spin` Argument Order
- `o3.bipolar_spherical_harmonics(lmax_a, lmax_b, a, b, ...)` puts **degrees first** (matching `o3.spherical_harmonics`).
- `bond_spin(r, s, lmax_r=..., lmax_s=...)` and `spin_spin(si, sj, lmax=...)` put **vectors first**.
- Inside `nn.Module`, always instantiate **`o3.BipolarSphericalHarmonics(...)`** rather than calling functional helpers so coupling buffers move with `.to(device)` and avoid per-call host-to-device copies.

### Pitfall 3: `DIrreps.sort()` vs. `Irreps.sort()` Ordering
- `DIrrep` sorts natural parities first: `0e|0e < 0e|0o < 0o|0e < 0o|0o < 0e|1o < ...`.
- `o3.Irrep` sorts as a plain tuple: `0oo < 0oe < 0eo < 0ee`.
- **Fix:** Never hardcode block order going into `nn.DecoupledGate`; always set the preceding `DecoupledLinear`'s `irreps_out = gate.irreps_in`.

### Pitfall 4: `Irrep` 3-Tuple Unpacking & `len(ir)`
- In T-e3nn, `Irrep` unpacks as `l, p, t = ir` (3-tuple, default `t=1`), whereas `DIrrep` unpacks as `l, p, lam, t = ir` (4-tuple, no default `t`).
- `len(Irrep("1o"))` raises `NotImplementedError` (upstream e3nn behavior), while `len(DIrrep("1o|1o")) == 4`.

---

## 3. Systems, GPU & Deployment Pitfalls

### Pitfall 5: Multi-Stream Backward `record_stream` Allocator Bloat
- **Trap:** Naive multi-stream backward implementations using PyTorch `record_stream()` inside an un-synced multi-step training loop.
- **Why it breaks:** PyTorch's `CUDACachingAllocator` defers reclaiming `record_stream`-tagged side-stream tensors until events retire, increasing peak NVML process memory. Across `omat-768` rows, the smallest ratio to serial is **1.67×**. Per-GPU maxima are **21.87× on RTX 4090** (1,502 to 32,846 MiB, or 32.08 GiB at peak) and **19.06× on RTX 5090**.
- **How T-e3nn solves it:** Eligible $O(3)$ adjoints (`static_bcd`, `A3 || static_bcd2`, `A6 || static_bcd3`) use an event-synchronized **zero-`record_stream`** 2-stream fork-join that joins before returning to PyTorch (H100/H200 `o3` checks measured 0 B NVML drift over 200 steps and zero differing output bytes versus serial). Set `TE3NN_TRITON_BACKWARD_STREAMS=0` to opt out to serial execution.

### Pitfall 6: Non-Reciprocal Graphs on OpenEquivariance (`backend="oeq"`)
- **Trap:** Passing directed graphs without reciprocal `(j, i)` edges for every `(i, j)` edge to `OpenEquivariance` directly.
- **How T-e3nn handles it:** T-e3nn's `backend="oeq"` adapter detects and rejects unsupported non-reciprocal topologies (raising `ExternalBackendUnsupportedGraph`, which `backend="fastest"` catches and falls back cleanly to `triton`/`folded`). Native `triton` and `folded` support **arbitrary directed graphs**, isolated nodes, empty graphs, and repeated edges natively.

### Pitfall 7: V100 (`sm_70`) PyTorch Wheel & Architecture Gate
- PyTorch 2.11 `+cu128` wheels do **not** include `sm_70`. Tesla V100 requires a separate `torch==2.11.0+cu126` environment.
- On `sm<80`, T-e3nn automatically gates Triton off and runs deterministic pure-PyTorch `folded` (`conv.last_impl == "folded"`, explanation in `conv.fallback_reason`). Use `TE3NN_TRITON_ALLOW_SM70=1` only for experimental testing.

### Pitfall 8: TF32 Silent Gradient Degradation
- Native Triton FP32 kernels always enforce `input_precision="ieee"`. However, surrounding PyTorch `Linear` / MLP layers may use TF32 unless disabled.
- For strict force/torque validation or MLIP parity checks, set:

```python
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
```

### Pitfall 9: Non-SOC $\lambda = 2$ Dual-Factor vs. Expanded Kronecker
- Dual-factor `(y_lat, y_spin)` inputs use static lattice-then-spin kernels (`W3_dual`). On H100 these give a 1.538× geometric-mean speedup over expanded `Kron`, with a lower peak allocation for every one of 34 paired timings across five shards. Compiler/cubin summaries report zero register spills and zero local and stack bytes in all 34 dual cells. The live-launch audit is `HOLD` in every cell: the emitted-kernel lists are empty, and shared-memory details cover only a subset of compiled kernels in 29/34 rows. [Archived H100 measurements](../../../docs/paper/cpc/data/wave3_nosoc_h100.json)
- Expanded Kronecker (`TE3NN_TRITON_NOSOC=kron`) remains selectable only if comparing against legacy expanded-edge layouts.

### Pitfall 10: Installing External Libraries in Offline or Pinned Environments
- `te3nn` ships under its own distribution and import namespace (`import te3nn`), so installing upstream `e3nn`, `LunaEquivariance`, or `openequivariance` never overwrites `te3nn`. In offline or pinned CUDA environments, install optional libraries with `pip install --no-deps` so `pip` does not upgrade pinned `torch` or pull extra dependencies (see `INSTALL.md`).

### Pitfall 11: Treating operator repeatability as a full-model guarantee

The H100 standalone matrix has 101 completed T-e3nn cells with both accuracy and bitwise repeatability passing. All four arms exhausted memory on `B=37304, U=64, lmax=3` FP64 unshared `uvw` backward. Triton and Luna failed a 26.19 GiB allocation during the finiteness check. OEq failed repeatability on 20/50 completed backward cells (shared weights) and Luna on 14/50 (`uvw`). [Standalone matrix](../../../docs/paper/cpc/data/tp_standalone_4way_h100.json)

Whole-model H100 `force_training` passes accuracy but shows repeat-hash transitions with Triton and in-package `codegen`. Upstream hashes also change. The measurements do not identify a cause. Test repeats on the complete operation your application uses. [Full-model records](../../../docs/paper/cpc/data/e2e_mlip_4way_h100.json)

---

## 4. Complete Environment Variable Table

| Variable | Default | Purpose |
|---|---|---|
| `TE3NN_CACHE_DIR` | `~/.cache/te3nn/triton` | Content-addressed generated Triton kernel source cache (`0700`, owner-checked). |
| `TE3NN_TUNE_DIR` | `~/.cache/te3nn/tune` | Persistent autotuner tile cache and `fastest-v1.json` cache (`0700`). |
| `TE3NN_TRITON_AUTOTUNE` | `cache` | `cache` (read-only), `1` (tune lazily & write), `0` (arch defaults). |
| `TE3NN_TRITON_BACKWARD_STREAMS` | auto (zero-`record_stream` fork-join) | Graph conv backward streams: default runs event-synchronized zero-`record_stream` fork-join on eligible $O(3)$ adjoints (`+0.00 MiB` drift); set `0` to force single-stream serial. |
| `TE3NN_TRITON_NOSOC` | `auto` | Expanded non-SOC policy at init: `auto` (`kron` $\lambda\le 1$, `factorized` $\lambda=2$), `kron`, `factorized`. |
| `TE3NN_TRITON_FASTPATH` | `1` | Graph conv eager fast path (`0` disables). |
| `TE3NN_TRITON_COMPILED_LAUNCH` | `1` | Compiled Triton launcher cache for aligned CUDA tensors (`0` disables). |
| `TE3NN_TRITON_ALLOW_SM70` | `0` | `1` enables experimental Triton on NVIDIA `sm_7x` (V100). |
| `TE3NN_TP_TRITON_FASTPATH` | `1` | Standalone `TensorProduct` Triton eager fast path (`0` disables). |
| `TE3NN_TP_TRITON_BACKWARD_STREAMS` | `1` | Standalone `TensorProduct` side-stream first backward (`B >= 16384`, `0` disables). |
| `TE3NN_TP_TRITON_MERGE_BACKWARD` | `1` | Standalone `TensorProduct` merged terminal B/C/D grid (`0` disables). |
| `TE3NN_ALLOW_EXTERNAL` | `0` | `1` allows `backend="fastest"` to benchmark installed `luna`/`oeq`. |
| `TE3NN_FASTEST_CACHE` | `1` | `1` (read/write), `read` (read-only), `0` (disabled). |
| `TRITON_INTERPRET` | `0` | `1` runs Triton kernels on CPU interpreter (tests/debug only). |
