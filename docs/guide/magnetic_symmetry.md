# Magnetic Symmetry Guide: Time Reversal, SOC, Non-SOC & Hybrid Models

T-e3nn provides exact group-theoretic support for classical magnetic systems (atomic positions $\mathbf{r}_i$ and classical magnetic moments / spins $\mathbf{s}_i$), covering both **spin-orbit-coupled (SOC)** and **decoupled non-SOC** limits as well as smooth **hybrid** potentials connecting the two.

> **Scope note:** T-e3nn models classical magnetic moments where time reversal acts as $T: \mathbf{s} \mapsto -\mathbf{s}$ ($T^2 = +1$). Quantum spin-1/2 spinors ($T^2 = -1$, Kramers doublets) require $SU(2)$ double-group representations and are outside this scope.

---

## 1. Time-Reversal Symmetry $T$ and the SOC Group $O(3) \times \mathbb{Z}_2^T$

Under time reversal $T$:
- Polar coordinates and bond vectors are **T-even** ($t = +1$, `"e"`): $T(\mathbf{r}_{ij}) = +\mathbf{r}_{ij}$, parity $p = -1$ (`"1oe"` or `"1o"`).
- Classical spins, magnetic fields, and velocities are **T-odd** ($t = -1$, `"o"`): $T(\mathbf{s}_i) = -\mathbf{s}_i$. Since spin is an axial vector (pseudovector), it is inversion-even ($p = +1$) and T-odd ($t = -1$): **`"1eo"`**.
- Total potential energy $E$ must be a true invariant **`"0ee"`** ($l=0, p=+1, t=+1$). By automatic differentiation, the atomic force $-\partial E / \partial \mathbf{r}_i$ is automatically `"1oe"` and the effective magnetic field $-\partial E / \partial \mathbf{s}_i$ is automatically `"1eo"`.

### 1.1 `Irrep(l, p, t)` Notation

```python
from te3nn import o3

r_irrep = o3.Irrep("1oe")      # or o3.Irrep("1o") or o3.Irrep(1, -1, 1) — bond vector
s_irrep = o3.Irrep("1eo")      # or o3.Irrep(1, 1, -1) — spin / magnetic moment
e_irrep = o3.Irrep("0ee")      # or o3.Irrep("0e") — invariant energy scalar
h_irrep = o3.Irrep("0oo")      # pseudoscalar, T-odd (e.g., r_hat . s)

print("r x s ->", list(r_irrep * s_irrep))  # [0oo, 1oo, 2oo]
print("s x s ->", list(s_irrep * s_irrep))  # [0ee, 1ee, 2ee]
```

Selection rules for $(l_1, p_1, t_1) \otimes (l_2, p_2, t_2) \to (l_3, p_3, t_3)$:
$$|l_1 - l_2| \le l_3 \le l_1 + l_2, \qquad p_3 = p_1 p_2, \qquad t_3 = t_1 t_2.$$

---

## 2. The Five Time-Reversal Boundary Rules (R1–R5)

Because $T$ acts on each $(l, p, t)$ block by scalar multiplication ($t = \pm 1$) and every tensor product is multilinear, numerical kernels (`folded`, `triton`, and opt-in external adapters) only need `wigner_3j(l1, l2, l3)` on **explicit path tables** constructed by the T-e3nn frontend. To guarantee that time-reversal equivariance is never broken, T-e3nn enforces five hard boundary rules:

| Rule | Contract | What Happens If Violated |
|---|---|---|
| **R1** | **Frontend-only path selection.** Only T-e3nn frontends (`TensorProduct`, `DecoupledTensorProduct`) construct path tables and output labels; kernels and external adapters receive explicit path tables and **never** regenerate paths from label-erased irreps. | Regenerating paths on erased labels turns 211 SpinGNN SOC paths into 7,991 paths and breaks $T$-equivariance (error `~8.3`). |
| **R2** | **Strict label-erasure boundary.** `erase_labels` is permitted **only** at the IR-to-kernel boundary for explicit tensor-product paths. `Linear`, `IndexedLinear`, `Gate`, `Norm`, and `Irreps.simplify()` **always** operate on full `(l, p, t)` labels. | Simplifying or linearly mixing `0ee` and `0eo` after erasing `t` causes `~0.11` $T$-equivariance error. |
| **R3** | **Scalar & activation parity guard.** Radial MLP inputs / TP weights must be `(0, e, e)` invariants ($|\mathbf{r}_{ij}|, \mathbf{s}_i\cdot\mathbf{s}_j, |\mathbf{s}_i|$). Any activation acting on a P-odd (`p=-1`) or T-odd (`t=-1`) scalar must itself be **even** or **odd**. | `nn.Activation` and `nn.DecoupledGate` immediately raise `ValueError("...time reversal is violated...")` if you pass `SiLU`/`GELU` to a `0eo` or `0oo` scalar. |
| **R4** | **Full-label equivariance testing.** Every backend and model must pass `equivariance_error(do_parity=True, do_time_reversal=True)` against the true `(l, p, t)` labels (plus `D_from_matrices` with independent $R_{\mathrm{lat}}, R_{\mathrm{spin}}$ for non-SOC). | Verified across all 5 backends (94/94 GPU symmetry tests PASS on RTX 4090 & 5090). |
| **R5** | **Metadata hashing & numerical verification.** `TPProblemIR` retains `(p, t)` metadata in its canonical hash, and optional external adapters verify outputs against CPU `folded` in FP64 before first use. | Prevents stale cache collisions between differently graded problems with identical `l` triplets. |

### Example: The R3 T-Odd Activation Guard in Action

```python
import torch
from te3nn import nn

# Safe: odd activation (tanh) on a T-odd scalar preserves 0eo
act_ok = nn.Activation("4x0ee + 4x0eo", [torch.nn.functional.silu, torch.tanh])
print("Valid Activation irreps_out:", act_ok.irreps_out)

# Rejected: SiLU is neither even nor odd -> violates time reversal on 0eo!
try:
    nn.Activation("4x0eo", [torch.nn.functional.silu])
except ValueError as err:
    print("R3 guard caught:", err)
```

---

## 3. Smooth Collinear-Safe SOC Edge Attributes (`BipolarSphericalHarmonics`)

### Why Legacy Normalized Cross Products Break at Collinear Spin Order

Classic SOC magnetic edge attributes often compute spherical harmonics of normalized cross products such as $\widehat{\mathbf{s}_i \times \mathbf{s}_j}$ or $\widehat{\hat{\mathbf{r}}_{ij} \times \mathbf{s}_i}$. At **collinear magnetic order** ($\mathbf{s}_i \parallel \mathbf{s}_j$, canting angle $\theta \to 0$ — the ground state of ferromagnets and collinear antiferromagnets!):
- The normalized vector jumps discontinuously from norm $\sqrt{3}$ ($\theta > 0$) to a zero sentinel at $\theta = 0$.
- The magnetic field / torque derivative diverges as $1/\theta$ (reaching `1.60e8` at $\theta = 10^{-8}\,\mathrm{rad}$), and the spin Hessian diverges as $1/\theta^2$ (`2.57e16` at $\theta = 10^{-8}\,\mathrm{rad}$).

### Polynomial Bipolar Spherical Harmonics

`o3.BipolarSphericalHarmonics` replaces singular cross products with the complete orthogonal polynomial basis:
$$B^J_{l\lambda}(\mathbf{a}, \mathbf{b}) = \sqrt{2J+1}\sum_{m, n} C^{l\lambda J}_{mnM}\, Y^l_m(\mathbf{a})\, Y^\lambda_n(\mathbf{b}), \qquad |l-\lambda| \le J \le l+\lambda$$
with exact SOC labels $(J,\; p_a^l p_b^\lambda,\; t_a^l t_b^\lambda)$. Leaving the spin side **unnormalized** (`normalize_b=False`) keeps the basis strictly polynomial and infinitely smooth across $\theta = 0$ and $\mathbf{s} = \mathbf{0}$:
- For `bond_spin(r, s, lmax_r, lmax_s)`: $(l,\lambda)=(1,1)$ produces $J=0$ (`0oo`, $\propto \hat{\mathbf{r}}\cdot\mathbf{s}$) and $J=1$ (`1oo`, $\propto \hat{\mathbf{r}}\times\mathbf{s}$).
- For `spin_spin(si, sj, lmax)`: $(\lambda_i,\lambda_j)=(1,1)$ produces $J=0$ (`0ee`, $\propto \mathbf{s}_i\cdot\mathbf{s}_j$) and $J=1$ (`1ee`, $\propto \mathbf{s}_i\times\mathbf{s}_j$).
- For large physical magnetic moments (e.g., $|\mathbf{s}| \approx 5\,\mu_B$), pass `scale_b=1.0/s0` (or `spin_scale=1.0/s0`) to keep all polynomial degrees $\mathcal{O}(1)$ without introducing any normalization singularity.

> **Argument-order note:** `bipolar_spherical_harmonics(lmax_a, lmax_b, a, b, ...)` takes degrees first (matching `spherical_harmonics`), whereas the convenience helpers `bond_spin(r, s, lmax_r=..., lmax_s=...)` and `spin_spin(si, sj, lmax=...)` take vectors first. Inside an `nn.Module`, prefer storing `o3.BipolarSphericalHarmonics(...)` so buffers move automatically with `.to(device)`.

```python
import torch
from te3nn import o3
from te3nn.o3._bipolar import bond_spin, spin_spin

# Module form (recommended inside nn.Module; moves with .to(device) & fullgraph compiles)
bsh = o3.BipolarSphericalHarmonics(
    lmax_a=2, lmax_b=1,
    parity_a=-1, parity_b=1,         # bond: polar (-1), spin: axial (+1)
    time_reversal_a=1, time_reversal_b=-1,  # bond: T-even (+1), spin: T-odd (-1)
    normalize_a=True, normalize_b=False,    # normalize bond, keep spin polynomial!
    jmax=2,
    scale_b=1.0 / 3.0,               # rescale ~3 uB spins to O(1) smoothly
)

r = torch.randn(16, 3)
s = torch.tensor([[0.0, 0.0, 3.0]]).expand(16, 3).clone().requires_grad_(True)
feat = bsh(r, s)
grad_s = torch.autograd.grad(feat.pow(2).sum(), s)[0]
assert torch.isfinite(grad_s).all()

# Functional helpers (vectors first)
ir_bs, feat_bs = bond_spin(r, s, lmax_r=1, lmax_s=1, spin_scale=1.0 / 3.0)
ir_ss, feat_ss = spin_spin(s, s, lmax=1, spin_scale=1.0 / 3.0)
print("Bipolar module:", bsh.irreps_out)
print("bond_spin     :", ir_bs, feat_bs.shape)
print("spin_spin     :", ir_ss, feat_ss.shape)
```

---

## 4. Decoupled Non-SOC Symmetry: $O(3)_{\mathrm{lat}} \times O(3)_{\mathrm{spin}}$

Without spin-orbit coupling, lattice rotations/inversions and spin rotations act **independently**. Because $T: \mathbf{s} \mapsto -\mathbf{s}$ is exact inversion in spin space, the non-SOC symmetry group for classical spins is:
$$G_{\mathrm{noSOC}} = O(3)_{\mathrm{lat}} \times O(3)_{\mathrm{spin}}$$
with irreducible representations **`DIrrep(l, p, lam, t)`** written as **`"<l><p>|<lam><t>"`** and dimension $(2l+1)(2\lambda+1)$ (lattice-index major, stored as `[mul, 2l+1, 2lam+1]` flattened).

### 4.1 Allowed Physical Interactions: Non-SOC vs. SOC

| Interaction Term | Allowed in Non-SOC ($O(3)_{\mathrm{lat}}\times O(3)_{\mathrm{spin}}$)? | Allowed in SOC ($O(3)\times\mathbb{Z}_2^T$)? |
|---|---|---|
| Isotropic Heisenberg exchange $J_{ij}(\mathbf{r})\,\mathbf{s}_i\cdot\mathbf{s}_j$ | Yes | Yes |
| Biquadratic $(\mathbf{s}_i\cdot\mathbf{s}_j)^2$ & multi-spin ring exchange | Yes | Yes |
| Bond-angle-dependent superexchange $\sum_{jk}(\hat{\mathbf{r}}_{ij}\cdot\hat{\mathbf{r}}_{ik})(\mathbf{s}_j\cdot\mathbf{s}_k)$ | Yes (requires $l>0$ and $\lambda>0$, e.g. `1o\|1o`) | Yes |
| Dzyaloshinskii–Moriya interaction $\mathbf{D}_{ij}\cdot(\mathbf{s}_i\times\mathbf{s}_j)$ | **No** (strictly forbidden) | Yes |
| Single-ion anisotropy $(\mathbf{s}_i\cdot\hat{\mathbf{n}})^2$ & Kitaev / compass terms | **No** (strictly forbidden) | Yes |

### 4.2 Mapping Physical Quantities Between Non-SOC and SOC

| Quantity | Non-SOC `DIrrep` | Coupled SOC `Irrep` (`o3.Couple`) |
|---|---|---|
| Bond vector $\mathbf{r}_{ij}$ | `1o\|0e` | `1oe` |
| Spin vector $\mathbf{s}_i$ | `0e\|1o` | `1eo` |
| Dot product $\mathbf{s}_i\cdot\mathbf{s}_j$ | `0e\|0e` | `0ee` |
| Cross product $\mathbf{s}_i\times\mathbf{s}_j$ | `0e\|1e` | `1ee` |
| Outer product $\hat{\mathbf{r}}_{ij}\otimes\mathbf{s}_j$ | `1o\|1o` | `0oo + 1oo + 2oo` ($\hat{\mathbf{r}}\cdot\mathbf{s},\;\hat{\mathbf{r}}\times\mathbf{s},$ traceless symmetric) |

### 4.3 Complete Non-SOC Block: `DIrreps`, `TensorProductConv`, `DecoupledLinear`, `DecoupledGate`

Passing `DIrreps` (or strings containing `"|"`) directly to `o3.TensorProductConv` automatically builds a `DecoupledTensorProduct` frontend and dispatches to the decoupled `triton` / `folded` S-form kernels.

For standard factorized edge attributes $Y^l(\hat{\mathbf{r}}_{ij}) \otimes Y^\lambda(\mathbf{s}_j)$, you can either pass the expanded tensor `[E, irreps_in2.dim]` **or** pass the unexpanded degree-major factor pair **`(y_lat, y_spin)`** directly (which cuts $\lambda \le 2$ edge memory **4.5×**, from 81 to 18 floats per edge):

```python
import torch
from te3nn import o3, nn
from te3nn.kernels import Graph

# Node features: invariant scalars + spin vectors
ir_in = o3.DIrreps("8x0e|0e + 8x0e|1o")
# Edge attributes: Y^l(r) (x) Y^lam(s) for l <= 1, lam <= 1
ir_edge = o3.DIrreps("0e|0e + 0e|1o + 1o|0e + 1o|1o")
ir_out = o3.DIrreps("8x0e|0e + 8x0e|1o + 8x1o|0e + 8x1o|1o")

instr = [
    (i, j, k, "uvu", True)
    for i, (_, ir1) in enumerate(ir_in)
    for j, (_, ir2) in enumerate(ir_edge)
    for k, (_, ir3) in enumerate(ir_out)
    if ir3 in ir1 * ir2
]

conv = o3.TensorProductConv(ir_in, ir_edge, ir_out, instr, backend="auto")
lin = o3.DecoupledLinear(ir_out, "8x0e|0e + 8x0e|0e + 8x0e|1o")
gate = nn.DecoupledGate(
    irreps_scalars="8x0e|0e", act_scalars=[torch.nn.functional.silu],
    irreps_gates="8x0e|0e", act_gates=[torch.sigmoid],
    irreps_gated="8x0e|1o",
)

N, E = 16, 64
graph = Graph(torch.randint(0, N, (E,)), torch.randint(0, N, (E,)), N)
x = ir_in.randn(N, -1)
w = torch.randn(E, conv.weight_numel)

# Block-expanded Kronecker edge tensor works on every device/backend (CPU, V100, and CUDA);
# on CUDA (sm>=80) with Triton active, pass (y_lat, y_spin) directly to avoid expanding y_edge:
r_vec = torch.randn(E, 3)
s_vec = torch.randn(E, 3)
y_lat = o3.spherical_harmonics([0, 1], r_vec, normalize=True, normalization="component")
y_spin = o3.spherical_harmonics([0, 1], s_vec, normalize=False, normalization="component")
y_edge = torch.cat(
    [(y_lat[:, sl_l, None] * y_spin[:, None, sl_s]).reshape(E, -1)
     for sl_l in (slice(0, 1), slice(1, 4)) for sl_s in (slice(0, 1), slice(1, 4))],
    dim=-1,
)

h = conv(x, y_edge, w, graph=graph)
h = gate(lin(h))
print("Decoupled block out:", h.shape, "| irreps:", gate.irreps_out)
```

> **Sorting pitfall (`DIrreps.sort` vs. `Irreps.sort`):** `DIrrep` sorts natural parities first (`0e|0e < 0e|0o < 0o|0e < 0o|0o < ...`), whereas `o3.Irrep` sorts as a plain tuple (`0oo < 0oe < 0eo < 0ee`). Always use `gate.irreps_in` when specifying the output irreps of the `DecoupledLinear` feeding into a `DecoupledGate`!

---

## 5. Hybrid Architecture: Non-SOC Backbone + `o3.Couple` + Zero-Init Perturbative SOC Readout

In most magnetic materials, Heisenberg/superexchange (non-SOC) dominates by 1–3 orders of magnitude over DMI and magnetic anisotropy (SOC). T-e3nn enables a clean **hybrid architecture**:

1. Run a deep **non-SOC backbone** in `DIrreps` (strictly invariant under independent spin rotations).
2. Read out the primary non-SOC energy $E_{\mathrm{noSOC}}$ from `0e|0e` blocks.
3. Apply the parameter-free orthogonal **`o3.Couple`** layer to map `DIrreps` $\to$ SOC `o3.Irreps` (performing $L\cdot S$ coupling on learned features; `.inverse()` exists whenever `jmax=None`).
4. Pass coupled features into a thin **zero-initialized SOC readout** producing $\Delta E_{\mathrm{SOC}}$ (`0ee`).

At initialization (epoch 0), $\Delta E_{\mathrm{SOC}} \equiv 0$, giving **exact `0.0` SOC leakage** under independent spin rotations, while gradients with respect to the SOC readout weights are non-zero so training smoothly turns on DMI and anisotropy wherever the data demands it:

```python
import torch
from te3nn import o3

class HybridReadout(torch.nn.Module):
    def __init__(self, irreps_nosoc: o3.DIrreps):
        super().__init__()
        self.irreps_nosoc = o3.DIrreps(irreps_nosoc)
        self.nosoc_energy = o3.DecoupledLinear(self.irreps_nosoc, "1x0e|0e")
        self.couple = o3.Couple(self.irreps_nosoc, jmax=2)
        self.soc_tp = o3.FullyConnectedTensorProduct(
            self.couple.irreps_out, self.couple.irreps_out, "1x0ee"
        )
        # Zero-init the SOC head: exact 0.0 SOC symmetry breaking at epoch 0,
        # while gradients w.r.t. soc_tp.weight remain non-zero!
        with torch.no_grad():
            self.soc_tp.weight.zero_()

    def forward(self, h_nosoc: torch.Tensor) -> torch.Tensor:
        e_nosoc = self.nosoc_energy(h_nosoc).squeeze(-1)
        h_soc = self.couple(h_nosoc)
        e_soc = self.soc_tp(h_soc, h_soc).squeeze(-1)
        return (e_nosoc + e_soc).sum()

ir_h = o3.DIrreps("4x0e|0e + 4x1o|1o + 4x0e|1o")
head = HybridReadout(ir_h).double()
h = ir_h.randn(10, -1, dtype=torch.float64)

# Verify exact invariance under an independent spin-only rotation at epoch 0
R_lat = torch.eye(3, dtype=torch.float64)
R_spin = o3.rand_matrix(dtype=torch.float64)
D_spin_only = ir_h.D_from_matrices(R_lat, R_spin)

e0 = head(h)
e_rot = head(h @ D_spin_only.T)
print(f"Epoch-0 spin-only rotation diff: {(e0 - e_rot).abs().item():.2e}")

# Verify SOC head receives non-zero gradients
e0.backward()
print(f"SOC head grad norm: {head.soc_tp.weight.grad.norm().item():.3e}")
```

---

## 6. Testing Magnetic Equivariance

- **SOC models (`o3.Irreps`):** Use `te3nn.util.test.assert_equivariant(fn, args_in, do_parity=True, do_time_reversal=True)`. Pass `"spin"` for any `"1eo"` axial T-odd vector input (spins, spin forces) and `"cartesian_points"` for `"1oe"` positions.
- **Non-SOC models (`o3.DIrreps`):** Transform inputs and outputs using `irreps.D_from_matrices(R_lattice, R_spin, k_inv=..., k_t=...)` with **independent** $R_{\mathrm{lattice}}, R_{\mathrm{spin}} \in SO(3)$ and $k_{\mathrm{inv}}, k_t \in \{0, 1\}$.
