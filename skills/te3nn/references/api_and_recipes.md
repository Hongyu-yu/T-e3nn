# T-e3nn API Reference & Runnable Recipes

Every code block in this file is self-contained and verified against T-e3nn (`te3nn==2.0.0`).

---

## 1. Core API Signatures

### Graph & Convolution
- `te3nn.kernels.Graph(edge_src, edge_dst, num_nodes, validate=True, *, schedule_by_degree=False)`
  - Lazily caches `dst_perm`, `dst_rowptr`, `src_perm`, `src_rowptr`; auto-invalidates on in-place edge mutation via `revision`.
  - Classmethod: `Graph.disjoint_union(graphs)`.
- `o3.TensorProductConv(irreps_in1, irreps_in2, irreps_out, instructions, shared_weights=False, internal_weights=False, backend="auto", chunk_size=None, edge_scale=1.0, irrep_normalization=None, path_normalization=None)`
  - Accepts `o3.Irreps` (SOC / $O(3)$) or `o3.DIrreps` / strings containing `"|"` (non-SOC).
  - Classmethod: `o3.TensorProductConv.from_tensor_product(tp, backend="auto", edge_scale=1.0, chunk_size=None)` (zero-copy wrapper sharing `tp`).
  - Forward: `conv(x, edge_attr, weight=None, edge_src=None, edge_dst=None, graph=None)` where `edge_attr` may be `[E, dim2]` or a tuple `(y_lat, y_spin)` for decoupled non-SOC.
  - Introspection: `conv.backend`, `conv.last_impl`, `conv.fallback_reason`, `conv.triton_config`, `conv.selected_backend` (`fastest`), `conv.nosoc_variant` (non-SOC).
- `o3.TensorProduct(..., backend="auto" | "codegen" | "triton")`
  - Standalone TP supporting weighted `uvu` (`mul2 >= 1`) and `uvw` (`shared_weights=True/False`) through 3rd-order derivatives in native e3nn layout.
  - Introspection: `tp.backend`, `tp.last_impl`, `tp.fallback_reason`.

### Magnetic Symmetry Frontends
- `o3.Irrep(l, p, t=1)` / `o3.Irreps(...)`: SOC $O(3)\times\mathbb{Z}_2^T$ (e.g., `"1oe"` bond, `"1eo"` spin, `"0ee"` energy).
- `o3.BipolarSphericalHarmonics(lmax_a, lmax_b, parity_a, parity_b, time_reversal_a, time_reversal_b, normalize_a=True, normalize_b=False, normalization="component", jmax=None, scale_a=1.0, scale_b=1.0)`
  - Functional forms:
    - `o3.bipolar_spherical_harmonics(lmax_a, lmax_b, a, b, parity_a, parity_b, time_reversal_a, time_reversal_b, ...)` *(degrees first)*
    - `te3nn.o3._bipolar.bond_spin(r, s, lmax_r, lmax_s, jmax=None, spin_scale=1.0)` *(vectors first)*
    - `te3nn.o3._bipolar.spin_spin(si, sj, lmax, jmax=None, spin_scale=1.0)` *(vectors first)*
- `o3.DIrrep(l, p, lam, t)` / `o3.DIrreps(...)`: Non-SOC $O(3)_{\mathrm{lat}}\times O(3)_{\mathrm{spin}}$ (syntax `"<l><p>|<lam><t>"`, no default for `t`).
  - `irreps.D_from_matrices(R_lattice, R_spin, k_inv=0, k_t=0)` for equivariance testing.
- `o3.DecoupledTensorProduct`, `o3.FullyConnectedDecoupledTensorProduct`, `o3.DecoupledLinear`, `nn.DecoupledGate`.
- `o3.Couple(irreps_in, jmax=None)`: Orthogonal `DIrreps -> Irreps` map; provides `.inverse(y)` when `jmax=None` (`truncated == False`).

### Opt-In Memory Fusions & Streaming MD
- **M3:** `o3.TensorProductConvRadial(conv, *, chunk_size=2048)`
  - Forward: `m3(x, edge_attr, h, L, bias=None, edge_src=None, edge_dst=None, graph=None)` — computes `conv(x, edge_attr, h @ L + bias)` without materializing `[E, weight_numel]`.
- **M4:** `o3.TensorProductConvLinear(conv, linear_2, *, block_size=1024)` (and functional `o3.fused_conv_linear(...)`)
  - Forward: `m4(x, edge_attr, weight=None, edge_src=None, edge_dst=None, graph=None, *, linear_weight=None, linear_bias=None)`.
- **M5:** `o3.StreamingConvolution(conv, edge_features, radial, *, max_edges=8192, max_nodes=1024)`
  - `stream(x, positions, graph, shifts=None)` (inference)
  - `stream.energy_and_forces(x, positions, graph, node_energy, shifts=None)` (returns `(energy, forces)` without a global tape).

### Hot Operators
- `o3.IndexedLinear(irreps_in, irreps_out, num_species, *, internal_weights=True)`
  - `plan = mod.prepare(species)` -> `mod(features, plan)`
  - `mod.weight_from_fctp(fctp_weight)` converts legacy one-hot `FullyConnectedTensorProduct` weights.
- `o3.Linear(..., grouped_gemm=None)`: Automatic CUDA grouped GEMM for `<= 4096` rows, strict R2 isolation.
- `o3.spherical_harmonics_batched(l, vectors, normalize, normalization="integral", parity=True, time_reversal=False)`: Evaluates `[..., V, 3]` or sequence of `[..., 3]` tensors in one compiler-visible pass.

---

## 2. Runnable Recipes

### Recipe 1: Standard $O(3)$ Multi-Layer Interaction Block (with `Graph` Reuse & `IndexedLinear`)

```python
import torch
from te3nn import o3, nn
from te3nn.kernels import Graph

class O3InteractionBlock(torch.nn.Module):
    def __init__(self, irreps_in, irreps_sh, irreps_out, num_species, radial_dim=16, avg_deg=6.0):
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_sh = o3.Irreps(irreps_sh)
        self.irreps_out = o3.Irreps(irreps_out)

        self.linear_1 = o3.Linear(self.irreps_in, self.irreps_in)
        self.self_conn = o3.IndexedLinear(self.irreps_in, self.irreps_out, num_species=num_species)

        instr, mid = [], []
        for i, (mul, ir1) in enumerate(self.irreps_in):
            for j, (_, ir2) in enumerate(self.irreps_sh):
                for ir3 in ir1 * ir2:
                    if ir3 in self.irreps_out:
                        instr.append((i, j, len(mid), "uvu", True))
                        mid.append((mul, ir3))
        self.conv = o3.TensorProductConv(
            self.irreps_in, self.irreps_sh, o3.Irreps(mid), instr, edge_scale=avg_deg ** -0.5
        )
        self.radial = torch.nn.Sequential(
            torch.nn.Linear(radial_dim, 32), torch.nn.SiLU(), torch.nn.Linear(32, self.conv.weight_numel)
        )
        self.linear_2 = o3.Linear(self.conv.irreps_out, self.irreps_out)

    def forward(self, x, edge_sh, edge_rad, graph, species_plan):
        h = self.linear_1(x)
        w = self.radial(edge_rad)
        h = self.conv(h, edge_sh, w, graph=graph)
        return self.linear_2(h) + self.self_conn(x, species_plan)

block = O3InteractionBlock("8x0e + 8x1o", "0e + 1o + 2e", "8x0e + 8x1o", num_species=3)
N, E = 24, 144
g = Graph(torch.randint(0, N, (E,)), torch.randint(0, N, (E,)), N)
plan = block.self_conn.prepare(torch.randint(0, 3, (N,)))
x = block.irreps_in.randn(N, -1)
edge_sh = o3.spherical_harmonics(block.irreps_sh, torch.randn(E, 3), normalize=True, normalization="component")
out = block(x, edge_sh, torch.randn(E, 16), g, plan)
print("O3InteractionBlock out:", out.shape)
```

### Recipe 2: SOC Magnetic Layer with `BipolarSphericalHarmonics`

```python
import torch
from te3nn import o3
from te3nn.kernels import Graph

bsh = o3.BipolarSphericalHarmonics(1, 1, parity_a=-1, parity_b=1, time_reversal_a=1, time_reversal_b=-1, normalize_a=True, normalize_b=False, jmax=1)
ir_in = o3.Irreps("4x0ee + 4x1eo")
instr, mid = [], []
for i, (mul, a) in enumerate(ir_in):
    for j, (_, b) in enumerate(bsh.irreps_out):
        for c in a * b:
            if c.l <= 1:
                instr.append((i, j, len(mid), "uvu", True))
                mid.append((mul, c))

conv = o3.TensorProductConv(ir_in, bsh.irreps_out, o3.Irreps(mid), instr)
N, E = 12, 48
g = Graph(torch.randint(0, N, (E,)), torch.randint(0, N, (E,)), N)
r_ij = torch.randn(E, 3, requires_grad=True)
s_j = torch.randn(E, 3, requires_grad=True)
out = conv(ir_in.randn(N, -1), bsh(r_ij, s_j), torch.randn(E, conv.weight_numel), graph=g)
g_r, g_s = torch.autograd.grad(out.pow(2).sum(), (r_ij, s_j))
print("SOC grad shapes:", g_r.shape, g_s.shape)
```

### Recipe 3: Hybrid Non-SOC + `Couple` + Zero-Init SOC Head + `DecoupledGate`

```python
import torch
from te3nn import o3, nn
from te3nn.kernels import Graph

ir_in = o3.DIrreps("4x0e|0e + 4x0e|1o")
ir_edge = o3.DIrreps("0e|0e + 0e|1o + 1o|0e + 1o|1o")
ir_mid = o3.DIrreps("4x0e|0e + 4x0e|1o + 4x1o|1o")
instr = [(i, j, k, "uvu", True) for i, (_, a) in enumerate(ir_in) for j, (_, b) in enumerate(ir_edge) for k, (_, c) in enumerate(ir_mid) if c in a * b]

conv = o3.TensorProductConv(ir_in, ir_edge, ir_mid, instr)
gate = nn.DecoupledGate("4x0e|0e", [torch.nn.functional.silu], "8x0e|0e", [torch.sigmoid], "4x0e|1o + 4x1o|1o")
lin_to_gate = o3.DecoupledLinear(ir_mid, gate.irreps_in)
couple = o3.Couple(gate.irreps_out, jmax=2)
nosoc_readout = o3.DecoupledLinear(gate.irreps_out, "1x0e|0e")
soc_readout = o3.FullyConnectedTensorProduct(couple.irreps_out, couple.irreps_out, "1x0ee")
with torch.no_grad():
    soc_readout.weight.zero_()

N, E = 10, 40
g = Graph(torch.randint(0, N, (E,)), torch.randint(0, N, (E,)), N)
y_lat = o3.spherical_harmonics([0, 1], torch.randn(E, 3), normalize=True, normalization="component")
y_spin = o3.spherical_harmonics([0, 1], torch.randn(E, 3), normalize=False, normalization="component")
y_edge = torch.cat(
    [(y_lat[:, sl_l, None] * y_spin[:, None, sl_s]).reshape(E, -1)
     for sl_l in (slice(0, 1), slice(1, 4)) for sl_s in (slice(0, 1), slice(1, 4))],
    dim=-1,
)
# On CUDA (sm>=80) with Triton active, pass (y_lat, y_spin) directly instead of y_edge
h = gate(lin_to_gate(conv(ir_in.randn(N, -1), y_edge, torch.randn(E, conv.weight_numel), graph=g)))
h_soc = couple(h)
e = (nosoc_readout(h) + soc_readout(h_soc, h_soc)).sum()
print("Hybrid total energy:", e.item(), "| couple.irreps_out:", couple.irreps_out)
```

### Recipe 4: M3 Radial Fusion, M4 Tail Fusion & M5 Streaming MD

```python
import torch
from te3nn import o3
from te3nn.kernels import Graph

conv = o3.TensorProductConv(
    "4x0e + 4x1o", "0e + 1o", "4x0e + 4x1o",
    [(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 0, "uvu", True)],
)
N, E, H = 16, 64, 8
g = Graph(torch.randint(0, N, (E,)), torch.randint(0, N, (E,)), N)
x = conv.irreps_in1.randn(N, -1)
y = conv.irreps_in2.randn(E, -1)

# M3
m3 = o3.TensorProductConvRadial(conv, chunk_size=16)
out_m3 = m3(x, y, torch.randn(E, H), torch.randn(H, conv.weight_numel), graph=g)

# M4
m4 = o3.TensorProductConvLinear(conv, o3.Linear(conv.irreps_out, "4x0e + 4x1o"), block_size=16)
out_m4 = m4(x, y, torch.randn(E, conv.weight_numel), graph=g)

# M5
radial = torch.nn.Linear(1, conv.weight_numel)
stream = o3.StreamingConvolution(
    conv,
    lambda disp, ids: (o3.spherical_harmonics("0e + 1o", disp, normalize=True, normalization="component"), disp.norm(dim=-1, keepdim=True)),
    radial,
    max_edges=24,
    max_nodes=8,
)
energy, forces = stream.energy_and_forces(x, torch.randn(N, 3), g, lambda h: h[:, :4].sum(-1))
print("M3/M4/M5 OK:", out_m3.shape, out_m4.shape, forces.shape)
```

### Recipe 5: `torch.export` / AOTInductor & CUDA Graph Deployment

```python
import torch
from te3nn import o3

class DeployConv(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = o3.TensorProductConv(
            "4x0e + 4x1o", "0e + 1o", "4x0e + 4x1o",
            [(0, 0, 0, "uvu", True), (0, 1, 1, "uvu", True), (1, 0, 1, "uvu", True), (1, 1, 0, "uvu", True)],
        )

    def forward(self, x, y, w, src, dst):
        return self.conv(x, y, w, src, dst)

m = DeployConv().eval()
x = m.conv.irreps_in1.randn(8, -1)
y = m.conv.irreps_in2.randn(24, -1)
w = torch.randn(24, m.conv.weight_numel)
src, dst = torch.randint(0, 8, (24,)), torch.randint(0, 8, (24,))

ep = torch.export.export(m, (x, y, w, src, dst))
assert torch.allclose(ep.module()(x, y, w, src, dst), m(x, y, w, src, dst))
print("Exported cleanly:", ep.module()(x, y, w, src, dst).shape)
```

### Recipe 6: Converting Legacy One-Hot FCTP Species Weights to `IndexedLinear`

```python
import torch
from te3nn import o3

num_species = 4
ir = o3.Irreps("4x0e + 4x1o")
fctp = o3.FullyConnectedTensorProduct(ir, f"{num_species}x0ee", ir)
idx_lin = o3.IndexedLinear(ir, ir, num_species=num_species)
with torch.no_grad():
    idx_lin.weight.copy_(idx_lin.weight_from_fctp(fctp.weight))

x = ir.randn(20, -1)
species = torch.randint(0, num_species, (20,))
onehot = torch.nn.functional.one_hot(species, num_species).to(x.dtype)
assert torch.allclose(idx_lin(x, species), fctp(x, onehot), rtol=1e-5, atol=1e-5)
print("Lossless FCTP -> IndexedLinear conversion verified!")
```
