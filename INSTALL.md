# Installation

T-e3nn installs under its own dedicated Python distribution and import namespace `te3nn==2.0.0` (`import te3nn`). It exports no top-level `e3nn` package, so `te3nn` and upstream `e3nn` can be installed and imported side-by-side in the same Python environment without conflicts.

> **Important:** Install PyTorch **first** with the CUDA (or CPU) build matching your hardware, then install `te3nn`.

## Hardware & PyTorch Matrix

| Hardware Tier | GPUs | Recommended PyTorch Build | Default `backend="auto"` Execution |
|---|---|---|---|
| **Tier-1 (Primary)** | NVIDIA RTX 4090 (`sm_89`), RTX 5090 (`sm_120`); A100 (`sm_80`) & H100 (`sm_90`, offline `ptxas` zero-spill verified) | `torch==2.11.0` (`+cu128`, bundles `triton==3.6.0`) | Native compiled **Triton** S-form kernels |
| **Tier-2 (Compatible)** | A800, A30 (`sm_80`), H800, H20 (`sm_90`); ROCm & XPU (dispatch implemented in code, unbenchmarked on real hardware) | `torch>=2.11.0` with Triton | Native compiled **Triton** S-form kernels |
| **Tier-3 (Legacy CUDA)** | NVIDIA Tesla V100 (`sm_70`), Turing (`sm_75`) | `torch==2.11.0+cu126` (the official wheel with `sm_70`) | Automatic graceful **`folded`** fallback (`sm<80` gated) |
| **CPU-only** | x86_64 / ARM64 | `torch>=2.11.0` (`+cpu`) | Pure-PyTorch **`folded`** (conv) / **`codegen`** (TP) |

---

## 1. CUDA 12.8 — RTX 4090, RTX 5090, A100, H100 (Recommended)

```bash
python3.10 -m venv ~/venvs/te3nn-cu128
source ~/venvs/te3nn-cu128/bin/activate

# 1. Install PyTorch 2.11.0 with CUDA 12.8 (includes Triton 3.6.0)
pip install --upgrade pip
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128

# 2. Clone and install T-e3nn v2.0
git clone https://github.com/Hongyu-yu/T-e3nn.git
cd T-e3nn
pip install -e .
```

> **Note on RTX 4090 (`sm_89`):** PyTorch's `cu128` wheel lists `sm_75, 80, 86, 90, 100, 120`. RTX 4090 runs binary-compatible `sm_86` PyTorch kernels while Triton compiles native `sm_89` PTX/SASS automatically.

---

## 2. CUDA 12.6 — Tesla V100 (`sm_70`, Tier-3)

PyTorch 2.11's official `cu128` wheels drop `sm_70`; use `+cu126` in a dedicated virtual environment for V100:

```bash
python3.10 -m venv ~/venvs/te3nn-cu126
source ~/venvs/te3nn-cu126/bin/activate

pip install --upgrade pip
pip install torch==2.11.0+cu126 --index-url https://download.pytorch.org/whl/cu126

git clone https://github.com/Hongyu-yu/T-e3nn.git
cd T-e3nn
pip install -e .
```

On V100 (`sm_70`), `backend="auto"` and `backend="triton"` automatically fall back to the deterministic pure-PyTorch `folded` backend (`conv.last_impl == "folded"`, with explanation in `conv.fallback_reason`). To experiment with Triton on `sm_7x` anyway, set `TE3NN_TRITON_ALLOW_SM70=1`.

---

## 3. CPU-Only Installation

Triton is **not** required for CPU usage; `te3nn` keeps `te3nn.kernels` lazy at import time and runs pure-PyTorch `folded` / `codegen` automatically:

```bash
python3.10 -m venv ~/venvs/te3nn-cpu
source ~/venvs/te3nn-cpu/bin/activate

pip install --upgrade pip
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu

git clone https://github.com/Hongyu-yu/T-e3nn.git
cd T-e3nn
pip install -e .
```

---

## 4. Optional External Comparison Backends (`luna` / `oeq`)

T-e3nn v2.0's default `backend="auto"` and `backend="triton"` are **100% pure-Python + Triton** and never depend on or delegate to external CUDA C++ libraries.

If you want to benchmark or opt into `backend="luna"`, `backend="oeq"`, or `backend="fastest"` (with `TE3NN_ALLOW_EXTERNAL=1`), you can install the optional adapters alongside `te3nn` without shadowing `te3nn` (use `--no-deps` in offline/isolated environments):

```bash
# Optional: NVIDIA sm_80+ only
pip install --no-deps LunaEquivariance==0.2.0
pip install --no-deps openequivariance==0.7.0
```

> **Note:** Because T-e3nn uses the dedicated `te3nn` package namespace, installing upstream `e3nn`, `LunaEquivariance`, or `openequivariance` in the same environment will not overwrite `te3nn`.

---

## 5. Verify Your Installation

```bash
python -c "
import torch, te3nn
from te3nn import o3
print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())
print('T-e3nn package version:', te3nn.__version__)
conv = o3.TensorProductConv('4x0e + 4x1o', '0e + 1o', '4x0e + 4x1o', [
    (0, 0, 0, 'uvu', True), (0, 1, 1, 'uvu', True),
    (1, 0, 1, 'uvu', True), (1, 1, 0, 'uvu', True),
])
print('Resolved backend:', conv.backend)
"
```

To run the CPU kernel and magnetic symmetry test suite:

```bash
pip install pytest
pytest tests/kernels/tensor_product_conv_test.py tests/o3/decoupled_test.py tests/o3/bipolar_test.py -q
```

To verify compiled Triton kernels on an `sm>=80` GPU:

```bash
pytest tests/kernels/triton_gpu_test.py -v -rs
```
