# shellcheck shell=bash
# Shared environment of benchmarks/cluster/*.sbatch; sourced (never executed) after the job sets REPO_ROOT.
#
# Mirrors SpinGNN's jobs/*.sbatch conventions: GPU_TYPE selects the card (Tier-1 4090, 5090, h100, a100; the Tier-2
# aliases a800, a30, h800, h20 of the sm_80/sm_90 classes; v100 is the Tier-3 lane of roadmap 1.2), the checkout
# root comes from SLURM_SUBMIT_DIR (sbatch copies scripts into the spool,
# so BASH_SOURCE is not the checkout), the toolchain is the cluster's GCC 10.5 / CUDA 12.8 unless GCC_HOME/CUDA_HOME
# name another one, compute nodes have neither network nor git, and compile caches are private to the job (SpinGNN
# tools/ci/compile_cache.sh semantics). slurm_budget.py submits with --export=NONE plus a whitelist, so everything a
# job needs is derived here. Outside Slurm (a workstation: `CUDA_VISIBLE_DEVICES=0 GPU_TYPE=4090 bash <job>.sbatch`)
# the same checks apply; CUDA_VISIBLE_DEVICES must then select exactly one GPU.
#
# Provides: te3nn_fail, te3nn_warn, te3nn_check_gpu, te3nn_require_toolkit, te3nn_check_backends, te3nn_gpu_spec,
# te3nn_gpu_name_matches, te3nn_gpu_type_of, te3nn_job_tune_dir, te3nn_require_tool, PY, TE3NN_GPU_NAME, TE3NN_GPU_NAMES,
# TE3NN_GPU_CAPABILITY, TE3NN_GPU_TIER, TE3NN_GPU_MEMORY_GB, TE3NN_CUDA_TOOLKIT, TE3NN_RESULTS_ROOT, TE3NN_JOB_CACHE; after
# te3nn_check_gpu also TE3NN_GPU_DEVICE (the device name) and TE3NN_GPU_MEMORY_MIB (nvidia-smi memory.total).

te3nn_fail() {
  echo "ERROR: $*" >&2
  exit 2
}

te3nn_warn() {
  echo "WARNING: $*" >&2
}

TE3NN_GPU_TYPES="4090 5090 h100 a100 a800 a30 h800 h20 v100"
GPU_TYPE=${GPU_TYPE:?GPU_TYPE must be one of $TE3NN_GPU_TYPES}
# GPU_TYPE -> "model tokens, compute capability, roadmap 1.2 tier, nominal memory sizes in GB". The model tokens
# ("|"-separated alternatives) must appear as whole tokens of the device name, ignoring case, as in the benchmark
# driver's gpu_name_matches: A30 never matches an RTX A3000, H20 never an H200 or GH200, and every card keeps its own
# type, results directory and gates (A800/A30 are sm_80 and H800/H20 sm_90 like A100/H100, but Tier-2 cards with other
# SM counts, bandwidths or FP64 rates). Tier 3 (compute capability < 8.0): only the codegen and folded arms run.
# Keep in sync with GPU_TYPES in matrix.py (a test compares them).
te3nn_gpu_spec() {
  case "$1" in
    4090) echo "4090 8.9 1 24" ;;
    5090) echo "5090 12.0 1 32" ;;
    h100) echo "H100 9.0 1 80,94" ;;
    a100) echo "A100 8.0 1 40,80" ;;
    a800) echo "A800 8.0 2 40,80" ;;
    a30) echo "A30 8.0 2 24" ;;
    h800) echo "H800 9.0 2 80" ;;
    h20) echo "H20 9.0 2 96" ;;
    v100) echo "V100|V100S 7.0 3 16,32" ;;
    *) return 1 ;;
  esac
}
TE3NN_GPU_SPEC=$(te3nn_gpu_spec "$GPU_TYPE") ||
  te3nn_fail "GPU_TYPE must be one of $TE3NN_GPU_TYPES (Tier-2 aliases: a800 a30 h800 h20); got $GPU_TYPE"
read -r TE3NN_GPU_NAMES TE3NN_GPU_CAPABILITY TE3NN_GPU_TIER TE3NN_GPU_MEMORY_GB <<<"$TE3NN_GPU_SPEC"
TE3NN_GPU_NAME=${TE3NN_GPU_NAMES%%|*}
export TE3NN_GPU_NAME TE3NN_GPU_NAMES TE3NN_GPU_CAPABILITY TE3NN_GPU_TIER TE3NN_GPU_MEMORY_GB

# Whether device name $1 contains one of the "|"-separated model tokens $2 as a whole token, ignoring case.
te3nn_gpu_name_matches() {
  local tokens alternative
  local alternatives=()
  tokens=" $(printf '%s' "${1^^}" | tr -cs 'A-Z0-9' ' ') "
  IFS='|' read -r -a alternatives <<<"${2^^}"
  for alternative in "${alternatives[@]}"; do
    if [[ -n "$alternative" && "$tokens" == *" $alternative "* ]]; then
      return 0
    fi
  done
  return 1
}

# The GPU_TYPE of a device (name $1, compute capability $2), if the table knows it.
te3nn_gpu_type_of() {
  local type names capability _
  for type in $TE3NN_GPU_TYPES; do
    read -r names capability _ <<<"$(te3nn_gpu_spec "$type")"
    if [[ "$2" == "$capability" ]] && te3nn_gpu_name_matches "$1" "$names"; then
      echo "$type"
      return 0
    fi
  done
  return 1
}
# CUDA enumerates devices in PCI bus order like nvidia-smi, so one CUDA_VISIBLE_DEVICES index means one GPU for both.
export CUDA_DEVICE_ORDER=PCI_BUS_ID

: "${REPO_ROOT:?set REPO_ROOT (from SLURM_SUBMIT_DIR) before sourcing common.sh}"
if [[ ( ! -f "$REPO_ROOT/te3nn/__init__.py" && ! -f "$REPO_ROOT/e3nn/__init__.py" ) || ! -f "$REPO_ROOT/benchmarks/tensor_product.py" ]]; then
  te3nn_fail "$REPO_ROOT is not a T-e3nn checkout; submit from the checkout root (SLURM_SUBMIT_DIR)"
fi
cd "$REPO_ROOT" || te3nn_fail "cannot enter $REPO_ROOT"

# Overlay environment: V100 needs a base whose torch contains sm_70 code (torch 2.11.0+cu126, see the README).
if [[ "$TE3NN_GPU_TIER" == 3 ]]; then
  TE3NN_BENCH_ENV=${TE3NN_BENCH_ENV:-$REPO_ROOT/validation/env/te3nn-bench-cu126}
else
  TE3NN_BENCH_ENV=${TE3NN_BENCH_ENV:-$REPO_ROOT/validation/env/te3nn-bench-cu128}
fi
export TE3NN_BENCH_ENV

# Toolchain. An explicit GCC_HOME/CUDA_HOME must be valid; the SpinGNN defaults are used when present. Without a CUDA
# toolkit, LunaEquivariance/OpenEquivariance JIT builds and Nsight are unavailable (te3nn_require_toolkit).
if [[ -n "${GCC_HOME:-}" ]]; then
  [[ -x "$GCC_HOME/bin/gcc" ]] || te3nn_fail "GCC_HOME=$GCC_HOME has no executable bin/gcc"
elif [[ -x /data/app/gcc/10.5.0/bin/gcc ]]; then
  GCC_HOME=/data/app/gcc/10.5.0
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
  [[ -x "$CUDA_HOME/bin/nvcc" ]] || te3nn_fail "CUDA_HOME=$CUDA_HOME is not a CUDA toolkit (no executable bin/nvcc)"
  TE3NN_CUDA_TOOLKIT=1
elif [[ -x /data/app/cuda/12.8/bin/nvcc ]]; then
  CUDA_HOME=/data/app/cuda/12.8
  TE3NN_CUDA_TOOLKIT=1
else
  TE3NN_CUDA_TOOLKIT=0
  unset CUDA_HOME
  te3nn_warn "no CUDA toolkit (CUDA_HOME unset, none at /data/app/cuda/12.8): library JIT builds and Nsight are unavailable"
fi
export TE3NN_CUDA_TOOLKIT
# The chosen toolkit and compiler precede the system directories (a distribution nvcc in /usr/bin must not win).
toolchain_path="${GCC_HOME:+$GCC_HOME/bin:}${CUDA_HOME:+$CUDA_HOME/bin:}$TE3NN_BENCH_ENV/bin"
export PATH="$toolchain_path:/usr/bin:/bin:$PATH"
[[ -z "${CUDA_HOME:-}" ]] || export CUDA_HOME
if [[ -d /usr/local/gcc-10.5.0/lib64 ]]; then
  export LD_LIBRARY_PATH="/usr/local/gcc-10.5.0/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# Triton builds its launcher with the C compiler at first use; the library extensions need g++ as well.
command -v gcc >/dev/null 2>&1 || te3nn_fail "gcc is not available (GCC_HOME=${GCC_HOME:-unset}, PATH=$PATH)"
libstdcxx=$(gcc -print-file-name=libstdc++.so.6) || te3nn_fail "gcc -print-file-name failed (GCC_HOME=${GCC_HOME:-unset})"
if [[ "$libstdcxx" == /* && -f "$libstdcxx" ]]; then
  gcc_runtime=$(dirname -- "$libstdcxx")
  export LD_LIBRARY_PATH="$gcc_runtime${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
PY="$TE3NN_BENCH_ENV/bin/python"
[[ -x "$PY" ]] || te3nn_fail "missing $PY: run benchmarks/cluster/setup_env.sh on the login node first"

# Private, job-local caches, shared by the processes of this job: the benchmark driver keeps them by default
# (--jit-caches shared), so the first process of a job compiles Triton/Inductor kernels, the generated Triton sources
# and the LunaEquivariance/torch extensions, and later processes reuse them (cache state and first-step time are
# recorded per process; compilation stays in the warmup). --jit-caches isolated gives every measured process private
# empty caches instead.
if [[ -z "${TE3NN_JOB_CACHE:-}" ]]; then
  TE3NN_JOB_CACHE=$(mktemp -d "${TMPDIR:-/tmp}/te3nn-${SLURM_JOB_ID:-local}.XXXXXX") || te3nn_fail "mktemp failed"
fi
export TE3NN_JOB_CACHE
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$TE3NN_JOB_CACHE/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$TE3NN_JOB_CACHE/triton}"
export TE3NN_CACHE_DIR="${TE3NN_CACHE_DIR:-$TE3NN_JOB_CACHE/te3nn}"
export LUNAEQ_CACHE_DIR="${LUNAEQ_CACHE_DIR:-$TE3NN_JOB_CACHE/lunaeq}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$TE3NN_JOB_CACHE/torch_extensions}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TE3NN_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" ||
  te3nn_fail "cannot create the job caches under $TE3NN_JOB_CACHE"
# The generated-source cache must be private (e3nn.kernels rejects or re-permissions group/world-writable dirs);
# with umask 002, mkdir -p would leave it 0775.
chmod 700 "$TE3NN_CACHE_DIR" || te3nn_fail "cannot make $TE3NN_CACHE_DIR private (chmod 700)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
unset TRITON_INTERPRET PYTHONPATH
printf 'COMPILE_CACHE job=%s inductor=%s triton=%s te3nn=%s lunaeq=%s torch_extensions=%s\n' "$TE3NN_JOB_CACHE" \
  "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TE3NN_CACHE_DIR" "$LUNAEQ_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
echo "TOOLCHAIN gcc=$(command -v gcc) cuda_home=${CUDA_HOME:-none} nvcc=$(command -v nvcc || echo none) tier=$TE3NN_GPU_TIER"

TE3NN_RESULTS_ROOT=${TE3NN_RESULTS_ROOT:-$REPO_ROOT/validation/results/te3nn-v2}
export TE3NN_RESULTS_ROOT

# The tuning cache (Triton autotuning, backend="fastest" decisions) is configuration, not a JIT cache, and only the jobs
# that need it set it: matrix.py run/tune set TE3NN_TUNE_DIR and TE3NN_TRITON_AUTOTUNE per measured process from the
# plan; nsight_profile.sbatch stages a frozen cache or calls this for an empty job-local one (architecture defaults).
te3nn_job_tune_dir() {
  export TE3NN_TUNE_DIR="$TE3NN_JOB_CACHE/tune"
  mkdir -p "$TE3NN_TUNE_DIR" || te3nn_fail "cannot create $TE3NN_TUNE_DIR"
  chmod 700 "$TE3NN_TUNE_DIR" || te3nn_fail "cannot make $TE3NN_TUNE_DIR private (chmod 700)"
}

# A frozen benchmark copy older than this checkout's job scripts (before P3a) cannot run them: regenerate it.
te3nn_require_tool() {
  grep -q -- "$2" "$1" ||
    te3nn_fail "the frozen copy's $(basename -- "$1") predates this job script (no $2): regenerate the frozen tree, its manifest and the plan with the current driver (benchmarks/cluster/README.md)"
}

# A lane that compiles CUDA code (LunaEquivariance, OpenEquivariance JIT) or runs Nsight needs the toolkit.
te3nn_require_toolkit() {
  [[ "$TE3NN_CUDA_TOOLKIT" == 1 ]] || te3nn_fail "$* needs a CUDA toolkit: set CUDA_HOME to a CUDA 12.x toolkit with bin/nvcc"
}

# Roadmap 1.2 Tier-3 (v100, compute capability 7.0): only codegen and folded arms; triton only with
# TE3NN_TRITON_ALLOW_SM70=1 (experimental); the external libraries never.
te3nn_check_backends() {
  local backend
  [[ "$TE3NN_GPU_TIER" == 3 ]] || return 0
  for backend in "$@"; do
    case "$backend" in
      codegen | folded | none) ;;
      triton)
        [[ "${TE3NN_TRITON_ALLOW_SM70:-0}" == 1 ]] ||
          te3nn_fail "Tier-3: CC $TE3NN_GPU_CAPABILITY < 8.0 ($GPU_TYPE): triton falls back to folded below CC 8.0; set TE3NN_TRITON_ALLOW_SM70=1 for the experimental Triton path"
        echo "EXPERIMENTAL triton on $GPU_TYPE (CC $TE3NN_GPU_CAPABILITY, TE3NN_TRITON_ALLOW_SM70=1)"
        ;;
      *) te3nn_fail "Tier-3: CC $TE3NN_GPU_CAPABILITY < 8.0 ($GPU_TYPE): $backend needs compute capability >= 8.0; only codegen and folded run on this GPU" ;;
    esac
  done
}

# Exactly one visible, whole (non-MIG) GPU whose model and compute capability match GPU_TYPE. nvidia-smi ignores
# CUDA_VISIBLE_DEVICES, so the query is restricted to it explicitly (-i, same PCI-bus order as CUDA here). A MIG
# instance is refused: the protocol samples process memory per physical GPU UUID, and Nsight Compute cannot profile
# MIG slices on most clusters.
te3nn_check_gpu() {
  local rows name capability memory mig guess
  local visible=()
  if [[ -n "${CUDA_VISIBLE_DEVICES+set}" ]]; then
    if [[ -z "$CUDA_VISIBLE_DEVICES" || "$CUDA_VISIBLE_DEVICES" == NoDevFiles ]]; then
      te3nn_fail "CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES' hides every GPU"
    fi
    if [[ "$CUDA_VISIBLE_DEVICES" == *MIG-* ]]; then
      te3nn_fail "CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES' selects a MIG instance: the measurement protocol needs a whole GPU (request a node without MIG, e.g. a non-MIG partition or --gres type)"
    fi
    visible=(-i "$CUDA_VISIBLE_DEVICES")
  fi
  rows=$(nvidia-smi ${visible[@]+"${visible[@]}"} --query-gpu=name,uuid,compute_cap,driver_version,memory.total,mig.mode.current \
    --format=csv,noheader) || te3nn_fail "nvidia-smi ${visible[*]} failed on $(hostname)"
  if [[ $(printf '%s\n' "$rows" | grep -c .) -ne 1 ]]; then
    te3nn_fail "exactly one visible GPU is required (outside Slurm set CUDA_VISIBLE_DEVICES to one GPU), got: $rows"
  fi
  IFS=, read -r name _ capability _ memory mig <<<"$rows"
  capability=${capability// /}
  memory=${memory//[^0-9]/}
  mig=${mig// /}
  if ! te3nn_gpu_name_matches "$name" "$TE3NN_GPU_NAMES" || [[ "$capability" != "$TE3NN_GPU_CAPABILITY" ]]; then
    guess=$(te3nn_gpu_type_of "$name" "$capability" || true)
    te3nn_fail "allocated GPU '$rows' does not match GPU_TYPE=$GPU_TYPE (model $TE3NN_GPU_NAMES, sm $TE3NN_GPU_CAPABILITY)${guess:+: this card is GPU_TYPE=$guess}"
  fi
  if [[ "$mig" == Enabled ]]; then
    te3nn_fail "MIG mode is enabled on '$name': the measurement protocol needs a whole GPU (MIG disabled)"
  fi
  [[ -n "$memory" ]] || te3nn_fail "nvidia-smi reported no memory.total for '$name': $rows"
  TE3NN_GPU_DEVICE=$name
  TE3NN_GPU_MEMORY_MIB=$memory
  export TE3NN_GPU_DEVICE TE3NN_GPU_MEMORY_MIB
  echo "GPU $rows host=$(hostname) job=${SLURM_JOB_ID:-local} visible=${CUDA_VISIBLE_DEVICES:-all} tier=$TE3NN_GPU_TIER"
}
