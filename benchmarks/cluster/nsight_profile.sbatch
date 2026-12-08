#!/usr/bin/env bash
# Nsight Systems and Nsight Compute profiles of one conv-uvu-soc cell, LunaEquivariance against T-e3nn's Triton
# kernels by default, for hypotheses H1-H5 (roadmap 5.4). Diagnostics only: never a formal measurement, never mixed
# with bench_matrix timings. Each backend runs warmup steps outside and STEPS steps inside a cudaProfilerStart/Stop
# range (profile_conv.py of the frozen copy), so only steady-state kernels are captured.
# Profiles use the configurations that the matrix measures: TUNE_CACHE (a frozen tuning cache, staged into the run
# directory and read with TE3NN_TRITON_AUTOTUNE=cache), or the architecture defaults (TE3NN_TRITON_AUTOTUNE=0); nothing
# is ever tuned inside a profiled process (profile_conv.py fails if the cache changes).
# Variables (slurm_budget.py --set KEY=VALUE, values without commas):
#   GPU_TYPE  4090 | 5090 | h100 | a100 | v100, Tier-2 aliases a800 | a30 | h800 | h20 (slurm_budget.py --gpu-type;
#             v100: codegen/folded only)
#   RUN_ID    unique name; results go to validation/results/te3nn-v2/<GPU_TYPE>/nsight/<RUN_ID>
#   FROZEN    frozen root (contains e3nn/ and benchmarks/); MANIFEST (default $FROZEN/manifest.json)
#   BACKENDS  space-separated backends (default "luna triton"; v100: "codegen folded")
#   LAYER (1) NUM_FEATURES (16) LMAX (2) GRAPH (spingnn-3408) WORKLOAD (backward) DTYPE (float32)
#   WARMUP (5) STEPS (1); NCU=0 skips Nsight Compute (GPU performance counters may be restricted to admins)
#   NSYS / NCU_BIN tool paths (default $CUDA_HOME/bin/nsys and $CUDA_HOME/bin/ncu)
#   TUNE_CACHE  frozen tuning cache of this GPU_TYPE (matrix.py freeze-tune output); default: architecture defaults
#SBATCH --job-name=te3nn-nsight
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=validation/results/slurm-%j.out
#SBATCH --error=validation/results/slurm-%j.err
set -Eeuo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}"
if [[ ! -f "$REPO_ROOT/benchmarks/cluster/common.sh" ]]; then
  echo "ERROR: submit from the T-e3nn checkout root (SLURM_SUBMIT_DIR=$REPO_ROOT)" >&2
  exit 2
fi
# shellcheck source=benchmarks/cluster/common.sh
source "$REPO_ROOT/benchmarks/cluster/common.sh"

RUN_ID=${RUN_ID:?RUN_ID is required (unique per profiling run)}
[[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || te3nn_fail "RUN_ID may only contain letters, digits, '.', '_' and '-'"
FROZEN=${FROZEN:?FROZEN is required (frozen root with e3nn/ and benchmarks/)}
MANIFEST=${MANIFEST:-$FROZEN/manifest.json}
TOOL="$FROZEN/benchmarks/cluster/profile_conv.py"
COLLECT="$FROZEN/benchmarks/cluster/collect.py"
[[ -f "$TOOL" && -f "$MANIFEST" ]] || te3nn_fail "missing $TOOL or $MANIFEST"
default_backends="luna triton"
[[ "$TE3NN_GPU_TIER" != 3 ]] || default_backends="codegen folded"  # Tier-3: no external libraries, no Triton
read -r -a backends <<<"${BACKENDS:-$default_backends}"
te3nn_check_backends "${backends[@]}"
for backend in "${backends[@]}"; do
  if [[ "$backend" == fastest && -z "${TUNE_CACHE:-}" ]]; then
    te3nn_fail "profile the fastest arm with the matrix's frozen tuning cache (TUNE_CACHE): without it the profiled process would time and select its backend anew"
  fi
done
if [[ -z "${NSYS:-}" || ( "${NCU:-1}" == "1" && -z "${NCU_BIN:-}" ) ]]; then
  te3nn_require_toolkit "Nsight (nsys/ncu from CUDA_HOME; or set NSYS and NCU_BIN)"
fi
for backend in "${backends[@]}"; do
  if [[ "$backend" == luna || "$backend" == oeq ]]; then
    te3nn_require_toolkit "the $backend arm (JIT-compiled CUDA extension)"
  fi
done
NSYS=${NSYS:-${CUDA_HOME:-}/bin/nsys}
NCU_BIN=${NCU_BIN:-${CUDA_HOME:-}/bin/ncu}
[[ -x "$NSYS" ]] || te3nn_fail "Nsight Systems not found: $NSYS"
if [[ "${NCU:-1}" == "1" && ! -x "$NCU_BIN" ]]; then
  te3nn_fail "Nsight Compute not found: $NCU_BIN (NCU=0 profiles with Nsight Systems only)"
fi
OUT="$TE3NN_RESULTS_ROOT/$GPU_TYPE/nsight/$RUN_ID"
[[ ! -e "$OUT" ]] || te3nn_fail "refusing to overwrite $OUT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
te3nn_check_gpu
if [[ -n "${TUNE_CACHE:-}" ]]; then
  te3nn_require_tool "$FROZEN/benchmarks/cluster/matrix.py" "def stage_tune"
  # A private copy of the frozen cache (verified against its digest); the profiles read it in cache mode.
  "$PY" "$FROZEN/benchmarks/cluster/matrix.py" stage-tune --tune-cache "$TUNE_CACHE" --output "$OUT/tuning" \
    --gpu-type "$GPU_TYPE" >"$OUT/tuning.env" || te3nn_fail "cannot stage the tuning cache $TUNE_CACHE"
  while IFS='=' read -r key value; do
    case "$key" in
      TE3NN_TRITON_AUTOTUNE | TE3NN_TUNE_DIR | TE3NN_BENCH_TUNE_DEVICE | TE3NN_ALLOW_EXTERNAL | TE3NN_FASTEST_CACHE)
        export "$key=$value"
        ;;
      *) te3nn_fail "unexpected stage-tune output: $key" ;;
    esac
  done <"$OUT/tuning.env"
else
  export TE3NN_TRITON_AUTOTUNE=0  # architecture defaults; never tune inside a profiled process
  te3nn_job_tune_dir
  unset TE3NN_BENCH_TUNE_DEVICE
fi
echo "TUNING autotune=$TE3NN_TRITON_AUTOTUNE tune_dir=$TE3NN_TUNE_DIR tuned_on=${TE3NN_BENCH_TUNE_DEVICE:-none}"
"$NSYS" --version || true
[[ "${NCU:-1}" != "1" ]] || "$NCU_BIN" --version

STEPS=${STEPS:-1}
cell=(--layer "${LAYER:-1}" --num-features "${NUM_FEATURES:-16}" --lmax "${LMAX:-2}" --graph "${GRAPH:-spingnn-3408}")
cell+=(--workload "${WORKLOAD:-backward}" --dtype "${DTYPE:-float32}" --warmup "${WARMUP:-5}" --steps "$STEPS")
# H1 occupancy, active lanes, registers and spills; H2 FLOPs and SM throughput; H3/H4 DRAM bytes (roadmap 5.4).
metrics=(
  gpu__time_duration.sum
  launch__registers_per_thread
  launch__occupancy_limit_registers
  sm__warps_active.avg.pct_of_peak_sustained_active
  smsp__thread_inst_executed_per_inst_executed.ratio
  smsp__sass_inst_executed_op_local_ld.sum
  smsp__sass_inst_executed_op_local_st.sum
  sm__throughput.avg.pct_of_peak_sustained_elapsed
  dram__bytes_read.sum
  dram__bytes_write.sum
  smsp__sass_thread_inst_executed_op_ffma_pred_on.sum
  smsp__sass_thread_inst_executed_op_fadd_pred_on.sum
  smsp__sass_thread_inst_executed_op_fmul_pred_on.sum
  smsp__sass_thread_inst_executed_op_dfma_pred_on.sum
  smsp__sass_thread_inst_executed_op_dadd_pred_on.sum
  smsp__sass_thread_inst_executed_op_dmul_pred_on.sum
)
METRICS=$(IFS=,; echo "${metrics[*]}")

echo "NSIGHT_START gpu=$GPU_TYPE run_id=$RUN_ID backends=${backends[*]} job=${SLURM_JOB_ID:-local}"
status=0
ncu_reports=()
nsys_reports=()
for backend in "${backends[@]}"; do
  common=(--source-root "$FROZEN" --manifest "$MANIFEST" --backend "$backend" "${cell[@]}")
  # H5: launches and GPU time per steady-state step on the timeline.
  if "$NSYS" profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda,nvtx --sample=none \
    --cpuctxsw=none --output "$OUT/nsys-$backend" "$PY" "$TOOL" "${common[@]}" --output "$OUT/nsys-$backend.json" &&
    "$NSYS" stats --report cuda_gpu_kern_sum --format csv --output "$OUT/nsys-$backend" "$OUT/nsys-$backend.nsys-rep"; then
    nsys_reports+=(--report "$backend=$OUT/nsys-${backend}_cuda_gpu_kern_sum.csv")
  else
    echo "NSIGHT_FAIL tool=nsys backend=$backend" >&2
    status=1
  fi
  if [[ "${NCU:-1}" == "1" ]]; then
    if "$NCU_BIN" --profile-from-start off --target-processes all --section LaunchStats --section Occupancy \
      --section SpeedOfLight --metrics "$METRICS" --export "$OUT/ncu-$backend" \
      "$PY" "$TOOL" "${common[@]}" --output "$OUT/ncu-$backend.json" &&
      "$NCU_BIN" --import "$OUT/ncu-$backend.ncu-rep" --csv --page raw >"$OUT/ncu-$backend.csv"; then
      ncu_reports+=(--report "$backend=$OUT/ncu-$backend.csv")
    else
      echo "NSIGHT_FAIL tool=ncu backend=$backend (ERR_NVGPUCTRPERM means restricted performance counters)" >&2
      status=1
    fi
  fi
done
if ((${#nsys_reports[@]})); then
  "$PY" "$COLLECT" nsys "${nsys_reports[@]}" --steps "$STEPS" --json "$OUT/nsys-summary.json" || status=1
fi
if ((${#ncu_reports[@]})); then
  "$PY" "$COLLECT" ncu "${ncu_reports[@]}" --json "$OUT/ncu-summary.json" || status=1
fi
echo "NSIGHT_END status=$([[ $status -eq 0 ]] && echo PASS || echo FAIL) gpu=$GPU_TYPE out=$OUT"
exit "$status"
