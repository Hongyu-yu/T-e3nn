#!/usr/bin/env bash
# P0/P2 conv-uvu-soc benchmark matrix on one GPU (roadmap 1.3 and 8). For every cell of PLAN, inside this one
# allocation: a numerical probe (one short run per arm, compare-tensors), then five alternating AB/BA pairs of
# fresh processes (20 warmup + 5 x 200 steps) judged by compare-pairs. The first invalid measurement stops the
# whole matrix. Plans are written on the login node by the frozen copy's matrix.py (benchmarks/cluster/README.md).
# Formal plans need a Slurm allocation; outside Slurm (workstation: `bash bench_matrix.sbatch`) only informal plans run.
# The tuning of the measured processes comes from the plan: its frozen tuning cache in TE3NN_TRITON_AUTOTUNE=cache mode
# (pre-tuned by tune.sbatch, frozen by matrix.py freeze-tune), or the architecture defaults; a plan written for another
# GPU_TYPE, or for more memory than the device has, is refused before the first cell.
# Variables (slurm_budget.py --set KEY=VALUE, values without commas):
#   GPU_TYPE  4090 | 5090 | h100 | a100 | v100, Tier-2 aliases a800 | a30 | h800 | h20 (exported by
#             slurm_budget.py --gpu-type; v100: codegen/folded arms only)
#   PLAN      plan JSON from matrix.py plan (absolute, or relative to the checkout root)
#   RUN_ID    unique name; results go to validation/results/te3nn-v2/<GPU_TYPE>/matrix/<RUN_ID>
#   TE3NN_BENCH_ENV  overlay environment (default validation/env/te3nn-bench-cu128; v100: te3nn-bench-cu126)
#   TE3NN_TRITON_ALLOW_SM70=1  v100 only: allow (experimental) triton arms
# Keep the plan within --time: a cell costs 12 fresh processes (see the README for estimates).
#SBATCH --job-name=te3nn-bench-matrix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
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

PLAN=${PLAN:?PLAN is required (a plan JSON written by matrix.py plan)}
RUN_ID=${RUN_ID:?RUN_ID is required (unique per matrix run)}
[[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || te3nn_fail "RUN_ID may only contain letters, digits, '.', '_' and '-'"
[[ -f "$PLAN" ]] || te3nn_fail "missing plan $PLAN"
OUT="$TE3NN_RESULTS_ROOT/$GPU_TYPE/matrix/$RUN_ID"
[[ ! -e "$OUT" ]] || te3nn_fail "refusing to overwrite $OUT"
# The plan pins its frozen driver; the controller must be the matrix.py of that same frozen copy.
DRIVER=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["driver"])' "$PLAN")
TOOL="$(dirname -- "$DRIVER")/cluster/matrix.py"
[[ -f "$TOOL" ]] || te3nn_fail "the plan's frozen benchmark copy has no cluster/matrix.py: $TOOL"
te3nn_require_tool "$TOOL" "--gpu-memory-mib"
read -r -a backends <<<"$("$PY" -c 'import json, sys; print(" ".join(a["backend"] for a in json.load(open(sys.argv[1]))["arms"].values()))' "$PLAN")"
external=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["protocol"].get("allow_external", "0"))' "$PLAN")
for backend in "${backends[@]}"; do
  if [[ "$backend" == luna || "$backend" == oeq || "$backend" == oeq-nondet ]]; then
    te3nn_require_toolkit "the $backend arm (JIT-compiled CUDA extension)"
  elif [[ "$backend" == fastest && "$external" == 1 ]]; then
    te3nn_require_toolkit "the fastest arm with TE3NN_ALLOW_EXTERNAL=1 (Luna/OEq candidates are JIT-compiled)"
  fi
done
mkdir -p "$(dirname -- "$OUT")"
te3nn_check_gpu
echo "MATRIX_START gpu=$GPU_TYPE tier=$TE3NN_GPU_TIER run_id=$RUN_ID plan=$PLAN driver=$DRIVER job=${SLURM_JOB_ID:-local}"
status=0
"$PY" "$TOOL" run --plan "$PLAN" --output "$OUT" --gpu-type "$GPU_TYPE" --gpu-memory-mib "$TE3NN_GPU_MEMORY_MIB" || status=$?
echo "MATRIX_END status=$([[ $status -eq 0 ]] && echo COMPLETE || echo ABORTED) gpu=$GPU_TYPE out=$OUT"
exit "$status"
