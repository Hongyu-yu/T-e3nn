#!/usr/bin/env bash
# Pre-tune the Triton configurations (and the backend="fastest" selections) of a plan's cells on one GPU, before the
# matrix that measures them (P3a). For every cell and every triton/fastest arm, one short fresh-process driver run
# with TE3NN_TRITON_AUTOTUNE=1 writes into one fresh tuning cache, so exactly the measured problems, graph buckets,
# dtypes and operators are tuned. Not a measurement: nothing here is evidence for a gate. Then, on the login node,
# freeze the result (matrix.py freeze-tune) and write the measured plans with --tune-cache; bench_matrix.sbatch measures
# both arms with TE3NN_TRITON_AUTOTUNE=cache on a private copy of the frozen cache (benchmarks/cluster/README.md).
# Variables (slurm_budget.py --set KEY=VALUE, values without commas):
#   GPU_TYPE  4090 | 5090 | h100 | a100, Tier-2 aliases a800 | a30 | h800 | h20 (slurm_budget.py --gpu-type); the
#             tuning cache belongs to that GPU model: tune on the card the matrix will run on
#   PLAN      plan JSON from matrix.py plan (its cells and arms; absolute, or relative to the checkout root)
#   RUN_ID    unique name; results go to validation/results/te3nn-v2/<GPU_TYPE>/tune/<RUN_ID>
#   SEED      optional previous tuning run (or frozen cache) of this GPU type to continue: its cache is copied and its
#             completed runs are kept, so tuning a large matrix accumulates over several jobs (same device and stack)
#   TE3NN_BENCH_ENV  overlay environment (default validation/env/te3nn-bench-cu128)
# Evidence: tune.json (GPU, runtime, every run with its status and Triton configuration, cache digest), cache/, runs/,
# logs/. The job fails (status 1) if a run failed; its tune.json is then PARTIAL.
#SBATCH --job-name=te3nn-tune
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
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
RUN_ID=${RUN_ID:?RUN_ID is required (unique per tuning run)}
[[ "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]] || te3nn_fail "RUN_ID may only contain letters, digits, '.', '_' and '-'"
[[ -f "$PLAN" ]] || te3nn_fail "missing plan $PLAN"
OUT="$TE3NN_RESULTS_ROOT/$GPU_TYPE/tune/$RUN_ID"
[[ ! -e "$OUT" ]] || te3nn_fail "refusing to overwrite $OUT"
# The controller must be the matrix.py of the plan's frozen benchmark copy (it runs that copy's driver).
DRIVER=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["driver"])' "$PLAN")
TOOL="$(dirname -- "$DRIVER")/cluster/matrix.py"
[[ -f "$TOOL" ]] || te3nn_fail "the plan's frozen benchmark copy has no cluster/matrix.py: $TOOL"
te3nn_require_tool "$TOOL" "def tune_matrix"
read -r -a backends <<<"$("$PY" -c 'import json, sys; print(" ".join(a["backend"] for a in json.load(open(sys.argv[1]))["arms"].values()))' "$PLAN")"
external=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["protocol"].get("allow_external", "0"))' "$PLAN")
te3nn_check_backends "${backends[@]}"
for backend in "${backends[@]}"; do
  if [[ "$backend" == fastest && "$external" == 1 ]]; then
    te3nn_require_toolkit "the fastest arm with TE3NN_ALLOW_EXTERNAL=1 (Luna/OEq candidates are JIT-compiled)"
  fi
done
mkdir -p "$(dirname -- "$OUT")"
te3nn_check_gpu
echo "TUNE_START gpu=$GPU_TYPE device='$TE3NN_GPU_DEVICE' run_id=$RUN_ID plan=$PLAN driver=$DRIVER job=${SLURM_JOB_ID:-local}"
status=0
seed=()
if [[ -n "${SEED:-}" ]]; then
  [[ -f "$SEED/tune.json" ]] || te3nn_fail "SEED=$SEED is not a tuning run (no tune.json)"
  seed=(--seed "$SEED")
fi
"$PY" "$TOOL" tune --plan "$PLAN" --output "$OUT" --gpu-type "$GPU_TYPE" --gpu-memory-mib "$TE3NN_GPU_MEMORY_MIB" \
  ${seed[@]+"${seed[@]}"} || status=$?
echo "TUNE_END status=$([[ $status -eq 0 ]] && echo COMPLETE || echo FAILED) gpu=$GPU_TYPE out=$OUT"
exit "$status"
