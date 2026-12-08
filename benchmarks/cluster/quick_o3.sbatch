#!/usr/bin/env bash
#SBATCH --job-name=te3nn-o3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --output=validation/results/quick-o3-%j.out
#SBATCH --error=validation/results/quick-o3-%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=02:00:00
set -Eeuo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
frozen=${FROZEN:-$REPO_ROOT/validation/frozen/phase0-482f7c2-closure.ccsbYO}
# Content-addressed Luna builds are architecture-specific. Reuse the Phase 0 sm_120 cache.
if [[ $GPU_TYPE == 5090 ]]; then
  export LUNAEQ_CACHE_DIR=${LUNAEQ_CACHE_DIR:-$REPO_ROOT/validation/results/phase0-5090-closure.ThBk8Q/lunaeq}
else
  export LUNAEQ_CACHE_DIR=${LUNAEQ_CACHE_DIR:-$REPO_ROOT/benchmarks/.o3-cache/$GPU_TYPE/lunaeq}
fi
# shellcheck source=benchmarks/cluster/common.sh
source "$REPO_ROOT/benchmarks/cluster/common.sh"
te3nn_check_gpu
te3nn_require_toolkit "O(3) benchmark"
te3nn_job_tune_dir
export PYTHONPATH="$frozen"
export PYTHONDONTWRITEBYTECODE=1
export TE3NN_TRITON_AUTOTUNE=0
export MAX_JOBS="$SLURM_CPUS_PER_TASK" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
out=${O3_RESULTS:-$REPO_ROOT/results/o3-runs}
mkdir -p "$out"
exec "$PY" -u "$REPO_ROOT/benchmarks/quick_o3_bench.py" --device cuda --source-root "$frozen" \
  --output "$out/$SLURM_JOB_ID.jsonl" "$@"
