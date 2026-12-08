#!/usr/bin/env bash
# T-e3nn v2 P2 GPU lane: environment/backend/adapter preflight, then the tests/kernels Triton GPU and interpreter tests.
# On the SpinGNN cluster submit from the T-e3nn checkout root through SpinGNN's budget controller (dry run first);
# elsewhere use plain sbatch or run it with bash on a workstation (benchmarks/cluster/README.md). Variables (pass with
# slurm_budget.py --set KEY=VALUE, values without commas):
#   GPU_TYPE    4090 | 5090 | h100 | a100 | v100, Tier-2 aliases a800 | a30 | h800 | h20 (slurm_budget.py --gpu-type)
#   PYTEST_ARGS pytest selection (default: the Triton GPU and interpreter test files; Tier-3/v100: the interpreter
#               tests only, plus the GPU tests with TE3NN_TRITON_ALLOW_SM70=1)
#   ADAPTERS    adapters to build and verify in the preflight (default "luna oeq"; v100: "none", the only choice)
#   REQUIRE_GPU_TESTS  executed GPU tests the lane needs (default 1; v100: 0, or 1 with TE3NN_TRITON_ALLOW_SM70=1;
#               the preflight's backend checks are then the lane's GPU evidence). CPU interpreter tests never count.
#   GPU_TEST_PATTERN   regex selecting the GPU tests in the JUnit report (default gpu_test)
#   TE3NN_TRITON_ALLOW_SM70=1  Tier-3 only: run the experimental Triton path (recorded as such)
#   TE3NN_BENCH_ENV  overlay environment (default validation/env/te3nn-bench-cu128; v100: te3nn-bench-cu126)
# Evidence: validation/results/te3nn-v2/<GPU_TYPE>/gpu-tests-<job>/ (job.log, preflight.json, junit.xml).
#SBATCH --job-name=te3nn-gpu-tests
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

default_adapters="luna oeq"
default_tests="tests/kernels/triton_gpu_test.py tests/kernels/triton_interpret_test.py"
default_required=1
if [[ "$TE3NN_GPU_TIER" == 3 ]]; then
  # Tier-3 (roadmap 1.2): no external libraries; Triton GPU tests only as the explicit experiment.
  default_adapters=none
  if [[ "${TE3NN_TRITON_ALLOW_SM70:-0}" != 1 ]]; then
    default_tests="tests/kernels/triton_interpret_test.py"
    default_required=0
  fi
fi
read -r -a adapters <<<"${ADAPTERS:-$default_adapters}"
read -r -a pytest_args <<<"${PYTEST_ARGS:-$default_tests}"
required=${REQUIRE_GPU_TESTS:-$default_required}
[[ "$required" =~ ^[0-9]+$ ]] || te3nn_fail "REQUIRE_GPU_TESTS must be a number, got $required"
te3nn_check_backends "${adapters[@]}"
if [[ "$TE3NN_GPU_TIER" == 3 && "${TE3NN_TRITON_ALLOW_SM70:-0}" == 1 ]]; then
  te3nn_check_backends triton  # announces the experimental Triton path
fi
for adapter in "${adapters[@]}"; do
  if [[ "$adapter" == luna || "$adapter" == oeq ]]; then
    te3nn_require_toolkit "the $adapter adapter (JIT-compiled CUDA extension)"
  fi
done

OUT="$TE3NN_RESULTS_ROOT/$GPU_TYPE/gpu-tests-${SLURM_JOB_ID:-local-$$}"
[[ ! -e "$OUT" ]] || te3nn_fail "refusing to overwrite $OUT"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1
te3nn_check_gpu
echo "GPU_TESTS_START gpu=$GPU_TYPE tier=$TE3NN_GPU_TIER job=${SLURM_JOB_ID:-local} out=$OUT adapters=${adapters[*]}"
echo "GPU_TESTS_SELECTION pytest=${pytest_args[*]} required_gpu_tests=$required pattern=${GPU_TEST_PATTERN:-gpu_test}"
status=0
"$PY" benchmarks/cluster/preflight.py --checkout "$REPO_ROOT" --gpu-name "$TE3NN_GPU_NAMES" \
  --capability "$TE3NN_GPU_CAPABILITY" --adapters "${adapters[@]}" --output "$OUT/preflight.json" || status=1
# The interpreter tests start their own TRITON_INTERPRET=1 subprocesses; the GPU tests skip without CUDA.
"$PY" -m pytest "${pytest_args[@]}" -q -ra -p no:cacheprovider --junitxml="$OUT/junit.xml" || status=1
if [[ -f "$OUT/junit.xml" ]]; then
  "$PY" benchmarks/cluster/collect.py junit --junit "$OUT/junit.xml" --require-executed "$required" \
    --gpu-tests "${GPU_TEST_PATTERN:-gpu_test}" || status=1
else
  echo "ERROR: pytest wrote no JUnit report" >&2
  status=1
fi
echo "GPU_TESTS_END status=$([[ $status -eq 0 ]] && echo PASS || echo FAIL) gpu=$GPU_TYPE out=$OUT"
exit "$status"
