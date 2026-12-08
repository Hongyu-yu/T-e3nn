# T-e3nn v2 cluster workflow: P0 Luna bar and P2 Triton benchmarks

These scripts run the `conv-uvu-soc` benchmark family of `benchmarks/tensor_product.py`, the Triton GPU tests and
the Nsight profiles. Nothing in this directory submits a job by itself. The scripts support three ways to run, and
they are deliberately kept apart:

| Path | Where | How jobs start | Formal evidence (gates) |
|---|---|---|---|
| **A. SpinGNN cluster** (default, sections 1-8) | SpinGNN's Slurm cluster, `8-4090` / `8-5090` partitions | only through SpinGNN's budget controller `tools/ci/slurm_budget.py` (a dry run unless `--submit`) | yes |
| **B. Generic Slurm cluster** (section 9.1) | any other Slurm cluster with your own allocation | plain `sbatch --export=ALL,... --gres=gpu:<type>:1` under that cluster's own accounting | yes (the same protocol) |
| **C. Workstation** (section 9.2) | a machine without Slurm, e.g. RTX 4090 + RTX 5090 + V100 | `CUDA_VISIBLE_DEVICES=<i> GPU_TYPE=<type> bash benchmarks/cluster/<job>.sbatch` | no: informal plans only |

The V100 is a Tier-3 GPU (roadmap 1.2, compute capability 7.0 < 8.0); its lane (section 9.3) works on any of the
three paths but needs its own base environment and runs only the codegen and folded arms. The A100 and H100 (Tier-1,
float64 included) and their Tier-2 relatives A800/A30/H800/H20 have no partition in SpinGNN's budget controller: they
run on path B (or C for informal plans), section 9.5 has the complete sequence.

On path A the login node has network and git and compute nodes have neither, so everything a job needs
(environment, frozen sources, plans) is prepared on the login node first. The rules of path A (budget controller,
no raw `sbatch`) are SpinGNN's and do not apply elsewhere; the measurement protocol (frozen trees, manifests, 5
AB/BA pairs, no overwriting, stop at the first invalid measurement) applies everywhere it can.

| File | Runs on | Purpose |
|---|---|---|
| `setup_env.sh` | login node / workstation | overlay venv over a validated base (default SpinGNN's `spingnn-cu128`): T-e3nn from this checkout, LunaEquivariance 0.2.0 and openequivariance 0.7.0 with `--no-deps` |
| `common.sh` | (sourced) | job environment: `GPU_TYPE` (and its tier) check, root from `SLURM_SUBMIT_DIR`, toolchain, job caches |
| `gpu_tests.sbatch` | 1 GPU, 2 h | `preflight.py` (stack, arch list, T-e3nn source, backend and adapter checks), then the `tests/kernels` Triton GPU and interpreter tests |
| `bench_matrix.sbatch` | 1 GPU, 6 h | one plan of the P0/P2 matrix: numerical probe plus 5 AB/BA pairs per cell (`matrix.py run`) |
| `tune.sbatch` | 1 GPU, 4 h | pre-tunes a plan's triton/fastest cells into a fresh tuning cache (`matrix.py tune`, section 4.1) |
| `nsight_profile.sbatch` | 1 GPU, 2 h | Nsight Systems and Nsight Compute profiles of one cell for hypotheses H1-H5 (`profile_conv.py`) |
| `matrix.py` | login node / job | `plan` writes a validated plan; `run` executes it inside the allocation; `tune`, `freeze-tune` and `stage-tune` produce, freeze and stage tuning caches |
| `collect.py` | login node | Luna-bar table and gate verdicts (`matrix`), Nsight summaries (`ncu`, `nsys`), JUnit lane check (`junit`) |

All results land under `validation/results/te3nn-v2/<GPU_TYPE>/` in the T-e3nn checkout. `validation/` (also the
home of the overlay environments, frozen trees and plans) ignores itself in git. Nothing ever overwrites earlier
evidence: every run directory and summary must be new. Run the shell scripts with `bash` as shown (they are also
executable).

## 0. Prerequisites and rules (path A)

* A SpinGNN checkout `$SPINGNN_ROOT` with its validated environment (`tools/ci/install.sh --gpu 4090`, which
  builds `validation/env/spingnn-cu128`: CPython 3.10.20, torch 2.11.0+cu128) and its `tools/ci/slurm_budget.py`.
* The T-e3nn checkout `$TE3NN_ROOT` (branch `v2/p2`) on the shared file system; submit every job **from its root**
  (`SLURM_SUBMIT_DIR` is how the jobs find it; `#SBATCH --output=validation/results/...` is relative to it, and
  `setup_env.sh` creates `validation/results`).
* The cluster toolchain at the SpinGNN paths: `/data/app/cuda/12.8` (nvcc, nsys, ncu) and `/data/app/gcc/10.5.0`.
  `common.sh` puts the chosen `$GCC_HOME/bin` and `$CUDA_HOME/bin` before `/usr/bin` (a distribution nvcc never
  wins). An explicitly set `GCC_HOME`/`CUDA_HOME` must contain `bin/gcc`/`bin/nvcc`, otherwise the job stops; the
  SpinGNN defaults are used when present. Without a CUDA toolkit, jobs that need one (luna/oeq arms, whose CUDA
  extensions are compiled at first use, and Nsight) stop with a clear message; codegen, folded and triton arms do
  not need it (Triton ships its own `ptxas`; it needs `gcc`, which every job checks).
* `GPU_TYPE` is one of `4090`, `5090`, `h100`, `a100` (Tier-1), the Tier-2 aliases `a800`, `a30` (sm_80 class) and
  `h800`, `h20` (sm_90 class), or `v100` (Tier-3, section 9.3); jobs check the allocated card's model and compute
  capability (sm 8.9 / 12.0 / 9.0 / 8.0 / 7.0) with `nvidia-smi` restricted to `CUDA_VISIBLE_DEVICES` (`-i`;
  `common.sh` exports `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so CUDA and nvidia-smi number the GPUs alike). The model must
  appear as a whole token of the device name, ignoring case: `a100` accepts `A100-SXM4-40GB`, `A100-PCIE-40GB`,
  `A100 80GB PCIe`, `h100` the SXM `H100 80GB HBM3`, `H100 PCIe` and `H100 NVL`, while `a30` never accepts an
  `RTX A3000` and `h20` never an `H200` or `GH200`. Another known card fails with its type named (`this card is
  GPU_TYPE=a800`); every type keeps its own results directory and gates (the table is `te3nn_gpu_spec` in
  `common.sh` and `GPU_TYPES` in `matrix.py`, kept identical by a test). A GPU in MIG mode, or a MIG instance in
  `CUDA_VISIBLE_DEVICES`, is refused: process memory is sampled per physical GPU. `slurm_budget.py` currently knows
  the partitions `8-4090` and `8-5090` only, so H100/A100 cells cannot be submitted through it. On the SpinGNN
  cluster do not bypass the budget controller with a raw `sbatch`; extend SpinGNN's partition table (its owners'
  decision) or run those cells where a budgeted H100/A100 path exists (path B, section 9.5).
* Never edit a frozen tree, a frozen driver or a plan used by a queued or running job. Create a new frozen copy.
* Frozen trees, manifests and plans from before P3a (GPU types, memory expectations, tuning) must be regenerated with
  the current driver: `validate_plan` refuses plans without a tuning policy, formal conv reports need a tuning record,
  and the job scripts refuse a frozen `matrix.py` that lacks their options. Nothing was measured on a GPU before, so no
  evidence is lost.
* The budget is shared with SpinGNN (default 256 GPU-hours in SpinGNN's ledger); check `slurm_budget.py status`
  before submitting a matrix.

Shorthands used below (login node, in `$TE3NN_ROOT`):

```bash
cd "$TE3NN_ROOT"
PY=$TE3NN_ROOT/validation/env/te3nn-bench-cu128/bin/python
BUDGET="$SPINGNN_ROOT/validation/env/spingnn-cu128/bin/python $SPINGNN_ROOT/tools/ci/slurm_budget.py"
```

## 1. Environment (login node, once per checkout)

```bash
SPINGNN_ROOT=/path/to/SpinGNN bash benchmarks/cluster/setup_env.sh
```

The script never modifies the base environment. It creates `validation/env/te3nn-bench-cu128` whose
site-packages hold `00-te3nn-checkout.pth` (this checkout, so `import e3nn` is T-e3nn v2 even though the base
environment still contains the pinned v1.0 package) and `zz-spingnn-base.pth` (the base site-packages: torch,
triton, numpy, ...). It downloads hash-pinned `LunaEquivariance==0.2.0`, `openequivariance==0.7.0` (sdist only, built
into a wheel here; the build fetches its backend and LibTorch, and compiles the precompiled CUDA extension when
`CUDA_HOME` holds a toolkit), `ninja==1.13.2` and `pybind11==3.1.0`, installs them with `--no-deps` from that
wheelhouse, and constrains every pip call to `e3nn==0.5.0+spin`. It finally asserts that `e3nn.__version__` ends
with `+spin`, that `e3nn.__file__` **is** the checkout's own `e3nn/__init__.py` (the overlay lives inside the
checkout, so "somewhere under the checkout" would also accept an upstream e3nn installed into the overlay), the
versions and the helper imports, and writes `validation/env/te3nn-bench-cu128/te3nn-bench-env.json` (versions, torch
arch flags, wheel hashes, checkout HEAD, nvcc). Neither library is imported on the login node (no GPU);
`gpu_tests.sbatch` does that on a GPU node.

Knobs (all optional): `TE3NN_BASE_ENV` (another base venv; default `$SPINGNN_ENV`, else
`$SPINGNN_ROOT/validation/env/spingnn-cu128`), `TE3NN_BASE_TORCH` (the `torch.__version__` it must have, default
`2.11.0+cu128`; `TE3NN_BASE_CUDA` defaults to its tag, e.g. `cu126` -> `12.6`), `TE3NN_BASE_ARCH` (e.g. `sm_70`:
torch's compiled arch list must contain it, checked without a GPU through `torch._C._cuda_getArchFlags()`),
`TE3NN_BENCH_ADAPTERS` (`"luna oeq"` default, `luna`, `oeq` or `none`: skip the external libraries),
`TE3NN_BENCH_ENV` (the overlay; default `validation/env/te3nn-bench-<cuda tag>`) and `TE3NN_BENCH_ENV_REBUILD=1`
(replace an existing overlay). A rebuild only ever removes a directory that `setup_env.sh` created: the overlay holds
a marker `.te3nn-bench-overlay` naming that very directory, and `/`, `$HOME`, the checkout, the base environment and
any directory containing one of them are refused, both for creation and removal.

## 2. Freeze the measured sources (login node)

The protocol measures frozen copies, never the live checkout (`benchmarks/README.md`). Freeze `te3nn/` together
with `benchmarks/` (driver, adapters and these tools), then create the manifest with the frozen driver:

```bash
FROZEN=$TE3NN_ROOT/validation/frozen/p2-$(git rev-parse --short HEAD)
mkdir -p "$FROZEN" && cp -a te3nn benchmarks "$FROZEN"/ && find "$FROZEN" -name __pycache__ -prune -exec rm -rf {} +
"$PY" "$FROZEN/benchmarks/tensor_product.py" snapshot --source-root "$FROZEN" --revision-root "$TE3NN_ROOT" \
  --output "$FROZEN/manifest.json"
```

The v1.0 baseline arm (P0 "v1", and the P2 operator gate against v1.0) needs the v1.0 `e3nn/` tree
(`main@7533402`, release `0.5.0+spin`) from its own originating checkout, frozen with the **same** frozen driver
(both arms of a comparison must share `driver_sha256`):

```bash
git worktree add "$TE3NN_ROOT/validation/worktrees/v1.0" 7533402
V1=$TE3NN_ROOT/validation/frozen/v1.0
mkdir -p "$V1" && cp -a "$TE3NN_ROOT/validation/worktrees/v1.0/e3nn" "$V1"/
"$PY" "$FROZEN/benchmarks/tensor_product.py" snapshot --source-root "$V1" \
  --revision-root "$TE3NN_ROOT/validation/worktrees/v1.0" --output "$V1/manifest.json"
```

A v1.0 tree has no `o3.TensorProductConv`; its `codegen` arm measures the identical gather, `o3.TensorProduct`,
`index_add` sequence inline (`report["conv"]["implementation"] == "inline-v1-reference"`). Luna, OEq, folded and
triton arms need the v2 tree (`e3nn.kernels`). Plans record per arm whether its tree has the kernel layer; a
`codegen` arm on a tree without it is the v1.0 baseline of the P2 operator gate (section 6).

## 3. GPU tests and preflight

```bash
$BUDGET submit --sbatch benchmarks/cluster/gpu_tests.sbatch --gpu-type 4090 --gpus 1          # dry run
$BUDGET submit --sbatch benchmarks/cluster/gpu_tests.sbatch --gpu-type 4090 --gpus 1 --submit
$BUDGET status
```

Optional `--set` exports (values must not contain commas): `PYTEST_ARGS="..."` (default:
`tests/kernels/triton_gpu_test.py tests/kernels/triton_interpret_test.py`), `ADAPTERS="luna"` or `ADAPTERS=none`,
`REQUIRE_GPU_TESTS=N` and `GPU_TEST_PATTERN=REGEX` (below). Evidence in
`validation/results/te3nn-v2/4090/gpu-tests-<job>/`: `job.log`, `junit.xml`, `preflight.json`.

`preflight.json` is always written, also when torch, CUDA or e3nn are unusable (the failing step and its traceback
are recorded). The preflight applies the measurement child's settings (`CUBLAS_WORKSPACE_CONFIG=:4096:8`,
deterministic algorithms, TF32 off, `highest` float32 matmul precision, one thread) and checks: the stack; one
visible GPU of the expected name and compute capability; the arch list (`torch.cuda.get_arch_list()` must contain
the device's `sm_XY`, a binary-compatible `sm_XZ` with `Z <= Y` such as `sm_86` for the 4090's sm_89, or a
`compute_AB` PTX target `<= XY`; otherwise kernels would fail with "no kernel image is available" and the check says
which torch build to use); that `e3nn` is the checkout's own package; the registered kernel backends; one forward and
backward of each T-e3nn backend (codegen, folded, triton) on the GPU for the gate problem against a float64 CPU
reference (a gross-error guard with the executed path: triton must run Triton on Tier-1 GPUs, and must fall back to
folded with its `conv.fallback_reason` on Tier-3 GPUs); and every requested adapter for the gate problem (layer 2,
U=16, lmax=2, `spingnn-3408`): its construction runs the float64 comparison with the T-e3nn reference (output, first
and second derivatives required; the third order is recorded and is what `triple-backward` cells need) and the
instance check of section 8. Run this lane on every GPU type before its first matrix: it also catches a broken
overlay (missing ninja/nvcc, an upstream `e3nn`, a torch build without code for the card).

The JUnit check counts **GPU tests** only (`collect.py junit --require-executed N --gpu-tests REGEX`, default
pattern `gpu_test`, i.e. `tests/kernels/triton_gpu_test.py`): CPU interpreter tests alone never satisfy it, so a lane
whose GPU tests were all skipped fails.

## 4. Plans (login node)

A plan pins the frozen driver, two arms (backend, frozen root, manifest, its sha256 and source identity), the
protocol and the cells. Write it with the **frozen** copy's `matrix.py` (the controller and the driver must come from
the same copy):

```bash
"$PY" "$FROZEN/benchmarks/cluster/matrix.py" plan --output validation/plans/p2-luna-triton-gate.json \
  --baseline-backend luna --baseline-root "$FROZEN" --baseline-manifest "$FROZEN/manifest.json" \
  --candidate-backend triton --candidate-root "$FROZEN" --candidate-manifest "$FROZEN/manifest.json" \
  --layers 1 --num-features 16 --lmax 2 --graphs spingnn-3408 \
  --workloads inference backward double-backward triple-backward --dtypes float32
"$PY" "$FROZEN/benchmarks/cluster/matrix.py" run --plan validation/plans/p2-luna-triton-gate.json \
  --output /tmp/unused --gpu-type 4090 --dry-run                               # validates, prints the commands
```

Cells are the cross product of `--layers`, `--num-features`, `--lmax`, `--graphs`, `--dtypes` and `--workloads`.
`--jit-caches shared` (default) or `isolated` sets the JIT cache policy of every measured process (section 5).
`--gpu-type T` writes a plan for one GPU type: `run` refuses it on another type; on `a100`/`h100` the default dtypes
are float32 **and** float64 (roadmap 1.3; elsewhere float32, `--dtypes` overrides); and the plan records per cell and
arm a lower bound of the GPU memory the workload must hold at once (inputs, per-edge weights, returned derivatives,
cotangents and force targets; plus the per-edge output of the v1.0 `codegen` arm), with the expectation `FITS`,
`AT_RISK` (above half the usable memory) or `INFEASIBLE` (above 95 % of the nominal size) for every memory size of the
type (A100: 40 and 80 GB, H100: 80 and 94 GB). `--gpu-memory GB` names the part (default: the smallest); a formal
plan refuses cells predicted `INFEASIBLE` on it (`--predicted-infeasible drop` drops and records them, `keep` keeps
them; informal plans keep them, so the feasibility run records their out-of-memory evidence, `PREDICTED_INFEASIBLE`
lines list them), and `bench_matrix.sbatch` passes the device memory so that `run` refuses a plan written for a
larger part. `--tune-cache DIR` pins a frozen tuning cache (section 4.1), `--allow-external 0|1` (default 1) sets
`TE3NN_ALLOW_EXTERNAL` of the measured processes (whether `fastest` also considers Luna/OEq). Comparisons of the
roadmap:

| Purpose | baseline arm | candidate arm |
|---|---|---|
| P0 Luna bar against v1.0 | `luna` on `$FROZEN` | `codegen` on `$V1` |
| P0 controls | `luna` on `$FROZEN` | `oeq`, `folded` on `$FROZEN` |
| P2 "not slower than Luna" (roadmap 1.3) | `luna` on `$FROZEN` | `triton` on `$FROZEN` |
| P2 operator gate against v1.0 (roadmap 7) | `codegen` on `$V1` | `triton` on `$FROZEN` |
| informational: the dispatch layer of roadmap 1.3 (never a gate) | `luna` on `$FROZEN` | `fastest` on `$FROZEN` |

A `fastest` arm (`o3.TensorProductConv(backend="fastest")`) is measured with the full protocol, and its selection
(`conv.selected_backend`) is recorded per process; its cells are `INFORMATIONAL` (section 6). The gates compare
explicit backends only.

The primary set of roadmap 1.3 is layers {0, 1} x U {16, 32, 64} x lmax {1, 2, 3} x the three graphs x four passes,
float32 (A100/H100 also float64): 216 cells per GPU and comparison (432 on A100/H100). One cell costs 12 fresh processes (2 probe
runs, 10 formal runs of 20 warmup + 1000 steps), i.e. roughly `12 x (T_start + T_jit + 1020 x t_step)`:

* `T_start`: Python/torch import, the T-e3nn front end (`o3.TensorProduct` code generation: about 1 s for layer 2 at
  lmax 1, 2 s at lmax 2 and 5-6 s at lmax 3 on a development CPU; under 1 s for layer 1), the graph (up to 2 s for
  `md-10k`) and the inputs; luna/oeq arms add their float64 check and instance check (section 8);
* `T_jit`, the first warmup step (`report["conv"]["first_step_seconds"]`), outside the timed blocks. Triton compiles
  one kernel per CG group and operator (`a`, `b`, `cd` and the `c`-only and `d`-only variants, per dtype), each about
  0.4 s + 12 ms per CG non-zero (estimate). Layer 2 (`--layer 1`) has 5 CG groups at lmax 1, 15 at lmax 2 and 34 at
  lmax 3, i.e. about 2-11 s, 8-38 s and 21-105 s of cold compilation per process (inference compiles `a` only, the
  derivative workloads up to all five); layer 1 stays below 10 s. LunaEquivariance compiles its CUDA extension with
  nvcc at first use (not measured here; expect minutes). With the default `shared` job caches only the first process
  of a job that needs a kernel compiles it (the cell's numerical probes usually do), every later process loads it from
  the cache; with `isolated` caches every one of the 12 processes compiles cold;
* `t_step` is what the matrix measures.

Keep one plan within about 5 h of the 6 h job limit, split large sets by graph and layer, and order the work: the
gate shape (layer 2, U=16, lmax=2, `spingnn-3408`, 4 passes) first, then the U/lmax sweep on `spingnn-3408`, then
`omat-768`, then `md-10k`. The full matrix does not fit the default budget for every comparison and GPU; choose the
subset explicitly.

Before formal plans with large shapes, run a feasibility plan (`--informal --pairs 1 --warmup 2 --steps 5`) with the
same arms (same frozen copies and manifests): it reports timings and records every cell that runs out of memory (a
CUDA allocation, or the host allocator on the inputs, which are generated on the CPU) as `INFEASIBLE`, with the
evidence (the log, its sha256 and the matched line, per arm), and goes on with the next cell. Expect `md-10k` with
large U/lmax to be infeasible on 24/32 GB cards for some arms: the per-edge weights alone take 266250 edges x
weight_numel x 4 bytes, e.g. 16.5 GiB for layer 2, lmax 3, U=32 and 33 GiB at U=64, before any gradient (and the
v1.0 codegen arm also materializes per-edge outputs). Drop infeasible cells from formal plans: a formal plan that
runs out of memory stops like any invalid measurement. `collect.py` turns the feasibility evidence into gate
exclusions (section 6). The graphs are fixed-seed jittered lattices with radius-graph neighbour lists sorted by
`(dst, src)`: `spingnn-3408` (128 atoms, 3408 edges, 2 frames), `omat-768` (768 atoms, 37304 edges: the node/edge
counts of Luna's default workload), `md-10k` (10000 atoms, 266250 edges); `smoke` is for CPU tests only.

### 4.1 Tuning: pre-tune, freeze, measure in cache mode

Triton kernel configurations (the library's autotuner, `TE3NN_TRITON_AUTOTUNE`, `TE3NN_TUNE_DIR`) and the selections of
`backend="fastest"` (`$TE3NN_TUNE_DIR/fastest-v1.json`) are tuned once per GPU model before a matrix, never inside a
measured process:

1. **Tune** (GPU job, `tune.sbatch` with `PLAN`, `RUN_ID`): for every cell of the plan and every `triton` or `fastest`
   arm (one per backend and tree), one short fresh-process driver run (1 warmup step, 1 step) with
   `TE3NN_TRITON_AUTOTUNE=1` and one fresh `TE3NN_TUNE_DIR`, so exactly the measured problems, graph buckets, dtypes,
   operators and gradient modes are tuned. `tune.json` records the GPU (name, UUID, capability, memory), the runtime,
   every run with its status, executed path, selection and Triton configuration, and the content digest of the cache;
   it is rewritten atomically after every run (`RUNNING`), so a killed job keeps its progress. A run is `COMPLETED`
   only if its Triton kernels ran with tuned tiles (`conv.triton_config` source `tuned`) or, for `fastest`, a decision
   reached the cache, otherwise `UNTUNED`; `OUT_OF_MEMORY` (with its evidence) is a result too. Failed runs do not stop
   the others; `tune.json` ends `COMPLETE` when every run completed or ran out of memory, else `PARTIAL` (exit 1). Use a plan whose arms are `triton` and `fastest` (e.g. `--baseline-backend triton
   --candidate-backend fastest`): one cache then serves the Luna-bar, operator-gate and informational plans.
2. **Freeze** (login node): `matrix.py freeze-tune --tune-run validation/results/te3nn-v2/<T>/tune/<RUN_ID> --output
   validation/frozen/tune-<T>-<name>` copies `tune.json` and the cache to a new directory (never over an existing one);
   only a `COMPLETE` run with a non-empty cache is frozen.
3. **Pin** (login node): `matrix.py plan ... --tune-cache validation/frozen/tune-<T>-<name>` (a frozen cache only, never
   a tuning run) records the cache's digest, GPU type, device name and, per cell and arm, the launch units that the
   tuning run executed with tuned tiles (and `fastest`'s decision); the plan is refused unless every planned cell of every triton/fastest arm (same
   backend and manifest) was tuned successfully (a feasibility plan also accepts a cell whose tuning ran out of
   memory: that is what it records), and, for `fastest` arms, unless the cache was tuned with the plan's
   `TE3NN_ALLOW_EXTERNAL`. The plan's GPU type defaults to the cache's. A large matrix is tuned in several jobs:
   `SEED=<previous tune run>` (`tune --seed`, also an interrupted or `PARTIAL` one) copies the previous cache, keeps its
   finished runs and tunes the rest; a seed of another device model or stack stops the job (`SEED_MISMATCH`, never
   frozen).
4. **Measure** (`bench_matrix.sbatch`): `run` re-verifies the frozen cache, stages a private copy into
   `<run>/tuning/cache` (0700) and runs every measured process of both arms with `TE3NN_TRITON_AUTOTUNE=cache`,
   `TE3NN_TUNE_DIR=<run>/tuning/cache`, `TE3NN_BENCH_TUNE_DEVICE=<device name>` (the child refuses another GPU model),
   the plan's `TE3NN_ALLOW_EXTERNAL` and `TE3NN_FASTEST_CACHE=1`. After every run the controller checks that the
   recorded units ran with `source == "tuned"` (and `fastest` made the frozen decision); otherwise the measurement is
   invalid and the matrix stops (`collect.py` re-checks every report). A plan without `--tune-cache` measures the
   architecture defaults (`TE3NN_TRITON_AUTOTUNE=0`, an empty private directory). Other jobs (`gpu_tests.sbatch`) do
   not set the tuning variables.

The driver records the tuning record of every run (`report["measurement"]["tuning"]`) and the per-operator
configuration and selection (`report["conv"]["triton"]`, `["selected_backend"]`); a run whose tuning cache changes
while it executes is invalid (tuning, or a `fastest` decision missing from the frozen cache, inside a measured
process: the matrix stops), formal evidence never ran with `TE3NN_TRITON_AUTOTUNE=1`, and `compare-pairs` requires the
same tuning record for both arms of every pair. Give the feasibility and formal plans of one gate the same frozen
cache: `collect.py` identifies a tuned arm by its cache too.

**Carrying caches between nodes.** A frozen cache is a self-contained directory (`tune.json`, `cache/*.json`): copy it
with the frozen trees whose manifests it names (`rsync -a` or `tar` into `validation/frozen/` of the other checkout);
`plan --tune-cache` and `run` re-verify every file's digest. It is only valid for the GPU model and stack it was tuned
on (the library keys include the device name, capability and the torch/triton/code-generation versions; a cache of
another model would silently fall back to the architecture defaults in `cache` mode): tune each model and memory part
separately (`A100-SXM4-40GB` and `A100-SXM4-80GB` are different devices), on the same overlay environment as the
measurements. The library's own `python -m e3nn.kernels.backends.triton.tune` (export/import of its cache files, see
its `--help`) can move caches for ad-hoc use outside this workflow; measurements use only digest-pinned frozen caches.

## 5. Benchmark matrix

```bash
$BUDGET submit --sbatch benchmarks/cluster/bench_matrix.sbatch --gpu-type 4090 --gpus 1 \
  --set PLAN=validation/plans/p2-luna-triton-gate.json --set RUN_ID=p2-luna-triton-gate-4090-a     # dry run
$BUDGET submit --sbatch benchmarks/cluster/bench_matrix.sbatch --gpu-type 4090 --gpus 1 \
  --set PLAN=validation/plans/p2-luna-triton-gate.json --set RUN_ID=p2-luna-triton-gate-4090-a --submit
```

A shorter plan can reserve less: `--sbatch-opt=--time=03:00:00 --hours 3`. The job passes the device memory
(`--gpu-memory-mib`, from `nvidia-smi`) to `run`, which refuses a plan written for another GPU type or for a larger
memory part before the first cell, and sets the tuning environment of the measured processes (section 4.1). A formal
plan needs a Slurm allocation
(the reports record `SLURM_JOB_ID` as their allocation): `matrix.py run` refuses to start one without it, before the
first cell. In the job, `matrix.py run` executes for every cell, in order: one short run per arm with
`--tensor-output` and `compare-tensors` (fp32 `rtol=1.3e-6, atol=1e-5`, fp64 `rtol=1e-9, atol=1e-10`), then five
pairs AB, BA, AB, BA, AB of fresh processes, then `compare-pairs`. The first invalid or incomplete measurement (a
nonzero exit, unusable numerical evidence, invalid pair evidence) stops the whole matrix (`matrix.json` status
`ABORTED`); do not rerun into the same `RUN_ID`: plan the remaining cells again under a new one. A numerical
mismatch is kept as `NUMERICAL_FAIL` with its error magnitudes (`compare-tensors-diagnostics.json`: per tensor the
max absolute and relative error, the norm-wise relative error and the number of elements outside the tolerance;
`cell.json` names the failing tensors and the worst one) and the cell is still measured; a performance comparison
without the required gain is `PERFORMANCE_REJECTED`. Per cell: `cells/<cell>/cell.json`, `pairs.json`,
`compare-tensors.json`, `compare-tensors-diagnostics.json`, `compare-pairs.json`, `logs/`, and every run directory
with `report.json`, `samples.json`, `stdout.log`, `stderr.log`.

JIT caches: `common.sh` creates job-local caches for Triton, Inductor, the generated Triton sources
(`TE3NN_CACHE_DIR`), LunaEquivariance and torch extensions. With the default `--jit-caches shared` every measured
process of the job uses them, so Triton kernels are compiled once per job like Luna's extension, and both arms are
treated alike; with `isolated` every process gets private empty caches for all five (everything compiles cold in
every process). Either way compilation happens in the first warmup step and is reported separately
(`report["conv"]["first_step_seconds"]`; the path, state (`absent`/`empty`/`populated`) and scope
(`shared`/`process`) of every cache in `report["conv"]["jit_caches"]`; the policy in `report["measurement"]`, which
`compare-pairs` requires to be equal in both arms); it never enters the timed blocks. Adapter arms run their first
forward at construction (section 8), so part of their compilation is in `setup_seconds`. The driver enables
`torch.use_deterministic_algorithms(True)`, disables TF32 and runs OpenEquivariance in its deterministic mode; a
library that fails under these settings is an invalid measurement, not a reason to relax them. Arms run with their
library graph built once outside timing; benchmark graphs are pre-sorted, so no adapter permutes edges during
measurement (`report["conv"]["binding"]`). The construction's allocator footprint is kept in
`report["conv"]["setup_allocator"]` and the allocator peaks are reset after construction, so the cold and steady
allocator peaks cover warmup and measurement only.

## 6. Collect the Luna bar and the gate verdicts (login node)

```bash
"$PY" "$FROZEN/benchmarks/cluster/collect.py" matrix \
  --results validation/results/te3nn-v2/4090/matrix validation/results/te3nn-v2/5090/matrix \
  --json validation/results/te3nn-v2/luna-bar-$(date +%Y%m%d).json \
  --markdown validation/results/te3nn-v2/luna-bar-$(date +%Y%m%d).md
```

`collect.py` re-validates every report with the driver's formal `validate_report`, checks field by field that each
report is of the cell and arm it is counted for (family, pass, dtype, layer, U, lmax, graph, backend and the arm's
source tree; a report of another cell or arm makes the cell `INVALID`, with the mismatching field named; `matrix.py run`
applies the same check after every process and stops the matrix), and recomputes per arm the median per-step wall time (the driver's
`per_step_wall`), the median steady process GPU peak (NVML, the quantity `compare-pairs` gates), allocator peaks,
host RSS and first-step (JIT) time. Each cell gets one verdict:

* `PASS` / `FAIL` (cells with a Luna arm, roadmap 1.3): `PASS` iff median time(subject) <= median time(Luna) and
  median GPU peak(subject) <= 1.05 x Luna's; failures name `time` and/or `memory`. This is a performance verdict;
  the `numerical` column (the cell's `compare-tensors` probe) is the separate acceptance of roadmap 8 and is
  listed per GPU under "numerical failures" with the error magnitudes. fp32 second and third derivatives of two
  different kernels can exceed the fp32 tolerance through summation order alone (P1 status, decision 4): judge those
  with the fp64 cells and the fp64 checks of the GPU tests, and never relax a tolerance;
* `NO_BAR`: a valid comparison without a Luna arm (e.g. triton against v1.0 codegen); read its `compare-pairs` and
  operator-gate columns;
* `INFEASIBLE`: out-of-memory evidence from `matrix.py` (re-verified: the log must be unchanged and contain the
  matched line; otherwise the cell is `INVALID`);
* `INFORMATIONAL`: a cell with a `fastest` arm, measured and compared like any cell (its Luna ratios are listed when
  the other arm is Luna, its selection per arm in the metrics), never part of a gate;
* `EXPERIMENTAL` (triton on a Tier-3 GPU with `TE3NN_TRITON_ALLOW_SM70=1`), `NOT_FORMAL` (feasibility plans),
  `INVALID` (aborted cell or evidence that fails validation, including a report that did not run with the plan's
  tuning), `INCOMPLETE` (planned, never measured).

Gates are kept per GPU type and per comparison. Arms are identified by their label **and** their source manifest
(`triton@<manifest sha256 prefix>`; a triton or fastest arm measured with a frozen tuning cache also by the cache,
`triton@<manifest>+tune-<cache sha256 prefix>`), so cells measured from different frozen trees or tuning caches never
merge into one gate; give both arms of all plans of one gate the same frozen copies, manifests and tuning cache
(feasibility plans included). Tier-2 types (`a800`, `a30`, `h800`, `h20`) keep their per-cell verdicts as spot checks
and form no aggregate gate (roadmap 1.2), like Tier-3 types. Rows of plans written with `--gpu-type` carry the plan's
memory expectation (`memory_expectation`), which is never evidence. The summary gives, per GPU:

* the Luna-bar gate of each subject against Luna (roadmap 1.3): `FAIL` if any primary cell is not `PASS` (invalid and
  incomplete cells count), `PASS` once every primary cell (216, or 432 with float64) passed or is excluded,
  `INCOMPLETE` in between;
* the P2 operator gate against v1.0 (roadmap 7, P2; G2/G3) of each v2 arm measured against a v1.0 `codegen` arm: a
  cell passes iff `compare-pairs` accepted it (`PERFORMANCE_PASS`: >= 10 % median gain in every pair, <= 5 %
  regressions) and its median GPU peak is not above v1.0's (G3: ratio <= 1.0); the numerical acceptance of the same
  cells (forward and 1-3 derivatives, `compare-tensors`) is listed next to it and is required separately. The
  end-to-end P2 gates (SpinGNN training and MD steps) are not part of this collection;
* exclusions: a primary cell without formal measurements is excluded from a gate only if the gate's reference arm
  (Luna; v1.0 for the operator gate) ran out of memory on that GPU type, with the evidence path listed. If only the
  subject ran out of memory the cell fails the gate: it needs more memory than the reference;
* the numerical failures with their magnitudes and the infeasible cells. Tier-3 GPUs have no gates (roadmap 1.2).

The `compare-pairs` column is the separate section-8 performance gate; `PERFORMANCE_PASS` still requires the
numerical acceptance. For P0, the Luna arm's medians per cell are the Luna bar; copy the Markdown table, the summary
and the H1-H5 conclusions into your benchmark report (with GPU UUIDs from the reports) and
freeze the P2 targets there.

## 7. Nsight profiles for H1-H5

```bash
$BUDGET submit --sbatch benchmarks/cluster/nsight_profile.sbatch --gpu-type 4090 --gpus 1 \
  --set RUN_ID=h1h5-4090-a --set FROZEN=validation/frozen/p2-<rev> --set "BACKENDS=luna triton"   # then --submit
```

Optional exports: `LAYER`, `NUM_FEATURES`, `LMAX`, `GRAPH`, `WORKLOAD`, `DTYPE` (default: the gate cell, backward),
`WARMUP` (5), `STEPS` (1), `MANIFEST`, `NCU=0` (Nsight Systems only), `NSYS`/`NCU_BIN` (tool paths; default
`$CUDA_HOME/bin`), `TUNE_CACHE` (the matrix's frozen tuning cache, staged with `matrix.py stage-tune` and read in
`cache` mode; without it the profiles use `TE3NN_TRITON_AUTOTUNE=0`; a `fastest` arm requires it). The record of each
profile keeps the tuning record, the Triton configuration and the selection, and a profile whose tuning cache changed
fails. Each backend runs its warmup outside and `STEPS` steps inside a `cudaProfilerStart/Stop` range,
once under `nsys profile --capture-range=cudaProfilerApi` and once under `ncu --profile-from-start off`
(LaunchStats, Occupancy, SpeedOfLight sections plus the metrics below). `collect.py ncu` / `nsys` turn the CSV
exports into `ncu-summary.json` and `nsys-summary.json`:

| Hypothesis (roadmap 5.4) | Evidence | Summary field |
|---|---|---|
| H1 small channels leave lanes idle | `smsp__thread_inst_executed_per_inst_executed.ratio / 32`, `sm__warps_active` occupancy, registers, local loads/stores | `H1_lane_utilization`, `H1_achieved_occupancy_pct`, `H1_max_registers_per_thread`, `H1_local_spill_instructions` |
| H2 CG-body sharing saves work | FP32/FP64 FMA/ADD/MUL thread instructions, SM throughput | `H2_flops`, `H2_sm_throughput_pct` |
| H3 small in2, H4 weight traffic dominates | DRAM read+write bytes; compare with the roadmap 2.4 lower bound (about 57-62 MB per pass for layer 2, fp32) | `H3_H4_dram_bytes`, `arithmetic_intensity_flops_per_byte` |
| H5 launch overhead on small graphs | kernels and GPU kernel time per step on the timeline | `launches_per_step`, `gpu_kernel_seconds_per_step` |

`ERR_NVGPUCTRPERM` from ncu means the GPU performance counters are restricted to administrators; profile with
`NCU=0` and ask the cluster owners. The metric names follow Nsight Compute 2025; verify them with
`ncu --query-metrics` on the node if a newer release rejects one. A100/H100 specifics are in section 9.5. Profiles are diagnostics: never mix their timings
with matrix results. On Tier-3 GPUs only codegen and folded can be profiled (the default `BACKENDS` there; triton
with `TE3NN_TRITON_ALLOW_SM70=1`).

## 8. What the adapters rely on

Verified from the published LunaEquivariance 0.2.0 wheel and the openequivariance `v0.7.0` tag (details and file
references in `benchmarks/adapters/luna.py` and `oeq.py`): constructor signatures; uvu needs explicit
`shared_weights=False, internal_weights=False`; e3nn-identical normalization (`"none"` gives
`sqrt(path_weight)`, so the adapters pass `c * c` and check the normalized weights); Luna's `create_graph(src, dst,
num_nodes)` wants destination-sorted edges and does not check the order on CUDA when `num_nodes` is given; OEq's
`forward(X, Y, W, rows, cols, sender_perm)` takes receivers as `rows`. Its deterministic backward requires symmetric
directed adjacency with matching reverse-edge multiplicities, row-major sorted edges and `CoordGraph.transpose_perm`
as `sender_perm`. Both libraries use e3nn's per-edge weight layout for
SpinGNN problems (OEq's reordering is tested at construction and applied only if it is not the identity). Not
verifiable without a GPU, and therefore checked at construction on the GPU before any measurement: numerical
agreement and the second- and third-order autograd chains of both libraries.

Construction, inside the measured process: the library's float64 build runs the derivative probe on the GPU against
the T-e3nn float64 reference, which runs **on the CPU** (it never touches the measured GPU, so no cuBLAS workspace or
cached block of the reference can inflate the subject's or Luna's process memory). The OEq probe includes the reverse of every
sampled edge to satisfy its adjacency contract. The float64 build is then freed
(unless the cell is float64), the probe's blocks and torch's cuBLAS workspaces are released, and the measured build
(the cell's dtype, bound to the real graph) gets one forward on the real graph, compared on the destination nodes
`[0, k)` (at most 512 incoming edges, all other edge inputs zero) with the float64 CPU reference: its max-norm
relative error must stay within 1e-4 (float32) or 1e-9 (float64), a guard against binding, edge-order and weight-layout
errors; whether every element is also within the protocol's dtype tolerance is recorded. Every mismatch refuses the
run and keeps the error magnitudes (`adapter.info["verification"]`, `["instance_check"]`; `AdapterMismatch.details`
in the preflight).

## 9. Other environments

### 9.1 Path B: a generic Slurm cluster

Use plain `sbatch` from the checkout root; the scripts' `#SBATCH` header requests one untyped GPU, so name the card
and partition on the command line (command-line options override the header; GRES type names are site-specific,
`sinfo -o "%P %G"` lists them). Pass the variables with `--export=ALL,...` (values without commas). Build the overlay
first with `setup_env.sh` and a base environment you created (section 9.4), and point the jobs at your toolchain:

```bash
cd "$TE3NN_ROOT" && mkdir -p validation/results
sbatch --partition=<gpu partition> --gres=gpu:<rtx4090>:1 \
  --export=ALL,GPU_TYPE=4090,CUDA_HOME=/opt/cuda-12.8 benchmarks/cluster/gpu_tests.sbatch
sbatch --partition=<gpu partition> --gres=gpu:<rtx4090>:1 --time=03:00:00 \
  --export=ALL,GPU_TYPE=4090,CUDA_HOME=/opt/cuda-12.8,PLAN=validation/plans/p2-luna-triton-gate.json,RUN_ID=p2-gate-4090-a \
  benchmarks/cluster/bench_matrix.sbatch
```

The formal protocol is unchanged: a Slurm allocation, one GPU (Slurm's `CUDA_VISIBLE_DEVICES` selects it, and the
jobs check it), frozen trees, 5 AB/BA pairs, the gates of section 6. The budget controller of path A is SpinGNN's own
and plays no role here; respect the site's accounting.

### 9.2 Path C: a workstation without Slurm

Run the job scripts with `bash`; `CUDA_VISIBLE_DEVICES` must select exactly one GPU (indices as in `nvidia-smi -L`;
`common.sh` exports `CUDA_DEVICE_ORDER=PCI_BUS_ID`). There is no allocation, so formal plans are refused before the
first cell (`matrix.py run`); write informal plans, whose cells are `NOT_FORMAL` (or `INFEASIBLE`) and never enter
a gate:

```bash
cd "$TE3NN_ROOT"
CUDA_VISIBLE_DEVICES=0 GPU_TYPE=4090 CUDA_HOME=/usr/local/cuda-12.8 bash benchmarks/cluster/gpu_tests.sbatch
"$PY" "$FROZEN/benchmarks/cluster/matrix.py" plan --informal --pairs 1 --warmup 2 --steps 5 \
  --output validation/plans/ws-4090-luna-triton.json \
  --baseline-backend luna --baseline-root "$FROZEN" --baseline-manifest "$FROZEN/manifest.json" \
  --candidate-backend triton --candidate-root "$FROZEN" --candidate-manifest "$FROZEN/manifest.json"
CUDA_VISIBLE_DEVICES=0 GPU_TYPE=4090 CUDA_HOME=/usr/local/cuda-12.8 PLAN=validation/plans/ws-4090-luna-triton.json \
  RUN_ID=ws-4090-a bash benchmarks/cluster/bench_matrix.sbatch
```

Without a CUDA toolkit leave `CUDA_HOME` unset and use codegen/folded/triton arms only (luna/oeq arms and Nsight
stop with a message). The job caches live in `${TMPDIR:-/tmp}/te3nn-local.*` and are not removed; set
`TE3NN_JOB_CACHE=<dir>` to reuse one cache directory across runs (the recorded cache states then show it warm).

### 9.3 V100 / Tier-3 lane

The V100 (compute capability 7.0) is Tier-3 in roadmap 1.2: only the fallback paths are guaranteed. With
`GPU_TYPE=v100` (device name token `V100`, sm 7.0) the scripts allow only `codegen` and `folded` arms; `luna` and
`oeq` are rejected ("Tier-3: CC 7.0 < 8.0": LunaEquivariance needs compute capability >= 8.0, and the external
libraries are not run below it); `triton` falls back to folded in the library (`conv.last_impl == "folded"`, reason in
`conv.fallback_reason`) and runs Triton only with `TE3NN_TRITON_ALLOW_SM70=1`, as an experiment (`EXPERIMENTAL`,
never a gate; Triton officially needs compute capability 8.0). The GPU lane defaults to `ADAPTERS=none`, the
interpreter tests and `REQUIRE_GPU_TESTS=0`: its GPU evidence is the preflight (arch list, codegen/folded forward
and backward on the GPU against the CPU reference, triton's folded fallback); with `TE3NN_TRITON_ALLOW_SM70=1` it adds
the Triton GPU tests and requires them.

SpinGNN's torch 2.11.0+cu128 cannot run on a V100: the official 2.11.0 wheels are built for sm_75 and newer except
the +cu126 one. Per the public build script of the v2.11.0 tag (`.ci/manywheel/build_cuda.sh`), the Linux x86_64
arch lists are: cu126 `5.0 6.0 7.0 7.5 8.0 8.6 9.0` (the only one with sm_70, and without sm_120, so not for the
5090), cu128 `7.5 8.0 8.6 9.0 10.0 12.0`, cu129 `7.5 8.0 8.6 9.0 10.0 12.0+PTX`, cu130 `7.5 8.0 8.6 9.0 10.0 12.0`
(cp310 wheels exist for all four; the cu126 wheel requires `triton==3.6.0` like cu128). This was read from the build
script and the wheel metadata, not from the binaries: confirm on the machine with

```bash
/path/to/base-cu126/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch._C._cuda_getArchFlags())'
# expected: 2.11.0+cu126 12.6 sm_50 sm_60 sm_70 sm_75 sm_80 sm_86 sm_90  (get_arch_list() needs a visible GPU)
```

Build the V100 base and overlay once (login node or workstation, with network), then run the lane:

```bash
cd "$TE3NN_ROOT"
python3.10 -m venv /path/to/base-cu126
/path/to/base-cu126/bin/python -m pip install --upgrade pip==26.2.1
/path/to/base-cu126/bin/python -m pip install torch==2.11.0+cu126 --index-url https://download.pytorch.org/whl/cu126
/path/to/base-cu126/bin/python -m pip install -r .github/requirements-ci.txt     # numpy, scipy, sympy, pytest, ...
TE3NN_BASE_ENV=/path/to/base-cu126 TE3NN_BASE_TORCH=2.11.0+cu126 TE3NN_BASE_ARCH=sm_70 TE3NN_BENCH_ADAPTERS=none \
  bash benchmarks/cluster/setup_env.sh                           # creates validation/env/te3nn-bench-cu126
CUDA_VISIBLE_DEVICES=2 GPU_TYPE=v100 bash benchmarks/cluster/gpu_tests.sbatch    # workstation; or sbatch (9.1)
```

`GPU_TYPE=v100` jobs use `validation/env/te3nn-bench-cu126` by default (`TE3NN_BENCH_ENV` overrides it). A v100
matrix compares codegen and folded (and v1.0 codegen), e.g. `--baseline-backend codegen --candidate-backend folded`;
`collect.py` reports such cells but no gates. The SpinGNN budget controller has no V100 partition.

### 9.4 A base environment outside SpinGNN (Tier-1 cards)

Same recipe as 9.3 with the cu128 wheel (RTX 5090 needs sm_120, which cu126 lacks): `torch==2.11.0+cu128 --index-url
https://download.pytorch.org/whl/cu128`, then `TE3NN_BASE_ENV=/path/to/base-cu128 bash benchmarks/cluster/setup_env.sh`
(defaults: `TE3NN_BASE_TORCH=2.11.0+cu128`, both adapters; building openequivariance wants `CUDA_HOME` with a CUDA
12.8 toolkit). The measurement protocol requires CPython 3.10 and torch 2.11. The same base serves the A100 and H100
(section 9.5).

### 9.5 A100 / H100 (sm_80 / sm_90) and their Tier-2 relatives

Roadmap 1.2 makes the A100 (sm_80) and the H100 (sm_90) Tier-1 cards whose float64 cells are part of the gates
(roadmap 1.3: 432 primary cells per comparison). The A800, A30 (sm_80 class) and H800, H20 (sm_90 class) are Tier-2:
they share the lanes but keep their own `GPU_TYPE` (`a800`, `a30`, `h800`, `h20`), results directory and spot-check
verdicts, because their SM counts, bandwidths, memory and float64 rates differ (the H800 and H20 have about 1 TFLOPS
of float64); plans for them default to float32 cells (`--dtypes float32 float64` adds float64).

**Environment.** The torch 2.11.0+cu128 wheel contains sm_80 and sm_90 code (arch list `7.5 8.0 8.6 9.0 10.0 12.0`),
so the overlay `validation/env/te3nn-bench-cu128` serves these cards unchanged, over SpinGNN's validated
`spingnn-cu128` (section 1) or over a standalone base built with the recipe of section 9.4. The GPU lane's preflight
confirms it on the node (`arch_list`: `sass sm_80` / `sass sm_90`). The luna/oeq arms (and `fastest` with
`TE3NN_ALLOW_EXTERNAL=1`) compile their CUDA extensions at first use: give the jobs `CUDA_HOME` with a CUDA 12.8
toolkit. MIG partitions are refused (`te3nn_check_gpu`, preflight): request whole GPUs.

**Path B, the complete sequence.** SpinGNN's `slurm_budget.py` has no A100/H100 partition (only `8-4090` and
`8-5090`), so these cards run under a generic Slurm cluster's own accounting. From the checkout root, with the frozen
trees `$FROZEN` and `$V1` of section 2 (the partition, the GRES type and the toolkit path are site-specific:
`sinfo -o "%P %G"` lists the GRES names, e.g. `gpu:a100:1`, `gpu:a100_80g:1`, `gpu:h100:1`):

```bash
cd "$TE3NN_ROOT" && mkdir -p validation/results
T=h100                                            # a100 | h100; Tier-2: a800 | a30 | h800 | h20
SB=(--partition=<gpu partition> --gres=gpu:<gres type>:1)
X="ALL,GPU_TYPE=$T,CUDA_HOME=/opt/cuda-12.8"      # --export values must not contain commas
matrix() { "$PY" "$FROZEN/benchmarks/cluster/matrix.py" "$@"; }
arm() { echo --"$1"-backend "$2" --"$1"-root "$3" --"$1"-manifest "$3/manifest.json"; }  # arm NAME BACKEND ROOT
# 0. login node, once: overlay (section 1, or TE3NN_BASE_ENV=/path/to/base-cu128 for section 9.4), frozen trees
SPINGNN_ROOT=/path/to/SpinGNN bash benchmarks/cluster/setup_env.sh
# 1. GPU lane on the card: preflight (arch list, backends, Luna/OEq float64 checks) and the Triton GPU tests
sbatch "${SB[@]}" --export="$X" benchmarks/cluster/gpu_tests.sbatch
# 2. tuning (section 4.1): one triton+fastest plan per batch of cells, each job seeded by the previous one
matrix plan --output validation/plans/$T-tune-gate.json --gpu-type $T --informal --pairs 1 \
  $(arm baseline triton "$FROZEN") $(arm candidate fastest "$FROZEN") --layers 1 --num-features 16 --lmax 2
sbatch "${SB[@]}" --time=06:00:00 --export="$X,PLAN=validation/plans/$T-tune-gate.json,RUN_ID=$T-tune-1" \
  benchmarks/cluster/tune.sbatch
matrix plan --output validation/plans/$T-tune-sweep.json --gpu-type $T --informal --pairs 1 \
  $(arm baseline triton "$FROZEN") $(arm candidate fastest "$FROZEN") \
  --layers 0 1 --num-features 16 32 64 --lmax 1 2 3 --graphs spingnn-3408 omat-768 md-10k
sbatch "${SB[@]}" --time=06:00:00 \
  --export="$X,PLAN=validation/plans/$T-tune-sweep.json,RUN_ID=$T-tune-2,SEED=validation/results/te3nn-v2/$T/tune/$T-tune-1" \
  benchmarks/cluster/tune.sbatch                  # repeat with SEED=<the last run> until every cell ran once
# md-10k cells that do not fit end OUT_OF_MEMORY in tune.json (a result, the run can still be COMPLETE); formal plans
# then accept only cells with a completed tuning run, feasibility plans also the out-of-memory ones
LAST=validation/results/te3nn-v2/$T/tune/$T-tune-2   # the last run of the seeded chain
matrix freeze-tune --tune-run "$LAST" --output validation/frozen/tune-$T-a
TC=validation/frozen/tune-$T-a
# 3. feasibility (informal: every cell, predicted-infeasible ones included, records the INFEASIBLE evidence)
matrix plan --output validation/plans/$T-feasibility.json --informal --pairs 1 --warmup 2 --steps 5 --tune-cache $TC \
  $(arm baseline luna "$FROZEN") $(arm candidate triton "$FROZEN") --layers 0 1 --num-features 16 32 64 --lmax 1 2 3 \
  --graphs md-10k
sbatch "${SB[@]}" --export="$X,PLAN=validation/plans/$T-feasibility.json,RUN_ID=$T-feasibility-a" \
  benchmarks/cluster/bench_matrix.sbatch
# 4. formal plans in priority order (below); --gpu-memory 80 on an 80 GB A100 (the default is the smallest part)
matrix plan --output validation/plans/$T-p2-gate.json --tune-cache $TC \
  $(arm baseline luna "$FROZEN") $(arm candidate triton "$FROZEN")     # gate shape, 4 passes x float32/float64
sbatch "${SB[@]}" --export="$X,PLAN=validation/plans/$T-p2-gate.json,RUN_ID=$T-p2-gate-a" benchmarks/cluster/bench_matrix.sbatch
matrix plan --output validation/plans/$T-op-gate.json --tune-cache $TC \
  $(arm baseline codegen "$V1") $(arm candidate triton "$FROZEN")      # P2 operator gate against v1.0
matrix plan --output validation/plans/$T-fastest.json --tune-cache $TC \
  $(arm baseline luna "$FROZEN") $(arm candidate fastest "$FROZEN")    # informational, never a gate
# (submit each plan like the gate plan, with its own RUN_ID; then the sweeps of the priority order)
# 5. profiles of the gate cell with the same configurations, then the collection (section 6)
sbatch "${SB[@]}" --export="$X,RUN_ID=h1h5-$T-a,FROZEN=$FROZEN,TUNE_CACHE=$TC" benchmarks/cluster/nsight_profile.sbatch
sbatch "${SB[@]}" --export="$X,RUN_ID=h1h5-$T-fp64,FROZEN=$FROZEN,TUNE_CACHE=$TC,DTYPE=float64" \
  benchmarks/cluster/nsight_profile.sbatch
"$PY" "$FROZEN/benchmarks/cluster/collect.py" matrix --results validation/results/te3nn-v2/$T/matrix \
  --json validation/results/te3nn-v2/luna-bar-$T-$(date +%Y%m%d).json --markdown validation/results/te3nn-v2/luna-bar-$T-$(date +%Y%m%d).md
```

Every formal plan is written with `--tune-cache` of the same frozen cache (and the same frozen trees) as the
feasibility plan of its gate; `bench_matrix.sbatch` refuses a plan written for another `GPU_TYPE` or for more memory
than the allocated part has. A workstation with an A100/H100 (path C) runs the same steps with
`CUDA_VISIBLE_DEVICES=<i> GPU_TYPE=$T CUDA_HOME=... bash benchmarks/cluster/<job>.sbatch` and informal plans only.

**Priority order** (each step a separate plan, kept within about 5 h; every plan has float32 and float64 cells):

1. GPU lane and preflight; tuning of the gate shape (`tune-1` above);
2. the gate shape (layer 2 = `--layer 1`, U=16, lmax 2, `spingnn-3408`, 4 passes, float32 + float64 = 8 cells): Luna
   against triton (roadmap 1.3), v1.0 codegen against triton (the P2 operator gate), and the P0 bar (Luna against
   v1.0 codegen);
3. the U/lmax sweep on `spingnn-3408` (2 layers x 9 shapes x 4 passes x 2 dtypes = 144 cells per comparison), float32
   first; then `omat-768` likewise;
4. `md-10k`: the feasibility plan of all its cells first, then the formal cells that fit;
5. the informational `fastest` arm against Luna on the gate shape and wherever triton fails the Luna bar;
6. Nsight profiles (H1-H5) of the gate cell in float32 and float64.

**Predicted infeasible cells** (memory lower bounds of `matrix.py plan --gpu-type`, section 4; real peaks are higher,
so the feasibility run is the evidence and may find more). The fused arms are triton, folded, luna, oeq and fastest;
the v1.0 codegen arm also materializes the per-edge output. Layer 1 (`--layer 0`) and `spingnn-3408` always fit.

| Part | arms | `omat-768`, layer 2 | `md-10k`, layer 2 |
|---|---|---|---|
| 40 GB (A100/A800 40GB) | fused | float64: U=64 lmax 3 triple-backward | float32: 8 cells (U=32 lmax 3 backward, double-, triple-backward; U=64 lmax 2 triple-backward; U=64 lmax 3 all four); float64: 16 cells |
| 40 GB | v1.0 codegen in addition | 5 cells | 20 cells |
| 80 GB (A100/A800 80GB, H100, H800) | fused | none | float32: 3 cells (U=64 lmax 3 backward, double-, triple-backward); float64: 8 cells (U=32 lmax 3 backward, double-, triple-backward; U=64 lmax 2 triple-backward; U=64 lmax 3 all four) |
| 80 GB | v1.0 codegen in addition | 1 cell (float64 U=64 lmax 3 triple-backward) | 16 cells |

A gate excludes such a cell only with out-of-memory evidence of its reference arm (Luna, or v1.0 for the operator
gate) from a feasibility run on the same `GPU_TYPE` (section 6); a cell where only the subject runs out of memory fails
the gate. `matrix.py plan --gpu-type a100 --gpu-memory 40 --informal ...` prints the predicted cells of any selection
(`PREDICTED_INFEASIBLE` lines, counts in its JSON summary).

**Nsight on Ampere/Hopper.** CUDA 12.8 ships Nsight Systems and Nsight Compute releases that support sm_80 and sm_90.
`ERR_NVGPUCTRPERM` means the performance counters are restricted to administrators (driver option
`NVreg_RestrictProfilingToAdminUsers=1`, the default on many clusters): ask for a profiling-enabled node or partition,
or profile with `NCU=0` (Nsight Systems needs no counter permission). Nsight Compute locks the clocks to base by
default (`--clock-control base`) and serializes kernels, so its durations are not comparable with matrix timings;
H5 (launch overhead, the expected first limit on H100 per the P3a spec) is read from the Nsight Systems timeline
(`launches_per_step`, `gpu_kernel_seconds_per_step` against the wall time per step). The metrics of
`nsight_profile.sbatch` exist on both architectures; `dram__bytes_read.sum` / `dram__bytes_write.sum` count HBM traffic,
and the float64 cells' FLOPs come from the `smsp__sass_thread_inst_executed_op_d{fma,add,mul}_pred_on.sum` counters
(H2). If a newer release renames a metric, list the valid names with `ncu --query-metrics` on the node (or
`ncu --query-metrics --chip ga100` / `--chip gh100`). On a MIG-enabled GPU Nsight Compute cannot collect most
metrics; the jobs refuse MIG anyway.
