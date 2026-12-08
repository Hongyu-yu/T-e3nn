# Tensor-product measurements

Measurement execution requires Python 3.10 and the pinned PyTorch 2.11 environment.
The pure protocol helpers and their tests preserve the library's Python 3.7 and
older Torch CI compatibility; they do not relax the measurement runtime guard.
The library's Python compatibility is unchanged. All numerical execution,
profiling and tests run inside Slurm; snapshot creation uses only the standard
library and Git on the submission host. GPU submission belongs to the project
budget controller.

First freeze each arm's complete `e3nn/` tree. Create an individual manifest on
the submission host with `snapshot --source-root FROZEN_ROOT --revision-root
ORIGINATING_GIT_CHECKOUT --output MANIFEST`. It records the actual revision,
checkout dirty list, complete Python content map, source root and driver hash.
The frozen source map, rather than the revision alone, identifies execution.
Freeze the benchmark driver as well; do not edit a driver used by running jobs.

The `run` command launches one fresh child and records `RECORDED`, never `PASS`.
Specify `--source-root`, `--manifest`, `--family`, `--workload` and `--output`.
The default work is 20 warmup steps followed by five blocks of 200 steps.
`--family` selects `tri-unweighted`, `tri-weighted`, or `uvuv-scalar-left`,
`uvuv-scalar-right`, `uvuv-scalar-output`; `--workload` selects `inference`,
`backward`, or `double-backward`. The last mode differentiates a nonlinear
scalar energy with a seeded, nonconstant cotangent, then differentiates a
force loss through the input gradient and all weights. No GPU input lists or
graphs accumulate across iterations. `--alias-inputs` exercises square-style
shared input gradients; `--weights unshared` exercises per-sample weights.

Use `--batch 4096 --mul 32 --ell 2` for the large operator case, with smaller
128/1024 batch probes first. Include `--batch 1 --mul 2 --ell 0` triangular
controls and `--batch 1 --mul 1 --ell 2` uvuv controls. `--outputs all` includes
all allowed angular outputs of triangular products and exposes shared
intermediates. Run both float32 and float64 correctness, including alias inputs.

Source imports and complete source hashes are checked before and after work.
Inputs, weights and cotangents come from a private CPU generator, independent
of constructor RNG consumption. Reports record their byte digests, dtype,
determinism, TF32 policy, device UUID, runtime, process identity and actual
generated graph. Each timed block records synchronized host and CUDA-event
time. The parent samples the child's PID and UUID and its Linux RSS; wrong
UUIDs, extra GPU contexts, missing samples and PID reuse invalidate the run.
Physical GPU UUIDs accept only the standard hexadecimal UUID representation
with an optional `GPU-` prefix. Reports retain the canonical identifier, Torch's
original representation, and each original `nvidia-smi` row; normalization never
merges process rows or hides an additional context on another GPU.
Cold sampling begins after input/module setup and includes warmup. Steady
sampling includes the measurement boundary handshake. This is not full
process-lifetime memory. Allocated/reserved CUDA memory is reported separately.

Frequently replaced phase, acknowledgement and checkpoint files use compact
one-shot JSON serialization. CPython's streaming pretty encoder creates
recursive reference cycles, which can remain until garbage collection and
distort host-memory samples. One-time reports retain readable indentation.
Both paths preserve finite-value checks, temporary-file cleanup, fsync and
atomic publication; historical reports still cannot be overwritten. The
protocol never forces garbage collection during measurement, and its memory
growth gates are unchanged. A writer change requires a new frozen driver and
new source manifests; old measurements retain their original driver identity.

Use a separate run with `--mode profile` for a Chrome trace and operator table;
it is never eligible for formal timing. For numerical comparison, separate
short runs can use `--tensor-output FILE`; then `compare-tensors --baseline
REPORT --candidate REPORT --output CHECK` compares every output and participating
derivative using explicit dtype-specific tolerances: float32 retains
`rtol=1.3e-6, atol=1e-5`, while float64 uses `rtol=1e-9, atol=1e-10`. Reports
record the dtype and both tolerances for each tensor, together with the comparator
source hash. Mismatched or unsupported
dtypes are rejected. These gates do not depend on changing PyTorch defaults. This
operator probe complements the library's gradcheck, symmetry and export tests.

Run ten fresh processes in one allocation, in five alternating AB/BA pairs.
The input to `compare-pairs --pairs PAIRS_JSON --output RESULT` has the form
`{"pairs": [{"order": ["baseline", "candidate"], "baseline": ".../report.json",
"candidate": ".../report.json"}, ...]}`. The comparator checks actual execution
windows, source/runtime/workload consistency, process independence, and raw
memory records. It requires at least 10% median speed improvement or at least
10% median process-GPU-memory reduction with the same direction in every pair;
median time, GPU memory and host RSS regressions cannot exceed 5%.
`PERFORMANCE_PASS` still requires separate numerical and end-to-end acceptance;
operator gains are not claims about SpinGNN throughput.

An orchestration controller must stop the entire matrix after an invalid or
incomplete measurement, including a nonzero measurement exit. Repeating the
remaining workloads cannot repair process ownership or provenance failures.
Numerical comparisons that fail after valid measurements may continue to collect
the remaining correctness cases, while retaining their failed status.

## Convolution family `conv-uvu-soc` (v2 P0/P2)

`--family conv-uvu-soc` measures the SpinGNN NequIP-SOC convolution
`index_add(dst, tp(x[src], edge_attr, w))` with per-edge weights through one of
`--backend codegen|folded|triton|luna|oeq|fastest`. Its options apply to this family only
(other families reject them, and it rejects the generic shape options):
`--layer {0,1}` (SpinGNN interaction layer), `--num-features U`, `--lmax L` (>= 1)
and `--graph spingnn-3408|omat-768|md-10k` (`smoke` for CPU tests). Defaults are the
gate workload: layer 2 (`--layer 1`), U=16, lmax=2, `spingnn-3408`, `codegen`.
The problem builder is a copy of `tests/kernels/_problems.py` in
`adapters/_spingnn_problems.py`; a test keeps the copy identical. Graphs are
fixed-seed jittered lattices with radius-graph neighbour lists sorted by
`(dst, src)`: 128 atoms / 3408 edges / 2 frames, 768 / 37304 (the node and edge
counts of LunaEquivariance's default workload) and 10000 / 266250. They are built
once outside timing and reused, like a CSR shared by all layers.

`--workload` keeps the semantics of the other families for `inference`, `backward`
and `double-backward`, with `x` and `edge_attr` as inputs and the per-edge weights
as weights; `triple-backward` (this family only) also differentiates a seeded
linear functional of all second derivatives, the EFSH/Hessian order.

The arms of a comparison differ by backend, so the backend never enters the workload
description, which is identical for every backend and source tree. It records the
irreps, normalized instructions, graph statistics and sha256 (nodes, edges, average
degree), input digests and the sha256 of every adapter file. Reports of this family
add `report["conv"]`: requested and resolved backend, implementation
(`o3.TensorProductConv`, `inline-v1-reference` for trees without it, or
`adapter:<name>`), `conv.last_impl` (the path actually taken, e.g. `triton` or
`folded`) with `conv.fallback_reason` where the tree exposes it, the kernel IR
key, the first-step time (JIT compilation, excluded from the timed blocks), the
state and scope of every JIT cache and the construction's allocator footprint
(`setup_allocator`; the allocator peaks are reset after construction).
`report["runtime"]` adds the installed triton, LunaEquivariance and
openequivariance versions and the nvcc release. A run fails if the executed path
changes during measurement, if a CUDA `triton` arm did not run Triton kernels
(the error names the fallback reason), or if an adapter file changed.
`compare-tensors` and `compare-pairs` work unchanged across backends;
`compare-pairs` also rejects a pair file whose arm changes backend or path.

`--backend fastest` measures the library's dispatch (`o3.TensorProductConv(backend=
"fastest")`: it times its candidates at the first forward and keeps the fastest);
it is an informational arm that never enters a gate (`cluster/collect.py`), and
needs a tree that has it. `report["conv"]` records `selected_backend`
(`conv.selected_backend` where the tree exposes it), `informational`, and for the
arms that read the tuning cache (`triton`, `fastest`) `triton`: the per-operator
configuration (`conv.triton_config` where exposed, and the kernel `variant` of
`e3nn.kernels.backends.triton.launch`; failures to read them are recorded, not
raised). A run fails if the selection or the configuration changes after the
warmup, so neither a selection nor a configuration change can enter the timed
blocks; `compare-pairs` also rejects an arm whose selection or configuration
differs between its processes.

Tuning is configuration, not a JIT cache: every cache policy keeps `TE3NN_TUNE_DIR`.
The parent records `report["measurement"]["tuning"]` before the child starts: the
mode `TE3NN_TRITON_AUTOTUNE` (unset means the library default `cache`), the tuning
directory (`TE3NN_TUNE_DIR`, or the library default `~/.cache/te3nn/tune`), the
content digest of its `*.json` files, `TE3NN_ALLOW_EXTERNAL` and
`TE3NN_FASTEST_CACHE`. A run whose tuning cache changed while it executed is
invalid unless it ran in tuning mode (`TE3NN_TRITON_AUTOTUNE=1`, the tune step of
`cluster/matrix.py tune` only). Formal conv evidence must have run in `cache` mode
with an explicit `TE3NN_TUNE_DIR` (a frozen cache) or with `0` (architecture
defaults), never `1`, and `compare-pairs` requires one identical tuning record for
both arms of every pair. With `TE3NN_BENCH_TUNE_DEVICE` set (by `cluster/matrix.py`
from a frozen cache) the child refuses another GPU model than the cache was tuned
on. Conv reports measured before this tuning record existed are rejected as formal evidence: regenerate the frozen
tree, its manifest and the plan with this driver. `GPU_TYPE` in the child's environment names model tokens (alternatives with
`|`, e.g. `V100|V100S`) that must appear as whole tokens of the CUDA device name,
ignoring case.

`--jit-caches shared` (the default of this family) keeps the JIT caches of the
environment: the job-local Triton, Inductor, generated-source and library
extension caches of `cluster/common.sh`, so the first process of a job compiles
and later ones reuse the kernels, for the T-e3nn backends and the libraries
alike. `--jit-caches isolated` gives every measured process private, empty
caches for all of them. The policy is recorded in `report["measurement"]`, so
`compare-pairs` rejects pairs whose arms used different policies; compilation
stays in the first warmup step either way. The other families keep their
per-process Inductor and Triton caches unchanged.

On a CUDA device with compute capability below 8.0 (Tier-3 of the roadmap, e.g.
V100) the family runs only `codegen` and `folded`: `luna` and `oeq` fail before
construction ("Tier-3: CC 7.0 < 8.0"), and `triton` fails too unless
`TE3NN_TRITON_ALLOW_SM70=1` requests the experimental Triton path, which is then
recorded in `report["conv"]["experimental"]`.

`compare-tensors --diagnostics FILE` additionally writes the error magnitudes of
every compared tensor (maximum absolute and relative error, norm-wise relative
error, elements outside the tolerance; conv tensors are labelled `output`,
`d1/x`, ...) before the gate asserts, also when it fails; `--output` keeps its
contract and is written only for a passing comparison.

`luna` and `oeq` run LunaEquivariance 0.2.0 and OpenEquivariance 0.7.0 through
`adapters/` (benchmark-only): they assert that `e3nn` is T-e3nn (`+spin`), erase
the time-reversal labels with `e3nn.kernels.ir.erase_labels`, pass the final path
weights through `"none"` normalization, and refuse to run unless the library's
float64 build on the GPU matches the T-e3nn float64 reference, computed on the
CPU so that nothing of it stays in the measured process's GPU memory (output and
first and second derivatives, third for `triple-backward`), and unless the
measured build (its dtype, bound to the real graph) passes one forward on the
real graph against that reference on a prefix of destination nodes. Missing
libraries or CUDA fail with explicit messages; mismatches keep their error
magnitudes. The cluster workflow (environment, frozen trees, budgeted
submission, matrix plans, the Luna-bar table, Nsight profiles) is described in
`cluster/README.md`.

## Non-magnetic and decoupled benchmarks

The driver and the matrix planner support three additional families. The convolution presets use one intermediate output block
per allowed weighted UVU path, as in a NequIP interaction before its linear projection.

| Family | Shape controls |
| --- | --- |
| `conv-uvu-o3` | `--case small-u` (U=16), `nequip-std` (32/64), `sevennet-0` (128) at lmax 2/3, or `nequip-xl` (64/128) at lmax 3/4. `--num-features` selects U. |
| `tp-o3` | `--case tp-uvu` with second-input multiplicity 1/4 and per-sample weights, or `--case tp-uvw` with second-input multiplicity 1 and `--shared-weights` / `--no-shared-weights`. Both apply a single tensor product to a batch, without a graph. |
| `conv-uvu-nosoc` | `--num-features 16` or `32`, `--lmax 2`, `--lam-max 1` or `2`. Add `--truncate` to keep lattice/spin pairs with `l + lam <= 3`. |

`oeq` selects deterministic convolution. `oeq-nondet` selects OEq's atomic convolution. OEq 0.7.0 exposes a single standalone
tensor-product algorithm, addressed as `oeq`. The external O(3) APIs cannot encode independent lattice and spin rotations.
The frozen Phase 0 folded and Triton implementations expose graph convolution only. The benchmark records unavailable
implementations explicitly. Standalone external adapters verify the forward output and derivatives against an FP64 CPU
T-e3nn reference before measuring the requested dtype.

For a quick multi-shape comparison on RTX 5090, submit from the checkout root:

```bash
sbatch --partition=8-5090 --gres=gpu:rtx5090:1 --time=02:00:00 --cpus-per-task=8 \
  --export=ALL,GPU_TYPE=5090 benchmarks/cluster/quick_o3.sbatch \
  --case small-u --lmax 2 --dtype float32
```

Use `--case tp-uvw --num-features 16 --batch 4096 --verification-order 3` for standalone TP. Quick-runner filters accept
comma-separated values. Each job writes one JSONL file under `O3_RESULTS`; by default this is
`results/o3-runs`. Each cell runs in a fresh process and checks for zero PyTorch CUDA allocation
before building its workload. The row records synchronized median milliseconds, total and incremental PyTorch CUDA peak
allocated MiB, peak reserved MiB, and the NVML process-memory peak sampled by the controller during the same window.
NVML is sampled by process ID and GPU UUID, which can miss transient allocations between samples. The row also includes
the actual implementation, elementwise mismatch count, maximum absolute and normwise relative differences, and whether
the raw bytes of every output agree with a repeat execution. A numerically matching cell with differing bytes receives
the status `nondeterministic`. Codegen publishes its CPU reference only after its own repeat and source checks pass.
Every worker enables deterministic PyTorch algorithms and sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` before importing Torch.
A missing reference, fallback, unsupported backend, or failed check stays visible in the output.
A completed quick job means that it attempted its selected cells.
The formal paired measurements use `tensor_product.py`, `cluster/matrix.py` and `cluster/collect.py`.

For Dual-bar, run three formal paired matrices with the same candidate, GPU type, source manifests, inputs and tuning settings.
Use `luna`, `oeq`, and `oeq-nondet` as the three reference backends. Pass the three run directories together to
`python benchmarks/cluster/collect.py matrix --results DIR_LUNA DIR_OEQ DIR_ATOMIC`.
The collector pools the candidate samples, computes the median synchronized step time and the median steady process GPU
peak for each backend, and takes the minimum across external backends independently for each metric. Both candidate medians
must meet their respective minima. Missing reference evidence yields an incomplete verdict. The original Luna-bar still
uses its 1.05× memory allowance. Numerical verdicts are reported separately.

## H100 Phase 1 harnesses

`h100_suite/neutral_fixtures.py` writes and verifies CPU-only fixtures with the full o0-o3 cotangent chain, normalized
instruction order, tensor digests, reciprocal-edge validation and OEq `sender_perm`. Run its `--self-test` for a tiny
FP64 reference-chain check. Env B workers run from `/tmp` with `PYTHONPATH` cleared and verify that upstream
`e3nn==0.5.0` resolves inside that environment's `site-packages`. The E2E worker loads serialized ordinary O(3)
irreps, layer weights and inputs, then compares atomic and total energies, conservative forces, loss and all parameter
gradients for `o3-l2` and `o3-l3`; `--cpu-self-test --dtype fp64` exercises all three modes on the smoke graph.
`run_soc_fp64_h100.py --cpu-self-test` checks time reversal both with physical labels and after O(3) label erasure.
`run_m5_hopper.py --cpu-self-test` checks the small CPU conservative-energy/force path, while `--verify-10k` runs
the four GPU arms on the frozen 10k graph. These local checks do not establish GPU timing or hardware gates.

The H100 `cubin_audit` worker defaults to each case's real benchmark graph when `--graph` is omitted, including the
SOC `spingnn-3408` and `omat-768` shape mapping; an explicit graph remains authoritative. Its 200-step NVML check requires exactly 200 positive
process samples, a positive baseline and a positive post-sync reading. The reader selects the PyTorch device UUID
and matches the process PID or its namespace PID. On an explicitly exclusive single GPU with one unmatched compute
process, it requires that PID's usedGpuMemory to rise and fall by exactly 64 MiB during an allocation probe.
The resulting scope is `per_process_container_verified`. Shared or unverified samples keep G3 on HOLD.
G3 combines both residency checks with all six fork-join/serial byte comparisons. Formal convolution fixtures
store the FP64 reference computed on the selected GPU alongside its UUID. E2E determinism compares each mode's
first result with every measured repeat and reports a mismatch independently of numerical accuracy.
