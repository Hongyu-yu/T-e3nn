# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.0.0] - 2026-12-08

This is the **T-e3nn v2.0.0** open-source release, shipping as the standalone Python distribution **`te3nn==2.0.0`** (`import te3nn`) so that it coexists cleanly side-by-side with upstream `e3nn` without namespace shadowing.

### Added
- **Standalone `te3nn` Namespace & Upstream Coexistence**:
  - Dedicated `te3nn` package (`import te3nn`) verified side-by-side with official PyPI `e3nn==0.5.0` (12/12 `tests/namespace_coexistence_test.py` checks pass, strict `state_dict` parity on tested operators).
- **Pure-Triton S-Form Graph Convolution (`o3.TensorProductConv`)**:
  - Fused gather -> tensor product -> scatter via four multilinear S-form partials (`te3nn::sform_a/b/c/d`) supporting arbitrary-order `torch.autograd` derivatives without materializing `[E, dim_out]` edge tensors, bitwise deterministic (zero atomics), with TF32 disabled (`input_precision="ieee"`).
  - Static single-launch A/B/CD kernels with zero register spills across audited `sm_89`, `sm_90`, and `sm_120` cubins, compiled eager launcher cache, Hopper (`sm_90`) split-pack + 4-stream LPT scheduling and exact-fit channel tiling (`1.0574×` median paired speedup at 0.00% VRAM delta), `torch.compile(fullgraph=True)`, `torch.export`, AOTInductor (`.pt2`), and CUDA Graph replay support.
  - Persistent reusable graph CSR container (`te3nn.kernels.Graph`) with automatic version-counter cache invalidation on in-place edge mutation and optional degree scheduling.
  - On-device autotuner (`python -m te3nn.kernels.backends.triton.tune`) with strict numerical verification, fail-closed cubin spill guards, and persistent JSON cache (`TE3NN_TUNE_DIR`).
  - Opt-in external comparison backends (`backend="luna"`, `backend="oeq"`, and `backend="fastest"` with `TE3NN_ALLOW_EXTERNAL=1`) using label-erased explicit path tables with automatic FP64 first-use verification.
- **Native Triton Standalone `o3.TensorProduct`**:
  - `o3.TensorProduct(..., backend="auto" | "codegen" | "triton")` supporting weighted `uvu` (`mul2 >= 1`) and `uvw` (`shared_weights=True/False`) through 3rd-order derivatives in native e3nn weight layout (zero weight-reorder copy, 100% strict `state_dict` and TorchScript compatibility).
- **Decoupled Non-SOC Symmetry (`O(3)_lat x O(3)_spin`) & Hybrid Architectures**:
  - `o3.DIrrep`, `o3.DIrreps`, `o3.decoupled_clebsch_gordan`, `o3.DecoupledTensorProduct`, `o3.FullyConnectedDecoupledTensorProduct`, `o3.DecoupledLinear`, `nn.DecoupledGate`, and parameter-free orthogonal `o3.Couple` (with `.inverse()` when untruncated) for zero-initialized perturbative SOC readouts.
  - Two-stage factorized "lattice-then-spin" non-SOC Triton kernels (`TE3NN_TRITON_NOSOC=auto|kron|factorized`) and unexpanded dual-factor edge inputs `conv(x, (y_lat, y_spin), w, graph=graph)`, cutting 225-path `lambda<=2` cold compilation 46–733x and edge input footprint 4.5x.
- **Smooth Collinear-Safe `o3.BipolarSphericalHarmonics`**:
  - Polynomial bipolar harmonics (`BipolarSphericalHarmonics`, `bipolar_spherical_harmonics`, `bond_spin`, `spin_spin`, with `scale_a`/`scale_b`/`spin_scale`) eliminating the `1/theta` derivative divergence of normalized cross-product SOC edge attributes at collinear spin alignment.
- **Opt-In Memory Fusions & 10M+ Atom Streaming MD**:
  - **M3** `o3.TensorProductConvRadial`: fuses radial last-layer projection into bounded edge tiles (3.16–12.00x lower peak GPU memory vs external libraries, explicit memory-for-latency tradeoff).
  - **M4** `o3.TensorProductConvLinear` and `o3.fused_conv_linear`: fuses channel-only equivariant `Linear`/`DecoupledLinear` tail to avoid materializing wide intermediate tensors (e.g., 41,616-dim non-SOC `lambda<=2`).
  - **M5** `o3.StreamingConvolution`: destination-CSR paged streaming inference and `energy_and_forces` scaling to 24M atoms on H100 (80 GB) and 32M atoms on H200 (141 GB) for single-layer frozen-feature FP32 forces.
- **Full-Model Hot Operators**:
  - `o3.IndexedLinear` (species-indexed self-connection with reusable `.prepare(species)` plan and `weight_from_fctp()` converter), grouped-GEMM `o3.Linear` (strict R2 `(l, p, t)` isolation), fused `nn.Gate`, and compiler-visible `o3.spherical_harmonics_batched`.
- **Documentation & Agent Skill**:
  - Rewritten `README.md`, `INSTALL.md`, `CITATION.bib`, user guides in `docs/guide/` (`quickstart.md`, `magnetic_symmetry.md`, `performance_and_deployment.md`), and reusable skill package in `skills/te3nn/`.

### Changed
- **Default `backend="auto"` policy**: Both `o3.TensorProductConv` (`AUTO_CANDIDATES = ("triton", "folded", "codegen")`) and `o3.TensorProduct` now resolve `backend="auto"` to native Triton by default on CUDA `sm>=80` (with ROCm / XPU dispatch paths implemented in code, unbenchmarked on real hardware), while falling back transparently to `folded` / `codegen` on CPU, V100 (`sm_70`), installations without Triton, unsupported modes, or TorchScript.
- **Backward stream policy (`TE3NN_TRITON_BACKWARD_STREAMS`)**: The generic Triton backward path defaults to serial execution to prevent PyTorch `CUDACachingAllocator` `record_stream` residency growth (up to 19.1–21.9x NVML VRAM bloat in un-synced training loops), while eligible static single-launch paths may use event-synchronized fork-join when the variable is unset; set `TE3NN_TRITON_BACKWARD_STREAMS=0` to force serial execution across all paths (or `=1` / `=auto` to opt in).
- **Time-reversal activation guard (R3)**: `te3nn.nn.Activation` and `te3nn.nn.DecoupledGate` explicitly reject non-even/non-odd activations applied to T-odd (`t=-1`) scalars with a `ValueError`.

### Fixed
- Guarded NVIDIA `sm<80` GPUs (e.g., V100) to fall back cleanly to `folded` unless `TE3NN_TRITON_ALLOW_SM70=1` is set.
- Fixed Blackwell (`sm_120`) Triton 3.6 NVPTX abort on merged `lambda=1` FP32 `BE=16` Kronecker schedules by selecting `BE=8`.
- Fixed OpenEquivariance adapter non-reciprocal directed-graph handling and FMA bitwise consistency.
- Fixed M4 `TensorProductConvLinear` compatibility with Phase 4 deferred decoupled CG buffers and CPU-only strict-CI Triton skip guards.
- Enforced strict `0700` owner-checked Triton/tuning cache directories, safe `decode_problem` payload bounds, and process-wide kernel lifecycle reference counting.

## [v1.0] - 2026-10-24

This is a T-e3nn GitHub release/tag. The Python distribution and import version
remain `e3nn==0.5.0+spin` for compatibility with existing SpinGNN version checks;
it is not an upstream e3nn 1.0 or PyPI release. See the
[release notes](docs/releases/v1.0.md) for measured workloads and limitations.

### Added
- L=12 spherical harmonics
- Source-bound tensor-product benchmarks with independent-process GPU memory
  sampling, higher-order derivative comparisons, and paired performance gates.

### Changed
- Select valid channel pairs before forming weighted `u<vw` outer products.
- Specialize scalar-input and scalar-output `uvuv` contractions using the saved
  Wigner coefficients, preserving checkpoint state and dtype-conversion rounding.
- Split per-sample weighted `uvu` paths once and balance contiguous equal-width
  output groups when every path has unit second-input multiplicity and the
  output is completely populated. Preserve the original graph for pure-scalar
  outputs and unsupported patterns, including shared or unweighted paths.

### Fixed
- Preserve structured and flattened per-path weight lists, their broadcast batch
  dimensions, and empty lists for tensor products without weighted paths.
- Compute instruction weight-view offsets using only weighted paths.
- Reject non-finite equivariance errors and report spin/time-reversal transforms.
- Reject non-finite or negative equivariance tolerances before model execution,
  preserving zero tolerance and the existing dtype-dependent defaults.
- Keep gradcheck precision local to its inputs so FP32 tests cannot silently
  inherit a leaked FP64 default from the soft-unit-step test.
- Keep normalized spherical-harmonic second derivatives finite at zero input,
  preserving the existing normalization threshold and nonzero-vector algorithm.
- Keep trusted test serialization roundtrips compatible with modern PyTorch and
  update fork-specific doctest representations.
- Include the existing v2203 sparse voxel module in built distributions.
- Restrict the inherited PyPI-upload workflow to `e3nn/e3nn`, so this fork's
  GitHub releases do not attempt to publish the upstream package.
- Align CI with the reviewed Python 3.10/Torch 2.11 CPU configuration and pin
  its numerical dependencies and matching PyG wheels. Preserve the complete
  test/doctest suites and isolate the four existing example doctests from
  executable data generators; restrict Coveralls upload to upstream.
- `TensorProduct.visualize` now works even if the TP is on the GPU.
- Github actions only trigger a push to coveralls if the corresponding token is set in github secrets.

## [0.5.0] - 2022-04-13
### Added
- Sparse Voxel Convolution
- Clebsch-Gordan coefficients are computed via a change of basis from the complex to real basis.
- `o3`, `nn` and `io` are accessible through `e3nn`. For instance `e3nn.o3.rand_axis_angle`.

### Changed
- Since now the code is no more tested against `torch==1.8.0`, only tested against `torch>=1.10.0`

### Fixed
- `wigner_3j`  now _always_ returns a contiguous copy regardless of dtype or device

## [0.4.4] - 2021-12-15
### Fixed
- Remove `CartesianTensor._rtp`. Instead recompute the `ReducedTensorProduct` everytime. The user can save the `ReducedTensorProduct` to avoid creating it each time.
- `*equivariance_error` no longer keeps around unneeded autograd graphs
- `CartesianTensor` builds `ReducedTensorProduct` with correct device/dtype when called without one

### Added
- Created module for reflected imports allowing for nice syntax for creating `irreps`, e.g. `from e3nn.o3.irreps import l3o # same as Irreps("o3")`
- Add `uvu<v` mode for `TensorProduct`. Compute only the upper triangular part of the `uv` terms.
- (beta) `TensorSquare`. computes `x \otimes x` and decompose it.
- `*equivariance_error` now tell you which arguments had which error

### Changed
- Give up the support of python 3.6, set `python_requires='>=3.7'` in setup
- Optimize a little bit `ReducedTensorProduct`: solve linear system only once per irrep instead of 2L+1 times.
- Do not scale line width by `path_weight` in `TensorProduct.visualize`
- `*equivariance_error` now transforms its inputs in float64 by default, regardless of the dtype used for the calculation itself

## [0.4.3] - 2021-11-18
### Fixed
- `ReducedTensorProduct`: replace QR decomposition by `orthonormalize` the projector `X.T @ X`.
  This keeps `ReducedTensorProduct` deterministic because the projectors and `orthonormalize` are both deterministic.
  The output of `orthonormalize` apears also to be highly sparse (luckily).

## [0.4.2] - 2021-11-08
### Added
- `irrep_normalization` and `path_normalization` for `TensorProduct`
- `compile_right` flag to `TensorProduct`
- Add new global flag `jit_script_fx` to optionally turn off `torch.jit.script` of fx code

## [0.4.1] - 2021-10-29
### Added
- Add `to_cartesian()` to `CartesianTensor`

### Fixed
- make it work with `pytorch 1.10.0`

## [0.4.0] - 2021-10-05
### Changed
- Breaking change. normalization constants for `TensorProduct` and `Linear`. Now `Linear(2x0e + 7x0e, 0e)` is equivalent to `Linear(9x0e, 0e)`. Models with inhomogeneous multiplicities will be affected by this change!

### Fixed
- remove `profiler.record_function` calls that caused troubles with torchscript
- the home made implementation of `radius_graph` was ignoring the argument `r_max`

## [0.3.5] - 2021-08-27
### Fixed
- `Extract` uses `CodeGenMixin` to avoid strange recursion errors during training
- Add missing call to `normalize` in `axis_angle_to_quaternion`

## [0.3.4] - 2021-08-20
### Fixed
- `ReducedTensorProducts`: `normalization` and `filter_ir_mid` where not properly propagated through the recusive calls, this bug has no effects if the default values where used
- Use `torch.linalg.eigh` instead of the deprecated `torch.symeig`

### Added
- (dev only) Pre-commit hooks that run pylint and flake8.  These catch some common mistakes/style issues.
- classes to do `SO(3)` Grid transform (not fast) and Activation function using it
- Add `f_in` and `f_out` to `o3.Linear`
- `PBC` guide in the doc

## [0.3.3] - 2021-06-21
### Changed
- `FullyConnectedNet` is now a `torch.nn.Sequential`

### Fixed
- `BatchNorm` was not equivariant for pseudo-scalars

### Added
- `biases` argument to `o3.Linear`
- `nn.models.v2106`: `MessagePassing` takes a sequence of irreps
- `nn.models.v2106`: `Convolution` inpired from [Batch Normalization Biases Residual Blocks Towards the Identity Function in Deep Networks](`https://arxiv.org/pdf/2002.10444.pdf`)

## [0.3.2] - 2021-06-10
### Added
- [`opt_einsum_fx`](https://github.com/Linux-cpp-lisp/opt_einsum_fx) as a dependency
- `p=-1` option for `Irreps.spherical_harmonics(lmax, p)`

### Removed
- Removed `group/_linalg` (`has_rep_in_rep` and `intertwiners`) (should use `equivariant-MLP` instead)

## [0.3.1] - 2021-05-26
### Added
- `preprocess` function in `e3nn.nn.models.v2103.gate_points_networks.SimpleNetwork`
- Specialized code for `mode="uuw"`
- `instance` argument to `nn.BatchNorm`

## [0.3.0] - 2021-05-10
### Added
- `pool_nodes` argument (default `True`) to networks in `e3nn.nn.models.v2103.gate_points_networks`
- Instruction support for `o3.Linear`
- `o3.Linear.weight_views` and `o3.Linear.weight_view_for_instruction`
- `nn.Dropout`

### Changed
- `o3.Linear` and `o3.FullyConnectedTensorProduct` no longer automatically simplifies its `irreps_in` or `irreps_out`. If you want this behaviour, simplify your irreps explicitly!

### Fixed
- `TensorProduct` can now gracefully handle multiplicities of zero
- `weight_views`/`weight_view_for_instruction` methods now support `shared_weights=False`

## [0.2.9] - 2021-05-04
### Added
- Normalization testing with `assert_normalized`
- Optional logging for equivariance and normalization tests
- Public `e3nn.util.test.format_equivariance_error` method for printing equivariance test results
- Module `o3.SphericalHarmonicsAlphaBeta`

### Changed
- Generated code (modules like `TensorProduct`, `Linear`, `Extract`) now pickled using TorchScript IR, rather than Python source code.
- e3nn now only requires PyTorch >= 1.8.0 rather than 1.8.1
- Changed `o3.legendre` into a module `o3.Legendre`

### Removed
- Removed `e3nn.util.codegen.eval_code` in favor of `torch.fx`

## [0.2.8] - 2021-04-21
### Added
- `squared` option to `o3.Norm`
- `e3nn.nn.models.v2104.voxel_convolution.Convolution` made to be resolution agnostic
- `TensorProduct.visualize` keyword argument `aspect_ratio`

### Changed
- `ReducedTensorProducts` is a (scriptable) `torch.nn.Module`
- e3nn now requires the latest stable PyTorch, >=1.8.1
- `TensorProduct.visualize`: color of paths based on `w.pow(2).mean()` instead of `w.sum().sign() * w.abs().sum()`

### Fixed
- No more NaN gradients of `o3.Norm`/`nn.NormActivation` at zero when using `epsilon`
- Modules with `@compile_mode('trace')` can now be compiled when their dtype and the current default dtype are different
- Fix errors in `ReducedTensorProducts` and add new tests

## [0.2.7] - 2021-04-14
### Added
- `uuu` connection mode in `o3.TensorProduct` now has specialized code

### Fixed
- Fixed an issue with `Activation` (used by `Gate`). It was only applying the first activation function provided. `Activation('0e+0e', [act1, act2])` was equivalent to `Activation('2x0e', [act1])`. Solved by removing the `.simplify()` applied to `self.irreps_in`.
- `Gate` will not accept non-scalar `irreps_gates` or `irreps_scalars`

## [0.2.6] - 2021-04-12
### Added
- `e3nn.util.test.random_irreps` convinience function for writing tests

### Changed
- `o3.Linear` now has more efficient specialized code

### Fixed
- Fixed a problem with temporary files on windows

## [0.2.5] - 2021-04-07
### Added
- Added `e3nn.set_optimization_defaults()` and `e3nn.get_optimization_defaults()`
- Constructors for empty `Irreps`: `Irreps()` and `Irreps("")`
- Additional tests, docs, and refactoring for `Irrep` and `Irreps`.
- Added `TensorProduct.weight_views()` and `TensorProduct.weight_view_for_instruction()`
- Fix Docs for ExtractIr

### Changed
- Renamed `o3.TensorProduct` arguments in `irreps_in1`, `irreps_in2` and `irreps_out`
- Renamed `o3.spherical_harmonics` arguement `xyz` into `x`
- Renamed `math.soft_one_hot_linspace` argument `endpoint` into `cutoff`, `cutoff = not endpoint`
- Variances are now provided to `o3.TensorProduct` through explicit `in1_var`, `in2_var`, `out_var` parameters
- Submodules define `__all__`; documentation uses shorter module names for the classes/methods.

### Fixed
 - Enabling/disabling einsum optimization no longer affects PyTorch RNG state.

### Removed
- Variances can no longer be provided to `o3.TensorProduct` in the list-of-tuple format for `irreps_in1`, etc.

## [0.2.4] - 2021-03-23
### Added
- `basis='smooth_finite'` option to `math.soft_one_hot_linspace`
- `math.soft_unit_step` function
- `nn.model.v2103` generic message passing model + examples of networks using it.
- `o3.TensorProduct`: is jit scriptable
- `o3.TensorProduct`: also broadcast the `weight` argument
- simple e3nn models can be saved/loaded with `torch.save()`/`torch.load()`
- JITable `o3.SphericalHarmonics` module version of `o3.spherical_harmonics`
- `in_place` option for `e3nn.util.jit` compilation functions
- New `@compile_mode("unsupported")` for modules that do not support TorchScript
- flake8 settings have been added to `setup.cfg` for improved code style
- `TensorProduct.visualize()` can now plot weights
- `basis='bessel'` option to `math.soft_one_hot_linspace`
- Optional optimization of `TensorProduct` if [`opt_einsum_fx`](https://github.com/Linux-cpp-lisp/opt_einsum_fx) is installed

### Changed
- `o3.TensorProduct` now uses `torch.fx` to generate it's code
- e3nn now requires the latest stable PyTorch, >=1.8.0
- in `soft_one_hot_linspace` the argument `base` is renamed into `basis`
- `Irreps.slices()`, do `zip(irreps.slices(), irreps)` to retrieve the old behavior
- `math.soft_one_hot_linspace` very small change in the normalization of `fourier` basis
- `normalize2mom` is now a `torch.nn.Module`
- rename arguments `set_ir_...` into `filter_ir_...`
- Renamed `e3nn.nn.Gate` argument `irreps_nonscalars` to `irreps_gated`
- Renamed `e3nn.o3.TensorProduct` arguments `x1, x2` to `x, y`

### Fixed
- `nn.Gate` was crashing when the number of scalars or gates was zero
- `device` edge cases for `Gate` and `SphericalHarmonics`

## [0.2.3] - 2021-02-23
### Added
- Add argument `basis` into `math.soft_one_hot_linspace` that can take values `gaussian`, `cosine` and `fourier`
- `io.SphericalTensor.sum_of_diracs`
- Optional arguments `function(..., device=None, dtype=None)` for many functions
- `e3nn.nn.models.gate_points_2102` using node attributes along the length embedding to feed the radial network
- `Irreps.slices()`
- Module `Extract` (and `ExtractIr`) to extract subsets of irreps tensors
- Recursive TorchScript compiler `e3nn.util.jit`
- TorchScript support for `TensorProduct` and subclasses, `NormActivation`, `Gate`, `FullyConnectedNet`, and `gate_points_2101.Network`

### Changed
- in `o3.TensorProduct.instructions`: renamed `weight_shape` in `path_shape` and is now set even if `has_weight` is `False`
- `o3.TensorProduct` weights are now flattened tensors
- rename `io.SphericalTensor.from_geometry_adjusted` into `io.SphericalTensor.with_peaks_at`
- in `ReducedTensorProducts`, `ElementwiseTensorProduct` and `FullTensorProduct`: rename `irreps_out` argument into `set_ir_out` to not confuse it with `o3.Irreps`

### Removed
- `io.SphericalTensor.from_geometry_global_rescale`
- `e3nn.math.reduce.reduce_tensor` in favor of `e3nn.o3.ReducedTensorProducts`
- swish, use `torch.nn.functional.silu` instead
- `"cartesian_vectors"` for equivariance testing — since the 0.2.2 Euler angle convention change, L=1 irreps are equivalent

### Fixed
- `io.SphericalTensor.from_samples_on_s2` manage batch dimension
- Modules that generate code now clean up their temporary files
- `NormActivation` now works on GPU

## [0.2.2] - 2021-02-09
### Changed
- Euler angle convention from ZYZ to YXY
- `TensorProduct.weight_shapes` content put into `TensorProduct.instructions`

### Added
- Better TorchScript support
