#!/usr/bin/env python3
"""End-to-end O(3), SOC, and hybrid energy, force and torque benchmarks."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

import torch
from te3nn import nn as enn, o3
from te3nn.kernels import Graph
from te3nn.o3._bipolar import _couple
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from exp2_collect import collect
from exp2_profile import profile_step
from exp2_protocol import CELLS, MODES, SEED, SPECIES, TOLERANCES, variants, write_json

from benchmarks.adapters._spingnn_problems import (
    _lattice_positions,
    benchmark_graph,
    interaction_tp_spec,
)


DTYPES = {"fp32": torch.float32, "fp64": torch.float64}


def convolution_backend(arm):
    return "triton" if arm in ("kron", "factorized-dual", "kron-m4", "dual-m4") else arm


def gradient_check(actual, expected, dtype):
    if set(actual) != set(expected):
        raise ValueError("Tensor names differ between the variant and its reference")
    rtol, atol = TOLERANCES[dtype]
    checks = {}
    for name, actual_tensor in actual.items():
        reference = expected[name]
        difference = (actual_tensor - reference).abs()
        valid = torch.isfinite(actual_tensor) & torch.isfinite(reference)
        within_tolerance = torch.isclose(actual_tensor, reference, rtol=rtol, atol=atol) & valid
        ratio = difference / (atol + rtol * reference.abs())
        finite = bool(valid.all())
        checks[name] = {
            "max_abs": difference.max().item() if finite else None,
            "max_tolerance_ratio": ratio.max().item() if finite else None,
            "failed_elements": int((~within_tolerance).sum()),
            "elements": actual_tensor.numel(),
        }
    return {
        "status": "mismatch" if any(item["failed_elements"] for item in checks.values()) else "ok",
        "rtol": rtol,
        "atol": atol,
        "tensors": checks,
    }


class Workload:
    def __init__(self, graph_name, dtype, device="cuda"):
        data = benchmark_graph(graph_name)
        self.stats = data["stats"]
        src, dst = data["src"], data["dst"]
        cells = self.stats["cells_per_frame"]
        box = torch.tensor(cells, dtype=torch.float64)
        pos = torch.cat([
            _lattice_positions(cells, self.stats["seed"] + frame, self.stats["jitter"])
            for frame in range(self.stats["frames"])
        ])
        delta = pos.index_select(0, src) - pos.index_select(0, dst)
        self.periodic_shift = (-box * torch.round(delta / box)).to(device, dtype)
        self.graph = Graph(src.to(device), dst.to(device), data["num_nodes"])
        rng = torch.Generator().manual_seed(SEED)
        self.pos = pos.to(device, dtype)
        spin = F.normalize(torch.randn(pos.shape, generator=rng, dtype=torch.float64), dim=-1)
        self.spin = spin.to(device, dtype)
        self.species = torch.randint(SPECIES, (pos.shape[0],), generator=rng).to(device)
        self.force_target = (0.1 * torch.randn(pos.shape, generator=rng, dtype=torch.float64)).to(device, dtype)
        self.torque_target = (0.1 * torch.randn(pos.shape, generator=rng, dtype=torch.float64)).to(device, dtype)
        self.target_energy = 0.2
        self.reference_windows = ()

    def prepare_reference_windows(self, nodes_per_window):
        # Full incoming rows stay together, so the codegen control retains the original edge reduction order.
        dst = self.graph.edge_dst
        start = list(range(0, self.graph.num_nodes, nodes_per_window))
        boundaries = start + [self.graph.num_nodes]
        offsets = torch.searchsorted(dst, torch.tensor(boundaries, device=dst.device)).tolist()
        self.reference_windows = tuple(
            (slice(a, b), dst[a:b] - lo, hi - lo)
            for a, b, lo, hi in zip(offsets, offsets[1:], boundaries, boundaries[1:])
        )


def make_gate(irreps_in, edge_irreps, target, width, hybrid):
    irreps = o3.DIrreps if hybrid else o3.Irreps
    scalar = o3.DIrrep("0e|0e") if hybrid else o3.Irrep("0ee")
    attainable = {ir for _, left in irreps_in for _, right in edge_irreps for ir in left * right}
    gated = irreps([(width, ir) for ir in target if ir in attainable and ir.dim > 1])
    gates = irreps([(gated.num_irreps, scalar)]) if gated.num_irreps else irreps()
    gate_class = enn.DecoupledGate if hybrid else enn.Gate
    return gate_class(irreps([(width, scalar)]), [F.silu], gates, [torch.sigmoid] if gates else [], gated)


class Interaction(nn.Module):
    def __init__(self, irreps_in, edge, gate, scale, arm, hybrid, use_m4):
        super().__init__()
        self.gate = gate
        self.hybrid = hybrid
        self.full_stack = arm == "triton"
        backend = convolution_backend(arm)
        folded_chunk = 2048 if backend == "folded" else None
        self.conv = o3.TensorProductConv(
            *interaction_tp_spec(irreps_in, edge, gate.irreps_in),
            backend=backend, edge_scale=scale, chunk_size=folded_chunk,
        )
        self.radial = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, self.conv.weight_numel))
        if hybrid:
            self.projection = o3.DecoupledLinear(self.conv.irreps_out, gate.irreps_in)
            self.skip = o3.DecoupledLinear(irreps_in, gate.irreps_in, internal_weights=False, shared_weights=False)
        else:
            grouped = None if self.full_stack else False
            self.projection = o3.Linear(self.conv.irreps_out, gate.irreps_in, grouped_gemm=grouped)
            if self.full_stack:
                self.skip = o3.IndexedLinear(irreps_in, gate.irreps_in, SPECIES, internal_weights=False)
            else:
                self.skip = o3.Linear(
                    irreps_in, gate.irreps_in, internal_weights=False, shared_weights=False, grouped_gemm=False
                )
        self.skip_weight = nn.Parameter(torch.empty(SPECIES, self.skip.weight_numel))
        self.m4 = o3.TensorProductConvLinear(self.conv, self.projection, block_size=2048) if use_m4 else None

    def reference_window(self, x, edge, weights, src, dst, rows):
        terms = self.conv.tp(x.index_select(0, src), edge, weights)
        summed = terms.new_zeros((rows, self.conv.irreps_out.dim)).index_add(0, dst, terms)
        return summed * self.conv.edge_scale

    def chunked_reference(self, x, edge, weights, workload):
        pieces = []
        src = workload.graph.edge_src
        for selected, dst, rows in workload.reference_windows:
            inputs = (x, edge[selected], weights[selected], src[selected], dst, rows)
            if torch.is_grad_enabled():
                # Recompute each window's tensor-product activations instead of saving a full edge intermediate.
                pieces.append(checkpoint(self.reference_window, *inputs, use_reentrant=False))
            else:
                pieces.append(self.reference_window(*inputs))
        return torch.cat(pieces, dim=0)

    def forward(self, x, edge, rbf, workload, scope):
        with scope("radial_linear"):
            weights = self.radial(rbf)
            if self.full_stack:
                residual = self.skip(x, self.species_plan, self.skip_weight)
            else:
                residual = self.skip(x, self.skip_weight.index_select(0, workload.species))
        with scope("conv"):
            if workload.reference_windows:
                message = self.chunked_reference(x, edge, weights, workload)
            elif self.m4 is None:
                message = self.conv(x, edge, weights, graph=workload.graph)
            else:
                message = self.m4(x, edge, weights, graph=workload.graph)
        with scope("radial_linear"):
            if self.m4 is None:
                message = self.projection(message)
            message = message + residual
        with scope("gate"):
            if self.hybrid or self.full_stack:
                return self.gate(message)
            # The pre-fusion Gate implementation evaluates a separate extract and elementwise tensor product.
            scalars, gates, gated = self.gate.sc(message)
            return torch.cat((self.gate.act_scalars(scalars), self.gate.mul(gated, self.gate.act_gates(gates))), dim=-1)


class Potential(nn.Module):
    def __init__(self, model, arm, workload):
        super().__init__()
        self.hybrid = model.startswith("hybrid")
        self.soc = model.startswith("soc")
        self.magnetic = self.hybrid or self.soc
        self.full_stack = arm == "triton"
        self.dual = arm in ("factorized-dual", "dual-m4")
        self.lmax = 3 if model == "o3-l3" else 2
        self.lam = 1 if model.endswith("lambda1") else 2
        self.profile = False
        layers, width = (2, 16) if self.magnetic else (3, 64)
        self.embed = nn.Embedding(SPECIES, width)
        self.register_buffer("rbf_centers", torch.linspace(0.5, 3.5, 8))
        if self.hybrid:
            self.edge_irreps = o3.DIrreps.spherical_harmonics_products(self.lmax, self.lam)
            hidden = dict.fromkeys(ir for _, ir in self.edge_irreps)
            current = o3.DIrreps(f"{width}x0e|0e")
            self.lattice_sh = o3.SphericalHarmonics(list(range(self.lmax + 1)), False, "component")
            self.spin_sh = o3.SphericalHarmonics(list(range(self.lam + 1)), False, "component")
        else:
            if self.soc:
                self.bipolar = o3.BipolarSphericalHarmonics(2, 2, -1, 1, 1, -1, False, False, jmax=2)
                self.edge_irreps = self.bipolar.irreps_out
            else:
                self.edge_irreps = o3.Irreps.spherical_harmonics(self.lmax)
                self.lattice_sh = o3.SphericalHarmonics(list(range(self.lmax + 1)), False, "component")
            hidden = dict.fromkeys(ir for _, ir in self.edge_irreps)
            current = o3.Irreps(f"{width}x0ee")
        self.interactions = nn.ModuleList()
        scale = 1 / math.sqrt(workload.stats["average_degree"])
        for layer in range(layers):
            gate = make_gate(current, self.edge_irreps, hidden, width, self.hybrid)
            use_m4 = arm in ("kron-m4", "dual-m4") and layer == layers - 1
            interaction = Interaction(current, self.edge_irreps, gate, scale, arm, self.hybrid, use_m4)
            self.interactions.append(interaction)
            current = gate.irreps_out
        if self.hybrid:
            self.energy = o3.DecoupledLinear(current, "1x0e|0e")
            self.couple = o3.Couple(current, jmax=2)
            self.soc_projection = o3.Linear(self.couple.irreps_out, "4x0ee + 4x0oo", grouped_gemm=False)
            self.soc_readout = nn.Linear(8, 1, bias=False)
        else:
            self.energy = o3.Linear(current, "1x0ee", grouped_gemm=None if self.full_stack else False)
        self.initialize()

    def initialize(self):
        # Front-end constructors may consume different random numbers; parameter identity uses canonical names.
        for name, parameter in self.named_parameters():
            sub_seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little") + SEED
            rng = torch.Generator().manual_seed(sub_seed)
            sample = torch.randn(parameter.shape, generator=rng, dtype=torch.float64)
            scale = 1.0
            if parameter.ndim == 2 and "skip_weight" not in name and "embed" not in name:
                scale = parameter.shape[-1] ** -0.5
            if name.endswith(".bias") or name == "soc_readout.weight":
                sample.zero_()
            with torch.no_grad():
                parameter.copy_(sample * scale)

    def prepare(self, workload):
        if self.full_stack:
            for layer in self.interactions:
                layer.species_plan = layer.skip.prepare(workload.species)

    def scope(self, name):
        return torch.profiler.record_function(f"paper:{name}") if self.profile else nullcontext()

    def angular(self, bond, spin, src):
        if self.soc:
            source_spin = spin.index_select(0, src)
            if self.full_stack:
                harmonics = o3.spherical_harmonics_batched([0, 1, 2], (bond, source_spin), False, "component")
                y_bond, y_spin = harmonics.unbind(-2)
                blocks = [(a, b, getattr(self.bipolar, name)) for a, b, name in self.bipolar._plan]
                return _couple(y_bond, y_spin, blocks)
            return self.bipolar(bond, source_spin)
        if self.full_stack:
            return o3.spherical_harmonics_batched(list(range(self.lmax + 1)), bond.unsqueeze(-2), False, "component").squeeze(-2)
        lattice = self.lattice_sh(bond)
        if not self.hybrid:
            return lattice
        spin_sh = self.spin_sh(spin).index_select(0, src)
        if self.dual:
            return lattice, spin_sh
        return self.expanded_edge(lattice, spin_sh)

    def expanded_edge(self, lattice, spin_sh):
        return torch.cat([
            (lattice[:, ir.l**2:(ir.l + 1)**2, None] * spin_sh[:, None, ir.lam**2:(ir.lam + 1)**2]).flatten(1)
            for _, ir in self.edge_irreps
        ], dim=-1)

    def forward(self, pos, spin, workload):
        src, dst = workload.graph.edge_src, workload.graph.edge_dst
        with self.scope("other"):
            vector = pos.index_select(0, src) - pos.index_select(0, dst) + workload.periodic_shift
            distance = vector.norm(dim=-1, keepdim=True)
            bond = vector / distance
        with self.scope("radial_linear"):
            rbf = torch.exp(-4 * (distance - self.rbf_centers).square())
            x = self.embed(workload.species)
        with self.scope("sh"):
            edge = self.angular(bond, spin, src)
        for layer in self.interactions:
            # The public M4 tail receives expanded edges; an earlier dual convolution keeps its factors.
            if layer.m4 is not None and self.dual:
                with self.scope("sh"):
                    edge = self.expanded_edge(*edge)
            x = layer(x, edge, rbf, workload, self.scope)
        with self.scope("radial_linear"):
            atomic_energy = self.energy(x)
            if self.hybrid:
                even, odd = self.soc_projection(self.couple(x)).chunk(2, dim=-1)
                thin = torch.cat((F.silu(even), odd.square()), dim=-1)
                atomic_energy = atomic_energy + self.soc_readout(thin)
        return atomic_energy


def step(model, workload, mode):
    derivative = mode != "inference"
    training = mode == "force_training"
    pos = workload.pos.detach().requires_grad_(derivative)
    spin = workload.spin.detach().requires_grad_(derivative and model.magnetic)
    with torch.set_grad_enabled(derivative):
        atomic = model(pos, spin, workload)
        with model.scope("other"):
            energy = atomic.sum()
        values = {"energy": energy, "atomic_energies": atomic}
        if derivative:
            inputs = (pos, spin) if model.magnetic else (pos,)
            field = torch.autograd.grad(-energy, inputs, create_graph=training)
            values["forces"] = field[0]
            if model.magnetic:
                with model.scope("other"):
                    values["torques"] = torch.cross(spin, field[1], dim=-1)
        if training:
            with model.scope("other"):
                loss = (energy / pos.shape[0] - workload.target_energy).square()
                loss = loss + (values["forces"] - workload.force_target).square().mean()
                if model.magnetic:
                    loss = loss + (values["torques"] - workload.torque_target).square().mean()
            tensors = dict(model.named_parameters())
            gradients = torch.autograd.grad(loss, tuple(tensors.values()))
            values["loss"] = loss
            values.update((f"grad.{name}", grad) for name, grad in zip(tensors, gradients))
    return values


def detached_step(model, workload, mode):
    return {name: tensor.detach().cpu() for name, tensor in step(model, workload, mode).items()}


def measure(model, workload, mode, warmup, repeats):
    for _ in range(warmup):
        step(model, workload, mode)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        step(model, workload, mode)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    median = statistics.median(samples)
    return {
        "samples_ms": samples,
        "median_ms": median,
        "steps_per_second": 1e3 / median,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / (2**20),
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / (2**20),
    }


def numerical_environment(dtype, threads):
    torch.set_default_dtype(dtype)
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def cpu_preflight(model_name, dtype_name):
    dtype = DTYPES[dtype_name]
    numerical_environment(dtype, 1)
    workload = Workload("smoke", dtype, "cpu")
    reference = Potential(model_name, "codegen", workload)
    alternative = Potential(model_name, "folded" if reference.hybrid else "triton", workload)
    if not reference.hybrid:
        for source, target in zip(reference.interactions, alternative.interactions):
            # Exercise the v2 hot operators on this smoke graph without a GPU.
            target.conv = source.conv
    alternative.prepare(workload)
    for mode in MODES:
        expected = detached_step(reference, workload, mode)
        checks = gradient_check(detached_step(alternative, workload, mode), expected, dtype_name)
        print(model_name, mode, checks["status"], flush=True)
        if checks["status"] != "ok":
            raise RuntimeError(checks)
        workload.prepare_reference_windows(nodes_per_window=3)
        try:
            checks = gradient_check(detached_step(reference, workload, mode), expected, dtype_name)
        finally:
            workload.reference_windows = ()
        print(model_name, "chunked-codegen", mode, checks["status"], flush=True)
        if checks["status"] != "ok":
            raise RuntimeError(checks)
    if model_name == "hybrid-lambda2":
        # M4's CPU fallback validates the same projected layouts used by its CUDA tiles.
        m4 = Potential(model_name, "kron-m4", workload)
        m4.interactions[0].conv = reference.interactions[0].conv
        for mode in MODES:
            checks = gradient_check(step(m4, workload, mode), step(reference, workload, mode), dtype_name)
            print(model_name, "m4", mode, checks["status"], flush=True)
            if checks["status"] != "ok":
                raise RuntimeError(checks)


def build_chunked_reference(model, workload, mode, output):
    started = time.monotonic()
    torch.cuda.empty_cache()
    workload.prepare_reference_windows(nodes_per_window=8)
    try:
        state = detached_step(model, workload, mode)
        if not all(bool(torch.isfinite(tensor).all()) for tensor in state.values()):
            raise ValueError("chunked codegen produced a non-finite observable")
        torch.save(state, output)
        return {"status": "ok", "seconds": time.monotonic() - started, "nodes_per_window": 8}
    except Exception as exc:
        traceback.print_exc()
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        workload.reference_windows = ()


def check_against_reference(state, mode, dtype, output, arm):
    for reference in ("codegen", "codegen-chunked"):
        path = output / f"{reference}-{mode}.pt"
        if path.is_file():
            expected = torch.load(path, map_location="cpu", weights_only=True)
            return {"reference": reference, **gradient_check(state, expected, dtype)}
    torch.save(state, output / f"{arm}-{mode}.pt")
    return {"status": "reference_unavailable"}


def cuda_oom(error):
    if isinstance(error, torch.OutOfMemoryError):
        return True
    # The TorchScript codegen interpreter can wrap the allocator exception in RuntimeError.
    return any(text in str(error).lower() for text in (
        "cuda out of memory", "cuda error: out of memory", "cuda_error_out_of_memory",
    ))


def product_digest():
    # Match run_gpu.sh so a CPU reference is tied to the same working-tree contents as the GPU row.
    command = "git ls-files -z -- te3nn benchmarks | xargs -0 sha256sum | sha256sum"
    return subprocess.check_output(["bash", "-o", "pipefail", "-c", command], text=True).split()[0]


def experiment_digest():
    directory = Path(__file__).resolve().parent
    files = ("exp2_e2e_mlip.py", "exp2_profile.py", "exp2_protocol.py")
    digest = hashlib.sha256()
    for name in files:
        digest.update(hashlib.sha256((directory / name).read_bytes()).digest())
    return digest.hexdigest()


def cpu_reference(args, model_name, graph_name, dtype_name):
    if "SLURM_JOB_ID" not in os.environ:
        raise RuntimeError("The full-graph CPU reference requires a Slurm allocation")
    source = product_digest()
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    experiment_hash = experiment_digest()
    codegen = json.loads((args.out / "codegen.json").read_text())
    if codegen.get("model") != model_name or codegen.get("graph") != graph_name or codegen.get("dtype") != dtype_name:
        raise RuntimeError("The CPU reference cell differs from the recorded GPU codegen workload")
    original_hash = codegen.get("script_sha256")
    arms = {}
    for arm in variants(model_name)[1:]:
        path = args.out / f"{arm}.json"
        if not path.is_file():
            continue
        row = json.loads(path.read_text())
        if row.get("script_sha256") == original_hash:
            arms[arm] = row.get("modes", {})
    outstanding = {}
    for mode, record in codegen.get("modes", {}).items():
        if record["status"] != "oom":
            continue
        needs_reference = [
            arm for arm, rows in arms.items()
            if rows.get(mode, {}).get("status") == "ok"
            and rows[mode].get("verification", {}).get("status") == "reference_unavailable"
        ]
        if needs_reference:
            outstanding[mode] = needs_reference
    dtype = DTYPES[dtype_name]
    numerical_environment(dtype, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    workload = Workload(graph_name, dtype, "cpu")
    model = Potential(model_name, "codegen", workload)
    if original_hash != script_hash or codegen.get("experiment_sha256", experiment_hash) != experiment_hash:
        # Code may have changed while collecting other cells. Recheck the original checkpoint and full
        # graph observables on a successful reference mode before verifying the missing modes.
        controls = [mode for mode in MODES if (args.out / f"codegen-{mode}.pt").is_file()]
        if not controls:
            raise RuntimeError("The prior script digest differs and no recorded GPU codegen control is available")
        control = controls[-1]
        previous = torch.load(args.out / f"codegen-{control}.pt", map_location="cpu", weights_only=True)
        anchor = gradient_check(detached_step(model, workload, control), previous, dtype_name)
        if anchor["status"] != "ok":
            raise RuntimeError(f"CPU reference anchor failed for {control}: {anchor}")
    else:
        control = None
    results = {}
    for mode, names in outstanding.items():
        started = time.monotonic()
        expected = detached_step(model, workload, mode)
        torch.save(expected, args.out / f"codegen-cpu-{mode}.pt")
        results[mode] = {}
        for arm in names:
            actual = torch.load(args.out / f"{arm}-{mode}.pt", map_location="cpu", weights_only=True)
            result = gradient_check(actual, expected, dtype_name)
            results[mode][arm] = {"reference": "codegen-cpu", **result}
        print(mode, time.monotonic() - started, flush=True)
    terminal_source = product_digest()
    if source != terminal_source:
        raise RuntimeError("Source changed during the CPU reference")
    write_json(args.out / "cpu-reference.json", {
        "job": os.environ["SLURM_JOB_ID"], "source_sha256": source,
        "script_sha256": script_hash, "experiment_sha256": experiment_hash,
        "gpu_script_sha256": original_hash, "anchor_mode": control,
        "verification": results,
    })


def worker(args, model_name, graph_name, dtype_name):
    dtype = DTYPES[dtype_name]
    numerical_environment(dtype, 1)
    os.environ["TE3NN_TRITON_NOSOC"] = "factorized" if args.arm in ("factorized-dual", "dual-m4") else "kron"
    os.environ["TE3NN_TRITON_BACKWARD_STREAMS"] = "0"

    props = torch.cuda.get_device_properties(0)
    gpu_uuid = str(props.uuid)
    row = {
        "model": model_name, "graph": graph_name, "dtype": dtype_name, "variant": args.arm,
        "gpu": props.name, "gpu_uuid": gpu_uuid if gpu_uuid.startswith("GPU-") else "GPU-" + gpu_uuid,
        "gpu_memory_mib": props.total_memory / (2**20), "job": os.environ.get("SLURM_JOB_ID"),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "array_job": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "experiment_sha256": experiment_digest(),
        "modes": {},
    }
    result_path = args.out / f"{args.arm}.json"
    try:
        workload = Workload("smoke" if args.smoke else graph_name, dtype)
        model = Potential(model_name, args.arm, workload).cuda()
        model.prepare(workload)
        row.update({
            "graph_stats": workload.stats, "parameters": sum(p.numel() for p in model.parameters()),
            "layers": [{
                "edge_dim": layer.conv.irreps_in2.dim, "mid_dim": layer.conv.irreps_out.dim,
                "paths": len(layer.conv.instructions), "edge_weights": layer.conv.weight_numel,
            } for layer in model.interactions],
            "status": "ran",
        })
    except Exception as exc:
        row.update(status="setup_error", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        write_json(result_path, row)
        return

    for mode in MODES:
        result = {}
        started = time.monotonic()
        reference_path = args.out / f"codegen-{mode}.pt"
        try:
            state = detached_step(model, workload, mode)
            implementations = []
            for layer in model.interactions:
                expected = convolution_backend(args.arm)
                actual = layer.m4.last_impl if layer.m4 is not None else layer.conv.last_impl
                if actual != expected:
                    raise RuntimeError(f"expected {expected} convolution, observed {actual}")
                implementations.append(
                    {"backend": actual,
                     "nosoc_variant": layer.conv.nosoc_variant if layer.m4 is None else "kron",
                     "m4": layer.m4 is not None}
                )
            result["implementations"] = implementations
            if args.arm == "codegen":
                torch.save(state, reference_path)
                result["verification"] = {"reference": "codegen", **gradient_check(state, state, dtype_name)}
            else:
                result["verification"] = check_against_reference(state, mode, dtype_name, args.out, args.arm)
            result["first_step_seconds"] = time.monotonic() - started
            result.update(measure(model, workload, mode, args.warmup, args.repeats))
            result["atoms_per_second"] = workload.stats["num_nodes"] * result["steps_per_second"]
            result["status"] = "ok"
        except Exception as exc:
            status = "oom" if cuda_oom(exc) else "error"
            result.update(status=status, error=f"{type(exc).__name__}: {exc}")
            traceback.print_exc()

        if args.arm == "codegen" and result["status"] == "oom" and not reference_path.is_file():
            result["chunked_reference"] = build_chunked_reference(
                model, workload, mode, args.out / f"codegen-chunked-{mode}.pt"
            )

        if result["status"] == "ok" and not args.no_profile:
            try:
                result["breakdown"] = profile_step(model, workload, mode, step)
            except Exception as exc:
                result["breakdown"] = {"error": f"{type(exc).__name__}: {exc}"}
                traceback.print_exc()
        row["modes"][mode] = result
        write_json(result_path, row)
        print(json.dumps({"variant": args.arm, "mode": mode, **{k: v for k, v in result.items() if k != "verification"}}), flush=True)
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arm")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-profile", action="store_true")
    parser.add_argument("--cpu-preflight", action="store_true")
    parser.add_argument("--cpu-reference", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--jobs", nargs="+", help="Slurm array IDs as GPU_MODEL:JOB_ID pairs")
    args = parser.parse_args()
    if args.collect:
        if not args.jobs:
            parser.error("--collect requires --jobs")
        collect(args)
        return
    if args.cell is None:
        args.cell = int(os.environ["SLURM_ARRAY_TASK_ID"])
    model, graph, dtype = CELLS[args.cell]
    if args.cpu_preflight:
        cpu_preflight(model, dtype)
        return
    if args.cpu_reference:
        if args.out is None:
            parser.error("--cpu-reference requires a GPU allocation's --out directory")
        cpu_reference(args, model, graph, dtype)
        return
    if args.arm:
        worker(args, model, graph, dtype)
        return

    gpu, job = os.environ["PAPER_GPU"], os.environ["SLURM_JOB_ID"]
    if args.out is None:
        root = Path(os.environ["PAPER_RAW"]) / "exp2"
        args.out = root / ("smoke" if args.smoke else "matrix") / f"{gpu}-{args.cell:02d}-{job}"
    args.out.mkdir(parents=True, exist_ok=True)
    for arm in variants(model):
        cmd = [sys.executable, __file__, "--cell", str(args.cell), "--arm", arm, "--out", str(args.out),
               "--warmup", str(args.warmup), "--repeats", str(args.repeats)]
        if args.smoke:
            cmd.append("--smoke")
        if args.no_profile:
            cmd.append("--no-profile")
        completed = subprocess.run(cmd, check=False)
        if completed.returncode:
            print(f"{arm} worker exited {completed.returncode} in {args.out}", flush=True)
            result = args.out / f"{arm}.json"
            if not result.exists():
                write_json(result, {"model": model, "graph": graph, "dtype": dtype, "variant": arm,
                                    "gpu": gpu, "job": job, "modes": {}, "status": "worker_exit",
                                    "returncode": completed.returncode})


if __name__ == "__main__":
    main()
