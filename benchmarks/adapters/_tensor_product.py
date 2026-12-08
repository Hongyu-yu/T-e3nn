"""Verified standalone tensor products in the installed Luna and OEq APIs."""

import contextlib
import time

from . import DTYPE_TOLERANCES, FP64_TOLERANCE, INSTANCE_CHECK, LIBRARY_NORMALIZATION, PROBE_GRAPH
from . import Adapter, AdapterError, AdapterMismatch, AdapterUnavailable, _digest_json, derivative_probe, load
from . import codegen_tp_kwargs, import_te3nn, release_device_memory, require_device, require_te3nn

PROBE_BATCH = 7


def _erased(reference):
    ErasedProblem = import_te3nn("kernels.ir").ErasedProblem

    # The convolution IR has a narrower scope (per-sample UVU), so take the normalized instructions from the TP.
    irreps = [reference.irreps_in1, reference.irreps_in2, reference.irreps_out]
    labels = ["+".join(f"{mul}x{ir.l}{'e' if ir.p == 1 else 'o'}" for mul, ir in operand) for operand in irreps]
    return ErasedProblem(*labels, [tuple(ins[:6]) for ins in reference.instructions])


def _probe_inputs(torch, reference, seed, order):
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def random(*shape):
        return torch.randn(shape, dtype=torch.float64, generator=generator)

    weight_shape = (reference.weight_numel,) if reference.shared_weights else (PROBE_BATCH, reference.weight_numel)
    inputs = (
        random(PROBE_BATCH, reference.irreps_in1.dim),
        random(PROBE_BATCH, reference.irreps_in2.dim),
        random(*weight_shape),
    )
    cotangents = [random(PROBE_BATCH, reference.irreps_out.dim)]
    cotangents += [tuple(random(*value.shape) for value in inputs) for _ in range(1, order)]
    return inputs, cotangents


def _compare(torch, label, expected, actual, dtype, tolerance):
    row = {"tensor": label, "shape": list(expected.shape)}
    if actual.shape != expected.shape or actual.dtype != dtype:
        return dict(row, passed=False, error="shape/dtype {}/{}".format(list(actual.shape), actual.dtype))
    actual = actual.detach().cpu().double()
    difference = (actual - expected).abs()
    finite = bool(torch.isfinite(expected).all() and torch.isfinite(actual).all())
    largest = float(difference.max()) if difference.numel() else 0.0
    scale = float(expected.abs().max()) if expected.numel() else 0.0
    return dict(
        row,
        passed=finite and bool((difference <= tolerance["atol"] + tolerance["rtol"] * expected.abs()).all()),
        max_abs_error=largest if finite else None,
        max_rel_error=(largest / scale if scale else largest) if finite else None,
    )


def _verify(torch, reference, apply, name, device, order):
    inputs, cotangents = _probe_inputs(torch, reference, PROBE_GRAPH["seed"], order)
    expected = derivative_probe(torch, reference, inputs, cotangents, order)
    on_device = tuple(value.to(device) for value in inputs)
    device_cotangents = [cotangents[0].to(device)]
    device_cotangents += [tuple(value.to(device) for value in level) for level in cotangents[1:]]
    try:
        actual = derivative_probe(torch, apply, on_device, device_cotangents, order)
    except Exception as error:
        raise AdapterMismatch("{} failed the standalone float64 probe (order {}): {!r}".format(name, order, error)) from error

    rows = [
        _compare(torch, label.replace("/edge_attr", "/y"), wanted, value, torch.float64, FP64_TOLERANCE)
        for (label, wanted), (_, value) in zip(expected, actual)
    ]
    failures = [row for row in rows if not row["passed"]]
    if failures:
        raise AdapterMismatch("{} disagrees with the T-e3nn float64 reference: {}".format(name, failures), details=rows)
    return {
        "status": "PASS",
        "order": order,
        "verified_order": order,
        "dtype": "torch.float64",
        "device": str(device),
        "reference_device": "cpu",
        "tolerance": dict(FP64_TOLERANCE),
        "batch": PROBE_BATCH,
        "seed": PROBE_GRAPH["seed"],
        "tensors": rows,
    }


def _check_instance(torch, reference, apply, name, dtype, device):
    seed = INSTANCE_CHECK["seed"]
    inputs, _ = _probe_inputs(torch, reference, seed, 0)
    # Compare the CUDA instance with a CPU float64 evaluation of the same representable input values.
    inputs = tuple(value.to(dtype=dtype) for value in inputs)
    with torch.no_grad():
        expected = reference(*(value.double() for value in inputs))
        try:
            actual = apply(*(value.to(device) for value in inputs))
        except Exception as error:
            raise AdapterMismatch("{} failed the standalone instance check: {!r}".format(name, error)) from error
    tolerance = DTYPE_TOLERANCES[str(dtype)]
    row = _compare(torch, "output", expected, actual, dtype, tolerance)
    return dict(
        row,
        status="PASS" if row["passed"] else "FAIL",
        dtype=str(dtype),
        device=str(device),
        reference_device="cpu",
        dtype_tolerance=dict(tolerance),
        within_dtype_tolerance=row["passed"],
        batch=PROBE_BATCH,
        seed=seed,
    )


def create(name, problem, dtype, device, shared_weights, order, allow_cpu, library):
    import torch

    te3nn = require_te3nn()
    o3 = import_te3nn("o3")
    if name == "oeq-nondet":
        raise AdapterUnavailable("OpenEquivariance 0.7.0 exposes one standalone TensorProduct algorithm; use backend oeq")
    if order not in (2, 3):
        raise ValueError("the standalone tensor product probe verifies through order 2 or 3")
    if str(dtype) not in DTYPE_TOLERANCES:
        raise AdapterUnavailable("{} runs float32 or float64, got {}".format(name, dtype))
    device = require_device(torch, device, allow_cpu)
    module = load(name)
    if library is None:
        library = module.import_library()
    started = time.perf_counter()
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        reference = o3.TensorProduct(*problem, shared_weights=shared_weights, internal_weights=False, **codegen_tp_kwargs(o3))
    finally:
        torch.set_default_dtype(previous)
    erased = _erased(reference)
    front_end = {
        "irreps_in1": str(reference.irreps_in1),
        "irreps_in2": str(reference.irreps_in2),
        "irreps_out": str(reference.irreps_out),
        "instructions": [list(ins) for ins in reference.instructions],
        "weight_numel": reference.weight_numel,
        "shared_weights": shared_weights,
    }

    def build(build_dtype):
        context = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
        try:
            with context:
                result = module.tensor_product(library, erased, build_dtype, device, shared_weights)
        except AdapterError:
            raise
        except Exception as error:
            raise AdapterUnavailable(
                "{} cannot build this standalone problem in {}: {!r}".format(name, build_dtype, error)
            ) from error
        if result[1] != reference.weight_numel:
            raise AdapterMismatch("{} expects {} weights, T-e3nn expects {}".format(name, result[1], reference.weight_numel))
        return result

    check = build(torch.float64)
    built = time.perf_counter()
    verification = _verify(torch, reference, check[0], name, device, order)
    verified = time.perf_counter()
    if dtype != torch.float64:
        del check
        release_device_memory(torch, device)
        check = build(dtype)
    apply, weight_numel, path_error, library_tp = check
    bound = time.perf_counter()
    instance = _check_instance(torch, reference, apply, name, dtype, device)
    checked = time.perf_counter()
    if not instance["passed"]:
        raise AdapterMismatch(
            "{} disagrees with the T-e3nn float64 reference in the {} standalone instance check".format(name, dtype),
            details=instance,
        )
    info = {
        "adapter": name,
        "ir_key": _digest_json(front_end),
        "library": module.describe(library),
        "te3nn": te3nn,
        "erasure": {
            "irreps_in1": erased.irreps_in1,
            "irreps_in2": erased.irreps_in2,
            "irreps_out": erased.irreps_out,
            "num_instructions": len(erased.instructions),
            "sha256": _digest_json(list(erased)),
        },
        "normalization": dict(LIBRARY_NORMALIZATION, path_weight="c * c"),
        "path_weight_max_rel_error": path_error,
        "verification": verification,
        "instance_check": instance,
        "tensor_product": dict(library_tp, dtype=str(dtype), weight_numel=weight_numel, shared_weights=shared_weights),
        "build_seconds": built - started,
        "verify_seconds": verified - built,
        "bind_seconds": bound - verified,
        "instance_check_seconds": checked - bound,
    }
    release_device_memory(torch, device)
    return Adapter(name, apply, info, front_end)
