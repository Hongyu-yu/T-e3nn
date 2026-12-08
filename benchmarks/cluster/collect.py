"""Collect tensor product and convolution evidence, Nsight summaries, and JUnit lane checks.

``matrix`` reads the run directories written by ``matrix.py run`` (``plan.json``, ``matrix.json``,
``cells/<cell>/cell.json``, ``pairs.json`` and every report). It re-validates each formal report with the
driver's own ``validate_report``, rejects a report that is not of the cell and arm it is counted for (family, pass,
dtype, layer, U, lmax, graph, backend and source tree, compared field by field) and recomputes, per arm, the median
per-step wall time (``per_step_wall``) and the median steady process GPU peak (NVML, the quantity ``compare-pairs``
gates), alongside the allocator peaks and the first-step (JIT) time. When one arm runs LunaEquivariance (the bar),
the roadmap section 1.3 criterion is

    PASS  iff  median time(subject) <= median time(Luna)  and  median GPU peak(subject) <= 1.05 x Luna's,

on valid, complete, formal evidence. Like ``compare-pairs`` (section 8: >= 10 % better with <= 5 % regressions),
which is reported next to it, this is a performance verdict only: the numerical probe (``compare-tensors``) is a
separate acceptance, reported per cell with its error magnitudes and summarized as numerical failures, never folded
into a performance pass.

The Dual-bar comparison combines formal pairs of the same candidate and workload against Luna, deterministic OEq,
and nondeterministic OEq. Each metric has its own reference minimum, and the candidate must match or beat both
minima. A missing reference leaves the Dual bar incomplete.

Gates are kept per GPU type and per comparison, and an arm is identified by its label **and** its source manifest
(``label@<manifest sha256 prefix>``), so evidence of different frozen trees never merges:

* the Luna-bar gate of a subject against Luna (roadmap 1.3): ``FAIL`` if any primary-set cell is not ``PASS``
  (invalid and incomplete cells count), ``PASS`` once every primary cell passed or is excluded as infeasible;
* the P2 operator gate against v1.0 (roadmap 7, P2; G2/G3): a formal comparison whose baseline arm is a v1.0 tree
  (no ``e3nn/kernels``, run as the ``inline-v1-reference``) and whose candidate is a v2 arm. A cell passes iff
  ``compare-pairs`` accepted it (``PERFORMANCE_PASS``: >= 10 % median gain in every pair, <= 5 % regressions) and
  the median GPU peak is not above v1.0's (G3: ratio <= 1.0); its numerical acceptance is listed separately.

``INFEASIBLE`` is the evidence-backed exclusion class: a cell whose measurement ran out of memory (CUDA, or the host
allocator on the inputs), recorded by ``matrix.py`` with the log, its sha256 and the matched line (feasibility plans
go on after it; formal plans stop). Collection re-verifies that evidence. A primary cell without formal measurements
is excluded from a gate only if the reference arm of that gate (Luna, or v1.0 for the operator gate) ran out of
memory on that GPU type; if only the subject did, the cell fails the gate (it needs more memory than the reference).
Tier-3 GPUs (compute capability < 8.0) have no performance gates (roadmap 1.2), and ``EXPERIMENTAL`` cells (triton
with ``TE3NN_TRITON_ALLOW_SM70=1``) never enter a gate. Tier-2 GPU types (the a800, a30, h800, h20 aliases) have the
numerical gate and performance spot checks only: their rows keep their verdicts, no aggregate gate is formed.
``INFORMATIONAL`` cells have a ``fastest`` arm (library dispatch, ``conv.selected_backend`` per arm in the metrics):
they are measured and compared like any cell, with the Luna ratios when one arm is Luna, but never enter a gate; the
gates compare explicit backends. Reports must have run with the plan's tuning (the frozen cache's digest in ``cache``
mode, or ``TE3NN_TRITON_AUTOTUNE=0`` for the architecture defaults), and a tuned arm (triton, fastest) measured with a
frozen cache is identified by its label, manifest **and** cache (``triton@<manifest>+tune-<cache>``), so cells tuned
differently never merge into one gate. Collection never upgrades evidence: incomplete stays incomplete.

``ncu`` and ``nsys`` condense Nsight CSV exports (``nsight_profile.sbatch``) into the H1-H5 quantities;
``junit`` fails a GPU lane in which no GPU test (``--gpu-tests``, default: test modules named ``*gpu_test``)
executed, whatever else ran.

Usage::

    collect.py matrix --results DIR [DIR ...] --json OUT.json --markdown OUT.md
    collect.py ncu --report luna=ncu-luna.csv --report triton=ncu-triton.csv --json OUT.json
    collect.py nsys --report luna=nsys-luna_cuda_gpu_kern_sum.csv --steps 1 --json OUT.json
    collect.py junit --junit junit.xml --require-executed 1 --gpu-tests triton_gpu_test
"""

import argparse
import csv
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import sys
import xml.etree.ElementTree as ElementTree

DRIVER = Path(__file__).resolve().parents[1] / "tensor_product.py"
SOC_FAMILY = "conv-uvu-soc"
BAR_BACKEND = "luna"
DUAL_BAR_BACKENDS = (BAR_BACKEND, "oeq", "oeq-nondet")
DUAL_BAR_METRICS = {
    "time": ("median_step_seconds", "step_seconds"),
    "memory": ("median_gpu_peak_bytes", "gpu_peak_bytes"),
}
MEMORY_TOLERANCE = 1.05
OPERATOR_GPU_TOLERANCE = 1.0  # G3: process GPU peak not above v1.0
# Roadmap 1.3 primary set: NequIP-SOC layers 1/2, U in {16, 32, 64}, lmax in {1, 2, 3}, the three graphs, all four
# passes; float32 everywhere and additionally float64 on A100/H100.
PRIMARY = {
    "layer": (0, 1),
    "num_features": (16, 32, 64),
    "lmax": (1, 2, 3),
    "graph": ("spingnn-3408", "omat-768", "md-10k"),
    "workload": ("inference", "backward", "double-backward", "triple-backward"),
}
FP64_GPUS = ("a100", "h100")
TIER2_GPUS = ("a800", "a30", "h800", "h20")  # roadmap 1.2: numerical gate and performance spot checks
TIER3_GPUS = ("v100",)  # roadmap 1.2: compute capability < 8.0, function only
INFORMATIONAL_BACKENDS = ("fastest",)  # library dispatch: measured, never a gate
TUNED_BACKENDS = ("triton", "fastest")  # arms whose kernels read the tuning cache
VERDICT_ORDER = (
    "PASS",
    "FAIL",
    "NO_BAR",
    "INFORMATIONAL",
    "NOT_FORMAL",
    "INFEASIBLE",
    "EXPERIMENTAL",
    "INVALID",
    "INCOMPLETE",
)
# Same pattern as matrix.py OUT_OF_MEMORY (a test keeps them identical): CUDA allocation failures, and the host
# allocator failing on the inputs (generated on the CPU, then copied to the GPU).
OUT_OF_MEMORY = re.compile(
    r"OutOfMemoryError|CUDA out of memory|CUDA error: out of memory|CUDA_ERROR_OUT_OF_MEMORY|cudaErrorMemoryAllocation"
    r"|DefaultCPUAllocator: can't allocate memory"
)
GPU_TESTS = r"gpu_test"  # junit: test modules named *gpu_test (tests/kernels/triton_gpu_test.py)


def load_matrix():
    """The controller next to this file (its tuning checks are the ones the matrix applied while measuring)."""
    spec = importlib.util.spec_from_file_location(
        "te3nn_cluster_matrix_controller", str(Path(__file__).with_name("matrix.py"))
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_driver(path=DRIVER):
    spec = importlib.util.spec_from_file_location("te3nn_measurement_driver", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cell_id(cell):
    return "l{layer}-u{num_features}-lmax{lmax}-{graph}-{workload}-{dtype}".format(**cell)


def is_primary(cell, gpu_type):
    if cell.get("family", SOC_FAMILY) != SOC_FAMILY or any(cell.get(key) not in values for key, values in PRIMARY.items()):
        return False
    return cell["dtype"] == "float32" or (cell["dtype"] == "float64" and gpu_type in FP64_GPUS)


def primary_cells(gpu_type):
    """Cell ids of the primary set of ``gpu_type``."""
    keys = tuple(PRIMARY)
    dtypes = ("float32", "float64") if gpu_type in FP64_GPUS else ("float32",)
    return [
        cell_id(dict(zip(keys, values), dtype=dtype))
        for values in itertools.product(*(PRIMARY[key] for key in keys))
        for dtype in dtypes
    ]


def gpu_tier(gpu_type):
    return 3 if gpu_type in TIER3_GPUS else 2 if gpu_type in TIER2_GPUS else 1


def arm_key(arm, tuning=None):
    """An arm's identity across plans: its label and its source manifest (and its frozen tuning cache, if tuned)."""
    key = "{}@{}".format(arm["label"], str(arm.get("manifest_sha256", "unknown"))[:12])
    if (tuning or {}).get("policy") == "frozen" and arm["backend"] in TUNED_BACKENDS:
        key += "+tune-{}".format(str(tuning.get("cache_sha256"))[:12])
    return key


def check_tuning(report, tuning):
    """A report must have run with the plan's tuning policy (plans without one predate it)."""
    recorded = (report.get("measurement") or {}).get("tuning")
    if not tuning or recorded is None:
        return
    if tuning["policy"] == "frozen":
        if recorded.get("autotune") != "cache" or recorded.get("cache_sha256") != tuning.get("cache_sha256"):
            raise ValueError(
                "report ran with TE3NN_TRITON_AUTOTUNE={} and cache {}, not the plan's frozen cache {}".format(
                    recorded.get("autotune"), str(recorded.get("cache_sha256"))[:12], str(tuning.get("cache_sha256"))[:12]
                )
            )
    elif recorded.get("autotune") != "0":
        raise ValueError(
            "report ran with TE3NN_TRITON_AUTOTUNE={}, the plan measures the defaults (0)".format(recorded.get("autotune"))
        )


def is_v1_reference(arm):
    """A v1.0 tree (no kernel layer; plans record it from the manifest), measured with the codegen backend."""
    source = arm.get("source") or {}
    return arm["backend"] == "codegen" and source.get("kernel_layer") is False


def median(values):
    values = [value for value in values if value is not None]
    return statistics.median(values) if values else None


def arm_metrics(driver, reports):
    def steady(report, key):
        return report["memory"]["steady"].get(key)

    def allocator(report, key):
        return (report.get("steady_allocator") or {}).get(key)

    step_seconds = [driver.per_step_wall(report) for report in reports]
    gpu_peaks = [steady(report, "gpu_peak_bytes") for report in reports]
    return {
        "runs": len(reports),
        "median_step_seconds": median(step_seconds),
        "step_seconds": step_seconds,
        "median_gpu_peak_bytes": median(gpu_peaks),
        "gpu_peak_bytes": gpu_peaks,
        "max_gpu_peak_bytes": max((value or 0 for value in gpu_peaks), default=0) or None,
        "median_host_peak_bytes": median(steady(report, "host_peak_bytes") for report in reports),
        "median_peak_allocated_bytes": median(allocator(report, "peak_allocated_bytes") for report in reports),
        "median_peak_reserved_bytes": median(allocator(report, "peak_reserved_bytes") for report in reports),
        "median_first_step_seconds": median(report["conv"].get("first_step_seconds") for report in reports),
        "median_setup_seconds": median(report.get("setup_seconds") for report in reports),
        "last_impl": sorted({str(report["conv"].get("last_impl")) for report in reports}),
        "selected_backend": sorted({str(report["conv"].get("selected_backend")) for report in reports}),
        "tuning": sorted(
            {
                "{}:{}".format(tuning.get("autotune"), str(tuning.get("cache_sha256"))[:12])
                for tuning in ((report.get("measurement") or {}).get("tuning") or {} for report in reports)
                if tuning
            }
        ),
        "gpu": (
            sorted({"{} {}".format(report["runtime"]["gpu"]["name"], report["runtime"]["gpu"]["uuid"]) for report in reports})
            if all("gpu" in report["runtime"] for report in reports)
            else []
        ),
    }


def verify_oom(evidence):
    """Re-check one out-of-memory record of ``matrix.py``: the log is unchanged and contains the matched line."""
    path = Path(evidence["log"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != evidence["log_sha256"]:
        raise ValueError("out-of-memory log changed: {}".format(path))
    line = evidence["line"]
    if not OUT_OF_MEMORY.search(line) or line not in path.read_text(errors="replace"):
        raise ValueError("out-of-memory line not found in {}".format(path))


def infeasibility(record):
    """``{arm: evidence}`` of the arms that ran out of memory in ``record`` (informal or aborted formal cell)."""
    if record.get("status") == "INFEASIBLE":
        arms = record["infeasible"]["arms"]
        return {name: value for name, value in arms.items() if value.get("status") == "OUT_OF_MEMORY"}
    evidence = record.get("out_of_memory")
    return {evidence["arm"]: evidence} if evidence else {}


def numerical_text(row):
    detail = row.get("numerical_detail") or {}
    worst = detail.get("worst") or {}
    if not worst:
        return ""

    def number(key):
        value = worst.get(key)
        return "-" if value is None else "{:.2e}".format(value)

    failed = detail.get("failed_tensors") or []
    return "{} tensor(s) fail [{}]; worst {}: normwise {}, max abs {}, {} element(s) outside rtol={} atol={}".format(
        len(failed),
        ", ".join(failed),
        worst.get("tensor"),
        number("normwise_rel_error"),
        number("max_abs_error"),
        worst.get("mismatched"),
        worst.get("rtol"),
        worst.get("atol"),
    )


def evaluate_cell(driver, controller, plan, matrix, cell, folder, record):
    """Validate one measured comparison and recompute its metrics from the raw reports."""
    arms = plan["arms"]
    gpu_type = matrix.get("gpu_type")
    tuning = plan.get("tuning")
    row = {
        "gpu_type": gpu_type,
        "allocation": matrix.get("allocation"),
        "cell_id": controller.cell_id(cell),
        "family": plan.get("family", SOC_FAMILY),
        "cell": cell,
        "formal": bool(plan.get("formal")),
        "primary": is_primary(cell, gpu_type),
        "arms": {
            name: {
                "label": arms[name]["label"],
                "backend": arms[name]["backend"],
                "key": arm_key(arms[name], tuning),
                "manifest_sha256": arms[name].get("manifest_sha256"),
                "v1_reference": is_v1_reference(arms[name]),
                "informational": arms[name]["backend"] in INFORMATIONAL_BACKENDS,
            }
            for name in arms
        },
    }
    if tuning:
        row["tuning"] = {key: tuning.get(key) for key in ("policy", "cache_sha256", "gpu_type", "device_name")}
    expectation = ((plan.get("memory") or {}).get("cells") or {}).get(row["cell_id"])
    if expectation is not None:  # matrix.py plan --gpu-type: memory lower bounds and expectations (not evidence)
        row["memory_expectation"] = dict(expectation, gpu_memory_gb=plan["memory"].get("gpu_memory_gb"))
    if record is None:
        return dict(row, verdict="INCOMPLETE", reason="cell not measured")
    oom = infeasibility(record)
    if oom:
        try:
            for evidence in oom.values():
                verify_oom(evidence)
        except (OSError, KeyError, ValueError) as error:
            return dict(row, verdict="INVALID", reason="infeasibility evidence: {}".format(error))
        row["infeasible"] = {name: dict(evidence, arm_key=row["arms"][name]["key"]) for name, evidence in oom.items()}
        if "numerical" in record:
            row["numerical"] = record["numerical"]["status"]
        reason = ", ".join("{} out of GPU memory".format(row["arms"][name]["label"]) for name in sorted(oom))
        return dict(row, verdict="INFEASIBLE", reason=reason)
    if record.get("status") != "COMPLETE":
        return dict(row, verdict="INVALID", reason=record.get("error", record.get("status")))
    row["numerical"] = record["numerical"]["status"]
    row["numerical_detail"] = {key: record["numerical"].get(key) for key in ("failed_tensors", "worst", "diagnostics")}
    row["performance"] = record["performance"]["status"]
    formal = row["formal"]
    reports = {name: [] for name in arms}
    dual_pair = formal and dual_bar_pair(row) is not None
    bindings = []
    try:
        pairs = json.loads((folder / "pairs.json").read_text())["pairs"]
        for pair in pairs:
            for name in pair["order"]:
                path = Path(pair[name])
                contents = path.read_bytes()
                report = json.loads(contents)
                driver.validate_report(report, formal=formal)
                if report.get("conv", {}).get("backend") != arms[name]["backend"]:
                    raise ValueError("{} report ran {!r}".format(name, report.get("conv", {}).get("backend")))
                if report["workload"]["family"] != row["family"] or report["workload"]["workload"] != cell["workload"]:
                    raise ValueError("report workload differs from the planned cell")
                problem = controller.report_cell_error(plan, name, cell, report)
                if problem is not None:  # dtype, layer, U, lmax, graph or source tree of another cell or arm
                    raise ValueError("{} report: {}".format(name, problem))
                check_tuning(report, tuning)
                if (tuning or {}).get("policy") == "frozen":  # the frozen tuned tiles must have been applied
                    expected = (tuning.get("expected") or {}).get(row["cell_id"], {}).get(name)
                    problem = controller.applied_tuning_error(expected, report.get("conv"))
                    if problem is not None:
                        raise ValueError("{} report: {}".format(name, problem))
                reports[name].append(report)
                if dual_pair:
                    bindings.append({"path": str(path.resolve()), "sha256": hashlib.sha256(contents).hexdigest()})
        workloads = {json.dumps(report["workload"], sort_keys=True) for name in reports for report in reports[name]}
        if len(workloads) != 1:
            raise ValueError("arms measured different workloads")
        comparison_path = folder / "compare-pairs.json"
        if formal and comparison_path.is_file():
            comparison = json.loads(comparison_path.read_text())
            row["compare_pairs"] = comparison["median_ratios"]
            if dual_pair and len(pairs) == plan["protocol"]["pairs"] and comparison.get("reports") == bindings:
                row["workload_sha256"] = reports["candidate"][0]["workload_sha256"]
    except (OSError, KeyError, ValueError) as error:
        return dict(row, verdict="INVALID", reason="evidence: {}".format(error))
    row["metrics"] = {name: arm_metrics(driver, reports[name]) for name in arms}
    experimental = list(record.get("experimental") or matrix.get("experimental") or [])
    experimental += [name for name in arms for report in reports[name] if (report.get("conv") or {}).get("experimental")]
    if experimental:
        row["experimental"] = sorted(set(experimental))
        return dict(row, verdict="EXPERIMENTAL", reason="experimental arm(s): {}".format(", ".join(row["experimental"])))
    if not formal:
        return dict(row, verdict="NOT_FORMAL", reason="informal plan (feasibility probe)")
    informational = [name for name in arms if row["arms"][name]["informational"]]
    if (
        row["family"] == SOC_FAMILY
        and row["arms"]["baseline"]["v1_reference"]
        and not row["arms"]["candidate"]["v1_reference"]
        and not informational
    ):
        row["operator_gate"] = operator_verdict(row)
    bars = [name for name in arms if arms[name]["backend"] == BAR_BACKEND]
    if len(bars) != 1:
        if informational:
            return dict(row, verdict="INFORMATIONAL", reason="informational arm(s): {}".format(", ".join(informational)))
        return dict(row, verdict="NO_BAR", reason="no single {} arm".format(BAR_BACKEND))
    bar, subject = bars[0], [name for name in arms if name != bars[0]][0]
    bar_metrics, subject_metrics = row["metrics"][bar], row["metrics"][subject]
    time_ratio = subject_metrics["median_step_seconds"] / bar_metrics["median_step_seconds"]
    if subject_metrics["median_gpu_peak_bytes"] is None or bar_metrics["median_gpu_peak_bytes"] is None:
        return dict(row, verdict="INVALID", reason="missing process GPU memory")
    memory_ratio = subject_metrics["median_gpu_peak_bytes"] / bar_metrics["median_gpu_peak_bytes"]
    failures = []
    if time_ratio > 1.0:
        failures.append("time")
    if memory_ratio > MEMORY_TOLERANCE:
        failures.append("memory")
    row["luna_bar"] = {
        "bar_arm": bar,
        "subject_arm": subject,
        "time_ratio": time_ratio,
        "memory_ratio": memory_ratio,
        "time_ok": time_ratio <= 1.0,
        "memory_ok": memory_ratio <= MEMORY_TOLERANCE,
        "failures": failures,
    }
    if informational:  # e.g. backend="fastest" against Luna: the ratios are information, never a gate
        reason = "informational arm(s): {}; Luna-bar criterion {}".format(
            ", ".join(informational), "not met ({})".format(", ".join(failures)) if failures else "met"
        )
        return dict(row, verdict="INFORMATIONAL", reason=reason)
    return dict(row, verdict="FAIL" if failures else "PASS")


def operator_verdict(row):
    """P2 operator gate of one formal v2-against-v1.0 cell: compare-pairs acceptance and G3 memory."""
    ratios = row.get("compare_pairs") or {}
    failures = []
    if row.get("performance") != "PERFORMANCE_PASS":
        failures.append("performance")
    if ratios.get("gpu") is None or ratios["gpu"] > OPERATOR_GPU_TOLERANCE:
        failures.append("memory")
    return {
        "status": "OPERATOR_FAIL" if failures else "OPERATOR_PASS",
        "failures": failures,
        "median_ratios": ratios,
        "numerical": row.get("numerical"),
    }


def dual_bar_pair(row):
    """The reference and subject arms of an external-vs-internal comparison, in that order."""
    arms = row["arms"]
    for reference, subject in (("baseline", "candidate"), ("candidate", "baseline")):
        if arms[reference]["backend"] in DUAL_BAR_BACKENDS and arms[subject]["backend"] not in (
            *DUAL_BAR_BACKENDS,
            *INFORMATIONAL_BACKENDS,
        ):
            return reference, subject
    return None


def dual_bar_verdict(candidate, references):
    """Compare each candidate metric to the best value from all three external backends."""
    missing = [backend for backend in DUAL_BAR_BACKENDS if backend not in references]
    if missing:
        return {"status": "INCOMPLETE", "missing_references": missing}
    comparisons = {}
    failures = []
    for name, (metric, _) in DUAL_BAR_METRICS.items():
        values = {backend: references[backend].get(metric) for backend in DUAL_BAR_BACKENDS}
        value = candidate.get(metric)
        if any(value is None or not math.isfinite(value) or value <= 0 for value in (value, *values.values())):
            return {"status": "INVALID", "reason": "missing or invalid {} measurement".format(name)}
        backend = min(values, key=values.get)
        limit = values[backend]
        comparisons[name] = {"candidate": value, "reference": backend, "limit": limit, "ratio": value / limit}
        if value > limit:
            failures.append(name)
    return {"status": "FAIL" if failures else "PASS", "failures": failures, **comparisons}


def collect_dual_bar(rows):
    """Join paired evidence of the same workloads and source arms across matrix runs."""
    groups = {}
    for row in rows:
        pair = dual_bar_pair(row)
        if pair is None or not row["formal"] or gpu_tier(row["gpu_type"]) == 3 or row["verdict"] == "EXPERIMENTAL":
            continue
        if row["verdict"] in ("INVALID", "INCOMPLETE", "INFEASIBLE"):
            row["dual_bar"] = {"status": row["verdict"], "reason": row.get("reason")}
            continue
        if "workload_sha256" not in row:
            row["dual_bar"] = {"status": "INVALID", "reason": "missing or changed pair evidence"}
            continue
        reference, subject = pair
        reference_arm = row["arms"][reference]
        candidate = row["arms"][subject]
        key = (
            row["gpu_type"],
            row["family"],
            row["cell_id"],
            candidate["key"],
            candidate["backend"],
            candidate["manifest_sha256"],
            reference_arm["manifest_sha256"],
            row["workload_sha256"],
            (row.get("tuning") or {}).get("cache_sha256"),
        )
        groups.setdefault(key, []).append((row, reference, subject))

    verdicts = []
    for key, evidence in groups.items():
        measurements = {"candidate": []}
        for row, reference, subject in evidence:
            backend = row["arms"][reference]["backend"]
            measurements.setdefault(backend, []).append(row["metrics"][reference])
            measurements["candidate"].append(row["metrics"][subject])
        medians = {}
        for arm, metrics in measurements.items():
            medians[arm] = {}
            for metric, samples_name in DUAL_BAR_METRICS.values():
                values = [value for measurement in metrics for value in measurement[samples_name]]
                medians[arm][metric] = None if None in values else median(values)
        candidate = medians.pop("candidate")
        verdict = dual_bar_verdict(candidate, medians)
        gpu_type, family, identifier, subject_key, backend, candidate_sha, reference_sha, workload_sha, cache_sha = key
        verdict.update(
            gpu_type=gpu_type,
            family=family,
            cell_id=identifier,
            subject=subject_key,
            candidate_backend=backend,
            candidate_manifest_sha256=candidate_sha,
            reference_manifest_sha256=reference_sha,
            workload_sha256=workload_sha,
            cache_sha256=cache_sha,
            runs=sorted({row["run"] for row, _, _ in evidence}),
        )
        for row, _, _ in evidence:
            row["dual_bar"] = verdict
        verdicts.append(verdict)
    return verdicts


def collect_matrix(results, driver=None):
    driver = driver or load_driver()
    controller = load_matrix()
    rows = []
    matrix_files = {path.resolve() for root in results for path in Path(root).rglob("matrix.json")}
    for matrix_file in sorted(matrix_files):
        folder = matrix_file.parent
        matrix = json.loads(matrix_file.read_text())
        plan = json.loads((folder / "plan.json").read_text())
        records = {}
        for path in sorted((folder / "cells").glob("*/cell.json")):
            record = json.loads(path.read_text())
            records[record["cell_id"]] = (path.parent, record)
        for cell in plan["cells"]:
            identifier = controller.cell_id(cell)
            location, record = records.get(identifier, (folder / "cells" / identifier, None))
            row = evaluate_cell(driver, controller, plan, matrix, cell, location, record)
            row.update(run=str(folder), plan=plan.get("name"), matrix_status=matrix.get("status"))
            rows.append(row)
    rows.sort(key=row_order)
    dual_bar = collect_dual_bar(rows)
    summary = summarize(rows)
    for verdict in dual_bar:
        counts = summary[verdict["gpu_type"]].setdefault("dual_bar_verdicts", {})
        status = verdict["status"]
        counts[status] = counts.get(status, 0) + 1
    return {"rows": rows, "dual_bar": dual_bar, "summary": summary, "criteria": criteria()}


def row_order(row):
    """GPU, then the primary-set axes in their natural order (graphs by size, passes by derivative order)."""
    cell = row["cell"]

    def rank(key, value):
        values = PRIMARY.get(key, ("float32", "float64") if key == "dtype" else ())
        return (values.index(value), "") if value in values else (len(values), str(value))

    axes = ("graph", "layer", "num_features", "lmax", "dtype", "workload")
    return (str(row["gpu_type"]), row["family"], *(rank(key, cell.get(key)) for key in axes), row["cell_id"], row["run"])


def criteria():
    return {
        "luna_bar": "median step time <= Luna and median steady process GPU peak <= {} x Luna on formal evidence "
        "(roadmap 1.3; performance only)".format(MEMORY_TOLERANCE),
        "dual_bar": "median step time and median steady process GPU peak <= the respective minima of Luna, "
        "deterministic OEq, and nondeterministic OEq on complete formal evidence (performance only)",
        "compare_pairs": ">= 10% median speed or GPU-memory gain in every pair, <= 5% median regressions (roadmap 8)",
        "operator_gate": "against v1.0 (roadmap 7 P2): compare-pairs PERFORMANCE_PASS and median GPU peak ratio <= {} "
        "(G3) on formal evidence; numerical acceptance listed separately".format(OPERATOR_GPU_TOLERANCE),
        "numerical": "compare-tensors of the per-cell probe with explicit dtype tolerances (roadmap 8); a separate "
        "acceptance that no performance verdict implies",
        "infeasible": "out-of-memory evidence (CUDA or host allocator) recorded by matrix.py (log sha256 and matched "
        "line, re-verified); "
        "excludes a primary cell from a gate only when the gate's reference arm (Luna, or v1.0) ran out of memory",
        "primary_set": dict(PRIMARY, dtype="float32; float64 also on {}".format("/".join(FP64_GPUS))),
    }


def primary_size(gpu_type):
    size = 1
    for values in PRIMARY.values():
        size *= len(values)
    return size * (2 if gpu_type in FP64_GPUS else 1)


def gate(rows_by_cell, gpu_type, reference_key, subject_key, evidence, measured):
    """Classify the primary cells of one comparison; ``measured(row)`` is ``True``/``False`` for a measured cell."""
    passing, failing, excluded = [], [], []
    for identifier in primary_cells(gpu_type):
        rows = rows_by_cell.get(identifier, [])
        verdicts = [measured(row) for row in rows if row["verdict"] not in ("INCOMPLETE", "INFEASIBLE")]
        if verdicts and all(verdicts):
            passing.append(identifier)
        elif verdicts:
            failing.append("{} ({})".format(identifier, ", ".join(sorted({row["verdict"] for row in rows}))))
        elif (identifier, reference_key) in evidence:
            excluded.append("{} ({})".format(identifier, evidence[(identifier, reference_key)]))
        elif (identifier, subject_key) in evidence:
            failing.append("{} (INFEASIBLE: subject out of memory)".format(identifier))
        elif rows:
            failing.append("{} ({})".format(identifier, ", ".join(sorted({row["verdict"] for row in rows}))))
    size = primary_size(gpu_type)
    if failing:
        status = "FAIL"
    elif passing and len(passing) + len(excluded) == size:
        status = "PASS"
    else:
        status = "INCOMPLETE"
    return {
        "gate": status,
        "primary_set_size": size,
        "primary_cells_passing": len(passing),
        "primary_cells_excluded": len(excluded),
        "failing_primary": failing,
        "excluded_primary": excluded,
    }


def summarize(rows):
    """Per GPU type: verdict counts, numerical failures (with magnitudes), infeasible cells and the gates.

    Gates are keyed ``"<subject label>@<manifest> vs <reference label>@<manifest>"``: the Luna-bar gate per subject
    measured against Luna (``subjects``) and the P2 operator gate per v2 arm measured against v1.0
    (``operator_gates``). Tier-3 GPUs report no gates.
    """
    summary = {}
    groups = {}
    for row in rows:
        gpu_type = str(row["gpu_type"])
        gpu = summary.setdefault(
            gpu_type,
            {
                "tier": gpu_tier(gpu_type),
                "cells": 0,
                "verdicts": {},
                "subjects": {},
                "operator_gates": {},
                "numerical_failures": [],
                "infeasible": [],
            },
        )
        gpu["cells"] += 1
        gpu["verdicts"][row["verdict"]] = gpu["verdicts"].get(row["verdict"], 0) + 1
        labels = " vs ".join(arm["label"] for arm in row["arms"].values())
        if row.get("numerical") not in (None, "NUMERICAL_PASS", "NOT_EVALUATED"):
            detail = numerical_text(row)
            gpu["numerical_failures"].append("{} ({}){}".format(row["cell_id"], labels, ": " + detail if detail else ""))
        evidence = groups.setdefault(gpu_type, {"evidence": {}, "luna": {}, "operator": {}})
        for name, oom in (row.get("infeasible") or {}).items():
            evidence["evidence"][(row["cell_id"], oom["arm_key"])] = "INFEASIBLE: {} out of memory, {}".format(
                row["arms"][name]["label"], oom["log"]
            )
            gpu["infeasible"].append("{} ({}: {} out of memory)".format(row["cell_id"], labels, row["arms"][name]["label"]))
        arms = row["arms"]
        # Informational arms (backend="fastest") never enter a gate, whatever the verdict of their row.
        if row["family"] != SOC_FAMILY or not row.get("formal"):
            continue
        if row["verdict"] in ("NOT_FORMAL", "EXPERIMENTAL", "INFORMATIONAL"):
            continue
        if any(arm["backend"] in INFORMATIONAL_BACKENDS for arm in arms.values()):
            continue
        bars = [name for name, arm in arms.items() if arm["backend"] == BAR_BACKEND]
        if len(bars) == 1:
            subject = [name for name in arms if name != bars[0]][0]
            key = (arms[subject]["key"], arms[bars[0]]["key"])
            evidence["luna"].setdefault(key, {}).setdefault(row["cell_id"], []).append(row)
        if arms["baseline"]["v1_reference"] and not arms["candidate"]["v1_reference"]:
            key = (arms["candidate"]["key"], arms["baseline"]["key"])
            evidence["operator"].setdefault(key, {}).setdefault(row["cell_id"], []).append(row)
    for gpu_type, gpu in summary.items():
        group = groups[gpu_type]
        if gpu["tier"] == 3:
            gpu["gates"] = "not applicable: Tier-3 guarantees function only (roadmap 1.2)"
            continue
        if gpu["tier"] == 2:
            gpu["gates"] = "spot checks: Tier-2 has the numerical gate and performance spot checks (roadmap 1.2); see the rows"
            continue
        for (subject, bar), cells in sorted(group["luna"].items()):
            entry = gate(cells, gpu_type, bar, subject, group["evidence"], lambda row: row["verdict"] == "PASS")
            entry.update(subject=subject, bar=bar, cells=sum(len(value) for value in cells.values()))
            entry["luna_bar_gate"] = entry.pop("gate")
            gpu["subjects"]["{} vs {}".format(subject, bar)] = entry

        def operator_pass(row):
            return (row.get("operator_gate") or {}).get("status") == "OPERATOR_PASS"

        for (subject, baseline), cells in sorted(group["operator"].items()):
            entry = gate(cells, gpu_type, baseline, subject, group["evidence"], operator_pass)
            numerical = [row for value in cells.values() for row in value if row.get("numerical")]
            entry.update(
                subject=subject,
                baseline=baseline,
                cells=sum(len(value) for value in cells.values()),
                numerical_pass=sum(row["numerical"] == "NUMERICAL_PASS" for row in numerical),
                numerical_evaluated=len(numerical),
            )
            entry["operator_gate"] = entry.pop("gate")
            gpu["operator_gates"]["{} vs {}".format(subject, baseline)] = entry
    return summary


def milliseconds(value):
    return "-" if value is None else "{:.4g}".format(value * 1e3)


def mebibytes(value):
    return "-" if value is None else "{:.0f}".format(value / 2**20)


def ratio(value):
    return "-" if value is None else "{:.3f}".format(value)


def markdown(collected):
    multiple_families = any(row["family"] != SOC_FAMILY for row in collected["rows"])
    lines = [
        "| GPU | layer | U | lmax | graph | pass | dtype | arms | baseline ms/step | candidate ms/step | time ratio "
        "| baseline GPU MiB | candidate GPU MiB | memory ratio | numerical | compare-pairs | verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    if multiple_families:
        lines[0] += " family | cell |"
        lines[1] += "---|---|"
    for row in collected["rows"]:
        cell, metrics = row["cell"], row.get("metrics", {})
        base, cand = metrics.get("baseline", {}), metrics.get("candidate", {})
        bar = row.get("luna_bar", {})
        time_ratio = bar.get("time_ratio")
        memory_ratio = bar.get("memory_ratio")
        if time_ratio is None and base.get("median_step_seconds") and cand.get("median_step_seconds"):
            time_ratio = cand["median_step_seconds"] / base["median_step_seconds"]
        verdict = row["verdict"] + (" ({})".format(", ".join(bar["failures"])) if bar.get("failures") else "")
        if row["verdict"] in ("INFEASIBLE", "EXPERIMENTAL"):
            verdict += " ({})".format(row["reason"])
        labels = []
        for name in ("baseline", "candidate"):
            label = row["arms"][name]["label"]
            selected = [value for value in metrics.get(name, {}).get("selected_backend", []) if value != "None"]
            if row["arms"][name]["informational"] and selected:
                label += "->" + "/".join(selected)  # what backend="fastest" chose
            labels.append(label)
        if row.get("operator_gate"):
            operator = row["operator_gate"]
            verdict += "; {}{}".format(
                operator["status"], " ({})".format(", ".join(operator["failures"])) if operator["failures"] else ""
            )
        dual = row.get("dual_bar")
        if dual and "subject" not in dual:
            verdict += "; Dual bar {} ({})".format(dual["status"], dual["reason"])
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} vs {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row["gpu_type"],
                cell.get("layer", "-"),
                cell["num_features"],
                cell["lmax"],
                cell.get("graph", "-"),
                cell["workload"],
                cell["dtype"],
                labels[0],
                labels[1],
                milliseconds(base.get("median_step_seconds")),
                milliseconds(cand.get("median_step_seconds")),
                ratio(time_ratio),
                mebibytes(base.get("median_gpu_peak_bytes")),
                mebibytes(cand.get("median_gpu_peak_bytes")),
                ratio(memory_ratio),
                row.get("numerical", "-"),
                row.get("performance", "-"),
                verdict,
            )
        )
        if multiple_families:
            lines[-1] += " {} | {} |".format(row["family"], row["cell_id"])
    if collected["dual_bar"]:
        lines += [
            "",
            "| GPU | family | cell | subject | time reference | time ratio | memory reference | memory ratio | Dual bar |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for verdict in collected["dual_bar"]:
            time, memory = verdict.get("time", {}), verdict.get("memory", {})
            detail = verdict.get("reason") or ", ".join(verdict.get("missing_references") or verdict.get("failures", []))
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    verdict["gpu_type"],
                    verdict["family"],
                    verdict["cell_id"],
                    verdict["subject"],
                    time.get("reference", "-"),
                    ratio(time.get("ratio")),
                    memory.get("reference", "-"),
                    ratio(memory.get("ratio")),
                    verdict["status"] + (" ({})".format(detail) if detail else ""),
                )
            )
    lines += ["", "| GPU | cells | verdicts | gate | comparison | result | primary passing | excluded | failing |"]
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for gpu_type, gpu in sorted(collected["summary"].items()):
        verdicts = ", ".join("{} {}".format(gpu["verdicts"][v], v) for v in VERDICT_ORDER if v in gpu["verdicts"])
        entries = [("Luna bar", name, entry, entry["luna_bar_gate"]) for name, entry in sorted(gpu["subjects"].items())]
        entries += [
            ("P2 operator vs v1.0", name, entry, entry["operator_gate"])
            for name, entry in sorted(gpu["operator_gates"].items())
        ]
        if not entries:
            status = {3: "NOT_APPLICABLE (Tier-3)", 2: "SPOT_CHECKS (Tier-2)"}.get(gpu["tier"], "NOT_EVALUATED")
            lines.append("| {} | {} | {} | - | - | {} | - | - | - |".format(gpu_type, gpu["cells"], verdicts, status))
        for kind, name, entry, status in entries:
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {}/{} | {} | {} |".format(
                    gpu_type,
                    gpu["cells"],
                    verdicts,
                    kind,
                    name,
                    status,
                    entry["primary_cells_passing"],
                    entry["primary_set_size"],
                    entry["primary_cells_excluded"],
                    ", ".join(entry["failing_primary"]) or "-",
                )
            )
    lines.append("")
    for gpu_type, gpu in sorted(collected["summary"].items()):
        failures = "; ".join(gpu["numerical_failures"]) or "none"
        lines.append("Numerical failures on {} (separate acceptance): {}.".format(gpu_type, failures))
        lines.append(
            "Infeasible cells on {} (out of GPU memory): {}.".format(gpu_type, "; ".join(gpu["infeasible"]) or "none")
        )
        for name, entry in sorted(gpu["operator_gates"].items()):
            lines.append(
                "P2 operator gate on {} ({}): numerical acceptance {}/{} probes NUMERICAL_PASS.".format(
                    gpu_type, name, entry["numerical_pass"], entry["numerical_evaluated"]
                )
            )
    lines += ["", "Luna bar: " + collected["criteria"]["luna_bar"] + "."]
    lines.append("Dual bar: " + collected["criteria"]["dual_bar"] + ".")
    lines.append("P2 operator gate: " + collected["criteria"]["operator_gate"] + ".")
    lines.append("compare-pairs: " + collected["criteria"]["compare_pairs"] + ".")
    lines.append("numerical: " + collected["criteria"]["numerical"] + ".")
    lines.append("infeasible: " + collected["criteria"]["infeasible"] + ".")
    return "\n".join(lines) + "\n"


# --- Nsight Compute / Nsight Systems summaries -----------------------------------------------------------------

NCU_FLOPS = {
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum": 2,
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum": 1,
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum": 1,
    "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum": 2,
    "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum": 1,
    "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum": 1,
}
NCU_DURATION = "gpu__time_duration.sum"
TIME_UNITS = {"ns": 1e-9, "nsecond": 1e-9, "us": 1e-6, "usecond": 1e-6, "ms": 1e-3, "msecond": 1e-3, "s": 1.0, "second": 1.0}


def number(text):
    """Nsight CSV value -> float (thousands separators removed); None when not numeric."""
    text = str(text).strip().replace(",", "")
    if not re.fullmatch(r"[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?", text):
        return None
    return float(text)


def read_ncu_raw(path):
    """Rows of ``ncu --import R --csv --page raw`` (header row, unit row, one row per profiled kernel)."""
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2:
        raise ValueError("{}: not an ncu raw CSV export".format(path))
    header, units = rows[0], rows[1]
    kernels = [dict(zip(header, row)) for row in rows[2:] if len(row) == len(header)]
    scales = {name: TIME_UNITS.get(unit.strip(), 1.0) for name, unit in zip(header, units)}
    return kernels, scales


def summarize_ncu(path):
    kernels, scales = read_ncu_raw(path)
    if not kernels:
        raise ValueError("{}: no profiled kernels".format(path))

    def value(kernel, name):
        parsed = number(kernel.get(name, ""))
        return None if parsed is None else parsed * (scales.get(name, 1.0) if name == NCU_DURATION else 1.0)

    def weighted(name, divisor=1.0):
        pairs = [(value(k, NCU_DURATION) or 0.0, value(k, name)) for k in kernels]
        pairs = [(w, v / divisor) for w, v in pairs if v is not None]
        total = sum(w for w, _ in pairs)
        return sum(w * v for w, v in pairs) / total if total > 0 else None

    def total(name):
        values = [value(k, name) for k in kernels]
        return sum(v for v in values if v is not None) if any(v is not None for v in values) else None

    flops = sum((total(name) or 0.0) * factor for name, factor in NCU_FLOPS.items())
    dram = (total("dram__bytes_read.sum") or 0.0) + (total("dram__bytes_write.sum") or 0.0)
    registers = [value(k, "launch__registers_per_thread") for k in kernels]
    spills = (total("smsp__sass_inst_executed_op_local_ld.sum") or 0.0) + (
        total("smsp__sass_inst_executed_op_local_st.sum") or 0.0
    )
    names = sorted({k.get("Kernel Name", "?") for k in kernels})
    return {
        "kernels": len(kernels),
        "distinct_kernels": len(names),
        "kernel_names": names[:50],
        "gpu_seconds": total(NCU_DURATION),
        "H1_achieved_occupancy_pct": weighted("sm__warps_active.avg.pct_of_peak_sustained_active"),
        "H1_lane_utilization": weighted("smsp__thread_inst_executed_per_inst_executed.ratio", 32.0),
        "H1_max_registers_per_thread": max([r for r in registers if r is not None] or [0]) or None,
        "H1_local_spill_instructions": spills,
        "H2_flops": flops,
        "H2_sm_throughput_pct": weighted("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
        "H3_H4_dram_bytes": dram,
        "arithmetic_intensity_flops_per_byte": flops / dram if dram else None,
    }


def summarize_nsys(path, steps):
    """``nsys stats --report cuda_gpu_kern_sum --format csv`` -> launches and GPU time per profiled step (H5)."""
    with open(path, newline="") as handle:
        rows = [row for row in csv.DictReader(handle)]
    if not rows or "Instances" not in rows[0]:
        raise ValueError("{}: not an nsys cuda_gpu_kern_sum CSV".format(path))
    instances = sum(number(row["Instances"]) or 0.0 for row in rows)
    total_ns = sum(number(row.get("Total Time (ns)", "")) or 0.0 for row in rows)
    return {
        "distinct_kernels": len(rows),
        "launches_per_step": instances / steps,
        "gpu_kernel_seconds_per_step": total_ns * 1e-9 / steps,
        "mean_kernel_seconds": total_ns * 1e-9 / instances if instances else None,
    }


def parse_reports(items):
    reports = {}
    for item in items:
        label, sep, path = item.partition("=")
        if not sep or not label or not path:
            raise ValueError("--report wants LABEL=PATH, got {!r}".format(item))
        reports[label] = Path(path)
    return reports


def junit_counts(path, gpu_tests=None):
    """Suite totals and, for the test cases whose ``classname``/``file`` matches ``gpu_tests``, the executed count."""
    root = ElementTree.parse(str(path)).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    for suite in suites:
        for key in counts:
            counts[key] += int(suite.get(key, 0))
    counts["executed"] = counts["tests"] - counts["skipped"]
    pattern = re.compile(gpu_tests) if gpu_tests else None
    selected = executed = 0
    for case in root.iter("testcase"):
        where = " ".join(value for value in (case.get("classname"), case.get("file")) if value)
        if pattern is not None and pattern.search(where):
            selected += 1
            executed += case.find("skipped") is None  # xfail is reported as skipped: not counted
    counts.update(gpu_tests=gpu_tests, gpu_tests_collected=selected, gpu_tests_executed=executed)
    return counts


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(str(path))  # summaries never overwrite earlier evidence
    path.write_text(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    matrix = commands.add_parser("matrix", help="Luna-bar and Dual-bar comparison tables and gate verdicts")
    matrix.add_argument("--results", type=Path, nargs="+", required=True, help="matrix run directories (searched)")
    matrix.add_argument("--json", type=Path, required=True)
    matrix.add_argument("--markdown", type=Path)
    ncu = commands.add_parser("ncu", help="summarize ncu raw CSV exports (H1-H4)")
    ncu.add_argument("--report", action="append", required=True, metavar="LABEL=CSV")
    ncu.add_argument("--json", type=Path, required=True)
    nsys = commands.add_parser("nsys", help="summarize nsys cuda_gpu_kern_sum CSV exports (H5)")
    nsys.add_argument("--report", action="append", required=True, metavar="LABEL=CSV")
    nsys.add_argument("--steps", type=int, required=True, help="profiled steps in the capture range")
    nsys.add_argument("--json", type=Path, required=True)
    junit = commands.add_parser("junit", help="fail a GPU lane whose GPU tests did not execute")
    junit.add_argument("--junit", type=Path, required=True)
    junit.add_argument(
        "--require-executed", type=int, default=1, help="executed GPU tests required (CPU interpreter tests never count)"
    )
    junit.add_argument(
        "--gpu-tests", default=GPU_TESTS, help="regex over a test case's classname/file selecting the GPU tests"
    )
    args = parser.parse_args(argv)
    if args.command == "matrix":
        collected = collect_matrix(args.results)
        write_text(args.json, json.dumps(collected, indent=2, sort_keys=True, allow_nan=False) + "\n")
        if args.markdown:
            write_text(args.markdown, markdown(collected))
        for gpu_type, gpu in sorted(collected["summary"].items()):
            gates = [("LUNA_BAR", name, entry, entry["luna_bar_gate"]) for name, entry in sorted(gpu["subjects"].items())]
            gates += [
                ("P2_OPERATOR_GATE", name, entry, entry["operator_gate"])
                for name, entry in sorted(gpu["operator_gates"].items())
            ]
            for kind, name, entry, status in gates:
                print(
                    "{} gpu={} comparison={!r} gate={} primary_passing={}/{} excluded={}".format(
                        kind,
                        gpu_type,
                        name,
                        status,
                        entry["primary_cells_passing"],
                        entry["primary_set_size"],
                        entry["primary_cells_excluded"],
                    )
                )
            print(
                "CELLS gpu={} tier={} total={} verdicts={}".format(
                    gpu_type, gpu["tier"], gpu["cells"], json.dumps(gpu["verdicts"], sort_keys=True)
                )
            )
            print("NUMERICAL_FAILURES gpu={} count={}".format(gpu_type, len(gpu["numerical_failures"])))
            print("INFEASIBLE gpu={} count={}".format(gpu_type, len(gpu["infeasible"])))
            if gpu.get("dual_bar_verdicts"):
                print("DUAL_BAR gpu={} verdicts={}".format(gpu_type, json.dumps(gpu["dual_bar_verdicts"], sort_keys=True)))
        return 0
    if args.command in ("ncu", "nsys"):
        reports = parse_reports(args.report)
        if args.command == "ncu":
            summary = {label: summarize_ncu(path) for label, path in reports.items()}
        else:
            summary = {label: summarize_nsys(path, args.steps) for label, path in reports.items()}
        write_text(args.json, json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
        print(json.dumps(summary, sort_keys=True))
        return 0
    counts = junit_counts(args.junit, args.gpu_tests)
    print("JUNIT {} {}".format(args.junit, json.dumps(counts, sort_keys=True)))
    if counts["failures"] or counts["errors"]:
        return 1
    if counts["gpu_tests_executed"] < args.require_executed:
        print(
            "ERROR: {} GPU test(s) matching {!r} executed ({} test(s) in total); the GPU lane requires {}".format(
                counts["gpu_tests_executed"], args.gpu_tests, counts["executed"], args.require_executed
            )
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
