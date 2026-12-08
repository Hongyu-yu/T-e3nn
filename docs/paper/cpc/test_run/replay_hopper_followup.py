#!/usr/bin/env python3
"""Portable executable replay harness for the Hopper (sm_90) follow-up study.

Implements both protocols archived in ``docs/paper/cpc/data/hopper_opt_6005c32_eval.json``
and ``docs/paper/cpc/data/hopper_opt_6005c32_ab.json`` without any site-specific paths:

1. ``--mode gates``: runs all 7 verification gates on a selected checkout (``--cand-ref``
   detached git worktree such as pre-rename snapshot ``526d43c4``, ``--cand-root``, or ``--repo-root``):
   - Gate 1: 6-file CUDA pytest suite (``tests/kernels/*``; strips ``PYTEST_ADDOPTS``,
     passes ``-o addopts=`` and ``--junitxml``, and requires ``returncode == 0``,
     ``failed == 0``, ``errors == 0``, ``deselected == 0``, ``passed >= 277``, and all
     34 added Hopper regression tests in ``tests/kernels/triton_arch_test.py`` passed)
   - Gate 2: 12-cell H100 ``omat-768`` timing / determinism / peak-VRAM suite (enforces
     the AC-2 +5% VRAM ceiling ``<= 1.05x`` archived baseline, non-empty matching
     ``gpu_uuid``, ``resolved_backend == "triton"``, and H100 hardware unless
     ``--allow-non-hopper``)
   - Gate 3: 6-cell live cubin / PTX / SASS audit
   - Gate 4: 7-cell fork--join vs. serial 0-byte determinism parity (``o2`` and ``o3``)
   - Gate 5: 6-cell strict IEEE ``o2`` accuracy vs. FP64 ``te3nn_codegen`` on ``acc-32``
   - Gate 6: 27 partial-seed / output-mask ``o1``/``o2`` checks on ``acc-32`` (C2, C6, C8)
   - Gate 7: 2 independent FP64 ``te3nn_codegen`` ``o3`` accuracy checks on ``acc-32``
     (``C6:float32`` and ``C4:float64``, all 7 third-order outputs)

2. ``--mode ab``: runs 3 interleaved same-node A/B pairs across two git refs (default
   public-branch pre-rename refs ``--base-ref ee9f3052 --cand-ref 526d43c4``, whose ``e3nn/`` and
   ``e3nn/kernels/`` + ``tests/`` trees match campaign commits ``7e12670`` and ``6005c32``
   byte-for-byte, with zero algorithmic/numerical kernel diffs relative to the ``te3nn==1.0.0``
   namespace release; or explicit ``--base-root`` / ``--cand-root`` directories), enforces a
   non-empty identical ``gpu_uuid``, ``resolved_backend == "triton"``, and H100 identity on
   every single cell across all ``2 * pairs * 12`` receipts, and computes the exact paired
   12-cell geometric-mean speedup and VRAM deltas.

Use ``--dry-run`` to print every concrete resolved command vector with its required
environment variables and working directory without launching GPU workers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

DEFAULT_REPO = Path(__file__).resolve().parents[4]
MARKER = "__WAVE4C_BENCH_JSON__"

# Archived baseline peak-allocation VRAM references from hopper_opt_6005c32_eval.json (AC-2 +5% ceiling)
DEFAULT_BASELINE_VRAM_GM_MIB = 2719.7295
DEFAULT_BASELINE_VRAM_MAX_MIB = 13063.17
DEFAULT_VRAM_CEILING_FACTOR = 1.05
DEFAULT_MIN_PYTEST_PASSED = 277

# Exact 34 unique Hopper (sm_90) regression testcases added in 6005c32 / 526d43c4 (preserved in v1.0.0) in
# tests/kernels/triton_arch_test.py (17 direct parameterizations x 2 float_tolerance
# autouse precisions float32/float64 from tests/conftest.py).
REQUIRED_HOPPER_TESTCASE_NAMES: frozenset[str] = frozenset({
    "test_hopper_a3_split_packs_and_large_grid_fallback[float32-False-2-dtype0-5-1]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float32-False-4-dtype1-7-4]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float32-False-6-dtype2-10-2]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float32-False-8-dtype3-20-3]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float32-False-2-dtype4-9-2]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float32-False-4-dtype5-13-4]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float32-True-2-dtype0-5-1]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float32-True-4-dtype1-7-4]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float32-True-6-dtype2-10-2]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float32-True-8-dtype3-20-3]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float32-True-2-dtype4-9-2]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float32-True-4-dtype5-13-4]",
    "test_hopper_a3_split_scope_boundaries_and_single_pack_fallback[float32]",
    "test_hopper_bind_o2_lpt_schedule_partial_masks[float32-hgo_only]",
    "test_hopper_bind_o2_lpt_schedule_partial_masks[float32-bcd2_only]",
    "test_hopper_bind_o2_lpt_schedule_partial_masks[float32-full]",
    "test_hopper_split_ma_resolution_bind_and_tune_stats[float32]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float64-False-2-dtype0-5-1]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float64-False-4-dtype1-7-4]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float64-False-6-dtype2-10-2]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float64-False-8-dtype3-20-3]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float64-False-2-dtype4-9-2]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float64-False-4-dtype5-13-4]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float64-True-2-dtype0-5-1]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float64-True-4-dtype1-7-4]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float64-True-6-dtype2-10-2]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float64-True-8-dtype3-20-3]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float64-True-2-dtype4-9-2]",
    "test_hopper_a3_split_packs_and_large_grid_fallback[float64-True-4-dtype5-13-4]",
    "test_hopper_a3_split_scope_boundaries_and_single_pack_fallback[float64]",
    "test_hopper_bind_o2_lpt_schedule_partial_masks[float64-hgo_only]",
    "test_hopper_bind_o2_lpt_schedule_partial_masks[float64-bcd2_only]",
    "test_hopper_bind_o2_lpt_schedule_partial_masks[float64-full]",
    "test_hopper_split_ma_resolution_bind_and_tune_stats[float64]",
})

PYTEST_FILES = (
    "tests/kernels/tp_triton_gpu_test.py",
    "tests/kernels/tp_triton_test.py",
    "tests/kernels/tp_uvu_fused_test.py",
    "tests/kernels/triton_arch_test.py",
    "tests/kernels/triton_wave4_bcd_test.py",
    "tests/kernels/triton_wave4_o3_test.py",
)

SUITE_CELLS = (
    ("C2", "omat-768", "float32", 1),
    ("C2", "omat-768", "float32", 2),
    ("C2", "omat-768", "float32", 3),
    ("C2", "omat-768", "float64", 2),
    ("C4", "omat-768", "float32", 2),
    ("C4", "omat-768", "float32", 3),
    ("C4", "omat-768", "float64", 3),
    ("C6", "omat-768", "float32", 0),
    ("C6", "omat-768", "float32", 2),
    ("C6", "omat-768", "float32", 3),
    ("C8", "omat-768", "float32", 0),
    ("C8", "omat-768", "float32", 2),
)

CUBIN_AUDIT_CELLS = (
    ("C2", "omat-768", "float32", 3),
    ("C2", "omat-768", "float64", 3),
    ("C4", "omat-768", "float32", 3),
    ("C4", "omat-768", "float64", 3),
    ("C6", "omat-768", "float32", 3),
    ("C8", "omat-768", "float32", 2),
)

PARITY_CELLS = (
    ("C2", "omat-768", "float32", 2),
    ("C6", "omat-768", "float32", 2),
    ("C8", "omat-768", "float32", 2),
    ("C2", "omat-768", "float32", 3),
    ("C4", "omat-768", "float32", 3),
    ("C4", "omat-768", "float64", 3),
    ("C6", "omat-768", "float32", 3),
)

ACCURACY_O2_CELLS = (
    ("C2", "float32"),
    ("C2", "float64"),
    ("C4", "float32"),
    ("C4", "float64"),
    ("C6", "float32"),
    ("C8", "float32"),
)

O3_ACCURACY_SPECS = (
    ("C6", "float32"),
    ("C4", "float64"),
)

PARTIAL_MASK_CASES = ("C2", "C6", "C8")
O1_MASKS = (
    ("dx_only", (True, False, False)),
    ("dy_only", (False, True, False)),
    ("dw_only", (False, False, True)),
    ("dx_dw", (True, False, True)),
)
O2_MASKS = (
    ("rx_only__dg_dy_dw", (True, False, False), (True, False, True, True)),
    ("ry_only__dg_dx_dw", (False, True, False), (True, True, False, True)),
    ("rw_only__dg_dx_dy", (False, False, True), (True, True, True, False)),
    ("rx_rw__dg_only", (True, False, True), (True, False, False, False)),
    ("ry_rw__dg_dx_dy_dw", (False, True, True), (True, True, True, True)),
)
O3_NAMES = ("dg_3", "dx_3", "dy_3", "dw_3", "drx_3", "dry_3", "drw_3")


def geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def clean_env(repo_root: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith("TE3NN_") and k != "PYTEST_ADDOPTS"
    }
    env["NVIDIA_TF32_OVERRIDE"] = "0"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["PYTHONPATH"] = str(repo_root)
    if extra:
        env.update(extra)
    return env


def compute_tree_digest(repo_root: Path) -> str:
    h = hashlib.sha256()
    e3nn_dir = repo_root / "e3nn"
    for p in sorted(e3nn_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(p.relative_to(repo_root).as_posix().encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def parse_marker(stdout: str) -> dict:
    for line in reversed(stdout.splitlines()):
        if line.startswith(MARKER):
            return json.loads(line[len(MARKER) :])
    raise RuntimeError(f"Missing {MARKER} marker in worker output:\n{stdout[-1500:]}")


def extract_median(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        for key in ("median_ms", "median", "mean", "p50", "value"):
            if key in value and isinstance(value[key], (int, float)):
                return float(value[key])
    raise ValueError(f"Cannot extract median from {value!r}")


def parse_pytest_summary(output: str) -> dict[str, int]:
    """Parse pytest summary counts from stdout/stderr (fail-closed to zeros if absent)."""
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "deselected": 0}
    summary_line = ""
    for line in reversed(output.splitlines()):
        if re.search(r"\b(?:passed|failed|skipped|deselected|errors?)\b", line) and re.search(r"\bin\s+[0-9.]+s\b", line):
            summary_line = line
            break
    if not summary_line:
        for line in reversed(output.splitlines()):
            if re.search(r"\b\d+\s+(?:passed|failed|skipped|deselected|errors?)\b", line):
                summary_line = line
                break
    for key, pat in (
        ("passed", r"(\d+)\s+passed\b"),
        ("failed", r"(\d+)\s+failed\b"),
        ("errors", r"(\d+)\s+errors?\b"),
        ("skipped", r"(\d+)\s+skipped\b"),
        ("deselected", r"(\d+)\s+deselected\b"),
    ):
        m = re.search(pat, summary_line)
        if m:
            counts[key] = int(m.group(1))
    return counts


def parse_junit_report(junit_xml: Path | str | None) -> dict:
    """Parse pytest JUnit XML, enforcing unique (classname, name) IDs and exact 34-case Hopper coverage."""
    if junit_xml is None:
        return {"present": False, "error": "missing junit_xml"}
    try:
        if isinstance(junit_xml, Path):
            if not junit_xml.is_file():
                return {"present": False, "error": f"junit_xml not found: {junit_xml}"}
            root = ET.parse(junit_xml).getroot()
        else:
            root = ET.fromstring(junit_xml)
    except Exception as exc:
        return {"present": False, "error": f"failed to parse junit_xml: {exc}"}

    xml_passed = 0
    xml_failed = 0
    xml_errors = 0
    xml_skipped = 0
    seen_ids: set[tuple[str, str]] = set()
    duplicate_testcases: list[str] = []
    empty_id_count = 0
    passed_hopper_names: set[str] = set()

    for tc in root.findall(".//testcase"):
        cls = (tc.attrib.get("classname") or "").strip()
        name = (tc.attrib.get("name") or "").strip()
        if not cls or not name:
            empty_id_count += 1
        else:
            tc_id = (cls, name)
            if tc_id in seen_ids:
                duplicate_testcases.append(f"{cls}::{name}")
            else:
                seen_ids.add(tc_id)

        has_fail = tc.find("failure") is not None
        has_err = tc.find("error") is not None
        has_skip = tc.find("skipped") is not None
        if has_fail:
            xml_failed += 1
        elif has_err:
            xml_errors += 1
        elif has_skip:
            xml_skipped += 1
        else:
            xml_passed += 1
            if cls == "tests.kernels.triton_arch_test" or cls.endswith(".triton_arch_test"):
                if name in REQUIRED_HOPPER_TESTCASE_NAMES:
                    passed_hopper_names.add(name)

    missing_hopper = sorted(REQUIRED_HOPPER_TESTCASE_NAMES - passed_hopper_names)
    unique_identities_ok = (len(duplicate_testcases) == 0) and (empty_id_count == 0)
    return {
        "present": True,
        "xml_passed": xml_passed,
        "xml_failed": xml_failed,
        "xml_errors": xml_errors,
        "xml_skipped": xml_skipped,
        "unique_testcase_count": len(seen_ids),
        "duplicate_testcase_count": len(duplicate_testcases),
        "duplicate_testcases": duplicate_testcases[:10],
        "empty_id_count": empty_id_count,
        "unique_identities_ok": unique_identities_ok,
        "hopper_total_passed": len(passed_hopper_names),
        "hopper_required_total": len(REQUIRED_HOPPER_TESTCASE_NAMES),
        "hopper_coverage_ok": len(missing_hopper) == 0,
        "missing_hopper_cases": missing_hopper,
    }


def evaluate_pytest_gate(
    returncode: int,
    output: str,
    min_passed: int = DEFAULT_MIN_PYTEST_PASSED,
    junit_xml: Path | str | None = None,
) -> dict:
    """Validate Gate 1 pytest: 0 failures/errors/deselected, passed >= min_passed, unique JUnit IDs, and all 34 exact Hopper cases."""
    counts = parse_pytest_summary(output)
    required_passed = max(1, int(min_passed))
    junit = parse_junit_report(junit_xml)
    junit_ok = bool(
        junit.get("present") is True
        and junit.get("unique_identities_ok") is True
        and junit.get("xml_failed") == 0
        and junit.get("xml_errors") == 0
        and junit.get("xml_passed") == counts["passed"]
        and junit.get("hopper_coverage_ok") is True
    )
    ok = (
        returncode == 0
        and counts["failed"] == 0
        and counts["errors"] == 0
        and counts["deselected"] == 0
        and counts["passed"] >= required_passed
        and junit_ok
    )
    return {
        "returncode": returncode,
        "min_passed_required": required_passed,
        **counts,
        "junit": junit,
        "junit_ok": junit_ok,
        "pass": bool(ok),
    }


def _nonempty_str(value) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def validate_arm_cells(
    cells: dict[str, dict],
    *,
    expected_count: int = len(SUITE_CELLS),
    baseline_vram_gm: float | None = DEFAULT_BASELINE_VRAM_GM_MIB,
    baseline_vram_max: float | None = DEFAULT_BASELINE_VRAM_MAX_MIB,
    vram_ceiling_factor: float = DEFAULT_VRAM_CEILING_FACTOR,
    allow_non_hopper: bool = False,
) -> dict:
    """Strictly validate all cells of a 12-cell arm (status, determinism, UUID, Triton, H100, VRAM ceiling)."""
    stage_vals: list[float] = []
    mem_vals: list[float] = []
    uuids_present: list[str] = []
    gpu_names: set[str] = set()
    backends_seen: set[str] = set()

    all_status_ok = len(cells) == expected_count
    all_native_triton = len(cells) == expected_count
    all_hopper_h100 = len(cells) == expected_count

    for rec in cells.values():
        stage_ms = rec.get("stage_ms")
        peak_mib = rec.get("peak_alloc_mib")
        finite_ok = (
            isinstance(stage_ms, (int, float)) and math.isfinite(stage_ms) and stage_ms > 0
            and isinstance(peak_mib, (int, float)) and math.isfinite(peak_mib) and peak_mib > 0
        )
        if finite_ok:
            stage_vals.append(float(stage_ms))
            mem_vals.append(float(peak_mib))
        cell_status_ok = (
            finite_ok
            and rec.get("status") == "OK"
            and rec.get("determinism_status") == "PASS"
            and rec.get("accuracy_status") in ("PASS", "HOLD_REFERENCE_UNAVAILABLE")
        )
        all_status_ok = all_status_ok and cell_status_ok

        uid = _nonempty_str(rec.get("gpu_uuid"))
        if uid is not None:
            uuids_present.append(uid)

        gname = _nonempty_str(rec.get("gpu_name"))
        if gname is not None:
            gpu_names.add(gname)
        is_h100 = (gname is not None) and ("H100" in gname.upper())
        all_hopper_h100 = all_hopper_h100 and (allow_non_hopper or is_h100)

        rb = _nonempty_str(rec.get("resolved_backend"))
        if rb is not None:
            backends_seen.add(rb)
        all_native_triton = all_native_triton and (rb == "triton")

    same_gpu_all_cells = (
        len(cells) == expected_count
        and len(uuids_present) == expected_count
        and len(set(uuids_present)) == 1
    )
    gm_stage = geomean(stage_vals) if len(stage_vals) == expected_count else None
    sum_stage = sum(stage_vals) if len(stage_vals) == expected_count else None
    gm_vram = geomean(mem_vals) if len(mem_vals) == expected_count else None
    max_vram = max(mem_vals) if len(mem_vals) == expected_count else None

    if baseline_vram_gm is not None and baseline_vram_max is not None:
        vram_ceiling_ok = bool(
            gm_vram is not None
            and max_vram is not None
            and gm_vram <= baseline_vram_gm * vram_ceiling_factor
            and max_vram <= baseline_vram_max * vram_ceiling_factor
        )
    else:
        vram_ceiling_ok = bool(gm_vram is not None and max_vram is not None)

    identity_ok = bool(same_gpu_all_cells and all_native_triton and all_hopper_h100)
    bench_ok = bool(all_status_ok and identity_ok and vram_ceiling_ok)
    return {
        "gpu_uuids": sorted(set(uuids_present)),
        "gpu_names": sorted(gpu_names),
        "resolved_backends": sorted(backends_seen),
        "cells_with_uuid": len(uuids_present),
        "expected_cells": expected_count,
        "same_gpu_all_cells": same_gpu_all_cells,
        "all_native_triton": all_native_triton,
        "all_hopper_h100": all_hopper_h100,
        "identity_ok": identity_ok,
        "vram_ceiling_ok": vram_ceiling_ok,
        "geomean_stage_ms": gm_stage,
        "sum_stage_ms": sum_stage,
        "geomean_peak_alloc_mib": gm_vram,
        "max_peak_alloc_mib": max_vram,
        "bench_ok": bench_ok,
    }


def validate_ab_pairs(
    pair_arms: list[tuple[dict, dict]],
    *,
    base_digest: str,
    cand_digest: str,
    expected_cells_per_arm: int = len(SUITE_CELLS),
    allow_non_hopper: bool = False,
) -> dict:
    """Validate all 2 * pairs * 12 cell receipts across interleaved A/B pairs."""
    expected_total_cells = 2 * len(pair_arms) * expected_cells_per_arm
    all_uuids_present: list[str] = []
    all_gpu_names: set[str] = set()
    all_backends: set[str] = set()
    all_native_triton = bool(pair_arms)
    all_hopper_h100 = bool(pair_arms)

    pair_rows = []
    cell_keys = [f"{c}|{g}|{d}|o{o}" for c, g, d, o in SUITE_CELLS]
    cell_ratios: dict[str, list[float]] = {k: [] for k in cell_keys}
    cell_base_ms: dict[str, list[float]] = {k: [] for k in cell_keys}
    cell_cand_ms: dict[str, list[float]] = {k: [] for k in cell_keys}
    cell_base_vram: dict[str, list[float]] = {k: [] for k in cell_keys}
    cell_cand_vram: dict[str, list[float]] = {k: [] for k in cell_keys}

    for rep, (b, c) in enumerate(pair_arms, 1):
        b_val = validate_arm_cells(
            b.get("cells") or {},
            expected_count=expected_cells_per_arm,
            baseline_vram_gm=None,
            baseline_vram_max=None,
            allow_non_hopper=allow_non_hopper,
        )
        c_val = validate_arm_cells(
            c.get("cells") or {},
            expected_count=expected_cells_per_arm,
            baseline_vram_gm=None,
            baseline_vram_max=None,
            allow_non_hopper=allow_non_hopper,
        )
        for arm in (b, c):
            for rec in (arm.get("cells") or {}).values():
                uid = _nonempty_str(rec.get("gpu_uuid"))
                if uid is not None:
                    all_uuids_present.append(uid)
                gname = _nonempty_str(rec.get("gpu_name"))
                if gname is not None:
                    all_gpu_names.add(gname)
                rb = _nonempty_str(rec.get("resolved_backend"))
                if rb is not None:
                    all_backends.add(rb)
        all_native_triton = all_native_triton and b_val["all_native_triton"] and c_val["all_native_triton"]
        all_hopper_h100 = all_hopper_h100 and b_val["all_hopper_h100"] and c_val["all_hopper_h100"]

        same_pair_gpu = (
            b_val["same_gpu_all_cells"]
            and c_val["same_gpu_all_cells"]
            and b_val["gpu_uuids"] == c_val["gpu_uuids"]
        )
        valid = bool(
            b_val["bench_ok"]
            and c_val["bench_ok"]
            and same_pair_gpu
            and b.get("tree_digest") == base_digest
            and c.get("tree_digest") == cand_digest
            and b_val["geomean_stage_ms"]
            and c_val["geomean_stage_ms"]
        )
        sp = (b_val["geomean_stage_ms"] / c_val["geomean_stage_ms"]) if valid else 0.0
        vram_gm_d = (
            ((c_val["geomean_peak_alloc_mib"] / b_val["geomean_peak_alloc_mib"]) - 1.0) * 100.0
            if valid else None
        )
        vram_max_d = (
            ((c_val["max_peak_alloc_mib"] / b_val["max_peak_alloc_mib"]) - 1.0) * 100.0
            if valid else None
        )
        if valid:
            for k in cell_keys:
                bm = b["cells"][k]["stage_ms"]
                cm = c["cells"][k]["stage_ms"]
                cell_base_ms[k].append(bm)
                cell_cand_ms[k].append(cm)
                cell_ratios[k].append(bm / cm)
                cell_base_vram[k].append(b["cells"][k]["peak_alloc_mib"])
                cell_cand_vram[k].append(c["cells"][k]["peak_alloc_mib"])
        pair_rows.append({
            "rep": rep,
            "base_ms": b_val["geomean_stage_ms"],
            "cand_ms": c_val["geomean_stage_ms"],
            "speedup_raw": sp,
            "base_vram_gm": b_val["geomean_peak_alloc_mib"],
            "cand_vram_gm": c_val["geomean_peak_alloc_mib"],
            "vram_gm_delta_pct": vram_gm_d,
            "base_vram_max": b_val["max_peak_alloc_mib"],
            "cand_vram_max": c_val["max_peak_alloc_mib"],
            "vram_max_delta_pct": vram_max_d,
            "same_pair_gpu": same_pair_gpu,
            "valid": valid,
        })

    same_gpu_all_arms = (
        expected_total_cells > 0
        and len(all_uuids_present) == expected_total_cells
        and len(set(all_uuids_present)) == 1
    )
    all_arms_valid = bool(
        same_gpu_all_arms
        and all_native_triton
        and all_hopper_h100
        and bool(pair_rows)
        and all(p["valid"] for p in pair_rows)
    )
    valid_pairs = [p for p in pair_rows if p["valid"]]
    med_sp = statistics.median(p["speedup_raw"] for p in valid_pairs) if valid_pairs else 0.0
    med_vram_gm_delta = (
        statistics.median(p["vram_gm_delta_pct"] for p in valid_pairs) if valid_pairs else None
    )
    med_vram_max_delta = (
        statistics.median(p["vram_max_delta_pct"] for p in valid_pairs) if valid_pairs else None
    )
    per_cell = {}
    if all_arms_valid:
        for k in cell_keys:
            bv = statistics.median(cell_base_vram[k])
            cv = statistics.median(cell_cand_vram[k])
            per_cell[k] = {
                "base_median_ms": statistics.median(cell_base_ms[k]),
                "cand_median_ms": statistics.median(cell_cand_ms[k]),
                "paired_median_speedup": statistics.median(cell_ratios[k]),
                "base_median_vram_mib": bv,
                "cand_median_vram_mib": cv,
                "vram_delta_pct": ((cv / bv) - 1.0) * 100.0,
            }
    return {
        "gpu_uuids_seen": sorted(set(all_uuids_present)),
        "gpu_names_seen": sorted(all_gpu_names),
        "resolved_backends_seen": sorted(all_backends),
        "cells_with_uuid": len(all_uuids_present),
        "expected_total_cells": expected_total_cells,
        "same_gpu_all_arms": same_gpu_all_arms,
        "all_native_triton": all_native_triton,
        "all_hopper_h100": all_hopper_h100,
        "all_arms_valid": all_arms_valid,
        "pairs": pair_rows,
        "median_speedup_raw": med_sp,
        "median_latency_delta_pct": ((1.0 / med_sp - 1.0) * 100.0) if med_sp > 0 else None,
        "median_vram_gm_delta_pct": med_vram_gm_delta,
        "median_vram_max_delta_pct": med_vram_max_delta,
        "per_cell": per_cell,
    }


def run_bench_worker(
    python_exe: str,
    repo_root: Path,
    worker_args: list[str],
    extra_env: dict[str, str] | None = None,
    timeout: int = 900,
) -> dict:
    bench_script = repo_root / "benchmarks" / "h100_suite" / "run_w4c_bench.py"
    cmd = [python_exe, str(bench_script), *worker_args]
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=clean_env(repo_root, extra_env),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    return parse_marker(proc.stdout)


def _check_tensors(got_list, ref_list, rtol: float, atol: float):
    import torch

    got_seq, ref_seq = list(got_list), list(ref_list)
    if not got_seq or len(got_seq) != len(ref_seq):
        raise ValueError(f"Tensor count mismatch: got={len(got_seq)} ref={len(ref_seq)}")
    max_abs = 0.0
    failed = 0
    nonfinite = 0
    for idx, (g, r) in enumerate(zip(got_seq, ref_seq)):
        if tuple(g.shape) != tuple(r.shape):
            raise ValueError(f"Slot {idx} shape mismatch: got={tuple(g.shape)} ref={tuple(r.shape)}")
        g64, r64 = g.detach().cpu().double(), r.detach().cpu().double()
        nf = int((~torch.isfinite(g64) | ~torch.isfinite(r64)).sum().item())
        nonfinite += nf
        if nf > 0:
            failed += nf
            max_abs = float("inf")
            continue
        diff = (g64 - r64).abs()
        tol = atol + rtol * r64.abs()
        if diff.numel():
            max_abs = max(max_abs, float(diff.max().item()))
        failed += int((diff > tol).sum().item())
    return (None if not math.isfinite(max_abs) else max_abs), failed, nonfinite


def worker_partial_masks(repo_root: Path, graph_cache_dir: str, out_json: Path) -> None:
    """Gate 6: 27 partial-seed / output-mask checks (C2, C6, C8 on acc-32, o1 & o2)."""
    import torch

    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "benchmarks" / "h100_suite"))
    import run_w4c_bench as bench
    from e3nn import o3
    from e3nn.kernels import Graph
    from e3nn.kernels.ir import lower_tensor_product
    from e3nn.kernels.backends.triton import launch

    bench.assert_clean_env(allow_serial_override=False)
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    cc = f"{props.major}.{props.minor}"
    tile_class = str(launch._arch.device_tile_class(device))
    assert cc == "9.0" and tile_class == "sm_90", f"Expected sm_90, got {props.name} cc={cc} ({tile_class})"

    rtol, atol = 1.3e-6, 1e-5
    gdata = bench.build_or_load_graph("acc-32", graph_cache_dir)
    num_nodes = gdata["num_nodes"]
    src, dst = gdata["src"].to(device=device), gdata["dst"].to(device=device)
    num_edges = int(src.shape[0])
    graph = Graph(src, dst, num_nodes)
    graph_tuple = (src, dst, graph.dst_perm, graph.dst_rowptr, graph.src_perm, graph.src_rowptr)

    records = []
    all_pass = True
    for case in PARTIAL_MASK_CASES:
        in1, in2, out, instructions = bench.build_case_spec(case)
        tp = o3.TensorProduct(
            in1, in2, out, instructions, shared_weights=False, internal_weights=False, _optimize_einsums=False
        )
        plan = launch.Plan(lower_tensor_product(tp))

        bench.configure_runtime("float64")
        apply_ref, _, ref_meta = bench.build_runner(
            "te3nn_codegen", in1, in2, out, instructions, src, dst, num_nodes, torch.float64, device
        )
        ref_inp = bench.make_inputs(
            num_nodes, num_edges, in1.dim, in2.dim, out.dim, ref_meta["weight_numel"],
            torch.float64, device, order=2, fp64_source=True,
        )

        bench.configure_runtime("float32")
        apply_tri, conv_tri, meta = bench.build_runner(
            "te3nn_auto", in1, in2, out, instructions, src, dst, num_nodes, torch.float32, device
        )
        tri_inp = bench.make_inputs(
            num_nodes, num_edges, in1.dim, in2.dim, out.dim, meta["weight_numel"],
            torch.float32, device, order=2, fp64_source=True,
        )
        variant = launch._variant(plan, None, device)

        def run_o1_mask(apply_fn, inp_d, mask):
            x = inp_d["x"].detach().clone().requires_grad_(mask[0])
            y = inp_d["y"].detach().clone().requires_grad_(mask[1])
            w = inp_d["w"].detach().clone().requires_grad_(mask[2])
            out_t = apply_fn(x, y, w)
            targets = [t for t, m in zip((x, y, w), mask) if m]
            return torch.autograd.grad(out_t, targets, grad_outputs=inp_d["g"], create_graph=False)

        for label, mask in O1_MASKS:
            ref = run_o1_mask(apply_ref, ref_inp, mask)
            got = run_o1_mask(apply_tri, tri_inp, mask)
            assert getattr(conv_tri, "last_impl", None) == "triton"
            max_abs, failed, nonfinite = _check_tensors(got, ref, rtol, atol)
            ok = (failed == 0) and (nonfinite == 0)
            all_pass = all_pass and ok
            records.append({
                "case": case, "order": 1, "label": label, "needs": list(mask),
                "max_abs": max_abs, "failed": failed, "nonfinite": nonfinite, "pass": ok,
            })

        def run_o2_ref(inp_d, seeds, needs):
            x = inp_d["x"].detach().clone().requires_grad_(True)
            y = inp_d["y"].detach().clone().requires_grad_(True)
            w = inp_d["w"].detach().clone().requires_grad_(True)
            g = inp_d["g"].detach().clone().requires_grad_(True)
            out_t = apply_ref(x, y, w)
            dx, dy, dw = torch.autograd.grad(out_t, (x, y, w), grad_outputs=g, create_graph=True)
            loss = None
            for grad_t, seed_name, active in zip((dx, dy, dw), ("rx", "ry", "rw"), seeds):
                if active:
                    term = (grad_t * inp_d[seed_name]).sum()
                    loss = term if loss is None else (loss + term)
            req = [t for t, need in zip((g, x, y, w), needs) if need]
            return torch.autograd.grad(loss, req, create_graph=False, allow_unused=False)

        for label, seeds, needs in O2_MASKS:
            ref = run_o2_ref(ref_inp, seeds, needs)
            o2_inputs = (
                tri_inp["g"], tri_inp["x"], tri_inp["y"], tri_inp["w"],
                tri_inp["rx"] if seeds[0] else None,
                tri_inp["ry"] if seeds[1] else None,
                tri_inp["rw"] if seeds[2] else None,
            )
            if needs[0]:
                assert plan.resolve_a3(torch.float32, variant, seeds, device, True, False) is not None
            o2_out = launch.run_o2(o2_inputs, graph_tuple, (num_nodes, num_edges, variant), needs, plan=plan, interpret=False)
            assert isinstance(o2_out, (tuple, list)) and len(o2_out) == 4
            for out_t, need in zip(o2_out, needs):
                assert (out_t is not None) == bool(need)
            got = [t for t, need in zip(o2_out, needs) if need]
            max_abs, failed, nonfinite = _check_tensors(got, ref, rtol, atol)
            ok = (failed == 0) and (nonfinite == 0)
            all_pass = all_pass and ok
            records.append({
                "case": case, "order": 2, "label": label, "seeds": list(seeds), "needs": list(needs),
                "max_abs": max_abs, "failed": failed, "nonfinite": nonfinite, "pass": ok,
            })

    payload = {
        "gpu_name": str(props.name),
        "compute_capability": cc,
        "hostname": socket.gethostname(),
        "total": len(records),
        "passed": sum(1 for r in records if r["pass"]),
        "all_pass": all_pass and len(records) == 27,
        "records": records,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"PARTIAL_MASKS {payload['passed']}/{payload['total']} PASS={payload['all_pass']}", flush=True)
    if not payload["all_pass"]:
        sys.exit(1)


def worker_accuracy_o3(repo_root: Path, case: str, dtype_name: str, graph_cache_dir: str, out_json: Path) -> None:
    """Gate 7: Independent FP64 te3nn_codegen reference check for all 7 o3 outputs on acc-32."""
    import torch

    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "benchmarks" / "h100_suite"))
    import run_w4c_bench as bench
    from e3nn import o3
    from e3nn.kernels.ir import lower_tensor_product
    from e3nn.kernels.backends.triton import launch, static_bcd3

    bench.assert_clean_env(allow_serial_override=False)
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    cc = f"{props.major}.{props.minor}"
    tile_class = str(launch._arch.device_tile_class(device))
    assert cc == "9.0" and tile_class == "sm_90", f"Expected sm_90, got {props.name} cc={cc} ({tile_class})"

    rtol, atol = (3e-5, 5e-6) if dtype_name == "float32" else (2e-9, 2e-10)
    gdata = bench.build_or_load_graph("acc-32", graph_cache_dir)
    num_nodes = gdata["num_nodes"]
    src, dst = gdata["src"].to(device=device), gdata["dst"].to(device=device)
    num_edges = int(src.shape[0])

    in1, in2, out, instructions = bench.build_case_spec(case)
    tp = o3.TensorProduct(
        in1, in2, out, instructions, shared_weights=False, internal_weights=False, _optimize_einsums=False
    )
    cand_dtype = torch.float32 if dtype_name == "float32" else torch.float64
    plan = launch.Plan(lower_tensor_product(tp))
    bcd3_sources = static_bcd3.sources(plan, cand_dtype, 32, tile_class=tile_class)
    assert len(bcd3_sources) > 0, f"No bcd3 sources for {case} {dtype_name}"

    bench.configure_runtime("float64")
    apply_ref, _, ref_meta = bench.build_runner(
        "te3nn_codegen", in1, in2, out, instructions, src, dst, num_nodes, torch.float64, device
    )
    ref_inp = bench.make_inputs(
        num_nodes, num_edges, in1.dim, in2.dim, out.dim, ref_meta["weight_numel"],
        torch.float64, device, order=3, fp64_source=True,
    )
    ref_o3, _ = bench.run_order_chain(apply_ref, ref_inp, 3, record_events=False)

    bench.configure_runtime(dtype_name)
    apply_tri, conv_tri, tri_meta = bench.build_runner(
        "te3nn_auto", in1, in2, out, instructions, src, dst, num_nodes, cand_dtype, device
    )
    tri_inp = bench.make_inputs(
        num_nodes, num_edges, in1.dim, in2.dim, out.dim, tri_meta["weight_numel"],
        cand_dtype, device, order=3, fp64_source=True,
    )
    with bench.launched_triton_kernels() as launched:
        got_o3, _ = bench.run_order_chain(apply_tri, tri_inp, 3, record_events=False)
    torch.cuda.synchronize()
    assert getattr(conv_tri, "last_impl", None) == "triton"
    launched_names = {k[0] for k in launched.keys()}
    expected_names = {s.name for s in bcd3_sources}
    assert expected_names.issubset(launched_names), f"Missing bcd3 kernels: {sorted(expected_names - launched_names)}"

    per_output = []
    all_pass = True
    for name, g, r in zip(O3_NAMES, got_o3, ref_o3):
        max_abs, failed, nonfinite = _check_tensors([g], [r], rtol, atol)
        ok = (failed == 0) and (nonfinite == 0) and (max_abs is not None)
        all_pass = all_pass and ok
        per_output.append({"name": name, "max_abs": max_abs, "failed": failed, "nonfinite": nonfinite, "pass": ok})

    payload = {
        "case": case,
        "dtype": dtype_name,
        "graph": "acc-32",
        "order": 3,
        "gpu_name": str(props.name),
        "compute_capability": cc,
        "rtol": rtol,
        "atol": atol,
        "total_outputs": len(per_output),
        "passed_outputs": sum(1 for r in per_output if r["pass"]),
        "all_pass": all_pass and len(per_output) == 7,
        "outputs": per_output,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"O3_ACCURACY {case}:{dtype_name} {payload['passed_outputs']}/7 PASS={payload['all_pass']}", flush=True)
    if not payload["all_pass"]:
        sys.exit(1)


def run_12cell_arm(
    python_exe: str,
    repo_root: Path,
    graph_cache_dir: str,
    warmup: int,
    repeats: int,
    *,
    baseline_vram_gm: float | None = DEFAULT_BASELINE_VRAM_GM_MIB,
    baseline_vram_max: float | None = DEFAULT_BASELINE_VRAM_MAX_MIB,
    vram_ceiling_factor: float = DEFAULT_VRAM_CEILING_FACTOR,
    allow_non_hopper: bool = False,
    extra_env: dict[str, str] | None = None,
) -> dict:
    cells = {}
    for case, graph, dtype, order in SUITE_CELLS:
        key = f"{case}|{graph}|{dtype}|o{order}"
        res = run_bench_worker(
            python_exe,
            repo_root,
            [
                "--worker", "bench",
                "--case", case,
                "--graph", graph,
                "--dtype", dtype,
                "--backend", "te3nn_auto",
                "--order", str(order),
                "--warmup", str(warmup),
                "--repeats", str(repeats),
                "--graph-cache-dir", graph_cache_dir,
            ],
            extra_env=extra_env,
        )
        raw_stage = res.get("raw_stage_gpu_ms")
        stage_ms = float(statistics.median(raw_stage)) if raw_stage else extract_median(res["stage_gpu_ms"])
        peak_mib = float(res["peak_alloc_mib"])
        cells[key] = {
            "stage_ms": stage_ms,
            "peak_alloc_mib": peak_mib,
            "status": res.get("status"),
            "determinism_status": res.get("determinism_status"),
            "accuracy_status": res.get("accuracy_status"),
            "gpu_uuid": res.get("gpu_uuid"),
            "gpu_name": res.get("gpu_name"),
            "resolved_backend": res.get("resolved_backend"),
        }
    validated = validate_arm_cells(
        cells,
        expected_count=len(SUITE_CELLS),
        baseline_vram_gm=baseline_vram_gm,
        baseline_vram_max=baseline_vram_max,
        vram_ceiling_factor=vram_ceiling_factor,
        allow_non_hopper=allow_non_hopper,
    )
    return {
        "repo_root": str(repo_root),
        "tree_digest": compute_tree_digest(repo_root),
        "cells": cells,
        **validated,
    }


def _unset_te3nn_vars(allow_serial: bool = False) -> list[str]:
    names = {k for k in os.environ if k.startswith("TE3NN_")}
    names.add("TE3NN_TRITON_BACKWARD_STREAMS")
    if allow_serial:
        names.discard("TE3NN_TRITON_BACKWARD_STREAMS")
    return sorted(names)


def _base_step_env(target_root: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        "NVIDIA_TF32_OVERRIDE": "0",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "PYTHONPATH": str(target_root),
    }
    if extra:
        env.update(extra)
    return env


def format_dry_run_step(step: dict) -> list[str]:
    """Format a concrete dry-run step with cwd, required env unset/set, and command vector."""
    env_unset = step.get("env_unset", [])
    env_set = step.get("env_set", {})
    if env_unset or env_set:
        env_tokens = ["env"]
        for u in env_unset:
            env_tokens.extend(["-u", u])
        for k, v in env_set.items():
            env_tokens.append(f"{k}={v}")
        full_cmd = [*env_tokens, *step["cmd"]]
    else:
        full_cmd = list(step["cmd"])
    return [
        f"# [{step['label']}] cwd={step['cwd']}",
        shlex.join(full_cmd),
    ]


def build_gates_command_plan(
    python_exe: str,
    target_root: Path,
    out_dir: Path,
    graph_cache_dir: str,
    warmup: int,
    repeats: int,
    script_path: Path,
) -> list[dict]:
    """Return every concrete resolved command step (with setup, cwd & env) for Gates 1--7."""
    bench = str(target_root / "benchmarks" / "h100_suite" / "run_w4c_bench.py")
    cwd = str(target_root)
    parity_dir = out_dir / "parity_tmp"
    clean_unset = _unset_te3nn_vars(allow_serial=False)
    serial_unset = _unset_te3nn_vars(allow_serial=True)
    plan: list[dict] = []

    plan.append({
        "label": "Setup output & Gate 4 parity directories",
        "cwd": cwd,
        "env_unset": [],
        "env_set": {},
        "cmd": ["mkdir", "-p", str(out_dir), str(parity_dir)],
    })
    plan.append({
        "label": "Gate 1/7 pytest",
        "cwd": cwd,
        "env_unset": ["PYTEST_ADDOPTS", *clean_unset],
        "env_set": _base_step_env(target_root),
        "cmd": [
            python_exe, "-m", "pytest", "-o", "addopts=",
            "--junitxml", str(out_dir / "pytest_junit.xml"),
            "-q", *PYTEST_FILES,
        ],
    })
    for case, graph, dtype, order in SUITE_CELLS:
        plan.append({
            "label": f"Gate 2/7 bench {case}|{dtype}|o{order}",
            "cwd": cwd,
            "env_unset": clean_unset,
            "env_set": _base_step_env(target_root),
            "cmd": [
                python_exe, bench, "--worker", "bench", "--case", case, "--graph", graph,
                "--dtype", dtype, "--backend", "te3nn_auto", "--order", str(order),
                "--warmup", str(warmup), "--repeats", str(repeats), "--graph-cache-dir", graph_cache_dir,
            ],
        })
    for case, graph, dtype, order in CUBIN_AUDIT_CELLS:
        plan.append({
            "label": f"Gate 3/7 cubin {case}|{dtype}|o{order}",
            "cwd": cwd,
            "env_unset": clean_unset,
            "env_set": _base_step_env(target_root),
            "cmd": [
                python_exe, bench, "--worker", "cubin_audit", "--case", case, "--graph", graph,
                "--dtype", dtype, "--order", str(order), "--graph-cache-dir", graph_cache_dir,
            ],
        })
    for case, graph, dtype, order in PARITY_CELLS:
        ref_pt = str(parity_dir / f"{case}_{dtype}_o{order}_serial.pt")
        plan.append({
            "label": f"Gate 4/7 parity-serial {case}|{dtype}|o{order}",
            "cwd": cwd,
            "env_unset": serial_unset,
            "env_set": _base_step_env(target_root, {"TE3NN_TRITON_BACKWARD_STREAMS": "0"}),
            "cmd": [
                python_exe, bench, "--worker", "o2_parity", "--case", case, "--graph", graph,
                "--dtype", dtype, "--order", str(order), "--mode-label", "serial",
                "--save-pt", ref_pt, "--graph-cache-dir", graph_cache_dir,
            ],
        })
        plan.append({
            "label": f"Gate 4/7 parity-forkjoin {case}|{dtype}|o{order}",
            "cwd": cwd,
            "env_unset": clean_unset,
            "env_set": _base_step_env(target_root),
            "cmd": [
                python_exe, bench, "--worker", "o2_parity", "--case", case, "--graph", graph,
                "--dtype", dtype, "--order", str(order), "--mode-label", "forkjoin",
                "--compare-pt", ref_pt, "--graph-cache-dir", graph_cache_dir,
            ],
        })
    for case, dtype in ACCURACY_O2_CELLS:
        plan.append({
            "label": f"Gate 5/7 accuracy_o2 {case}|{dtype}",
            "cwd": cwd,
            "env_unset": clean_unset,
            "env_set": _base_step_env(target_root),
            "cmd": [
                python_exe, bench, "--worker", "accuracy_o2", "--case", case,
                "--dtype", dtype, "--backend", "te3nn_auto", "--graph-cache-dir", graph_cache_dir,
            ],
        })
    plan.append({
        "label": "Gate 6/7 partial_masks (27 checks)",
        "cwd": cwd,
        "env_unset": clean_unset,
        "env_set": _base_step_env(target_root),
        "cmd": [
            python_exe, str(script_path), "--worker", "partial_masks",
            "--repo-root", str(target_root), "--graph-cache-dir", graph_cache_dir,
            "--out-json", str(out_dir / "partial_masks.json"),
        ],
    })
    for case, dtype in O3_ACCURACY_SPECS:
        plan.append({
            "label": f"Gate 7/7 accuracy_o3 {case}|{dtype}",
            "cwd": cwd,
            "env_unset": clean_unset,
            "env_set": _base_step_env(target_root),
            "cmd": [
                python_exe, str(script_path), "--worker", "accuracy_o3",
                "--repo-root", str(target_root), "--case", case, "--dtype", dtype,
                "--graph-cache-dir", graph_cache_dir,
                "--out-json", str(out_dir / f"o3_accuracy_{case}_{dtype}.json"),
            ],
        })
    return plan


def build_ab_command_plan(
    python_exe: str,
    base_root: Path,
    cand_root: Path,
    cache_root: Path,
    graph_cache_dir: str,
    pairs: int,
    warmup: int,
    repeats: int,
) -> list[dict]:
    """Return every concrete resolved command step (with setup, cwd & env) for 2 * pairs * 12 A/B cells."""
    clean_unset = _unset_te3nn_vars(allow_serial=False)
    plan: list[dict] = [{
        "label": "Setup A/B cache directories",
        "cwd": str(base_root),
        "env_unset": [],
        "env_set": {},
        "cmd": [
            "mkdir", "-p",
            str(cache_root / "triton_base"), str(cache_root / "inductor_base"),
            str(cache_root / "triton_cand"), str(cache_root / "inductor_cand"),
        ],
    }]
    for rep in range(1, pairs + 1):
        for arm_label, wt in (("base", base_root), ("cand", cand_root)):
            bench = str(wt / "benchmarks" / "h100_suite" / "run_w4c_bench.py")
            arm_env = _base_step_env(wt, {
                "TRITON_CACHE_DIR": str(cache_root / f"triton_{arm_label}"),
                "TORCHINDUCTOR_CACHE_DIR": str(cache_root / f"inductor_{arm_label}"),
            })
            for case, graph, dtype, order in SUITE_CELLS:
                plan.append({
                    "label": f"Pair {rep}/{pairs} {arm_label} {case}|{dtype}|o{order}",
                    "cwd": str(wt),
                    "env_unset": clean_unset,
                    "env_set": arm_env,
                    "cmd": [
                        python_exe, bench, "--worker", "bench", "--case", case, "--graph", graph,
                        "--dtype", dtype, "--backend", "te3nn_auto", "--order", str(order),
                        "--warmup", str(warmup), "--repeats", str(repeats), "--graph-cache-dir", graph_cache_dir,
                    ],
                })
    return plan


def run_gates_mode(args: argparse.Namespace) -> None:
    repo_root = Path(args.repo_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    py = args.python
    script = Path(__file__).resolve()

    if args.dry_run:
        illustrative = bool(args.cand_ref and not args.cand_root)
        target = Path(args.cand_root).resolve() if args.cand_root else (
            (out_dir / f"illustrative_wt_cand_{args.cand_ref}") if illustrative else repo_root
        )
        print(
            f"# Mode: gates | cand_ref={args.cand_ref} | worktree_paths_illustrative={illustrative} "
            f"| out={out_dir} | warmup={args.warmup} | repeats={args.repeats} "
            f"| min_pytest_passed={args.min_pytest_passed} | vram_ceiling_factor={args.vram_ceiling_factor}"
        )
        if illustrative:
            print(f"# Note: Live --mode gates creates a fresh mkdtemp detached git worktree at {args.cand_ref} from {repo_root}; paths below are illustrative previews.")
        print("# Note: Live execution strips all inherited TE3NN_* variables (and PYTEST_ADDOPTS for Gate 1); dry-run commands explicitly unset TE3NN_TRITON_BACKWARD_STREAMS and any inherited TE3NN_* variables.")
        for step in build_gates_command_plan(py, target, out_dir, args.graph_cache_dir, args.warmup, args.repeats, script):
            for line in format_dry_run_step(step):
                print(line)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="te3nn_hopper_gates_"))
    created_wt: Path | None = None
    try:
        if args.cand_root:
            target_root = Path(args.cand_root).resolve()
        elif args.cand_ref:
            created_wt = tmp_root / "wt_cand"
            subprocess.run(["git", "-C", str(repo_root), "worktree", "add", "--detach", str(created_wt), args.cand_ref], check=True)
            target_root = created_wt
        else:
            target_root = repo_root

        t0 = time.perf_counter()
        pre_digest = compute_tree_digest(target_root)

        # Gate 1: 6-file CUDA pytest (strip PYTEST_ADDOPTS, -o addopts=, JUnit XML verifying all 34 Hopper cases)
        junit_xml = out_dir / "pytest_junit.xml"
        if junit_xml.exists():
            junit_xml.unlink()
        pt = subprocess.run(
            [py, "-m", "pytest", "-o", "addopts=", "--junitxml", str(junit_xml), "-q", *PYTEST_FILES],
            cwd=str(target_root),
            env=clean_env(target_root),
            capture_output=True,
            text=True,
        )
        pt_out = pt.stdout + "\n" + pt.stderr
        (out_dir / "pytest.log").write_text(pt_out)
        pytest_eval = evaluate_pytest_gate(
            pt.returncode, pt_out, min_passed=args.min_pytest_passed, junit_xml=junit_xml
        )
        pytest_ok = pytest_eval["pass"]

        # Gate 2: 12-cell benchmark + AC-2 +5% VRAM ceiling + H100/Triton/UUID identity
        arm = run_12cell_arm(
            py, target_root, args.graph_cache_dir, args.warmup, args.repeats,
            baseline_vram_gm=args.baseline_vram_gm,
            baseline_vram_max=args.baseline_vram_max,
            vram_ceiling_factor=args.vram_ceiling_factor,
            allow_non_hopper=args.allow_non_hopper,
        )

        # Gate 3: 6-cell live cubin/PTX/SASS audit
        cubin = {}
        for case, graph, dtype, order in CUBIN_AUDIT_CELLS:
            key = f"{case}|{graph}|{dtype}|o{order}"
            res = run_bench_worker(
                py, target_root,
                ["--worker", "cubin_audit", "--case", case, "--graph", graph, "--dtype", dtype,
                 "--order", str(order), "--graph-cache-dir", args.graph_cache_dir],
            )
            cubin[key] = {
                "status": res.get("status"),
                "audit_status": (res.get("audit") or {}).get("status"),
                "pass": res.get("status") == "OK" and (res.get("audit") or {}).get("status") == "PASS",
            }
        cubin_ok = len(cubin) == len(CUBIN_AUDIT_CELLS) and all(v["pass"] for v in cubin.values())

        # Gate 4: 7-cell fork--join vs serial 0-byte parity
        parity = {}
        with tempfile.TemporaryDirectory(prefix="te3nn_fj_parity_") as td:
            for case, graph, dtype, order in PARITY_CELLS:
                key = f"{case}|{graph}|{dtype}|o{order}"
                ref_pt = str(Path(td) / f"{case}_{dtype}_o{order}_serial.pt")
                s_res = run_bench_worker(
                    py, target_root,
                    ["--worker", "o2_parity", "--case", case, "--graph", graph, "--dtype", dtype,
                     "--order", str(order), "--mode-label", "serial", "--save-pt", ref_pt,
                     "--graph-cache-dir", args.graph_cache_dir],
                    extra_env={"TE3NN_TRITON_BACKWARD_STREAMS": "0"},
                )
                fj_res = run_bench_worker(
                    py, target_root,
                    ["--worker", "o2_parity", "--case", case, "--graph", graph, "--dtype", dtype,
                     "--order", str(order), "--mode-label", "forkjoin", "--compare-pt", ref_pt,
                     "--graph-cache-dir", args.graph_cache_dir],
                )
                ok = (
                    s_res.get("status") == "OK" and fj_res.get("status") == "OK"
                    and s_res.get("repeat_total_diff_bytes") == 0
                    and fj_res.get("repeat_total_diff_bytes") == 0
                    and fj_res.get("vs_forkjoin_total_diff_bytes") == 0
                )
                parity[key] = {"pass": ok}
        parity_ok = len(parity) == len(PARITY_CELLS) and all(v["pass"] for v in parity.values())

        # Gate 5: 6-cell strict IEEE o2 accuracy on acc-32
        acc_o2 = {}
        for case, dtype in ACCURACY_O2_CELLS:
            key = f"{case}|acc-32|{dtype}|o2"
            res = run_bench_worker(
                py, target_root,
                ["--worker", "accuracy_o2", "--case", case, "--dtype", dtype,
                 "--backend", "te3nn_auto", "--graph-cache-dir", args.graph_cache_dir],
            )
            acc_o2[key] = {
                "accuracy_status": res.get("accuracy_status"),
                "overall_max_abs": res.get("overall_max_abs"),
            }
        acc_o2_ok = len(acc_o2) == len(ACCURACY_O2_CELLS) and all(v["accuracy_status"] == "PASS" for v in acc_o2.values())

        # Gate 6: 27 partial-mask checks
        pm_json = out_dir / "partial_masks.json"
        pm_proc = subprocess.run(
            [py, str(script), "--worker", "partial_masks", "--repo-root", str(target_root),
             "--graph-cache-dir", args.graph_cache_dir, "--out-json", str(pm_json)],
            cwd=str(target_root), env=clean_env(target_root), capture_output=True, text=True,
        )
        pm_ok = pm_proc.returncode == 0 and pm_json.is_file() and json.loads(pm_json.read_text()).get("all_pass") is True

        # Gate 7: 2 o3 FP64-reference checks
        o3_res = {}
        o3_ok = True
        for case, dtype in O3_ACCURACY_SPECS:
            o3_json = out_dir / f"o3_accuracy_{case}_{dtype}.json"
            proc = subprocess.run(
                [py, str(script), "--worker", "accuracy_o3", "--repo-root", str(target_root),
                 "--case", case, "--dtype", dtype,
                 "--graph-cache-dir", args.graph_cache_dir, "--out-json", str(o3_json)],
                cwd=str(target_root), env=clean_env(target_root), capture_output=True, text=True,
            )
            ok = proc.returncode == 0 and o3_json.is_file() and json.loads(o3_json.read_text()).get("all_pass") is True
            o3_res[f"{case}|{dtype}"] = {"pass": ok}
            o3_ok = o3_ok and ok

        post_digest = compute_tree_digest(target_root)
        all_pass = bool(
            pytest_ok and arm["bench_ok"] and arm["vram_ceiling_ok"] and arm["identity_ok"]
            and cubin_ok and parity_ok and acc_o2_ok and pm_ok and o3_ok and pre_digest == post_digest
        )
        summary = {
            "cand_ref": args.cand_ref,
            "target_root": str(target_root),
            "tree_digest": pre_digest,
            "post_tree_digest": post_digest,
            "pytest": pytest_eval,
            "pytest_ok": pytest_ok,
            "bench_arm": arm,
            "vram_ceiling_ok": arm["vram_ceiling_ok"],
            "identity_ok": arm["identity_ok"],
            "cubin_audit": cubin,
            "forkjoin_parity": parity,
            "accuracy_o2": acc_o2,
            "partial_masks_ok": pm_ok,
            "accuracy_o3": o3_res,
            "all_gates_pass": all_pass,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps({
            "geomean_stage_ms": arm["geomean_stage_ms"],
            "geomean_peak_alloc_mib": arm["geomean_peak_alloc_mib"],
            "pytest_passed": pytest_eval["passed"],
            "pytest_deselected": pytest_eval["deselected"],
            "vram_ceiling_ok": arm["vram_ceiling_ok"],
            "identity_ok": arm["identity_ok"],
            "all_gates_pass": all_pass,
            "out_json": str(out_dir / "summary.json"),
        }, indent=2))
        if not all_pass:
            sys.exit(1)
    finally:
        if created_wt is not None:
            subprocess.run(["git", "-C", str(repo_root), "worktree", "remove", "--force", str(created_wt)], check=False)
        shutil.rmtree(tmp_root, ignore_errors=True)


def run_ab_mode(args: argparse.Namespace) -> None:
    repo_root = Path(args.repo_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    py = args.python

    if args.dry_run:
        illustrative = not (args.base_root and args.cand_root)
        b_root = Path(args.base_root).resolve() if args.base_root else (out_dir / f"illustrative_wt_base_{args.base_ref}")
        c_root = Path(args.cand_root).resolve() if args.cand_root else (out_dir / f"illustrative_wt_cand_{args.cand_ref}")
        cache_root = out_dir / "illustrative_ab_cache"
        print(
            f"# Mode: ab | base={args.base_root or args.base_ref} vs cand={args.cand_root or args.cand_ref} "
            f"| worktree_paths_illustrative={illustrative} | pairs={args.pairs} "
            f"| warmup={args.warmup} | repeats={args.repeats} | out={out_dir}"
        )
        if illustrative:
            print(f"# Note: Live --mode ab creates fresh mkdtemp detached git worktrees for {args.base_ref} and {args.cand_ref} from {repo_root}; paths below are illustrative previews.")
        print("# Note: Live execution strips all inherited TE3NN_* variables; dry-run commands explicitly unset TE3NN_TRITON_BACKWARD_STREAMS and any inherited TE3NN_* variables.")
        for step in build_ab_command_plan(py, b_root, c_root, cache_root, args.graph_cache_dir, args.pairs, args.warmup, args.repeats):
            for line in format_dry_run_step(step):
                print(line)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="te3nn_hopper_ab_"))
    created_worktrees: list[Path] = []
    try:
        if args.base_root and args.cand_root:
            wt_base = Path(args.base_root).resolve()
            wt_cand = Path(args.cand_root).resolve()
        else:
            wt_base = tmp_root / "wt_base"
            wt_cand = tmp_root / "wt_cand"
            subprocess.run(["git", "-C", str(repo_root), "worktree", "add", "--detach", str(wt_base), args.base_ref], check=True)
            created_worktrees.append(wt_base)
            subprocess.run(["git", "-C", str(repo_root), "worktree", "add", "--detach", str(wt_cand), args.cand_ref], check=True)
            created_worktrees.append(wt_cand)

        base_digest = compute_tree_digest(wt_base)
        cand_digest = compute_tree_digest(wt_cand)
        pair_arms: list[tuple[dict, dict]] = []

        for rep in range(1, args.pairs + 1):
            arms = {}
            for label, wt in (("base", wt_base), ("cand", wt_cand)):
                cache_env = {
                    "TRITON_CACHE_DIR": str(tmp_root / f"triton_{label}"),
                    "TORCHINDUCTOR_CACHE_DIR": str(tmp_root / f"inductor_{label}"),
                }
                for dpath in cache_env.values():
                    Path(dpath).mkdir(parents=True, exist_ok=True)
                arms[label] = run_12cell_arm(
                    py, wt, args.graph_cache_dir, args.warmup, args.repeats,
                    baseline_vram_gm=None,
                    baseline_vram_max=None,
                    allow_non_hopper=args.allow_non_hopper,
                    extra_env=cache_env,
                )
                (out_dir / f"rep{rep}_{label}.json").write_text(json.dumps(arms[label], indent=2))
            pair_arms.append((arms["base"], arms["cand"]))

        agg = validate_ab_pairs(
            pair_arms,
            base_digest=base_digest,
            cand_digest=cand_digest,
            expected_cells_per_arm=len(SUITE_CELLS),
            allow_non_hopper=args.allow_non_hopper,
        )
        ab_summary = {
            "base_ref": args.base_ref,
            "cand_ref": args.cand_ref,
            "base_tree_digest": base_digest,
            "cand_tree_digest": cand_digest,
            **agg,
        }
        (out_dir / "ab_summary.json").write_text(json.dumps(ab_summary, indent=2))
        print(json.dumps(ab_summary, indent=2))
        if not ab_summary["all_arms_valid"]:
            sys.exit(1)
    finally:
        for wt in created_worktrees:
            subprocess.run(["git", "-C", str(repo_root), "worktree", "remove", "--force", str(wt)], check=False)
        shutil.rmtree(tmp_root, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("gates", "ab"), default="gates",
                   help="Run 7-gate evaluation (--mode gates) or interleaved same-node A/B (--mode ab).")
    p.add_argument("--worker", choices=("partial_masks", "accuracy_o3"), default=None,
                   help="Internal isolated CUDA worker for Gate 6 (partial_masks) or Gate 7 (accuracy_o3).")
    p.add_argument("--repo-root", default=str(DEFAULT_REPO), help="Path to T-e3nn repository root.")
    p.add_argument("--out-dir", default="/tmp/te3nn_hopper_followup", help="Output directory for JSON summaries.")
    p.add_argument("--graph-cache-dir", default="/tmp/te3nn_hopper_graphs", help="Shared graph cache directory.")
    p.add_argument("--python", default=sys.executable, help="Python interpreter for child workers.")
    p.add_argument("--warmup", type=int, default=5, help="Warmup iterations per timed cell.")
    p.add_argument("--repeats", type=int, default=15, help="Timed repeat iterations per cell.")
    p.add_argument("--base-ref", default="ee9f3052",
                   help="Baseline git commit/ref for --mode ab (ee9f3052/13e3092 match campaign 7e12670 e3nn/ byte-for-byte).")
    p.add_argument("--cand-ref", default="526d43c4",
                   help="Candidate git commit/ref for --mode gates and --mode ab (pre-rename snapshot 526d43c4 matches campaign 6005c32 kernels/tests byte-for-byte and stays compatible with frozen benchmarks/h100_suite/).")
    p.add_argument("--base-root", default=None, help="Optional pre-checked-out baseline directory for --mode ab.")
    p.add_argument("--cand-root", default=None, help="Optional pre-checked-out candidate directory for --mode gates or --mode ab.")
    p.add_argument("--pairs", type=int, default=3, help="Number of interleaved A/B pairs for --mode ab.")
    p.add_argument("--min-pytest-passed", type=int, default=DEFAULT_MIN_PYTEST_PASSED,
                   help="Minimum passing tests required in Gate 1 pytest (default: 277, matching archived H100 run).")
    p.add_argument("--baseline-vram-gm", type=float, default=DEFAULT_BASELINE_VRAM_GM_MIB,
                   help="Baseline 12-cell geometric-mean peak allocation MiB for Gate 2 AC-2 ceiling.")
    p.add_argument("--baseline-vram-max", type=float, default=DEFAULT_BASELINE_VRAM_MAX_MIB,
                   help="Baseline 12-cell max peak allocation MiB for Gate 2 AC-2 ceiling.")
    p.add_argument("--vram-ceiling-factor", type=float, default=DEFAULT_VRAM_CEILING_FACTOR,
                   help="Maximum allowed peak-VRAM ratio vs. baseline in Gate 2 (default: 1.05 = +5% AC-2 ceiling).")
    p.add_argument("--allow-non-hopper", action="store_true",
                   help="Explicitly allow non-H100 GPUs (default requires H100 identity on every timed cell).")
    p.add_argument("--case", default="C6", help="Case name for --worker accuracy_o3.")
    p.add_argument("--dtype", choices=("float32", "float64"), default="float32", help="Precision for --worker accuracy_o3.")
    p.add_argument("--out-json", default=None, help="Output JSON path for internal workers.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print every concrete resolved command vector with cwd and env overrides without launching GPU workers.")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.worker == "partial_masks":
        if not args.out_json:
            raise SystemExit("--out-json is required with --worker partial_masks")
        worker_partial_masks(Path(args.repo_root).resolve(), args.graph_cache_dir, Path(args.out_json).resolve())
        return
    if args.worker == "accuracy_o3":
        if not args.out_json:
            raise SystemExit("--out-json is required with --worker accuracy_o3")
        worker_accuracy_o3(Path(args.repo_root).resolve(), args.case, args.dtype, args.graph_cache_dir, Path(args.out_json).resolve())
        return
    if args.mode == "gates":
        run_gates_mode(args)
    else:
        run_ab_mode(args)


if __name__ == "__main__":
    main()
