#!/usr/bin/env python3
"""Bind a locally fetched SHA-256-verified upstream ``e3nn==0.5.0`` wheel for SOC and M5 replay.

The frozen ``benchmarks/h100_suite/run_soc_fp64_h100.py`` and ``run_m5_hopper.py`` drivers
verify the upstream ``e3nn==0.5.0`` wheel against ``audit_utils.DEFAULT_UPSTREAM_WHEEL``
without exposing a ``--upstream-wheel`` CLI flag. This portable wrapper:

1. Verifies that ``--upstream-wheel`` exists and matches the exact PyPI ``e3nn==0.5.0``
   wheel SHA-256 (``c513cf00686204d958f9c44a997b211281ab9914ccb02224b5ce6bc6ab3446df``).
2. Creates a temporary directory containing only ``sitecustomize.py`` (never an ``e3nn``
   package, preserving full upstream environment isolation).
3. Propagates that shim directory across parent and child ``benchmarks/h100_suite/`` Python
   processes so ``audit_utils.DEFAULT_UPSTREAM_WHEEL`` resolves to the verified local wheel
   even after ``clean_benchmark_env()`` or ``env.pop("PYTHONPATH", None)``.

Usage::

    python3 docs/paper/cpc/test_run/run_with_upstream_wheel.py \\
      --upstream-wheel /path/to/e3nn-0.5.0-py3-none-any.whl -- \\
      python3 benchmarks/h100_suite/run_soc_fp64_h100.py ...
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

EXPECTED_E3NN_WHEEL_SHA256 = "c513cf00686204d958f9c44a997b211281ab9914ccb02224b5ce6bc6ab3446df"

_SITECUSTOMIZE_SRC = r'''"""Runtime shim binding audit_utils.DEFAULT_UPSTREAM_WHEEL to a verified local wheel."""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import subprocess
import sys
from pathlib import Path

_WHEEL_ENV = "E3NN_PORTABLE_UPSTREAM_WHEEL"
_SHIM_ENV = "E3NN_PORTABLE_WHEEL_SHIM_DIR"


def _apply_wheel_patch(mod) -> None:
    wheel = os.environ.get(_WHEEL_ENV)
    if wheel and hasattr(mod, "DEFAULT_UPSTREAM_WHEEL"):
        mod.DEFAULT_UPSTREAM_WHEEL = Path(wheel).expanduser().absolute()


class _AuditUtilsLoaderWrapper(importlib.abc.Loader):
    def __init__(self, wrapped):
        self._wrapped = wrapped

    def create_module(self, spec):
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module):
        self._wrapped.exec_module(module)
        _apply_wheel_patch(module)


class _AuditUtilsFinder(importlib.abc.MetaPathFinder):
    _guard = False

    def find_spec(self, fullname, path, target=None):
        if self._guard or fullname not in ("audit_utils", "benchmarks.h100_suite.audit_utils"):
            return None
        self._guard = True
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _AuditUtilsLoaderWrapper(spec.loader)
                    return spec
            return None
        finally:
            self._guard = False


def _install_subprocess_propagation(shim_dir: str) -> None:
    if getattr(subprocess.Popen, "_e3nn_wheel_shim_installed", False):
        return
    orig_init = subprocess.Popen.__init__

    def _wrapped_init(self, args, *pargs, **kwargs):
        env = kwargs.get("env")
        if env is not None and isinstance(args, (list, tuple)) and any(
            isinstance(tok, (str, os.PathLike)) and "h100_suite" in str(tok) for tok in args
        ):
            env = dict(env)
            prev_pp = env.get("PYTHONPATH", "")
            parts = [p for p in prev_pp.split(os.pathsep) if p] if prev_pp else []
            if shim_dir not in parts:
                env["PYTHONPATH"] = os.pathsep.join([shim_dir, *parts])
            if _WHEEL_ENV in os.environ:
                env.setdefault(_WHEEL_ENV, os.environ[_WHEEL_ENV])
            env.setdefault(_SHIM_ENV, shim_dir)
            kwargs["env"] = env
        return orig_init(self, args, *pargs, **kwargs)

    subprocess.Popen.__init__ = _wrapped_init
    subprocess.Popen._e3nn_wheel_shim_installed = True


def _activate() -> None:
    wheel = os.environ.get(_WHEEL_ENV)
    shim_dir = os.environ.get(_SHIM_ENV)
    if not wheel or not shim_dir:
        return
    if not any(isinstance(f, _AuditUtilsFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _AuditUtilsFinder())
    for name in ("audit_utils", "benchmarks.h100_suite.audit_utils"):
        if name in sys.modules:
            _apply_wheel_patch(sys.modules[name])
    _install_subprocess_propagation(shim_dir)


_activate()
'''


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_wheel(wheel_path: Path, expected_sha256: str = EXPECTED_E3NN_WHEEL_SHA256) -> tuple[Path, str]:
    resolved = wheel_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Upstream wheel file not found: {resolved}")
    actual = sha256_file(resolved)
    if actual != expected_sha256:
        raise ValueError(
            f"Upstream wheel SHA-256 mismatch for {resolved}: got {actual}, expected {expected_sha256}"
        )
    return resolved, actual


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--upstream-wheel",
        type=Path,
        required=True,
        help="Path to locally fetched official e3nn==0.5.0 wheel (verified against PyPI SHA-256).",
    )
    p.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Target command to execute (prefix with '--', e.g., -- python3 benchmarks/h100_suite/run_soc_fp64_h100.py ...).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        sys.stderr.write("ERROR: No target command supplied after '--'.\n")
        return 2
    try:
        wheel_path, _ = verify_wheel(args.upstream_wheel)
    except (FileNotFoundError, ValueError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 2

    shim_dir = Path(tempfile.mkdtemp(prefix="te3nn_wheel_shim_"))
    try:
        (shim_dir / "sitecustomize.py").write_text(_SITECUSTOMIZE_SRC, encoding="utf-8")
        env = dict(os.environ)
        env["E3NN_PORTABLE_UPSTREAM_WHEEL"] = str(wheel_path)
        env["E3NN_PORTABLE_WHEEL_SHIM_DIR"] = str(shim_dir)
        prev_pp = env.get("PYTHONPATH", "")
        parts = [p for p in prev_pp.split(os.pathsep) if p] if prev_pp else []
        env["PYTHONPATH"] = os.pathsep.join([str(shim_dir), *parts])
        proc = subprocess.run(cmd, env=env, check=False)
        return int(proc.returncode)
    finally:
        shutil.rmtree(shim_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
