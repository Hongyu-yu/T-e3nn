#!/usr/bin/env bash
# Login-node setup of the T-e3nn v2 benchmark overlay environment (P0/P2 conv-uvu-soc benchmarks, GPU tests).
#
# Builds a new venv layered over a validated base environment without modifying it. The default base is SpinGNN's
# validation/env/spingnn-cu128 (CPython 3.10.20, torch 2.11.0+cu128, triton 3.6.0); any CPython 3.10 environment with
# a CUDA build of torch 2.11 can serve (a V100 / Tier-3 base needs torch 2.11.0+cu126, the only official 2.11.0 wheel
# with sm_70 code; see benchmarks/cluster/README.md):
#   * T-e3nn is imported from THIS checkout: a .pth entry precedes the base site-packages (which may hold another
#     T-e3nn, e.g. SpinGNN's pinned v1.0); the script checks that e3nn.__file__ is the checkout's own e3nn/__init__.py
#     (the overlay itself lives inside the checkout, so "somewhere under the checkout" would not prove anything);
#   * LunaEquivariance 0.2.0 and openequivariance 0.7.0 are installed with --no-deps, because their requirement
#     e3nn>=0.5.2 would replace T-e3nn (same import name); ninja and pybind11 (their missing runtime helpers) are
#     installed the same way. Every artifact is sha256-pinned and every pip call is constrained to
#     e3nn==0.5.0+spin;
#   * openequivariance 0.7.0 exists only as an sdist: it is built into a wheel here (network: its build downloads
#     its build backend and LibTorch; CUDA toolkit: its precompiled stable extension). Without a toolkit the
#     extension is JIT-compiled on first import on the compute node instead (needs gcc, CUDA headers, pybind11).
#
# Usage (needs network and git: a login node or a workstation; Slurm compute nodes have neither):
#   SPINGNN_ROOT=/path/to/SpinGNN bash benchmarks/cluster/setup_env.sh
#   TE3NN_BASE_ENV=/path/to/base-cu126 TE3NN_BASE_TORCH=2.11.0+cu126 TE3NN_BASE_ARCH=sm_70 TE3NN_BENCH_ADAPTERS=none \
#     bash benchmarks/cluster/setup_env.sh                          # V100 / Tier-3 overlay (te3nn-bench-cu126)
# Variables:
#   TE3NN_BASE_ENV     base environment (default $SPINGNN_ENV, else $SPINGNN_ROOT/validation/env/spingnn-cu128)
#   TE3NN_BASE_TORCH   torch.__version__ the base must have (default 2.11.0+cu128)
#   TE3NN_BASE_CUDA    torch.version.cuda the base must have (default: from the +cuXYZ tag, e.g. cu126 -> 12.6)
#   TE3NN_BASE_ARCH    optional, e.g. sm_70: torch's compiled arch list (torch._C._cuda_getArchFlags()) must contain it
#   TE3NN_BENCH_ADAPTERS  external libraries: "luna oeq" (default), "luna", "oeq" or "none" (Tier-3 overlays)
#   TE3NN_BENCH_ENV    overlay to create (default <checkout>/validation/env/te3nn-bench-<cuda tag>, e.g. -cu128)
#   TE3NN_BENCH_ENV_REBUILD=1  replace an existing overlay; only a directory that this script created (it holds the
#                      marker .te3nn-bench-overlay naming that very directory) is ever removed, and never /, $HOME,
#                      the checkout, the base environment or a directory containing one of them
#   CUDA_HOME, GCC_HOME        toolchain (defaults /data/app/cuda/12.8, /data/app/gcc/10.5.0)
#   PIP_INDEX_URL and the other pip variables are honoured.
# Exit codes: 0 success, 2 usage/prerequisite error, anything else: a failed step (the message names it).
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TE3NN_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
MARKER=.te3nn-bench-overlay

fail() {
  echo "ERROR: $*" >&2
  exit 2
}

[[ -f "$TE3NN_ROOT/te3nn/__init__.py" || -f "$TE3NN_ROOT/e3nn/__init__.py" ]] || fail "$TE3NN_ROOT is not a T-e3nn checkout"
[[ -z "${SLURM_JOB_ID:-}" ]] || fail "run setup_env.sh on the login node, not inside a Slurm job (no network there)"
command -v realpath >/dev/null 2>&1 || fail "realpath (GNU coreutils) is required"
BASE_ENV=${TE3NN_BASE_ENV:-${SPINGNN_ENV:-}}
if [[ -z "$BASE_ENV" ]]; then
  BASE_ENV="${SPINGNN_ROOT:?set SPINGNN_ROOT (SpinGNN checkout), SPINGNN_ENV or TE3NN_BASE_ENV (the base venv)}/validation/env/spingnn-cu128"
fi
BASE_PY="$BASE_ENV/bin/python"
[[ -x "$BASE_PY" ]] || fail "base environment missing: $BASE_PY (SpinGNN tools/ci/install.sh --gpu 4090 builds spingnn-cu128)"
BASE_TORCH=${TE3NN_BASE_TORCH:-2.11.0+cu128}
CUDA_TAG=${BASE_TORCH##*+}
[[ "$BASE_TORCH" == 2.11.* && "$CUDA_TAG" =~ ^cu[0-9]{3}$ ]] ||
  fail "TE3NN_BASE_TORCH=$BASE_TORCH: the measurement protocol needs a CUDA build of torch 2.11 (2.11.x+cuXYZ)"
CUDA_DIGITS=${CUDA_TAG#cu}
BASE_CUDA=${TE3NN_BASE_CUDA:-${CUDA_DIGITS%?}.${CUDA_DIGITS: -1}}
BASE_ARCH=${TE3NN_BASE_ARCH:-}
[[ -z "$BASE_ARCH" || "$BASE_ARCH" =~ ^sm_[0-9]+$ ]] || fail "TE3NN_BASE_ARCH must look like sm_70, got $BASE_ARCH"
read -r -a ADAPTERS <<<"${TE3NN_BENCH_ADAPTERS:-luna oeq}"
WITH_LUNA=0
WITH_OEQ=0
for adapter in "${ADAPTERS[@]}"; do
  case "$adapter" in
    luna) WITH_LUNA=1 ;;
    oeq) WITH_OEQ=1 ;;
    none) ;;
    *) fail "TE3NN_BENCH_ADAPTERS takes luna, oeq or none; got $adapter" ;;
  esac
done
ENV_DIR=${TE3NN_BENCH_ENV:-$TE3NN_ROOT/validation/env/te3nn-bench-$CUDA_TAG}
ENV_DIR=$(realpath -m -- "$ENV_DIR")
CUDA_HOME=${CUDA_HOME:-/data/app/cuda/12.8}
GCC_HOME=${GCC_HOME:-/data/app/gcc/10.5.0}
export CUDA_HOME
export PATH="$GCC_HOME/bin:$CUDA_HOME/bin:$PATH"
# scikit-build-core otherwise inherits the compiler that built Python, which may be absent on this machine.
if [[ -x "$GCC_HOME/bin/gcc" && -x "$GCC_HOME/bin/g++" ]]; then
  export CC="${CC:-$GCC_HOME/bin/gcc}"
  export CXX="${CXX:-$GCC_HOME/bin/g++}"
fi

# The overlay directory is created, and possibly removed, by this script: never a directory that is, or contains, the
# filesystem root, $HOME, this checkout or the base environment.
for protected in / "${HOME:-/}" "$TE3NN_ROOT" "$BASE_ENV" "${SPINGNN_ROOT:-/}"; do
  protected=$(realpath -m -- "$protected")
  if [[ "$ENV_DIR" == "$protected" || "$protected" == "$ENV_DIR"/* ]]; then
    fail "refusing TE3NN_BENCH_ENV=$ENV_DIR: it is or contains $protected"
  fi
done

# Pinned artifacts (PyPI sha256, verified 2026-11-12). openequivariance 0.7.0 publishes only an sdist.
REQUIREMENTS=""
if ((WITH_LUNA)); then
  REQUIREMENTS+="LunaEquivariance==0.2.0 --hash=sha256:dc3b9a93e9876eecfa5f87cb2ad979d0c09a2e030041f7fdfbfa08f4e9da6b17"$'\n'
fi
if ((WITH_OEQ)); then
  REQUIREMENTS+="openequivariance==0.7.0 --hash=sha256:ee525af8c9ab157e65abdeb3daa14e0e395d7a0f1043ffe0a2e11a2c5f6d0268"$'\n'
fi
if ((WITH_LUNA || WITH_OEQ)); then
  REQUIREMENTS+="ninja==1.13.2 --hash=sha256:65a24341b5ac09fcadcc37082660be40a94174e51a937fabf6e2cae26225fa2c --hash=sha256:525bfa3fc88aa30a4467df270fd5be6f9fcae8061d54d4df74ea1dc5abd5a975"$'\n'
  REQUIREMENTS+="pybind11==3.1.0 --hash=sha256:b8488090f8acffbcb6b5d6a85571a6827a0a2981ffb75e5a0b27b87c4a6b7dd0 --hash=sha256:a1cc06b524ab3edca51f8ad3895f9c4fa20b8b19283173dff4ae781449dc9639"$'\n'
fi

echo "SETUP_STEP base $BASE_PY (torch $BASE_TORCH, CUDA $BASE_CUDA${BASE_ARCH:+, $BASE_ARCH})"
BASE_SITE=$(BASE_TORCH="$BASE_TORCH" BASE_CUDA="$BASE_CUDA" BASE_ARCH="$BASE_ARCH" "$BASE_PY" - <<'PY'
import os
import sys
import sysconfig

import torch

assert sys.version_info[:2] == (3, 10), sys.version
assert torch.__version__ == os.environ["BASE_TORCH"], "torch {} (expected {})".format(torch.__version__, os.environ["BASE_TORCH"])
assert torch.version.cuda == os.environ["BASE_CUDA"], "CUDA {} (expected {})".format(torch.version.cuda, os.environ["BASE_CUDA"])
archs = (torch._C._cuda_getArchFlags() or "").split()  # compile-time list; needs no GPU, unlike get_arch_list()
wanted = os.environ["BASE_ARCH"]
assert not wanted or wanted in archs, "torch {} was built for {}, not {}".format(torch.__version__, " ".join(archs), wanted)
print(sysconfig.get_paths()["purelib"])
PY
) || fail "the base environment is not the expected Python 3.10 / torch $BASE_TORCH stack (see the assertion above)"
[[ -d "$BASE_SITE" ]] || fail "base site-packages not found: $BASE_SITE"

if [[ -e "$ENV_DIR" || -L "$ENV_DIR" ]]; then
  [[ "${TE3NN_BENCH_ENV_REBUILD:-0}" == "1" ]] || fail "$ENV_DIR already exists; set TE3NN_BENCH_ENV_REBUILD=1 to rebuild it"
  [[ -d "$ENV_DIR" && ! -L "$ENV_DIR" ]] || fail "refusing to remove $ENV_DIR: not a plain directory"
  [[ -f "$ENV_DIR/$MARKER" ]] || fail "refusing to remove $ENV_DIR: no $MARKER, so setup_env.sh did not create it"
  [[ "$(head -n 2 "$ENV_DIR/$MARKER")" == "te3nn-bench-overlay"$'\n'"$ENV_DIR" ]] ||
    fail "refusing to remove $ENV_DIR: its $MARKER names another directory"
  echo "SETUP_STEP rebuild removing $ENV_DIR"
  rm -rf -- "$ENV_DIR"
fi
# validation/ holds environments, frozen trees and results; it ignores itself in git.
if [[ "$ENV_DIR" == "$TE3NN_ROOT/validation/"* ]]; then
  mkdir -p "$TE3NN_ROOT/validation"
  [[ -f "$TE3NN_ROOT/validation/.gitignore" ]] || printf '*\n' >"$TE3NN_ROOT/validation/.gitignore"
fi
mkdir -p -- "$(dirname -- "$ENV_DIR")"
mkdir -- "$ENV_DIR"
printf 'te3nn-bench-overlay\n%s\ncreated %s by benchmarks/cluster/setup_env.sh\n' "$ENV_DIR" "$(date -u +%FT%TZ)" \
  >"$ENV_DIR/$MARKER"

echo "SETUP_STEP venv $ENV_DIR"
"$BASE_PY" -m venv "$ENV_DIR"
mkdir -p "$TE3NN_ROOT/validation/results"
[[ -f "$TE3NN_ROOT/validation/.gitignore" ]] || printf '*\n' >"$TE3NN_ROOT/validation/.gitignore"
PY="$ENV_DIR/bin/python"
SITE=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
# .pth files are processed alphabetically: the checkout first, then the base environment (with its own .pth files).
printf '%s\n' "$TE3NN_ROOT" >"$SITE/00-te3nn-checkout.pth"
printf 'import site; site.addsitedir(%s)\n' "$("$PY" -c 'import sys; print(repr(sys.argv[1]))' "$BASE_SITE")" \
  >"$SITE/zz-spingnn-base.pth"

CONSTRAINTS="$ENV_DIR/te3nn-constraints.txt"
printf 'e3nn==0.5.0+spin\n' >"$CONSTRAINTS"
printf '%s' "$REQUIREMENTS" >"$ENV_DIR/te3nn-bench-requirements.txt"
WHEELHOUSE="$ENV_DIR/wheelhouse"
mkdir -p "$WHEELHOUSE"
unset PIP_CONSTRAINT PIP_REQUIRE_VIRTUALENV

echo "SETUP_STEP pip (the version SpinGNN's install_gpu_env.sh pins)"
"$PY" -m pip install --upgrade pip==26.2.1
if [[ -n "$REQUIREMENTS" ]]; then
  echo "SETUP_STEP download (hash-checked, --no-deps)"
  "$PY" -m pip download --no-deps --require-hashes -r "$ENV_DIR/te3nn-bench-requirements.txt" -d "$WHEELHOUSE"
  packages=(ninja==1.13.2 pybind11==3.1.0)
  if ((WITH_OEQ)); then
    echo "SETUP_STEP build the openequivariance 0.7.0 wheel (CUDA_HOME=$CUDA_HOME)"
    # The constraint also reaches the isolated build environment, so no build step can pull upstream e3nn either.
    CUDAToolkit_ROOT="$CUDA_HOME" PIP_CONSTRAINT="$CONSTRAINTS" \
      "$PY" -m pip wheel --no-deps -w "$WHEELHOUSE" "$WHEELHOUSE/openequivariance-0.7.0.tar.gz"
    packages+=(openequivariance==0.7.0)
  fi
  if ((WITH_LUNA)); then
    packages+=(LunaEquivariance==0.2.0)
  fi
  echo "SETUP_STEP install (--no-deps, offline from the wheelhouse): ${packages[*]}"
  # A base site-package can satisfy pip without placing its executable (e.g. ninja) on the job's overlay PATH.
  "$PY" -m pip install --ignore-installed --no-deps --no-index --find-links "$WHEELHOUSE" -c "$CONSTRAINTS" "${packages[@]}"
else
  echo "SETUP_STEP no external libraries (TE3NN_BENCH_ADAPTERS=none)"
fi

echo "SETUP_STEP verify"
TE3NN_ROOT="$TE3NN_ROOT" ENV_DIR="$ENV_DIR" BASE_ENV="$BASE_ENV" WHEELHOUSE="$WHEELHOUSE" BASE_TORCH="$BASE_TORCH" \
  WITH_LUNA="$WITH_LUNA" WITH_OEQ="$WITH_OEQ" "$PY" - <<'PY'
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from importlib import metadata

import torch

root = Path(os.environ["TE3NN_ROOT"]).resolve()
pkg = "te3nn" if (root / "te3nn" / "__init__.py").is_file() else "e3nn"
mod = importlib.import_module(pkg)
location = Path(mod.__file__).resolve()
if pkg == "te3nn":
    assert mod.__version__ == "2.0.0", mod.__version__
else:
    assert mod.__version__.endswith("+spin"), "e3nn {} is not T-e3nn".format(mod.__version__)
    assert mod.__version__ == "0.5.0+spin", mod.__version__
# Exactly the checkout's package: an installed copy in the overlay must not shadow the checkout.
assert location == root / pkg / "__init__.py", "{} imported from {}, not from the checkout {}".format(pkg, location, root)
assert torch.__version__ == os.environ["BASE_TORCH"], torch.__version__
importlib.import_module(pkg + ".kernels")  # T-e3nn v2 (P1+) kernel layer, needed by the adapters
expected = {}
if os.environ["WITH_LUNA"] == "1":
    expected["LunaEquivariance"] = "0.2.0"
if os.environ["WITH_OEQ"] == "1":
    expected["openequivariance"] = "0.7.0"
helpers = ("jinja2", "numpy", "packaging", "typing_extensions")
if expected:
    expected.update(ninja="1.13.2", pybind11="3.1.0")
    helpers += ("ninja", "pybind11")
versions = {name: metadata.version(name) for name in expected}
assert versions == expected, versions
for name in helpers:
    importlib.import_module(name)
ninja_executable = None
if "ninja" in expected:
    ninja_executable = Path(sys.executable).with_name("ninja")
    assert os.access(ninja_executable, os.X_OK), "Ninja executable missing from the overlay: {}".format(ninja_executable)
precompiled = None
if "openequivariance" in expected:
    extlib = Path(metadata.distribution("openequivariance").locate_file("openequivariance/_torch/extlib"))
    precompiled = sorted(p.name for p in extlib.glob("*.so"))


def git(*args):
    return subprocess.check_output(["git", "-C", str(root)] + list(args), text=True).strip()


def nvcc():
    try:
        out = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=60).stdout
    except OSError:
        return None
    lines = [line for line in out.splitlines() if "release" in line]
    return lines[-1].strip() if lines else None


wheels = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(os.environ["WHEELHOUSE"]).iterdir())}
try:
    triton = metadata.version("triton")
except metadata.PackageNotFoundError:
    triton = None
manifest = {
    "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "overlay": os.environ["ENV_DIR"],
    "base_environment": os.environ["BASE_ENV"],
    "python": sys.version,
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "torch_arch_flags": (torch._C._cuda_getArchFlags() or "").split(),
    "e3nn": {"version": mod.__version__, "file": str(location)},
    "te3nn_checkout": {"root": str(root), "head": git("rev-parse", "HEAD"), "dirty": git("status", "--porcelain").splitlines()},
    "adapters": sorted(expected),
    "versions": versions,
    "ninja_executable": str(ninja_executable) if ninja_executable else None,
    "triton": triton,
    "oeq_precompiled_extension": precompiled,
    "nvcc": nvcc(),
    "wheelhouse_sha256": wheels,
}
path = Path(os.environ["ENV_DIR"]) / "te3nn-bench-env.json"
path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
print("ENV_OK", path)
print(pkg, mod.__version__, location)
print("torch", torch.__version__, "arch", " ".join(manifest["torch_arch_flags"]))
print("versions", versions, "oeq_precompiled_extension", precompiled or "none (JIT on first import)")
PY
echo "SETUP_ENV_OK env=$ENV_DIR"
