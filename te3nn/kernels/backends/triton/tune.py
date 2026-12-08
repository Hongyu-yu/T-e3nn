r"""On-device autotuner of the Triton S-form kernel tiles (v2 P3a), with numerical validation and a persistent cache.

**What is tuned.** The tile ``(BE, BU, num_warps)`` of every *launch unit* of an operator (``"a"``, ``"b"``, ``"cd"``):
a merged target class or a group (`te3nn.kernels.backends.triton.merged.launch_units`), identified by
`te3nn.kernels.backends.triton.launch.unit_key` (operator, dtype, non-zero pattern of its body, ``U``), for one problem,
device, dtype and E / N bucket (``e<ceil log2 E>n<ceil log2 N>``). Tiles only change the scheduling; the selected
tiles enter the variant string (``tune=`` field, `te3nn.kernels.backends.triton.launch.variant`), so compile caches never
mix tuned and untuned kernels, and `describe` reports them.

**Procedure** (`tune_problem`), per operator, unit by unit in launch order (coordinate descent; the other units keep
their current tiles), on synthetic inputs of the bucket's sizes (seeded random graph and features):

1. *candidates* (`candidates`): the device default first, then ``BE`` in {8, 16, 32, 64, 128}, ``BU`` in
   ``next_pow2(U)``, its half and quarter (CD requires ``BE * BU <= 1024``) and
   ``num_warps`` in {1, 2, 4, 8}, statically pruned (every thread holds at least one element, at most twice the
   architecture's elements-per-thread budget, ``BE`` at most twice the mean degree for A / B), nearest first, at most
   ``limit``;
2. *compile and prune*: the operator runs once with the candidate (compiling it); a compile or resource error rejects
   it, and so do register spills (``n_spills > 0`` of the compiled kernel, `compiled_stats`);
3. *validate*: every output against the output of the default configuration: float64 relative error (max-norm) at most
   1e-12, float32 within the repository tolerance ``rtol=1.3e-6, atol=1e-5`` on outputs scaled to unit max-norm. A
   rejected candidate is logged with its reason (`TuneResult.trials`);
4. *time*: CUDA events around the whole operator after a cache flush, median of ``reps`` runs (``timer`` may be
   injected); the fastest candidate replaces the current tile only if it is faster by more than ``margin``; ties go to
   the earlier candidate (the default first), so the selection is a deterministic function of the measured times.

The combined selection is validated once more against the defaults. Nothing is tuned while tracing (torch.compile /
torch.export: the cached selection, or the defaults, are used) or during CUDA graph capture.

**Cache.** JSON files in ``$TE3NN_TUNE_DIR`` (default ``~/.cache/te3nn/tune``; mode 0700, owner checked; atomic writes
merged under a file lock), one file per environment: code generation and merged-template versions, the tile tables,
T-e3nn, triton, torch, CUDA / HIP versions, device name and capability (any change selects another file: stale
results are never used). Entries are keyed by the problem's *structure* (`structure_key`: the launch tables and the
non-zero patterns of the bodies, independent of path weights, edge scale and irrep labels, which only change constants;
the exact IR key is recorded), the dtype and the bucket. While tracing (sizes may be symbolic) the entry of the
largest cached E bucket is used. `export_cache` / `import_cache` copy entries between machines.

**Modes** (``TE3NN_TRITON_AUTOTUNE``): ``cache`` (default): use a cached selection, else the architecture defaults,
never tune at run time; ``1``: also tune at the first eager use of a (problem, device, dtype, bucket) without a cached
selection, and store it; ``0``: ignore the cache (architecture defaults). A problem with a configuration of its own
(`te3nn.kernels.backends.triton.launch.set_config` with block sizes) is never tuned.

**CLI.** ``python -m te3nn.kernels.backends.triton.tune tune --layers 2 --nf 16 --lmax 2 --edges 3408 --nodes 128``
pre-tunes SpinGNN convolutions (or the problem strings of ``--problem-file``) and prints the selections;
``show``, ``path``, ``export FILE`` and ``import FILE`` inspect and copy the cache.
"""
import argparse
import contextlib
import datetime
import hashlib
import json
import logging
import math
import operator
import os
import re
import stat
import statistics
import sys
import tempfile
import threading
import time
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

from ... import ops as _registry
from ...graph import Graph
from ...ir import TPProblemIR
from . import arch, codegen, launch

__all__ = [
    "MODE_ENV",
    "DIR_ENV",
    "mode",
    "tune_dir",
    "bucket",
    "structure_key",
    "env_info",
    "candidates",
    "launch_units",
    "validate",
    "CudaTimer",
    "WallTimer",
    "compiled_stats",
    "Trial",
    "TuneResult",
    "tune_problem",
    "lookup",
    "tuned_variant",
    "describe",
    "resolved_configs",
    "cache_path",
    "export_cache",
    "import_cache",
    "reset",
    "spingnn_problem",
    "main",
]

logger = logging.getLogger(__name__)

MODE_ENV = "TE3NN_TRITON_AUTOTUNE"
DIR_ENV = "TE3NN_TUNE_DIR"
FORMAT = "te3nn-triton-tune/4"
BUNDLE_FORMAT = "te3nn-triton-tune-bundle/1"
FP64_RTOL = 1e-12
FP32_RTOL, FP32_ATOL = 1.3e-6, 1e-5  # the repository's float32 tolerance
BLOCK_EDGES = (8, 16, 32, 64, 128)
WARPS = (1, 2, 4, 8)
DEFAULT_REPS = 20
DEFAULT_WARMUP = 3
DEFAULT_MARGIN = 0.02
DEFAULT_LIMIT = 24
OPS = ("a", "b", "cd")

EPOCH = {"n": 0}  # bumped whenever cached selections change (eager variants are recomputed; compiled code guards on it)

# A runner must see in-process environment edits as well as explicit reset().
# On POSIX os.environb exposes the same backing mapping as os.environ. Read
# the two encoded keys directly to avoid re-encoding names and decoding values
# (or constructing KeyError for unset keys) on every GPU submission.
_environ = getattr(getattr(os, "environb", None), "_data", None)
if isinstance(_environ, dict):
    _env_get = _environ.get
    _env_keys = tuple(os.fsencode(key) for key in (MODE_ENV, DIR_ENV, "TRITON_INTERPRET", launch.ALLOW_SM70_ENV))
else:
    _env_get = os.environ.get
    _env_keys = MODE_ENV, DIR_ENV, "TRITON_INTERPRET", launch.ALLOW_SM70_ENV


_MODE_KEY, _DIR_KEY, _INTERPRET_KEY, _SM70_KEY = _env_keys
_LOCK = threading.RLock()
_WARNED = set()
_STRUCTURES: Dict[tuple, str] = {}
_VARIANTS: Dict[tuple, str] = {}
_FILES: Dict[str, Tuple[Tuple[int, int], dict]] = {}  # path -> ((mtime_ns, size), parsed file)
_TUNING = set()
_FAILED = set()  # (problem, device, dtype, bucket) whose tuning failed in this process: not retried


def _warn_once(key, message: str, *args) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(message, *args)


def _constant_result(fn):
    compiler = getattr(torch, "compiler", None)
    decorator = getattr(compiler, "assume_constant_result", None)
    return fn if decorator is None else decorator(fn)


# ---------------------------------------------------------------------------------------------------------------------
# modes, keys and environment


def mode() -> str:
    """``"cache"`` (default), ``"1"`` (tune at first use) or ``"0"`` (ignore the cache), from ``TE3NN_TRITON_AUTOTUNE``."""
    value = os.environ.get(MODE_ENV, "").strip().lower()
    if value in ("", "cache"):
        return "cache"
    if value in ("1", "on", "true", "yes", "tune"):
        return "1"
    if value in ("0", "off", "false", "no"):
        return "0"
    _warn_once(("mode", value), "te3nn: %s=%r is not one of cache, 1, 0; using cache", MODE_ENV, value)
    return "cache"


def tune_dir() -> str:
    """Directory of the tuning cache: ``$TE3NN_TUNE_DIR`` or ``~/.cache/te3nn/tune``."""
    path = os.environ.get(DIR_ENV)
    if not path:
        path = os.path.join(os.path.expanduser("~"), ".cache", "te3nn", "tune")
    return path


def _ceil_log2(n: int) -> int:
    return max(0, int(n) - 1).bit_length()


def bucket(num_edges, num_nodes) -> Optional[str]:
    """``"e<ceil log2 E>n<ceil log2 N>"`` (E = 3408, N = 128: ``"e12n7"``); ``None`` if a size is unknown (< 0)."""
    if num_edges is None or num_nodes is None or num_edges < 0 or num_nodes < 0:
        return None
    return f"e{_ceil_log2(num_edges)}n{_ceil_log2(num_nodes)}"


def _bucket_edges(name: str) -> int:
    found = re.match(r"^e(\d+)n(\d+)$", name)
    return int(found.group(1)) if found else -1


def _forget(key: str) -> None:
    """Eviction hook of the problem registry: drop the memoized structure keys and variants of problem ``key``."""
    with _LOCK:
        for memo in [m for m in _STRUCTURES if m[0] == key]:
            _STRUCTURES.pop(memo, None)
        for memo in [m for m in _VARIANTS if m[0] == key]:
            _VARIANTS.pop(memo, None)


_registry.add_eviction_hook(_forget)


def _get_plan(problem) -> "launch.Plan":
    if isinstance(problem, launch.Plan):
        return problem
    return launch.get_plan(problem)


def structure_key(problem, variant: Optional[str] = None) -> str:
    """sha256 (24 hex digits) of what determines the launches of a problem under ``variant``'s merge policy (default:
    its current base variant): its dimensions, the launch tables (path and section offsets, merged class sections),
    per group the non-zero pattern of its body, ``U``, the coefficient mode and the zero-fill flags, and the merge
    policy with the launch units it yields (merged and per-group kernels never share tuned tiles); not the values of
    the constants (path weights, edge scale) nor the irrep labels, which do not change the scheduling."""
    from . import merged

    plan = _get_plan(problem)
    variant = launch.variant(plan.key) if variant is None else variant
    policy = merged.parse_merge(variant)
    config = launch.parse_variant(variant)
    schedule = (config.arch, config.num_stages, config.node_group_budget, config.node_coalesced, config.cd_static)
    memo = (plan.key, tuple(policy), schedule)
    found = _STRUCTURES.get(memo)
    if found is None:
        ir = plan.ir
        parts = [
            "structure/4",
            repr(tuple(policy)),
            repr(schedule),
            repr((ir.dim_in1, ir.dim_in2, ir.dim_out, ir.weight_numel)),
            repr(tuple(plan.itab)),
            repr(sorted(plan.zero_init.items())),
        ]
        for gp in plan.groups:
            parts.append(repr((launch._pattern_key(gp.body), gp.mul, gp.path_coef, sorted(gp.sections.items()))))
        if plan.supported:
            for op in OPS:
                units = [(label, launch._pattern_key(body), mul) for label, body, mul in _labelled_units(plan, op, variant)]
                parts.append(repr((op, units)))
            if config.cd_static is not False:
                static_units = [
                    (source.mul, source.num_packs, launch._pattern_key(source.body)) for source in plan.static_cd_sources()
                ]
                parts.append(repr(("static-cd", static_units)))
        found = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]
        with _LOCK:
            _STRUCTURES[memo] = found
    return found


def env_info(profile: arch.ArchProfile) -> Dict[str, str]:
    """The environment a cache file belongs to (any difference: another file)."""
    try:
        import triton

        triton_version = str(triton.__version__)
    except ImportError:  # pragma: no cover - the backend needs triton
        triton_version = "none"
    from te3nn import __version__ as te3nn_version

    hip = getattr(torch.version, "hip", None)
    runtime = f"hip {hip}" if hip else f"cuda {getattr(torch.version, 'cuda', None)}"
    capability = "" if profile.capability is None else f"{profile.capability[0]}.{profile.capability[1]}"
    return {
        "codegen": codegen.CODEGEN_VERSION,
        "merged": str(getattr(codegen, "MERGED_VERSION", "")),
        "tiles": launch._policy_digest(profile.tile_class),
        "te3nn": str(te3nn_version),
        "triton": triton_version,
        "torch": str(torch.__version__),
        "runtime": runtime,
        "device": str(profile.device_name or profile.name),
        "arch": profile.name,
        "capability": capability,
    }


def _env_hash(env: Dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(env, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def cache_path(profile: arch.ArchProfile, directory: Optional[str] = None) -> str:
    """The cache file of the environment of ``profile``: ``<dir>/triton-tiles-<env hash>.json``."""
    directory = tune_dir() if directory is None else directory
    return os.path.join(directory, f"triton-tiles-{_env_hash(env_info(profile))}.json")


def _entry_key(structure: str, dtype_name: str, bucket_name: str) -> str:
    return f"{structure}|{dtype_name}|{bucket_name}"


def _dtype_name(dtype) -> str:
    return str(dtype).replace("torch.", "")


def _dtype(name: str) -> torch.dtype:
    dtype = {"float32": torch.float32, "float64": torch.float64}.get(_dtype_name(name))
    if dtype is None:
        raise ValueError(f"the Triton kernels are tuned for float32 and float64, got {name!r}")
    return dtype


# ---------------------------------------------------------------------------------------------------------------------
# the persistent cache


def _usable_dir(directory: str) -> bool:
    usable, reason = codegen._private_dir(directory, strict=False)  # mode 0700, owner checked, no foreign symlinks
    if not usable:
        _warn_once(("dir", directory), "te3nn: the tuning cache %s is not usable (%s); nothing is stored", directory, reason)
    return usable


@contextlib.contextmanager
def _file_lock(directory: str):
    """Exclusive advisory lock of the cache directory (POSIX ``flock``; no lock elsewhere)."""
    try:
        import fcntl
    except ImportError:  # pragma: no cover - not POSIX
        yield
        return
    fd = os.open(os.path.join(directory, ".lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _atomic_write(path: str, data: dict) -> None:
    directory = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(prefix=".triton-tiles.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, sort_keys=True)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _valid_tile(tile) -> bool:
    return (
        isinstance(tile, (list, tuple))
        and len(tile) == 3
        and all(launch._is_pow2(v) and v <= bound for v, bound in zip(tile, launch._TUNE_BOUNDS))
        and tile[0] * tile[1] <= launch._TUNE_MAX_ELEMENTS
    )


def _clean_entry(entry) -> Optional[dict]:
    """The entry with its tile maps validated (unit keys and powers of two), or ``None`` if it is malformed."""
    if not isinstance(entry, dict) or not isinstance(entry.get("selected"), dict):
        return None
    out = dict(entry)
    for field in ("selected", "default"):
        tiles = entry.get(field, {})
        if not isinstance(tiles, dict):
            return None
        for unit, tile in tiles.items():
            if not (isinstance(unit, str) and launch._UNIT.match(unit) and _valid_tile(tile)):
                return None
        out[field] = {unit: tuple(int(v) for v in tile) for unit, tile in tiles.items()}
    return out


def _parse_file(data) -> Optional[dict]:
    if not isinstance(data, dict) or data.get("format") != FORMAT or not isinstance(data.get("env"), dict):
        return None
    entries = data.get("entries")
    if not isinstance(entries, dict):
        return None
    clean = {}
    for key, entry in entries.items():
        entry = _clean_entry(entry)
        if isinstance(key, str) and entry is not None:
            clean[key] = entry
    return {"format": FORMAT, "env": {str(k): str(v) for k, v in data["env"].items()}, "entries": clean}


def _trusted(path: str, st) -> bool:
    """A cache file is read only if it and its directory belong to this user and others cannot write them (POSIX;
    group-writable is accepted for umask 002 sites). Read-only check: nothing is created or changed."""
    if os.name == "nt" or not hasattr(os, "getuid"):
        return True
    try:
        parent = os.stat(os.path.dirname(path) or ".")
    except OSError:
        return False
    for item, what in ((st, "file"), (parent, "directory")):
        if item.st_uid != os.getuid() or item.st_mode & stat.S_IWOTH:
            _warn_once(
                ("trust", path),
                "te3nn: ignoring the tuning cache %s: its %s belongs to another user or is world-writable",
                path,
                what,
            )
            return False
    return True


# anything a damaged or hostile cache file can raise while it is decoded (deep nesting: RecursionError)
_DECODE_ERRORS = (OSError, ValueError, UnicodeError, RecursionError, TypeError, AttributeError, KeyError)


def _read(path: str) -> Optional[dict]:
    """The parsed cache file at ``path`` (re-read when it changes on disk), ``None`` if missing, malformed or not
    trusted (`_trusted`). Never writes: lookups (modes ``cache`` and ``1``) leave the tuning directory untouched."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode) or not _trusted(path, st):
        return None
    stamp = (st.st_mtime_ns, st.st_size)
    found = _FILES.get(path)
    if found is not None and found[0] == stamp:
        return found[1]
    try:
        with open(path, "r", encoding="utf-8") as f:
            parsed = _parse_file(json.load(f))
    except _DECODE_ERRORS as e:
        _warn_once(("read", path, stamp), "te3nn: ignoring the unreadable tuning cache %s (%s)", path, e)
        parsed = None
    if parsed is None:
        _warn_once(("format", path, stamp), "te3nn: ignoring the malformed tuning cache %s", path)
        return None
    with _LOCK:
        _FILES[path] = (stamp, parsed)
    return parsed


def _store(profile: arch.ArchProfile, entries: Dict[str, dict], env: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Merge ``entries`` into the cache file of ``profile``'s environment (or of ``env``); returns its path."""
    directory = tune_dir()
    if not _usable_dir(directory):
        return None
    env = env_info(profile) if env is None else env
    path = os.path.join(directory, f"triton-tiles-{_env_hash(env)}.json")
    with _LOCK, _file_lock(directory):
        current = None
        try:
            with open(path, "r", encoding="utf-8") as f:
                current = _parse_file(json.load(f))
        except _DECODE_ERRORS:
            current = None
        if current is None or current["env"] != env:
            current = {"format": FORMAT, "env": dict(env), "entries": {}}
        current["entries"].update(entries)
        serial = dict(current)
        serial["entries"] = {
            key: dict(entry, **{f: {u: list(t) for u, t in entry.get(f, {}).items()} for f in ("selected", "default")})
            for key, entry in current["entries"].items()
        }
        _atomic_write(path, serial)
        _FILES.pop(path, None)
        EPOCH["n"] += 1
    return path


def reset() -> None:
    """Forget the in-memory state (parsed cache files, memoized variants); the next lookups read the cache again."""
    with _LOCK:
        _FILES.clear()
        _VARIANTS.clear()
        _STRUCTURES.clear()
        _FAILED.clear()
        EPOCH["n"] += 1


def lookup(problem, device, dtype, num_edges=None, num_nodes=None, profile: Optional[arch.ArchProfile] = None, variant=None):
    """The cached selection ``{unit key: (BE, BU, num_warps)}`` of ``problem`` on ``device`` for ``dtype`` and the
    bucket of ``num_edges`` / ``num_nodes`` (unknown sizes: the entry of the largest E bucket), or ``None``."""
    profile = arch.profile_for_device(device) if profile is None else profile
    data = _read(cache_path(profile))
    if data is None or data["env"] != env_info(profile):
        return None
    prefix = f"{structure_key(problem, variant)}|{_dtype_name(dtype)}|"
    name = bucket(-1 if num_edges is None else num_edges, -1 if num_nodes is None else num_nodes)
    if name is not None:
        entry = data["entries"].get(prefix + name)
    else:
        keys = sorted((k for k in data["entries"] if k.startswith(prefix)), key=lambda k: (_bucket_edges(k[len(prefix) :]), k))
        entry = data["entries"][keys[-1]] if keys else None
    return None if entry is None else dict(entry["selected"])


def export_cache(path: str, all_environments: bool = False, profile: Optional[arch.ArchProfile] = None) -> int:
    """Write the cache of this device's environment (``all_environments``: every cache file) as one bundle file;
    returns the number of entries written."""
    directory = tune_dir()
    files = []
    names = sorted(os.listdir(directory)) if os.path.isdir(directory) else []
    wanted = None if all_environments else os.path.basename(cache_path(profile or arch.profile_for_device("cuda")))
    for name in names:
        if not (name.startswith("triton-tiles-") and name.endswith(".json")) or (wanted is not None and name != wanted):
            continue
        data = _read(os.path.join(directory, name))
        if data is not None:
            files.append(data)
    bundle = {
        "format": BUNDLE_FORMAT,
        "files": [
            dict(
                f,
                entries={
                    k: dict(e, **{g: {u: list(t) for u, t in e.get(g, {}).items()} for g in ("selected", "default")})
                    for k, e in f["entries"].items()
                },
            )
            for f in files
        ],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=1, sort_keys=True)
        f.write("\n")
    return sum(len(f["entries"]) for f in files)


def import_cache(path: str) -> int:
    """Merge a bundle (`export_cache`) or a single cache file into the local cache; every entry is validated (malformed
    ones are skipped). Returns the number of entries imported."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    files = data.get("files") if isinstance(data, dict) and data.get("format") == BUNDLE_FORMAT else [data]
    count = 0
    for item in files if isinstance(files, list) else []:
        parsed = _parse_file(item)
        if parsed is None:
            logger.warning("te3nn: skipping a malformed tuning cache file in %s", path)
            continue
        if parsed["entries"] and _store(arch.generic_profile(), parsed["entries"], env=parsed["env"]) is not None:
            count += len(parsed["entries"])
    return count


# ---------------------------------------------------------------------------------------------------------------------
# candidates, launch units, validation, timing


def launch_units(plan, op: str, variant: str, dtype=None, device=None) -> List[Tuple[codegen.Body, int]]:
    """``[(body, U)]`` of the launches of ``op`` under the merge policy of ``variant``, in launch order (the envelope
    body of a merged class, the body of a group), as the launch layer sizes their tiles."""
    return [(body, mul) for _, body, mul, _ in _launch_descriptors(plan, op, variant, dtype, device)]


def _log2(n: int) -> int:
    return int(n).bit_length() - 1


def candidates(
    op: str,
    dtype: torch.dtype,
    body: codegen.Body,
    mul: int,
    profile: Optional[arch.ArchProfile] = None,
    default: Optional[Tuple[int, int, int]] = None,
    avg_degree: Optional[float] = None,
    limit: int = DEFAULT_LIMIT,
) -> List[Tuple[int, int, int]]:
    """Tiles to try for one launch unit, the ``default`` (the architecture's) first, then the others nearest first
    (sum of the log2 distances of ``BE``, ``BU`` and ``num_warps``), at most ``limit`` in total. See the module
    docstring for the candidate space and the static pruning."""
    profile = arch.generic_profile() if profile is None else profile
    tile_class = profile.tile_class
    if default is None:
        default = launch.tiles(op, dtype, body, mul, launch.TritonConfig(), tile_class)
    edge = op == "cd"
    channel_field = "cd_block_channels" if edge else "block_channels"
    full = launch._next_pow2(mul)
    budget = launch._budget("edge" if edge else "node", dtype, body, launch._policy(tile_class))
    max_elements = 2 * max(budget, 1)
    channel_options = {c for c in (full, full // 2, full // 4) if c >= min(full, 8)} | {default[1]}
    edge_cap = None
    if avg_degree is not None and not edge:
        edge_cap = max(8, 2 * launch._next_pow2(int(math.ceil(max(1.0, avg_degree)))))
    found = set()
    for bu in sorted(channel_options):
        for be in sorted(set(BLOCK_EDGES) | {default[0]}):
            if edge and be * bu > launch._MAX_EDGE_TILE:
                continue
            if edge_cap is not None and be > edge_cap:
                continue
            for warps in WARPS:
                threads = profile.warp_size * warps
                if be * bu < threads or be * bu > max_elements * threads:
                    continue
                config = launch.TritonConfig(block_edges=be, num_warps=warps, **{channel_field: bu})
                found.add(launch.tiles(op, dtype, body, mul, config, tile_class))
    found.discard(tuple(default))

    def distance(tile):
        return sum(abs(_log2(a) - _log2(b)) for a, b in zip(tile, default))

    ordered = sorted(found, key=lambda tile: (distance(tile), tile))
    return [tuple(default)] + ordered[: max(0, limit - 1)]


def _relerr(a: torch.Tensor, b: torch.Tensor) -> float:
    scale = b.abs().max().item() if b.numel() else 0.0
    diff = (a - b).abs().max().item() if a.numel() else 0.0
    return diff / scale if scale > 0 else diff


def validate(outputs, reference, dtype) -> Tuple[bool, float]:
    """``(passed, worst ratio to the tolerance)`` of ``outputs`` against the ``reference`` outputs: float64 relative
    error (max-norm) <= 1e-12; float32 ``|a - r| <= atol s + rtol |r|`` elementwise with the repository tolerance
    (``rtol=1.3e-6, atol=1e-5``) and ``s = max(1, max |r|)`` (the tolerance of outputs scaled to unit max-norm).
    Shape, dtype or finiteness differences fail."""
    worst = 0.0
    for a, b in zip(outputs, reference):
        if a is None or b is None:
            if a is not b:
                return False, math.inf
            continue
        if a.shape != b.shape or a.dtype != b.dtype:
            return False, math.inf
        a64, b64 = a.detach().double(), b.detach().double()
        if not torch.equal(torch.isfinite(a64), torch.isfinite(b64)):
            return False, math.inf
        finite = torch.isfinite(b64)
        a64, b64 = a64[finite], b64[finite]
        if not b64.numel():
            continue
        if dtype == torch.float64:
            worst = max(worst, _relerr(a64, b64) / FP64_RTOL)
        else:
            scale = max(1.0, b64.abs().max().item())
            bound = FP32_ATOL * scale + FP32_RTOL * b64.abs()
            worst = max(worst, ((a64 - b64).abs() / bound).max().item())
    return worst <= 1.0, worst


class CudaTimer:
    """Median GPU time of a callable (seconds): ``warmup`` calls, then ``reps`` calls, each after a flush of the L2
    cache (a write of ``flush_bytes``, by default twice the L2 size and at least 256 MB as in ``triton.testing``, which
    also keeps the GPU busy while the timed launches are queued, so host overheads are not measured) between two CUDA
    events."""

    def __init__(self, reps: int = DEFAULT_REPS, warmup: int = DEFAULT_WARMUP, flush_bytes: Optional[int] = None):
        self.reps, self.warmup, self.flush_bytes = int(reps), int(warmup), flush_bytes
        self._flush = None

    def __call__(self, fn: Callable[[], object], trial=None) -> float:
        if self._flush is None:
            size = self.flush_bytes
            if size is None:
                l2 = arch.profile_for_device(torch.device("cuda", torch.cuda.current_device())).l2_bytes or 0
                size = max(256 << 20, 2 * l2)
            self._flush = torch.empty(size // 4, dtype=torch.int32, device="cuda")
        for _ in range(self.warmup):
            fn()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(self.reps)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(self.reps)]
        for start, end in zip(starts, ends):
            self._flush.zero_()
            start.record()
            fn()
            end.record()
        torch.cuda.synchronize()
        return statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends)) * 1e-3


class WallTimer:
    """Median wall-clock time (seconds) of ``reps`` calls after ``warmup`` (CPU / interpreter smoke runs)."""

    def __init__(self, reps: int = 3, warmup: int = 1):
        self.reps, self.warmup = int(reps), int(warmup)

    def __call__(self, fn: Callable[[], object], trial=None) -> float:
        for _ in range(self.warmup):
            fn()
        times = []
        for _ in range(self.reps):
            start = time.perf_counter()
            fn()
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        return statistics.median(times)


class CompileInfo(NamedTuple):
    n_regs: Optional[int]
    n_spills: Optional[int]
    shared: Optional[int]
    complete: bool = True


def _has_attr_or_descriptor(obj, name: str) -> bool:
    return name in getattr(obj, "__dict__", ()) or any(name in cls.__dict__ for cls in type(obj).__mro__)


def _matching_compiled(entry):
    kernel = entry.kernel
    if not _has_attr_or_descriptor(kernel, "device_caches"):
        return None, False
    caches = kernel.device_caches
    if caches is None:
        return None, False
    if not caches:
        return [], True
    names = list(kernel.arg_names)
    specialization = {(names.index(name),): value for name, value in entry.meta.items() if name in names}
    options = {name: value for name, value in entry.meta.items() if name not in names}
    matches = []
    entry_ok = True
    for cache in caches.values():
        for compiled in list(cache[0].values()):
            try:
                if hasattr(compiled, "result"):  # an async compile future
                    compiled = compiled.result()
                if getattr(compiled.metadata, "num_warps", None) != entry.num_warps:
                    continue
                if any(getattr(compiled.metadata, name, None) != value for name, value in options.items()):
                    continue
                constexprs = getattr(compiled.src, "constants", getattr(compiled.src, "constexprs", {})) or {}
                values = {k: getattr(v, "value", v) for k, v in constexprs.items()}
                if any(index not in values or values[index] != value for index, value in specialization.items()):
                    continue
                if getattr(compiled, "module", None) is None and hasattr(compiled, "_init_handles"):
                    compiled._init_handles()
                matches.append(compiled)
            except Exception as e:  # noqa: BLE001 - per-artifact failure must not drop other packs' stats
                logger.debug("te3nn tune: failed to inspect compiled artifact (%s: %s)", type(e).__name__, e)
                entry_ok = False
    return matches, entry_ok


def _read_int_counter(getter) -> Optional[int]:
    try:
        value = getter()
    except Exception as e:  # noqa: BLE001 - treat raising counter as unavailable
        logger.debug("te3nn tune: failed to read compile counter (%s: %s)", type(e).__name__, e)
        return None
    if value is None or isinstance(value, bool):
        return None
    try:
        ival = operator.index(value)
    except TypeError:
        return None
    return ival if ival >= 0 else None


def compiled_stats(plan, op: str, dtype: torch.dtype, variant: str, index: int, device) -> Optional[CompileInfo]:
    """Registers, spills and shared memory of the compiled kernel of launch ``index`` of ``op`` under ``variant`` on
    ``device`` (after it ran once), read from triton's in-process kernel cache; ``None`` when unavailable (interpreter,
    other triton versions: the candidate is then not pruned)."""
    try:
        compute = (True, True)
        launches = plan.resolve(op, dtype, variant, compute, device)[1]
        entry = launches[index]
    except Exception as e:  # noqa: BLE001 - triton internals: best effort, never fatal
        logger.debug("te3nn tune: no compile statistics (%s: %s)", type(e).__name__, e)
        return None
    if ":p" in entry.unit and entry.unit.startswith(f"static:{op}:"):
        base_unit = entry.unit.rsplit(":p", 1)[0]
        target_entries = tuple(e for e in launches if e.unit == base_unit or e.unit.startswith(f"{base_unit}:p"))
    else:
        target_entries = (entry,)
    has_cache_iface = False
    for target_entry in target_entries:
        try:
            if _has_attr_or_descriptor(target_entry.kernel, "device_caches") and target_entry.kernel.device_caches is not None:
                has_cache_iface = True
                break
        except Exception:  # noqa: BLE001 - raising cache property must fail closed, never return None
            has_cache_iface = True
            break
    if not has_cache_iface:
        return None
    max_regs: Optional[int] = None
    max_spills: Optional[int] = None
    max_shared: Optional[int] = None
    complete = True
    for target_entry in target_entries:
        try:
            entry_matches, entry_ok = _matching_compiled(target_entry)
        except Exception as e:  # noqa: BLE001 - per-pack failure marks stats incomplete without dropping maxima
            logger.debug("te3nn tune: pack compile statistics failed (%s: %s)", type(e).__name__, e)
            complete = False
            continue
        if not entry_ok or not entry_matches:
            complete = False
        for compiled in entry_matches or ():
            regs = _read_int_counter(lambda c=compiled: c.n_regs)
            spills = _read_int_counter(lambda c=compiled: c.n_spills)
            shared = _read_int_counter(lambda c=compiled: c.metadata.shared)
            if regs is None or spills is None or shared is None:
                complete = False
            if regs is not None:
                max_regs = regs if max_regs is None else max(max_regs, regs)
            if spills is not None:
                max_spills = spills if max_spills is None else max(max_spills, spills)
            if shared is not None:
                max_shared = shared if max_shared is None else max(max_shared, shared)
    return CompileInfo(max_regs, max_spills, max_shared, complete=complete)


class Trial(NamedTuple):
    """One evaluated candidate: ``status`` is ``"default"``, ``"ok"``, ``"selected"`` or ``"rejected: <reason>"``."""

    op: str
    unit: str
    tile: Tuple[int, int, int]
    status: str
    time: Optional[float] = None
    error: Optional[float] = None
    n_regs: Optional[int] = None
    n_spills: Optional[int] = None


class TuneResult(NamedTuple):
    """Outcome of `tune_problem`. ``selected`` / ``defaults``: ``{unit key: (BE, BU, num_warps)}`` of every unit;
    ``times``: per operator ``(default seconds, selected seconds)``; ``variant``: the variant of the selection."""

    key: str
    structure: str
    device: str
    dtype: str
    bucket: str
    num_edges: int
    num_nodes: int
    selected: Dict[str, Tuple[int, int, int]]
    defaults: Dict[str, Tuple[int, int, int]]
    times: Dict[str, Tuple[float, float]]
    trials: List[Trial]
    variant: str
    path: Optional[str]

    @property
    def rejected(self) -> List[Trial]:
        return [t for t in self.trials if t.status.startswith("rejected")]


class _Inputs:
    """Seeded synthetic inputs of one problem: a uniform random graph of ``E`` edges on ``N`` nodes, standard normal
    features (drawn in float64 on the CPU, then cast), CSR views from `te3nn.kernels.Graph`."""

    def __init__(self, plan, device, dtype, num_edges: int, num_nodes: int, seed: int = 0):
        ir = plan.ir
        gen = torch.Generator().manual_seed(seed)
        src = torch.randint(0, num_nodes, (num_edges,), generator=gen)
        dst = torch.randint(0, num_nodes, (num_edges,), generator=gen)
        graph = Graph(src, dst, num_nodes)

        def normal(rows, cols):
            return torch.randn(rows, cols, generator=gen, dtype=torch.float64).to(device=device, dtype=dtype)

        self.x, self.y, self.w, self.g = (
            normal(num_nodes, ir.dim_in1),
            normal(num_edges, ir.dim_in2),
            normal(num_edges, ir.weight_numel),
            normal(num_nodes, ir.dim_out),
        )
        self.src, self.dst = src.to(device), dst.to(device)
        self.dst_perm, self.dst_rowptr = graph.dst_perm.to(device), graph.dst_rowptr.to(device)
        self.src_perm, self.src_rowptr = graph.src_perm.to(device), graph.src_rowptr.to(device)
        self.num_nodes = num_nodes
        self.problem = ir.problem

    def run(self, op: str, variant: str) -> Tuple[Optional[torch.Tensor], ...]:
        with torch.no_grad():
            if op == "a":
                return (
                    launch.run_a(
                        self.x, self.y, self.w, self.src, self.dst_perm, self.dst_rowptr, self.num_nodes, self.problem, variant
                    ),
                )
            if op == "b":
                return (
                    launch.run_b(
                        self.g, self.y, self.w, self.dst, self.src_perm, self.src_rowptr, self.num_nodes, self.problem, variant
                    ),
                )
            return tuple(launch.run_cd(self.g, self.x, self.y, self.w, self.src, self.dst, self.problem, True, True, variant))


def _variant_with(
    plan, base_config: "launch.TritonConfig", selected: Dict[str, Tuple[int, int, int]], defaults, tile_class
) -> str:
    """The variant of ``plan`` with the tiles of ``selected`` that differ from ``defaults`` (none: the base variant)."""
    tuned = tuple(sorted((unit, *tile) for unit, tile in selected.items() if tuple(tile) != tuple(defaults.get(unit, ()))))
    return launch._make_variant(plan, base_config._replace(tuned=tuned or None), tile_class)


def tune_problem(
    problem,
    device,
    dtype,
    num_edges: int,
    num_nodes: int,
    ops: Sequence[str] = OPS,
    timer: Optional[Callable] = None,
    inspect: Optional[Callable] = None,
    runner: Optional[Callable] = None,
    margin: float = DEFAULT_MARGIN,
    limit: int = DEFAULT_LIMIT,
    seed: int = 0,
    store: bool = True,
    profile: Optional[arch.ArchProfile] = None,
) -> TuneResult:
    """Tune the tiles of ``problem`` (a `TPProblemIR`, problem string, key or plan) on ``device`` for ``dtype`` at
    ``num_edges`` / ``num_nodes`` (see the module docstring) and, with ``store``, write the selection to the cache.

    Injectable for tests: ``timer(fn, trial) -> seconds`` (default `CudaTimer`), ``inspect(plan, op, dtype, variant,
    index, device) -> CompileInfo or None`` (default `compiled_stats`), ``runner(op, variant) -> outputs`` wrapping the
    synthetic inputs' run (``runner(inputs.run)`` is used: a function of the default runner returning a runner);
    ``profile`` replaces the device's architecture profile.
    """
    device = device if isinstance(device, torch.device) else torch.device(device)
    guard = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
    with guard:  # the launches, the timer's flush buffer and the inputs on the device being tuned
        return _tune_impl(
            problem, device, dtype, num_edges, num_nodes, ops, timer, inspect, runner, margin, limit, seed, store, profile
        )


def _tune_impl(problem, device, dtype, num_edges, num_nodes, ops, timer, inspect, runner, margin, limit, seed, store, profile):
    plan = _get_plan(problem)
    if not plan.supported:
        raise ValueError(f"problem {plan.key[:12]} is not supported by the Triton kernels: {plan.reason}")
    dtype = _dtype(dtype) if isinstance(dtype, str) else dtype
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"the Triton kernels are tuned for float32 and float64, got {dtype}")
    profile = arch.profile_for_device(device) if profile is None else profile
    timer = CudaTimer() if timer is None else timer
    inspect = compiled_stats if inspect is None else inspect
    base = launch.variant(plan.key, device)
    base_config = launch.parse_variant(base)
    if any(getattr(base_config, name) is not None for name in launch._BLOCK_FIELDS):
        raise ValueError("the problem has block sizes of its own (launch.set_config); reset them before tuning")
    # the defaults are those the launches resolve on this device (a forced table wins), whatever profile was passed
    tile_class = base_config.arch if base_config.arch is not None else arch.device_tile_class(device)
    profile = profile._replace(tile_class=tile_class)
    base_config = base_config._replace(tuned=None)
    inputs = _Inputs(plan, device, dtype, int(num_edges), int(num_nodes), seed)
    run = inputs.run if runner is None else runner(inputs.run)
    avg_degree = num_edges / max(1, num_nodes)
    selected: Dict[str, Tuple[int, int, int]] = {}
    defaults: Dict[str, Tuple[int, int, int]] = {}
    times: Dict[str, Tuple[float, float]] = {}
    trials: List[Trial] = []
    for op in ops:
        if op not in OPS:
            raise ValueError(f"unknown operator {op!r}, expected one of {OPS}")
        reference = run(op, base)
        units = []
        for _, body, mul, cls in _launch_descriptors(plan, op, base, dtype, device):
            unit = launch.unit_key(op, dtype, body, mul)
            if unit not in defaults:
                defaults[unit] = _resolved_tiles(plan, op, dtype, body, mul, cls, base_config, tile_class)
                units.append((len(units), unit, body, mul))
            else:
                units.append((len(units), None, body, mul))  # same kernel as an earlier unit: shares its tile
        current = {}
        start = timer(lambda: run(op, base), Trial(op, "", (0, 0, 0), "default"))
        for index, unit, body, mul in units:
            if unit is None:
                continue
            default = defaults[unit]
            variant_now = _variant_with(plan, base_config, current, defaults, tile_class)
            t_now = timer(lambda: run(op, variant_now), Trial(op, unit, current.get(unit, default), "default"))
            trials.append(Trial(op, unit, default, "default", t_now))
            best = None
            for tile in candidates(op, dtype, body, mul, profile, default, avg_degree, limit)[1:]:
                trial_variant = _variant_with(plan, base_config, dict(current, **{unit: tile}), defaults, tile_class)
                try:
                    outputs = run(op, trial_variant)
                except Exception as e:  # noqa: BLE001 - compile / resource errors reject the candidate
                    reason = f"rejected: {type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
                    trials.append(Trial(op, unit, tile, reason))
                    logger.info("te3nn tune: %s %s %s", unit, tile, reason)
                    continue
                info = inspect(plan, op, dtype, trial_variant, index, device)
                regs = None if info is None else info.n_regs
                spills = None if info is None else info.n_spills
                if spills:
                    trials.append(Trial(op, unit, tile, "rejected: spills", None, None, regs, spills))
                    logger.info("te3nn tune: %s %s rejected: %s bytes of register spills", unit, tile, spills)
                    continue
                if info is not None and not getattr(info, "complete", True):
                    trials.append(Trial(op, unit, tile, "rejected: incomplete compile stats", None, None, regs, spills))
                    logger.info("te3nn tune: %s %s rejected: incomplete compile stats", unit, tile)
                    continue
                ok, error = validate(outputs, reference, dtype)
                if not ok:
                    trials.append(Trial(op, unit, tile, "rejected: mismatch", None, error, regs, spills))
                    logger.warning(
                        "te3nn tune: %s %s rejected: outputs differ from the default tiles (%.3g x the tolerance)",
                        unit,
                        tile,
                        error,
                    )
                    continue
                seconds = timer(lambda: run(op, trial_variant), Trial(op, unit, tile, "ok"))
                trials.append(Trial(op, unit, tile, "ok", seconds, error, regs, spills))
                if best is None or seconds < best[0]:  # strict: ties keep the earlier candidate
                    best = (seconds, tile)
            if best is not None and best[0] < t_now * (1.0 - margin):
                current[unit] = best[1]
                trials.append(Trial(op, unit, best[1], "selected", best[0]))
        for _, unit, _, _ in units:
            if unit is not None:
                selected[unit] = current.get(unit, defaults[unit])
        final = _variant_with(plan, base_config, current, defaults, tile_class)
        if current:
            ok, error = validate(run(op, final), reference, dtype)
            if not ok:  # every tile passed alone; the combination must too
                logger.warning("te3nn tune: the combined selection of %s fails validation; using the defaults", op)
                for unit in current:
                    selected[unit] = defaults[unit]
                    trials.append(Trial(op, unit, current[unit], "rejected: combination", None, error))
                final = base
        end = timer(lambda: run(op, final), Trial(op, "", (0, 0, 0), "selected")) if current else start
        times[op] = (start, end)
    variant = _variant_with(plan, base_config, selected, defaults, tile_class)
    structure = structure_key(plan, base)
    name = bucket(num_edges, num_nodes)
    path = None
    if store:
        entry = {
            "selected": selected,
            "default": defaults,
            "time": {op: list(t) for op, t in times.items()},
            "edges": int(num_edges),
            "nodes": int(num_nodes),
            "ir": plan.key,
            "ops": list(ops),
            "margin": margin,
            "created": datetime.datetime.now().replace(microsecond=0).isoformat(),
            "rejected": [[t.unit, list(t.tile), t.status] for t in trials if t.status.startswith("rejected")],
        }
        path = _store(profile, {_entry_key(structure, _dtype_name(dtype), name): entry})
    return TuneResult(
        plan.key,
        structure,
        str(device),
        _dtype_name(dtype),
        name,
        int(num_edges),
        int(num_nodes),
        selected,
        defaults,
        times,
        trials,
        variant,
        path,
    )


# ---------------------------------------------------------------------------------------------------------------------
# variants of the runners (called by te3nn.kernels.backends.triton.launch.variant)


def _capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        return torch.cuda.is_available() and bool(torch.cuda.is_current_stream_capturing())
    except (RuntimeError, AttributeError, AssertionError):
        return False


@_constant_result
def tuned_variant(
    key: str, base: str, device: str, dtype: str, num_edges: int, num_nodes: int, tracing: bool, epoch: int
) -> str:
    """The variant of problem ``key`` (base variant ``base``) with the tuned tiles of ``device`` / ``dtype`` / bucket
    under the current mode, memoized; a constant for torch.compile (it reads files, and may tune in mode ``1``)."""
    current = mode()
    name = bucket(num_edges, num_nodes)
    memo = (key, base, device, dtype, name, tracing, epoch, current, os.environ.get(DIR_ENV, ""))
    found = _VARIANTS.get(memo)
    if found is None:
        found = _resolve_variant(key, base, torch.device(device), dtype, num_edges, num_nodes, tracing, current)
        with _LOCK:
            if len(_VARIANTS) > 4096:
                _VARIANTS.clear()
            _VARIANTS[memo] = found
    return found


def _resolve_variant(key, base, device, dtype_name, num_edges, num_nodes, tracing, current) -> str:
    if current == "0" or dtype_name.replace("torch.", "") not in ("float32", "float64"):
        return base
    plan = launch.get_plan(key)
    config = launch.parse_variant(base)
    if not plan.supported or config.tuned or any(getattr(config, n) is not None for n in launch._BLOCK_FIELDS):
        return base  # a configuration of the user's own wins
    dtype = _dtype(dtype_name)
    try:
        profile = arch.profile_for_device(device)
        selection = lookup(plan, device, dtype, num_edges, num_nodes, profile=profile, variant=base)
    except OSError as e:
        _warn_once(("lookup", str(e)), "te3nn: the tuning cache cannot be read (%s)", e)
        return base
    if (
        selection is None
        and current == "1"
        and not tracing
        and device.type == "cuda"
        and num_edges > 0
        and num_nodes > 0
        and not launch.interpret_mode()
        and not _capturing(device)
    ):
        token = (key, str(device), dtype_name, bucket(num_edges, num_nodes))
        if token not in _TUNING and token not in _FAILED:  # no re-entrant tuning, no retry after a failure
            _TUNING.add(token)
            try:
                logger.warning(
                    "te3nn: tuning the Triton tiles of problem %s on %s (%s, E=%d, N=%d; %s=1)",
                    key[:12],
                    device,
                    dtype_name,
                    num_edges,
                    num_nodes,
                    MODE_ENV,
                )
                with launch._eager():
                    selection = tune_problem(plan, device, dtype, num_edges, num_nodes, profile=profile).selected
            except Exception as e:  # noqa: BLE001 - e.g. CUDA OOM, a compile error: never abort the caller's forward
                _FAILED.add(token)
                selection = None
                logger.warning(
                    "te3nn: tuning problem %s on %s (%s) failed (%s: %s); using the architecture defaults, not retried",
                    key[:12],
                    device,
                    dtype_name,
                    type(e).__name__,
                    str(e).splitlines()[0][:200] if str(e) else "",
                )
            finally:
                _TUNING.discard(token)
    if not selection:
        return base
    tile_class = config.arch if config.arch is not None else profile.tile_class
    defaults = {}
    known = set()
    for op in OPS:
        for _, body, mul, cls in _launch_descriptors(plan, op, base, dtype, device):
            unit = launch.unit_key(op, dtype, body, mul)
            known.add(unit)
            defaults.setdefault(unit, _resolved_tiles(plan, op, dtype, body, mul, cls, config, tile_class))
    selection = {unit: tile for unit, tile in selection.items() if unit in known}
    return _variant_with(plan, config, selection, defaults, tile_class)


def _labelled_units(plan, op: str, variant: str) -> List[Tuple[str, codegen.Body, int]]:
    """``[(label, body, U)]`` of the launches of ``op`` under ``variant``'s merge policy, labelled like the launch layer
    (``"class:<kind>:<first group>"`` for a merged class, ``"group:<index>"`` for a group)."""
    return [(label, body, mul) for label, body, mul, _ in _launch_descriptors(plan, op, variant)]


def _launch_descriptors(plan, op, variant, dtype=None, device=None):
    from . import merged, static_node

    config, policy = launch.parse_variant(variant), merged.parse_merge(variant)
    if op == "cd" and plan._static_cd_enabled(dtype, config, policy, device):
        for source in plan.static_cd_sources():
            yield f"static:cd:{source.mul}", source.body, source.mul, source
        return
    if op in ("a", "b") and plan.operator_node_budget(op, config, policy, dtype):
        mul = max(cls.mul for cls in plan.classes[op])
        yield f"static:{op}:{mul}", static_node.envelope(plan, op), mul, "operator"
        return
    for kind, unit in merged.launch_units(plan, op, policy):
        if kind == "class":
            yield f"class:{unit.kind}:{unit.groups[0]}", merged.envelope(unit), unit.mul, unit
        else:
            yield f"group:{unit.index}", unit.body, unit.mul, None


def _resolved_tiles(plan, op, dtype, body, mul, cls, config, tile_class):
    from . import static_cd, static_node

    if isinstance(cls, static_cd.Source):
        return plan.static_cd_tiles(cls, dtype, config._replace(arch=tile_class))
    if cls == "operator":
        return static_node.operator_tiles(plan, op, dtype, config._replace(arch=tile_class))[:3]
    if cls is not None:
        return plan.class_tiles(op, dtype, cls, config._replace(arch=tile_class))
    return launch.tiles(op, dtype, body, mul, config, tile_class)


def resolved_configs(problem, dtype=torch.float32, device=None, num_edges=None, num_nodes=None, variant=None) -> dict:
    """The Triton configuration ``problem`` resolves to, without side effects: nothing is tuned (in every mode), no
    file is created or changed, no kernel is compiled.

    ``variant``: the variant to describe; by default the one the runners use for ``device``, ``dtype`` and the bucket
    of ``num_edges`` / ``num_nodes`` (read from the tuning cache; unknown sizes: the largest cached bucket), or the
    base variant without ``device``. Returns ``{"variant", "arch" (the tile table), "dtype", "mode", "supported",
    "ops": {op: {launch label: {"be", "bu", "warps", "source", "unit"}}}}`` with ``source`` ``"tuned"`` (a tile of
    the autotuner's selection), ``"user"`` (block sizes of `te3nn.kernels.backends.triton.launch.set_config`) or
    ``"arch-default"`` (the architecture's table, `te3nn.kernels.backends.triton.launch.default_tiles`). Also
    available as `te3nn.kernels.backends.triton.launch.resolved_configs`.
    """
    plan = _get_plan(problem)
    dtype = _dtype(dtype) if isinstance(dtype, str) else dtype
    current = mode()
    base = launch.variant(plan.key, device)
    if variant is None:
        variant = base
        if device is not None and plan.supported:
            sizes = [int(n) if type(n) is int and n >= 0 else -1 for n in (num_edges, num_nodes)]
            read_only = "0" if current == "0" else "cache"  # never tune for a query
            variant = _resolve_variant(plan.key, base, torch.device(device), _dtype_name(dtype), *sizes, True, read_only)
    config = launch.parse_variant(variant)
    tile_class = config.arch if config.arch is not None else arch.device_tile_class(device)
    tuned = launch._tuned_tiles(config.tuned) if config.tuned else {}
    user = any(getattr(config, name) is not None for name in launch._BLOCK_FIELDS)
    ops = {}
    if plan.supported:
        for op in OPS:
            rows = {}
            for label, body, mul, cls in _launch_descriptors(plan, op, variant, dtype, device):
                unit = launch.unit_key(op, dtype, body, mul)
                be, bu, warps = _resolved_tiles(plan, op, dtype, body, mul, cls, config, tile_class)
                source = "user" if user else ("tuned" if unit in tuned else "arch-default")
                rows[label] = {"be": be, "bu": bu, "warps": warps, "source": source, "unit": unit}
            ops[op] = rows
    return {
        "variant": variant,
        "arch": tile_class,
        "dtype": _dtype_name(dtype),
        "mode": current,
        "supported": plan.supported,
        "ops": ops,
    }


def describe(problem, variant: Optional[str] = None, dtype=torch.float32, device=None) -> Dict[str, object]:
    """`resolved_configs` of ``variant`` (default: the base variant; no device: the legacy tables) plus ``"config"``
    (the parsed `TritonConfig`), ``"tuned"`` (whether tuned tiles are selected) and ``"units"``: ``{op: [(unit key,
    (BE, BU, num_warps), tuned)]}`` — what ``triton_config`` of the runners reports. Side-effect free."""
    plan = _get_plan(problem)
    variant = launch.variant(plan.key) if variant is None else variant
    info = resolved_configs(plan, dtype, device, variant=variant)
    config = launch.parse_variant(variant)
    info["config"] = config
    info["tuned"] = bool(config.tuned)
    info["units"] = {
        op: [(row["unit"], (row["be"], row["bu"], row["warps"]), row["source"] == "tuned") for row in rows.values()]
        for op, rows in info["ops"].items()
    }
    return info


# ---------------------------------------------------------------------------------------------------------------------
# SpinGNN problems (the NequIP-SOC convolutions; same irreps logic as tests/kernels/_problems.py)


def _sh(lmax, p, t):
    from te3nn import o3

    return o3.Irreps.spherical_harmonics(lmax, p, t)


def _edge_attr_irreps_soc(lmax: int):
    from te3nn import o3

    i00, i10, i01, i11 = _sh(lmax, 1, 1), _sh(lmax, -1, 1), _sh(lmax, 1, -1), _sh(lmax, -1, -1)
    rij, si_sj, si, rij_si, rij_si_sj_vec = i10, i00, i01, i11, i10
    rij_si_sj_scalar = o3.Irreps([(1, (0, -1, 1))])
    rij_si_dot = o3.Irreps([(1, (0, -1, -1))])
    irreps = rij + si_sj + si + rij_si + rij_si_dot + rij_si_sj_vec + rij_si_sj_scalar
    irreps = list(irreps.sort_array()[0])
    tmp = irreps[:2]
    tmp.reverse()
    irreps[:5] = irreps[2:7]
    irreps[5:7] = tmp
    return o3.Irreps(irreps)


def _path_exists(irreps_in1, irreps_in2, ir_out) -> bool:
    from te3nn import o3

    irreps_in1, irreps_in2 = o3.Irreps(irreps_in1).simplify(), o3.Irreps(irreps_in2).simplify()
    ir_out = o3.Irrep(ir_out)
    return any(ir_out in ir1 * ir2 for _, ir1 in irreps_in1 for _, ir2 in irreps_in2)


def _conv_irreps(prev, edge, hidden):
    from te3nn import o3

    scalars = o3.Irreps([(mul, ir) for mul, ir in hidden if ir.l == 0 and _path_exists(prev, edge, ir)])
    gated = o3.Irreps([(mul, ir) for mul, ir in hidden if ir.l > 0 and _path_exists(prev, edge, ir)])
    ir = "0e" if _path_exists(prev, edge, "0e") else "0o"
    gates = o3.Irreps([(mul, ir) for mul, _ in gated])
    scal_s, gates_s, gated_s = (o3.Irreps(x).simplify() for x in (scalars, gates, gated))
    irreps_in = (scal_s + gates_s + gated_s).sort().irreps.simplify()
    return irreps_in, scal_s + gated_s


def spingnn_problem(layer: int, num_features: int, lmax: int) -> TPProblemIR:
    """IR of the SpinGNN NequIP-SOC convolution of layer ``layer`` (1-based) with ``num_features`` channels and
    spherical harmonics up to ``lmax`` (parity and time reversal on; edge scale 1: the structure, hence the tuning
    cache entry, is that of any edge scale)."""
    from te3nn import o3

    from ...ir import lower_tensor_product

    if layer < 1:
        raise ValueError(f"layer must be >= 1, got {layer}")
    edge = _edge_attr_irreps_soc(lmax)
    hidden = o3.Irreps([(num_features, (l, p, t)) for p in (1, -1) for t in (1, -1) for l in range(lmax + 1)])  # noqa: E741
    prev = o3.Irreps([(num_features, (0, 1))])
    for _ in range(layer):
        conv_out, layer_out = _conv_irreps(prev, edge, hidden)
        feature_in = prev
        mid, ins = [], []
        for i, (mul, ir_in) in enumerate(feature_in):
            for j, (_, ir_edge) in enumerate(edge):
                for ir_out in ir_in * ir_edge:
                    if ir_out in conv_out:
                        ins.append((i, j, len(mid), "uvu", True))
                        mid.append((mul, ir_out))
        mid, perm, _ = o3.Irreps(mid).sort()
        ins = [(a, b, perm[c], m, w) for a, b, c, m, w in ins]
        prev = layer_out
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        tp = o3.TensorProduct(feature_in, edge, mid, ins, shared_weights=False, internal_weights=False)
    finally:
        torch.set_default_dtype(old)
    return lower_tensor_product(tp)


# ---------------------------------------------------------------------------------------------------------------------
# command line


def _int_list(text: str) -> List[int]:
    return [int(v) for v in text.split(",") if v.strip()]


def _str_list(text: str) -> List[str]:
    return [v.strip() for v in text.split(",") if v.strip()]


def _problems(args) -> List[Tuple[str, TPProblemIR]]:
    from ... import ops as _ops

    found = []
    if args.problem_file:
        with open(args.problem_file, "r", encoding="utf-8") as f:
            for n, line in enumerate(f):
                line = line.strip()
                if line and not line.startswith("#"):
                    found.append((f"{os.path.basename(args.problem_file)}:{n + 1}", _ops.get_problem(line)))
    else:
        for layer in args.layers:
            for nf in args.nf:
                for lmax in args.lmax:
                    found.append((f"spingnn L{layer} nf={nf} lmax={lmax}", spingnn_problem(layer, nf, lmax)))
    for _, ir in found:
        _ops.register_problem(ir)
    return found


def _fmt(tile) -> str:
    return "x".join(str(v) for v in tile)


@contextlib.contextmanager
def _pipeline_override(problem, stages):
    if stages is None:
        yield
        return
    original = launch._CONFIGS.get(problem.key)
    config = launch.get_config(problem)._replace(num_stages=stages)
    launch.set_config(config, problem=problem)
    try:
        yield
    finally:
        launch.set_config(original, problem=problem)


def _cmd_tune(args) -> int:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("te3nn tune: no CUDA device", file=sys.stderr)
        return 2
    if device.type == "cpu" and not launch.interpret_mode():
        print("te3nn tune: CPU tensors need TRITON_INTERPRET=1 (interpreter smoke runs only)", file=sys.stderr)
        return 2
    timer = WallTimer(args.reps, args.warmup) if args.timer == "wall" else CudaTimer(args.reps, args.warmup)
    rows, results = [], []
    for label, ir in _problems(args):
        for dtype_name in args.dtypes:
            with _pipeline_override(ir, args.num_stages):
                result = tune_problem(
                    ir,
                    device,
                    _dtype(dtype_name),
                    args.edges,
                    args.nodes,
                    ops=args.ops,
                    timer=timer,
                    margin=args.margin,
                    limit=args.limit,
                    seed=args.seed,
                    store=not args.no_store,
                )
            results.append((label, result))
            for op in args.ops:
                start, end = result.times.get(op, (float("nan"), float("nan")))
                units = [u for u in result.selected if u.startswith(op + ".")]
                changed = [u for u in units if result.selected[u] != result.defaults[u]]
                rejected = sum(1 for t in result.rejected if t.op == op)
                rows.append(
                    (
                        label,
                        dtype_name,
                        op,
                        len(units),
                        len(changed),
                        rejected,
                        start * 1e6,
                        end * 1e6,
                        start / end if end > 0 else float("nan"),
                    )
                )
                for unit in changed:
                    rows.append(("", "", "", unit, _fmt(result.defaults[unit]), "->", _fmt(result.selected[unit]), "", ""))
    header = ("problem", "dtype", "op", "units", "tuned", "rejected", "default us", "tuned us", "speedup")
    print(" | ".join(header))
    for row in rows:
        print(" | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in row))
    if results and results[-1][1].path:
        print(f"cache: {results[-1][1].path}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(
                [
                    dict(
                        problem=label,
                        key=r.key,
                        structure=r.structure,
                        device=r.device,
                        dtype=r.dtype,
                        bucket=r.bucket,
                        edges=r.num_edges,
                        nodes=r.num_nodes,
                        selected={u: list(t) for u, t in r.selected.items()},
                        defaults={u: list(t) for u, t in r.defaults.items()},
                        times={op: list(t) for op, t in r.times.items()},
                        variant=r.variant,
                        trials=[list(t) for t in r.trials],
                    )
                    for label, r in results
                ],
                f,
                indent=1,
            )
    return 0


def _cmd_show(args) -> int:
    directory = tune_dir()
    names = sorted(n for n in os.listdir(directory) if n.startswith("triton-tiles-")) if os.path.isdir(directory) else []
    if not names:
        print(f"no tuning cache in {directory}")
        return 0
    for name in names:
        data = _read(os.path.join(directory, name))
        if data is None:
            print(f"{name}: malformed")
            continue
        env = data["env"]
        print(f"{name}: {env.get('device')} ({env.get('arch')}), triton {env.get('triton')}, torch {env.get('torch')}")
        for key in sorted(data["entries"]):
            entry = data["entries"][key]
            changed = sum(1 for u, t in entry["selected"].items() if t != entry.get("default", {}).get(u))
            print(f"  {key}: {len(entry['selected'])} units, {changed} tuned, ir {str(entry.get('ir', ''))[:12]}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command line of the tuner (see the module docstring)."""
    parser = argparse.ArgumentParser(prog="python -m te3nn.kernels.backends.triton.tune", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command")
    tune = sub.add_parser("tune", help="pre-tune SpinGNN convolutions (or the problems of --problem-file)")
    tune.add_argument("--layers", type=_int_list, default=[2], help="SpinGNN layers (1-based), e.g. 1,2")
    tune.add_argument("--nf", type=_int_list, default=[16], help="channels, e.g. 16,32,64")
    tune.add_argument("--lmax", type=_int_list, default=[2])
    tune.add_argument("--problem-file", default=None, help="file of problem strings (ir.problem), one per line")
    tune.add_argument("--edges", type=int, default=3408)
    tune.add_argument("--nodes", type=int, default=128)
    tune.add_argument("--num-stages", type=int, choices=(1, 2, 3, 4), help="Triton software pipeline depth for this sweep")
    tune.add_argument("--dtypes", type=_str_list, default=["float32", "float64"])
    tune.add_argument("--ops", type=_str_list, default=list(OPS))
    tune.add_argument("--device", default="cuda")
    tune.add_argument("--reps", type=int, default=DEFAULT_REPS)
    tune.add_argument("--warmup", type=int, default=DEFAULT_WARMUP)
    tune.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    tune.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    tune.add_argument("--seed", type=int, default=0)
    tune.add_argument("--timer", choices=("cuda", "wall"), default="cuda")
    tune.add_argument("--no-store", action="store_true", help="do not write the cache")
    tune.add_argument("--json", default=None, help="write the results (selections, times, trials) to this file")
    sub.add_parser("show", help="list the cache files and entries")
    path = sub.add_parser("path", help="print the cache file of this device")
    path.add_argument("--device", default="cuda", help="the device whose cache file (cpu: the Triton interpreter's)")
    export = sub.add_parser("export", help="write the cache of this device (or --all) to a bundle file")
    export.add_argument("file")
    export.add_argument("--device", default="cuda", help="the device whose cache is exported (cpu: the interpreter's)")
    export.add_argument("--all", action="store_true", help="every cache file, not only this device's")
    imp = sub.add_parser("import", help="merge a bundle (or cache file) into the local cache")
    imp.add_argument("file")
    args = parser.parse_args(argv)
    if args.command == "tune":
        return _cmd_tune(args)
    if args.command == "show":
        return _cmd_show(args)
    if args.command == "path":
        print(cache_path(arch.profile_for_device(args.device)))
        return 0
    if args.command == "export":
        count = export_cache(args.file, all_environments=args.all, profile=arch.profile_for_device(args.device))
        print(f"exported {count} entries to {args.file}")
        return 0
    if args.command == "import":
        print(f"imported {import_cache(args.file)} entries into {tune_dir()}")
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":  # python -m te3nn.kernels.backends.triton.tune: run the package's module (one shared state)
    from te3nn.kernels.backends.triton import tune as _module

    sys.exit(_module.main())
