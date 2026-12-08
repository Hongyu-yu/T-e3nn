r"""Code generation of the Triton S-form kernels: one ``@triton.jit`` function per (operator, CG body).

Every non-zero ``C[i, j, k]`` of a body becomes a constant fused multiply-add of the generated source (a Python float
literal, which Triton rounds to the dtype of the computation), with one accumulator variable per output component.
The operator templates (see `te3nn.kernels.backends.triton.launch` for the grids and tables):

* ``"a"`` (convolution, output-stationary over destination nodes): per edge and path, the per-edge ``T`` form
  ``t{i}_{k} = sum_j C[i, j, k] y{j}`` (shared by all channels), then ``acc{k} += w c (sum_i x{i} t{i}_{k})``;
* ``"b"`` (``dS/dx``, output-stationary over source nodes): ``acc{i} += w c (sum_k g{k} t{i}_{k})``;
* ``"cd"`` (``dS/dy`` and ``dS/dw``, output-stationary over edges): ``p{i}_{k} = x{i} g{k}``,
  ``m{j} = sum_{i,k} C[i, j, k] p{i}_{k}``, then ``dy{j} += sum_u w c m{j}`` and ``dw = c sum_j y{j} m{j}``; the
  constexpr switches ``COMPUTE_DY`` / ``COMPUTE_DW`` give the C-only and D-only variants;
* the path coefficient ``c`` is either already part of the constants (``PATH_COEF=False``: the launch layer generates
  the kernel of the body scaled by the common coefficient of a group, as the folded backend folds it into its CG
  constants, so float32 rounds ``C c`` once) or read per path from the coefficient table (``PATH_COEF=True``, groups
  whose paths have different coefficients).

*Merged kernels* (`generate_merged_source`, see `te3nn.kernels.backends.triton.merged`): one kernel for the groups of a
target class (bodies sharing the target dimension), each program owning one target block; the groups' sections (the
per-group arithmetic above, statically chained in group order, each over its paths into the target) share the
accumulators, and the result is stored once. Their source depends on the operator, the bodies and coefficient modes
of the groups in order, `CODEGEN_VERSION` and `MERGED_VERSION`.

The source of a kernel only depends on the operator, the body (shape, non-zero pattern and values) and
`CODEGEN_VERSION`. It is written to a cache directory (``$TE3NN_CACHE_DIR``, default ``~/.cache/te3nn/triton``; created
with mode 0700, restricted to that mode if it belongs to this user and others could write to it, never used if it
belongs to someone else; fallbacks are logged) under a file name made from its sha256, and executed from the generated
text itself (never imported, so no bytecode cache is trusted); `inspect` (Triton, Inductor) reads that same text, and
Triton's own disk cache, keyed by the source, is hit across processes. Loaded kernels are also cached in-process.

This module does not import triton; only the generated kernel modules do (and they are imported lazily).
"""
import atexit
import hashlib
import linecache
import logging
import os
import shutil
import stat
import sys
import tempfile
import threading
import types
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

__all__ = [
    "CODEGEN_VERSION",
    "MERGED_VERSION",
    "OPS",
    "Body",
    "Slot",
    "body_from_tensor",
    "kernel_name",
    "generate_source",
    "merged_key",
    "merged_kernel_name",
    "generate_merged_source",
    "cache_dir",
    "source_path",
    "load_kernel",
    "load_merged_kernel",
    "release",
]

CODEGEN_VERSION = "te3nn.triton.sform/10"
MERGED_VERSION = "te3nn.triton.merged/1"  # the merged (cross-group) templates; per-group sources do not depend on it
OPS = ("a", "b", "cd")

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_KERNELS: Dict[Tuple[str, str, bool], Any] = {}
_REFS: Dict[Tuple[str, str, bool], int] = {}  # references taken by owners (`_load_cached`), see `release`
_LOADED: Dict[Tuple[str, str, bool], Tuple[str, str]] = {}  # key -> (module name, source path)
_PENDING: List[Tuple[str, str, bool]] = []  # references released while ``_LOCK`` was held (see `release`)
_BODY_KEYS: Dict["Body", str] = {}


class Body(NamedTuple):
    """A CG body as code generation sees it: shape and sorted non-zero entries ``(i, j, k, value)`` (exact float64)."""

    dim1: int
    dim2: int
    dim3: int
    nonzeros: Tuple[Tuple[int, int, int, float], ...]

    @property
    def key(self) -> str:
        """sha256 of the canonical description (version, shape, non-zero pattern and exact values); memoized."""
        found = _BODY_KEYS.get(self)
        if found is None:
            text = "|".join(
                [CODEGEN_VERSION, f"{self.dim1},{self.dim2},{self.dim3}"]
                + [f"{i},{j},{k},{float(c).hex()}" for i, j, k, c in self.nonzeros]
            )
            found = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if len(_BODY_KEYS) > 4096:
                _BODY_KEYS.clear()
            _BODY_KEYS[self] = found
        return found

    def scaled(self, factor: float) -> "Body":
        """The body times ``factor`` (float64 products, exactly ``body * factor`` in torch)."""
        values = tuple((i, j, k, c * float(factor)) for i, j, k, c in self.nonzeros)
        return Body(self.dim1, self.dim2, self.dim3, tuple(t for t in values if t[3] != 0.0))

    def dense(self) -> torch.Tensor:
        """The float64 body ``[dim1, dim2, dim3]`` rebuilt from the non-zero table."""
        out = torch.zeros(self.dim1, self.dim2, self.dim3, dtype=torch.float64)
        for i, j, k, c in self.nonzeros:
            out[i, j, k] = c
        return out


def body_from_tensor(body: torch.Tensor) -> Body:
    """`Body` of a ``[d1, d2, d3]`` tensor; every entry that is not exactly zero is kept (no threshold)."""
    body = torch.as_tensor(body).detach().to(device="cpu", dtype=torch.float64)
    if body.dim() != 3:
        raise ValueError(f"a CG body must have three dimensions, got shape {tuple(body.shape)}")
    if not bool(torch.isfinite(body).all()):
        raise ValueError("a CG body must be finite")
    d1, d2, d3 = (int(d) for d in body.shape)
    nonzeros = tuple((int(i), int(j), int(k), float(body[i, j, k])) for i, j, k in body.nonzero().tolist())
    return Body(d1, d2, d3, nonzeros)


def kernel_name(op: str, body: Body) -> str:
    """Name of the generated function, e.g. ``sform_a_1f2e...`` (unique per operator and body)."""
    _check_op(op)
    return f"sform_{op}_{body.key[:16]}"


def _check_op(op: str) -> None:
    if op not in OPS:
        raise ValueError(f"unknown S-form kernel {op!r}, expected one of {OPS}")


# ---------------------------------------------------------------------------------------------------------------------
# source generation


def _literal(c: float) -> str:
    """Exact Python literal of a float64 value (``repr`` round-trips)."""
    return repr(float(c))


def _sum(terms: Sequence[str], zero: str) -> str:
    return " + ".join(terms) if terms else zero


def _fma_sum(products: Sequence[Tuple[str, str]], zero: str, literal_lhs: bool = False) -> str:
    """Give every CD variant the same contraction boundary and accumulation order."""
    if not products:
        return zero
    lhs, rhs = products[0]
    value = f"{lhs} * {rhs}"
    for lhs, rhs in products[1:]:
        if literal_lhs:
            # tl.fma converts an untyped Python float to fp32 before promoting its operands.
            lhs = f"tl.full((), {lhs}, g_ptr.dtype.element_ty)"
        value = f"tl.fma({lhs}, {rhs}, {value})"
    return value


def _signed_factor_terms(factors, zero, dtype="g_ptr.dtype.element_ty"):
    """Factor equal float64 magnitudes without rounding or matching approximate coefficients."""
    by_magnitude = {}
    for coefficient, value in factors:
        positive, negative = by_magnitude.setdefault(abs(coefficient), ([], []))
        (negative if coefficient < 0.0 else positive).append(value)
    products = []
    for magnitude, (positive, negative) in by_magnitude.items():
        if positive and negative:
            value = "({}) - ({})".format(_sum(positive, zero), _sum(negative, zero))
        elif positive:
            value = _sum(positive, zero)
        else:
            magnitude = -magnitude
            value = _sum(negative, zero)
        products.append((f"tl.full((), {_literal(magnitude)}, {dtype})", f"({value})"))
    return _fma_sum(products, zero)


class _Emitter:
    def __init__(self):
        self.lines: List[str] = []

    def __call__(self, level: int, text: str = "") -> None:
        self.lines.append(("    " * level + text) if text else "")

    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def _node_ids(emit, node_axis):
    """Select physical axes at compile time. Large graphs keep nodes on the 31-bit CUDA grid.x axis."""
    emit(1, f"n = tl.program_id(0 if NODE_MAJOR else {node_axis}).to(tl.int64)")
    emit(1, f"nodes = tl.num_programs(0 if NODE_MAJOR else {node_axis})")
    emit(1, f"task = tl.program_id({node_axis} if NODE_MAJOR else 0)")


def _t_terms(body: Body) -> Dict[Tuple[int, int], List[Tuple[int, float]]]:
    """``(i, k) -> [(j, C[i, j, k])]``: the per-edge ``T`` form, only for pairs with a non-zero."""
    terms: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
    for i, j, k, c in body.nonzeros:
        terms.setdefault((i, k), []).append((j, c))
    return dict(sorted(terms.items()))


def _m_terms(body: Body) -> Dict[int, List[Tuple[int, int, float]]]:
    """``j -> [(i, k, C[i, j, k])]``: the ``m`` form of the CD kernel."""
    terms: Dict[int, List[Tuple[int, int, float]]] = {}
    for i, j, k, c in sorted(body.nonzeros, key=lambda t: (t[1], t[0], t[2])):
        terms.setdefault(j, []).append((i, k, c))
    return dict(sorted(terms.items()))


def _header(op: str, body: Body, name: str) -> List[str]:
    return [
        f"# Generated by te3nn.kernels.backends.triton.codegen ({CODEGEN_VERSION}); do not edit.",
        f"# kernel {name}: S-form operator {op!r}, CG body {body.dim1}x{body.dim2}x{body.dim3} with "
        f"{len(body.nonzeros)} non-zeros, body key {body.key}",
        "import triton",
        "import triton.language as tl",
        "",
        "",
        "@triton.jit",
    ]


def _emit_t(emit: _Emitter, level: int, t_terms) -> None:
    for (i, k), terms in t_terms.items():
        emit(level, f"t{i}_{k} = " + " + ".join(f"{_literal(c)} * y{j}" for j, c in terms))


def _load(name: str, base: str, offset: int, mask: str) -> str:
    pointer = base if offset == 0 else f"{base} + {offset}"
    return f"{name} = tl.load({pointer}, mask={mask}, other=0.0)"


def _source_node(op: str, body: Body, name: str) -> str:
    """Node-stationary kernels: ``"a"`` (gathers ``x`` at the sources, dst-CSR rows, writes ``out``) and ``"b"`` (gathers
    ``g`` at the destinations, src-CSR rows, writes ``dx``). ``v`` is the gathered node operand, ``r`` the output."""
    t_terms = _t_terms(body)
    if op == "a":  # v = x (components i), output components k
        v, v_dim, r_dim, path_slot = "x", body.dim1, body.dim3, 0

        def pair(a, b):  # output component a = k, gathered component b = i
            return b, a

        doc = "out[n, o] (+)= sum_{e: dst_e = n} sum_{p: o_p = o} c_p w[e, p] (x[src_e, a_p] C_p y[e, b_p])"
    else:  # v = g (components k), output components i
        v, v_dim, r_dim, path_slot = "g", body.dim3, body.dim1, 2

        def pair(a, b):  # output component a = i, gathered component b = k
            return a, b

        doc = "dx[n, a] (+)= sum_{e: src_e = n} sum_{p: a_p = a} c_p w[e, p] (C_p y[e, b_p] g[dst_e, o_p])"
    vs = sorted({b for b in range(v_dim) for a in range(r_dim) if pair(a, b) in t_terms})
    ys = sorted({j for terms in t_terms.values() for j, _ in terms})
    zero = f"tl.full((BE, BU), 0.0, dtype={v}_ptr.dtype.element_ty)"
    emit = _Emitter()
    emit.lines.extend(_header(op, body, name))
    emit(0, f"def {name}(")
    emit(1, f"{v}_ptr, y_ptr, w_ptr, out_ptr, node_ptr, perm_ptr, rowptr_ptr, itab_ptr, ctab_ptr,")
    emit(1, f"SEC, NT, U, {v.upper()}_STRIDE, Y_STRIDE, W_STRIDE, OUT_STRIDE,")
    emit(1, "BE: tl.constexpr, BU: tl.constexpr, PATH_COEF: tl.constexpr, ACCUMULATE: tl.constexpr,")
    emit(1, "ORDERED: tl.constexpr = False,")
    emit(0, "):")
    emit(1, f'"""{doc}."""')
    emit(1, "n = tl.program_id(0).to(tl.int64)")
    emit(1, "if ORDERED:")
    emit(2, "n = tl.load(rowptr_ptr + tl.num_programs(0) + 1 + n)")
    emit(1, "u = tl.program_id(2).to(tl.int64) * BU + tl.arange(0, BU)")
    emit(1, "umask = u < U")
    emit(1, "ucol = u[None, :]")
    emit(1, "umask2 = umask[None, :]")
    emit(1, "lanes = tl.arange(0, BE)")
    emit(1, "tsec = itab_ptr + SEC + tl.program_id(1)")
    emit(1, "q_start = tl.load(tsec)")
    emit(1, "q_end = tl.load(tsec + 1)")
    emit(1, "t_off = tl.load(tsec + NT + 1)")
    emit(1, "qbase = itab_ptr + SEC + NT + NT + 1")
    emit(1, "row_start = tl.load(rowptr_ptr + n)")
    emit(1, "row_end = tl.load(rowptr_ptr + n + 1)")
    for a in range(r_dim):
        emit(1, f"acc{a} = {zero}")
    emit(1, "for s in range(row_start, row_end, BE):")
    emit(2, "kk = s + lanes")
    emit(2, "emask = kk < row_end")
    emit(2, "e = tl.load(perm_ptr + kk, mask=emask, other=0)")
    emit(2, "node = tl.load(node_ptr + e, mask=emask, other=0)")
    emit(2, "eumask = emask[:, None] & umask2")
    emit(2, f"vrow = {v}_ptr + node[:, None] * {v.upper()}_STRIDE + ucol * {v_dim}")
    emit(2, "yrow = y_ptr + e * Y_STRIDE")
    emit(2, "wrow = w_ptr + e[:, None] * W_STRIDE + ucol")
    emit(2, "for jq in range(q_start, q_end):")
    emit(3, "q = tl.load(qbase + jq)")
    emit(3, "prow = itab_ptr + 4 * q")
    emit(3, "vb = vrow + tl.load(prow)" if path_slot == 0 else f"vb = vrow + tl.load(prow + {path_slot})")
    emit(3, "yb = yrow + tl.load(prow + 1)")
    emit(3, "wv = tl.load(wrow + tl.load(prow + 3), mask=eumask, other=0.0)")
    emit(3, "if PATH_COEF:  # else the coefficient is part of the constants")
    emit(4, "wv = wv * tl.load(ctab_ptr + q)")
    for a in vs:
        emit(3, _load(f"{v}{a}", "vb", a, "eumask"))
    for j in ys:
        emit(3, _load(f"y{j}", "yb", j, "emask") + "[:, None]")
    _emit_t(emit, 3, t_terms)
    for a in range(r_dim):
        terms = [f"{v}{b} * t{pair(a, b)[0]}_{pair(a, b)[1]}" for b in vs if pair(a, b) in t_terms]
        if terms:
            emit(3, f"acc{a} += wv * ({' + '.join(terms)})")
    emit(1, f"obase = out_ptr + n * OUT_STRIDE + t_off + u * {r_dim}")
    for a in range(r_dim):
        emit(1, f"r{a} = tl.sum(acc{a}, axis=0)")
    emit(1, "if ACCUMULATE:")
    for a in range(r_dim):
        emit(2, f"r{a} += tl.load(obase + {a}, mask=umask, other=0.0)")
    for a in range(r_dim):
        emit(1, f"tl.store(obase + {a}, r{a}, mask=umask)")
    return emit.text()


def _source_a(body: Body, name: str) -> str:
    return _source_node("a", body, name)


def _source_b(body: Body, name: str) -> str:
    return _source_node("b", body, name)


def _source_cd(body: Body, name: str) -> str:
    d1, d2, d3 = body.dim1, body.dim2, body.dim3
    m_terms = _m_terms(body)
    pairs = sorted({(i, k) for i, _, k, _ in body.nonzeros})
    xs = sorted({i for i, _ in pairs})
    gs = sorted({k for _, k in pairs})
    js = list(m_terms)
    zero = "tl.full((BE, BU), 0.0, dtype=g_ptr.dtype.element_ty)"
    emit = _Emitter()
    emit.lines.extend(_header("cd", body, name))
    emit(0, f"def {name}(")
    emit(1, "g_ptr, x_ptr, y_ptr, w_ptr, dy_ptr, dw_ptr, src_ptr, dst_ptr, itab_ptr, ctab_ptr,")
    emit(1, "SEC, NT, E, U, G_STRIDE, X_STRIDE, Y_STRIDE, W_STRIDE, DY_STRIDE, DW_STRIDE,")
    emit(1, "SPLIT_U: tl.constexpr, PIPE_STAGES: tl.constexpr, BE: tl.constexpr, BU: tl.constexpr,")
    emit(1, "COMPUTE_DY: tl.constexpr, COMPUTE_DW: tl.constexpr, PATH_COEF: tl.constexpr, ACCUMULATE: tl.constexpr,")
    emit(0, "):")
    emit(1, '"""dy[e, b] (+)= sum_{p: b_p = b} c_p sum_u w[e, p, u] m_p[e, u]; dw[e, p, u] = c_p sum_j y[e, b, j] m_pj."""')
    emit(1, "e = tl.program_id(0).to(tl.int64) * BE + tl.arange(0, BE)")
    emit(1, "emask = e < E")
    emit(1, "ecol = e[:, None]")
    emit(1, "u_tile = tl.program_id(2).to(tl.int64) if SPLIT_U else 0")
    emit(1, "ucol = u_tile * BU + tl.arange(0, BU).to(tl.int64)[None, :]")
    emit(1, "eumask = emask[:, None] & (ucol < U)")
    emit(1, "tsec = itab_ptr + SEC + tl.program_id(1)")
    emit(1, "q_start = tl.load(tsec)")
    emit(1, "q_end = tl.load(tsec + 1)")
    emit(1, "b_off = tl.load(tsec + NT + 1)")
    emit(1, "qbase = itab_ptr + SEC + NT + NT + 1")
    emit(1, "src = tl.load(src_ptr + e, mask=emask, other=0)")
    emit(1, "dst = tl.load(dst_ptr + e, mask=emask, other=0)")
    emit(1, f"xrow = x_ptr + src[:, None] * X_STRIDE + ucol * {d1}")
    emit(1, f"grow = g_ptr + dst[:, None] * G_STRIDE + ucol * {d3}")
    emit(1, "if COMPUTE_DY:")
    emit(2, "wrow = w_ptr + ecol * W_STRIDE + ucol")
    for j in range(d2):
        emit(2, f"dacc{j} = {zero}")
    emit(1, "if COMPUTE_DW:")
    emit(2, "dwrow = dw_ptr + ecol * DW_STRIDE + ucol")
    emit(2, "ybase = y_ptr + e * Y_STRIDE + b_off")
    for j in js:
        emit(2, _load(f"y{j}", "ybase", j, "emask") + "[:, None]")
    emit(1, "for jq in tl.range(q_start, q_end, num_stages=PIPE_STAGES):")
    emit(2, "q = tl.load(qbase + jq)")
    emit(2, "prow = itab_ptr + 4 * q")
    emit(2, "xb = xrow + tl.load(prow)")
    emit(2, "gb = grow + tl.load(prow + 2)")
    emit(2, "w_off = tl.load(prow + 3)")
    emit(2, "if PATH_COEF:")
    emit(3, "c = tl.load(ctab_ptr + q)")
    for i in xs:
        emit(2, _load(f"x{i}", "xb", i, "eumask"))
    for k in gs:
        emit(2, _load(f"g{k}", "gb", k, "eumask"))
    for i, k in pairs:
        emit(2, f"p{i}_{k} = x{i} * g{k}")
    for j, terms in m_terms.items():
        emit(2, f"m{j} = " + _fma_sum([(_literal(c), f"p{i}_{k}") for i, k, c in terms], zero, literal_lhs=True))
    emit(2, "if COMPUTE_DY:")
    emit(3, "wv = tl.load(wrow + w_off, mask=eumask, other=0.0)")
    emit(3, "if PATH_COEF:")
    emit(4, "wv = wv * c")
    for j in js:
        emit(3, f"dacc{j} = tl.fma(m{j}, wv, dacc{j})")
    emit(2, "if COMPUTE_DW:")
    emit(3, "dwv = " + _fma_sum([(f"y{j}", f"m{j}") for j in js], zero))
    emit(3, "if PATH_COEF:")
    emit(4, "dwv = dwv * c")
    emit(3, "tl.store(dwrow + w_off, dwv, mask=eumask)")
    emit(1, "if COMPUTE_DY:")
    emit(2, "dybase = dy_ptr + (u_tile * E + e) * DY_STRIDE + b_off")
    for j in range(d2):
        emit(2, f"r{j} = tl.sum(dacc{j}, axis=1)")
    emit(2, "if ACCUMULATE:")
    for j in range(d2):
        emit(3, f"r{j} += tl.load(dybase + {j}, mask=emask, other=0.0)")
    for j in range(d2):
        emit(2, f"tl.store(dybase + {j}, r{j}, mask=emask)")
    return emit.text()


_GENERATORS = {"a": _source_a, "b": _source_b, "cd": _source_cd}


def generate_source(op: str, body: Body) -> str:
    """Python source of the module defining the ``op`` kernel of ``body`` (deterministic)."""
    _check_op(op)
    return _GENERATORS[op](body, kernel_name(op, body))


# ---------------------------------------------------------------------------------------------------------------------
# merged kernels: one output-stationary kernel for the groups of a target class (see the launch layer's merged module)


class Slot(NamedTuple):
    """One group of a merged kernel: its body (common coefficient folded in, as for the per-group kernel) and whether
    the kernel reads the group's per-path coefficients from the coefficient table."""

    body: Body
    path_coef: bool


_TARGET_DIM = {"a": lambda body: body.dim3, "b": lambda body: body.dim1, "cd": lambda body: body.dim2}
_MERGED_KEYS: Dict[Tuple[str, Tuple[Slot, ...]], str] = {}


def _check_slots(op: str, slots) -> Tuple[Slot, ...]:
    _check_op(op)
    slots = tuple(Slot(body, bool(path_coef)) for body, path_coef in slots)
    if not slots:
        raise ValueError("a merged kernel needs at least one group")
    dims = {_TARGET_DIM[op](slot.body) for slot in slots}
    if len(dims) != 1:
        raise ValueError(f"the groups of a merged {op!r} kernel must share their target dimension, got {sorted(dims)}")
    return slots


def merged_key(op: str, slots) -> str:
    """sha256 of a merged kernel's description: versions, operator and, per group in order, body key and coefficient
    mode (memoized)."""
    slots = _check_slots(op, slots)
    found = _MERGED_KEYS.get((op, slots))
    if found is None:
        text = "|".join([CODEGEN_VERSION, MERGED_VERSION, op] + [f"{s.body.key}:{int(s.path_coef)}" for s in slots])
        found = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if len(_MERGED_KEYS) > 4096:
            _MERGED_KEYS.clear()
        _MERGED_KEYS[op, slots] = found
    return found


def merged_kernel_name(op: str, slots) -> str:
    """Name of a generated merged function, e.g. ``sform_ma_9c1e...`` (``ma``, ``mb``, ``mcd``)."""
    return f"sform_m{op}_{merged_key(op, slots)[:16]}"


def _merged_header(op: str, slots: Tuple[Slot, ...], name: str) -> List[str]:
    shapes = ", ".join(f"{s.body.dim1}x{s.body.dim2}x{s.body.dim3}" + ("*" if s.path_coef else "") for s in slots)
    return [
        f"# Generated by te3nn.kernels.backends.triton.codegen ({CODEGEN_VERSION}, {MERGED_VERSION}); do not edit.",
        f"# kernel {name}: merged S-form operator {op!r} over {len(slots)} groups, CG bodies {shapes} "
        f"(* = per-path coefficients), {sum(len(s.body.nonzeros) for s in slots)} non-zeros",
        "# body keys: " + " ".join(s.body.key[:16] for s in slots),
        "import triton",
        "import triton.language as tl",
        "",
        "",
        "@triton.jit",
    ]


def _emit_class_section(emit: _Emitter, slots: Tuple[Slot, ...], target: str) -> None:
    """Loads of the program's target row of a class section (``[U_0..U_{M-1}]``, pointers ``[NT * M + 1]``, target
    offsets ``[NT]``, path indices): the path range bounds ``q0 .. qM`` of the groups, the target offset and the base
    of the path indices."""
    m = len(slots)
    emit(1, f"tsec = itab_ptr + SEC + {m} + tl.program_id(1) * {m}")
    for i in range(m + 1):
        emit(1, f"q{i} = tl.load(tsec + {i})" if i else "q0 = tl.load(tsec)")
    emit(1, f"{target} = tl.load(itab_ptr + SEC + {m + 1} + NT * {m} + tl.program_id(1))")
    emit(1, f"qbase = itab_ptr + SEC + {m + 1} + NT * {m + 1}")


def _source_merged_node(op: str, slots: Tuple[Slot, ...], name: str) -> str:
    """Merged node-stationary kernel (``"a"`` or ``"b"``) of the groups ``slots`` of one class: per edge tile, every
    group's paths into the program's target block, in group order, into shared accumulators; one store."""
    if op == "a":  # v = x (components i), output components k
        v, path_slot, r_dim = "x", 0, slots[0].body.dim3

        def v_dim(body):
            return body.dim1

        def pair(a, b):  # output component a = k, gathered component b = i
            return b, a

        doc = "out[n, o] = sum_{e: dst_e = n} sum_{p: o_p = o} c_p w[e, p] (x[src_e, a_p] C_p y[e, b_p]), all groups"
    else:  # v = g (components k), output components i
        v, path_slot, r_dim = "g", 2, slots[0].body.dim1

        def v_dim(body):
            return body.dim3

        def pair(a, b):  # output component a = i, gathered component b = k
            return a, b

        doc = "dx[n, a] = sum_{e: src_e = n} sum_{p: a_p = a} c_p w[e, p] (C_p y[e, b_p] g[dst_e, o_p]), all groups"
    zero = f"tl.full((BE, BU), 0.0, dtype={v}_ptr.dtype.element_ty)"
    emit = _Emitter()
    emit.lines.extend(_merged_header(op, slots, name))
    emit(0, f"def {name}(")
    emit(1, f"{v}_ptr, y_ptr, w_ptr, out_ptr, node_ptr, perm_ptr, rowptr_ptr, itab_ptr, ctab_ptr,")
    emit(1, f"SEC, NT, U, {v.upper()}_STRIDE, Y_STRIDE, W_STRIDE, OUT_STRIDE,")
    emit(1, "BE: tl.constexpr, BU: tl.constexpr, ORDERED: tl.constexpr = False,")
    emit(0, "):")
    emit(1, f'"""{doc}."""')
    emit(1, "n = tl.program_id(0).to(tl.int64)")
    emit(1, "if ORDERED:")
    emit(2, "n = tl.load(rowptr_ptr + tl.num_programs(0) + 1 + n)")
    emit(1, "u = tl.program_id(2).to(tl.int64) * BU + tl.arange(0, BU)")
    emit(1, "umask = u < U")
    emit(1, "ucol = u[None, :]")
    emit(1, "umask2 = umask[None, :]")
    emit(1, "lanes = tl.arange(0, BE)")
    _emit_class_section(emit, slots, "t_off")
    emit(1, "row_start = tl.load(rowptr_ptr + n)")
    emit(1, "row_end = tl.load(rowptr_ptr + n + 1)")
    for a in range(r_dim):
        emit(1, f"acc{a} = {zero}")
    emit(1, "for s in range(row_start, row_end, BE):")
    emit(2, "kk = s + lanes")
    emit(2, "emask = kk < row_end")
    emit(2, "e = tl.load(perm_ptr + kk, mask=emask, other=0)")
    emit(2, "node = tl.load(node_ptr + e, mask=emask, other=0)")
    emit(2, "eumask = emask[:, None] & umask2")
    emit(2, f"vnode = {v}_ptr + node[:, None] * {v.upper()}_STRIDE")
    emit(2, "yrow = y_ptr + e * Y_STRIDE")
    emit(2, "wrow = w_ptr + e[:, None] * W_STRIDE + ucol")
    for index, slot in enumerate(slots):
        body = slot.body
        t_terms = _t_terms(body)
        vs = sorted({b for b in range(v_dim(body)) for a in range(r_dim) if pair(a, b) in t_terms})
        ys = sorted({j for terms in t_terms.values() for j, _ in terms})
        emit(2, f"# group {index}: CG body {body.dim1}x{body.dim2}x{body.dim3}, {len(body.nonzeros)} non-zeros")
        emit(2, f"for jq in range(q{index}, q{index + 1}):")
        emit(3, "q = tl.load(qbase + jq)")
        emit(3, "prow = itab_ptr + 4 * q")
        emit(
            3,
            f"vb = vnode + ucol * {v_dim(body)} + " + ("tl.load(prow)" if path_slot == 0 else f"tl.load(prow + {path_slot})"),
        )
        emit(3, "yb = yrow + tl.load(prow + 1)")
        emit(3, "wv = tl.load(wrow + tl.load(prow + 3), mask=eumask, other=0.0)")
        if slot.path_coef:
            emit(3, "wv = wv * tl.load(ctab_ptr + q)")
        for b in vs:
            emit(3, _load(f"{v}{b}", "vb", b, "eumask"))
        for j in ys:
            emit(3, _load(f"y{j}", "yb", j, "emask") + "[:, None]")
        _emit_t(emit, 3, t_terms)
        for a in range(r_dim):
            terms = [f"{v}{b} * t{pair(a, b)[0]}_{pair(a, b)[1]}" for b in vs if pair(a, b) in t_terms]
            if terms:
                emit(3, f"acc{a} += wv * ({' + '.join(terms)})")
    emit(1, f"obase = out_ptr + n * OUT_STRIDE + t_off + u * {r_dim}")
    for a in range(r_dim):
        emit(1, f"r{a} = tl.sum(acc{a}, axis=0)")
    for a in range(r_dim):
        emit(1, f"tl.store(obase + {a}, r{a}, mask=umask)")
    return emit.text()


def _source_merged_cd(slots: Tuple[Slot, ...], name: str) -> str:
    """Merged edge kernel of the groups ``slots`` of one in2 class: per edge tile and target in2 block, every group's
    paths into the block, in group order (with its own channel count ``U_i``, read from the class section); ``dy``
    accumulators shared by all groups, one store; ``dw`` written once per path."""
    d2 = slots[0].body.dim2
    js_all = sorted({j for slot in slots for _, j, _, _ in slot.body.nonzeros})
    zero = "tl.full((BE, BU), 0.0, dtype=g_ptr.dtype.element_ty)"
    emit = _Emitter()
    emit.lines.extend(_merged_header("cd", slots, name))
    emit(0, f"def {name}(")
    emit(1, "g_ptr, x_ptr, y_ptr, w_ptr, dy_ptr, dw_ptr, src_ptr, dst_ptr, itab_ptr, ctab_ptr,")
    emit(1, "SEC, NT, E, G_STRIDE, X_STRIDE, Y_STRIDE, W_STRIDE, DY_STRIDE, DW_STRIDE,")
    emit(1, "SPLIT_U: tl.constexpr, PIPE_STAGES: tl.constexpr, BE: tl.constexpr, BU: tl.constexpr,")
    emit(1, "COMPUTE_DY: tl.constexpr, COMPUTE_DW: tl.constexpr,")
    emit(0, "):")
    emit(1, '"""dy[e, b] = sum_{p: b_p = b} c_p sum_u w[e, p, u] m_p[e, u]; dw[e, p, u] = c_p sum_j y[e, b, j] m_pj."""')
    emit(1, "e = tl.program_id(0).to(tl.int64) * BE + tl.arange(0, BE)")
    emit(1, "emask = e < E")
    emit(1, "ecol = e[:, None]")
    emit(1, "u_tile = tl.program_id(2).to(tl.int64) if SPLIT_U else 0")
    emit(1, "ucol = u_tile * BU + tl.arange(0, BU).to(tl.int64)[None, :]")
    _emit_class_section(emit, slots, "b_off")
    emit(1, "src = tl.load(src_ptr + e, mask=emask, other=0)")
    emit(1, "dst = tl.load(dst_ptr + e, mask=emask, other=0)")
    emit(1, "xsrc = x_ptr + src[:, None] * X_STRIDE")
    emit(1, "gdst = g_ptr + dst[:, None] * G_STRIDE")
    emit(1, "if COMPUTE_DY:")
    emit(2, "wrow = w_ptr + ecol * W_STRIDE + ucol")
    for j in range(d2):
        emit(2, f"dacc{j} = {zero}")
    emit(1, "if COMPUTE_DW:")
    emit(2, "dwrow = dw_ptr + ecol * DW_STRIDE + ucol")
    emit(2, "ybase = y_ptr + e * Y_STRIDE + b_off")
    for j in js_all:
        emit(2, _load(f"y{j}", "ybase", j, "emask") + "[:, None]")
    for index, slot in enumerate(slots):
        body = slot.body
        m_terms = _m_terms(body)
        pairs = sorted({(i, k) for i, _, k, _ in body.nonzeros})
        js = list(m_terms)
        emit(1, f"# group {index}: CG body {body.dim1}x{body.dim2}x{body.dim3}, {len(body.nonzeros)} non-zeros")
        emit(1, f"eumask{index} = emask[:, None] & (ucol < tl.load(itab_ptr + SEC + {index}))")
        emit(1, f"for jq in tl.range(q{index}, q{index + 1}, num_stages=PIPE_STAGES):")
        emit(2, "q = tl.load(qbase + jq)")
        emit(2, "prow = itab_ptr + 4 * q")
        emit(2, f"xb = xsrc + ucol * {body.dim1} + tl.load(prow)")
        emit(2, f"gb = gdst + ucol * {body.dim3} + tl.load(prow + 2)")
        emit(2, "w_off = tl.load(prow + 3)")
        if slot.path_coef:
            emit(2, "c = tl.load(ctab_ptr + q)")
        for i in sorted({i for i, _ in pairs}):
            emit(2, _load(f"x{i}", "xb", i, f"eumask{index}"))
        for k in sorted({k for _, k in pairs}):
            emit(2, _load(f"g{k}", "gb", k, f"eumask{index}"))
        for i, k in pairs:
            emit(2, f"p{i}_{k} = x{i} * g{k}")
        for j, terms in m_terms.items():
            emit(2, f"m{j} = " + _fma_sum([(_literal(c), f"p{i}_{k}") for i, k, c in terms], zero, literal_lhs=True))
        emit(2, "if COMPUTE_DY:")
        emit(3, f"wv = tl.load(wrow + w_off, mask=eumask{index}, other=0.0)")
        if slot.path_coef:
            emit(3, "wv = wv * c")
        for j in js:
            emit(3, f"dacc{j} = tl.fma(m{j}, wv, dacc{j})")
        emit(2, "if COMPUTE_DW:")
        emit(3, "dwv = " + _fma_sum([(f"y{j}", f"m{j}") for j in js], zero))
        if slot.path_coef:
            emit(3, "dwv = dwv * c")
        emit(3, f"tl.store(dwrow + w_off, dwv, mask=eumask{index})")
    emit(1, "if COMPUTE_DY:")
    emit(2, "dybase = dy_ptr + (u_tile * E + e) * DY_STRIDE + b_off")
    for j in range(d2):
        emit(2, f"r{j} = tl.sum(dacc{j}, axis=1)")
    for j in range(d2):
        emit(2, f"tl.store(dybase + {j}, r{j}, mask=emask)")
    return emit.text()


def generate_merged_source(op: str, slots) -> str:
    """Python source of the module defining the merged ``op`` kernel of the groups ``slots`` (a sequence of `Slot` or
    ``(body, path_coef)`` pairs sharing their target dimension; deterministic)."""
    slots = _check_slots(op, slots)
    name = merged_kernel_name(op, slots)
    return _source_merged_cd(slots, name) if op == "cd" else _source_merged_node(op, slots, name)


# ---------------------------------------------------------------------------------------------------------------------
# on-disk cache and loading


def cache_dir() -> str:
    """Directory of the generated sources: ``$TE3NN_CACHE_DIR`` or ``~/.cache/te3nn/triton``."""
    path = os.environ.get("TE3NN_CACHE_DIR")
    if not path:
        path = os.path.join(os.path.expanduser("~"), ".cache", "te3nn", "triton")
    return path


_PROCESS_DIR: List[str] = []  # the last-resort private temporary directory of this process (removed at exit)
_WARNED = set()


def _restrict(path: str) -> None:
    """Set mode 0700 on the real directory ``path`` (opened without following symlinks; it must belong to us)."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            raise OSError(f"{path} changed while its permissions were restricted")
        os.fchmod(fd, 0o700)
    finally:
        os.close(fd)


def _private_dir(path: str, strict: bool) -> Tuple[bool, str]:
    """Make ``path`` a directory that only this user can write to: ``(usable, reason if not)``.

    A missing directory is created with mode 0700. An existing real directory (not a symlink) of this user that others
    may write to (``strict``, the shared temporary directory: may access at all), e.g. a job cache made by ``mkdir -p``
    under umask 002, is restricted to mode 0700. Refused: another owner, not a directory, any symlink when ``strict``, a
    symlink to a directory others can write to.
    """
    try:
        os.makedirs(path, mode=0o700, exist_ok=True)
        link = stat.S_ISLNK(os.lstat(path).st_mode)
        st = os.stat(path)
    except OSError as e:
        return False, f"cannot create or inspect it ({e})"
    if link and strict:
        return False, "it is a symbolic link"
    if not stat.S_ISDIR(st.st_mode):
        return False, "it is not a directory"
    if os.name != "nt":  # POSIX ownership and permission bits
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            return False, f"it belongs to uid {st.st_uid}"
        loose = 0o077 if strict else (stat.S_IWGRP | stat.S_IWOTH)
        if st.st_mode & loose:
            if link:
                return False, "it is a symbolic link to a directory that other users can write to"
            try:
                _restrict(path)
            except OSError as e:
                return False, f"its mode {oct(stat.S_IMODE(st.st_mode))} cannot be restricted to 0700 ({e})"
            logger.info("te3nn: restricted %s to mode 0700 (was %s)", path, oct(stat.S_IMODE(st.st_mode)))
    if not os.access(path, os.W_OK | os.X_OK):
        return False, "it is not writable"
    return True, ""


def _process_dir() -> str:
    if not _PROCESS_DIR or not os.path.isdir(_PROCESS_DIR[0]):
        path = tempfile.mkdtemp(prefix="te3nn-triton-")
        atexit.register(shutil.rmtree, path, True)
        _PROCESS_DIR[:] = [path]
    return _PROCESS_DIR[0]


def _warn_once(key, message: str, *args) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(message, *args)


def _writable_dir() -> str:
    """The configured cache directory, else ``<tmp>/te3nn-triton-<uid>``, else a private temporary directory of this
    process (removed at exit); every directory goes through `_private_dir`, and a fallback is logged (once)."""
    path = cache_dir()
    usable, reason = _private_dir(path, strict=False)
    if usable:
        return path
    user = os.getuid() if hasattr(os, "getuid") else "user"
    fallback = os.path.join(tempfile.gettempdir(), f"te3nn-triton-{user}")
    usable, fallback_reason = _private_dir(fallback, strict=True)
    if usable:
        _warn_once((path, fallback), "te3nn: Triton kernel sources go to %s: %s is not usable (%s)", fallback, path, reason)
        return fallback
    private = _process_dir()
    _warn_once(
        (path, private),
        "te3nn: Triton kernel sources go to the temporary directory %s (removed at exit): %s is not usable (%s), "
        "nor is %s (%s)",
        private,
        path,
        reason,
        fallback,
        fallback_reason,
    )
    return private


def source_path(source: str, directory: Optional[str] = None) -> str:
    """Write ``source`` (unless the file already holds exactly it) as ``te3nn_<sha256>.py`` and return the path
    (atomic, process-safe; a file with other content, e.g. truncated or tampered with, is replaced)."""
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    directory = _writable_dir() if directory is None else directory
    path = os.path.join(directory, f"te3nn_{digest[:32]}.py")
    try:
        with open(path, "r", encoding="utf-8") as f:
            if f.read() == source:
                return path
    except (OSError, UnicodeError):
        pass
    # unique private temporary file in the same directory, then an atomic rename
    fd, tmp = tempfile.mkstemp(prefix=f".te3nn_{digest[:16]}.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(source)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def _interpret() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def _exec_module(source: str, path: str, module_name: str):
    """Execute ``source`` as the module ``module_name`` with ``__file__ = path``.

    The code is compiled from the in-memory source, never imported: no ``__pycache__`` bytecode is read or written, and
    the file on disk is not re-read. ``linecache`` serves the same text to `inspect` (``triton.jit`` reads the source of
    the kernel through it), so Triton compiles exactly what was generated even if the file changes afterwards.
    """
    linecache.cache[path] = (len(source), None, source.splitlines(True), path)  # mtime None: never invalidated
    module = types.ModuleType(module_name)
    module.__file__ = path
    sys.modules[module_name] = module
    try:
        exec(compile(source, path, "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


def _load_cached(key: Tuple[str, str, bool], name, make_source, owner: Optional[set] = None) -> Any:
    """The cached kernel ``key = (op, source key, interpret)``, else the function ``name()`` of the module executed from
    ``make_source()``.

    ``owner`` (a set of keys, e.g. the one of a `te3nn.kernels.backends.triton.launch.Plan`) takes a reference on the
    kernel the first time it loads it; `release` drops the references of an owner, and a kernel whose last reference is
    dropped is removed from the in-process caches (its module, its ``linecache`` text), so that a process going through
    many constant sets (e.g. ``conv.edge_scale`` values) does not keep every kernel it ever generated. Callers holding
    the kernel object keep it working; the source file on disk (a content-addressed cache) is kept.
    """
    kernel = _KERNELS.get(key)
    if kernel is not None and (owner is None or key in owner):
        return kernel
    with _LOCK:
        _drain()
        kernel = _KERNELS.get(key)
        if kernel is None:
            source = make_source()
            path = source_path(source)
            module_name = f"_te3nn_triton_{os.path.basename(path)[:-3]}" + ("_interpret" if key[2] else "")
            kernel = getattr(_exec_module(source, path, module_name), name())
            _KERNELS[key] = kernel
            _LOADED[key] = (module_name, path)
        if owner is not None and key not in owner:
            owner.add(key)
            _REFS[key] = _REFS.get(key, 0) + 1
    return kernel


def release(keys) -> None:
    """Drop one reference per key of ``keys`` (an owner set of `_load_cached`, emptied); unreferenced kernels leave the
    in-process caches.

    Called from a `weakref.finalize` of the owner, i.e. possibly by the garbage collector inside a section holding
    ``_LOCK``: it never blocks, the references are queued and dropped now if the lock is free, else by the next load.
    """
    _PENDING.extend(list(keys))
    keys.clear()
    if _LOCK.acquire(blocking=False):
        try:
            _drain()
        finally:
            _LOCK.release()


def _drain() -> None:
    """Drop the queued references (`release`); the caller holds ``_LOCK``."""
    while _PENDING:
        key = _PENDING.pop()
        count = _REFS.get(key, 0) - 1
        if count > 0:
            _REFS[key] = count
            continue
        _REFS.pop(key, None)
        _KERNELS.pop(key, None)
        loaded = _LOADED.pop(key, None)
        if loaded is not None:
            module_name, path = loaded
            sys.modules.pop(module_name, None)
            if not any(p == path for _, p in _LOADED.values()):
                linecache.cache.pop(path, None)


def load_kernel(op: str, body: Body, source: Optional[str] = None, owner: Optional[set] = None):
    """The ``@triton.jit`` kernel of ``(op, body)``, generated, written and loaded on first use (thread-safe).

    ``source`` may pass the already generated source (it must be ``generate_source(op, body)``). Under
    ``TRITON_INTERPRET=1`` the module is executed again, so that ``triton.jit`` returns an interpreted function.
    ``owner`` takes a reference on the kernel (see `_load_cached` and `release`).
    """
    return _load_cached(
        (op, body.key, _interpret()),
        lambda: kernel_name(op, body),
        lambda: generate_source(op, body) if source is None else source,
        owner,
    )


def load_merged_kernel(op: str, slots, source: Optional[str] = None, owner: Optional[set] = None):
    """The merged ``@triton.jit`` kernel of ``(op, slots)`` (`generate_merged_source`), generated, written and loaded on
    first use like `load_kernel`; ``source`` may pass the already generated source."""
    slots = _check_slots(op, slots)
    return _load_cached(
        ("m" + op, merged_key(op, slots), _interpret()),
        lambda: merged_kernel_name(op, slots),
        lambda: generate_merged_source(op, slots) if source is None else source,
        owner,
    )


_CD_REDUCTION = """\
import triton
import triton.language as tl


@triton.jit
def sform_reduce_dy(partials_ptr, dy_ptr, N, TILE_COUNT: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    value = tl.load(partials_ptr + i, mask=mask, other=0.0)
    for tile in tl.static_range(1, TILE_COUNT):
        value += tl.load(partials_ptr + tile * N + i, mask=mask, other=0.0)
    tl.store(dy_ptr + i, value, mask=mask)
"""


def load_cd_reduction(owner: set):
    """Reduce channel-tile partials in an invariant order without atomics."""
    digest = hashlib.sha256(_CD_REDUCTION.encode("utf-8")).hexdigest()
    return _load_cached(("reduce_dy", digest, _interpret()), lambda: "sform_reduce_dy", lambda: _CD_REDUCTION, owner)
