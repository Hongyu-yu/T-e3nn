r"""Label-free lowering IR for per-sample-weight ``uvu`` tensor products.

The IR describes *what* a numerical kernel has to compute and nothing else:

* the block table of each operand (``mul``, ``dim``, column offset, label) in e3nn's ``mul_ir`` layout,
* the path table ``(i_in1, i_in2, i_out, connection_mode, has_weight, path_weight)`` with the weight offset of every path,
* the paths grouped by Clebsch-Gordan *body* and ``(mul1, mul2)``, with complete :math:`a \times b` grids marked,
* a canonical sha256 key (``ir.key``) that is stable for a given problem and changes with labels or paths.

The grading labels (parity, time reversal, ...) only decide *which* paths exist; the kernels never look at them. They are
kept as strings in the IR (and enter the key) so that two problems that differ only by labels never share a cache entry.

A path computes, for every sample (edge) and with ``C`` its body of shape ``[d1, d2, d3]``,

.. math::

    \mathrm{out}_o[u, k] \mathrel{+}= c_p \sum_{v, i, j} C[i, j, k]\, x_a[u, i]\, y_b[v, j]\, w_p[u, v]

where :math:`c_p` is ``path_weight`` (already containing every normalization factor) times ``ir.scale``, and
:math:`w_p` is the ``[mul1, mul2]`` slice of the per-sample weight vector (paths concatenated in instruction order,
exactly like `te3nn.o3.TensorProduct`).

The body protocol is ``body_fn(ir1, ir2, ir3) -> Tensor[d1, d2, d3]`` (float64) and ``key_fn(ir1, ir2, ir3) -> Hashable``,
where equal keys must mean equal bodies. For the existing ``(l, p, t)`` irreps the body is ``wigner_3j(l1, l2, l3)`` and
the key ``("o3", l1, l2, l3)`` (`o3_body`, `o3_body_key`).

Only ``connection_mode == "uvu"`` with ``has_weight=True`` is supported; anything else raises `NotImplementedError`.

**Problem strings.** Operators receive a problem as a string (``ir.problem``): ``"te3nn-problem/1:<key>:<payload>"``
where the payload is the canonical text (zlib, base64). `decode_problem` rebuilds the IR from it, the CG bodies from
their ``("o3", l1, l2, l3)`` / ``("o3xo3", (l1, l2, l3), (lam1, lam2, lam3))`` keys, and checks the result against the
key, so that a program saved with ``torch.export.save`` runs in a fresh process (`te3nn.kernels.ops.get_problem`).
"""
import ast
import base64
import hashlib
import numbers
import zlib
from typing import Any, Callable, Hashable, List, NamedTuple, Optional, Sequence, Tuple

import torch

__all__ = [
    "IR_VERSION",
    "PROBLEM_PREFIX",
    "problem_key",
    "decode_problem",
    "BlockIR",
    "PathIR",
    "GroupIR",
    "TPProblemIR",
    "ErasedProblem",
    "lower_problem",
    "lower_tensor_product",
    "erase_labels",
    "o3_body",
    "o3_body_key",
    "body_from_key",
    "body_factors_from_key",
    "dual_edge_layout",
    "body_shape_from_key",
    "is_self_describing",
    "MAX_PROBLEM_TEXT",
    "MAX_BODY_DEGREE",
    "MAX_BODY_ELEMENTS",
]

IR_VERSION = "te3nn.kernels.ir/1"
PROBLEM_PREFIX = "te3nn-problem/1:"


class BlockIR(NamedTuple):
    """One ``mul x ir`` block of an operand (``mul_ir`` layout: ``[mul, dim]`` row-major)."""

    mul: int
    dim: int
    offset: int
    label: str
    ir: Any

    @property
    def size(self) -> int:
        return self.mul * self.dim


class PathIR(NamedTuple):
    """One instruction. ``path_weight`` includes all normalization; ``body`` indexes ``TPProblemIR.bodies``."""

    i_in1: int
    i_in2: int
    i_out: int
    connection_mode: str
    has_weight: bool
    path_weight: float
    body: int
    weight_offset: int
    weight_numel: int


class GroupIR(NamedTuple):
    r"""Paths sharing one CG body and one ``(mul1, mul2)``.

    ``paths``, ``in1_blocks``, ``in2_blocks`` and ``out_blocks`` are aligned (one entry per path, in group order).
    If ``grid`` is true the paths form the complete grid ``in1_set x in2_set`` and the group order is in2-block major:
    path ``q = ib * len(in1_set) + ia`` uses ``in1_set[ia]`` and ``in2_set[ib]``.
    ``coefficient`` is the common ``path_weight`` of all paths, or ``None`` if they differ.
    """

    body: int
    mul1: int
    mul2: int
    dim1: int
    dim2: int
    dim3: int
    paths: Tuple[int, ...]
    in1_blocks: Tuple[int, ...]
    in2_blocks: Tuple[int, ...]
    out_blocks: Tuple[int, ...]
    grid: bool
    coefficient: Optional[float]

    @property
    def in1_set(self) -> Tuple[int, ...]:
        """Sorted distinct in1 blocks of the group."""
        return tuple(sorted(set(self.in1_blocks)))

    @property
    def in2_set(self) -> Tuple[int, ...]:
        """Sorted distinct in2 blocks of the group."""
        return tuple(sorted(set(self.in2_blocks)))

    @property
    def num_paths(self) -> int:
        return len(self.paths)


class ErasedProblem(NamedTuple):
    """Upstream-e3nn view of an O3T problem: ``(l, p, t) -> (l, p)``, block order and duplicates kept (no simplify)."""

    irreps_in1: str
    irreps_in2: str
    irreps_out: str
    instructions: List[Tuple[int, int, int, str, bool, float]]


def _canonical(obj) -> str:
    """Deterministic text for (nested tuples of) ints, floats, strings and bools."""
    if obj is None:
        return "N"
    if isinstance(obj, bool):
        return "T" if obj else "F"
    if isinstance(obj, str):
        return "s" + repr(obj)
    if isinstance(obj, numbers.Integral):
        return "i" + str(int(obj))
    if isinstance(obj, numbers.Real):
        return "f" + float(obj).hex()
    if isinstance(obj, (tuple, list)):
        return "(" + ",".join(_canonical(o) for o in obj) + ")"
    return "r" + repr(obj)


def _as_blocks(irreps, labels, name) -> Tuple[BlockIR, ...]:
    if isinstance(irreps, str):
        from te3nn.o3._irreps import Irreps  # lazy: te3nn.kernels must not import te3nn.o3 at module import time

        irreps = Irreps(irreps)
    pairs = []
    for item in irreps:
        mul, ir = item
        if not isinstance(mul, numbers.Integral) or int(mul) < 0:
            raise ValueError(f"{name}: multiplicity must be a non-negative integer, got {mul!r}")
        dim = ir.dim
        if not isinstance(dim, numbers.Integral) or int(dim) < 1:
            raise ValueError(f"{name}: ir.dim must be a positive integer, got {dim!r} for {ir!r}")
        pairs.append((int(mul), int(dim), ir))
    if labels is None:
        labels = [str(ir) for _, _, ir in pairs]
    labels = list(labels)
    if len(labels) != len(pairs) or not all(isinstance(s, str) for s in labels):
        raise ValueError(f"{name}: labels must be {len(pairs)} strings, got {labels!r}")
    blocks = []
    offset = 0
    for (mul, dim, ir), label in zip(pairs, labels):
        blocks.append(BlockIR(mul, dim, offset, label, ir))
        offset += mul * dim
    return tuple(blocks)


def _as_path(path) -> Tuple[int, int, int, str, bool, float]:
    if hasattr(path, "connection_mode"):  # e3nn Instruction (or anything shaped like it)
        fields = (path.i_in1, path.i_in2, path.i_out, path.connection_mode, path.has_weight, path.path_weight)
    else:
        fields = tuple(path)
        if len(fields) < 6:
            raise ValueError(
                "paths must be (i_in1, i_in2, i_out, connection_mode, has_weight, path_weight) with the final, "
                f"normalized path_weight; got {path!r}"
            )
        fields = fields[:6]
    i1, i2, io, mode, has_weight, path_weight = fields
    return int(i1), int(i2), int(io), str(mode), bool(has_weight), float(path_weight)


class TPProblemIR:
    r"""Lowered, label-free description of a per-sample-weight ``uvu`` tensor product (pure data).

    Built by `lower_problem` / `lower_tensor_product`; treat instances as immutable.

    Attributes
    ----------
    in1, in2, out : tuple of `BlockIR`
    paths : tuple of `PathIR`
    groups : tuple of `GroupIR`
    body_keys : tuple
        canonical key of each distinct body
    bodies : tuple of `torch.Tensor`
        float64 CPU tensors ``[d1, d2, d3]``
    weight_numel : int
    scale : float
        global factor applied to every path coefficient (e.g. a convolution's ``edge_scale``)
    key : str
        sha256 hex digest of the canonical description
    base_key : str
        ``key`` of the problem without its scale
    """

    def __init__(self, in1, in2, out, paths, body_keys, bodies, scale=1.0):
        self.in1 = tuple(in1)
        self.in2 = tuple(in2)
        self.out = tuple(out)
        self.paths = tuple(paths)
        self.body_keys = tuple(body_keys)
        self._bodies = None if bodies is None else tuple(bodies)
        self.scale = float(scale)
        self.weight_numel = sum(p.weight_numel for p in self.paths)
        self.groups = _build_groups(self)
        self.canonical = _canonical_text(self)
        self.key = hashlib.sha256(self.canonical.encode("utf-8")).hexdigest()
        self._dims = _operand_dims(self)

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "bodies" in state:  # Older pickles stored the eagerly constructed tuple under its public name.
            self._bodies = self.__dict__.pop("bodies")
        if "_dims" not in state:  # pickled before the sizes were cached
            self._dims = _operand_dims(self)

    @property
    def bodies(self) -> Tuple[torch.Tensor, ...]:
        """Dense CG bodies for consumers such as folded, materialized on first use for standard decoupled irreps."""
        if self._bodies is None:
            self._bodies = tuple(body_from_key(key) for key in self.body_keys)
        return self._bodies

    # --- derived sizes (cached: kernels read them on every launch) ---
    @property
    def dim_in1(self) -> int:
        return self._dims[0]

    @property
    def dim_in2(self) -> int:
        return self._dims[1]

    @property
    def dim_out(self) -> int:
        return self._dims[2]

    @property
    def problem(self) -> str:
        """Self-describing problem string ``"te3nn-problem/1:<key>:<payload>"`` passed to the operators.

        The payload is the canonical text, compressed (zlib) and base64-encoded: about 2 KB for a SpinGNN layer
        (211 paths). `decode_problem` rebuilds the IR from it, so a traced or exported program does not depend on the
        process-local registry of `te3nn.kernels.ops`.
        """
        cached = self.__dict__.get("_problem")
        if cached is None:
            payload = base64.urlsafe_b64encode(zlib.compress(self.canonical.encode("utf-8"), 9)).decode("ascii")
            cached = PROBLEM_PREFIX + self.key + ":" + payload
            self._problem = cached
        return cached

    @property
    def base_key(self) -> str:
        """Key of the same problem with ``scale = 1`` (``key`` itself for an unscaled problem): problems that differ by
        their scale only (`with_scale`, a convolution's ``edge_scale``) share it, and with it everything that does not
        depend on the scale (e.g. the layout tables of the folded kernels)."""
        cached = self.__dict__.get("_base_key")
        if cached is None:
            if self.scale == 1.0:
                cached = self.key
            else:
                lines = self.canonical.split("\n", 2)
                lines[1] = "scale:" + _canonical(1.0)  # (the second line of `_canonical_text`)
                cached = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
            self._base_key = cached
        return cached

    @property
    def labels(self) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
        return tuple(b.label for b in self.in1), tuple(b.label for b in self.in2), tuple(b.label for b in self.out)

    @property
    def num_paths(self) -> int:
        return len(self.paths)

    def coefficient(self, path: int) -> float:
        """Coefficient of path ``path`` as applied by kernels: ``path_weight * scale``."""
        return self.paths[path].path_weight * self.scale

    def with_scale(self, factor: float) -> "TPProblemIR":
        """Copy of the problem with every coefficient multiplied by ``factor`` (new key unless ``factor == 1``)."""
        factor = float(factor)
        if factor == 1.0:
            return self
        scaled = TPProblemIR(self.in1, self.in2, self.out, self.paths, self.body_keys, self._bodies, self.scale * factor)
        if self.__dict__.get("_standard_bodies", False):
            scaled._standard_bodies = True
        return scaled

    def __eq__(self, other):
        return isinstance(other, TPProblemIR) and other.key == self.key

    def __hash__(self):
        return hash(self.key)

    def __repr__(self):
        ngrid = sum(g.grid for g in self.groups)
        return (
            f"TPProblemIR(key={self.key[:12]}, paths={len(self.paths)}, groups={len(self.groups)} ({ngrid} grid), "
            f"dims={self.dim_in1}x{self.dim_in2}->{self.dim_out}, weight_numel={self.weight_numel}, scale={self.scale!r})"
        )


def _build_groups(ir: TPProblemIR) -> Tuple[GroupIR, ...]:
    buckets = {}
    order = []
    for index, p in enumerate(ir.paths):
        if p.weight_numel == 0:
            continue  # a zero-multiplicity path contributes nothing and owns no weights
        mul1, mul2 = ir.in1[p.i_in1].mul, ir.in2[p.i_in2].mul
        gkey = (p.body, mul1, mul2)
        if gkey not in buckets:
            buckets[gkey] = []
            order.append(gkey)
        buckets[gkey].append(index)
    groups = []
    for gkey in order:
        body, mul1, mul2 = gkey
        members = buckets[gkey]
        pairs = [(ir.paths[q].i_in1, ir.paths[q].i_in2) for q in members]
        set1, set2 = sorted({a for a, _ in pairs}), sorted({b for _, b in pairs})
        grid = len(members) == len(set1) * len(set2) and len(set(pairs)) == len(members)
        if grid:
            members = sorted(members, key=lambda q: (ir.paths[q].i_in2, ir.paths[q].i_in1))
        weights = {ir.paths[q].path_weight for q in members}
        path = ir.paths[members[0]]
        d1, d2, d3 = ir.in1[path.i_in1].dim, ir.in2[path.i_in2].dim, ir.out[path.i_out].dim
        groups.append(
            GroupIR(
                body=body,
                mul1=mul1,
                mul2=mul2,
                dim1=int(d1),
                dim2=int(d2),
                dim3=int(d3),
                paths=tuple(members),
                in1_blocks=tuple(ir.paths[q].i_in1 for q in members),
                in2_blocks=tuple(ir.paths[q].i_in2 for q in members),
                out_blocks=tuple(ir.paths[q].i_out for q in members),
                grid=grid,
                coefficient=weights.pop() if len(weights) == 1 else None,
            )
        )
    return tuple(groups)


def _canonical_text(ir: TPProblemIR) -> str:
    lines = [IR_VERSION, "scale:" + _canonical(ir.scale)]
    for name, blocks in (("in1", ir.in1), ("in2", ir.in2), ("out", ir.out)):
        lines.append(name + ":" + _canonical([(b.mul, b.dim, b.label) for b in blocks]))
    lines.append("bodies:" + _canonical(list(ir.body_keys)))
    for p in ir.paths:
        lines.append("path:" + _canonical((p.i_in1, p.i_in2, p.i_out, p.connection_mode, p.has_weight, p.path_weight, p.body)))
    return "\n".join(lines)


def _operand_dims(ir: "TPProblemIR") -> Tuple[int, int, int]:
    return sum(b.size for b in ir.in1), sum(b.size for b in ir.in2), sum(b.size for b in ir.out)


# ---------------------------------------------------------------------------------------------------------------------
# self-describing problem strings


def problem_key(problem: str) -> str:
    """The IR key (sha256 hex digest) of a problem string (``ir.problem``) or of a bare key."""
    if problem.startswith(PROBLEM_PREFIX):
        return problem[len(PROBLEM_PREFIX) : len(PROBLEM_PREFIX) + 64]
    return problem


def _parse_at(text: str, pos: int):
    """Inverse of `_canonical` (for None, bools, ints, floats, strings and tuples): ``(value, next position)``."""
    if pos >= len(text):
        raise ValueError("unexpected end of the canonical text")
    c = text[pos]
    if c in "NTF":
        return {"N": None, "T": True, "F": False}[c], pos + 1
    if c in "if":
        end = pos + 1
        while end < len(text) and text[end] not in ",)":
            end += 1
        token = text[pos + 1 : end]
        return (int(token) if c == "i" else float.fromhex(token)), end
    if c == "s":
        quote, end = text[pos + 1], pos + 2
        while end < len(text) and text[end] != quote:
            end += 2 if text[end] == "\\" else 1
        if end >= len(text) or quote not in "'\"":
            raise ValueError(f"unterminated string in the canonical text at {pos}")
        return ast.literal_eval(text[pos + 1 : end + 1]), end + 1
    if c == "(":
        items, pos = [], pos + 1
        if text[pos : pos + 1] == ")":
            return (), pos + 1
        while True:
            item, pos = _parse_at(text, pos)
            items.append(item)
            if text[pos : pos + 1] == ",":
                pos += 1
            elif text[pos : pos + 1] == ")":
                return tuple(items), pos + 1
            else:
                raise ValueError(f"expected ',' or ')' in the canonical text at {pos}")
    raise ValueError(f"cannot parse the canonical text at {pos}: {text[pos:pos + 24]!r}")


def _parse_canonical(text: str):
    value, end = _parse_at(text, 0)
    if end != len(text):
        raise ValueError(f"trailing data in the canonical text: {text[end:end + 24]!r}")
    return value


def _irrep_from_label(label: str, dim: int):
    """The irrep object of a block label when it parses (``"1oe"``: `te3nn.o3.Irrep`, ``"1o|1o"``: `te3nn.o3.DIrrep`) with
    the right dimension, else ``None`` (kernels never read it)."""
    from te3nn.o3._decoupled import DIrrep  # lazy
    from te3nn.o3._irreps import Irrep

    for cls in (DIrrep, Irrep) if "|" in label else (Irrep,):
        try:
            ir = cls(label)
        except (ValueError, TypeError, KeyError, IndexError):
            continue
        if ir.dim == dim:
            return ir
    return None


MAX_PROBLEM_TEXT = 8 * 1024 * 1024  # bytes of canonical text a problem string may decompress to
MAX_BODY_DEGREE = 12  # largest degree (l or lam) of a CG body rebuilt from its key
# Elements of all the CG bodies of a problem rebuilt from its string (128 MB of float64). The complete O(3) x O(3)
# problem with l <= 3 and lam <= 2 (510 bodies) has 2.1e6 elements, the one with l <= 3 and lam <= 3 1.2e7, every O(3)
# body up to degree 12 together 4.0e6; one o3xo3 body of degree 12 alone would have 625^3 = 2.4e8.
MAX_BODY_ELEMENTS = 1 << 24


def body_shape_from_key(key) -> Tuple[int, int, int]:
    """Shape ``(d1, d2, d3)`` of the body `body_from_key` builds for ``key``, without building anything.

    Raises `ValueError` for a key that is not self-describing: anything but ``("o3", l1, l2, l3)`` and ``("o3xo3",
    (l1, l2, l3), (lam1, lam2, lam3))`` with integer degrees in ``[0, MAX_BODY_DEGREE]`` that satisfy the triangle
    rule."""

    def degrees(values):
        return (
            isinstance(values, tuple)
            and len(values) == 3
            and all(type(v) is int and 0 <= v <= MAX_BODY_DEGREE for v in values)
        )

    def triangle(values):
        return abs(values[0] - values[1]) <= values[2] <= values[0] + values[1]

    if isinstance(key, tuple) and len(key) == 4 and key[0] == "o3" and degrees(tuple(key[1:])):
        triples = (tuple(key[1:]),)
    elif isinstance(key, tuple) and len(key) == 3 and key[0] == "o3xo3" and degrees(key[1]) and degrees(key[2]):
        triples = (key[1], key[2])
    else:
        raise ValueError(
            f"cannot rebuild the CG body of key {key!r}: only 'o3' and 'o3xo3' bodies with degrees <= {MAX_BODY_DEGREE} "
            "are self-describing"
        )
    if not all(triangle(triple) for triple in triples):
        raise ValueError(f"cannot rebuild the CG body of key {key!r}: its degrees violate the triangle rule")
    shape = [1, 1, 1]
    for triple in triples:
        for slot, degree in enumerate(triple):
            shape[slot] *= 2 * degree + 1
    return shape[0], shape[1], shape[2]


def body_factors_from_key(key) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lattice and spin CG tensors in the same axis order as the decoupled dense body, both float64 on CPU."""
    body_shape_from_key(key)
    if key[0] != "o3xo3":
        raise ValueError(f"expected a decoupled CG key, got {key!r}")
    from te3nn.o3._wigner import wigner_3j

    lattice = wigner_3j(*key[1], dtype=torch.float64, device="cpu")
    spin = wigner_3j(*key[2], dtype=torch.float64, device="cpu")
    return lattice, spin


def dual_edge_layout(ir: TPProblemIR) -> Tuple[int, int, Tuple[Tuple[int, int], ...]]:
    """Widths and per-edge-block offsets for separate lattice and spin harmonic vectors.

    Degree l occupies [l², (l+1)²) in each factor. Repeated blocks refer to the same factors and truncating
    the list of product blocks preserves their offsets. Each active edge block has one copy of its irrep.
    """
    offsets = []
    lattice_width = spin_width = 0
    for block in ir.in2:
        if not hasattr(block.ir, "lam") or block.mul not in (0, 1):
            raise ValueError("dual edge factors require decoupled edge blocks with multiplicity one")
        l, lam = block.ir.l, block.ir.lam
        offsets.append((l * l, lam * lam))
        if block.mul:
            lattice_width = max(lattice_width, (l + 1) ** 2)
            spin_width = max(spin_width, (lam + 1) ** 2)
    return lattice_width, spin_width, tuple(offsets)


def body_from_key(key) -> torch.Tensor:
    """Rebuild a CG body from its key: ``("o3", l1, l2, l3)`` (`o3_body`) or ``("o3xo3", (l1, l2, l3), (lam1, lam2,
    lam3))`` (``decoupled_clebsch_gordan``), degrees at most `MAX_BODY_DEGREE`. Other keys raise `ValueError` (their
    bodies are not self-describing, see `body_shape_from_key`)."""
    body_shape_from_key(key)  # validates the key
    if key[0] == "o3":
        from te3nn.o3._wigner import wigner_3j  # lazy: leaf module

        return wigner_3j(key[1], key[2], key[3], dtype=torch.float64, device="cpu")
    from te3nn.o3._decoupled import DIrrep, decoupled_clebsch_gordan  # lazy

    irreps = [DIrrep(l, 1, lam, 1) for l, lam in zip(key[1], key[2])]  # parities are labels only
    return decoupled_clebsch_gordan(*irreps)


def _check_bodies(what: str, body_keys, uses) -> List[Tuple[int, int, int]]:
    """Validate the body table of a problem *before* any body is built; return the shape of every body.

    ``uses`` lists ``(body index, (d1, d2, d3))`` for every path (the dimensions of its blocks). `ValueError` unless
    every key is self-describing (`body_shape_from_key`) and listed once, every body is used by a path, fits the blocks
    of all its paths, and the bodies have at most `MAX_BODY_ELEMENTS` elements together."""
    shapes = [body_shape_from_key(k) for k in body_keys]
    if len({_canonical(k) for k in body_keys}) != len(body_keys):
        raise ValueError(f"{what}: a body key is listed twice")
    used = [False] * len(shapes)
    for body, dims in uses:
        if shapes[body] != tuple(dims):
            raise ValueError(f"{what}: body {body_keys[body]!r} does not fit its blocks")
        used[body] = True
    if not all(used):
        unused = [body_keys[i] for i, u in enumerate(used) if not u][:3]
        raise ValueError(
            f"{what}: {len(used) - sum(used)} of its {len(used)} body keys are not used by any path, e.g. {unused!r}"
        )
    elements = sum(d1 * d2 * d3 for d1, d2, d3 in shapes)
    if elements > MAX_BODY_ELEMENTS:
        raise ValueError(
            f"{what}: its CG bodies have {elements} elements, more than MAX_BODY_ELEMENTS = {MAX_BODY_ELEMENTS} "
            "(te3nn.kernels.ir)"
        )
    return shapes


def is_self_describing(ir: "TPProblemIR") -> bool:
    """Whether `decode_problem` rebuilds ``ir`` from ``ir.problem``: its bodies were built by the standard body
    functions (problems lowered by `lower_tensor_product` or decoded from a string; a problem lowered with a custom
    ``body_fn`` is not, whatever its keys look like) and it passes the checks and limits of `decode_problem`."""
    if not ir.__dict__.get("_standard_bodies", False):
        return False
    try:
        uses = [(p.body, (ir.in1[p.i_in1].dim, ir.in2[p.i_in2].dim, ir.out[p.i_out].dim)) for p in ir.paths]
        _check_bodies("problem", ir.body_keys, uses)
        if ir._bodies is not None and any(tuple(b.shape) != body_shape_from_key(k) for b, k in zip(ir.bodies, ir.body_keys)):
            return False
        return len(ir.canonical.encode("utf-8")) <= MAX_PROBLEM_TEXT
    except (ValueError, IndexError, TypeError):
        return False


def _inflate(payload: str) -> str:
    """The canonical text of a payload (base64, zlib), at most `MAX_PROBLEM_TEXT` bytes."""
    if len(payload) > 2 * MAX_PROBLEM_TEXT:
        raise ValueError("the payload is too long")
    inflater = zlib.decompressobj()
    raw = inflater.decompress(base64.urlsafe_b64decode(payload.encode("ascii")), MAX_PROBLEM_TEXT + 1)
    if len(raw) > MAX_PROBLEM_TEXT or inflater.unconsumed_tail:
        raise ValueError(f"the payload decompresses to more than {MAX_PROBLEM_TEXT} bytes")
    if not inflater.eof:
        raise ValueError("the payload is truncated")
    return raw.decode("utf-8")


def decode_problem(problem: str) -> "TPProblemIR":
    """Rebuild the `TPProblemIR` of a problem string (``ir.problem``), bodies included, and verify it against the key.

    The string is validated before anything is built: every body key must be self-describing, listed once, used by a
    path and fit the blocks of its paths, and the bodies together have at most `MAX_BODY_ELEMENTS` elements. Raises
    `ValueError` for a malformed, oversized (`MAX_PROBLEM_TEXT`, `MAX_BODY_DEGREE`, `MAX_BODY_ELEMENTS`) or corrupted
    string, another IR version, or bodies that cannot be rebuilt.
    """
    if not isinstance(problem, str) or not problem.startswith(PROBLEM_PREFIX):
        raise ValueError(f"not a self-describing problem string (expected the prefix {PROBLEM_PREFIX!r})")
    key, sep, payload = problem[len(PROBLEM_PREFIX) :].partition(":")
    if not sep or len(key) != 64:
        raise ValueError("malformed problem string: expected '<prefix><sha256>:<payload>'")
    try:
        text = _inflate(payload)
    except (ValueError, zlib.error, UnicodeError) as e:
        raise ValueError(f"malformed problem string payload: {e}") from None
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != key:
        raise ValueError(f"problem string {key[:16]}...: the payload does not match its key (corrupted string)")
    try:
        ir = _rebuild(key, text)
    except ValueError:
        raise
    except (RecursionError, KeyError, IndexError, TypeError, AttributeError, OverflowError) as e:
        raise ValueError(f"malformed problem {key[:16]}...: {type(e).__name__}: {e}") from None
    ir._problem = problem
    ir._standard_bodies = True  # built by `body_from_key`
    return ir


def _rebuild(key: str, text: str) -> "TPProblemIR":
    lines = text.split("\n")
    if lines[0] != IR_VERSION:
        raise ValueError(f"problem {key[:16]}... was written by IR version {lines[0]!r}; this is {IR_VERSION!r}")
    fields, path_rows = {}, []
    for line in lines[1:]:
        name, _, value = line.partition(":")
        if name == "path":
            path_rows.append(_parse_canonical(value))
        else:
            fields[name] = _parse_canonical(value)

    def blocks(rows):
        out, offset = [], 0
        for mul, dim, label in rows:
            if type(mul) is not int or mul < 0 or type(dim) is not int or dim < 1 or not isinstance(label, str):
                raise ValueError(f"problem {key[:16]}...: invalid block {(mul, dim, label)!r}")
            out.append(BlockIR(mul, dim, offset, label, _irrep_from_label(label, dim)))
            offset += mul * dim
        return tuple(out)

    in1, in2, out = blocks(fields["in1"]), blocks(fields["in2"]), blocks(fields["out"])
    scale = fields["scale"]
    if type(scale) is not float:
        raise ValueError(f"problem {key[:16]}...: invalid scale {scale!r}")
    body_keys = fields["bodies"]
    if not isinstance(body_keys, tuple):
        raise ValueError(f"problem {key[:16]}...: invalid body table {body_keys!r}")
    body_keys = list(body_keys)
    # validate every path and the whole body table first: nothing is built for a string that is rejected
    rows, uses = [], []
    for row in path_rows:
        i1, i2, io, mode, has_weight, path_weight, body = row
        indices = ((i1, in1), (i2, in2), (io, out), (body, body_keys))
        if not all(type(i) is int and 0 <= i < len(seq) for i, seq in indices) or type(path_weight) is not float:
            raise ValueError(f"problem {key[:16]}...: invalid path {row!r}")
        if mode != "uvu" or has_weight is not True:
            raise ValueError(f"problem {key[:16]}...: unsupported path {row!r} (only weighted uvu paths)")
        rows.append(row)
        uses.append((body, (in1[i1].dim, in2[i2].dim, out[io].dim)))
    shapes = _check_bodies(f"problem {key[:16]}...", body_keys, uses)
    decoupled = all(k[0] == "o3xo3" for k in body_keys)
    bodies = None if decoupled else [body_from_key(k).to(dtype=torch.float64).contiguous() for k in body_keys]
    if bodies is not None and [tuple(b.shape) for b in bodies] != shapes:
        raise ValueError(f"problem {key[:16]}...: a rebuilt body has an unexpected shape")
    paths, weight_offset = [], 0
    for i1, i2, io, mode, has_weight, path_weight, body in rows:
        numel = in1[i1].mul * in2[i2].mul
        paths.append(PathIR(i1, i2, io, mode, has_weight, path_weight, body, weight_offset, numel))
        weight_offset += numel
    ir = TPProblemIR(in1, in2, out, paths, body_keys, bodies, scale)
    if ir.key != key:
        raise ValueError(f"problem {key[:16]}...: the rebuilt IR has key {ir.key[:16]}... (incompatible canonical text)")
    return ir


def lower_problem(
    irreps_in1,
    irreps_in2,
    irreps_out,
    paths: Sequence,
    body_fn: Callable[[Any, Any, Any], torch.Tensor],
    key_fn: Callable[[Any, Any, Any], Hashable],
    labels: Optional[Sequence[Sequence[str]]] = None,
    *,
    _defer_decoupled: bool = False,
) -> TPProblemIR:
    r"""Lower a tensor product with an arbitrary CG-body protocol to a `TPProblemIR`.

    Parameters
    ----------
    irreps_in1, irreps_in2, irreps_out
        anything iterable as ``(mul, ir)`` with ``ir.dim`` available (`te3nn.o3.Irreps`, decoupled irreps, lists).
        Strings are parsed with `te3nn.o3.Irreps`.
    paths : sequence
        ``(i_in1, i_in2, i_out, connection_mode, has_weight, path_weight)`` tuples or `te3nn.o3.Instruction`;
        ``path_weight`` is the final coefficient (normalization included).
    body_fn : callable
        ``body_fn(ir1, ir2, ir3) -> Tensor[ir1.dim, ir2.dim, ir3.dim]`` (converted to float64)
    key_fn : callable
        ``key_fn(ir1, ir2, ir3) -> Hashable``; equal keys must mean equal bodies. Keys should be nested tuples of
        str/int so that their canonical text (and hence ``ir.key``) is stable across processes.
    labels : optional triple of sequences of str
        one label per block of each operand; defaults to ``str(ir)``.

    Returns
    -------
    `TPProblemIR`

    Raises
    ------
    NotImplementedError
        if a path is not ``uvu`` with weights.
    """
    if labels is None:
        labels = (None, None, None)
    if len(labels) != 3:
        raise ValueError("labels must be a triple (labels_in1, labels_in2, labels_out)")
    in1 = _as_blocks(irreps_in1, labels[0], "irreps_in1")
    in2 = _as_blocks(irreps_in2, labels[1], "irreps_in2")
    out = _as_blocks(irreps_out, labels[2], "irreps_out")

    body_keys, bodies, body_index, shapes = [], [], {}, []
    lowered = []
    weight_offset = 0
    for path in paths:
        i1, i2, io, mode, has_weight, path_weight = _as_path(path)
        if not (0 <= i1 < len(in1) and 0 <= i2 < len(in2) and 0 <= io < len(out)):
            raise ValueError(f"path {path!r} refers to a block that does not exist")
        if mode != "uvu" or not has_weight:
            raise NotImplementedError(
                f"the kernel layer only supports connection_mode='uvu' with has_weight=True, got {mode!r}/{has_weight}"
            )
        b1, b2, b3 = in1[i1], in2[i2], out[io]
        if b1.mul != b3.mul:
            raise ValueError(f"uvu path {path!r}: mul_in1={b1.mul} differs from mul_out={b3.mul}")
        key = key_fn(b1.ir, b2.ir, b3.ir)
        ckey = _canonical(key)
        if ckey not in body_index:
            if _defer_decoupled:
                shape = body_shape_from_key(key)
            else:
                body = (
                    torch.as_tensor(body_fn(b1.ir, b2.ir, b3.ir), dtype=torch.float64, device="cpu")
                    .detach()
                    .cpu()
                    .contiguous()
                )
                shape = tuple(body.shape)
                if not bool(torch.isfinite(body).all()):
                    raise ValueError(f"body for {key!r} is not finite")
                bodies.append(body)
            if shape != (b1.dim, b2.dim, b3.dim):
                raise ValueError(f"body for {key!r} has shape {shape}, expected {(b1.dim, b2.dim, b3.dim)}")
            body_index[ckey] = len(body_keys)
            body_keys.append(key)
            shapes.append(shape)
        body = body_index[ckey]
        if shapes[body] != (b1.dim, b2.dim, b3.dim):
            raise ValueError(f"key {key!r} was returned for bodies of different shapes")
        numel = b1.mul * b2.mul
        lowered.append(PathIR(i1, i2, io, mode, has_weight, path_weight, body, weight_offset, numel))
        weight_offset += numel
    return TPProblemIR(in1, in2, out, lowered, body_keys, None if _defer_decoupled else bodies)


def o3_body(ir1, ir2, ir3) -> torch.Tensor:
    """CG body of an ``(l, p, t)`` path: ``wigner_3j(l1, l2, l3)`` in float64 (p and t are labels only)."""
    from te3nn.o3._wigner import wigner_3j  # lazy: leaf module

    return wigner_3j(ir1.l, ir2.l, ir3.l, dtype=torch.float64, device="cpu")


def o3_body_key(ir1, ir2, ir3) -> Tuple[str, int, int, int]:
    """Body key of an ``(l, p, t)`` path: ``("o3", l1, l2, l3)``."""
    return ("o3", int(ir1.l), int(ir2.l), int(ir3.l))


def lower_tensor_product(tp) -> TPProblemIR:
    """Lower an existing front-end tensor product (normalized ``tp.instructions``).

    * `te3nn.o3.TensorProduct`: O3T bodies (`o3_body`, `o3_body_key`);
    * `te3nn.o3.DecoupledTensorProduct`: O3xO3 Kronecker bodies (``decoupled_clebsch_gordan``, ``decoupled_body_key``),
      labelled with the full ``(l, p | lam, t)`` strings.

    Raises `NotImplementedError` for shared/internal weights or paths other than weighted ``uvu``.
    """
    if getattr(tp, "shared_weights", False) or getattr(tp, "internal_weights", False):
        raise NotImplementedError("the kernel layer only supports per-sample weights (shared_weights=False)")
    from te3nn.o3._decoupled import DecoupledTensorProduct, decoupled_body_key, decoupled_clebsch_gordan  # lazy

    if isinstance(tp, DecoupledTensorProduct):
        irreps = (tp.irreps_in1, tp.irreps_in2, tp.irreps_out)
        labels = tuple(tuple(str(ir) for _, ir in operand) for operand in irreps)
        defer = all(max(ir.l, ir.lam) <= MAX_BODY_DEGREE for operand in irreps for _, ir in operand)
        ir = lower_problem(
            *irreps, tp.instructions, decoupled_clebsch_gordan, decoupled_body_key, labels=labels, _defer_decoupled=defer
        )
    else:
        ir = lower_problem(tp.irreps_in1, tp.irreps_in2, tp.irreps_out, tp.instructions, o3_body, o3_body_key)
    ir._standard_bodies = True  # the bodies `body_from_key` rebuilds from their keys (`is_self_describing`)
    return ir


def erase_labels(ir: TPProblemIR) -> ErasedProblem:
    """Upstream-e3nn description of an O3T problem: irreps strings without ``t`` and the instruction table.

    The irreps keep block order and duplicates (no simplify), e.g. ``"16x0e+16x0e+16x0o"``. Instructions are
    ``(i_in1, i_in2, i_out, mode, has_weight, path_weight)`` with ``path_weight`` exactly as in the IR (times ``ir.scale``).
    Only for erasure-safe *numerical* use: never regenerate paths or mix channels from the erased labels.
    """
    from te3nn.o3._irreps import Irrep  # lazy

    for blocks in (ir.in1, ir.in2, ir.out):
        for b in blocks:
            if not isinstance(b.ir, Irrep):
                raise ValueError(f"erase_labels is only defined for O3T problems, got block {b.ir!r}")
    for key in ir.body_keys:
        if not (isinstance(key, tuple) and len(key) == 4 and key[0] == "o3"):
            raise ValueError(f"erase_labels is only defined for O3T bodies, got body key {key!r}")

    def erased(blocks):
        return "+".join(f"{b.mul}x{b.ir.l}{'e' if b.ir.p == 1 else 'o'}" for b in blocks)

    instructions = [(p.i_in1, p.i_in2, p.i_out, p.connection_mode, p.has_weight, p.path_weight * ir.scale) for p in ir.paths]
    return ErasedProblem(erased(ir.in1), erased(ir.in2), erased(ir.out), instructions)
