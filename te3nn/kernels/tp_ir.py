r"""Static layout of the four standalone tensor-product contractions.

For one instruction, the scalar form contracts ``g[b,w,k]``, ``x[b,u,i]``,
``y[b,v,j]`` and ``weight[b,u,v,w]`` with the real Wigner 3j coefficients.
UVU ties ``w = u`` and omits that axis in the weight. Shared weights omit the
batch axis. Each partial derivative is a contraction of the other three
operands with the same path and Clebsch–Gordan tables.

Only the normalized instructions supplied by the front end enter the IR.
Parity and time reversal constrain those instructions and are retained in the
problem signature. Kernels use the angular degrees to obtain CG coefficients.
"""

from functools import lru_cache
from hashlib import sha256
import json
import math
from typing import NamedTuple, Tuple

import torch

from .ir import MAX_BODY_ELEMENTS, MAX_PROBLEM_TEXT, body_from_key, body_shape_from_key

_PREFIX = "te3nn-standalone-tp/1:"


class TPBlock(NamedTuple):
    """One contiguous [multiplicity, irrep dimension] slice."""

    offset: int
    mul: int
    dim: int


class TPPath(NamedTuple):
    """One weighted path with native e3nn weight offsets and a sparse CG body."""

    in1: TPBlock
    in2: TPBlock
    out: TPBlock
    weight_offset: int
    mode: str
    path_weight: float
    cg_nonzeros: Tuple[Tuple[int, int, int, float], ...]

    @property
    def weight_numel(self) -> int:
        return self.in1.mul * self.in2.mul * (self.out.mul if self.mode == "uvw" else 1)


class TPProblemIR(NamedTuple):
    """Immutable shape, path and cache identity of a single-step contraction."""

    dims: Tuple[int, int, int]
    weight_numel: int
    shared_weights: bool
    paths: Tuple[TPPath, ...]
    blocks: Tuple[Tuple[TPBlock, ...], Tuple[TPBlock, ...], Tuple[TPBlock, ...]]
    key: str
    problem: str


def _blocks(labels):
    if not isinstance(labels, list):
        raise ValueError("expected a list of labeled irreps in a standalone tensor product operand")
    offset = 0
    blocks = []
    for label in labels:
        mul, ell, p, t = label
        if type(mul) is not int or mul < 0 or type(ell) is not int or ell < 0 or p not in (-1, 1) or t not in (-1, 1):
            raise ValueError(f"invalid labeled irrep in standalone tensor product: {label!r}")
        block = TPBlock(offset, mul, 2 * ell + 1)
        blocks.append(block)
        offset += block.mul * block.dim
    return tuple(blocks), offset


@lru_cache(maxsize=256)
def _nonzeros(key):
    return _sparse_body(body_from_key(key))


def _sparse_body(cg):
    return tuple((i, j, k, cg[i, j, k].item()) for i, j, k in cg.nonzero().tolist())


def _paths(operands, blocks, instructions, bodies):
    offset = 0
    paths = []
    seen = set()
    size = 0
    for i1, i2, io, mode, coefficient in instructions:
        indices = (i1, i2, io)
        if any(type(i) is not int or not 0 <= i < len(b) for i, b in zip(indices, blocks)):
            raise ValueError(f"invalid standalone tensor product path indices: {indices!r}")
        b1, b2, b3 = (block[i] for block, i in zip(blocks, indices))
        if mode not in ("uvu", "uvw") or (mode == "uvu" and b1.mul != b3.mul):
            raise ValueError(f"invalid standalone tensor product mode or multiplicities: {mode!r}")
        if type(coefficient) not in (float, int) or not math.isfinite(coefficient):
            raise ValueError(f"invalid standalone tensor product path coefficient: {coefficient!r}")

        (_, l1, p1, t1), (_, l2, p2, t2), (_, l3, p3, t3) = (labels[i] for labels, i in zip(operands, indices))
        if p1 * p2 != p3 or t1 * t2 != t3 or not abs(l1 - l2) <= l3 <= l1 + l2:
            raise ValueError(f"standalone tensor product path violates the irrep selection rules: {indices!r}")
        if min(b1.mul, b2.mul, b3.mul) == 0:
            continue
        ls = (l1, l2, l3)
        body_key = ("o3", *ls)
        if body_key not in seen:
            d1, d2, d3 = body_shape_from_key(body_key)
            seen.add(body_key)
            size += d1 * d2 * d3
            if size > MAX_BODY_ELEMENTS:
                raise ValueError("standalone tensor product exceeds the CG body size limit")
        body = bodies[ls] if ls in bodies else _nonzeros(body_key)
        path = TPPath(b1, b2, b3, offset, mode, float(coefficient), body)
        paths.append(path)
        offset += path.weight_numel
    return tuple(paths), offset


def _decode_bodies(overrides):
    bodies = {}
    for ls, values in overrides:
        ls = tuple(ls)
        dims = body_shape_from_key(("o3", *ls))
        positions = set()
        body = []
        for i, j, k, coefficient in values:
            position = (i, j, k)
            if any(type(index) is not int or not 0 <= index < dim for index, dim in zip(position, dims)):
                raise ValueError(f"invalid CG coefficient position {position!r} for {ls!r}")
            if position in positions or type(coefficient) not in (int, float) or not math.isfinite(coefficient):
                raise ValueError(f"invalid CG coefficient for {ls!r} at {position!r}")
            positions.add(position)
            body.append((i, j, k, float(coefficient)))
        if ls in bodies:
            raise ValueError(f"duplicate CG body override: {ls!r}")
        bodies[ls] = tuple(body)
    return bodies


@lru_cache(maxsize=256)
def decode_problem(problem: str) -> TPProblemIR:
    """Rebuild the immutable IR in a fresh process from the exported operator's string."""

    if not isinstance(problem, str) or not problem.startswith(_PREFIX) or len(problem) > len(_PREFIX) + MAX_PROBLEM_TEXT:
        raise ValueError("invalid standalone tensor product problem string")
    text = problem[len(_PREFIX) :]
    try:
        operands, instructions, shared_weights, bodies = json.loads(text)
        if len(operands) != 3 or not isinstance(instructions, list) or type(shared_weights) is not bool:
            raise ValueError("invalid standalone tensor product fields")
        block_data = [_blocks(labels) for labels in operands]
        blocks, dims = tuple(zip(*block_data))
        paths, weight_numel = _paths(operands, blocks, instructions, _decode_bodies(bodies))
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        raise ValueError(f"invalid standalone tensor product problem: {error}") from error
    return TPProblemIR(dims, weight_numel, shared_weights, paths, blocks, sha256(problem.encode("ascii")).hexdigest(), problem)


def lower_tensor_product(tp) -> TPProblemIR:
    """Lower an existing weighted UVU/UVW front end, including internal and shared weights."""

    operands = [
        [(int(mul), int(ir.l), int(ir.p), int(ir.t)) for mul, ir in irreps]
        for irreps in (tp.irreps_in1, tp.irreps_in2, tp.irreps_out)
    ]
    instructions = []
    degrees = set()
    for ins in tp.instructions:
        if 0 in ins.path_shape:
            continue
        if ins.connection_mode not in ("uvu", "uvw") or not ins.has_weight:
            raise NotImplementedError(
                "standalone Triton tensor products support only weighted 'uvu' and 'uvw' paths, "
                f"got {ins.connection_mode!r} with has_weight={ins.has_weight}"
            )
        indices = (int(ins.i_in1), int(ins.i_in2), int(ins.i_out))
        instructions.append((*indices, ins.connection_mode, ins.path_weight))
        degrees.add(tuple(labels[index][1] for labels, index in zip(operands, indices)))

    # Codegen persists some CG tensors. Use those exact values after casts or checkpoint loads as a float32-created
    # buffer promoted to float64 still holds rounded float32 numbers. Scalar shortcuts have no persisted CG buffer.
    bodies = []
    for ls in sorted(degrees):
        value = getattr(tp._compiled_main_left_right, "_w3j_{}_{}_{}".format(*ls), None)
        if value is not None and value.device.type != "meta":
            body = _sparse_body(value.detach().to(dtype=torch.float64, device="cpu"))
            if body != _nonzeros(("o3", *ls)):
                bodies.append((ls, body))
    text = json.dumps((operands, instructions, tp.shared_weights, bodies), separators=(",", ":"))
    ir = decode_problem(_PREFIX + text)
    if ir.weight_numel != tp.weight_numel:
        raise ValueError("standalone tensor product instructions disagree with the front-end weight layout")
    return ir
