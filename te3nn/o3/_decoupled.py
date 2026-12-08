r"""Decoupled (no-SOC) representations of :math:`O(3)_\mathrm{lattice} \times O(3)_\mathrm{spin}`.

For classical spins time reversal acts as :math:`s \to -s`, which is exactly the inversion of spin space. Without
spin-orbit coupling lattice and spins rotate independently, so the symmetry group is

.. math::

    G_\mathrm{noSOC} = O(3)_\mathrm{lattice} \times O(3)_\mathrm{spin}

with irreps :math:`(l, p | \lambda, t)` of dimension :math:`(2l+1)(2\lambda+1)`: :math:`(l, p)` is the lattice part
(degree, parity under lattice inversion) and :math:`(\lambda, t)` the spin part (degree, parity under spin inversion,
i.e. time reversal). A block of multiplicity ``mul`` is stored as ``[mul, 2l+1, 2lam+1]`` flattened (lattice index
major) and transforms with :math:`p^{k_\mathrm{inv}} t^{k_t} D^l(R_\mathrm{lattice}) \otimes D^\lambda(R_\mathrm{spin})`.

The SOC group :math:`O(3) \times Z_2^T` of `te3nn.o3.Irrep` ``(l, p, t)`` is the subgroup in which spins rotate with
the lattice as axial vectors: a proper rotation :math:`R \mapsto (R, R)`, inversion :math:`\mapsto` lattice inversion,
:math:`T \mapsto` spin inversion. Restricted to it, :math:`(l, p | \lambda, t) = \bigoplus_J (J, p, t)` with
:math:`|l - \lambda| \leq J \leq l + \lambda`; `Couple` implements that change of basis ("switching SOC on").
The opposite direction does not exist.
"""
import collections
import contextlib
import functools
import math
import operator
import warnings
from typing import NamedTuple, Optional

import torch

from te3nn.math import direct_sum, perm
from te3nn.util import prod
from te3nn.util.jit import compile_mode

from ._irreps import Irreps
from ._tensor_product._instruction import Instruction
from ._wigner import wigner_3j

__all__ = [
    "DIrrep",
    "DIrreps",
    "decoupled_clebsch_gordan",
    "decoupled_body_key",
    "DecoupledTensorProduct",
    "FullyConnectedDecoupledTensorProduct",
    "DecoupledLinear",
    "Couple",
]

_LETTER_TO_PARITY = {"e": 1, "o": -1}
_PARITY_TO_LETTER = {1: "e", -1: "o"}


def _parse_half(text: str):
    """``"1o"`` -> ``(1, -1)``; ``y`` stands for the natural parity ``(-1)**l``."""
    text = text.strip()
    letter = text[-1]
    degree = int(text[:-1])
    if degree < 0:
        raise ValueError
    if letter == "y":
        return degree, (-1) ** degree
    return degree, _LETTER_TO_PARITY[letter]


def _is_degree(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _seq_len(value) -> int:
    """Length of a tuple or list; ``tuple.__len__`` because `te3nn.o3.Irrep` disables ``len``."""
    if isinstance(value, tuple):
        return tuple.__len__(value)
    if isinstance(value, list):
        return len(value)
    return -1


def _triangle(a: int, b: int, c: int) -> bool:
    return abs(a - b) <= c <= a + b


def _instruction_index(value, name: str) -> int:
    """An instruction index as a plain ``int``: numpy and other integer types are accepted like in `te3nn.o3.TensorProduct`
    (``bool`` is not)."""
    if not isinstance(value, bool):
        try:
            return operator.index(value)
        except TypeError:
            pass
    raise TypeError(f"{name} must be an integer index, got {value!r} of type {type(value).__name__}")


@contextlib.contextmanager
def _ordinary_tensors():
    """Context for filling a process-wide cache: ordinary CPU tensors whatever the state of the first caller.

    Inference mode and autograd are off (a cached inference tensor would break every later differentiable call:
    "Inference tensors cannot be saved for backward"), torch-function modes (``with torch.device("meta")``,
    `torch.set_default_device`) and dispatch modes (``FakeTensorMode``, the tracing modes of `torch.export`) are
    suspended; all of it is restored on exit.
    """
    with contextlib.ExitStack() as stack:
        inference_mode = getattr(torch, "inference_mode", None)
        if inference_mode is not None:
            stack.enter_context(inference_mode(False))
        stack.enter_context(torch.no_grad())
        try:
            from torch.utils._python_dispatch import _disable_current_modes
        except ImportError:  # pragma: no cover - torch without Python dispatch modes
            pass
        else:
            stack.enter_context(_disable_current_modes())
        disable_function_modes = getattr(torch._C, "DisableTorchFunction", None)
        if disable_function_modes is not None:
            stack.enter_context(disable_function_modes())
        yield


def _checks_enabled() -> bool:
    """``False`` while `torch.jit.trace` records a graph: Python value checks of shapes would be baked into the trace
    (TracerWarning); dynamo turns them into guards, so they stay on under `torch.compile`."""
    return not torch.jit.is_tracing()


def _cast_like(buffer: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """A float64 buffer in the dtype of ``x``. `torch.jit.trace` records ``type_as`` as such, so a trace stays dtype
    generic, whereas ``.to(dtype=x.dtype)`` and ``.to(x)`` are recorded with a constant dtype."""
    return buffer.type_as(x)


def _einsum(equation: str, *operands: torch.Tensor) -> torch.Tensor:
    """`torch.einsum`; while tracing, without the TracerWarnings of the opt_einsum path search (which reads the traced
    sizes as ints). The path found for the example sizes is recorded as a constant, which is valid for every size."""
    if torch.jit.is_tracing():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=torch.jit.TracerWarning)
            return torch.einsum(equation, *operands)
    return torch.einsum(equation, *operands)


class DIrrep(tuple):
    r"""Irreducible representation :math:`(l, p | \lambda, t)` of :math:`O(3)_\mathrm{lattice} \times O(3)_\mathrm{spin}`.

    This class does not contain any data, it describes a representation (like `te3nn.o3.Irrep`).

    Parameters
    ----------
    l : int
        lattice degree :math:`l = 0, 1, \dots`

    p : {1, -1}
        parity under lattice inversion

    lam : int
        spin degree :math:`\lambda = 0, 1, \dots`

    t : {1, -1}
        parity under spin inversion, which for classical spins is time reversal

    Notes
    -----
    The string form is ``"<l><p>|<lam><t>"`` with ``e`` (even) or ``o`` (odd); ``y`` denotes the natural parity
    :math:`(-1)^l` (resp. :math:`(-1)^\lambda`) when parsing.

    **Sort order.** `DIrrep` objects are ordered by the key ``(l, lam, p != (-1)**l, t != (-1)**lam)``: lattice
    degree, then spin degree, then natural parities first. All scalar blocks ``(0, p | 0, t)`` therefore come first,
    with ``0e|0e`` the very first (``0e|0e < 0e|0o < 0o|0e < 0o|0o < 0e|1o < 0e|1e < ...``). This order is used by
    `DIrreps.sort`, hence by the sorted input of `te3nn.nn.DecoupledGate`. It applies only between `DIrrep` objects:
    against a plain tuple or an `te3nn.o3.Irrep`, ``<`` falls back to the plain tuple order (Python's reflected tuple
    comparison), so convert with ``DIrrep(...)`` before sorting mixed collections.

    **Differences from** `te3nn.o3.Irrep`. A `DIrrep` is an ordinary 4-tuple ``(l, p, lam, t)``:

    * ``len()`` is 4 and ``in``, ``count`` and ``index`` act on the four numbers, whereas `te3nn.o3.Irrep` raises
      ``NotImplementedError`` for all of them (iteration works for both: ``l, p, lam, t = ir``);
    * it is equal to, and hashes like, the plain tuple ``(l, p, lam, t)`` (`te3nn.o3.Irrep` likewise equals ``(l, p, t)``),
      so a `DIrrep` is never equal to an `te3nn.o3.Irrep`;
    * `te3nn.o3.Irrep` has no explicit order and sorts as the tuple ``(l, p, t)``, odd before even
      (``0oo < 0oe < 0eo < 0ee``), the reverse of the natural-parity-first order above: `DIrreps.sort` and
      `te3nn.o3.Irreps.sort` order the embedded irreps ``(l, p | 0, t)`` and ``(l, p, t)`` differently;
    * there is no default for ``t`` and no 2-tuple form: give all four numbers or a full ``"l p | lam t"`` string
      (`te3nn.o3.Irrep` reads ``"1o"`` and ``(1, -1)`` as ``t = 1``).

    Examples
    --------
    >>> DIrrep("1o|1o")
    1o|1o

    >>> DIrrep(2, 1, 1, -1).dim
    15

    >>> sorted(DIrrep("1o|1o") * DIrrep("0e|1o"))
    [1o|0e, 1o|1e, 1o|2e]
    """

    def __new__(cls, l, p=None, lam=None, t=None):
        if p is None and lam is None and t is None:
            if isinstance(l, DIrrep):
                return l
            if isinstance(l, str):
                name = l
                try:
                    lattice, spin = name.split("|")
                    l, p = _parse_half(lattice)
                    lam, t = _parse_half(spin)
                except Exception:
                    raise ValueError(f'unable to convert string "{name}" into a DIrrep (expected e.g. "1o|1o")')
            elif _seq_len(l) == 4:
                l, p, lam, t = l
            else:
                raise ValueError(f"unable to interpret {l!r} as a DIrrep; use DIrrep(l, p, lam, t) or a string like '1o|1o'")
        elif p is None or lam is None or t is None:
            raise ValueError("DIrrep(l, p, lam, t) needs all four of l, p, lam and t")

        if not _is_degree(l):
            raise ValueError(f"l must be a non-negative integer, got {l!r}")
        if not _is_degree(lam):
            raise ValueError(f"lam must be a non-negative integer, got {lam!r}")
        if p not in (-1, 1):
            raise ValueError(f"lattice parity p must be one of (-1, 1), got {p!r}")
        if t not in (-1, 1):
            raise ValueError(f"spin parity (time reversal) t must be one of (-1, 1), got {t!r}")
        return super().__new__(cls, (l, int(p), lam, int(t)))

    @property
    def l(self) -> int:  # noqa: E743
        r"""Lattice degree :math:`l`."""
        return self[0]

    @property
    def p(self) -> int:
        r"""Parity under lattice inversion, :math:`\pm 1`."""
        return self[1]

    @property
    def lam(self) -> int:
        r"""Spin degree :math:`\lambda`."""
        return self[2]

    @property
    def t(self) -> int:
        r"""Parity under spin inversion (time reversal), :math:`\pm 1`."""
        return self[3]

    @property
    def dim(self) -> int:
        r"""Dimension :math:`(2l+1)(2\lambda+1)`."""
        return (2 * self.l + 1) * (2 * self.lam + 1)

    def is_scalar(self) -> bool:
        """Invariant of the whole group: ``l == lam == 0`` and ``p == t == 1``."""
        return self.l == 0 and self.lam == 0 and self.p == 1 and self.t == 1

    def __repr__(self):
        return f"{self.l}{_PARITY_TO_LETTER[self.p]}|{self.lam}{_PARITY_TO_LETTER[self.t]}"

    def _sort_key(self):
        l, p, lam, t = tuple.__iter__(self)
        return (l, lam, int(p != (-1) ** l), int(t != (-1) ** lam))

    def __lt__(self, other):
        if not isinstance(other, DIrrep):
            return NotImplemented
        return self._sort_key() < other._sort_key()

    def __le__(self, other):
        if not isinstance(other, DIrrep):
            return NotImplemented
        return self._sort_key() <= other._sort_key()

    def __gt__(self, other):
        if not isinstance(other, DIrrep):
            return NotImplemented
        return self._sort_key() > other._sort_key()

    def __ge__(self, other):
        if not isinstance(other, DIrrep):
            return NotImplemented
        return self._sort_key() >= other._sort_key()

    def __mul__(self, other):
        r"""Irreps in the product: independent triangle rules for ``l`` and ``lam``, parities multiply.

        Returns
        -------
        generator of `DIrrep`, ``l`` major
        """
        other = DIrrep(other)
        p = self.p * other.p
        t = self.t * other.t
        for l in range(abs(self.l - other.l), self.l + other.l + 1):
            for lam in range(abs(self.lam - other.lam), self.lam + other.lam + 1):
                yield DIrrep(l, p, lam, t)

    def __rmul__(self, other):
        r"""
        >>> 3 * DIrrep("1o|1o")
        3x1o|1o
        """
        if not isinstance(other, int):
            return NotImplemented
        return DIrreps([(other, self)])

    def __add__(self, other):
        return DIrreps(self) + DIrreps(other)

    def D_from_matrices(self, R_lattice, R_spin, k_inv=0, k_t=0):
        r"""Matrix :math:`p^{k_\mathrm{inv}} t^{k_t} D^l(R_\mathrm{lattice}) \otimes D^\lambda(R_\mathrm{spin})`.

        Parameters
        ----------
        R_lattice : `torch.Tensor`
            proper rotation matrices of shape :math:`(..., 3, 3)` acting on the lattice

        R_spin : `torch.Tensor`
            proper rotation matrices of shape :math:`(..., 3, 3)` acting on the spins

        k_inv : int or `torch.Tensor`
            number of lattice inversions (spins are untouched by lattice inversion)

        k_t : int or `torch.Tensor`
            number of time reversals, i.e. spin inversions :math:`s \to -s`

        Returns
        -------
        `torch.Tensor`
            tensor of shape :math:`(..., \mathrm{dim}, \mathrm{dim})`, lattice index major

        Notes
        -----
        :math:`D^l` is e3nn's Wigner matrix (``o3.Irrep(l, 1).D_from_matrix(R)``, with :math:`D^1(R) = R`). It is
        computed exactly from ``R`` by the recursion :math:`D^l = V_l^T (D^{l-1} \otimes R) V_l`, with the isometry
        :math:`V_l = \sqrt{2l+1}\,C^{(l-1) 1 l}`, without Euler angles or matrix exponentials: accurate to rounding
        for any rotation, also a single one (``torch.matrix_exp`` of one small-angle matrix loses up to ~1e-11 in
        float64).
        """
        D_lattice = _proper_wigner_Ds(self.l, R_lattice)[self.l]
        D_spin = _proper_wigner_Ds(self.lam, R_spin)[self.lam]
        return _assemble_D(self, D_lattice, D_spin, k_inv, k_t)


@functools.lru_cache(maxsize=None)
def _raising_isometry(l: int) -> torch.Tensor:
    """``sqrt(2l+1) * wigner_3j(l-1, 1, l)`` as a ``[3 (2l-1), 2l+1]`` matrix with orthonormal columns (float64, CPU)."""
    with _ordinary_tensors():
        C = wigner_3j(l - 1, 1, l, dtype=torch.float64, device="cpu")
        return math.sqrt(2 * l + 1) * C.reshape(3 * (2 * l - 1), 2 * l + 1)


def _proper_wigner_Ds(lmax: int, R) -> list:
    """``[D^0(R), ..., D^lmax(R)]`` for proper rotations ``R`` of shape ``(..., 3, 3)``."""
    R = torch.as_tensor(R)
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"rotation matrices must have shape (..., 3, 3), got {tuple(R.shape)}")
    if not torch.allclose(torch.det(R), R.new_tensor(1.0)):
        raise ValueError("R_lattice and R_spin must be proper rotations; use k_inv / k_t for inversion and time reversal")
    batch = R.shape[:-2]
    Ds = [R.new_ones(batch + (1, 1)), R]
    for l in range(2, lmax + 1):
        V = _raising_isometry(l).to(dtype=R.dtype, device=R.device)
        K = torch.einsum("...ij,...kl->...ikjl", Ds[-1], R).reshape(batch + (V.shape[0], V.shape[0]))
        Ds.append(V.T @ K @ V)
    return Ds[: lmax + 1]


def _assemble_D(ir: DIrrep, D_lattice: torch.Tensor, D_spin: torch.Tensor, k_inv, k_t) -> torch.Tensor:
    D = torch.einsum("...ij,...kl->...ikjl", D_lattice, D_spin)
    D = D.reshape(D.shape[:-4] + (ir.dim, ir.dim))
    k_inv = torch.as_tensor(k_inv, dtype=D.dtype, device=D.device)
    k_t = torch.as_tensor(k_t, dtype=D.dtype, device=D.device)
    sign = ir.p**k_inv * ir.t**k_t
    return D * sign[..., None, None]


class _DMulIr(tuple):
    def __new__(cls, mul, ir=None):
        if ir is None:
            mul, ir = mul
        if not (isinstance(mul, int) and mul >= 0 and isinstance(ir, DIrrep)):
            raise ValueError(f"invalid (mul, ir) = ({mul!r}, {ir!r})")
        return super().__new__(cls, (mul, ir))

    @property
    def mul(self) -> int:
        return self[0]

    @property
    def ir(self) -> DIrrep:
        return self[1]

    @property
    def dim(self) -> int:
        return self.mul * self.ir.dim

    def __repr__(self):
        return f"{self.mul}x{self.ir}"


class DIrreps(tuple):
    r"""Direct sum of `DIrrep`, the analogue of `te3nn.o3.Irreps` for :math:`O(3)_\mathrm{lattice} \times O(3)_\mathrm{spin}`.

    Iterating yields ``(mul, ir)`` pairs (with ``.mul``, ``.ir`` and ``.dim``). The data layout of a block is e3nn's
    ``[mul, ir.dim]`` flattened row-major, with ``ir.dim = (2l+1)(2lam+1)`` and components ordered
    ``(m_lattice, m_spin)``, lattice index major.

    Like `te3nn.o3.Irreps` it is a tuple of blocks: ``len()`` is the number of blocks, ``+`` concatenates without
    simplifying, ``irreps[1:]`` is a `DIrreps`, ``ir in irreps`` and ``irreps.count(ir)`` (total multiplicity) take a
    `DIrrep` or a string, and ``index`` raises ``NotImplementedError``. Equality is tuple equality: an empty `DIrreps`
    equals any empty tuple, including ``o3.Irreps("")``, while a non-empty one never equals an `te3nn.o3.Irreps`.
    Group elements are pairs of rotations, so there are no ``D_from_angles`` / ``D_from_matrix``; use
    `D_from_matrices`. `sort` uses the `DIrrep` order (natural parities first), which differs from the order of
    `te3nn.o3.Irreps.sort`, see `DIrrep`.

    Examples
    --------
    >>> irreps = DIrreps("16x0e|0e + 8x1o|1o")
    >>> irreps
    16x0e|0e+8x1o|1o

    >>> irreps.dim, irreps.num_irreps
    (88, 24)

    >>> DIrreps("1x1o|1o + 1x0e|0e + 2x0e|0e").sort().irreps.simplify()
    3x0e|0e+1x1o|1o
    """

    def __new__(cls, irreps=None):
        if isinstance(irreps, DIrreps):
            return super().__new__(cls, irreps)

        out = []
        if isinstance(irreps, DIrrep):
            out.append(_DMulIr(1, irreps))
        elif isinstance(irreps, str):
            try:
                if irreps.strip() != "":
                    for mul_ir in irreps.split("+"):
                        mul_ir = mul_ir.strip()
                        if "x" in mul_ir:
                            mul, ir = mul_ir.split("x")
                            mul = int(mul)
                            ir = DIrrep(ir)
                        else:
                            mul = 1
                            ir = DIrrep(mul_ir)
                        out.append(_DMulIr(mul, ir))
            except Exception:
                raise ValueError(f'Unable to convert string "{irreps}" into DIrreps')
        elif irreps is not None:
            for mul_ir in irreps:
                mul = None
                ir = None
                if isinstance(mul_ir, str):
                    mul, ir = 1, DIrrep(mul_ir)
                elif isinstance(mul_ir, DIrrep):
                    mul, ir = 1, mul_ir
                elif isinstance(mul_ir, _DMulIr):
                    mul, ir = mul_ir
                elif _seq_len(mul_ir) == 2:
                    mul, ir = mul_ir
                    ir = DIrrep(ir)
                if not (isinstance(mul, int) and mul >= 0 and ir is not None):
                    raise ValueError(f'Unable to interpret "{mul_ir}" as a (mul, DIrrep) pair')
                out.append(_DMulIr(mul, ir))
        return super().__new__(cls, out)

    @staticmethod
    def spherical_harmonics_products(lmax: int, lammax: int, p: int = -1, t: int = -1) -> "DIrreps":
        r"""Irreps of the decoupled edge attributes :math:`Y^l(\hat r) \otimes Y^\lambda(s)`.

        Parameters
        ----------
        lmax : int
            maximum lattice degree :math:`l`

        lammax : int
            maximum spin degree :math:`\lambda`

        p : {1, -1}
            parity of the lattice vector under lattice inversion (``-1`` for a bond, a polar vector)

        t : {1, -1}
            parity of the spin vector under time reversal (``-1`` for a classical spin)

        Returns
        -------
        `DIrreps`
            ``1x l(p**l) | lam(t**lam)`` for ``l = 0..lmax`` (major) and ``lam = 0..lammax``

        Examples
        --------
        >>> DIrreps.spherical_harmonics_products(1, 1)
        1x0e|0e+1x0e|1o+1x1o|0e+1x1o|1o
        """
        return DIrreps([(1, (l, p**l, lam, t**lam)) for l in range(lmax + 1) for lam in range(lammax + 1)])

    def slices(self):
        r"""List of slices corresponding to indices for each block.

        >>> DIrreps("2x0e|0e + 1o|1o").slices()
        [slice(0, 2, None), slice(2, 11, None)]
        """
        s = []
        i = 0
        for mul_ir in self:
            s.append(slice(i, i + mul_ir.dim))
            i += mul_ir.dim
        return s

    def randn(self, *size, normalization="component", requires_grad=False, dtype=None, device=None):
        r"""Random tensor; ``size`` must contain one ``-1``, replaced by ``self.dim`` (see `te3nn.o3.Irreps.randn`)."""
        di = size.index(-1)
        lsize = size[:di]
        rsize = size[di + 1 :]
        if normalization == "component":
            return torch.randn(*lsize, self.dim, *rsize, requires_grad=requires_grad, dtype=dtype, device=device)
        if normalization == "norm":
            x = torch.zeros(*lsize, self.dim, *rsize, dtype=dtype, device=device)
            for s, (mul, ir) in zip(self.slices(), self):
                r = torch.randn(*lsize, mul, ir.dim, *rsize, dtype=dtype, device=device)
                r.div_(r.norm(2, dim=di + 1, keepdim=True))
                x.narrow(di, s.start, mul * ir.dim).copy_(r.reshape(*lsize, -1, *rsize))
            return x.requires_grad_(requires_grad)
        raise ValueError("Normalization needs to be 'norm' or 'component'")

    def __getitem__(self, i):
        x = super().__getitem__(i)
        if isinstance(i, slice):
            return DIrreps(x)
        return x

    def __contains__(self, ir) -> bool:
        ir = DIrrep(ir)
        return ir in (irrep for _, irrep in self)

    def count(self, ir) -> int:
        """Total multiplicity of ``ir``."""
        ir = DIrrep(ir)
        return sum(mul for mul, irrep in self if ir == irrep)

    def index(self, _object):
        raise NotImplementedError

    def __add__(self, irreps):
        return DIrreps(super().__add__(DIrreps(irreps)))

    def __mul__(self, other):
        if isinstance(other, DIrreps):
            raise NotImplementedError("Use DecoupledTensorProduct for this")
        return DIrreps(super().__mul__(other))

    def __rmul__(self, other):
        return DIrreps(super().__rmul__(other))

    def simplify(self) -> "DIrreps":
        """Merge consecutive equal blocks and drop zero multiplicities (same semantics as `te3nn.o3.Irreps.simplify`).

        >>> DIrreps("1o|1o + 1o|1o + 0e|0e + 1o|1o").simplify()
        2x1o|1o+1x0e|0e+1x1o|1o
        """
        out = []
        for mul, ir in self:
            if out and out[-1][1] == ir:
                out[-1] = (out[-1][0] + mul, ir)
            elif mul > 0:
                out.append((mul, ir))
        return DIrreps(out)

    def remove_zero_multiplicities(self) -> "DIrreps":
        """Remove the blocks of multiplicity zero."""
        return DIrreps([(mul, ir) for mul, ir in self if mul > 0])

    def sort(self):
        r"""Sort the blocks with the `DIrrep` order (stable), like `te3nn.o3.Irreps.sort`.

        Returns
        -------
        irreps : `DIrreps`
        p : tuple of int
            index original -> sorted
        inv : tuple of int
            index sorted -> original

        Examples
        --------
        >>> DIrreps("1o|1o + 0e|1o + 0e|0e").sort()
        sort(irreps=1x0e|0e+1x0e|1o+1x1o|1o, p=(2, 1, 0), inv=(2, 1, 0))
        """
        Ret = collections.namedtuple("sort", ["irreps", "p", "inv"])
        out = sorted((ir, i, mul) for i, (mul, ir) in enumerate(self))
        inv = tuple(i for _, i, _ in out)
        p = perm.inverse(inv)
        irreps = DIrreps([(mul, ir) for ir, _, mul in out])
        return Ret(irreps, p, inv)

    @property
    def dim(self) -> int:
        return sum(mul * ir.dim for mul, ir in self)

    @property
    def num_irreps(self) -> int:
        return sum(mul for mul, _ in self)

    @property
    def ls(self):
        """Lattice degree of every irrep (repeated ``mul`` times)."""
        return [ir.l for mul, ir in self for _ in range(mul)]

    @property
    def lams(self):
        """Spin degree of every irrep (repeated ``mul`` times)."""
        return [ir.lam for mul, ir in self for _ in range(mul)]

    @property
    def lmax(self) -> int:
        if len(self) == 0:
            raise ValueError("Cannot get lmax of empty DIrreps")
        return max(self.ls)

    @property
    def lammax(self) -> int:
        if len(self) == 0:
            raise ValueError("Cannot get lammax of empty DIrreps")
        return max(self.lams)

    def __repr__(self):
        return "+".join(f"{mul_ir}" for mul_ir in self)

    def D_from_matrices(self, R_lattice, R_spin, k_inv=0, k_t=0):
        r"""Block-diagonal matrix of the representation, see `DIrrep.D_from_matrices`.

        Returns
        -------
        `torch.Tensor`
            tensor of shape :math:`(..., \mathrm{dim}, \mathrm{dim})`
        """
        D_lattice = _proper_wigner_Ds(max([ir.l for _, ir in self], default=0), R_lattice)
        D_spin = _proper_wigner_Ds(max([ir.lam for _, ir in self], default=0), R_spin)
        cache, blocks = {}, []
        for mul, ir in self:
            if mul == 0:
                continue
            if ir not in cache:
                cache[ir] = _assemble_D(ir, D_lattice[ir.l], D_spin[ir.lam], k_inv, k_t)
            blocks += [cache[ir]] * mul
        if not blocks:
            D = _assemble_D(DIrrep(0, 1, 0, 1), D_lattice[0], D_spin[0], k_inv, k_t)
            return D.new_zeros(D.shape[:-2] + (0, 0))
        return direct_sum(*blocks)


# bounded: a model with l <= 3, lam <= 2 uses about 500 distinct bodies; decoded problem strings may ask for more
@functools.lru_cache(maxsize=1024)
def _decoupled_cg(l1: int, l2: int, l3: int, lam1: int, lam2: int, lam3: int) -> torch.Tensor:
    with _ordinary_tensors():
        c_lattice = wigner_3j(l1, l2, l3, dtype=torch.float64, device="cpu")
        c_spin = wigner_3j(lam1, lam2, lam3, dtype=torch.float64, device="cpu")
        body = torch.einsum("ikm,jln->ijklmn", c_lattice, c_spin)
        return body.reshape((2 * l1 + 1) * (2 * lam1 + 1), (2 * l2 + 1) * (2 * lam2 + 1), (2 * l3 + 1) * (2 * lam3 + 1))


def _constant_cg(degrees):
    return _decoupled_cg(*degrees)


# This is the marker set by torch.compiler.assume_constant_result. Importing that helper here would initialize
# Dynamo on a plain e3nn import. _bipolar uses the same marker and already depends on this module.
_constant_cg._dynamo_marked_constant = True


def decoupled_clebsch_gordan(ir1, ir2, ir3) -> torch.Tensor:
    r"""Coupling body of :math:`O(3) \times O(3)`: ``kron(wigner_3j(l1, l2, l3), wigner_3j(lam1, lam2, lam3))``.

    The parities ``p`` and ``t`` are grading labels: they select paths (that is the job of the front end, e.g.
    `DecoupledTensorProduct`) but do not enter the body, exactly like ``o3.wigner_3j`` ignores ``p`` and ``t``.

    Parameters
    ----------
    ir1, ir2, ir3 : `DIrrep` (or anything `DIrrep` accepts)

    Returns
    -------
    `torch.Tensor`
        float64 tensor of shape ``[ir1.dim, ir2.dim, ir3.dim]`` (lattice index major in every slot), a fresh copy of a
        cached value. Its Frobenius norm is 1.
    """
    ir1, ir2, ir3 = DIrrep(ir1), DIrrep(ir2), DIrrep(ir3)
    if not (_triangle(ir1.l, ir2.l, ir3.l) and _triangle(ir1.lam, ir2.lam, ir3.lam)):
        raise ValueError(f"{ir1} x {ir2} does not contain {ir3}: the triangle rule fails for l or lam")
    return _decoupled_cg(ir1.l, ir2.l, ir3.l, ir1.lam, ir2.lam, ir3.lam).clone()


def decoupled_body_key(ir1, ir2, ir3):
    """Hashable key of `decoupled_clebsch_gordan`: ``("o3xo3", (l1, l2, l3), (lam1, lam2, lam3))``."""
    ir1, ir2, ir3 = DIrrep(ir1), DIrrep(ir2), DIrrep(ir3)
    return ("o3xo3", (ir1.l, ir2.l, ir3.l), (ir1.lam, ir2.lam, ir3.lam))


# shape of the weights of a path, and the number of terms summed into one output element (e3nn's num_elements)
_PATH_SHAPE = {
    "uvw": lambda m1, m2, m3: (m1, m2, m3),
    "uvu": lambda m1, m2, m3: (m1, m2),
    "uvv": lambda m1, m2, m3: (m1, m2),
    "uuw": lambda m1, m2, m3: (m1, m3),
    "uuu": lambda m1, m2, m3: (m1,),
}
_NUM_ELEMENTS = {
    "uvw": lambda m1, m2: m1 * m2,
    "uvu": lambda m1, m2: m2,
    "uvv": lambda m1, m2: m1,
    "uuw": lambda m1, m2: m1,
    "uuu": lambda m1, m2: 1,
}
_EINSUM_WEIGHTED = {
    "uvw": "{z}uvw,zui,zvj,ijk->zwk",
    "uvu": "{z}uv,zui,zvj,ijk->zuk",
    "uvv": "{z}uv,zui,zvj,ijk->zvk",
    "uuw": "{z}uw,zui,zuj,ijk->zwk",
    "uuu": "{z}u,zui,zuj,ijk->zuk",
}
_EINSUM_UNWEIGHTED = {
    "uvu": "zui,zvj,ijk->zuk",
    "uvv": "zui,zvj,ijk->zvk",
    "uuw": "zui,zuj,ijk->zk",
    "uuu": "zui,zuj,ijk->zuk",
}


@compile_mode("trace")
class DecoupledTensorProduct(torch.nn.Module):
    r"""Tensor product of `DIrreps` with explicit paths (reference implementation, one einsum per path).

    It mirrors `te3nn.o3.TensorProduct`: the same instruction format ``(i_in1, i_in2, i_out, mode, has_weight[,
    path_weight])``, the same normalization formulas with ``ir.dim = (2l+1)(2lam+1)``, the same weight layout
    (``path_shape`` per connection mode, concatenated in instruction order) and the same ``shared_weights`` /
    ``internal_weights`` semantics. The coupling body of a path is `decoupled_clebsch_gordan`.

    With all ``lam = 0`` (``(l, p | 0, t)`` <-> ``(l, p, t)``) or all ``l = 0`` (``(0, p | lam, t)`` <-> ``(lam, p, t)``)
    it computes exactly what `te3nn.o3.TensorProduct` computes on the corresponding `te3nn.o3.Irreps`.

    The forward reads only plain Python numbers fixed at construction, so it can be compiled with
    ``torch.compile(fullgraph=True)``. For TorchScript the module is traced (``@compile_mode("trace")``, see
    `te3nn.util.jit.compile`); the trace keeps the batch shape and the floating dtype dynamic but, as any trace, not the
    input checks.

    Parameters
    ----------
    irreps_in1, irreps_in2, irreps_out : `DIrreps`

    instructions : list of tuple
        ``(i_in1, i_in2, i_out, mode, has_weight[, path_weight])`` with ``mode`` one of ``"uvw"``, ``"uvu"``, ``"uvv"``,
        ``"uuw"``, ``"uuu"``. Every path must satisfy the selection rule of `DIrrep.__mul__`: triangle rules for ``l``
        and ``lam`` separately, ``p_out = p1 p2`` and ``t_out = t1 t2``. The indices may be any integers (``int``,
        numpy integers, ...), like in `te3nn.o3.TensorProduct`; they are stored as ``int``.

    irrep_normalization : {'component', 'norm', 'none'}
        see `te3nn.o3.TensorProduct`

    path_normalization : {'element', 'path', 'none'}
        see `te3nn.o3.TensorProduct`

    in1_var, in2_var, out_var : list of float, optional
        variance of each block of the inputs / output, see `te3nn.o3.TensorProduct`

    shared_weights : bool, optional
        whether the weights are shared among the batch dimensions (default ``True``)

    internal_weights : bool, optional
        whether the module holds its own weights (default ``shared_weights``)

    Attributes
    ----------
    instructions : list of `te3nn.o3.Instruction`
        with the final ``path_weight`` (all normalization included) and ``path_shape``

    weight_numel : int
    """

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out,
        instructions,
        irrep_normalization: Optional[str] = "component",
        path_normalization: Optional[str] = "element",
        in1_var=None,
        in2_var=None,
        out_var=None,
        shared_weights: Optional[bool] = None,
        internal_weights: Optional[bool] = None,
        _defer_cg: bool = False,
    ):
        super().__init__()
        if irrep_normalization is None:
            irrep_normalization = "component"
        if path_normalization is None:
            path_normalization = "element"
        if irrep_normalization not in ("component", "norm", "none"):
            raise ValueError(f"irrep_normalization must be 'component', 'norm' or 'none', got {irrep_normalization!r}")
        if path_normalization not in ("element", "path", "none"):
            raise ValueError(f"path_normalization must be 'element', 'path' or 'none', got {path_normalization!r}")

        self.irreps_in1 = DIrreps(irreps_in1)
        self.irreps_in2 = DIrreps(irreps_in2)
        self.irreps_out = DIrreps(irreps_out)
        self.irrep_normalization = irrep_normalization
        self.path_normalization = path_normalization

        raw = []
        for ins in instructions:
            ins = tuple(ins)
            if len(ins) not in (5, 6):
                raise ValueError(f"instruction {ins} must be (i_in1, i_in2, i_out, mode, has_weight[, path_weight])")
            i_in1, i_in2, i_out = (_instruction_index(i, name) for i, name in zip(ins, ("i_in1", "i_in2", "i_out")))
            raw.append((i_in1, i_in2, i_out, ins[3], bool(ins[4]), float(ins[5]) if len(ins) == 6 else 1.0))
        for i_in1, i_in2, i_out, mode, has_weight, _ in raw:
            self._check_path(i_in1, i_in2, i_out, mode, has_weight)

        in1_var = self._variances(in1_var, self.irreps_in1, "in1_var")
        in2_var = self._variances(in2_var, self.irreps_in2, "in2_var")
        out_var = self._variances(out_var, self.irreps_out, "out_var")

        def num_elements(ins):
            return _NUM_ELEMENTS[ins[3]](self.irreps_in1[ins[0]].mul, self.irreps_in2[ins[1]].mul)

        self.instructions = []
        for ins in raw:
            i_in1, i_in2, i_out, mode, has_weight, path_weight = ins
            ir1, ir2, ir3 = self.irreps_in1[i_in1].ir, self.irreps_in2[i_in2].ir, self.irreps_out[i_out].ir

            # identical to te3nn.o3.TensorProduct, with ir.dim = (2l+1)(2lam+1)
            if irrep_normalization == "component":
                alpha = ir3.dim
            if irrep_normalization == "norm":
                alpha = ir1.dim * ir2.dim
            if irrep_normalization == "none":
                alpha = 1

            if path_normalization == "element":
                x = sum(in1_var[i[0]] * in2_var[i[1]] * num_elements(i) for i in raw if i[2] == i_out)
            if path_normalization == "path":
                x = in1_var[i_in1] * in2_var[i_in2] * num_elements(ins)
                x *= len([i for i in raw if i[2] == i_out])
            if path_normalization == "none":
                x = 1

            if x > 0.0:
                alpha /= x
            alpha *= out_var[i_out]
            alpha *= path_weight

            path_shape = _PATH_SHAPE[mode](self.irreps_in1[i_in1].mul, self.irreps_in2[i_in2].mul, self.irreps_out[i_out].mul)
            self.instructions.append(Instruction(i_in1, i_in2, i_out, mode, has_weight, math.sqrt(alpha), path_shape))

        # coupling bodies, kept in float64 and cast to the input dtype in forward
        self._defer_cg = _defer_cg
        self._cg_names = []
        self._cg_degrees = {}
        for ins in self.instructions:
            ir1, ir2, ir3 = self.irreps_in1[ins.i_in1].ir, self.irreps_in2[ins.i_in2].ir, self.irreps_out[ins.i_out].ir
            degrees = (ir1.l, ir2.l, ir3.l, ir1.lam, ir2.lam, ir3.lam)
            name = "_cg_{}_{}_{}_{}_{}_{}".format(*degrees)
            if _defer_cg:
                self._cg_degrees[name] = degrees
            elif not hasattr(self, name):
                self.register_buffer(name, decoupled_clebsch_gordan(ir1, ir2, ir3), persistent=False)
            self._cg_names.append(name)

        if shared_weights is False and internal_weights is None:
            internal_weights = False
        if shared_weights is None:
            shared_weights = True
        if internal_weights is None:
            internal_weights = shared_weights and any(ins.has_weight for ins in self.instructions)
        if internal_weights and not shared_weights:
            raise ValueError("internal_weights=True requires shared_weights=True")
        self.shared_weights = shared_weights
        self.internal_weights = internal_weights

        self.weight_numel = sum(prod(ins.path_shape) for ins in self.instructions if ins.has_weight)
        if internal_weights and self.weight_numel > 0:
            self.weight = torch.nn.Parameter(torch.randn(self.weight_numel))
        else:
            self.register_buffer("weight", torch.Tensor())

        self._setup_forward()

    def _setup_forward(self):
        """The plain numbers and strings read by forward(): DIrreps objects read there would be traced through and
        guarded by torch.compile (an o3.Irreps even breaks it: o3.Irrep has no len())."""
        self._in1_dim = self.irreps_in1.dim
        self._in2_dim = self.irreps_in2.dim
        self._out_dim = self.irreps_out.dim
        self._in1_blocks = tuple((s.start, mul, ir.dim) for s, (mul, ir) in zip(self.irreps_in1.slices(), self.irreps_in1))
        self._in2_blocks = tuple((s.start, mul, ir.dim) for s, (mul, ir) in zip(self.irreps_in2.slices(), self.irreps_in2))
        self._out_block_dims = tuple(mul_ir.dim for mul_ir in self.irreps_out)
        z = "" if self.shared_weights else "z"
        paths = []
        flat = 0
        for ins, name in zip(self.instructions, self._cg_names):
            n = prod(ins.path_shape) if ins.has_weight else 0
            equation = (
                _EINSUM_WEIGHTED[ins.connection_mode].format(z=z)
                if ins.has_weight
                else _EINSUM_UNWEIGHTED[ins.connection_mode]
            )
            paths.append(
                (
                    ins.i_in1,
                    ins.i_in2,
                    ins.i_out,
                    name,
                    equation,
                    ins.has_weight,
                    flat,
                    n,
                    tuple(ins.path_shape),
                    ins.path_weight,
                )
            )
            flat += n
        self._paths = tuple(paths)

    def __setstate__(self, state):
        super().__setstate__(state)
        if "_defer_cg" not in self.__dict__:
            self._defer_cg = False
        if "_paths" not in self.__dict__:  # a whole-module pickle of 7e25011 (before the forward plan)
            self._setup_forward()

    def _check_path(self, i_in1, i_in2, i_out, mode, has_weight):
        for i, irreps, name in (
            (i_in1, self.irreps_in1, "i_in1"),
            (i_in2, self.irreps_in2, "i_in2"),
            (i_out, self.irreps_out, "i_out"),
        ):
            if not 0 <= i < len(irreps):
                raise IndexError(f"{name}={i!r} is not a valid index for {irreps}")
        if mode in ("uvuv", "uvu<v", "u<vw"):
            raise NotImplementedError(f"connection mode {mode!r} is not supported by DecoupledTensorProduct")
        if mode not in _PATH_SHAPE:
            raise ValueError(f"unknown connection mode {mode!r}")
        (m1, ir1), (m2, ir2), (m3, ir3) = self.irreps_in1[i_in1], self.irreps_in2[i_in2], self.irreps_out[i_out]
        path = f"path ({i_in1}, {i_in2}, {i_out}) {ir1} x {ir2} -> {ir3}"
        if ir1.p * ir2.p != ir3.p:
            raise ValueError(f"{path} violates the lattice parity rule p_out = p1 * p2")
        if ir1.t * ir2.t != ir3.t:
            raise ValueError(f"{path} violates the time-reversal rule t_out = t1 * t2")
        if not _triangle(ir1.l, ir2.l, ir3.l):
            raise ValueError(f"{path} violates the triangle rule for the lattice degree l")
        if not _triangle(ir1.lam, ir2.lam, ir3.lam):
            raise ValueError(f"{path} violates the triangle rule for the spin degree lam")
        if mode == "uvw" and not has_weight:
            raise ValueError(f"{path}: mode 'uvw' needs has_weight=True")
        ok = {
            "uvw": True,
            "uvu": m1 == m3,
            "uvv": m2 == m3,
            "uuw": m1 == m2 and (has_weight or m3 == 1),
            "uuu": m1 == m2 == m3,
        }[mode]
        if not ok:
            raise ValueError(f"{path}: multiplicities {m1}, {m2}, {m3} are incompatible with mode {mode!r}")

    @staticmethod
    def _variances(var, irreps, name):
        if var is None:
            return [1.0 for _ in range(len(irreps))]
        var = [float(v) for v in var]
        if len(var) != len(irreps):
            raise ValueError(f"len({name}) must be equal to the number of blocks of the corresponding irreps")
        return var

    def __repr__(self):
        npath = sum(prod(ins.path_shape) for ins in self.instructions)
        return (
            f"{self.__class__.__name__}"
            f"({self.irreps_in1.simplify()} x {self.irreps_in2.simplify()} "
            f"-> {self.irreps_out.simplify()} | {npath} paths | {self.weight_numel} weights)"
        )

    def _get_weights(self, weight: Optional[torch.Tensor]) -> torch.Tensor:
        if weight is None:
            if self.weight_numel > 0 and not self.internal_weights:
                raise RuntimeError("Weights must be provided when the DecoupledTensorProduct does not have `internal_weights`")
            return self.weight
        if not _checks_enabled():
            return weight
        if self.shared_weights:
            if tuple(weight.shape) != (self.weight_numel,):
                raise ValueError(f"Invalid weight shape {tuple(weight.shape)}, expected ({self.weight_numel},)")
        elif weight.ndim < 2 or weight.shape[-1] != self.weight_numel:
            raise ValueError(f"Invalid weight shape {tuple(weight.shape)}, expected (..., {self.weight_numel})")
        return weight

    def _make_tracing_inputs(self, n: int):
        """Example inputs for `te3nn.util.jit.compile` (batch sizes 2, 3, ...; dtype and device are set by the caller)."""
        inputs = []
        for i in range(n):
            batch = 2 + i
            args = (torch.randn(batch, self._in1_dim), torch.randn(batch, self._in2_dim))
            if not self.internal_weights and self.weight_numel > 0:
                args += (torch.randn((self.weight_numel,) if self.shared_weights else (batch, self.weight_numel)),)
            inputs.append({"forward": args})
        return inputs

    def forward(self, x, y, weight: Optional[torch.Tensor] = None):
        r"""Evaluate :math:`w x \otimes y`.

        Parameters
        ----------
        x : `torch.Tensor`
            tensor of shape ``(..., irreps_in1.dim)``

        y : `torch.Tensor`
            tensor of shape ``(..., irreps_in2.dim)``

        weight : `torch.Tensor`, optional
            required if ``internal_weights`` is ``False``; shape ``(weight_numel,)`` if ``shared_weights`` else
            ``(..., weight_numel)``

        Returns
        -------
        `torch.Tensor`
            tensor of shape ``(..., irreps_out.dim)``
        """
        if _checks_enabled():
            if x.shape[-1] != self._in1_dim:
                raise ValueError(f"Incorrect last dimension for x: {x.shape[-1]} instead of {self._in1_dim}")
            if y.shape[-1] != self._in2_dim:
                raise ValueError(f"Incorrect last dimension for y: {y.shape[-1]} instead of {self._in2_dim}")
        weight = self._get_weights(weight)

        shapes = [x.shape[:-1], y.shape[:-1]]
        if not self.shared_weights:
            shapes.append(weight.shape[:-1])
        batch = torch.broadcast_shapes(*shapes)
        Z = prod(batch)
        x = x.expand(batch + (self._in1_dim,)).reshape(Z, self._in1_dim)
        y = y.expand(batch + (self._in2_dim,)).reshape(Z, self._in2_dim)
        if not self.shared_weights:
            weight = weight.expand(batch + (self.weight_numel,)).reshape(Z, self.weight_numel)
        w_shape = () if self.shared_weights else (Z,)

        x_blocks = [x[:, start : start + mul * dim].reshape(Z, mul, dim) for start, mul, dim in self._in1_blocks]
        y_blocks = [y[:, start : start + mul * dim].reshape(Z, mul, dim) for start, mul, dim in self._in2_blocks]

        outs = [None] * len(self._out_block_dims)
        for i_in1, i_in2, i_out, name, equation, has_weight, flat, n, path_shape, path_weight in self._paths:
            body = _constant_cg(self._cg_degrees[name]) if self._defer_cg else getattr(self, name)
            C = _cast_like(body, x)
            x1, x2 = x_blocks[i_in1], y_blocks[i_in2]
            if has_weight:
                w = weight[..., flat : flat + n].reshape(w_shape + path_shape)
                result = _einsum(equation, w, x1, x2, C)
            else:
                result = _einsum(equation, x1, x2, C)
            result = path_weight * result.reshape(Z, self._out_block_dims[i_out])
            outs[i_out] = result if outs[i_out] is None else outs[i_out] + result

        blocks = [x.new_zeros(Z, dim) if out is None else out for out, dim in zip(outs, self._out_block_dims)]
        out = torch.cat(blocks, dim=-1) if blocks else x.new_zeros(Z, 0)
        return out.reshape(batch + (self._out_dim,))


class FullyConnectedDecoupledTensorProduct(DecoupledTensorProduct):
    r"""Fully-connected weighted tensor product of `DIrreps`: every allowed path in ``"uvw"`` mode.

    The `DIrreps` analogue of `te3nn.o3.FullyConnectedTensorProduct`: one path ``(i_1, i_2, i_out)`` for every
    ``irreps_out[i_out].ir in irreps_in1[i_1].ir * irreps_in2[i_2].ir``.

    Parameters
    ----------
    irreps_in1, irreps_in2, irreps_out : `DIrreps`

    irrep_normalization, path_normalization, **kwargs
        see `DecoupledTensorProduct`
    """

    def __init__(self, irreps_in1, irreps_in2, irreps_out, irrep_normalization=None, path_normalization=None, **kwargs):
        irreps_in1, irreps_in2, irreps_out = DIrreps(irreps_in1), DIrreps(irreps_in2), DIrreps(irreps_out)
        instr = [
            (i_1, i_2, i_out, "uvw", True, 1.0)
            for i_1, (_, ir_1) in enumerate(irreps_in1)
            for i_2, (_, ir_2) in enumerate(irreps_in2)
            for i_out, (_, ir_out) in enumerate(irreps_out)
            if ir_out in ir_1 * ir_2
        ]
        super().__init__(
            irreps_in1,
            irreps_in2,
            irreps_out,
            instr,
            irrep_normalization=irrep_normalization,
            path_normalization=path_normalization,
            **kwargs,
        )


class LinearInstruction(NamedTuple):
    """Path of `DecoupledLinear`, same fields as the instructions of `te3nn.o3.Linear` (``i_in == -1`` is a bias)."""

    i_in: int
    i_out: int
    path_shape: tuple
    path_weight: float


@compile_mode("trace")
class DecoupledLinear(torch.nn.Module):
    r"""Equivariant linear map of `DIrreps`: mixes channels only between identical `DIrrep` (same ``l, p, lam, t``).

    Normalization, weight layout and weight semantics are those of `te3nn.o3.Linear`. Compiles with
    ``torch.compile(fullgraph=True)``; traced for TorchScript (see `DecoupledTensorProduct`).

    Parameters
    ----------
    irreps_in, irreps_out : `DIrreps`

    biases : bool or list of bool
        bias for each output block; ``True`` gives a bias to every invariant ``0e|0e`` block. Only invariant blocks can
        have a bias.

    instructions : list of ``(i_in, i_out)``, optional
        default: every pair with ``irreps_in[i_in].ir == irreps_out[i_out].ir``; any integer type is accepted

    internal_weights, shared_weights : bool, optional
        see `te3nn.o3.Linear`

    path_normalization : {'element', 'path'}
        see `te3nn.o3.Linear`
    """

    def __init__(
        self,
        irreps_in,
        irreps_out,
        biases=False,
        *,
        instructions=None,
        internal_weights: Optional[bool] = None,
        shared_weights: Optional[bool] = None,
        path_normalization: str = "element",
    ):
        super().__init__()
        if path_normalization not in ("element", "path"):
            raise ValueError(f"path_normalization must be 'element' or 'path', got {path_normalization!r}")
        self.irreps_in = DIrreps(irreps_in)
        self.irreps_out = DIrreps(irreps_out)

        if instructions is None:
            instructions = [
                (i_in, i_out)
                for i_in, (_, ir_in) in enumerate(self.irreps_in)
                for i_out, (_, ir_out) in enumerate(self.irreps_out)
                if ir_in == ir_out
            ]
        instructions = [tuple(ins) for ins in instructions]
        for ins in instructions:
            if len(ins) != 2:
                raise ValueError(f"instruction {ins} must be a pair (i_in, i_out)")
        instructions = [(_instruction_index(i_in, "i_in"), _instruction_index(i_out, "i_out")) for i_in, i_out in instructions]
        for i_in, i_out in instructions:
            if not 0 <= i_in < len(self.irreps_in):
                raise IndexError(f"{i_in} is not a valid index for irreps_in")
            if not 0 <= i_out < len(self.irreps_out):
                raise IndexError(f"{i_out} is not a valid index for irreps_out")
            if self.irreps_in[i_in].ir != self.irreps_out[i_out].ir:
                raise ValueError(
                    f"DecoupledLinear only mixes identical DIrreps; {self.irreps_in[i_in].ir} != {self.irreps_out[i_out].ir}"
                )

        def alpha(i_in, i_out):
            x = sum(
                self.irreps_in[j_in if path_normalization == "element" else i_in].mul
                for j_in, j_out in instructions
                if j_out == i_out
            )
            return 1.0 if x == 0 else x

        self.instructions = [
            LinearInstruction(i_in, i_out, (self.irreps_in[i_in].mul, self.irreps_out[i_out].mul), alpha(i_in, i_out) ** -0.5)
            for i_in, i_out in instructions
        ]

        if isinstance(biases, bool):
            biases = [biases and ir.is_scalar() for _, ir in self.irreps_out]
        biases = list(biases)
        if len(biases) != len(self.irreps_out):
            raise ValueError("biases must have one entry per block of irreps_out")
        for b, (_, ir) in zip(biases, self.irreps_out):
            if b and not ir.is_scalar():
                raise ValueError(f"only invariant 0e|0e blocks can have a bias, not {ir}")
        self.instructions += [
            LinearInstruction(-1, i_out, (mul_ir.dim,), 1.0)
            for i_out, (b, mul_ir) in enumerate(zip(biases, self.irreps_out))
            if b
        ]

        if shared_weights is False and internal_weights is None:
            internal_weights = False
        if shared_weights is None:
            shared_weights = True
        if internal_weights is None:
            internal_weights = True
        if internal_weights and not shared_weights:
            raise ValueError("internal_weights=True requires shared_weights=True")
        self.internal_weights = internal_weights
        self.shared_weights = shared_weights

        self.weight_numel = sum(prod(ins.path_shape) for ins in self.instructions if ins.i_in != -1)
        self.bias_numel = sum(prod(ins.path_shape) for ins in self.instructions if ins.i_in == -1)
        if internal_weights and self.weight_numel > 0:
            self.weight = torch.nn.Parameter(torch.randn(self.weight_numel))
        else:
            self.register_buffer("weight", torch.Tensor())
        if internal_weights and self.bias_numel > 0:
            self.bias = torch.nn.Parameter(torch.zeros(self.bias_numel))
        else:
            self.register_buffer("bias", torch.Tensor())

        self._setup_forward()

    def _setup_forward(self):
        """The plain numbers read by forward() (see `DecoupledTensorProduct`)."""
        self._in_dim = self.irreps_in.dim
        self._out_dim = self.irreps_out.dim
        self._in_blocks = tuple((s.start, mul, ir.dim) for s, (mul, ir) in zip(self.irreps_in.slices(), self.irreps_in))
        self._out_block_dims = tuple(mul_ir.dim for mul_ir in self.irreps_out)
        paths = []
        flat_w = flat_b = 0
        for ins in self.instructions:
            n = prod(ins.path_shape)
            if ins.i_in == -1:
                paths.append((-1, ins.i_out, flat_b, n, ins.path_shape, ins.path_weight))
                flat_b += n
            else:
                paths.append((ins.i_in, ins.i_out, flat_w, n, ins.path_shape, ins.path_weight))
                flat_w += n
        self._paths = tuple(paths)

    def __setstate__(self, state):
        super().__setstate__(state)
        if "_paths" not in self.__dict__:  # a whole-module pickle of 7e25011 (before the forward plan)
            self._setup_forward()

    def __repr__(self):
        return f"{self.__class__.__name__}({self.irreps_in} -> {self.irreps_out} | {self.weight_numel} weights)"

    def _make_tracing_inputs(self, n: int):
        """Example inputs for `te3nn.util.jit.compile` (batch sizes 2, 3, ...)."""
        inputs = []
        for i in range(n):
            batch = 2 + i
            args = (torch.randn(batch, self._in_dim),)
            if not self.internal_weights and (self.weight_numel > 0 or self.bias_numel > 0):
                lead = () if self.shared_weights else (batch,)
                args += (torch.randn(lead + (self.weight_numel,)),)
                if self.bias_numel > 0:
                    args += (torch.randn(lead + (self.bias_numel,)),)
            inputs.append({"forward": args})
        return inputs

    def forward(self, features, weight: Optional[torch.Tensor] = None, bias: Optional[torch.Tensor] = None):
        """Evaluate the linear map on ``features`` of shape ``(..., irreps_in.dim)``."""
        if _checks_enabled() and features.shape[-1] != self._in_dim:
            raise ValueError(f"Incorrect last dimension: {features.shape[-1]} instead of {self._in_dim}")
        if weight is None:
            if self.weight_numel > 0 and not self.internal_weights:
                raise RuntimeError("Weights must be provided when internal_weights = False")
            weight = self.weight
        if bias is None:
            if self.bias_numel > 0 and not self.internal_weights:
                raise RuntimeError("Biases must be provided when internal_weights = False")
            bias = self.bias
        if _checks_enabled():
            # internal parameters always have the right shape; this validates external ones (like `o3.Linear`)
            for name, tensor, numel in (("weight", weight, self.weight_numel), ("bias", bias, self.bias_numel)):
                if tensor is None or numel == 0:
                    continue
                if self.shared_weights:
                    if tuple(tensor.shape) != (numel,):
                        raise ValueError(f"Invalid {name} shape {tuple(tensor.shape)}, expected ({numel},)")
                elif tensor.ndim < 2 or tensor.shape[-1] != numel:
                    raise ValueError(f"Invalid {name} shape {tuple(tensor.shape)}, expected (..., {numel})")

        shapes = [features.shape[:-1]]
        if not self.shared_weights:
            if self.weight_numel > 0:
                shapes.append(weight.shape[:-1])
            if self.bias_numel > 0:
                shapes.append(bias.shape[:-1])
        batch = torch.broadcast_shapes(*shapes)
        Z = prod(batch)
        x = features.expand(batch + (self._in_dim,)).reshape(Z, self._in_dim)
        if not self.shared_weights and self.weight_numel > 0:
            weight = weight.expand(batch + (self.weight_numel,)).reshape(Z, self.weight_numel)
        x_blocks = [x[:, start : start + mul * dim].reshape(Z, mul, dim) for start, mul, dim in self._in_blocks]

        outs = [None] * len(self._out_block_dims)
        for i_in, i_out, flat, n, path_shape, path_weight in self._paths:
            if i_in == -1:
                b = bias[..., flat : flat + n]
                result = path_weight * b.expand(batch + (n,)).reshape(Z, n)
            else:
                if self.shared_weights:
                    w = weight[flat : flat + n].reshape(path_shape)
                    result = torch.einsum("uw,zui->zwi", w, x_blocks[i_in])
                else:
                    w = weight[:, flat : flat + n].reshape((Z,) + path_shape)
                    result = torch.einsum("zuw,zui->zwi", w, x_blocks[i_in])
                result = path_weight * result.reshape(Z, self._out_block_dims[i_out])
            outs[i_out] = result if outs[i_out] is None else outs[i_out] + result

        blocks = [x.new_zeros(Z, dim) if out is None else out for out, dim in zip(outs, self._out_block_dims)]
        out = torch.cat(blocks, dim=-1) if blocks else x.new_zeros(Z, 0)
        return out.reshape(batch + (self._out_dim,))


@compile_mode("trace")
class Couple(torch.nn.Module):
    r"""SOC coupling layer :math:`(l, p | \lambda, t) \to \bigoplus_J (J, p, t)`, from `DIrreps` to `te3nn.o3.Irreps`.

    Restricted to the SOC subgroup (spins rotate with the lattice), every block of multiplicity ``mul`` is mapped to
    the blocks ``(mul, (J, p, t))`` for :math:`J = |l - \lambda|, \dots, l + \lambda` (ascending), with

    .. math::

        \mathrm{couple}(x)_J[u, M] = \sqrt{2J+1} \sum_{m, n} C^{l \lambda J}_{m n M} \, x[u, m, n]

    where :math:`C` is ``o3.wigner_3j(l, lam, J)``. Without truncation this is an orthogonal change of basis (the
    L-S coupling of network features); it is equivariant under the SOC group only, not under independent lattice and
    spin rotations. There are no parameters.

    ``forward`` and ``inverse`` compile with ``torch.compile(fullgraph=True)``. For TorchScript the module is traced
    (``@compile_mode("trace")``, see `te3nn.util.jit.compile`), with ``inverse`` as a second traced method when there is
    no truncation.

    Parameters
    ----------
    irreps_in : `DIrreps`

    jmax : int, optional
        keep only :math:`J \leq` ``jmax`` (then the map is a projection and has no inverse)

    Attributes
    ----------
    irreps_out : `te3nn.o3.Irreps`
        input block major, then ``J`` ascending; not simplified

    truncated : bool
        whether ``jmax`` removed some component

    Examples
    --------
    >>> Couple("2x1o|1o + 1x0e|1o").irreps_out
    2x0oo+2x1oo+2x2oo+1x1eo
    """

    def __init__(self, irreps_in, jmax: Optional[int] = None):
        super().__init__()
        if jmax is not None and not _is_degree(jmax):
            raise ValueError(f"jmax must be None or a non-negative integer, got {jmax!r}")
        self.irreps_in = DIrreps(irreps_in)
        self.jmax = jmax

        out = []
        self._plan = []
        truncated = False
        offset = 0
        for (mul, ir), sl in zip(self.irreps_in, self.irreps_in.slices()):
            js_all = list(range(abs(ir.l - ir.lam), ir.l + ir.lam + 1))
            js = [J for J in js_all if jmax is None or J <= jmax]
            if mul > 0 and len(js) < len(js_all):
                truncated = True
            if not js:
                continue
            name = f"_couple_{ir.l}_{ir.lam}"
            if not hasattr(self, name):
                U = torch.cat(
                    [
                        math.sqrt(2 * J + 1) * wigner_3j(ir.l, ir.lam, J, dtype=torch.float64).reshape(ir.dim, 2 * J + 1)
                        for J in js
                    ],
                    dim=1,
                )
                self.register_buffer(name, U, persistent=False)
            width = sum(2 * J + 1 for J in js)
            widths = tuple(2 * J + 1 for J in js)
            self._plan.append((sl.start, mul, ir.dim, name, widths, tuple(mul * w for w in widths), offset, width))
            out += [(mul, (J, ir.p, ir.t)) for J in js]
            offset += mul * width
        self._plan = tuple(self._plan)
        self.irreps_out = Irreps(out)
        self.truncated = truncated
        # plain ints for forward() / inverse(): reading the o3.Irreps there breaks torch.compile (o3.Irrep has no len())
        self._in_dim = self.irreps_in.dim
        self._out_dim = self.irreps_out.dim

    def __repr__(self):
        return f"{self.__class__.__name__}({self.irreps_in} -> {self.irreps_out})"

    def __setstate__(self, state):
        super().__setstate__(state)
        if "_in_dim" not in self.__dict__:  # a whole-module pickle of 7e25011: 7-tuple plan, no cached dims
            self._plan = tuple(
                (start, mul, dim, name, tuple(widths), tuple(mul * w for w in widths), offset, width)
                for start, mul, dim, name, widths, offset, width in self._plan
            )
            self._in_dim = self.irreps_in.dim
            self._out_dim = self.irreps_out.dim

    def _make_tracing_inputs(self, n: int):
        """Example inputs for `te3nn.util.jit.compile`: ``forward`` and, without truncation, ``inverse``."""
        inputs = []
        for i in range(n):
            methods = {"forward": (torch.randn(2 + i, self._in_dim),)}
            if not self.truncated:
                methods["inverse"] = (torch.randn(2 + i, self._out_dim),)
            inputs.append(methods)
        return inputs

    def forward(self, x):
        """Couple ``x`` of shape ``(..., irreps_in.dim)`` into ``(..., irreps_out.dim)``."""
        if _checks_enabled() and x.shape[-1] != self._in_dim:
            raise ValueError(f"Incorrect last dimension: {x.shape[-1]} instead of {self._in_dim}")
        batch = x.shape[:-1]
        Z = prod(batch)
        x = x.reshape(Z, self._in_dim)
        pieces = []
        for start, mul, dim, name, widths, _, _, _ in self._plan:
            U = _cast_like(getattr(self, name), x)
            y = torch.einsum("zui,iJ->zuJ", x[:, start : start + mul * dim].reshape(Z, mul, dim), U)
            pieces += [piece.reshape(Z, mul * w) for piece, w in zip(torch.split(y, widths, dim=-1), widths)]
        out = torch.cat(pieces, dim=-1) if pieces else x.new_zeros(Z, 0)
        return out.reshape(batch + (self._out_dim,))

    def inverse(self, y):
        """Inverse map from ``(..., irreps_out.dim)`` back to ``(..., irreps_in.dim)``; only without truncation."""
        if self.truncated:
            raise RuntimeError("Couple.inverse is only defined without truncation (some J were removed by jmax)")
        if _checks_enabled() and y.shape[-1] != self._out_dim:
            raise ValueError(f"Incorrect last dimension: {y.shape[-1]} instead of {self._out_dim}")
        batch = y.shape[:-1]
        Z = prod(batch)
        y = y.reshape(Z, self._out_dim)
        blocks = []
        for _, mul, dim, name, widths, split, offset, width in self._plan:
            U = _cast_like(getattr(self, name), y)
            pieces = torch.split(y[:, offset : offset + mul * width], split, dim=-1)
            yb = torch.cat([piece.reshape(Z, mul, w) for piece, w in zip(pieces, widths)], dim=-1)
            blocks.append(torch.einsum("zuJ,iJ->zui", yb, U).reshape(Z, mul * dim))
        # without truncation every input block appears in the plan, in order
        out = torch.cat(blocks, dim=-1) if blocks else y.new_zeros(Z, 0)
        return out.reshape(batch + (self._in_dim,))
