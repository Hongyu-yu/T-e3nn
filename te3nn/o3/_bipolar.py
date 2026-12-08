r"""Bipolar spherical harmonics: a complete, polynomial basis of joint functions of two vectors.

.. math::

    B^J_{l \lambda}(a, b) = \mathrm{couple}\left(Y^l(a) \otimes Y^\lambda(b)\right)_J,
    \qquad |l - \lambda| \leq J \leq l + \lambda

with label :math:`(J, p_a^l p_b^\lambda, t_a^l t_b^\lambda)` in the SOC group :math:`O(3) \times Z_2^T` of
`te3nn.o3.Irrep`, where :math:`(p_a, t_a)` are the parity and time reversal of the vector :math:`a` itself (a bond is
``p=-1, t=1``, a classical spin ``p=1, t=-1``). The coupling :math:`\sqrt{2J+1}\,C^{l \lambda J}` is an orthogonal
change of basis (see `te3nn.o3._decoupled.Couple`), so for every :math:`(l, \lambda)` the blocks
:math:`B^J_{l \lambda}` span exactly the products :math:`Y^l(a) Y^\lambda(b)`. Unlike spherical harmonics of
normalised cross products, nothing is normalised on the spin side by default: the basis is polynomial in the spins and
has no singular direction (parallel spins, spin parallel to the bond).

**Scale of unnormalised vectors.** :math:`Y^\lambda(s)` of an unnormalised vector is a homogeneous polynomial of degree
:math:`\lambda`, so the blocks grow like :math:`|s|^\lambda` (for :math:`\lambda \leq 2` and two spins of magnitude 5,
the block RMS ranges from 1 to about 600). The ``scale_a`` / ``scale_b`` arguments (``spin_scale`` of `bond_spin` and
`spin_spin`) multiply the vectors before the harmonics are taken, :math:`Y^\lambda(c\,s) = c^\lambda Y^\lambda(s)`:
with :math:`c = 1 / s_0` for a typical magnitude :math:`s_0` (e.g. the moment of the magnetic ion in Bohr magnetons)
the edge attributes of physical moments stay of order one. The basis stays polynomial (smooth everywhere, also at
:math:`s = 0`) and equivariant; the default ``1.0`` leaves the values unchanged.

**Functional forms and compilation.** `bipolar_spherical_harmonics`, `bond_spin` and `spin_spin` cache the module of
each argument set, so repeated calls are cheap; under `torch.compile` they run without a module, with the coupling
matrices as graph constants (also with ``fullgraph=True``). Models should still hold a `BipolarSphericalHarmonics`
module: it moves with ``.to(device)`` (the functional forms copy the coupling matrices to the input device on every
call) and is traced by `te3nn.util.jit.compile`.
"""
import functools
import math
import numbers
import sys
from typing import Optional

import torch

from te3nn.util import torch_get_default_device
from te3nn.util.jit import compile_mode

from ._decoupled import _ordinary_tensors
from ._irreps import Irreps
from ._spherical_harmonics import SphericalHarmonics
from ._wigner import wigner_3j

__all__ = ["BipolarSphericalHarmonics", "bipolar_spherical_harmonics", "bond_spin", "spin_spin"]

_ORDER_HINT = (
    "check the argument order: the degrees come first in bipolar_spherical_harmonics(lmax_a, lmax_b, a, b, ...) but "
    "after the vectors in bond_spin(r, s, lmax_r, lmax_s) and spin_spin(si, sj, lmax)"
)


def _check_degree(value, name):
    if isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a non-negative integer, got a tensor; {_ORDER_HINT}")
    if not (isinstance(value, int) and not isinstance(value, bool) and value >= 0):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _check_scale(value, name) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _check_arguments(
    lmax_a,
    lmax_b,
    parity_a,
    parity_b,
    time_reversal_a,
    time_reversal_b,
    normalize_a,
    normalize_b,
    normalization,
    jmax,
    scale_a,
    scale_b,
):
    """Validate the static arguments and return them normalised (a hashable cache key, constructor order)."""
    _check_degree(lmax_a, "lmax_a")
    _check_degree(lmax_b, "lmax_b")
    if jmax is not None:
        _check_degree(jmax, "jmax")
    for name, value in (
        ("parity_a", parity_a),
        ("parity_b", parity_b),
        ("time_reversal_a", time_reversal_a),
        ("time_reversal_b", time_reversal_b),
    ):
        if value not in (-1, 1):
            raise ValueError(f"{name} must be one of (-1, 1), got {value!r}")
    if normalization not in ("component", "norm", "integral"):
        raise ValueError(f"normalization must be 'component', 'norm' or 'integral', got {normalization!r}")
    return (
        lmax_a,
        lmax_b,
        int(parity_a),
        int(parity_b),
        int(time_reversal_a),
        int(time_reversal_b),
        bool(normalize_a),
        bool(normalize_b),
        normalization,
        jmax,
        _check_scale(scale_a, "scale_a"),
        _check_scale(scale_b, "scale_b"),
    )


def _blocks(lmax_a: int, lmax_b: int, jmax: Optional[int]):
    """``(l, lam, js)`` of every block ``(l, lam)`` that keeps at least one ``J <= jmax``, ``l`` major."""
    blocks = []
    for l in range(lmax_a + 1):
        for lam in range(lmax_b + 1):
            js = tuple(J for J in range(abs(l - lam), l + lam + 1) if jmax is None or J <= jmax)
            if js:
                blocks.append((l, lam, js))
    return blocks


def _irreps_out(lmax_a, lmax_b, parity_a, parity_b, time_reversal_a, time_reversal_b, jmax) -> Irreps:
    labels = []
    for l, lam, js in _blocks(lmax_a, lmax_b, jmax):
        p = parity_a**l * parity_b**lam
        t = time_reversal_a**l * time_reversal_b**lam
        labels += [(1, (J, p, t)) for J in js]
    return Irreps(labels)


def _mark_constant(fn):
    """What `torch.compiler.assume_constant_result` does (dynamo calls ``fn`` while tracing and keeps the returned
    tensors as graph constants), without importing ``torch._dynamo`` (about 1.5 s) when e3nn is imported."""
    fn._dynamo_marked_constant = True
    return fn


_COUPLINGS = {}


def _coupling(l: int, lam: int, jmax: Optional[int]) -> torch.Tensor:
    r"""Orthogonal coupling columns :math:`\sqrt{2J+1}\,C^{l \lambda J}` for :math:`|l - \lambda| \leq J \leq
    \min(l + \lambda, j_\mathrm{max})`, ``J`` ascending: a float64 CPU tensor ``[(2l+1)(2lam+1), sum_J (2J+1)]``, computed
    once per process and shared (do not modify it). Built as an ordinary tensor whatever the state of the first caller
    (inference mode, ``torch.device("meta")``, ``FakeTensorMode``, ...), see `te3nn.o3._decoupled._ordinary_tensors`."""
    key = (l, lam, jmax)
    U = _COUPLINGS.get(key)
    if U is None:
        js = [J for J in range(abs(l - lam), l + lam + 1) if jmax is None or J <= jmax]
        with _ordinary_tensors():
            U = torch.cat(
                [
                    math.sqrt(2 * J + 1)
                    * wigner_3j(l, lam, J, dtype=torch.float64, device="cpu").reshape((2 * l + 1) * (2 * lam + 1), -1)
                    for J in js
                ],
                dim=1,
            )
        _COUPLINGS[key] = U
    return U


@_mark_constant
def _coupling_matrices(lmax_a: int, lmax_b: int, jmax: Optional[int], dtype=torch.float64) -> tuple:
    """`_coupling` of every block of ``_blocks(lmax_a, lmax_b, jmax)``, in that order. Evaluated by dynamo while
    tracing (the Wigner matrices cannot be built in a compiled region); returning a tuple makes dynamo register every
    call under its own name, which AOT autograd needs to tell the constants of different calls apart."""
    # Shape recovery during export must not leave a runtime CPU cast feeding a CUDA contraction.
    # Keep the canonical cache in float64 and specialize these trace leaves to the incoming dtype.
    with _ordinary_tensors():
        return tuple(_coupling(l, lam, jmax).to(dtype=dtype) for l, lam, _ in _blocks(lmax_a, lmax_b, jmax))


def _couple(ya: torch.Tensor, yb: torch.Tensor, blocks) -> torch.Tensor:
    """``cat_(l, lam) (Y^l(a) (x) Y^lam(b)) @ U_(l, lam)`` for ``blocks = [(l, lam, U)]`` (``U`` cast to ``ya``)."""
    pieces = []
    for l, lam, U in blocks:
        # TorchScript must retain the input dtype symbolically. A single transfer/cast in Inductor avoids
        # folding the device copy of a CPU CG constant separately from its runtime dtype conversion.
        if torch.jit.is_tracing():
            U = U.to(device=ya.device).type_as(ya)
        else:
            U = U.to(device=ya.device, dtype=ya.dtype)
        outer = torch.einsum("...m,...n->...mn", ya[..., l * l : (l + 1) ** 2], yb[..., lam * lam : (lam + 1) ** 2])
        pieces.append(outer.flatten(-2) @ U)  # flatten, not reshape(-1): also valid for zero-size batches
    return torch.cat(pieces, dim=-1)


def _is_compiling() -> bool:
    """True while dynamo (`torch.compile`, `torch.export`) traces."""
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    if is_compiling is None:  # torch < 2.3; nothing compiles before torch._dynamo is imported
        is_compiling = getattr(sys.modules.get("torch._dynamo"), "is_compiling", None)
    return bool(is_compiling()) if is_compiling is not None else False


@compile_mode("trace")
class BipolarSphericalHarmonics(torch.nn.Module):
    r"""Module version of `bipolar_spherical_harmonics`; ``irreps_out`` is fixed at construction.

    This is the form to hold in a model: it is built once, moves with ``.to(device)``, compiles with
    ``torch.compile(fullgraph=True)`` and is traced for TorchScript (``@compile_mode("trace")``, see
    `te3nn.util.jit.compile`).

    Parameters
    ----------
    lmax_a, lmax_b : int
        maximum degree of the spherical harmonics of ``a`` and ``b``

    parity_a, parity_b : {1, -1}
        parity of the vectors ``a`` and ``b`` under inversion (bond: ``-1``, spin: ``1``)

    time_reversal_a, time_reversal_b : {1, -1}
        parity of the vectors under time reversal (bond: ``1``, spin: ``-1``)

    normalize_a, normalize_b : bool
        whether to project the vector on the unit sphere before taking the spherical harmonics; leave it ``False``
        for spins to keep the basis polynomial (smooth everywhere, also at collinear spins)

    normalization : {'component', 'norm', 'integral'}
        normalization of the factor spherical harmonics, see `te3nn.o3.spherical_harmonics`. With ``'component'`` and
        unit vectors every component of the output has unit second moment.

    jmax : int, optional
        keep only :math:`J \leq` ``jmax``. With ``None`` the basis is complete (all :math:`J`).

    scale_a, scale_b : float
        positive factors applied to an unnormalised ``a`` (resp. ``b``) before its harmonics are taken,
        :math:`Y^l(c\,a) = c^l Y^l(a)`; ignored for a normalised vector, whose direction they do not change. The
        default ``1.0`` keeps the values. Use :math:`1/s_0` for a typical magnitude :math:`s_0` of the vectors (e.g.
        magnetic moments in Bohr magnetons) to keep the blocks of order one, see the module documentation.

    Attributes
    ----------
    irreps_out : `te3nn.o3.Irreps`
        blocks ``1x(J, p_a**l * p_b**lam, t_a**l * t_b**lam)`` ordered by ``l`` (major), ``lam``, then ``J`` ascending;
        not simplified
    """

    def __init__(
        self,
        lmax_a: int,
        lmax_b: int,
        parity_a: int,
        parity_b: int,
        time_reversal_a: int,
        time_reversal_b: int,
        normalize_a: bool = True,
        normalize_b: bool = False,
        normalization: str = "component",
        jmax: Optional[int] = None,
        scale_a: float = 1.0,
        scale_b: float = 1.0,
    ):
        super().__init__()
        args = _check_arguments(
            lmax_a,
            lmax_b,
            parity_a,
            parity_b,
            time_reversal_a,
            time_reversal_b,
            normalize_a,
            normalize_b,
            normalization,
            jmax,
            scale_a,
            scale_b,
        )
        self.lmax_a, self.lmax_b, self.jmax = lmax_a, lmax_b, jmax
        self.scale_a, self.scale_b = args[-2:]
        # factors actually applied in forward (1.0: no multiplication, bit-identical to the unscaled basis)
        self._factor_a = 1.0 if normalize_a else self.scale_a
        self._factor_b = 1.0 if normalize_b else self.scale_b
        self.sh_a = SphericalHarmonics(list(range(lmax_a + 1)), args[6], normalization)
        self.sh_b = SphericalHarmonics(list(range(lmax_b + 1)), args[7], normalization)

        self._plan = []
        device = torch_get_default_device()
        for l, lam, _ in _blocks(lmax_a, lmax_b, jmax):
            # orthogonal coupling matrix [(2l+1)(2lam+1), sum_J (2J+1)], float64, cast to the input dtype in forward;
            # a copy of the process-wide one, on the default device
            name = f"_couple_{l}_{lam}"
            self.register_buffer(name, _coupling(l, lam, jmax).to(device=device, copy=True), persistent=False)
            self._plan.append((l, lam, name))
        self._plan = tuple(self._plan)
        self.irreps_out = _irreps_out(lmax_a, lmax_b, *args[2:6], jmax)

    def __repr__(self):
        scales = "".join(f", {k}={v!r}" for k, v in (("scale_a", self.scale_a), ("scale_b", self.scale_b)) if v != 1.0)
        return (
            f"{self.__class__.__name__}(lmax_a={self.lmax_a}, lmax_b={self.lmax_b}, jmax={self.jmax}{scales} "
            f"-> {self.irreps_out})"
        )

    def __setstate__(self, state):
        super().__setstate__(state)
        if "_factor_a" not in self.__dict__:  # a whole-module pickle of 7e25011, before the scale arguments
            self.scale_a = self.scale_b = 1.0
            self._factor_a = self._factor_b = 1.0

    def _make_tracing_inputs(self, n: int):
        """Example inputs for `te3nn.util.jit.compile` (batch sizes 2, 3, ...)."""
        return [{"forward": (torch.randn(2 + i, 3), torch.randn(2 + i, 3))} for i in range(n)]

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        r"""Evaluate on vectors ``a`` and ``b`` of shapes ``(..., 3)`` (broadcast against each other).

        Returns
        -------
        `torch.Tensor`
            tensor of shape ``(..., irreps_out.dim)``
        """
        if self._factor_a != 1.0:
            a = a * self._factor_a
        if self._factor_b != 1.0:
            b = b * self._factor_b
        blocks = [(l, lam, getattr(self, name)) for l, lam, name in self._plan]
        return _couple(self.sh_a(a), self.sh_b(b), blocks)


@functools.lru_cache(maxsize=32)
def _cached_module(*args) -> BipolarSphericalHarmonics:
    """The module of the functional forms, an ordinary CPU module whatever the state of the first caller (inference
    mode, a device context, dispatch modes): one call must not break the later ones."""
    with _ordinary_tensors():
        return BipolarSphericalHarmonics(*args).cpu()


def _evaluate(a, b, lmax_a, lmax_b, normalize_a, normalize_b, normalization, jmax, scale_a, scale_b):
    """`BipolarSphericalHarmonics.forward` without a module: what the functional forms trace under `torch.compile`
    (modules cannot be built in a compiled region; the coupling matrices become graph constants)."""
    if not normalize_a and scale_a != 1.0:
        a = a * scale_a
    if not normalize_b and scale_b != 1.0:
        b = b * scale_b
    ya = SphericalHarmonics(list(range(lmax_a + 1)), normalize_a, normalization)(a)
    yb = SphericalHarmonics(list(range(lmax_b + 1)), normalize_b, normalization)(b)
    blocks = []
    for (l, lam, _), U in zip(_blocks(lmax_a, lmax_b, jmax), _coupling_matrices(lmax_a, lmax_b, jmax, ya.dtype)):
        blocks.append((l, lam, U))
    return _couple(ya, yb, blocks)


def bipolar_spherical_harmonics(
    lmax_a: int,
    lmax_b: int,
    a: torch.Tensor,
    b: torch.Tensor,
    parity_a: int,
    parity_b: int,
    time_reversal_a: int,
    time_reversal_b: int,
    normalize_a: bool = True,
    normalize_b: bool = False,
    normalization: str = "component",
    jmax: Optional[int] = None,
    scale_a: float = 1.0,
    scale_b: float = 1.0,
):
    r"""Bipolar spherical harmonics :math:`B^J_{l \lambda}(a, b)` for all :math:`l \leq` ``lmax_a``,
    :math:`\lambda \leq` ``lmax_b`` and :math:`J \leq` ``jmax``.

    See `BipolarSphericalHarmonics` for the parameters. Like `te3nn.o3.spherical_harmonics` the degrees come first,
    then the vectors: ``bipolar_spherical_harmonics(lmax_a, lmax_b, a, b, ...)``. Note that `bond_spin` and
    `spin_spin` take the vectors first.

    The module of each argument set is built on the first call and cached (32 most recent sets), so repeated calls
    are cheap. Under `torch.compile` the function is traced without a module (the coupling matrices become graph
    constants), also with ``fullgraph=True`` and without a previous eager call. A model should hold a
    `BipolarSphericalHarmonics` instead, see the module documentation.

    Returns
    -------
    irreps : `te3nn.o3.Irreps`
        the labels ``(J, parity_a**l * parity_b**lam, time_reversal_a**l * time_reversal_b**lam)``, consistent with
        `te3nn.o3.Irreps.D_from_angles` (``k``: inversion, ``kt``: time reversal)

    values : `torch.Tensor`
        tensor of shape ``(..., irreps.dim)``

    Examples
    --------
    Bond direction and spin (bond polar and T-even, spin axial and T-odd):

    >>> irreps, values = bipolar_spherical_harmonics(1, 1, torch.randn(5, 3), torch.randn(5, 3), -1, 1, 1, -1)
    >>> irreps
    1x0ee+1x1eo+1x1oe+1x0oo+1x1oo+1x2oo
    >>> values.shape
    torch.Size([5, 16])
    """
    args = _check_arguments(
        lmax_a,
        lmax_b,
        parity_a,
        parity_b,
        time_reversal_a,
        time_reversal_b,
        normalize_a,
        normalize_b,
        normalization,
        jmax,
        scale_a,
        scale_b,
    )
    if _is_compiling():
        irreps = _irreps_out(lmax_a, lmax_b, *args[2:6], jmax)
        return irreps, _evaluate(a, b, lmax_a, lmax_b, *args[6:])
    module = _cached_module(*args)
    return module.irreps_out, module(a, b)


def bond_spin(r: torch.Tensor, s: torch.Tensor, lmax_r: int, lmax_s: int, jmax: Optional[int] = None, spin_scale: float = 1.0):
    r"""Bipolar harmonics of a bond ``r`` (polar, T-even, normalised) and a spin ``s`` (axial, T-odd, unnormalised).

    The :math:`J = 0` and :math:`J = 1` parts of :math:`(l, \lambda) = (1, 1)` are proportional to
    :math:`\hat r \cdot s` (``0oo``) and :math:`\hat r \times s` (``1oo``), the SpinGNN conventions.

    **Argument order**: the vectors come first, then the degrees, ``bond_spin(r, s, lmax_r, lmax_s)``, unlike
    `bipolar_spherical_harmonics` (degrees first); kept for backward compatibility. Passing the degrees by keyword,
    ``bond_spin(r, s, lmax_r=2, lmax_s=2)``, makes calls unambiguous. Equivalent to
    ``bipolar_spherical_harmonics(lmax_r, lmax_s, r, s, -1, 1, 1, -1, normalize_a=True, normalize_b=False, jmax=jmax,
    scale_b=spin_scale)``.

    Parameters
    ----------
    r : `torch.Tensor`
        bond vectors of shape ``(..., 3)``, normalised internally

    s : `torch.Tensor`
        spins of shape ``(..., 3)``, broadcast against ``r``

    lmax_r, lmax_s : int
        maximum degrees of the bond and spin harmonics

    jmax : int, optional
        keep only :math:`J \leq` ``jmax``

    spin_scale : float
        positive factor applied to ``s`` first: the blocks of spin degree :math:`\lambda` scale as
        ``spin_scale**lam``. Use ``1 / s0`` for a typical moment ``s0`` to keep the attributes of physical moments of
        order one; the default ``1.0`` keeps the values.

    Returns
    -------
    (`te3nn.o3.Irreps`, `torch.Tensor`)
    """
    _check_degree(lmax_r, "lmax_r")
    _check_degree(lmax_s, "lmax_s")
    return bipolar_spherical_harmonics(
        lmax_r, lmax_s, r, s, -1, 1, 1, -1, normalize_a=True, normalize_b=False, jmax=jmax, scale_b=spin_scale
    )


def spin_spin(si: torch.Tensor, sj: torch.Tensor, lmax: int, jmax: Optional[int] = None, spin_scale: float = 1.0):
    r"""Bipolar harmonics of two spins (axial, T-odd, both unnormalised).

    The :math:`J = 0` and :math:`J = 1` parts of :math:`(\lambda_i, \lambda_j) = (1, 1)` are proportional to
    :math:`s_i \cdot s_j` (``0ee``) and :math:`s_i \times s_j` (``1ee``); being polynomials they are smooth at
    collinear spins.

    **Argument order**: the vectors come first, ``spin_spin(si, sj, lmax)``, as in `bond_spin` and unlike
    `bipolar_spherical_harmonics` (degrees first). Equivalent to ``bipolar_spherical_harmonics(lmax, lmax, si, sj, 1,
    1, -1, -1, normalize_a=False, normalize_b=False, jmax=jmax, scale_a=spin_scale, scale_b=spin_scale)``.

    Parameters
    ----------
    si, sj : `torch.Tensor`
        spins of shape ``(..., 3)``

    lmax : int
        maximum degree of both spin harmonics

    jmax : int, optional
        keep only :math:`J \leq` ``jmax``

    spin_scale : float
        positive factor applied to both spins first: the block :math:`(\lambda_i, \lambda_j)` scales as
        ``spin_scale**(lam_i + lam_j)``. Use ``1 / s0`` for a typical moment ``s0``; the default ``1.0`` keeps the
        values.

    Returns
    -------
    (`te3nn.o3.Irreps`, `torch.Tensor`)
    """
    _check_degree(lmax, "lmax")
    return bipolar_spherical_harmonics(
        lmax,
        lmax,
        si,
        sj,
        1,
        1,
        -1,
        -1,
        normalize_a=False,
        normalize_b=False,
        jmax=jmax,
        scale_a=spin_scale,
        scale_b=spin_scale,
    )
