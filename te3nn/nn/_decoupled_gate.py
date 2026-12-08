r"""Gate nonlinearity for `DIrreps` (no-SOC features of :math:`O(3)_\mathrm{lattice} \times O(3)_\mathrm{spin}`)."""
import torch

from te3nn.math import normalize2mom
from te3nn.o3._decoupled import DIrrep, DIrreps, _checks_enabled
from te3nn.util.jit import compile_mode

__all__ = ["DecoupledGate"]


def _parity_of(act) -> int:
    """``1`` for an even function, ``-1`` for an odd one, ``0`` otherwise (same probe as `te3nn.nn.Activation`)."""
    from te3nn.util._argtools import _get_device

    x = torch.linspace(0, 10, 256, device=_get_device(act))
    with torch.no_grad():
        a1, a2 = act(x), act(-x)
    if (a1 - a2).abs().max() < 1e-5:
        return 1
    if (a1 + a2).abs().max() < 1e-5:
        return -1
    return 0


def _act_name(act) -> str:
    f = getattr(act, "f", act)
    return getattr(f, "__name__", None) or repr(f)


class _DecoupledActivation(torch.nn.Module):
    r"""Scalar activations on the ``(0, p | 0, t)`` blocks of a `DIrreps`, parity rules applied to both ``p`` and ``t``.

    A function acting on a block that is odd under lattice inversion (``p = -1``) or under time reversal (``t = -1``)
    must itself be even or odd: an even function makes that parity even, an odd one keeps it.
    """

    def __init__(self, irreps_in, acts, role: str = "scalar"):
        super().__init__()
        irreps_in = DIrreps(irreps_in)
        acts = list(acts)
        if len(irreps_in) != len(acts):
            raise ValueError(f"{len(irreps_in)} blocks in {irreps_in} but {len(acts)} activation functions")
        acts = [normalize2mom(act) if act is not None else None for act in acts]

        irreps_out = []
        for (mul, ir), act in zip(irreps_in, acts):
            if act is None:
                irreps_out.append((mul, ir))
                continue
            if ir.l != 0 or ir.lam != 0:
                raise ValueError(f"DecoupledGate: cannot apply an activation function to the non-scalar block {mul}x{ir}")
            p_act = _parity_of(act)
            p_out = p_act if ir.p == -1 else ir.p
            t_out = p_act if ir.t == -1 else ir.t
            if p_out == 0 or t_out == 0:
                odd = []
                if p_out == 0:
                    odd.append("odd under lattice inversion (p = -1)")
                if t_out == 0:
                    odd.append("odd under time reversal (t = -1)")
                raise ValueError(
                    f"DecoupledGate: the {role} block {mul}x{ir} is {' and '.join(odd)}, so its activation function must "
                    f"be even or odd, but `{_act_name(act)}` is neither. Use an odd function (e.g. tanh), an even one "
                    f"(e.g. abs), or apply this activation to an invariant 0e|0e block instead."
                )
            irreps_out.append((mul, DIrrep(0, p_out, 0, t_out)))

        self.irreps_in = irreps_in
        self.irreps_out = DIrreps(irreps_out)
        self.acts = torch.nn.ModuleList(acts)
        self._setup_forward()

    def _setup_forward(self):
        """(offset, width) of every block, plain ints for forward() (no DIrreps read there)."""
        offsets = [s.start for s in self.irreps_in.slices()]
        self._spans = tuple((offset, mul * ir.dim) for offset, (mul, ir) in zip(offsets, self.irreps_in))

    def __setstate__(self, state):
        super().__setstate__(state)
        if "_spans" not in self.__dict__:  # a whole-module pickle of 7e25011
            self._setup_forward()

    def forward(self, features):
        output = []
        for (index, width), act in zip(self._spans, self.acts):
            if act is not None:
                output.append(act(features.narrow(-1, index, width)))
            else:
                output.append(features.narrow(-1, index, width))
        if len(output) > 1:
            return torch.cat(output, dim=-1)
        if len(output) == 1:
            return output[0]
        return torch.zeros_like(features)


class _DecoupledSortcut(torch.nn.Module):
    """Split a sorted `DIrreps` input into the given (simplified) parts, like ``te3nn.nn._gate._Sortcut``."""

    def __init__(self, *irreps_outs):
        super().__init__()
        self.irreps_outs = tuple(DIrreps(irreps).simplify() for irreps in irreps_outs)
        irreps_in = sum(self.irreps_outs, DIrreps())

        i = 0
        instructions = []
        for irreps_out in self.irreps_outs:
            instructions.append(tuple(range(i, i + len(irreps_out))))
            i += len(irreps_out)

        irreps_in, p, _ = irreps_in.sort()
        slices = irreps_in.slices()
        self._spans = tuple(
            tuple((slices[p[k]].start, slices[p[k]].stop - slices[p[k]].start) for k in ins) for ins in instructions
        )
        self.irreps_in = irreps_in.simplify()
        self._in_dim = self.irreps_in.dim

    def __setstate__(self, state):
        super().__setstate__(state)
        if "_in_dim" not in self.__dict__:  # a whole-module pickle of 7e25011
            self._in_dim = self.irreps_in.dim

    def forward(self, x):
        if _checks_enabled() and x.shape[-1] != self._in_dim:
            raise ValueError(f"Incorrect last dimension: {x.shape[-1]} instead of {self._in_dim}")
        out = []
        for spans in self._spans:
            parts = [x.narrow(-1, start, length) for start, length in spans]
            if len(parts) == 1:
                out.append(parts[0])
            elif parts:
                out.append(torch.cat(parts, dim=-1))
            else:
                out.append(x.new_zeros(x.shape[:-1] + (0,)))
        return tuple(out)


@compile_mode("trace")
class DecoupledGate(torch.nn.Module):
    r"""Gate activation for `DIrreps`, the analogue of `te3nn.nn.Gate`.

    .. math::
        \left(\bigoplus_i \phi_i(x_i) \right) \oplus \left(\bigoplus_j \phi_j(g_j) y_j \right)

    The scalars :math:`x_i` and the gates :math:`g_j` are blocks with ``l = 0`` and ``lam = 0`` (of any parity ``p``
    and time reversal ``t``). The parity rule of `te3nn.nn.Activation` is applied to both gradings: a function acting on
    a block that is odd under lattice inversion or under time reversal must be even or odd, otherwise a ``ValueError``
    is raised. A gated block ``(l, p | lam, t)`` multiplied by a gate ``(0, p_g | 0, t_g)`` becomes
    ``(l, p * p_g | lam, t * t_g)``.

    As in `te3nn.nn.Gate` the input is the sorted (`DIrrep` order) and simplified concatenation of the three parts, see
    ``irreps_in``; the output is ``act_scalars.irreps_out + gated``. The `DIrrep` order puts natural parities first
    (``0e|0e`` before ``0o|0o``), while `te3nn.o3.Irreps.sort` puts odd before even, so the input layout differs from
    that of `te3nn.nn.Gate` on the corresponding `te3nn.o3.Irreps`.

    The forward compiles with ``torch.compile(fullgraph=True)``; for TorchScript the module is traced
    (``@compile_mode("trace")``, see `te3nn.util.jit.compile`).

    Parameters
    ----------
    irreps_scalars : `DIrreps`
        scalars passed through ``act_scalars``

    act_scalars : list of function or None
        one per block of ``irreps_scalars``

    irreps_gates : `DIrreps`
        scalars passed through ``act_gates`` and multiplied with ``irreps_gated``

    act_gates : list of function or None
        one per block of ``irreps_gates``

    irreps_gated : `DIrreps`
        gated blocks, ``irreps_gates.num_irreps == irreps_gated.num_irreps``

    Examples
    --------
    >>> g = DecoupledGate("4x0e|0e", [torch.nn.functional.silu], "2x0e|0o", [torch.tanh], "2x1o|1o")
    >>> g.irreps_in
    4x0e|0e+2x0e|0o+2x1o|1o
    >>> g.irreps_out
    4x0e|0e+2x1o|1e
    """

    def __init__(self, irreps_scalars, act_scalars, irreps_gates, act_gates, irreps_gated):
        super().__init__()
        irreps_scalars = DIrreps(irreps_scalars)
        irreps_gates = DIrreps(irreps_gates)
        irreps_gated = DIrreps(irreps_gated)

        for name, irreps in (("irreps_scalars", irreps_scalars), ("irreps_gates", irreps_gates)):
            if any(ir.l != 0 or ir.lam != 0 for _, ir in irreps):
                raise ValueError(f"{name} must contain only scalar blocks (l = 0 and lam = 0), got {irreps}")
        if irreps_gates.num_irreps != irreps_gated.num_irreps:
            raise ValueError(
                f"There are {irreps_gated.num_irreps} irreps in irreps_gated, but a different number "
                f"({irreps_gates.num_irreps}) of gate scalars in irreps_gates"
            )

        self.sc = _DecoupledSortcut(irreps_scalars, irreps_gates, irreps_gated)
        self.irreps_scalars, self.irreps_gates, self.irreps_gated = self.sc.irreps_outs
        self._irreps_in = self.sc.irreps_in

        self.act_scalars = _DecoupledActivation(irreps_scalars, act_scalars, "scalar")
        self.act_gates = _DecoupledActivation(irreps_gates, act_gates, "gate")

        # gate labels after activation, one per gated irrep; split the gated blocks where the gate label changes
        gate_labels = [(ir.p, ir.t) for mul, ir in self.act_gates.irreps_out for _ in range(mul)]
        self._gating = []
        gated_out = []
        i_gate = 0
        offset = 0
        for mul, ir in self.irreps_gated:
            u = 0
            while u < mul:
                label = gate_labels[i_gate + u]
                v = u
                while v < mul and gate_labels[i_gate + v] == label:
                    v += 1
                self._gating.append((offset + u * ir.dim, v - u, ir.dim, i_gate + u))
                gated_out.append((v - u, DIrrep(ir.l, ir.p * label[0], ir.lam, ir.t * label[1])))
                u = v
            offset += mul * ir.dim
            i_gate += mul

        self._irreps_out = self.act_scalars.irreps_out + DIrreps(gated_out)
        self._setup_forward()

    def _setup_forward(self):
        self._has_gates = self.irreps_gates.dim > 0
        self._in_dim = self._irreps_in.dim

    def __setstate__(self, state):
        super().__setstate__(state)
        if "_has_gates" not in self.__dict__:  # a whole-module pickle of 7e25011
            self._setup_forward()

    def __repr__(self):
        return f"{self.__class__.__name__} ({self.irreps_in} -> {self.irreps_out})"

    @property
    def irreps_in(self):
        """Input representations."""
        return self._irreps_in

    @property
    def irreps_out(self):
        """Output representations."""
        return self._irreps_out

    def _make_tracing_inputs(self, n: int):
        """Example inputs for `te3nn.util.jit.compile` (batch sizes 2, 3, ...)."""
        return [{"forward": (torch.randn(2 + i, self._in_dim),)} for i in range(n)]

    def forward(self, features):
        """Evaluate on ``features`` of shape ``(..., irreps_in.dim)``; returns ``(..., irreps_out.dim)``."""
        scalars, gates, gated = self.sc(features)
        scalars = self.act_scalars(scalars)
        if self._has_gates:
            gates = self.act_gates(gates)
            out = [scalars]
            batch = gated.shape[:-1]
            for start, mul, dim, i_gate in self._gating:
                y = gated.narrow(-1, start, mul * dim).reshape(batch + (mul, dim))
                g = gates.narrow(-1, i_gate, mul)
                out.append((y * g[..., None]).reshape(batch + (mul * dim,)))
            return torch.cat(out, dim=-1)
        return scalars
