from typing import List, Tuple

import torch

from te3nn import o3
from te3nn.nn import Extract, Activation
from te3nn.util.jit import compile_mode


@compile_mode("script")
class _Sortcut(torch.nn.Module):
    def __init__(self, *irreps_outs):
        super().__init__()
        self.irreps_outs = tuple(o3.Irreps(irreps).simplify() for irreps in irreps_outs)
        irreps_in = sum(self.irreps_outs, o3.Irreps([]))

        i = 0
        instructions = []
        for irreps_out in self.irreps_outs:
            instructions += [tuple(range(i, i + len(irreps_out)))]
            i += len(irreps_out)
        assert len(irreps_in) == i, (len(irreps_in), i)

        irreps_in, p, _ = irreps_in.sort()
        instructions = [tuple(p[i] for i in x) for x in instructions]

        self.cut = Extract(irreps_in, self.irreps_outs, instructions)
        self.irreps_in = irreps_in.simplify()

    def slices(self, output):
        """Map one extraction result to the corresponding source feature ranges."""
        ranges = []
        for i in self.cut.instructions[output]:
            start = self.cut.irreps_in[:i].dim
            length = self.cut.irreps_in[i].dim
            if length == 0:
                continue
            if ranges and start == ranges[-1][0] + ranges[-1][1]:
                prev, width = ranges.pop()
                ranges.append((prev, width + length))
            else:
                ranges.append((start, length))
        return ranges

    def forward(self, x):
        return self.cut(x)


def _slice_features(x: torch.Tensor, slices: List[Tuple[int, int]]) -> torch.Tensor:
    if len(slices) == 1:
        start, length = slices[0]
        return x.narrow(-1, start, length)
    if len(slices) == 0:
        return x.narrow(-1, 0, 0)
    return torch.cat([x.narrow(-1, start, length) for start, length in slices], dim=-1)


def _activate_slices(x, activation, widths):
    """Use the validated scalar activations without tracing Irrep objects."""
    # The recursive e3nn JIT helper can replace Activation with a traced
    # child in-place. Its compiled forward owns the same validated slices.
    if isinstance(activation, torch.jit.ScriptModule):
        return activation(x)
    if not widths:
        return torch.zeros_like(x)
    values = []
    start = 0
    for length, act in zip(widths, activation.acts):
        section = x.narrow(-1, start, length)
        values.append(section if act is None else act(section))
        start += length
    return values[0] if len(values) == 1 else torch.cat(values, dim=-1)


@compile_mode("script")
class Gate(torch.nn.Module):
    r"""Gate activation function.

    The gate activation is a direct sum of two sets of irreps. The first set
    of irreps is ``irreps_scalars`` passed through activation functions
    ``act_scalars``. The second set of irreps is ``irreps_gated`` multiplied
    by the scalars ``irreps_gates`` passed through activation functions
    ``act_gates``. Mathematically, this can be written as:

    .. math::
        \left(\bigoplus_i \phi_i(x_i) \right) \oplus \left(\bigoplus_j \phi_j(g_j) y_j \right)

    where :math:`x_i` and :math:`\phi_i` are from ``irreps_scalars`` and
    ``act_scalars``, and :math:`g_j`, :math:`\phi_j`, and :math:`y_j` are
    from ``irreps_gates``, ``act_gates``, and ``irreps_gated``.

    The parameters passed in should adhere to the following conditions:

    1. ``len(irreps_scalars) == len(act_scalars)``.
    2. ``len(irreps_gates) == len(act_gates)``.
    3. ``irreps_gates.num_irreps == irreps_gated.num_irreps``.

    Parameters
    ----------
    irreps_scalars : `te3nn.o3.Irreps`
        Representation of the scalars that will be passed through the
        activation functions ``act_scalars``.

    act_scalars : list of function or None
        Activation functions acting on the scalars.

    irreps_gates : `te3nn.o3.Irreps`
        Representation of the scalars that will be passed through the
        activation functions ``act_gates`` and multiplied by the
        ``irreps_gated``.

    act_gates : list of function or None
        Activation functions acting on the gates. The number of functions in
        the list should match the number of irrep groups in ``irreps_gates``.

    irreps_gated : `te3nn.o3.Irreps`
        Representation of the gated tensors.
        ``irreps_gates.num_irreps == irreps_gated.num_irreps``

    Examples
    --------

    >>> g = Gate("16x0o", [torch.tanh], "32x0o", [torch.tanh], "16x1e+16x1o")
    >>> g.irreps_out
    16x0oe+16x1oe+16x1ee
    """

    _scalar_slices: List[Tuple[int, int]]
    _gate_slices: List[Tuple[int, int]]
    _gated_slices: List[Tuple[int, int, int]]

    def __init__(self, irreps_scalars, act_scalars, irreps_gates, act_gates, irreps_gated):
        super().__init__()
        irreps_scalars = o3.Irreps(irreps_scalars)
        irreps_gates = o3.Irreps(irreps_gates)
        irreps_gated = o3.Irreps(irreps_gated)

        if len(irreps_gates) > 0 and irreps_gates.lmax > 0:
            raise ValueError(f"Gate scalars must be scalars, instead got irreps_gates = {irreps_gates}")
        if len(irreps_scalars) > 0 and irreps_scalars.lmax > 0:
            raise ValueError(f"Scalars must be scalars, instead got irreps_scalars = {irreps_scalars}")
        if irreps_gates.num_irreps != irreps_gated.num_irreps:
            raise ValueError(
                f"There are {irreps_gated.num_irreps} irreps in irreps_gated, but a different number "
                f"({irreps_gates.num_irreps}) of gate scalars in irreps_gates"
            )

        self.sc = _Sortcut(irreps_scalars, irreps_gates, irreps_gated)
        self.irreps_scalars, self.irreps_gates, self.irreps_gated = self.sc.irreps_outs
        self._irreps_in = self.sc.irreps_in

        self.act_scalars = Activation(irreps_scalars, act_scalars)
        irreps_scalars = self.act_scalars.irreps_out

        self.act_gates = Activation(irreps_gates, act_gates)
        irreps_gates = self.act_gates.irreps_out

        self.mul = o3.ElementwiseTensorProduct(irreps_gated, irreps_gates)
        irreps_gated = self.mul.irreps_out

        self._irreps_out = irreps_scalars + irreps_gated
        self._make_fused_layout()

    def _make_fused_layout(self):
        self._input_dim = self._irreps_in.dim
        self._scalar_slices = self.sc.slices(0)
        self._gate_slices = self.sc.slices(1)
        self._scalar_widths = tuple(mul for mul, _ in self.act_scalars.irreps_in)
        self._gate_widths = tuple(mul for mul, _ in self.act_gates.irreps_in)
        # Gate irreps may split an input block. Each piece reads its features
        # directly from the sorted input and keeps its original output position.
        self._gated_slices = []
        remaining = iter(self.sc.slices(2))
        start, length = next(remaining, (0, 0))
        for mul, ir in self.mul.irreps_in1:
            width = mul * ir.dim
            while width and length:
                take = min(length, width)
                self._gated_slices.append((start, take // ir.dim, ir.dim))
                start += take
                length -= take
                width -= take
                if length == 0:
                    start, length = next(remaining, (0, 0))
            if width:
                raise RuntimeError("Gate extraction and tensor-product layouts disagree")

    @torch.jit.unused
    def __setstate__(self, state):
        super().__setstate__(state)
        if "_gated_slices" not in state:
            self._make_fused_layout()

    def __repr__(self):
        return f"{self.__class__.__name__} ({self.irreps_in} -> {self.irreps_out})"

    def forward(self, features):
        """Evaluate the gated activation function.

        Parameters
        ----------
        features : `torch.Tensor`
            tensor of shape ``(..., irreps_in.dim)``

        Returns
        -------
        `torch.Tensor`
            tensor of shape ``(..., irreps_out.dim)``
        """
        torch._assert(features.shape[-1] == self._input_dim, "invalid input shape")
        scalars = _slice_features(features, self._scalar_slices)
        if torch.jit.is_scripting():
            scalars = self.act_scalars(scalars)
        else:
            scalars = _activate_slices(scalars, self.act_scalars, self._scalar_widths)
        if not self._gated_slices:
            return scalars
        gates = _slice_features(features, self._gate_slices)
        if torch.jit.is_scripting():
            gates = self.act_gates(gates)
        else:
            gates = _activate_slices(gates, self.act_gates, self._gate_widths)
        output = [scalars]
        offset = 0
        for start, mul, dim in self._gated_slices:
            size = features.shape[:-1] + (mul, dim)
            value = features.narrow(-1, start, mul * dim).reshape(size)
            gate = gates.narrow(-1, offset, mul).unsqueeze(-1)
            output.append((value * gate).flatten(-2))
            offset += mul
        return torch.cat(output, dim=-1)

    @property
    def irreps_in(self):
        """Input representations."""
        return self._irreps_in

    @property
    def irreps_out(self):
        """Output representations."""
        return self._irreps_out
