"""Species-indexed equivariant self-connections."""

import math
from typing import NamedTuple, Optional, Tuple, Union

import torch

from te3nn import o3
from te3nn.util.codegen import CodeGenMixin
from ._linear import _codegen_linear


class _SpeciesPlan(NamedTuple):
    shape: Tuple[int, ...]
    order: torch.Tensor
    inverse: torch.Tensor
    offsets: Tuple[int, ...]


class _PermuteRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, order, inverse):
        ctx.save_for_backward(order, inverse)
        return tensor.index_select(0, order)

    @staticmethod
    def backward(ctx, grad):
        order, inverse = ctx.saved_tensors
        # The inverse permutation is a gather. The default index_select
        # backward uses scatter-add even when all indices are unique.
        return _PermuteRows.apply(grad, inverse, order), None, None


class IndexedLinear(CodeGenMixin, torch.nn.Module):
    r"""Equivariant linear transform with one weight matrix per species.

    ``features`` has shape ``(..., irreps_in.dim)`` and integer ``species``
    has shape ``(...,)``. The selected weight row uses the ordinary
    `te3nn.o3.Linear` layout, matching only complete :math:`(l,p,t)` labels.
    External weights, when provided, have shape ``(num_species, weight_numel)``.

    Call :meth:`prepare` once and pass the result instead of ``species`` when
    atom ordering and species are constant across multiple forwards. The plan
    groups rows by species without expanding weights or storing dense one-hot
    inputs. Sorting and host offset construction occur when the plan is made.
    Similarly sized species groups share a batched GEMM, with bounded padding
    for unequal counts. Highly skewed populations are processed as segments.
    """

    def __init__(self, irreps_in, irreps_out, num_species: int, *, internal_weights: bool = True):
        super().__init__()
        if num_species < 1:
            raise ValueError("num_species must be positive")
        self.num_species = num_species
        self.internal_weights = internal_weights
        self.linear = o3.Linear(irreps_in, irreps_out, internal_weights=False, grouped_gemm=False)
        self.irreps_in = self.linear.irreps_in
        self.irreps_out = self.linear.irreps_out
        self.weight_numel = self.linear.weight_numel
        compiled, _, _ = _codegen_linear(
            self.irreps_in, self.irreps_out, self.linear.instructions, indexed_weights=True, optimize_einsums=False
        )
        self._codegen_register({"_species_linear": compiled})
        if internal_weights and self.weight_numel:
            self.weight = torch.nn.Parameter(torch.randn(num_species, self.weight_numel))
        else:
            self.register_buffer("weight", torch.empty(num_species, 0))

    def prepare(self, species: torch.Tensor) -> _SpeciesPlan:
        """Group equally labeled rows stably and record the inverse permutation."""
        if species.dtype not in (torch.int32, torch.int64):
            raise ValueError("species must have signed integer dtype int32 or int64")
        flat = species.reshape(-1)
        order = flat.argsort(stable=True)
        labels = flat.index_select(0, order)
        bounds = torch.arange(self.num_species + 1, device=species.device, dtype=torch.int64)
        offsets = tuple(torch.searchsorted(labels, bounds).tolist())
        if offsets[0] or offsets[-1] != flat.numel():
            raise ValueError("species index out of range")
        return _SpeciesPlan(tuple(species.shape), order, order.argsort(), offsets)

    def weight_from_fctp(self, weight: torch.Tensor) -> torch.Tensor:
        """Convert weights of a shared FCTP with second irreps `num_species x 0ee`.

        The FCTP must use the default component and element normalization.
        The returned bank absorbs the extra species factor so its output
        equals the FCTP applied to a one-hot species vector.
        """
        if weight.shape != (self.num_species * self.weight_numel,):
            raise ValueError("Unexpected flat FullyConnectedTensorProduct weight shape")
        if not self.weight_numel:
            return weight.reshape(self.num_species, 0)
        parts = []
        offset = 0
        for ins in self.linear.instructions:
            mul_in, mul_out = ins.path_shape
            length = self.num_species * mul_in * mul_out
            if length:
                part = weight.narrow(0, offset, length).reshape(mul_in, self.num_species, mul_out)
                parts.append(part.transpose(0, 1).reshape(self.num_species, mul_in * mul_out))
                offset += length
        return torch.cat(parts, dim=-1) / math.sqrt(self.num_species)

    def forward(
        self, features: torch.Tensor, species: Union[torch.Tensor, _SpeciesPlan], weight: Optional[torch.Tensor] = None
    ):
        plan = self.prepare(species) if isinstance(species, torch.Tensor) else species
        if features.ndim == 0 or features.shape[:-1] != plan.shape or features.shape[-1] != self.irreps_in.dim:
            raise ValueError("Unexpected feature or species shape")
        if features.device != plan.order.device or len(plan.offsets) != self.num_species + 1:
            raise ValueError("Compiled species plan does not match this device or species count")
        if weight is None:
            if self.weight_numel and not self.internal_weights:
                raise ValueError("Weights must be supplied when internal_weights is False")
            weight = self.weight
        if weight.shape != (self.num_species, self.weight_numel):
            raise ValueError("Unexpected species weight bank shape")
        if not self.weight_numel or not plan.order.numel():
            out = features.new_zeros(plan.shape + (self.irreps_out.dim,))
            if self.weight_numel:
                return out + features.sum() * 0 + weight.sum() * 0
            return out
        flat = features.reshape(plan.order.numel(), self.irreps_in.dim)
        bank = weight.unbind(0)
        if self.num_species == 1:
            return self.linear(flat, bank[0]).reshape(plan.shape + (self.irreps_out.dim,))
        grouped = _PermuteRows.apply(flat, plan.order, plan.inverse)
        lengths = tuple(stop - start for start, stop in zip(plan.offsets, plan.offsets[1:]))
        width = max(lengths)
        if width * self.num_species <= 2 * plan.order.numel():
            # Species are the BMM batch axis. Zero padding is bounded by the
            # number of real rows, so skewed populations use the segmented path.
            balanced = all(count == width for count in lengths)
            if balanced:
                aligned = grouped.reshape(self.num_species, width, self.irreps_in.dim)
            else:
                aligned = torch.stack(
                    [
                        torch.nn.functional.pad(grouped.narrow(0, start, count), (0, 0, 0, width - count))
                        for start, count in zip(plan.offsets, lengths)
                    ]
                )
            out = self._species_linear(aligned, weight, self.linear.bias)
            if balanced:
                result = out.reshape(plan.order.numel(), self.irreps_out.dim)
            else:
                result = torch.cat([row.narrow(0, 0, count) for row, count in zip(out.unbind(0), lengths) if count])
        else:
            output = [
                self.linear(grouped.narrow(0, start, count), w)
                for w, start, count in zip(bank, plan.offsets, lengths)
                if count
            ]
            result = output[0] if len(output) == 1 else torch.cat(output, dim=0)
        return _PermuteRows.apply(result, plan.inverse, plan.order).reshape(plan.shape + (self.irreps_out.dim,))
