"""OpenEquivariance 0.7.0 convolution adapter (benchmark-only).

The library calls are those of the runtime backend ``backend="oeq"``: `e3nn.kernels.backends.external.oeq.Conv`
(``TPProblem`` with ``c * c`` path weights under ``"none"`` normalization and their check, the deterministic algorithm
with edges sorted by ``(destination, source)`` and ``sender_perm`` as ``CoordGraph.transpose_perm``, weights
reordered from e3nn's layout only when ``reorder_weights_from_e3nn`` is not the identity). Its docstring lists the API
facts read from the ``v0.7.0`` tag and what is not verified without a GPU (numerical agreement and the third-order
autograd chain, which the float64 probe of `create` checks on the GPU before any measurement).

This module pins the version the benchmark measures and gives the benchmark's installation advice; errors of the
library layer are translated into `AdapterUnavailable` / `AdapterMismatch`.
"""

from . import LIBRARY_NORMALIZATION, AdapterMismatch, AdapterUnavailable, check_path_weights, distribution_version, external
from . import library_instructions, translate_errors

NAME = "oeq"
DISTRIBUTION = "openequivariance"
MODULE = "openequivariance"
SUPPORTED_VERSIONS = ("0.7.0",)
DETERMINISTIC = True  # T-e3nn's kernels are deterministic, and the protocol enables deterministic algorithms


def import_library():
    """Import openequivariance 0.7.0 or raise `AdapterUnavailable` with installation advice."""
    version = distribution_version(DISTRIBUTION)
    if version is None:
        raise AdapterUnavailable(
            "openequivariance is not installed. On the login node run benchmarks/cluster/setup_env.sh, which builds "
            "openequivariance==0.7.0 and installs it with --no-deps into the benchmark overlay environment."
        )
    if version not in SUPPORTED_VERSIONS:
        raise AdapterUnavailable(
            "openequivariance {} is installed; this adapter was verified against {} only".format(version, SUPPORTED_VERSIONS)
        )
    with translate_errors():
        return external(NAME).import_library(strict=True)


def describe(library):
    return external(NAME).describe(library)


def Conv(library, erased, dtype, device, deterministic=DETERMINISTIC):
    """`e3nn.kernels.backends.external.oeq.Conv` for the erased problem in ``dtype`` (``bind``, ``describe``,
    ``path_weight_error``, ``weight_numel``)."""
    with translate_errors():
        return external(NAME).Conv(library, erased, dtype, device, deterministic=deterministic)


def tensor_product(library, erased, dtype, device, shared_weights):
    """OEq's standalone TensorProduct has a single algorithm and uses schedule-ordered weights."""
    import numpy
    import torch

    np_dtype = numpy.float64 if dtype == torch.float64 else numpy.float32
    problem = library.TPProblem(
        erased.irreps_in1,
        erased.irreps_in2,
        erased.irreps_out,
        library_instructions(erased),
        internal_weights=False,
        shared_weights=shared_weights,
        irrep_dtype=np_dtype,
        weight_dtype=np_dtype,
        **LIBRARY_NORMALIZATION,
    )
    path_error = check_path_weights(NAME, erased, [ins.path_weight for ins in problem.instructions])
    tp = library.TensorProduct(problem, torch_op=True)
    weight_numel = int(tp.weight_numel)
    indices = torch.arange(weight_numel, device="cpu")
    if not shared_weights:
        indices = indices.unsqueeze(0)
    # The schedule is fixed at construction. A differentiable gather applies its permutation to each measured weight.
    reorder = tp.reorder_weights_from_e3nn(indices, not shared_weights).flatten()
    indices = indices.flatten()
    if not torch.equal(reorder.sort().values, indices):
        raise AdapterMismatch("oeq: weight reordering is not a permutation of the e3nn weight elements")
    permutation = None if torch.equal(reorder, indices) else reorder.to(device)

    def apply(x, y, weight):
        if permutation is not None:
            weight = weight.index_select(-1, permutation)
        return tp(x.contiguous(), y.contiguous(), weight.contiguous())

    return (
        apply,
        weight_numel,
        path_error,
        {
            "class": type(tp).__name__,
            "weight_layout": "e3nn" if permutation is None else "reordered",
        },
    )
