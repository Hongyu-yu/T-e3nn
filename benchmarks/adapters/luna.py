"""LunaEquivariance 0.2.0 ``uvu`` convolution adapter (benchmark-only).

The library calls are those of the runtime backend ``backend="luna"``: `e3nn.kernels.backends.external.luna.Conv`
(constructor arguments, ``c * c`` path weights under ``"none"`` normalization and their check, edges sorted by
destination with the edge data permuted inside the differentiable call, weights in e3nn's ``[mul1, mul2]`` layout
without copies). Its docstring lists the API facts read from the published ``lunaequivariance-0.2.0`` wheel and what
is not verified without a GPU (the second- and third-order derivatives, which the float64 probe of `create` checks on
the GPU before any measurement).

This module pins the version the benchmark measures and gives the benchmark's installation advice; errors of the
library layer are translated into `AdapterUnavailable` / `AdapterMismatch`.
"""

from . import LIBRARY_NORMALIZATION, AdapterUnavailable, check_path_weights, distribution_version, external
from . import library_instructions, translate_errors

NAME = "luna"
DISTRIBUTION = "LunaEquivariance"
MODULE = "LunaEquivariance"
SUPPORTED_VERSIONS = ("0.2.0",)


def import_library():
    """Import LunaEquivariance 0.2.0 or raise `AdapterUnavailable` with installation advice."""
    version = distribution_version(DISTRIBUTION)
    if version is None:
        raise AdapterUnavailable(
            "LunaEquivariance is not installed. On the login node run benchmarks/cluster/setup_env.sh, which installs "
            "LunaEquivariance==0.2.0 with --no-deps into the benchmark overlay environment."
        )
    if version not in SUPPORTED_VERSIONS:
        raise AdapterUnavailable(
            "LunaEquivariance {} is installed; this adapter was verified against {} only".format(version, SUPPORTED_VERSIONS)
        )
    with translate_errors():
        return external(NAME).import_library(strict=True)


def describe(library):
    return external(NAME).describe(library)


def Conv(library, erased, dtype, device):
    """`e3nn.kernels.backends.external.luna.Conv` for the erased problem in ``dtype`` (``bind``, ``describe``,
    ``path_weight_error``, ``weight_numel``)."""
    with translate_errors():
        return external(NAME).Conv(library, erased, dtype, device)


def tensor_product(library, erased, dtype, device, shared_weights):
    """Luna's standalone CUDA TensorProduct accepts e3nn layouts in both UVU and UVW."""
    tp = library.TensorProduct(
        erased.irreps_in1,
        erased.irreps_in2,
        erased.irreps_out,
        library_instructions(erased),
        internal_weights=False,
        shared_weights=shared_weights,
        dtype=dtype,
        **LIBRARY_NORMALIZATION,
    ).to(device)
    path_error = check_path_weights(NAME, erased, [ins.path_weight for ins in tp.instructions])

    def apply(x, y, weight):
        return tp(x.contiguous(), y.contiguous(), weight.contiguous())

    return apply, int(tp.weight_numel), path_error, {"class": type(tp).__name__, "weight_layout": "e3nn"}
