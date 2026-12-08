from ._rotation import (
    rand_matrix,
    identity_angles,
    rand_angles,
    compose_angles,
    inverse_angles,
    identity_quaternion,
    rand_quaternion,
    compose_quaternion,
    inverse_quaternion,
    rand_axis_angle,
    compose_axis_angle,
    matrix_x,
    matrix_y,
    matrix_z,
    angles_to_matrix,
    matrix_to_angles,
    angles_to_quaternion,
    matrix_to_quaternion,
    axis_angle_to_quaternion,
    quaternion_to_axis_angle,
    matrix_to_axis_angle,
    angles_to_axis_angle,
    axis_angle_to_matrix,
    quaternion_to_matrix,
    quaternion_to_angles,
    axis_angle_to_angles,
    angles_to_xyz,
    xyz_to_angles,
)
from ._wigner import wigner_D, wigner_3j, change_basis_real_to_complex, su2_generators, so3_generators
from ._irreps import Irrep, Irreps
from ._tensor_product import (
    Instruction,
    TensorProduct,
    FullyConnectedTensorProduct,
    ElementwiseTensorProduct,
    FullTensorProduct,
    TensorSquare,
)
from ._spherical_harmonics import SphericalHarmonics, spherical_harmonics, spherical_harmonics_batched
from ._angular_spherical_harmonics import (
    SphericalHarmonicsAlphaBeta,
    spherical_harmonics_alpha_beta,
    spherical_harmonics_alpha,
    Legendre,
)
from ._reduce import ReducedTensorProducts
from ._s2grid import (
    s2_grid,
    spherical_harmonics_s2_grid,
    rfft,
    irfft,
    ToS2Grid,
    FromS2Grid,
)
from ._so3grid import SO3Grid
from ._linear import Linear
from ._indexed_linear import IndexedLinear
from ._norm import Norm
from ._decoupled import (
    DIrrep,
    DIrreps,
    decoupled_clebsch_gordan,
    DecoupledTensorProduct,
    FullyConnectedDecoupledTensorProduct,
    DecoupledLinear,
    Couple,
)
from ._bipolar import BipolarSphericalHarmonics, bipolar_spherical_harmonics


_KERNEL_EXPORTS = {
    "TensorProductConv": "te3nn.o3._tensor_product._conv",
    "TensorProductConvLinear": "te3nn.kernels.backends.triton.fused_linear",
    "fused_conv_linear": "te3nn.kernels.backends.triton.fused_linear",
    "TensorProductConvRadial": "te3nn.kernels.backends.triton.fused_radial",
    "StreamingConvolution": "te3nn.kernels.streaming",
}


def __getattr__(name):
    # `TensorProductConv` lives on the kernel layer (`te3nn.kernels`), whose custom operators take ~0.1 s to register:
    # import it on first access so that `import te3nn` does not pay for it (PEP 562).
    if name in _KERNEL_EXPORTS:
        from importlib import import_module

        value = getattr(import_module(_KERNEL_EXPORTS[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_KERNEL_EXPORTS))


__all__ = [
    "rand_matrix",
    "identity_angles",
    "rand_angles",
    "compose_angles",
    "inverse_angles",
    "identity_quaternion",
    "rand_quaternion",
    "compose_quaternion",
    "inverse_quaternion",
    "rand_axis_angle",
    "compose_axis_angle",
    "matrix_x",
    "matrix_y",
    "matrix_z",
    "angles_to_matrix",
    "matrix_to_angles",
    "angles_to_quaternion",
    "matrix_to_quaternion",
    "axis_angle_to_quaternion",
    "quaternion_to_axis_angle",
    "matrix_to_axis_angle",
    "angles_to_axis_angle",
    "axis_angle_to_matrix",
    "quaternion_to_matrix",
    "quaternion_to_angles",
    "axis_angle_to_angles",
    "angles_to_xyz",
    "xyz_to_angles",
    "wigner_D",
    "wigner_3j",
    "change_basis_real_to_complex",
    "su2_generators",
    "so3_generators",
    "Irrep",
    "Irreps",
    "irrep",
    "Instruction",
    "TensorProduct",
    "FullyConnectedTensorProduct",
    "ElementwiseTensorProduct",
    "FullTensorProduct",
    "TensorSquare",
    "SphericalHarmonics",
    "spherical_harmonics",
    "spherical_harmonics_batched",
    "SphericalHarmonicsAlphaBeta",
    "spherical_harmonics_alpha_beta",
    "spherical_harmonics_alpha",
    "Legendre",
    "ReducedTensorProducts",
    "s2_grid",
    "spherical_harmonics_s2_grid",
    "rfft",
    "irfft",
    "ToS2Grid",
    "FromS2Grid",
    "SO3Grid",
    "Linear",
    "IndexedLinear",
    "Norm",
    "TensorProductConv",
    "TensorProductConvLinear",
    "fused_conv_linear",
    "TensorProductConvRadial",
    "StreamingConvolution",
    "DIrrep",
    "DIrreps",
    "decoupled_clebsch_gordan",
    "DecoupledTensorProduct",
    "FullyConnectedDecoupledTensorProduct",
    "DecoupledLinear",
    "Couple",
    "BipolarSphericalHarmonics",
    "bipolar_spherical_harmonics",
]
