import pytest
import torch

from te3nn import o3


def test_wigner_3j_symmetry():
    assert torch.allclose(o3.wigner_3j(1, 2, 3), o3.wigner_3j(1, 3, 2).transpose(1, 2))
    assert torch.allclose(o3.wigner_3j(1, 2, 3), o3.wigner_3j(2, 1, 3).transpose(0, 1))
    assert torch.allclose(o3.wigner_3j(1, 2, 3), o3.wigner_3j(3, 2, 1).transpose(0, 2))
    assert torch.allclose(o3.wigner_3j(1, 2, 3), o3.wigner_3j(3, 1, 2).transpose(0, 1).transpose(1, 2))
    assert torch.allclose(o3.wigner_3j(1, 2, 3), o3.wigner_3j(2, 3, 1).transpose(0, 2).transpose(1, 2))


@pytest.mark.parametrize("l1,l2,l3", [(1, 2, 3), (2, 3, 4), (3, 4, 5), (1, 1, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (2, 2, 2)])
def test_wigner_3j(l1, l2, l3, float_tolerance):
    abc = o3.rand_angles(10)

    C = o3.wigner_3j(l1, l2, l3)
    D1 = o3.Irrep(l1, 1).D_from_angles(*abc)
    D2 = o3.Irrep(l2, 1).D_from_angles(*abc)
    D3 = o3.Irrep(l3, 1).D_from_angles(*abc)

    C2 = torch.einsum("ijk,zil,zjm,zkn->zlmn", C, D1, D2, D3)
    assert (C - C2).abs().max() < float_tolerance


def test_cartesian(float_tolerance):
    abc = o3.rand_angles(10)
    R = o3.angles_to_matrix(*abc)
    D = o3.wigner_D(1, *abc)
    assert (R - D).abs().max() < float_tolerance


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))]
)
def test_fp64_rotation_with_float32_default(device):
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        angles = torch.tensor([0.37, 1.12, 2.43], device=device, dtype=torch.float64)
        rotation = o3.angles_to_matrix(*angles)
        torch.testing.assert_close(o3.Irreps("1o").D_from_matrix(rotation), rotation, atol=1e-12, rtol=1e-12)

        # A higher degree exercises nontrivial ladder roots as well as the real-to-complex basis.
        actual = o3.Irreps("3o").D_from_matrix(rotation)
        torch.set_default_dtype(torch.float64)
        expected = o3.wigner_D(3, *angles.cpu())
        torch.testing.assert_close(actual, expected.to(device), atol=1e-12, rtol=1e-12)
    finally:
        torch.set_default_dtype(previous)


def commutator(A, B):
    return A @ B - B @ A


@pytest.mark.parametrize("j", [0, 1 / 2, 1, 3 / 2, 2, 5 / 2])
def test_su2_algebra(j, float_tolerance):
    X = o3.su2_generators(j)
    assert torch.allclose(commutator(X[0], X[1]), X[2], atol=float_tolerance)
    assert torch.allclose(commutator(X[1], X[2]), X[0], atol=float_tolerance)
