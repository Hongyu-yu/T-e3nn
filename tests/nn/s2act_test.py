import itertools

import pytest
import torch
from te3nn import io
from te3nn.nn import S2Activation
from te3nn.util.test import assert_equivariant


@pytest.mark.parametrize(
    "act, normalization, p_val, p_arg, t_val, t_arg",
    itertools.product([torch.tanh, lambda x: x**2], ["norm", "component"], [-1, 1], [-1, 1], [-1, 1], [-1, 1]),
)
def test_equivariance(float_tolerance, act, normalization, p_val, p_arg, t_val, t_arg):
    irreps = io.SphericalTensor(3, p_val, p_arg, t_val, t_arg)

    m = S2Activation(irreps, act, 120, normalization=normalization, lmax_out=6, random_rot=True)

    assert_equivariant(m, ntrials=10, tolerance=torch.sqrt(float_tolerance))
