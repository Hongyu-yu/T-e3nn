"""Non-magnetic O(3) and decoupled O(3) x O(3) benchmark problems."""

from ._spingnn_problems import interaction_tp_spec


def conv_o3(num_features, lmax):
    """NequIP-style weighted UVU paths with one intermediate output block per path."""
    from . import import_te3nn

    o3 = import_te3nn("o3")

    edge = o3.Irreps.spherical_harmonics(lmax)
    features = o3.Irreps([(num_features, ir) for _, ir in edge])
    return interaction_tp_spec(features, edge, features)


def tp_o3(num_features, lmax, mode, mul2=1):
    """Weighted single-step UVU or UVW with SH parity and the specified second-input multiplicity."""
    from . import import_te3nn

    o3 = import_te3nn("o3")

    # All-even irreps retain the odd-sum triangle couplings that SH parity excludes.
    harmonics = o3.Irreps.spherical_harmonics(lmax, p=1 if mode == "uvu-even" else -1)
    features = o3.Irreps([(num_features, ir) for _, ir in harmonics])
    second = o3.Irreps([(mul2, ir) for _, ir in harmonics])
    if mode in ("uvu", "uvu-even"):
        return interaction_tp_spec(features, second, features)
    if mode != "uvw":
        raise ValueError("expected a weighted uvu or uvw tensor product, got {!r}".format(mode))
    instructions = [
        (i, j, k, "uvw", True)
        for i, (_, ir1) in enumerate(features)
        for j, (_, ir2) in enumerate(second)
        for k, (_, ir3) in enumerate(features)
        if ir3 in ir1 * ir2
    ]
    return features, second, features, instructions


def conv_nosoc(num_features, lmax, lam_max, truncate=False):
    """Decoupled convolution with lattice and spin SH product irreps."""
    from . import import_te3nn

    o3 = import_te3nn("o3")

    edge = o3.DIrreps.spherical_harmonics_products(lmax, lam_max)
    if truncate:
        edge = o3.DIrreps([(mul, ir) for mul, ir in edge if ir.l + ir.lam <= 3])
    features = o3.DIrreps([(num_features, ir) for _, ir in edge])
    return interaction_tp_spec(features, edge, features)
