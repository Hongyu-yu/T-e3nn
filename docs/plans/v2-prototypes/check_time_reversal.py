"""Does erasing the time-reversal label t inside a kernel break time-reversal equivariance?

Positive checks: kernels that drop (p, t) internally (folded, S-form) are tested with T-e3nn's own
``equivariance_error(..., do_parity=True, do_time_reversal=True)`` against the TRUE (l, p, t) labels.

Negative controls: the three ways erasure *does* break the symmetry --
  1. a T-forbidden path (T-e3nn's front end must reject it),
  2. paths re-generated from erased labels (what a library with its own path generator would do),
  3. a Linear (channel mixing) built on erased labels.
"""
import torch

torch.set_default_dtype(torch.float64)
from e3nn import o3  # noqa: E402
from e3nn.util.test import equivariance_error  # noqa: E402

from build_tp import spingnn_soc_tps  # noqa: E402
from folded import FoldedUVU  # noqa: E402
from sform import Lowered, make_conv  # noqa: E402


def erase_t(irreps):
    """Same blocks, same order, t forced to +1 (what a parity-only library would see)."""
    return o3.Irreps([(mul, (ir.l, ir.p, 1)) for mul, ir in irreps])


def report(name, fn, args, irreps_in, irreps_out):
    errs = equivariance_error(fn, args, irreps_in=irreps_in, irreps_out=irreps_out, do_parity=True, do_time_reversal=True)
    cells = []
    for (parity_k, _, tr_k, _), err in sorted(errs.items()):
        label = {(0, 0): "rotation", (1, 0): "rot+inversion", (0, 1): "rot+T", (1, 1): "rot+inversion+T"}[(parity_k, tr_k)]
        cells.append(f"{label}={float(err.max()):.1e}")
    print(f"  {name:44s} " + "  ".join(cells))


def main():
    torch.manual_seed(0)
    f_in, edge, mid, ins = spingnn_soc_tps(num_features=2)[1]
    tp = o3.TensorProduct(f_in, edge, mid, ins, shared_weights=False, internal_weights=False)
    w_irreps = o3.Irreps(f"{tp.weight_numel}x0ee")
    B, N, E = 8, 5, 13
    x1, x2, w = torch.randn(B, f_in.dim), torch.randn(B, edge.dim), torch.randn(B, tp.weight_numel)

    print(f"SpinGNN SOC layer 1 (nf=2): {len(ins)} paths; max equivariance error against the TRUE (l,p,t) labels")
    print("positive checks (kernels that never look at t):")
    report("reference TensorProduct", tp, [x1, x2, w], [f_in, edge, w_irreps], [mid])
    report("folded kernel ((p,t) dropped)", FoldedUVU(tp, dtype=torch.float64), [x1, x2, w], [f_in, edge, w_irreps], [mid])
    src, dst = torch.randint(0, N, (E,)), torch.randint(0, N, (E,))
    conv = make_conv(Lowered(tp, torch.float64), src, dst, N, chunk=4)
    x, y, we = torch.randn(N, f_in.dim), torch.randn(E, edge.dim), torch.randn(E, tp.weight_numel)
    report("S-form fused convolution ((p,t) dropped)", conv, [x, y, we], [f_in, edge, w_irreps], [mid])

    print("negative controls (where erasure really breaks time reversal):")
    try:
        o3.TensorProduct("1x1eo", "1x0ee", "1x1ee", [(0, 0, 0, "uvw", True)])
        print("  1. T-forbidden path 1eo x 0ee -> 1ee: ACCEPTED (front end failed to protect)")
    except (AssertionError, ValueError) as e:
        print(f"  1. T-forbidden path 1eo x 0ee -> 1ee: rejected by the T-e3nn front end ({type(e).__name__})")

    e_in1, e_in2, e_mid = erase_t(f_in), erase_t(edge), erase_t(mid)
    auto = [
        (i, j, k, "uvu", True)
        for i, (m1, ir1) in enumerate(e_in1)
        for j, (_, ir2) in enumerate(e_in2)
        for k, (m3, ir3) in enumerate(e_mid)
        if m1 == m3 and ir3 in ir1 * ir2
    ]
    tp_auto = o3.TensorProduct(e_in1, e_in2, e_mid, auto, shared_weights=False, internal_weights=False)
    w_auto = torch.randn(B, tp_auto.weight_numel)
    print(f"  2. paths regenerated from erased labels: {len(auto)} instead of {len(ins)}")
    report(
        "     -> tested with the true labels",
        tp_auto,
        [x1, x2, w_auto],
        [f_in, edge, o3.Irreps(f"{tp_auto.weight_numel}x0ee")],
        [mid],
    )

    true_in, true_out = o3.Irreps("1x0ee+1x0eo"), o3.Irreps("1x0ee")
    lin_true = o3.Linear(true_in, true_out)
    lin_erased = o3.Linear(erase_t(true_in).simplify(), erase_t(true_out))  # 2x0ee -> 1x0ee: mixes T-even and T-odd
    xs = torch.randn(B, 2)
    print("  3. Linear on 1x0ee+1x0eo -> 1x0ee:")
    report("     true labels (mixing forbidden)", lin_true, [xs], [true_in], [true_out])
    report("     erased + simplified (mixing allowed)", lin_erased, [xs], [true_in], [true_out])


if __name__ == "__main__":
    main()
