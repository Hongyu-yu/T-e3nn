"""SpinGNN NequIP-SOC convolution problems and fixed-seed benchmark graphs (benchmark-only copy).

The irreps builder is a copy of ``tests/kernels/_problems.py`` (itself mirroring
``docs/plans/v2-prototypes/build_tp.py`` and spin_nequip's SimpleIrrepsConfig /
SphericalHarmonicEdgeAttrs_spin_soc / ConvNetLayer / InteractionBlock). The benchmark never imports
``tests``: keep this copy in sync by hand when the builder changes.

`benchmark_graph` generates the measurement graphs deterministically from fixed seeds: jittered simple-cubic
lattices in periodic orthorhombic boxes (one per frame), connected by a radius graph whose cutoff is chosen so that
exactly ``edges_per_frame / 2`` nearest pairs are kept (both directions are edges). Edges are sorted by
``(dst, src)``, the order of LAMMPS / ase neighbour lists, which LunaEquivariance requires (dst sorted) and
OpenEquivariance's deterministic mode requires (row-major). Only exact IEEE arithmetic (``+ - * /``, rounding and
comparisons, no transcendental functions) and Python's documented-stable ``random.Random.random`` stream enter
the graph, so it is reproducible across machines; its sha256 is recorded in every report.

Torch and e3nn are imported lazily, inside the functions, after the benchmark activated its frozen source tree.
"""

import hashlib
import math
import random

__all__ = [
    "GRAPHS",
    "LATTICE_JITTER",
    "tp_path_exists",
    "edge_attr_irreps_soc",
    "hidden_irreps",
    "conv_irreps",
    "interaction_tp_spec",
    "spingnn_soc_tps",
    "spingnn_layer",
    "benchmark_graph",
]

# name -> frames, lattice cells per frame, directed edges per frame, seed. Sizes:
# * smoke: CPU smoke tests only (16 nodes, 48 edges); never a formal measurement;
# * spingnn-3408: the existing gate workload, 128 atoms / 3408 edges / 2 frames (average degree 26.625);
# * omat-768: node/edge counts of LunaEquivariance's default kernel workload (768 atoms, 37304 edges,
#   48.6 neighbours; arXiv:2610.18393 App. A.1). Synthetic stand-in: one lattice frame, not their OMat24 batch;
# * md-10k: one ~10k-atom MD frame at the SpinGNN gate density (average degree 26.625 -> 266250 edges).
GRAPHS = {
    "smoke": {"frames": 2, "cells": (2, 2, 2), "edges_per_frame": 24, "seed": 20261112},
    "spingnn-3408": {"frames": 2, "cells": (4, 4, 4), "edges_per_frame": 1704, "seed": 3408},
    "omat-768": {"frames": 1, "cells": (8, 8, 12), "edges_per_frame": 37304, "seed": 768},
    "md-10k": {"frames": 1, "cells": (20, 20, 25), "edges_per_frame": 266250, "seed": 10000},
}
LATTICE_JITTER = 0.15  # uniform displacement in [-0.15, 0.15) lattice units per coordinate


# --- SpinGNN NequIP-SOC irreps (copy of tests/kernels/_problems.py) ------------------------------------------


def tp_path_exists(irreps_in1, irreps_in2, ir_out) -> bool:
    from . import import_te3nn

    o3 = import_te3nn("o3")

    irreps_in1 = o3.Irreps(irreps_in1).simplify()
    irreps_in2 = o3.Irreps(irreps_in2).simplify()
    ir_out = o3.Irrep(ir_out)
    return any(ir_out in ir1 * ir2 for _, ir1 in irreps_in1 for _, ir2 in irreps_in2)


def edge_attr_irreps_soc(lmax: int, parity: bool = True, time_reversal: bool = True):
    from . import import_te3nn

    o3 = import_te3nn("o3")

    sh = o3.Irreps.spherical_harmonics
    i00, i10, i01, i11 = sh(lmax, 1, 1), sh(lmax, -1, 1), sh(lmax, 1, -1), sh(lmax, -1, -1)
    rij = i10 if parity else i00
    si_sj = i00
    si = i01 if time_reversal else i00
    if time_reversal:
        rij_si = i11 if parity else i01
    else:
        rij_si = i10 if parity else i00
    rij_si_sj_vec = i10 if parity else i00
    rij_si_sj_scalar = o3.Irreps([(1, (0, (1 - 2 * parity), 1))])
    rij_si_dot = o3.Irreps([(1, (0, -1, -1))])
    irreps = rij + si_sj + si + rij_si + rij_si_dot + rij_si_sj_vec + rij_si_sj_scalar
    irreps, _, _, _ = irreps.sort_array()
    irreps = list(irreps)
    tmp = irreps[:2]
    tmp.reverse()
    irreps[:5] = irreps[2:7]
    irreps[5:7] = tmp
    return o3.Irreps(irreps)


def hidden_irreps(num_features: int, lmax: int, parity: bool = True, time_reversal: bool = True):
    from . import import_te3nn

    o3 = import_te3nn("o3")

    return o3.Irreps(
        [
            (num_features, (l, p, t))
            for p in ((1, -1) if parity else (1,))
            for t in ((1, -1) if time_reversal else (1,))
            for l in range(lmax + 1)
        ]
    )


def conv_irreps(prev, edge, hidden):
    """(conv irreps_out, layer irreps_out) following ConvNetLayer with the gate nonlinearity."""
    from . import import_te3nn

    o3 = import_te3nn("o3")

    scalars = o3.Irreps([(mul, ir) for mul, ir in hidden if ir.l == 0 and tp_path_exists(prev, edge, ir)])
    gated = o3.Irreps([(mul, ir) for mul, ir in hidden if ir.l > 0 and tp_path_exists(prev, edge, ir)])
    ir = "0e" if tp_path_exists(prev, edge, "0e") else "0o"
    gates = o3.Irreps([(mul, ir) for mul, _ in gated])
    scal_s, gates_s, gated_s = (o3.Irreps(x).simplify() for x in (scalars, gates, gated))
    irreps_in = (scal_s + gates_s + gated_s).sort().irreps.simplify()
    return irreps_in, scal_s + gated_s


def interaction_tp_spec(feature_in, edge, feature_out):
    from . import import_te3nn

    o3 = import_te3nn("o3")

    irreps_mid, instructions = [], []
    for i, (mul, ir_in) in enumerate(feature_in):
        for j, (_, ir_edge) in enumerate(edge):
            for ir_out in ir_in * ir_edge:
                if ir_out in feature_out:
                    k = len(irreps_mid)
                    irreps_mid.append((mul, ir_out))
                    instructions.append((i, j, k, "uvu", True))
    irreps_type = type(feature_in) if isinstance(feature_in, getattr(o3, "DIrreps", ())) else o3.Irreps
    irreps_mid = irreps_type(irreps_mid)
    irreps_mid, p, _ = irreps_mid.sort()
    instructions = [(a, b, p[c], mode, train) for a, b, c, mode, train in instructions]
    return feature_in, edge, irreps_mid, instructions


def spingnn_soc_tps(num_features: int = 16, lmax: int = 2, num_layers: int = 2):
    """``[(irreps_in1, irreps_in2, irreps_out, instructions)]`` of the SpinGNN NequIP-SOC convolutions, one per layer."""
    from . import import_te3nn

    o3 = import_te3nn("o3")

    edge = edge_attr_irreps_soc(lmax)
    hidden = hidden_irreps(num_features, lmax)
    prev = o3.Irreps([(num_features, (0, 1))])
    specs = []
    for _ in range(num_layers):
        conv_out, layer_out = conv_irreps(prev, edge, hidden)
        specs.append(interaction_tp_spec(prev, edge, conv_out))
        prev = layer_out
    return specs


def spingnn_layer(layer: int, num_features: int, lmax: int):
    """``(irreps_in1, irreps_in2, irreps_out, instructions)`` of SpinGNN convolution ``layer`` (0 or 1)."""
    if layer not in (0, 1):
        raise ValueError("SpinGNN NequIP-SOC benchmarks cover layers 0 and 1, got {!r}".format(layer))
    return spingnn_soc_tps(num_features=num_features, lmax=lmax, num_layers=layer + 1)[layer]


# --- fixed-seed benchmark graphs -----------------------------------------------------------------------------


def _lattice_positions(cells, seed, jitter):
    """Jittered simple-cubic lattice (unit spacing) in a periodic box of ``cells`` lattice units."""
    import torch

    generator = random.Random(seed)
    nx, ny, nz = cells
    positions = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                positions.append(
                    (
                        ix + jitter * (2.0 * generator.random() - 1.0),
                        iy + jitter * (2.0 * generator.random() - 1.0),
                        iz + jitter * (2.0 * generator.random() - 1.0),
                    )
                )
    return torch.tensor(positions, dtype=torch.float64)


def _pair_candidates(positions, box, threshold2, block=256):
    """All pairs ``i < j`` with minimum-image squared distance below ``threshold2``, in ``(i, j)`` order."""
    import torch

    n = positions.shape[0]
    rows, cols, distances = [], [], []
    for start in range(0, n - 1, block):
        stop = min(n - 1, start + block)
        first = start + 1  # columns j > i only
        delta = positions[first:].unsqueeze(0) - positions[start:stop].unsqueeze(1)  # [b, n - first, 3]
        delta = delta - box * torch.round(delta / box)
        dx, dy, dz = delta.unbind(-1)
        d2 = dx * dx + dy * dy + dz * dz  # explicit elementwise sum: exact and order independent of SIMD width
        upper = torch.arange(first, n).unsqueeze(0) > torch.arange(start, stop).unsqueeze(1)
        keep = (d2 < threshold2) & upper
        index = keep.nonzero()  # row-major, so candidates come out in (i, j) order
        rows.append(index[:, 0] + start)
        cols.append(index[:, 1] + first)
        distances.append(d2[keep])
    return torch.cat(rows), torch.cat(cols), torch.cat(distances)


def _nearest_pairs(positions, box, count):
    """The ``count`` shortest minimum-image pairs (ties keep ``(i, j)`` order) and their largest distance."""
    import torch

    n = positions.shape[0]
    if count > n * (n - 1) // 2:
        raise ValueError("cannot select {} pairs among {} nodes".format(count, n))
    volume = float(box[0] * box[1] * box[2])
    radius = (3.0 * (2.0 * count / n) * volume / (4.0 * math.pi * n)) ** (1.0 / 3.0)
    longest = 0.5 * math.sqrt(float((box * box).sum()))  # largest possible minimum-image distance
    factor = 1.2
    while True:
        threshold = min(radius * factor, longest * 1.001)
        i, j, d2 = _pair_candidates(positions, box, threshold * threshold)
        if i.shape[0] >= count:
            break
        if threshold >= longest:  # pragma: no cover - every pair is a candidate at this threshold
            raise RuntimeError("pair selection failed")
        factor *= 1.25
    order = torch.sort(d2, stable=True).indices[:count]
    return i[order], j[order], math.sqrt(float(d2[order].max())) if count else 0.0


def benchmark_graph(name: str):
    """Edge list and statistics of the fixed-seed graph ``name`` (CPU int64 tensors).

    Returns a dict with ``src``, ``dst`` (``[E]`` int64, sorted by ``(dst, src)``), ``num_nodes`` and ``stats``, a
    JSON-ready description: generator parameters, node/edge counts, average degree (``E / N``), in-degree
    range, isolated nodes, per-frame cutoff radii and the sha256 of the little-endian int64 bytes of src then dst.
    """
    import torch

    try:
        spec = GRAPHS[name]
    except KeyError:
        raise ValueError("unknown benchmark graph {!r}; known: {}".format(name, sorted(GRAPHS))) from None
    frames, cells, edges_per_frame, seed = spec["frames"], tuple(spec["cells"]), spec["edges_per_frame"], spec["seed"]
    if edges_per_frame % 2:
        raise ValueError("edges_per_frame must be even (symmetric neighbour lists)")
    box = torch.tensor(cells, dtype=torch.float64)
    atoms = cells[0] * cells[1] * cells[2]
    sources, targets, cutoffs = [], [], []
    for frame in range(frames):
        positions = _lattice_positions(cells, seed + frame, LATTICE_JITTER)
        i, j, cutoff = _nearest_pairs(positions, box, edges_per_frame // 2)
        offset = frame * atoms
        sources += [i + offset, j + offset]
        targets += [j + offset, i + offset]
        cutoffs.append(cutoff)
    src, dst = torch.cat(sources), torch.cat(targets)
    num_nodes = frames * atoms
    order = torch.sort(dst * num_nodes + src, stable=True).indices
    src, dst = src[order].contiguous(), dst[order].contiguous()
    in_degree = torch.bincount(dst, minlength=num_nodes)
    out_degree = torch.bincount(src, minlength=num_nodes)
    digest = hashlib.sha256()
    for index in (src, dst):
        digest.update(index.numpy().astype("<i8").tobytes())
    num_edges = int(src.shape[0])
    stats = {
        "name": name,
        "generator": "jittered-simple-cubic-radius-graph/1",
        "frames": frames,
        "cells_per_frame": list(cells),
        "jitter": LATTICE_JITTER,
        "seed": seed,
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "average_degree": num_edges / num_nodes,
        "min_in_degree": int(in_degree.min()),
        "max_in_degree": int(in_degree.max()),
        "isolated_nodes": int(((in_degree == 0) & (out_degree == 0)).sum()),
        "cutoff_radii": cutoffs,
        "sorted_by": "dst,src",
        "sha256": digest.hexdigest(),
    }
    return {"src": src, "dst": dst, "num_nodes": num_nodes, "stats": stats}
