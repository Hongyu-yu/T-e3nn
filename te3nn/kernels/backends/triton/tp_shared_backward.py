"""Joint feature adjoints for native, one-dimensional shared UVW weights."""

from functools import lru_cache

from .tp_shared import _cdiv, _dot, _lines, _literal, _load, _pow2, _source


_ARGS = "G, X, Y, W, DX, DY, N, G0, G1, X0, X1, Y0, Y1, WS"


def _feature_adjoints_source(name, p, dims):
    """One CTA owns complete input-channel rows, so both adjoints have a unique writer."""
    x, y, g = p.in1, p.in2, p.out
    angular = _pow2(g.dim)
    lines = _lines(name, _ARGS + ", BT: tl.constexpr, U: tl.constexpr, K: tl.constexpr")
    # Fold (sample, output component) into a single GEMM row axis. Each loaded
    # W tile is consumed once for the whole group of samples and components.
    lines += [
        f"row = tl.arange(0, BT * {angular})",
        f"sample = tl.program_id(0) * BT + row // {angular}",
        f"angle = row % {angular}",
        "b = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)",
        "u = tl.arange(0, U)",
        f"dz = tl.full((BT * {angular}, U), 0, G.dtype.element_ty)",
        f"for tile in range(tl.cdiv({g.mul}, K)):",
        "    k = tile * K + tl.arange(0, K)",
        f"    gm = (sample[:, None] < N) & (angle[:, None] < {g.dim}) & (k[None, :] < {g.mul})",
        f"    addr = ({g.offset} + k[None, :] * {g.dim} + angle[:, None]) * G1",
        "    gv = tl.load(G + sample[:, None].to(tl.int64) * G0 + addr, gm, 0.)",
        f"    wm = (u[None, :] < {x.mul}) & (k[:, None] < {g.mul})",
        f"    wt = tl.load(W + ({p.weight_offset} + u[None, :] * {g.mul} + k[:, None]) * WS, wm, 0.)",
        f"    dz = {_dot('gv', 'wt', 'dz')}",
        f"valid = (b[:, None] < N) & (u[None, :] < {x.mul})",
    ]
    body = p.cg_nonzeros
    for k in sorted({k for _, _, k, _ in body}):
        index = f"tl.broadcast_to((tl.arange(0, BT) * {angular} + {k})[:, None], (BT, U))"
        lines.append(f"z{k} = tl.gather(dz, {index}, 0)")
    for j in sorted({j for _, j, _, _ in body}):
        lines.append(f"y{j} = {_load('Y', y.offset + j, 'b', '0', 0, 'b < N')}[:, None]")
    scale = _literal(p.path_weight, "G")
    # Accumulate overlapping paths in instruction order on the caller's stream.
    # For dy, contract channels before performing the small sparse angular sum.
    for i in sorted({i for i, _, _, _ in body}):
        lines.append(f"x{i} = {_load('X', x.offset + i, 'b[:, None]', 'u[None, :]', x.dim, 'valid')}")
        terms = [f"z{k} * y{j} * {_literal(c, 'G')}" for ii, j, k, c in body if ii == i]
        lines += [
            f"dest = DX + b[:, None] * {dims[0]} + {x.offset + i} + u[None, :] * {x.dim}",
            f"tl.store(dest, tl.load(dest, valid, 0.) + ({' + '.join(terms)}) * {scale}, valid)",
        ]
    for i, k in sorted({(i, k) for i, _, k, _ in body}):
        lines.append(f"r{i}_{k} = tl.sum(x{i} * z{k}, 1)")
    for j in sorted({j for _, j, _, _ in body}):
        terms = [f"r{i}_{k} * {_literal(c, 'G')}" for i, jj, k, c in body if jj == j]
        lines += [
            f"dest = DY + b * {dims[1]} + {y.offset + j}",
            f"tl.store(dest, tl.load(dest, b < N, 0.) + ({' + '.join(terms)}) * {scale}, b < N)",
        ]
    return _source(lines)


@lru_cache(maxsize=32)
def _stages(plan):
    # dy needs every U channel in the same CTA. Above this tile budget the
    # individual B/C schedules stream channels instead of padding all of U.
    stages = []
    next_x, next_y = {}, {}
    for path in plan.ir.paths:
        if max(32, _pow2(path.out.dim)) * max(16, _pow2(path.in1.mul)) > 4096:
            return None
        # Paths in one launch own disjoint dx AND dy blocks. A later use of
        # either block stays on a later launch, in the original addition order.
        stage = max(next_x.get(path.in1, 0), next_y.get(path.in2, 0))
        if stage == len(stages):
            stages.append([])
        stages[stage].append(path)
        next_x[path.in1] = next_y[path.in2] = stage + 1
    return tuple(tuple(stage) for stage in stages)


def _stage_source(name, paths, dims):
    helpers = [_feature_adjoints_source(f"{name}_p{i}", path, dims) for i, path in enumerate(paths)]
    lines = _lines(name, _ARGS)
    for i, path in enumerate(paths):
        batch = max(1, 32 // _pow2(path.out.dim))
        channels = max(16, _pow2(path.in1.mul))
        lines += [
            f"if tl.program_id(1) == {i}:",
            f"    {name}_p{i}({_ARGS}, {batch}, {channels}, 16)",
        ]
    return "\n".join(helpers + [_source(lines)])


def feature_gradients(plan, g, x, y, w):
    """Form G @ W.T once per path and consume it on-chip for both dx and dy."""
    n = g.shape[0]
    stages = _stages(plan)
    if stages is None:
        return plan.run(1, g, y, w), plan.run(2, g, x, w)
    dx, dy = x.new_zeros(x.shape), y.new_zeros(y.shape)
    if n:
        args = (g, x, y, w, dx, dy, n, *g.stride(), *x.stride(), *y.stride(), w.stride(0))
        for i, paths in enumerate(stages):
            kernel = plan._kernel(plan.paths[0], f"dxdy_{i}", lambda name: _stage_source(name, paths, plan.ir.dims))
            batch = min(max(1, 32 // _pow2(path.out.dim)) for path in paths)
            kernel[(_cdiv(n, batch), len(paths))](*args, num_warps=4)
    return dx, dy
