"""Generate source-stationary third-adjoint kernels."""

import hashlib
from collections import Counter, defaultdict
from typing import NamedTuple

import torch

from . import codegen, static_bcd


class Source(NamedTuple):
    key: str
    name: str
    text: str
    part_count: int
    cost: int
    role: str
    bu: int = 32
    output_groups: tuple = ()
    x_part: int = 0
    y_planes: int = 0
    x_ranges: tuple = ()


eligible = static_bcd.eligible


def tiles(plan, dtype):
    return 32, 1


_ARGS = "g, sg, x, rx, sx, y, ry, sy, w, rw, sw, dx, drx, dy, dry, dw, drw, dst, perm, rowptr, E"
_META = (
    "BU, HAVE_RX, HAVE_RY, HAVE_RW, HAVE_SG, HAVE_SX, HAVE_SY, HAVE_SW, "
    "COMPUTE_DX, COMPUTE_DRX, COMPUTE_DY, COMPUTE_DRY, COMPUTE_DW, COMPUTE_DRW, "
    "G_STRIDE, X_STRIDE, Y_STRIDE, W_STRIDE, ROLE_X"
)


def _source_name(plan, index, role):
    return f"sform_bcd3_{plan.key[:16]}_{role}_{index}"


def _emit_path(emit, level, path, body, role, shared_gathered, loaded_g):
    """Emit one path's shared gradient contractions and requested output roles."""
    shared = path.gathered in shared_gathered
    prefix = f"g{path.gathered}_" if shared else "g"
    sprefix = "s" + prefix
    for k in sorted({k for _, _, k, _ in body.nonzeros}):
        name = f"{prefix}{k}"
        if name in loaded_g:
            continue
        static_bcd._gradient(emit, level, path, k, name, mask="mask & HAVE_G")
        emit(level, "if HAVE_SG:")
        emit(
            level + 1,
            f"{sprefix}{k} = tl.load(sgrow + {path.gathered} + u * {body.dim3} + {k}, "
            "mask=mask, other=0.0, eviction_policy='evict_last')",
        )
        emit(level, "else:")
        emit(level + 1, f"{sprefix}{k} = tl.full((BU,), 0.0, g.dtype.element_ty)")
        if shared:
            loaded_g.add(name)

    for terms, members in static_bcd._classes(body).items():
        q = codegen._signed_factor_terms([(c, f"{prefix}{k}") for k, c in terms], "0.0", "g.dtype.element_ty")
        emit(level, f"q = {q}")
        emit(level, "if HAVE_SG:")
        qs = codegen._signed_factor_terms([(c, f"{sprefix}{k}") for k, c in terms], "0.0", "g.dtype.element_ty")
        emit(level + 1, f"qs = {qs}")
        emit(level, "else:")
        emit(level + 1, "qs = tl.full((BU,), 0.0, g.dtype.element_ty)")
        for i, j, sign in members:
            qval, qsval = ("q", "qs") if sign > 0 else ("-q", "-qs")
            if role in ("x", "all"):
                emit(level, "if COMPUTE_DX:")
                emit(level + 1, f"adx{path.target}_{i} = tl.fma(ydg{j}, {qval}, adx{path.target}_{i})")
                emit(level + 1, f"adx{path.target}_{i} = tl.fma(ydsg{j}, {qsval}, adx{path.target}_{i})")
                emit(level, "if COMPUTE_DRX:")
                emit(level + 1, f"adrx{path.target}_{i} = tl.fma(rydg{j}, {qval}, adrx{path.target}_{i})")
                emit(level + 1, f"adrx{path.target}_{i} = tl.fma(rydsg{j}, {qsval}, adrx{path.target}_{i})")
            if role in ("y", "all"):
                emit(level, "if COMPUTE_DY or COMPUTE_DRY or COMPUTE_DW or COMPUTE_DRW:")
                emit(level + 1, "if HAVE_SX:")
                emit(level + 2, f"ymix{j} = tl.fma(sx{path.target}_{i}, {qval}, ymix{j})")
                emit(level + 1, f"ymix{j} = tl.fma(x{path.target}_{i}, {qsval}, ymix{j})")
                emit(level + 1, "if HAVE_RX and ((COMPUTE_DY and HAVE_SW) or (COMPUTE_DW and HAVE_SY)):")
                emit(level + 2, f"yrxq{j} = tl.fma(rx{path.target}_{i}, {qval}, yrxq{j})")
                emit(level + 1, "if HAVE_RX and HAVE_SG and ((COMPUTE_DY and HAVE_W) or (COMPUTE_DW and HAVE_Y)):")
                emit(level + 2, f"yrxqs{j} = tl.fma(rx{path.target}_{i}, {qsval}, yrxqs{j})")
                emit(level + 1, "if (COMPUTE_DRY and HAVE_SW) or (COMPUTE_DRW and HAVE_SY):")
                emit(level + 2, f"yxq{j} = tl.fma(x{path.target}_{i}, {qval}, yxq{j})")


def _weight_rows(emit, level, path, body, used_j):
    """Consume one angular column at a time for high-degree FP64 weight-only adjoints."""
    for name in ("dw", "drw"):
        emit(level, f"{name}_sum = tl.full((BU,), 0., g.dtype.element_ty)")
    # Keep only one column live; straight-line unrolling lets ptxas hoist several complete contractions.
    if used_j:
        emit(level, f"for column in tl.range(0, {body.dim2}, loop_unroll_factor=1, disable_licm=True):")
    for index, j in enumerate(used_j):
        emit(level + 1, f"{'if' if index == 0 else 'elif'} column == {j}:")
        level += 2
        row = body._replace(nonzeros=tuple(nz for nz in body.nonzeros if nz[1] == j))
        for name in ("ymix", "yrxq", "yrxqs", "yxq"):
            emit(level, f"{name}{j} = tl.full((BU,), 0., g.dtype.element_ty)")
        _emit_path(emit, level, path, row, "y", (), set())
        emit(level, "if COMPUTE_DW:")
        emit(level + 1, f"dw_sum += y{j} * yrxqs{j} + ry{j} * ymix{j} + sy{j} * yrxq{j}")
        emit(level, "if COMPUTE_DRW:")
        emit(level + 1, f"drw_sum += y{j} * ymix{j} + sy{j} * yxq{j}")
        level -= 2
    for name in ("dw", "drw"):
        emit(level, f"if COMPUTE_{name.upper()}:")
        emit(level + 1, f"tl.store({name}row + {path.weight} + u, {name}_sum, mask=mask, eviction_policy='evict_first')")


def _emit_bundle(
    emit,
    level,
    paths,
    width,
    local_base,
    part_base,
    active_y,
    role,
    direct,
    bu,
    group_local,
    *,
    hopper=False,
    x_slice=None,
    split_contractions=False,
    stream_weights=False,
):
    emit(level, f"tl.static_assert(BU == {bu})")
    emit(level, f"tile = part - {local_base}")
    emit(level, "u = tile * BU + tl.arange(0, BU)")
    emit(level, f"mask = u < {width}")
    blocks = {path.target: path.body.dim1 for path in paths}
    has_x = role in ("x", "all")
    has_y = role in ("y", "all")
    for target, dimension in blocks.items():
        emit(level, f"col{target} = n * X_STRIDE + {target} + u * {dimension}")
        if has_y:
            emit(level, "if COMPUTE_DY or COMPUTE_DRY or COMPUTE_DW or COMPUTE_DRW:")
            for i in range(dimension):
                emit(level + 1, f"x{target}_{i} = tl.load(x + col{target} + {i}, mask=mask & HAVE_X, other=0.0)")
            emit(level, "if HAVE_RX and (COMPUTE_DY or COMPUTE_DW or COMPUTE_DRW):")
            for i in range(dimension):
                emit(level + 1, f"rx{target}_{i} = tl.load(rx + col{target} + {i}, mask=mask, other=0.0)")
            emit(level, "if HAVE_SX and (COMPUTE_DY or COMPUTE_DRY or COMPUTE_DW or COMPUTE_DRW):")
            for i in range(dimension):
                emit(level + 1, f"sx{target}_{i} = tl.load(sx + col{target} + {i}, mask=mask, other=0.0)")
        if has_x:
            for i in x_slice if x_slice is not None else range(dimension):
                emit(level, f"adx{target}_{i} = tl.full((BU,), 0.0, g.dtype.element_ty)")
                emit(level, f"adrx{target}_{i} = tl.full((BU,), 0.0, g.dtype.element_ty)")
    emit(level, "for s in tl.range(start, end, 1, num_stages=1):")
    inner = level + 1
    emit(inner, "e = tl.load(perm + s)")
    emit(inner, "gradient_offset = tl.load(dst + e) * G_STRIDE")
    emit(inner, "grow = g + gradient_offset")
    emit(inner, "sgrow = sg + gradient_offset")
    for name in ("w", "rw", "sw", "dw", "drw"):
        emit(inner, f"{name}row = {name} + e * W_STRIDE")
    row = "e" if direct else f"((tile.to(tl.int64) + {part_base}) * E + e)"
    by_y = defaultdict(list)
    for path in paths:
        by_y[path.edge, path.body.dim2].append(path)
    if has_y:
        emit(inner, f"dyrow = dy + {row} * Y_STRIDE")
        emit(inner, f"dryrow = dry + {row} * Y_STRIDE")
    shared_gathered = set()
    if hopper and not group_local:
        shared_gathered = {offset for offset, count in Counter(p.gathered for p in paths).items() if count > 1}
    loaded_g = set()
    for (offset, dimension), group in by_y.items():
        if hopper and group_local:
            shared_gathered = {off for off, n in Counter(p.gathered for p in group).items() if n > 1}
            loaded_g = set()
        for j in range(dimension):
            emit(inner, f"y{j} = tl.load(y + e * Y_STRIDE + {offset + j}, mask=HAVE_Y, other=0.0)")
            emit(inner, "if HAVE_RY:")
            emit(inner + 1, f"ry{j} = tl.load(ry + e * Y_STRIDE + {offset + j})")
            emit(inner, "else:")
            emit(inner + 1, f"ry{j} = tl.full((), 0.0, g.dtype.element_ty)")
            emit(inner, "if HAVE_SY:")
            emit(inner + 1, f"sy{j} = tl.load(sy + e * Y_STRIDE + {offset + j})")
            emit(inner, "else:")
            emit(inner + 1, f"sy{j} = tl.full((), 0.0, g.dtype.element_ty)")
        if has_y:
            for j in range(dimension):
                emit(inner, f"edge_dy{j} = tl.full((BU,), 0.0, g.dtype.element_ty)")
                emit(inner, f"edge_dry{j} = tl.full((BU,), 0.0, g.dtype.element_ty)")
        for p in group:
            body = p.body if p.coefficient is None else p.body.scaled(p.coefficient)
            if x_slice is not None:
                body = body._replace(nonzeros=tuple(nz for nz in body.nonzeros if nz[0] in x_slice))
            emit(inner, f"wv = tl.load(wrow + {p.weight} + u, mask=mask & HAVE_W, other=0.0, eviction_policy='evict_first')")
            if has_x or has_y:
                emit(inner, "if HAVE_RW:")
                emit(inner + 1, f"rwv = tl.load(rwrow + {p.weight} + u, mask=mask, other=0.0, eviction_policy='evict_first')")
                emit(inner, "else:")
                emit(inner + 1, "rwv = tl.full((BU,), 0.0, g.dtype.element_ty)")
                emit(inner, "if HAVE_SW:")
                emit(inner + 1, f"swv = tl.load(swrow + {p.weight} + u, mask=mask, other=0.0, eviction_policy='evict_first')")
                emit(inner, "else:")
                emit(inner + 1, "swv = tl.full((BU,), 0.0, g.dtype.element_ty)")
            used_j = sorted({j for _, j, _, _ in body.nonzeros})
            if stream_weights:
                emit(inner, "if (COMPUTE_DW or COMPUTE_DRW) and not (COMPUTE_DY or COMPUTE_DRY):")
                _weight_rows(emit, inner + 1, p, body, used_j)
                emit(inner, "else:")
                inner += 1
            if has_x:
                for j in used_j:
                    emit(inner, f"ydg{j} = tl.full((BU,), 0.0, g.dtype.element_ty)")
                    emit(inner, f"ydsg{j} = tl.full((BU,), 0.0, g.dtype.element_ty)")
                    emit(inner, f"rydg{j} = tl.full((BU,), 0.0, g.dtype.element_ty)")
                    emit(inner, f"rydsg{j} = y{j} * wv")
                    emit(inner, "if HAVE_SY and HAVE_RW:")
                    emit(inner + 1, f"ydg{j} = sy{j} * rwv")
                    emit(inner, "if HAVE_RY and HAVE_SW:")
                    emit(inner + 1, f"ydg{j} = tl.fma(ry{j}, swv, ydg{j})")
                    emit(inner, "if HAVE_RY:")
                    emit(inner + 1, f"ydsg{j} = ry{j} * wv")
                    emit(inner, "if HAVE_RW:")
                    emit(inner + 1, f"ydsg{j} = tl.fma(y{j}, rwv, ydsg{j})")
                    emit(inner, "if HAVE_SY:")
                    emit(inner + 1, f"rydg{j} = sy{j} * wv")
                    emit(inner, "if HAVE_SW:")
                    emit(inner + 1, f"rydg{j} = tl.fma(y{j}, swv, rydg{j})")
            if has_y:
                for j in used_j:
                    for name in ("ymix", "yrxq", "yrxqs", "yxq"):
                        emit(inner, f"{name}{j} = tl.full((BU,), 0.0, g.dtype.element_ty)")
            if split_contractions:
                _emit_path(emit, inner, p, body, "x", shared_gathered, loaded_g)
                _emit_path(emit, inner, p, body, "y", shared_gathered, loaded_g)
            else:
                _emit_path(emit, inner, p, body, role, shared_gathered, loaded_g)
            if has_y:
                if used_j:
                    emit(inner, "if COMPUTE_DY:")
                for j in used_j:
                    emit(inner + 1, f"edge_dy{j} = tl.fma(wv, yrxqs{j}, edge_dy{j})")
                    emit(inner + 1, f"edge_dy{j} = tl.fma(rwv, ymix{j}, edge_dy{j})")
                    emit(inner + 1, f"edge_dy{j} = tl.fma(swv, yrxq{j}, edge_dy{j})")
                if used_j:
                    emit(inner, "if COMPUTE_DRY:")
                for j in used_j:
                    emit(inner + 1, f"edge_dry{j} = tl.fma(wv, ymix{j}, edge_dry{j})")
                    emit(inner + 1, f"edge_dry{j} = tl.fma(swv, yxq{j}, edge_dry{j})")
                if p == group[-1]:
                    for j in range(dimension):
                        emit(inner, "if COMPUTE_DY:")
                        emit(
                            inner + 1,
                            f"tl.store(dyrow + {offset + j}, tl.sum(edge_dy{j}, axis=0), eviction_policy='evict_first')",
                        )
                        emit(inner, "if COMPUTE_DRY:")
                        emit(
                            inner + 1,
                            f"tl.store(dryrow + {offset + j}, tl.sum(edge_dry{j}, axis=0), eviction_policy='evict_first')",
                        )
                emit(inner, "if COMPUTE_DW:")
                dw_terms = [f"(y{j} * yrxqs{j} + ry{j} * ymix{j} + sy{j} * yrxq{j})" for j in used_j]
                emit(
                    inner + 1,
                    f"tl.store(dwrow + {p.weight} + u, {' + '.join(dw_terms) or '0.0'}, "
                    "mask=mask, eviction_policy='evict_first')",
                )
                emit(inner, "if COMPUTE_DRW:")
                drw_terms = [f"(y{j} * ymix{j} + sy{j} * yxq{j})" for j in used_j]
                emit(
                    inner + 1,
                    f"tl.store(drwrow + {p.weight} + u, {' + '.join(drw_terms) or '0.0'}, "
                    "mask=mask, eviction_policy='evict_first')",
                )
            if stream_weights:
                inner -= 1
    if has_y:
        for offset, dimension in sorted(active_y):
            emit(inner, "if COMPUTE_DY:")
            for j in range(dimension):
                emit(inner + 1, f"tl.store(dyrow + {offset + j}, 0.0, eviction_policy='evict_first')")
            emit(inner, "if COMPUTE_DRY:")
            for j in range(dimension):
                emit(inner + 1, f"tl.store(dryrow + {offset + j}, 0.0, eviction_policy='evict_first')")
    if has_x:
        for target, dimension in blocks.items():
            for i in x_slice if x_slice is not None else range(dimension):
                emit(level, "if COMPUTE_DX:")
                emit(level + 1, f"tl.store(dx + col{target} + {i}, adx{target}_{i}, mask=mask, eviction_policy='evict_first')")
                emit(level, "if COMPUTE_DRX:")
                emit(
                    level + 1, f"tl.store(drx + col{target} + {i}, adrx{target}_{i}, mask=mask, eviction_policy='evict_first')"
                )


def _y_partitions(paths, dtype, dim1, angular):
    by_y = defaultdict(list)
    for path in paths:
        by_y[path.edge, path.body.dim2].append(path)
    if len(by_y) == 1:
        return [(paths, ("x", "y"))]
    light, heavy = [], []
    for (_, dim2), group in by_y.items():
        if dtype == torch.float64 and (
            (dim1 >= 5 and dim2 >= 7) or (angular >= 11 and (dim1 >= 7 and dim2 >= 3 or dim2 >= 9))
        ):
            heavy.append((group, ("x", "y")))
        else:
            light.append(group)
    bins = [[], []]
    costs = [0, 0]

    def cost(group):
        return sum(len(p.body.nonzeros) for p in group)

    for group in sorted(light, key=cost, reverse=True):
        index = 0 if costs[0] <= costs[1] else 1
        bins[index].extend(group)
        costs[index] += cost(group)
    result = []
    for group in bins:
        if group:
            roles = ("all",)
            if dtype == torch.float32 and dim1 >= 7 and max(p.body.dim2 for p in group) >= 11:
                roles = ("dx", "drx", "y") if dim1 >= 11 else ("x", "y")
            result.append((group, roles))
    return result + heavy


def sources(plan, dtype, bu=32, tile_class=None):
    """Partition by complete edge blocks. Each bundle owns one canonical range of dy/dry planes."""
    if bu != 32 and not (tile_class == "sm_90" and bu == 64):
        raise ValueError("unsupported BCD3 channel tile")
    bundles = static_bcd._bundles(plan, tile_class=tile_class)
    active_y = {(path.edge, path.body.dim2) for _, paths in bundles for path in paths}
    layouts = []
    total_parts = 0
    angular = static_bcd.max_angular(plan)
    fp32_limit = (3 if angular >= 9 else 5) if tile_class == "sm_90" else 7
    for index, (width, paths) in enumerate(bundles):
        total_dim1 = sum({path.target: path.body.dim1 for path in paths}.values())
        fuse = (dtype == torch.float32 and total_dim1 <= fp32_limit) or (dtype == torch.float64 and total_dim1 <= 1)
        roles = ("all",) if fuse else ("x", "y")
        if tile_class == "sm_90" and total_dim1 == 11 and not fuse:
            roles = ("dx", "drx", "y")
        tile = static_bcd.hopper_tile(plan, dtype, "bcd3", width, paths, roles[-1]) if tile_class == "sm_90" else bu
        partitions = [(paths, roles)]
        if tile_class == "sm_90" and not fuse and not (dtype == torch.float64 and angular == 9 and total_dim1 >= 7):
            partitions = _y_partitions(paths, dtype, total_dim1, angular)
        # Sibling partitions update disjoint columns of the same planes. Only the first y writer fills holes.
        missing = active_y.difference((p.edge, p.body.dim2) for p in paths)
        blocks = sorted({(p.target, width * p.body.dim1, len(partitions)) for p in paths}) if len(partitions) > 1 else []
        for part, (members, part_roles) in enumerate(partitions):
            for role in part_roles:
                owner = part == 0 and role == part_roles[-1]
                layouts.append(
                    (
                        width,
                        members,
                        total_parts,
                        tile,
                        index,
                        role,
                        part,
                        owner,
                        missing if owner else set(),
                        tuple(blocks) if owner else (),
                        len(partitions),
                    )
                )
        total_parts += (width + tile - 1) // tile
    sources = []
    for width, paths, base, tile, index, role, part, owner, missing, blocks, count in layouts:
        local_parts = (width + tile - 1) // tile
        name = _source_name(plan, index, role) + (f"_p{part}" if count > 1 else "")
        emit = codegen._Emitter()
        emit(0, "import triton")
        emit(0, "import triton.language as tl")
        constants = ", ".join(f"{name}: tl.constexpr" for name in _META.split(", "))
        emit(0, "@triton.jit")
        constants += "".join(f", HAVE_{arg}: tl.constexpr = True" for arg in ("G", "X", "Y", "W"))
        if tile_class == "sm_90":
            constants += ", NODE_MAJOR: tl.constexpr = False"
        emit(0, f"def {name}({_ARGS}, {constants}):")
        dim1 = max(p.body.dim1 for p in paths)
        micro_x = tile_class == "sm_90" and dtype == torch.float64 and angular >= 11 and role == "x" and dim1 >= 5
        shards = (dim1 + 1) // 2 if micro_x else 1
        if tile_class == "sm_90":
            codegen._node_ids(emit, 1)
            emit(1, f"part = task % {local_parts}" if micro_x else "part = task")
        else:
            emit(1, "n = tl.program_id(0).to(tl.int64)")
            emit(1, "part = tl.program_id(1)")
        emit(1, "start = tl.load(rowptr + n)")
        emit(1, "end = tl.load(rowptr + n + 1)")
        for shard in range(shards):
            if micro_x:
                emit(1, f"{'if' if shard == 0 else 'elif'} task // {local_parts} == {shard}:")
            _emit_bundle(
                emit,
                2 if micro_x else 1,
                paths,
                width,
                0,
                base,
                missing,
                "x" if role in ("dx", "drx") else role,
                total_parts == 1,
                tile,
                dtype == torch.float64 or angular >= 9,
                hopper=tile_class == "sm_90",
                stream_weights=tile_class == "sm_90"
                and angular >= 11
                and dtype == torch.float64
                and role == "y"
                and dim1 >= 9
                and max(p.body.dim2 for p in paths) >= 9,
                x_slice=range(2 * shard, min(dim1, 2 * shard + 2)) if micro_x else None,
                split_contractions=tile_class == "sm_90" and dtype == torch.float64 and role == "all" and dim1 >= 7,
            )
        text = emit.text()
        output_groups = ()
        if tile_class == "sm_90" and dtype == torch.float64 and angular >= 9:
            dim1 = max(p.body.dim1 for p in paths)
            if role == "y" and (angular >= 11 or dim1 >= 9):
                output_groups = (("DY",), ("DRY",), ("DW",), ("DRW",))
            elif role == "x" and dim1 >= 7:
                output_groups = (("DX",), ("DRX",))
            elif role == "y" and dim1 >= 5:
                output_groups = (("DY", "DRY"), ("DW", "DRW"))
        sources.append(
            Source(
                hashlib.sha256(text.encode()).hexdigest(),
                name,
                text,
                local_parts * shards,
                width * sum(len(path.body.nonzeros) for path in paths),
                role,
                tile,
                output_groups,
                part,
                local_parts if owner else 0,
                blocks,
            )
        )
    return tuple(sources)


def load_kernel(source, owner):
    return codegen._load_cached(
        ("static-bcd3", source.key, codegen._interpret()), lambda: source.name, lambda: source.text, owner
    )


def add_dx_kernel(ranges, stride, owner):
    """Add only the initialized columns of each extra plane, in ascending partition order."""
    emit = codegen._Emitter()
    emit(0, "import triton")
    emit(0, "import triton.language as tl")
    emit(0, "@triton.jit")
    emit(0, "def sform_add_dx(dx, drx, px, prx, size, BLOCK: tl.constexpr, DX: tl.constexpr, DRX: tl.constexpr):")
    emit(1, "idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)")
    emit(1, f"col = idx % {stride}")
    for part in range(1, max(count for _, _, count in ranges)):
        columns = " | ".join(f"((col >= {start}) & (col < {start + width}))" for start, width, count in ranges if count > part)
        emit(1, f"mask = (idx < size) & ({columns})")
        if part == 1:
            emit(1, "write = mask")
        for out, partial in (("dx", "px"), ("drx", "prx")):
            emit(1, f"if {out.upper()}:")
            if part == 1:
                emit(2, f"v_{out} = tl.load({out} + idx, mask, other=0.)")
            emit(2, f"v_{out} += tl.load({partial} + {part - 1} * size.to(tl.int64) + idx, mask, other=0.)")
    for out in ("dx", "drx"):
        emit(1, f"if {out.upper()}:")
        emit(2, f"tl.store({out} + idx, v_{out}, write)")
    text = emit.text()
    return codegen._load_cached(
        ("add-dx", hashlib.sha256(text.encode()).hexdigest(), codegen._interpret()),
        lambda: "sform_add_dx",
        lambda: text,
        owner,
    )
