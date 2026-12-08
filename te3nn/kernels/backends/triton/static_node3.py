"""Factored output-stationary third-adjoint node kernel (A6)."""

import hashlib
from typing import NamedTuple

from . import codegen, static_node


class Source(NamedTuple):
    key: str
    name: str
    text: str
    num_packs: int
    widths: tuple
    cost: int


def source(plan, budget=16, *, stream_components=True):
    """Generate A6 for all output blocks, with one CTA writer per node and channel tile.

    The returned kernel takes ``(x, rx, sx, y, ry, sy, w, rw, sw, src, dst_perm,
    dst_rowptr, o3_g, ...)``. ``dst_perm`` and ``dst_rowptr`` are the destination-row
    CSR schedule. Missing optional derivative operands alias a valid tensor and are
    disabled through constexpr flags.
    """
    return sources(plan, budget, stream_components=stream_components, split=False)[0]


def sources(plan, budget, *, stream_components, split, tile_components=False):
    by_width = {}
    for cls in plan.classes["a"]:
        by_width.setdefault(cls.mul, []).extend(cls.groups)
    packs, widths = [], []
    cost = 0
    for mul, groups in sorted(by_width.items()):
        group_packs = static_node._path_packs(plan, "a", groups, budget)
        cost += mul * sum(len(p.body.nonzeros) for pack in group_packs for p in pack)
        packs.extend(group_packs)
        widths.append((mul, len(group_packs)))
    packs = tuple(packs)
    widths = tuple(widths)
    identity = f"{codegen.CODEGEN_VERSION}|A6|{plan.key}|{budget}|{widths}"
    name = f"sform_a6_{hashlib.sha256(identity.encode('ascii')).hexdigest()[:16]}"

    def build(paths, sizes, kernel_name, work, k_slice=None):
        text = _generate(plan, paths, sizes, kernel_name, stream_components, split, k_slice)
        key = hashlib.sha256((identity + text).encode("utf8")).hexdigest()
        return Source(key, kernel_name, text, len(paths), sizes, work)

    if not split:
        return (build(packs, widths, name, cost),)
    pack_widths = (mul for mul, count in widths for _ in range(count))
    result = []
    for i, (pack, mul) in enumerate(zip(packs, pack_widths)):
        nz = sum(len(p.body.nonzeros) for p in pack)
        if tile_components and nz >= 80:
            # High-angular FP64 packs own disjoint output components. Separate compile units bound live projections.
            for first in range(0, max(p.body.dim3 for p in pack), 3):
                components = range(first, first + 3)
                work = sum(k in components for p in pack for _, _, k, _ in p.body.nonzeros)
                result.append(build((pack,), ((mul, 1),), f"{name}_p{i}_k{first}", mul * work, components))
        else:
            result.append(build((pack,), ((mul, 1),), f"{name}_p{i}", mul * nz))
    return tuple(result)


def _generate(plan, packs, widths, name, stream_components, split, k_slice):
    emit = codegen._Emitter()
    emit(0, "import triton")
    emit(0, "import triton.language as tl")
    emit(0, "@triton.jit")
    axis_arg = ", NODE_MAJOR: tl.constexpr = False" if split else ""
    emit(
        0,
        f"def {name}(x, rx, sx, y, ry, sy, w, rw, sw, src, perm, rowptr, o3g, "
        "X_STRIDE: tl.constexpr, Y_STRIDE: tl.constexpr, "
        "W_STRIDE: tl.constexpr, O_STRIDE: tl.constexpr, BU: tl.constexpr, "
        "N: tl.constexpr, ORDERED: tl.constexpr, "
        "HAVE_RX: tl.constexpr, HAVE_RY: tl.constexpr, HAVE_RW: tl.constexpr, "
        "HAVE_SX: tl.constexpr, HAVE_SY: tl.constexpr, HAVE_SW: tl.constexpr, "
        "COMPUTE_G: tl.constexpr, HAVE_X: tl.constexpr = True, HAVE_Y: tl.constexpr = True, HAVE_W: tl.constexpr = True"
        + axis_arg
        + "):",
    )
    if split:
        codegen._node_ids(emit, 1)
        emit(1, "node = tl.load(rowptr + N + 1 + n) if ORDERED else n")
        emit(1, "u = task * BU + tl.arange(0, BU)")
    else:
        emit(1, "program = tl.program_id(0).to(tl.int64)")
        emit(1, "node = tl.load(rowptr + N + 1 + program) if ORDERED else program")
        emit(1, "pack = tl.program_id(1)")
        emit(1, "u = tl.program_id(2) * BU + tl.arange(0, BU)")
    emit(1, "row_start = tl.load(rowptr + node)")
    emit(1, "row_end = tl.load(rowptr + node + 1)")
    emit(1, "if COMPUTE_G:")
    for pack_index, paths in enumerate(packs):
        if not split:
            emit(2, f"{'if' if pack_index == 0 else 'elif'} pack == {pack_index}:")
        level = 2 if split else 3
        width = widths[0][0]
        for candidate, (mul, count) in enumerate(widths):
            first_pack = sum(previous_count for _, previous_count in widths[:candidate])
            if first_pack <= pack_index < first_pack + count:
                width = mul
                break
        emit(level, f"mask = u < {width}")
        targets = {}
        for path in paths:
            targets[path.target] = path.body.dim3
        for target, dim3 in targets.items():
            for k in range(dim3):
                if k_slice is not None and k not in k_slice:
                    continue
                emit(level, f"acc{target}_{k} = tl.full((BU,), 0.0, o3g.dtype.element_ty)")
        emit(level, "for s in tl.range(row_start, row_end, 1, num_stages=1):")
        inner = level + 1
        emit(inner, "e = tl.load(perm + s)")
        emit(inner, "source_node = tl.load(src + e)")
        by_y = {}
        for path in paths:
            by_y.setdefault((path.edge, path.body.dim2), []).append(path)
        gathered_done = set()
        for (edge_offset, dim2), edge_paths in by_y.items():
            if stream_components:
                gathered_done.clear()
            t_done = {}
            for name, flag in (("y", "True"), ("ry", "HAVE_RY"), ("sy", "HAVE_SY")):
                emit(inner, f"if {flag}:")
                for j in range(dim2):
                    guard = ", mask=HAVE_Y, other=0.0" if name == "y" else ""
                    emit(inner + 1, f"{name}{j} = tl.load({name} + e * Y_STRIDE + {edge_offset + j}{guard})")
            for path in edge_paths:
                body = path.body if path.coefficient is None else path.body.scaled(path.coefficient)
                terms_by_i = {}
                for (i, k), coefficients in codegen._t_terms(body).items():
                    if k_slice is None or k in k_slice:
                        terms_by_i.setdefault(i, []).append((k, coefficients))
                # The scaled body is part of the identity: paths can carry different normalization.
                fresh = body not in t_done
                projection = t_done.setdefault(body, f"t{edge_offset}_{len(t_done)}")

                def load_component(i):
                    if (path.gathered, i) in gathered_done:
                        return
                    gathered_done.add((path.gathered, i))
                    for arg, flag in (("x", "HAVE_RW or HAVE_SW"), ("rx", "HAVE_RX"), ("sx", "HAVE_SX")):
                        emit(inner, f"if {flag}:")
                        mask = "mask & HAVE_X" if arg == "x" else "mask"
                        emit(
                            inner + 1,
                            f"{arg}{path.gathered}_{i} = tl.load({arg} + source_node * X_STRIDE "
                            f"+ {path.gathered} + u * {body.dim1} + {i}, mask={mask}, other=0.0, "
                            "eviction_policy='evict_last')",
                        )

                def mix_component(i):
                    emit(inner, "if (HAVE_SX and HAVE_RW) or (HAVE_RX and HAVE_SW):")
                    emit(inner + 1, f"alpha{i} = tl.full((BU,), 0.0, o3g.dtype.element_ty)")
                    emit(inner + 1, "if HAVE_SX and HAVE_RW:")
                    emit(inner + 2, f"alpha{i} = sx{path.gathered}_{i} * rwv")
                    emit(inner + 1, "if HAVE_RX and HAVE_SW:")
                    emit(
                        inner + 2,
                        f"alpha{i} = tl.fma(rx{path.gathered}_{i}, swv, alpha{i})",
                    )
                    emit(inner, "if HAVE_SX or HAVE_SW:")
                    emit(inner + 1, f"beta{i} = tl.full((BU,), 0.0, o3g.dtype.element_ty)")
                    emit(inner + 1, "if HAVE_SX:")
                    emit(inner + 2, f"beta{i} = sx{path.gathered}_{i} * wv")
                    emit(inner + 1, "if HAVE_SW:")
                    emit(
                        inner + 2,
                        f"beta{i} = tl.fma(x{path.gathered}_{i}, swv, beta{i})",
                    )
                    emit(inner, "if HAVE_RX or HAVE_RW:")
                    emit(inner + 1, f"gamma{i} = tl.full((BU,), 0.0, o3g.dtype.element_ty)")
                    emit(inner + 1, "if HAVE_RX:")
                    emit(inner + 2, f"gamma{i} = rx{path.gathered}_{i} * wv")
                    emit(inner + 1, "if HAVE_RW:")
                    emit(
                        inner + 2,
                        f"gamma{i} = tl.fma(x{path.gathered}_{i}, rwv, gamma{i})",
                    )

                def accumulate_component(i, projections):
                    for k, coefficients in projections:
                        acc = f"acc{path.target}_{k}"
                        for name_y, flag, vector in (
                            ("y", "(HAVE_SX and HAVE_RW) or (HAVE_RX and HAVE_SW)", f"alpha{i}"),
                            ("ry", "(HAVE_SX or HAVE_SW) and HAVE_RY", f"beta{i}"),
                            ("sy", "(HAVE_RX or HAVE_RW) and HAVE_SY", f"gamma{i}"),
                        ):
                            emit(inner, f"if {flag}:")
                            scalar = f"{projection}_{name_y}_{i}_{k}"
                            if fresh:
                                factors = [(c, f"{name_y}{j}") for j, c in coefficients]
                                expr = codegen._signed_factor_terms(factors, "0.0", "o3g.dtype.element_ty")
                                emit(inner + 1, f"{scalar} = {expr}")
                            emit(inner + 1, f"{acc} = tl.fma({vector}, {scalar}, {acc})")

                if not stream_components:
                    for i in terms_by_i:
                        load_component(i)
                emit(inner, f"wrow = w + e * W_STRIDE + {path.weight} + u")
                emit(inner, f"rwrow = rw + e * W_STRIDE + {path.weight} + u")
                emit(inner, f"swrow = sw + e * W_STRIDE + {path.weight} + u")
                emit(inner, "wv = tl.load(wrow, mask=mask & HAVE_W, other=0.0, eviction_policy='evict_first')")
                emit(inner, "if HAVE_RW:")
                emit(inner + 1, "rwv = tl.load(rwrow, mask=mask, other=0.0, eviction_policy='evict_first')")
                emit(inner, "if HAVE_SW:")
                emit(inner + 1, "swv = tl.load(swrow, mask=mask, other=0.0, eviction_policy='evict_first')")
                if not stream_components:
                    for i in terms_by_i:
                        mix_component(i)
                for i, projections in terms_by_i.items():
                    if stream_components:
                        load_component(i)
                        mix_component(i)
                    accumulate_component(i, projections)
        for target, dim3 in targets.items():
            for k in range(dim3):
                if k_slice is not None and k not in k_slice:
                    continue
                emit(
                    level,
                    f"tl.store(o3g + node * O_STRIDE + {target} + u * {dim3} + {k}, acc{target}_{k}, "
                    "mask=mask, eviction_policy='evict_first')",
                )
    return emit.text()


def load_kernel(description, owner):
    return codegen._load_cached(
        ("static-node3", description.key, codegen._interpret()), lambda: description.name, lambda: description.text, owner
    )
