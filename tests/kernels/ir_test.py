import hashlib
import pickle

import pytest
import torch

from te3nn import o3
from te3nn.kernels import ir as kir
from te3nn.kernels.ir import erase_labels, lower_problem, lower_tensor_product, o3_body, o3_body_key

from _problems import KronIrrep, irregular_problem, kron_body, kron_key, kron_problem, spingnn_soc_tps


def _spingnn_tp(layer, num_features=16, lmax=2):
    f_in, edge, mid, ins = spingnn_soc_tps(num_features=num_features, lmax=lmax)[layer]
    # the IR only needs the normalized instructions: skip the (slow) code generation
    return o3.TensorProduct(f_in, edge, mid, ins, shared_weights=False, internal_weights=False, compile_left_right=False)


def test_spingnn_layer2_structure():
    tp = _spingnn_tp(1)
    ir = lower_tensor_product(tp)
    assert ir.num_paths == 211
    assert len(ir.groups) == 15
    assert all(g.grid for g in ir.groups)
    assert ir.weight_numel == tp.weight_numel == 3376
    assert (ir.dim_in1, ir.dim_in2, ir.dim_out) == (320, 47, 10960)
    assert sorted(k[1:] for k in ir.body_keys) == sorted(
        {(tp.irreps_in1[i.i_in1].ir.l, tp.irreps_in2[i.i_in2].ir.l, tp.irreps_out[i.i_out].ir.l) for i in tp.instructions}
    )


def test_spingnn_layer1_structure():
    ir = lower_tensor_product(_spingnn_tp(0))
    assert ir.num_paths == 17 and len(ir.groups) == 3 and all(g.grid for g in ir.groups)
    assert ir.weight_numel == 272


def test_groups_partition_paths():
    tp = _spingnn_tp(1, num_features=2)
    ir = lower_tensor_product(tp)
    seen = []
    for g in ir.groups:
        assert len(g.paths) == len(g.in1_blocks) == len(g.in2_blocks) == len(g.out_blocks)
        for q, a, b, o in zip(g.paths, g.in1_blocks, g.in2_blocks, g.out_blocks):
            p = ir.paths[q]
            assert (p.i_in1, p.i_in2, p.i_out) == (a, b, o)
            assert p.body == g.body
            assert (ir.in1[a].mul, ir.in2[b].mul) == (g.mul1, g.mul2)
            assert tuple(ir.bodies[p.body].shape) == (g.dim1, g.dim2, g.dim3)
        # complete grid, in2-block major
        s1, s2 = g.in1_set, g.in2_set
        assert [(a, b) for a, b in zip(g.in1_blocks, g.in2_blocks)] == [(a, b) for b in s2 for a in s1]
        seen.extend(g.paths)
    assert sorted(seen) == list(range(ir.num_paths))
    # weight layout identical to e3nn: instruction order, [mul1, mul2] per path
    offset = 0
    for p, ins in zip(ir.paths, tp.instructions):
        assert p.weight_offset == offset and p.weight_numel == ins.path_shape[0] * ins.path_shape[1]
        assert p.path_weight == ins.path_weight
        offset += p.weight_numel
    # bodies are the float64 Wigner 3j symbols
    for key, body in zip(ir.body_keys, ir.bodies):
        assert key[0] == "o3" and body.dtype == torch.float64
        assert torch.equal(body, o3.wigner_3j(*key[1:], dtype=torch.float64))


def test_non_grid_and_coefficients():
    irreps_in1, irreps_in2, irreps_out, paths = irregular_problem()
    ir = lower_problem(irreps_in1, irreps_in2, irreps_out, paths, o3_body, o3_body_key)
    assert ir.num_paths == 8
    # the zero-multiplicity path owns no weight and is in no group
    assert ir.paths[7].weight_numel == 0
    assert 7 not in [q for g in ir.groups for q in g.paths]
    by_body = {ir.body_keys[g.body][1:]: g for g in ir.groups}
    assert set(by_body) == {(1, 1, 1), (0, 1, 1), (1, 1, 0)}
    g111 = by_body[(1, 1, 1)]
    assert not g111.grid and g111.coefficient is None and (g111.mul1, g111.mul2) == (3, 2)
    assert g111.paths == (0, 1, 2, 3)  # a repeated (in1, in2) pair: not a grid, original order kept
    assert by_body[(0, 1, 1)].grid and by_body[(0, 1, 1)].coefficient == 1.0
    assert not by_body[(1, 1, 0)].grid
    assert ir.weight_numel == 6 + 6 + 6 + 6 + 4 + 6 + 6


def test_key_is_canonical_and_stable():
    tp = _spingnn_tp(1, num_features=2)
    ir1, ir2 = lower_tensor_product(tp), lower_tensor_product(_spingnn_tp(1, num_features=2))
    assert ir1.key == ir2.key and ir1 == ir2 and hash(ir1) == hash(ir2)
    assert len(ir1.key) == 64 and int(ir1.key, 16) >= 0
    assert ir1.key == hashlib.sha256(ir1.canonical.encode("utf-8")).hexdigest()
    assert "0x" not in ir1.canonical.replace("0x1.", "")  # no object addresses, only float hex literals
    # fixed small problem: the key must not depend on the process (hash seeds, object ids). Changing the canonical
    # format is a cache-key change: bump IR_VERSION and update this literal together.
    ir = lower_problem("2x0ee + 1x1oe", "1x0ee + 1x1oe", "2x0ee + 2x1oe", [(0, 1, 1, "uvu", True, 0.5)], o3_body, o3_body_key)
    assert ir.canonical.splitlines()[0] == kir.IR_VERSION == "te3nn.kernels.ir/1"
    assert ir.key == "8cc6a604b418e3f2d6adc182e839293779c3e0e2de78bda1b2d9565260a61cbd"


def test_key_changes_with_labels_paths_and_scale():
    tp = _spingnn_tp(0, num_features=2)
    ir = lower_tensor_product(tp)
    keys = {ir.key}
    # labels: same numbers, different (p, t) labels
    labels = (
        [str(ir_) for _, ir_ in tp.irreps_in1],
        [str(ir_) for _, ir_ in tp.irreps_in2],
        ["x" + str(ir_) for _, ir_ in tp.irreps_out],
    )
    relabeled = lower_problem(tp.irreps_in1, tp.irreps_in2, tp.irreps_out, tp.instructions, o3_body, o3_body_key, labels)
    assert relabeled.labels[2][0].startswith("x")
    keys.add(relabeled.key)
    # paths: drop one, change one path weight
    keys.add(lower_problem(tp.irreps_in1, tp.irreps_in2, tp.irreps_out, tp.instructions[1:], o3_body, o3_body_key).key)
    changed = [tuple(i)[:5] + (i.path_weight * 2,) if n == 3 else i for n, i in enumerate(tp.instructions)]
    keys.add(lower_problem(tp.irreps_in1, tp.irreps_in2, tp.irreps_out, changed, o3_body, o3_body_key).key)
    # scale (e.g. a convolution's edge_scale)
    scaled = ir.with_scale(0.25)
    assert scaled.scale == 0.25 and scaled.coefficient(0) == ir.coefficient(0) * 0.25
    keys.add(scaled.key)
    assert ir.with_scale(1.0) is ir
    assert len(keys) == 5


def test_erase_labels():
    tp = _spingnn_tp(1)
    erased = erase_labels(lower_tensor_product(tp))
    assert erased.irreps_in1 == "16x0e+16x0o+16x0o+16x1e+16x2e+16x1e+16x1o+16x1o"
    assert erased.irreps_in2 == "+".join(f"1x{ir.l}{'e' if ir.p == 1 else 'o'}" for _, ir in tp.irreps_in2)
    assert erased.irreps_in2.count("+") == len(tp.irreps_in2) - 1  # duplicates kept, no simplify
    assert erased.irreps_out.count("+") == len(tp.irreps_out) - 1
    for erased_irreps, irreps in zip(erased[:3], (tp.irreps_in1, tp.irreps_in2, tp.irreps_out)):
        parsed = o3.Irreps(erased_irreps)
        assert [(m, ir.l, ir.p) for m, ir in parsed] == [(m, ir.l, ir.p) for m, ir in irreps]
        assert all(ir.t == 1 for _, ir in parsed)
    assert len(erased.instructions) == len(tp.instructions) == 211
    for e, i in zip(erased.instructions, tp.instructions):
        assert e == (i.i_in1, i.i_in2, i.i_out, i.connection_mode, i.has_weight, i.path_weight)


def test_generic_body_protocol():
    in1, in2, out, paths = kron_problem()
    ir = lower_problem(in1, in2, out, paths, kron_body, kron_key)
    assert ir.labels[0] == ("1o|1o", "1e|1o", "0e|1o")
    assert (ir.dim_in1, ir.dim_in2, ir.dim_out) == (2 * 9 + 2 * 9 + 2 * 3, 3 + 3 + 2 * 3, 2 * 9 + 2 * 9 + 2 * 1 + 2 * 9)
    assert len(ir.bodies) == len(set(map(kir._canonical, ir.body_keys))) == 3
    for key, body in zip(ir.body_keys, ir.bodies):
        assert key[0] == "o3xo3" and body.dtype == torch.float64
        assert tuple(body.shape) == tuple(KronIrrep(key[1][n], 1, key[2][n], 1).dim for n in range(3))
    assert sorted((g.mul1, g.mul2, g.grid, g.num_paths) for g in ir.groups) == [
        (2, 1, False, 3),
        (2, 2, True, 1),
        (2, 2, True, 1),
    ]
    assert [g.coefficient for g in ir.groups if not g.grid] == [None]
    with pytest.raises(ValueError, match="O3T"):
        erase_labels(ir)
    # equal keys must mean equal bodies: a key_fn that lies about shapes is caught
    with pytest.raises(ValueError):
        lower_problem(in1, in2, out, paths, kron_body, lambda a, b, c: "same")


def test_unsupported_and_invalid():
    irreps = o3.Irreps("2x0ee + 2x1oe")
    with pytest.raises(NotImplementedError):
        lower_problem(irreps, "1x0ee", irreps, [(0, 0, 0, "uvw", True, 1.0)], o3_body, o3_body_key)
    with pytest.raises(NotImplementedError):
        lower_problem(irreps, "1x0ee", irreps, [(0, 0, 0, "uvu", False, 1.0)], o3_body, o3_body_key)
    tp = o3.TensorProduct(irreps, "1x0ee", irreps, [(0, 0, 0, "uvu", True)], compile_left_right=False)
    assert tp.shared_weights
    with pytest.raises(NotImplementedError):
        lower_tensor_product(tp)
    with pytest.raises(ValueError):  # uvu needs mul_in1 == mul_out
        lower_problem(irreps, "1x0ee", "3x0ee", [(0, 0, 0, "uvu", True, 1.0)], o3_body, o3_body_key)
    with pytest.raises(ValueError):  # block index out of range
        lower_problem(irreps, "1x0ee", irreps, [(0, 1, 0, "uvu", True, 1.0)], o3_body, o3_body_key)
    with pytest.raises(ValueError):  # path weight is mandatory
        lower_problem(irreps, "1x0ee", irreps, [(0, 0, 0, "uvu", True)], o3_body, o3_body_key)
    with pytest.raises(ValueError):  # one label per block
        lower_problem(irreps, "1x0ee", irreps, [], o3_body, o3_body_key, labels=(["a"], ["b"], ["c", "d"]))
    with pytest.raises(ValueError):  # wrong body shape
        lower_problem(irreps, "1x0ee", irreps, [(1, 0, 1, "uvu", True, 1.0)], lambda *a: torch.zeros(1, 1, 1), o3_body_key)


def test_empty_problem_and_pickle():
    ir = lower_problem("2x0ee", "1x0ee", "2x0ee", [], o3_body, o3_body_key)
    assert ir.num_paths == 0 and ir.groups == () and ir.weight_numel == 0
    tp = _spingnn_tp(0, num_features=2)
    full = lower_tensor_product(tp)
    clone = pickle.loads(pickle.dumps(full))
    assert clone.key == full.key and clone.groups == full.groups and clone.canonical == full.canonical
    assert all(torch.equal(a, b) for a, b in zip(clone.bodies, full.bodies))
    assert "paths=17" in repr(full)


def _assert_same_ir(a, b):
    assert a.key == b.key and a.canonical == b.canonical and a.scale == b.scale
    assert [tuple(x[:4]) for x in a.in1 + a.in2 + a.out] == [tuple(x[:4]) for x in b.in1 + b.in2 + b.out]
    assert a.paths == b.paths and a.groups == b.groups and a.body_keys == b.body_keys
    assert all(torch.allclose(x, y, rtol=0, atol=1e-15) for x, y in zip(a.bodies, b.bodies))


def test_problem_string_round_trip():
    """``ir.problem`` is self-describing: ``decode_problem`` rebuilds the IR (bodies from their o3 / o3xo3 keys, block
    irreps from their labels) and checks it against the key; about 2 KB for a SpinGNN layer."""
    from te3nn.o3 import DecoupledTensorProduct, DIrreps

    ir = lower_tensor_product(_spingnn_tp(1)).with_scale(0.25)
    problem = ir.problem
    assert problem.startswith(kir.PROBLEM_PREFIX + ir.key + ":") and len(problem) < 2500 and problem is ir.problem
    assert kir.problem_key(problem) == kir.problem_key(ir.key) == ir.key
    rebuilt = kir.decode_problem(problem)
    _assert_same_ir(rebuilt, ir)
    assert rebuilt.problem == problem and [b.ir for b in rebuilt.in1] == [b.ir for b in ir.in1]
    assert erase_labels(rebuilt) == erase_labels(ir)
    node, edge = DIrreps("2x0e|0e + 2x1o|1o"), DIrreps("0e|0e + 1o|1o")
    ins = [(0, 0, 0, "uvu", True), (1, 1, 0, "uvu", True), (0, 1, 1, "uvu", True)]
    dtp = DecoupledTensorProduct(node, edge, DIrreps("2x0e|0e + 2x1o|1o"), ins, shared_weights=False, internal_weights=False)
    dir_ = lower_tensor_product(dtp)
    _assert_same_ir(kir.decode_problem(dir_.problem), dir_)
    assert kir.decode_problem(dir_.problem).in1[1].ir == node[1][1]
    # arbitrary labels (quotes, separators) round-trip; they are kept as strings without an irrep object
    labels = (["a'b", 'c"d'], ["e:f\\n"], ["(g,h)", "i|j"])
    paths = [(0, 0, 0, "uvu", True, 0.5), (1, 0, 1, "uvu", True, 2.0)]
    odd = lower_problem("2x0ee + 2x1oe", "1x1oe", "2x1oe + 2x0ee", paths, o3_body, o3_body_key, labels=labels)
    back = kir.decode_problem(odd.problem)
    _assert_same_ir(back, odd)
    assert back.labels == odd.labels and back.in1[0].ir is None


def test_problem_string_rejections():
    ir = lower_tensor_product(_spingnn_tp(0, num_features=1, lmax=1))
    prefix, payload = ir.problem.rsplit(":", 1)
    with pytest.raises(ValueError, match="self-describing"):
        kir.decode_problem(ir.key)
    with pytest.raises(ValueError, match="does not match its key"):
        kir.decode_problem(prefix.replace(ir.key, "0" * 64) + ":" + payload)
    with pytest.raises(ValueError, match="payload"):
        kir.decode_problem(prefix + ":" + payload[:-8])
    other_version = ir.canonical.replace(kir.IR_VERSION, "te3nn.kernels.ir/0", 1)
    import base64
    import zlib

    forged = base64.urlsafe_b64encode(zlib.compress(other_version.encode())).decode()
    forged_key = hashlib.sha256(other_version.encode()).hexdigest()
    with pytest.raises(ValueError, match="IR version"):
        kir.decode_problem(kir.PROBLEM_PREFIX + forged_key + ":" + forged)
    # bodies of a custom key_fn cannot be rebuilt from their keys
    custom = lower_problem(*kron_problem(), kron_body, lambda *irs: ("custom",) + tuple(tuple(i) for i in irs))
    with pytest.raises(ValueError, match="cannot rebuild"):
        kir.decode_problem(custom.problem)
    # pickles from before the cached sizes still work
    state = dict(ir.__dict__)
    state.pop("_dims")
    old = kir.TPProblemIR.__new__(kir.TPProblemIR)
    old.__setstate__(state)
    assert (old.dim_in1, old.dim_in2, old.dim_out) == (ir.dim_in1, ir.dim_in2, ir.dim_out)


def _forge(text):
    """A well-formed problem string for an arbitrary canonical text (key = its sha256)."""
    import base64
    import zlib

    payload = base64.urlsafe_b64encode(zlib.compress(text.encode("utf-8"))).decode("ascii")
    return kir.PROBLEM_PREFIX + hashlib.sha256(text.encode("utf-8")).hexdigest() + ":" + payload


def test_problem_string_resource_bounds(monkeypatch):
    """Decoding is bounded (decompressed size, body degrees) and malformed contents raise `ValueError` only."""
    ir = lower_tensor_product(_spingnn_tp(1, num_features=1, lmax=2))
    lines = ir.canonical.split("\n")
    assert kir.decode_problem(_forge(ir.canonical)).key == ir.key
    with monkeypatch.context() as m:
        m.setattr(kir, "MAX_PROBLEM_TEXT", len(ir.canonical) - 1)
        with pytest.raises(ValueError, match="decompresses to more than"):
            kir.decode_problem(ir.problem)
    with monkeypatch.context() as m:
        m.setattr(kir, "MAX_BODY_DEGREE", 1)  # the problem has l = 2 bodies
        with pytest.raises(ValueError, match="degrees <= 1"):
            kir.decode_problem(ir.problem)
    first_path = next(i for i, line in enumerate(lines) if line.startswith("path:"))
    forged = {
        "nested": lines[:1] + ["bodies:" + "(" * 20000 + ")" * 20000] + lines[1:],
        "missing field": [line for line in lines if not line.startswith("in1:")],
        "path index": lines[:first_path] + ["path:(i999,i0,i0,s'uvu',T,f0x1.0p+0,i0)"] + lines[first_path + 1 :],
        "negative index": lines[:first_path] + ["path:(i-1,i0,i0,s'uvu',T,f0x1.0p+0,i0)"] + lines[first_path + 1 :],
        "mode": lines[:first_path] + [lines[first_path].replace("s'uvu'", "s'uvw'")] + lines[first_path + 1 :],
        "short path": lines[:first_path] + ["path:(i0,i0)"] + lines[first_path + 1 :],
    }
    for name, rows in forged.items():
        with pytest.raises(ValueError):
            kir.decode_problem(_forge("\n".join(rows)))


def _bomb(degree=12, count=4):
    """The canonical text of a problem without paths that lists ``count`` distinct o3xo3 bodies of ``degree``."""
    c = kir._canonical
    keys = [("o3xo3", (degree, degree, degree - i % 2 * 2), (degree, degree, degree - (i // 2) % 2 * 2)) for i in range(count)]
    blocks = c([(1, 1, "0e")])
    return "\n".join(
        [kir.IR_VERSION, "scale:" + c(1.0), "in1:" + blocks, "in2:" + blocks, "out:" + blocks, "bodies:" + c(keys)]
    )


def _full_decoupled_problem(lmax, lam_max):
    """Every O(3) x O(3) path with ``l <= lmax`` and ``lam <= lam_max`` (one channel per irrep): the largest body table
    a decoupled problem of these degrees can have."""
    from te3nn.o3._decoupled import DIrrep, decoupled_body_key, decoupled_clebsch_gordan

    irreps = [(1, DIrrep(l, (-1) ** l, lam, (-1) ** lam)) for l in range(lmax + 1) for lam in range(lam_max + 1)]

    def triangle(a, b, c):
        return abs(a - b) <= c <= a + b

    paths = [
        (i, j, k, "uvu", True, 1.0)
        for i, (_, a) in enumerate(irreps)
        for j, (_, b) in enumerate(irreps)
        for k, (_, c) in enumerate(irreps)
        if triangle(a.l, b.l, c.l) and triangle(a.lam, b.lam, c.lam)
    ]
    labels = tuple(tuple(str(ir) for _, ir in irreps) for _ in range(3))
    return lower_problem(irreps, irreps, irreps, paths, decoupled_clebsch_gordan, decoupled_body_key, labels=labels)


def test_problem_string_is_validated_before_bodies_are_built(monkeypatch):
    """A problem string is rejected before any CG body is built: a short string listing huge bodies that no path uses
    (229 bytes used to make ``get_problem`` allocate hundreds of MB; one o3xo3 body of the allowed degree 12 has 625^3
    elements) costs nothing, and so do bodies that do not fit their blocks, repeated keys and tables over the cap."""
    from te3nn.kernels import ops

    built = []
    real = kir.body_from_key
    monkeypatch.setattr(kir, "body_from_key", lambda key: built.append(key) or real(key))
    for degree, count in ((6, 4), (12, 1)):
        problem = _forge(_bomb(degree, count))
        assert len(problem) < 300
        with pytest.raises(ValueError, match="not used by any path"):
            kir.decode_problem(problem)
        with pytest.raises(ValueError, match="not used by any path"):
            ops.get_problem(problem)  # what a te3nn::sform_* operator does with the string of a loaded program
        assert kir.problem_key(problem) not in ops._PROBLEMS
    c = kir._canonical
    head = [kir.IR_VERSION, "scale:" + c(1.0)]
    big, path = ("o3xo3", (12, 12, 12), (12, 12, 12)), "path:" + c((0, 0, 0, "uvu", True, 1.0, 0))
    blocks = ["%s:%s" % (name, c([(1, 625, "x")])) for name in ("in1", "in2", "out")]
    with pytest.raises(ValueError, match="MAX_BODY_ELEMENTS"):  # used and fitting its blocks, but 2.4e8 elements
        kir.decode_problem(_forge("\n".join(head + blocks + ["bodies:" + c([big]), path])))
    small = ["%s:%s" % (name, c([(1, 3, "1o")])) for name in ("in1", "in2", "out")]
    with pytest.raises(ValueError, match="does not fit its blocks"):
        kir.decode_problem(_forge("\n".join(head + small + ["bodies:" + c([big]), path])))
    twice = ["bodies:" + c([("o3", 1, 1, 1), ("o3", 1, 1, 1)]), path, path.replace(",i0)", ",i1)")]
    with pytest.raises(ValueError, match="listed twice"):
        kir.decode_problem(_forge("\n".join(head + small + twice)))
    with pytest.raises(ValueError, match="triangle"):
        kir.decode_problem(_forge("\n".join(head + small + ["bodies:" + c([("o3", 1, 1, 3)]), path])))
    with pytest.raises(ValueError, match="invalid body table"):
        kir.decode_problem(_forge("\n".join(head + small + ["bodies:i3", path])))
    assert built == []  # nothing was built for any of them
    ok = kir.decode_problem(_forge("\n".join(head + small + ["bodies:" + c([("o3", 1, 1, 1)]), path])))
    assert built == [("o3", 1, 1, 1)] and tuple(ok.bodies[0].shape) == (3, 3, 3)
    # the cap counts the whole table, and is checked before anything is built
    ir = lower_tensor_product(_spingnn_tp(1, num_features=1, lmax=2))
    elements = sum(b.numel() for b in ir.bodies)
    built.clear()
    monkeypatch.setattr(kir, "MAX_BODY_ELEMENTS", elements)
    assert kir.decode_problem(ir.problem).key == ir.key and len(built) == len(ir.bodies)
    built.clear()
    monkeypatch.setattr(kir, "MAX_BODY_ELEMENTS", elements - 1)
    with pytest.raises(ValueError, match="MAX_BODY_ELEMENTS"):
        kir.decode_problem(ir.problem)
    assert built == []


def test_body_shape_from_key():
    assert kir.body_shape_from_key(("o3", 1, 2, 3)) == (3, 5, 7)
    assert kir.body_shape_from_key(("o3xo3", (1, 2, 3), (2, 1, 1))) == (15, 15, 21)
    for key in (("o3", 1, 2, 3), ("o3", 0, 0, 0), ("o3xo3", (1, 2, 3), (2, 1, 1)), ("o3xo3", (0, 3, 3), (2, 2, 0))):
        assert tuple(kir.body_from_key(key).shape) == kir.body_shape_from_key(key)
    bad = [("o3", 1, 1, 3), ("o3", 1, 1), ("o3", 1, 1, True), ("o3", 1, 1, 1.0), ("o3", -1, 1, 1), ("custom", 1, 1, 1)]
    bad += [("o3", 13, 13, 0), ("o3xo3", (1, 1, 1), (1, 1, 3)), ("o3xo3", (1, 1, 1)), ("o3xo3", [1, 1, 1], (1, 1, 1)), None]
    for key in bad:
        with pytest.raises(ValueError, match="cannot rebuild"):
            kir.body_shape_from_key(key)
        with pytest.raises(ValueError, match="cannot rebuild"):
            kir.body_from_key(key)


def test_largest_decoupled_problem_decodes():
    """`MAX_BODY_ELEMENTS` comfortably admits real problems: the complete O(3) x O(3) problem with l <= 3 and
    lam <= 2 (510 bodies, 2.1e6 elements, bodies up to 35 x 35 x 35) uses about an eighth of it and decodes."""
    ir = _full_decoupled_problem(3, 2)
    elements = sum(b.numel() for b in ir.bodies)
    assert (ir.num_paths, len(ir.bodies), elements) == (510, 510, 2113140)
    assert max(tuple(b.shape) for b in ir.bodies) == (35, 35, 35) and 7 * elements <= kir.MAX_BODY_ELEMENTS
    rebuilt = kir.decode_problem(ir.problem)
    _assert_same_ir(rebuilt, ir)
    assert all(torch.equal(a, b) for a, b in zip(rebuilt.bodies, ir.bodies))
    assert kir.is_self_describing(rebuilt) and not kir.is_self_describing(ir)  # (lowered with lower_problem: not marked)
    # every O(3) body up to the largest degree a string may name fits as well
    degrees = range(kir.MAX_BODY_DEGREE + 1)
    o3_elements = sum(
        (2 * a + 1) * (2 * b + 1) * (2 * c + 1) for a in degrees for b in degrees for c in degrees if abs(a - b) <= c <= a + b
    )
    assert o3_elements == 4024735 and o3_elements <= kir.MAX_BODY_ELEMENTS


def test_is_self_describing_and_base_key():
    """Problems lowered from the front ends (and decoded ones) are rebuilt by their strings; a custom body protocol is
    not, whatever its keys look like. ``base_key`` identifies a problem up to its scale."""
    ir = lower_tensor_product(_spingnn_tp(0, num_features=1, lmax=1))
    scaled = ir.with_scale(0.5)
    assert kir.is_self_describing(ir) and kir.is_self_describing(scaled) and kir.is_self_describing(scaled.with_scale(3.0))
    assert kir.is_self_describing(pickle.loads(pickle.dumps(scaled))) and kir.is_self_describing(
        kir.decode_problem(ir.problem)
    )
    assert all(a is b for a, b in zip(scaled.bodies, ir.bodies))  # a rescaled problem shares the bodies of its base
    same_keys = lower_problem("2x0ee + 2x1oe", "1x1oe", "2x1oe", [(0, 0, 0, "uvu", True, 1.0)], o3_body, o3_body_key)
    assert not kir.is_self_describing(same_keys) and not kir.is_self_describing(same_keys.with_scale(2.0))
    custom = lower_problem(*kron_problem(), kron_body, kron_key)
    assert not kir.is_self_describing(custom)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(kir, "MAX_BODY_DEGREE", 0)  # (as for a problem with l > MAX_BODY_DEGREE: its string cannot rebuild it)
        assert not kir.is_self_describing(ir)
    assert ir.base_key == ir.key and scaled.base_key == ir.key != scaled.key
    assert scaled.with_scale(-4.0).base_key == ir.key and scaled.with_scale(2.0) == ir  # (0.5 * 2 == 1)
    assert pickle.loads(pickle.dumps(scaled)).base_key == ir.key
    other = lower_tensor_product(_spingnn_tp(0, num_features=2, lmax=1))
    assert other.with_scale(0.5).base_key == other.key != ir.key
