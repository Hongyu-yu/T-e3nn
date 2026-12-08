#!/usr/bin/env python3
"""Create and verify framework-neutral, CPU-only O(3) convolution fixtures."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import inspect
import json
import os
import re
import tempfile
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]


def _ensure_local_repo_path():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

GRADIENT_KEYS = ("g", "rx", "ry", "rw", "sx", "sy", "sw", "sg")


def tensor_sha256(tensor):
    import torch

    value = tensor.detach().cpu().contiguous()
    header = json.dumps({"dtype": str(value.dtype), "shape": list(value.shape)}, sort_keys=True).encode()
    digest = hashlib.sha256(header)
    digest.update(value.numpy())
    return digest.hexdigest()


def graph_sha256(src, dst):
    import torch

    src = src.detach().cpu().to(torch.int64).contiguous()
    dst = dst.detach().cpu().to(torch.int64).contiguous()
    digest = hashlib.sha256()
    digest.update(src.numpy().astype("<i8", copy=False).tobytes())
    digest.update(dst.numpy().astype("<i8", copy=False).tobytes())
    return digest.hexdigest()


def ordinary_o3_irreps(irreps):
    return [[int(mul), [int(ir.l), int(ir.p)]] for mul, ir in irreps]


def sender_perm(src, dst, num_nodes):
    import torch

    return torch.argsort(src.detach().cpu().to(torch.int64) * num_nodes + dst.detach().cpu().to(torch.int64), stable=True)


def validate_graph(src, dst, expected_sender_perm=None):
    src_list = src.detach().cpu().tolist()
    dst_list = dst.detach().cpu().tolist()
    edges = list(zip(dst_list, src_list))
    if edges != sorted(edges):
        raise ValueError("graph edges must be sorted by (dst, src)")
    counts = Counter(edges)
    for (target, source), multiplicity in counts.items():
        if counts[(source, target)] != multiplicity:
            raise ValueError("reverse-edge multiplicity mismatch for ({}, {})".format(target, source))
    if expected_sender_perm is not None:
        expected = sender_perm(src, dst, max(src_list + dst_list, default=0) + 1)
        if not torch_equal(expected, expected_sender_perm):
            raise ValueError("OEq sender_perm does not match the stable transposed edge order")


def torch_equal(left, right):
    import torch

    return torch.equal(left, right.detach().cpu())


def problem_digest(problem):
    return hashlib.sha256(json.dumps(problem, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fixture_identity(fixture):
    return problem_digest({name: fixture[name] for name in
                           ("case", "dtype", "seed", "graph_name", "graph_sha256", "tensor_sha256",
                            "problem", "reference_sha256", "reference_device", "reference_gpu_uuid")})


def order_ref_sha256(reference_hashes, order):
    names = ["o{}_{}".format(order, i) for i in range((1, 3, 4, 7)[order])]
    return problem_digest([(name, reference_hashes[name]) for name in names])


def validate_fixture(fixture, o3=None):
    if fixture.get("schema") != "neutral-o3-conv-fixture-v2":
        raise ValueError("unsupported fixture schema")
    case = fixture.get("case")
    dtype = fixture.get("dtype")
    graph_name = fixture.get("graph_name")
    if (case not in {*(f"C{i}" for i in range(1, 9)), "SOC_L1_U16_l2", "SOC_L1_U16_l3"}
            or dtype not in ("float32", "float64")
            or graph_name not in ("omat-448", "omat-768", "spingnn-3408", "tiny-8", "acc-32")):
        raise ValueError("fixture case, dtype, or graph identity is invalid")
    if type(fixture.get("seed")) is not int:
        raise ValueError("fixture seed is missing")
    tensors = fixture["tensors"]
    missing = {"x", "y", "w", *GRADIENT_KEYS} - tensors.keys()
    if missing or set(tensors) != {"x", "y", "w", *GRADIENT_KEYS}:
        raise ValueError("fixture is missing tensors: {}".format(sorted(missing)))
    graph = fixture["graph"]
    src, dst = graph["src"], graph["dst"]
    num_nodes = graph.get("num_nodes")
    if not isinstance(num_nodes, int) or num_nodes <= 0 or src.ndim != 1 or dst.shape != src.shape:
        raise ValueError("fixture graph shape or node count is invalid")
    if src.numel() and (int(src.min()) < 0 or int(dst.min()) < 0 or int(src.max()) >= num_nodes or int(dst.max()) >= num_nodes):
        raise ValueError("fixture graph contains an out-of-range endpoint")
    import torch
    permutation = graph.get("sender_perm")
    if (not isinstance(permutation, torch.Tensor) or permutation.dtype != torch.int64
            or src.dtype != torch.int64 or dst.dtype != torch.int64):
        raise ValueError("graph requires int64 src, dst and sender_perm")
    validate_graph(src, dst, permutation)
    if fixture.get("reference_device") not in ("cpu", "cuda") or (
        fixture["reference_device"] == "cuda") != bool(fixture.get("reference_gpu_uuid")):
        raise ValueError("invalid FP64 reference device identity")
    actual = {name: tensor_sha256(value) for name, value in tensors.items()}
    if actual != fixture["tensor_sha256"]:
        raise ValueError("fixture tensor SHA256 mismatch")
    import torch

    expected_dtype = torch.float32 if dtype == "float32" else torch.float64
    if any(value.dtype != expected_dtype for value in tensors.values()):
        raise ValueError("fixture input tensor dtype does not match the declared dtype")
    generator = torch.Generator().manual_seed(fixture["seed"])
    seeded_x = (torch.randn(tensors["x"].shape, generator=generator, dtype=torch.float64) / 4).to(expected_dtype)
    if not torch.equal(seeded_x, tensors["x"]):
        raise ValueError("seed does not reproduce x")
    digest = graph_sha256(fixture["graph"]["src"], fixture["graph"]["dst"])
    if digest != fixture["graph_sha256"]:
        raise ValueError("fixture graph SHA256 mismatch")
    reference_hashes = {name: tensor_sha256(value) for name, value in fixture["references"].items()}
    if reference_hashes != fixture["reference_sha256"]:
        raise ValueError("fixture reference SHA256 mismatch")
    if any(value.dtype != torch.float64 for value in fixture["references"].values()):
        raise ValueError("fixture reference tensors must be FP64")
    problem = fixture.get("problem", {})
    required_problem = ("irreps_in1", "irreps_in2", "irreps_out", "irreps_in1_o3", "irreps_in2_o3", "irreps_out_o3", "raw_instructions",
                        "instructions", "weight_numel", "shared_weights", "internal_weights",
                        "irrep_normalization", "path_normalization", "_optimize_einsums")
    if any(name not in problem for name in required_problem):
        raise ValueError("fixture is missing problem identity fields")
    if (problem["irrep_normalization"], problem["path_normalization"]) != ("component", "element"):
        raise ValueError("unexpected normalization")
    if fixture.get("problem_identity_sha256") != fixture_identity(fixture):
        raise ValueError("fixture identity mismatch")
    if problem["shared_weights"] is not False or problem["internal_weights"] is not False or problem["_optimize_einsums"] is not True:
        raise ValueError("fixture weight layout or TensorProduct normalization contract is unsupported")
    if not isinstance(problem["raw_instructions"], list) or not problem["raw_instructions"]:
        raise ValueError("fixture raw instructions are missing")
    time_labels = {}
    for key in ("irreps_in1", "irreps_in2", "irreps_out"):
        blocks = []
        time_labels[key] = []
        for term in problem[key].split("+"):
            match = re.fullmatch(r"(\d+)x(\d+)([eo])([eo])", term)
            if not match:
                raise ValueError(f"invalid labeled {key} block: {term}")
            mul, degree, parity, time_parity = match.groups()
            blocks.append([int(mul), [int(degree), 1 if parity == "e" else -1]])
            time_labels[key].append(1 if time_parity == "e" else -1)
        if blocks != problem[key + "_o3"]:
            raise ValueError(f"{key} text differs from its unmerged O(3) blocks")
    for i, j, k, *_ in problem["raw_instructions"]:
        if time_labels["irreps_in1"][i] * time_labels["irreps_in2"][j] != time_labels["irreps_out"][k]:
            raise ValueError("instruction violates the labeled time-reversal selection rule")
    previous_dtype = None
    try:
        import torch

        if o3 is None:
            try:
                from te3nn import o3
            except ImportError:
                from e3nn import o3

        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        irreps = [o3.Irreps([(int(mul), tuple(ir)) for mul, ir in problem[key]])
                  for key in ("irreps_in1_o3", "irreps_in2_o3", "irreps_out_o3")]
        # Replay the builder's codegen reference; upstream 0.5.0 has no backend selector.
        backend = {"backend": "codegen"} if "backend" in inspect.signature(o3.TensorProduct).parameters else {}
        normalized = o3.TensorProduct(*irreps, [tuple(ins) for ins in problem["raw_instructions"]],
                                      shared_weights=False, internal_weights=False,
                                      irrep_normalization=problem["irrep_normalization"],
                                      path_normalization=problem["path_normalization"],
                                      _optimize_einsums=True, **backend)
        actual_instructions = [list(ins[:5]) + list(ins[5:]) for ins in normalized.instructions]
        if actual_instructions != problem["instructions"]:
            raise ValueError("normalized instructions do not match raw instructions")
        if int(normalized.weight_numel) != problem["weight_numel"]:
            raise ValueError("fixture weight_numel does not match normalized instructions")
        expected_dimensions = (irreps[0].dim, irreps[1].dim, irreps[2].dim, int(normalized.weight_numel))
        x, y, w, g = (tensors[key] for key in ("x", "y", "w", "g"))
        if x.shape != (num_nodes, expected_dimensions[0]) or y.shape != (src.numel(), expected_dimensions[1]):
            raise ValueError("fixture x/y shapes do not match its irreps and graph")
        if w.shape != (src.numel(), expected_dimensions[3]) or g.shape != (num_nodes, expected_dimensions[2]):
            raise ValueError("fixture w/g shapes do not match its normalized problem")
        expected_shapes = {
            "rx": (num_nodes, expected_dimensions[0]), "ry": (src.numel(), expected_dimensions[1]),
            "rw": (src.numel(), expected_dimensions[3]), "sx": (num_nodes, expected_dimensions[0]),
            "sy": (src.numel(), expected_dimensions[1]), "sw": (src.numel(), expected_dimensions[3]),
            "sg": (num_nodes, expected_dimensions[2]),
        }
        if any(tuple(tensors[name].shape) != shape for name, shape in expected_shapes.items()):
            raise ValueError("fixture higher-order cotangent tensor shapes are invalid")
        expected_ref_names = {"o0_0", "o1_0", "o1_1", "o1_2", "o2_0", "o2_1", "o2_2", "o2_3"}
        expected_ref_names.update("o3_{}".format(index) for index in range(7))
        if set(fixture["references"]) != expected_ref_names:
            raise ValueError("fixture reference chain is incomplete")
        expected_keys = (("g",), ("x", "y", "w"), ("g", "x", "y", "w"),
                         ("g", "x", "y", "w", "rx", "ry", "rw"))
        for level, names in enumerate(expected_keys):
            for index, key in enumerate(names):
                if fixture["references"][f"o{level}_{index}"].shape != tensors[key].shape:
                    raise ValueError("incorrect reference shape")
        if fixture["reference_device"] == "cpu" and graph_name in ("acc-32", "tiny-8"):
            reference_inputs = {name: value.double() for name, value in tensors.items()}
            reproduced = reference_chain(normalized.double(), {"src": src.cpu(), "dst": dst.cpu(),
                                                               "num_nodes": num_nodes}, reference_inputs)
            reproduced_tensors = {"{}_{}".format(order, index): value
                                  for order, values in reproduced.items()
                                  for index, value in enumerate(values)}
            if set(reproduced_tensors) != set(fixture["references"]):
                raise ValueError("fixture reference output labels do not match recomputed orders")
            for name, value in reproduced_tensors.items():
                if not torch.allclose(value.cpu(), fixture["references"][name].cpu(), rtol=0, atol=1e-13):
                    raise ValueError("fixture reference tensor {} does not reproduce".format(name))
        if fixture.get("reference_binding") != {
            "source": fixture["reference_device"] + "-fp64-unmerged-o3-tensorproduct-index_add",
            "problem_identity_sha256": fixture["problem_identity_sha256"],
            "graph_sha256": fixture["graph_sha256"],
            "reference_sha256": fixture["reference_sha256"],
        }:
            raise ValueError("fixture reference binding does not match its problem, graph, and tensors")
    finally:
        if previous_dtype is not None:
            torch.set_default_dtype(previous_dtype)
    return True


def reference_chain(tp, graph, tensors):
    import torch

    source, target = graph["src"], graph["dst"]
    count = graph["num_nodes"]

    def apply(x, y, w):
        edge = tp(x[source], y, w)
        return edge.new_zeros((count, edge.shape[-1])).index_add(0, target, edge)

    outputs = {}
    for order in range(4):
        x, y, w = (tensors[key].detach().requires_grad_(True) for key in ("x", "y", "w"))
        if order == 0:
            outputs["o0"] = (apply(x, y, w).detach().contiguous(),)
            continue
        g = tensors["g"].detach().requires_grad_(order >= 2)
        first = torch.autograd.grad(apply(x, y, w), (x, y, w), grad_outputs=g, create_graph=order >= 2)
        if order == 1:
            outputs["o1"] = tuple(item.detach().contiguous() for item in first)
            continue
        rx, ry, rw = (tensors[key].detach().requires_grad_(order >= 3) for key in ("rx", "ry", "rw"))
        second = torch.autograd.grad(first, (g, x, y, w), grad_outputs=(rx, ry, rw), create_graph=order >= 3)
        if order == 2:
            outputs["o2"] = tuple(item.detach().contiguous() for item in second)
            continue
        sx, sy, sw, sg = (tensors[key].detach() for key in ("sx", "sy", "sw", "sg"))
        third = torch.autograd.grad(second, (g, x, y, w, rx, ry, rw), grad_outputs=(sg, sx, sy, sw))
        outputs["o3"] = tuple(item.detach().contiguous() for item in third)
    return {"o{}".format(order): values for order, values in enumerate(outputs.values())}


def frozen_reference(tp, src, dst, num_nodes, tensors, device):
    """All adjoints are sums of independent edge contributions at fixed cotangents."""
    import torch

    tp = tp.to(device=device, dtype=torch.float64)
    keys = (("g",), ("x", "y", "w"), ("g", "x", "y", "w"), ("g", "x", "y", "w", "rx", "ry", "rw"))
    node_keys = {"x", "g", "rx", "sx", "sg"}
    result = {f"o{k}_{i}": torch.zeros_like(tensors[name], dtype=torch.float64)
              for k, names in enumerate(keys) for i, name in enumerate(names)}
    for start in range(0, src.numel(), 512):
        edges = slice(start, start + 512)
        chunk = {name: (value if name in node_keys else value[edges]).to(device=device, dtype=torch.float64)
                 for name, value in tensors.items()}
        graph = {"src": src[edges].to(device), "dst": dst[edges].to(device), "num_nodes": num_nodes}
        for order, outputs in reference_chain(tp, graph, chunk).items():
            for i, value in enumerate(outputs):
                target = result[f"{order}_{i}"]
                if keys[int(order[1:])][i] in node_keys:
                    target.add_(value.cpu())
                else:
                    target[edges].copy_(value.cpu())
    return result


def build_fixture(case, graph_name, dtype_name, seed=20261128, reference_device="cpu"):
    import torch

    _ensure_local_repo_path()
    torch.serialization.add_safe_globals([slice])
    from te3nn import o3

    from benchmarks.h100_suite.run_w4c_bench import build_case_spec, build_or_load_graph

    dtype = getattr(torch, dtype_name)
    irreps_in1, irreps_in2, irreps_out, raw_instructions = build_case_spec(case)
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        tp = o3.TensorProduct(
            irreps_in1,
            irreps_in2,
            irreps_out,
            raw_instructions,
            shared_weights=False,
            internal_weights=False,
            irrep_normalization="component",
            path_normalization="element",
            backend="codegen",
            _optimize_einsums=True,
        )
    finally:
        torch.set_default_dtype(previous_dtype)
    graph = build_or_load_graph(graph_name, "/tmp/neutral_fixture_graphs")
    src, dst = graph["src"].cpu().to(torch.int64), graph["dst"].cpu().to(torch.int64)
    validate_graph(src, dst)
    permutation = sender_perm(src, dst, int(graph["num_nodes"]))
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def random(shape):
        return (torch.randn(shape, generator=generator, dtype=torch.float64) / 4).to(dtype).contiguous()

    num_nodes, num_edges = int(graph["num_nodes"]), int(src.numel())
    dim_in1, dim_in2, dim_out = irreps_in1.dim, irreps_in2.dim, irreps_out.dim
    tensors = {
        "x": random((num_nodes, dim_in1)),
        "y": random((num_edges, dim_in2)),
        "w": random((num_edges, tp.weight_numel)),
        "g": random((num_nodes, dim_out)),
        "rx": random((num_nodes, dim_in1)),
        "ry": random((num_edges, dim_in2)),
        "rw": random((num_edges, tp.weight_numel)),
        "sx": random((num_nodes, dim_in1)),
        "sy": random((num_edges, dim_in2)),
        "sw": random((num_edges, tp.weight_numel)),
        "sg": random((num_nodes, dim_out)),
    }
    if reference_device == "cuda":
        torch.cuda.set_device(0)
        if torch.cuda.memory_allocated() or torch.cuda.memory_reserved():
            raise RuntimeError("reference worker requires a fresh allocator")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
    references = frozen_reference(tp, src, dst, num_nodes, tensors, reference_device)
    normalized_instructions = [list(map(int, ins[:3])) + [str(ins[3]), bool(ins[4])] + list(ins[5:]) for ins in tp.instructions]
    fixture = {
        "schema": "neutral-o3-conv-fixture-v2",
        "case": case,
        "graph_name": graph_name,
        "dtype": dtype_name,
        "seed": seed,
        "graph": {"src": src, "dst": dst, "sender_perm": permutation, "num_nodes": num_nodes},
        "graph_sha256": graph_sha256(src, dst),
        "tensors": tensors,
        "tensor_sha256": {name: tensor_sha256(value) for name, value in tensors.items()},
        "references": references,
        "reference_sha256": {name: tensor_sha256(value) for name, value in references.items()},
        "problem": {
            "irreps_in1": str(tp.irreps_in1),
            "irreps_in2": str(tp.irreps_in2),
            "irreps_out": str(tp.irreps_out),
            "irreps_in1_o3": ordinary_o3_irreps(tp.irreps_in1),
            "irreps_in2_o3": ordinary_o3_irreps(tp.irreps_in2),
            "irreps_out_o3": ordinary_o3_irreps(tp.irreps_out),
            "raw_instructions": [list(ins[:5]) for ins in raw_instructions],
            "instructions": normalized_instructions,
            "weight_numel": int(tp.weight_numel),
            "shared_weights": False,
            "internal_weights": False,
            "irrep_normalization": "component",
            "path_normalization": "element",
            "_optimize_einsums": True,
        },
    }
    fixture["reference_device"] = reference_device
    fixture["reference_gpu_uuid"] = str(torch.cuda.get_device_properties(0).uuid) if reference_device == "cuda" else None
    fixture["problem_identity_sha256"] = fixture_identity(fixture)
    fixture["reference_binding"] = {
        "source": fixture["reference_device"] + "-fp64-unmerged-o3-tensorproduct-index_add",
        "problem_identity_sha256": fixture["problem_identity_sha256"],
        "graph_sha256": fixture["graph_sha256"],
        "reference_sha256": fixture["reference_sha256"],
    }
    validate_fixture(fixture)
    return fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="C1")
    parser.add_argument("--graph", default="tiny-8")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--reference-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-case-graph-dtype", nargs=3)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--cpu-self-test", action="store_true")
    args = parser.parse_args()
    import torch

    if args.verify:
        with torch.serialization.safe_globals([slice]):
            fixture = torch.load(args.verify, map_location="cpu", weights_only=True)
        validate_fixture(fixture)
        if args.verify_case_graph_dtype:
            expected = args.verify_case_graph_dtype
            if expected != [fixture[key] for key in ("case", "graph_name", "dtype")]:
                raise ValueError("cached fixture belongs to another workload")
            from run_w4c_bench import build_case_spec, build_or_load_graph
            problem = build_case_spec(expected[0])
            graph = build_or_load_graph(expected[1], "/tmp/neutral_fixture_graphs")
            if graph_sha256(graph["src"], graph["dst"]) != fixture["graph_sha256"]:
                raise ValueError("cached graph differs from the selected benchmark graph")
            if ([str(item) for item in problem[:3]] != [fixture["problem"][key] for key in ("irreps_in1","irreps_in2","irreps_out")]
                    or [list(ins) for ins in problem[3]] != fixture["problem"]["raw_instructions"]):
                raise ValueError("cached fixture differs from selected case")
        if args.reference_device == "cuda" and fixture["reference_gpu_uuid"] != str(torch.cuda.get_device_properties(0).uuid):
            raise ValueError("frozen reference was generated on a different GPU")
        print(json.dumps({"status": "PASS", "graph_sha256": fixture["graph_sha256"]}))
        return
    if args.self_test or args.cpu_self_test:
        fixture = build_fixture("C1", "tiny-8", "float64", args.seed)
        if len(fixture["references"]) != 15:
            raise AssertionError("expected o0-o3 reference tensor chain")
        print(json.dumps({"status": "PASS", "references": len(fixture["references"]),
                          "graph_sha256": fixture["graph_sha256"]}))
        return
    if args.output is None:
        parser.error("--output is required when generating a fixture")
    fixture = build_fixture(args.case, args.graph, args.dtype, args.seed, args.reference_device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        tmp = Path(folder) / "fixture.pt"
        torch.save(fixture, tmp)
        with open(tmp, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(tmp, args.output)
    print(json.dumps({"status": "PASS", "output": str(args.output), "graph_sha256": fixture["graph_sha256"]}))


if __name__ == "__main__":
    main()
