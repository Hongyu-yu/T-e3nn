"""Shared end-to-end MLIP experiment settings and result writing."""

import itertools
import json
import os


MODELS = ("o3-l2", "o3-l3", "soc-l2", "hybrid-lambda1", "hybrid-lambda2")
GRAPHS = ("spingnn-3408", "omat-768")
DTYPE_NAMES = ("fp32", "fp64")
TOLERANCES = {"fp32": (1.3e-6, 1e-5), "fp64": (1e-9, 1e-10)}
CELLS = list(itertools.product(MODELS, GRAPHS, DTYPE_NAMES))
MODES = ("inference", "forces", "force_training")
SEED = 37113
SPECIES = 4


def variants(model):
    if model.startswith("hybrid"):
        arms = ("codegen", "folded", "kron", "factorized-dual")
        return arms + ("kron-m4", "dual-m4") if model.endswith("2") else arms
    return ("codegen", "triton", "luna", "oeq")


def write_json(path, data):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
