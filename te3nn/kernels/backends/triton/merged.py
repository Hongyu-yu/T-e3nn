r"""Cross-group merged launches of the Triton S-form kernels: one output-stationary kernel per *target class*.

**Target classes.** The operators write target blocks: output blocks (``A``), in1 blocks (``B``) and in2 blocks (the edge
kernel ``CD``; its ``dw`` columns belong to the in2 block of their path). The groups of an IR are partitioned per
operator by the degree of the block their paths write: ``A`` by ``l3``, ``B`` by ``l1`` and ``CD`` by ``l2`` for
``(l, p, t)`` problems, by ``(l, lam)`` for O(3) x O(3) problems, and by the target dimension for other CG bodies; the
classes of ``A`` and ``B`` are split by the channel count ``U`` as well (a class of ``CD`` may mix channel counts, each
group keeps its own). All writers of a target block share its degree, so every target block belongs to exactly one
class and is written by no other launch: a merged kernel needs no zero-filled output, no load + add + store and no
atomics.

**Kernels.** The merged kernel of a class (`te3nn.kernels.backends.triton.codegen.generate_merged_source`) has one program
per target block (times node or edge tile and channel block, as the per-group kernels); it runs the groups of the class
in a static chain, in group order, each over its paths into the program's target (a range of the class table, empty for
the groups that do not write that target), with accumulators shared by all groups and a single store. The order of the
contributions is fixed, so results are bitwise deterministic. They are bitwise those of the per-group launches for
targets written by one group, and agree to rounding (another order of the floating-point sum) for targets written by
several groups.

**Policy** (`MergePolicy`, `set_merge`; merging is on by default). A class of a single group launches its per-group
kernel (the same computation). A class whose CG bodies have more than ``max_nonzeros`` non-zeros in total launches one
kernel per group in group order, as before (this bounds the size, hence the compile time and the register pressure, of
a merged kernel: the SpinGNN classes, up to 260 non-zeros at ``lmax = 3``, are merged; the large Kronecker classes of the
decoupled ``lam = 2`` problems, up to 6084, are not). The policy is part of the variant string
(`te3nn.kernels.backends.triton.launch.variant`) as a ``merge=<max_nonzeros>:<digest>`` or ``merge=off`` section, the digest
covering the merged sources and their tiles, so compile caches never mix merged and per-group programs; the launch
layer takes the policy from the variant it is given (`parse_merge`), and a variant without a merge section (traced
before merging existed) runs the per-group launches it was traced with.

**Class sections** of the plan's int64 table, at offset ``SEC`` for a class of ``M`` groups and ``NT`` targets (sorted):
``[U_0 .. U_{M-1}]`` (channel count per group), the path range pointers ``[NT * M + 1]`` (target-major: the paths of
group ``i`` into target ``t`` are ``paths[ptr[t * M + i] : ptr[t * M + i + 1]]``, in group order), the target block
offsets ``[NT]`` and the path indices. The sections of all classes are always built, whatever the policy.

**Tiles.** A merged kernel takes the tiles of its class's *envelope* body (`envelope`): the largest dimensions of the
class and the non-zeros of its largest body (its register use is that of its largest group: the groups' sections run one
after the other), with ``U`` the class's (largest) channel count.
"""
import hashlib
import threading
from typing import Dict, List, NamedTuple, Optional, Tuple

import torch

from ...ir import TPProblemIR, problem_key
from . import arch, codegen, static_node

__all__ = [
    "DEFAULT_MAX_NONZEROS",
    "MergePolicy",
    "set_merge",
    "get_merge",
    "parse_merge",
    "MergedClass",
    "target_signature",
    "plan_classes",
    "merged_classes",
    "launch_units",
    "zero_fill",
    "envelope",
    "variant_part",
    "launch_counts",
]

DEFAULT_MAX_NONZEROS = 512
KINDS = ("a", "b", "c")
KIND_OF = {"a": "a", "b": "b", "cd": "c"}  # operator -> kind of its target blocks
_TARGET = {"a": lambda p: p.i_out, "b": lambda p: p.i_in1, "c": lambda p: p.i_in2}
_POSITION = {"a": 2, "b": 0, "c": 1}  # position of the target block in (in1, in2, out)

_LOCK = threading.RLock()


class MergePolicy(NamedTuple):
    """Cross-group merging of the Triton launches.

    Attributes
    ----------
    enabled : bool
        one launch per target class instead of one per IR group
    max_nonzeros : int
        a class whose CG bodies have more non-zeros in total runs one launch per group
    """

    enabled: bool = True
    max_nonzeros: int = DEFAULT_MAX_NONZEROS


_POLICIES: Dict[Optional[str], MergePolicy] = {}
_PARSED: Dict[str, MergePolicy] = {}
_OFF = MergePolicy(enabled=False)


def _key_of(problem) -> Optional[str]:
    if problem is None:
        return None
    if isinstance(problem, TPProblemIR):
        return problem.key
    return problem_key(problem)


def get_merge(problem=None) -> MergePolicy:
    """Merge policy of ``problem`` (its own one if set, else the default)."""
    policy = _POLICIES.get(_key_of(problem))
    if policy is None:
        policy = _POLICIES.get(None)
    return MergePolicy() if policy is None else policy


def set_merge(policy: Optional[MergePolicy] = None, problem=None) -> None:
    """Set the merge policy of one problem (a `TPProblemIR`, its problem string or key) or, with ``problem=None``, the
    default of every problem without its own; ``policy=None`` resets (merging on, ``DEFAULT_MAX_NONZEROS``).

    Like `te3nn.kernels.backends.triton.launch.set_config`: the variants of the affected problems are updated, eager
    calls launch accordingly at once, ``torch.compile``'d callables recompile at their next call, exported and packaged
    programs keep the launches they were traced with.
    """
    if policy is not None:
        if not isinstance(policy, MergePolicy):
            raise TypeError(f"expected a MergePolicy, got {type(policy).__name__}")
        count = policy.max_nonzeros
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"MergePolicy.max_nonzeros must be a non-negative int, got {count!r}")
        policy = MergePolicy(bool(policy.enabled), int(count))
    from . import launch  # lazy: the launch layer imports this module

    key = _key_of(problem)
    with launch._LOCK:
        if policy is None:
            _POLICIES.pop(key, None)
        else:
            _POLICIES[key] = policy
        for known in list(launch._VARIANTS) if key is None else [key]:  # recomputed now, never while tracing
            if known in launch._VARIANTS:
                del launch._VARIANTS[known]
                launch.variant(known)
        launch._VARIANT_EPOCH += 1


def parse_merge(variant: str) -> MergePolicy:
    """The `MergePolicy` encoded in a variant string (its ``merge=`` section); merging is off without one."""
    found = _PARSED.get(variant)
    if found is None:
        found = _OFF
        for part in variant.split(";"):
            if part.startswith("merge="):
                spec = part[len("merge=") :]
                if spec != "off":
                    count = spec.split(":", 1)[0]
                    if not count.isdigit():
                        raise ValueError(f"malformed te3nn Triton variant {variant!r}: bad merge section {part!r}")
                    found = MergePolicy(True, int(count))
                break
        with _LOCK:
            if len(_PARSED) > 4096:
                _PARSED.clear()
            _PARSED[variant] = found
    return found


# ---------------------------------------------------------------------------------------------------------------------
# classes and their table sections


class MergedClass(NamedTuple):
    """One target class of an operator kind (see the module docstring).

    Attributes
    ----------
    kind : str
        ``"a"`` (out blocks), ``"b"`` (in1 blocks) or ``"c"`` (in2 blocks, the CD kernel)
    signature : tuple
        degree of the targets: ``("l", l)``, ``("l,lam", l, lam)`` or ``("dim", dim)``
    groups : tuple of int
        group indices, in group order
    slots : tuple of `te3nn.kernels.backends.triton.codegen.Slot`
        the groups' bodies (common coefficients folded in) and coefficient modes, aligned with ``groups``
    muls : tuple of int
        channel count ``U`` of each group
    nonzeros : int
        total number of CG non-zeros of the groups' bodies
    offset : int
        offset of the class section in the plan's int64 table
    num_targets : int
    shared : bool
        some target block is written by several groups of the class
    """

    kind: str
    signature: tuple
    groups: Tuple[int, ...]
    slots: tuple
    muls: Tuple[int, ...]
    nonzeros: int
    offset: int
    num_targets: int
    shared: bool

    @property
    def mul(self) -> int:
        """Channel count of the launch: the (largest) ``U`` of the class."""
        return max(self.muls)


def target_signature(ir: TPProblemIR, group, kind: str) -> tuple:
    """Degree of the target blocks ``kind`` of a group: ``("l", l)`` for an ``("o3", l1, l2, l3)`` body,
    ``("l,lam", l, lam)`` for an ``("o3xo3", (l1, l2, l3), (lam1, lam2, lam3))`` body, ``("dim", dim)`` otherwise."""
    key = ir.body_keys[group.body]
    position = _POSITION[kind]
    if isinstance(key, tuple) and len(key) == 4 and key[0] == "o3":
        return ("l", int(key[1 + position]))
    if isinstance(key, tuple) and len(key) == 3 and key[0] == "o3xo3":
        return ("l,lam", int(key[1][position]), int(key[2][position]))
    return ("dim", (group.dim1, group.dim2, group.dim3)[position])


def plan_classes(ir: TPProblemIR, groups, itab: List[int]) -> Dict[str, Tuple[MergedClass, ...]]:
    """The target classes of every kind (classes in the order of their first group); their sections are appended to
    ``itab``. ``groups`` are the launch layer's group plans (``index``, ``body``, ``mul``, ``path_coef``)."""
    blocks = {"a": ir.out, "b": ir.in1, "c": ir.in2}
    classes = {}
    for kind in KINDS:
        target = _TARGET[kind]
        buckets: Dict[tuple, List[int]] = {}
        for gp in groups:
            key = (target_signature(ir, ir.groups[gp.index], kind),) + (() if kind == "c" else (gp.mul,))
            buckets.setdefault(key, []).append(gp.index)  # dicts keep insertion order: first-group order
        result = []
        for key, members in buckets.items():
            per_target: Dict[int, List[List[int]]] = {}
            for slot, index in enumerate(members):
                paths = ir.groups[index].paths
                if kind == "c":
                    paths = sorted(paths, key=lambda q: ir.paths[q].weight_offset)
                for q in paths:
                    per_target.setdefault(target(ir.paths[q]), [[] for _ in members])[slot].append(q)
            targets = sorted(per_target)
            pointers, order = [0], []
            shared = False
            for t in targets:
                lists = per_target[t]
                shared = shared or sum(1 for paths in lists if paths) > 1
                for paths in lists:
                    order += paths
                    pointers.append(len(order))
            offset = len(itab)
            muls = tuple(groups[index].mul for index in members)
            itab += list(muls) + pointers + [blocks[kind][t].offset for t in targets] + order
            slots = tuple(codegen.Slot(groups[index].body, groups[index].path_coef) for index in members)
            nonzeros = sum(len(slot.body.nonzeros) for slot in slots)
            result.append(MergedClass(kind, key[0], tuple(members), slots, muls, nonzeros, offset, len(targets), shared))
        classes[kind] = tuple(result)
    return classes


def _merges(cls: MergedClass, policy: MergePolicy) -> bool:
    return policy.enabled and len(cls.groups) > 1 and cls.nonzeros <= policy.max_nonzeros


def merged_classes(plan, op: str, policy: MergePolicy) -> List[MergedClass]:
    """The classes of operator ``op`` (``"a"``, ``"b"``, ``"cd"``) that run merged under ``policy``."""
    return [cls for cls in plan.classes.get(KIND_OF[op], ()) if _merges(cls, policy)]


def launch_units(plan, op: str, policy: MergePolicy) -> list:
    """The launches of operator ``op`` under ``policy``, in order: ``("class", MergedClass)`` for a merged class,
    ``("group", GroupPlan)`` for a group (classes of one group, classes above the threshold: their groups in group order;
    with merging off, every group in group order, exactly the per-group plan)."""
    if not policy.enabled:
        return [("group", gp) for gp in plan.groups]
    units = []
    for cls in plan.classes.get(KIND_OF[op], ()):
        if _merges(cls, policy):
            units.append(("class", cls))
        else:
            units.extend(("group", plan.groups[index]) for index in cls.groups)
    return units


def zero_fill(plan, op: str, policy: MergePolicy) -> bool:
    """Whether the output of ``op`` must be zero-filled before its launches under ``policy``: a target block nobody
    writes, or per-group launches accumulating into a block written by several groups (merging off: the plan's
    per-group rule)."""
    kind = KIND_OF[op]
    if not policy.enabled:
        return plan.zero_init[kind]
    return plan.empty_blocks[kind] or any(cls.shared and not _merges(cls, policy) for cls in plan.classes[kind])


def envelope(cls: MergedClass) -> codegen.Body:
    """The body that sizes a merged kernel's tiles: the largest dimensions of the class, the non-zeros of its largest
    body."""
    bodies = [slot.body for slot in cls.slots]
    largest = max(bodies, key=lambda b: (len(b.nonzeros), b.dim1 * b.dim2 * b.dim3))
    return codegen.Body(
        max(b.dim1 for b in bodies), max(b.dim2 for b in bodies), max(b.dim3 for b in bodies), largest.nonzeros
    )


def variant_part(plan, config) -> str:
    """The merge section of the variant of ``plan`` under the block configuration ``config``: ``merge=off``, or
    ``merge=<max_nonzeros>:<digest>`` with a sha256 over the merged-template version, the merged classes, their sources
    and their tiles in both dtypes (host-side Python, never traced)."""
    policy = get_merge(plan.key)
    if not policy.enabled:
        return "merge=off"
    digest = hashlib.sha256(f"{codegen.MERGED_VERSION}|{policy.max_nonzeros}".encode("utf-8"))
    for op in codegen.OPS:
        if op == "cd" and config.cd_static is not False:
            for source in plan.static_cd_sources():
                digest.update(source.text.encode("utf-8"))
                for tile_class in arch.TILE_CLASSES:
                    for dtype in (torch.float32, torch.float64):
                        tiles = plan.static_cd_tiles(source, dtype, config._replace(arch=tile_class))
                        digest.update(repr((tile_class, tiles)).encode("utf-8"))
        if op in ("a", "b") and plan.operator_node_budget(op, config, policy):
            for dtype in (torch.float32, torch.float64):
                budget = plan.operator_node_budget(op, config, policy, dtype)
                digest.update(f"|operator:{op}:{dtype}:{budget}|".encode("utf-8"))
                for scalar_edge in (False, True):
                    componentwise = (
                        op == "b" and scalar_edge and (dtype == torch.float64 or max(static_node.envelope(plan, op)[:3]) >= 9)
                    )
                    source = plan.operator_node_source(op, budget, scalar_edge, componentwise, dtype=dtype)
                    digest.update(source.text.encode("utf-8"))
            for tile_class in arch.TILE_CLASSES:
                for dtype in (torch.float32, torch.float64):
                    tiles = static_node.operator_tiles(plan, op, dtype, config._replace(arch=tile_class))
                    digest.update(repr((tile_class, tiles)).encode("utf-8"))
        for cls in merged_classes(plan, op, policy):
            digest.update(f"|{op}:{cls.groups}:{cls.offset}|".encode("utf-8"))
            budget = plan.static_node_budget(op, cls, config)
            source = plan.static_node_source(op, cls, budget).text if budget else plan.merged_source(op, cls)
            digest.update(source.encode("utf-8"))
            for dtype in (torch.float32, torch.float64):
                digest.update(repr(plan.class_tiles(op, dtype, cls, config)).encode("utf-8"))
    return f"merge={policy.max_nonzeros}:{digest.hexdigest()[:12]}"


def launch_counts(plan, policy: Optional[MergePolicy] = None, *, dtype=None, device=None, config=None) -> Dict[str, int]:
    """Kernel launches per call of each operator (``"a"``, ``"b"``, ``"cd"``) under ``policy`` (default: the problem's
    current policy), not counting the zero-fill of the output (see `zero_fill`). ``dtype`` and ``device`` select the
    same device-specific paths as ``Plan.resolve``."""
    from . import launch

    policy = get_merge(plan.key) if policy is None else policy
    config = launch.get_config(plan.key) if config is None else config
    dtype = torch.float32 if dtype is None else dtype
    counts = {op: len(launch_units(plan, op, policy)) for op in codegen.OPS}
    for op in ("a", "b"):
        if plan.operator_node_budget(op, config, policy, dtype):
            counts[op] = 1
    if plan._static_cd_enabled(dtype, config, policy, device):
        counts["cd"] = len(plan.static_cd_sources())
    return counts
