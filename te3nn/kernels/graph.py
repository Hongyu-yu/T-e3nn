r"""Edge list of a (multi-frame) graph with lazily built, stably sorted CSR views.

>>> import torch
>>> g = Graph(torch.tensor([0, 2, 1, 2]), torch.tensor([1, 0, 1, 0]), num_nodes=3)
>>> g.dst_perm
tensor([1, 3, 0, 2])
>>> g.dst_rowptr
tensor([0, 2, 4, 4])
>>> g.src_rowptr
tensor([0, 1, 2, 4])
"""
import numbers
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

__all__ = ["Graph"]


def _is_tracing() -> bool:
    """True while torch.jit / dynamo / export are tracing (value checks would be data dependent)."""
    if torch.jit.is_tracing() or torch.jit.is_scripting():
        return True
    compiler = getattr(torch, "compiler", None)
    is_compiling = getattr(compiler, "is_compiling", None)
    if is_compiling is not None:
        return bool(is_compiling())
    dynamo = getattr(torch, "_dynamo", None)
    return bool(dynamo is not None and getattr(dynamo, "is_compiling", lambda: False)())


def _as_count(num_nodes) -> int:
    """``num_nodes`` as a non-negative Python int (any `numbers.Integral`, e.g. numpy integers, or a one-element
    tensor)."""
    if isinstance(num_nodes, torch.Tensor):
        num_nodes = int(num_nodes)
    if not isinstance(num_nodes, numbers.Integral) or isinstance(num_nodes, bool) or int(num_nodes) < 0:
        raise ValueError(f"num_nodes must be a non-negative integer, got {num_nodes!r}")
    return int(num_nodes)


def _dynamo_compiling() -> bool:
    """True while dynamo traces Python code (torch.compile / strict torch.export): sizes then look like ints."""
    compiler = getattr(torch, "compiler", None)
    is_compiling = getattr(compiler, "is_compiling", None)
    return bool(is_compiling is not None and is_compiling())


def _guard_source(source):
    value = source.guard_source
    return value() if callable(value) else value  # a method in older torch, a property in newer


def _guardable(size) -> bool:
    """A symbolic ``size`` whose free symbols can all be guarded: each has a source other than a dynamo constant.

    Dynamo gives tensors it treats as constants (results of ``assume_constant_result`` functions) symbolic sizes whose
    only sources are `ConstantSource` based; a guard on such a symbol makes guard generation fail ("sources must not be
    empty for symbol ..."). Unbacked symbols have no source either (and cannot be guarded).
    """
    node = getattr(size, "node", None)
    env, expr = getattr(node, "shape_env", None), getattr(node, "expr", None)
    if env is None or expr is None:
        return True
    try:
        from torch._guards import GuardSource
    except ImportError:  # pragma: no cover - torch without dynamo
        return True
    for symbol in expr.free_symbols:
        sources = env.var_to_sources.get(symbol, ())
        if not any(_guard_source(source) != GuardSource.CONSTANT for source in sources):
            return False
    return True


def _size_differs(size, expected: int) -> bool:
    """``size != expected`` for shape validation.

    Plain ints compare plainly. A symbolic size (fake tensors: torch.compile operator tracing, torch.export, AOTAutograd)
    is compared like an int, i.e. the comparison becomes a guard (a compiled program re-traces, and then rejects, other
    sizes), except when one of its symbols cannot be guarded (`_guardable`): then only a statically known difference
    counts.
    """
    symint = getattr(torch, "SymInt", None)
    if symint is None or not isinstance(size, symint) or _guardable(size):
        return bool(size != expected)
    try:
        from torch.fx.experimental.symbolic_shapes import statically_known_true
    except ImportError:  # pragma: no cover - old torch
        return bool(size != expected)
    return statically_known_true(size != expected)


_UNTRACKED = -1  # "version" of a tensor without a version counter
_HAS_INFERENCE = hasattr(torch.Tensor, "is_inference")  # torch >= 1.9


def tensor_version(t: torch.Tensor) -> int:
    """``t._version`` (the counter torch increments at every in-place change of ``t`` or of a view of its storage), or
    ``-1`` for a tensor without one (inference tensors, created under ``torch.inference_mode()``)."""
    if _HAS_INFERENCE and t.is_inference():  # (asking first: the failing read of ``_version`` costs ~20 us)
        return _UNTRACKED
    try:
        return t._version
    except RuntimeError:  # "Inference tensors do not track version counter."
        return _UNTRACKED


def _stable_argsort(index: torch.Tensor) -> torch.Tensor:
    try:
        return torch.sort(index, stable=True)[1]
    except TypeError:  # pragma: no cover - torch < 1.9 has no stable sort; unique keys make any sort stable
        n = index.shape[0]
        return torch.argsort(index * max(n, 1) + torch.arange(n, device=index.device))


class Graph:
    r"""Directed edge list ``edge_src[e] -> edge_dst[e]`` over ``num_nodes`` nodes.

    The CSR views are built on first use and cached:

    * ``dst_perm`` / ``dst_rowptr``: ``edge_dst[dst_perm]`` is sorted (stable, i.e. ties keep edge order) and the edges of
      node ``n`` are ``dst_perm[dst_rowptr[n]:dst_rowptr[n + 1]]``;
    * ``src_perm`` / ``src_rowptr``: the same for ``edge_src``.

    An index that is already sorted is not sorted again (its permutation is ``arange``). Empty graphs, isolated nodes,
    repeated edges and disjoint unions of several frames (`Graph.disjoint_union`) are all supported.

    **In-place changes of the edge tensors.** The graph keeps the tensors it was given (no copy), and the cached views
    belong to their contents: they are keyed on ``(edge_src._version, edge_dst._version)``. After an in-place change
    (``edge_dst.copy_(...)``, ``edge_index[:, k] = ...`` on the tensor the indices are views of, ...) the next access
    checks the index range again (when the graph was built with ``validate=True``), drops the cached views, rebuilds
    the requested one and increments `revision`. Reading the two counters is all an unchanged graph costs per access.
    Inference tensors (created under ``torch.inference_mode()``) have no version counter: for those the graph keeps a
    copy of the indices and compares it at every access (one pass over the indices and, on a GPU, one synchronization;
    a sort is only done after a change). Writes that bypass the version counter cannot be seen and are not supported:
    through ``tensor.data``, or through memory shared with numpy, DLPack or another process.

    CUDA views are built on the caller's current stream. When sharing an explicit graph across streams, order their
    access as for other CUDA tensors and keep the graph alive for the work using its views.

    Parameters
    ----------
    edge_src, edge_dst : `torch.Tensor`
        int64 tensors of shape ``(E,)`` on the same device
    num_nodes : int
        number of nodes (any integral number, e.g. a numpy integer or a 0-d integer tensor); every index must lie in
        ``[0, num_nodes)``
    validate : bool
        check the index range (one device synchronization); skipped automatically while tracing
    schedule_by_degree : bool
        use descending degree as the eager Triton node launch order. CSR rows and edge reduction order are unchanged.
    """

    def __init__(
        self,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        num_nodes: int,
        validate: bool = True,
        *,
        schedule_by_degree: bool = False,
    ):
        for name, t in (("edge_src", edge_src), ("edge_dst", edge_dst)):
            if not isinstance(t, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
            if t.dtype != torch.int64:
                raise TypeError(f"{name} must be int64, got {t.dtype}")
            if t.dim() != 1:
                raise ValueError(f"{name} must be one-dimensional, got shape {tuple(t.shape)}")
        if edge_src.shape != edge_dst.shape:
            raise ValueError(f"edge_src and edge_dst differ in length: {edge_src.shape[0]} != {edge_dst.shape[0]}")
        if edge_src.device != edge_dst.device:
            raise ValueError(f"edge_src and edge_dst are on different devices: {edge_src.device} != {edge_dst.device}")
        num_nodes = _as_count(num_nodes)
        self._edge_src = edge_src
        self._edge_dst = edge_dst
        self._num_nodes = num_nodes
        self._validate = bool(validate)
        self._schedule_by_degree = bool(schedule_by_degree)
        self._cache: Dict[str, Union[torch.Tensor, Tuple[torch.Tensor, ...]]] = {}
        self._revision = 0
        self._snapshot: Optional[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]] = None
        if self._validate:
            self._check_range()
        self._adopt()

    # --- consistency with the edge tensors ---
    def _check_range(self) -> None:
        """`ValueError` unless every index lies in ``[0, num_nodes)`` (one device synchronization; skipped while
        tracing, where it would be data dependent)."""
        edge_src, edge_dst, num_nodes = self._edge_src, self._edge_dst, self._num_nodes
        if edge_src.shape[0] > 0 and not _is_tracing():
            src_lo, dst_lo, src_hi, dst_hi = torch.stack(
                [edge_src.min(), edge_dst.min(), edge_src.max(), edge_dst.max()]
            ).tolist()
            lo, hi = min(src_lo, dst_lo), max(src_hi, dst_hi)
            if lo < 0 or hi >= num_nodes:
                raise ValueError(f"edge indices must lie in [0, {num_nodes}), got range [{lo}, {hi}]")

    def _adopt(self) -> None:
        """Declare the cached views (and the range check) to belong to the edge tensors as they are now: record their
        version counters, and keep a copy of a tensor without one. While tracing nothing is recorded (``_versions`` is
        ``None``: the first eager access starts from scratch)."""
        self._snapshot = None
        if _is_tracing():
            self._versions = None
            return
        versions = (tensor_version(self._edge_src), tensor_version(self._edge_dst))
        if _UNTRACKED in versions:
            self._snapshot = (
                self._edge_src.clone() if versions[0] == _UNTRACKED else None,
                self._edge_dst.clone() if versions[1] == _UNTRACKED else None,
            )
        self._versions = versions

    def _unchanged(self) -> bool:
        """The edge tensors without a version counter still equal their copies (a synchronization on a GPU)."""
        return all(copy is None or torch.equal(t, copy) for t, copy in zip((self._edge_src, self._edge_dst), self._snapshot))

    def _sync(self) -> None:
        """Bring the cached state up to date with the edge tensors: after an in-place change, drop the cached views,
        increment `revision` and check the index range again (``validate=True``; a failing check raises at every access
        until the indices are valid again)."""
        if self._snapshot is None:  # the common case: two counters to read
            try:
                if (self._edge_src._version, self._edge_dst._version) == self._versions:
                    return
            except RuntimeError:  # (tensors without a counter that nothing was recorded for yet)
                pass
        elif (tensor_version(self._edge_src), tensor_version(self._edge_dst)) == self._versions and self._unchanged():
            return
        if _is_tracing():  # (the views are never built while tracing)
            return
        if self._versions is not None:  # a change (None: nothing was recorded yet, or the last range check failed)
            self._revision += 1
        self._versions = None
        self._cache = {}
        if self._validate:
            self._check_range()
        self._adopt()

    @property
    def revision(self) -> int:
        """Number of in-place changes of the edge tensors noticed so far (0 for a graph whose tensors never changed).
        Caches of data derived from the edges key on it: reading it brings the graph up to date first."""
        self._sync()
        return self._revision

    # --- basic properties ---
    @property
    def edge_src(self) -> torch.Tensor:
        return self._edge_src

    @property
    def edge_dst(self) -> torch.Tensor:
        return self._edge_dst

    @property
    def num_nodes(self) -> int:
        return self._num_nodes

    @property
    def num_edges(self) -> int:
        return int(self._edge_src.shape[0])

    @property
    def device(self) -> torch.device:
        return self._edge_src.device

    # --- lazily computed CSR views ---
    def _csr(self, which: str):
        """``(perm, rowptr)`` of ``which`` (``"dst"`` or ``"src"``) for the current contents of the edge tensors."""
        self._sync()
        return self._cached_csr(which)

    def _cached_csr(self, which: str):
        cache = self._cache
        found = cache.get(which)
        if found is not None:
            return found
        perm = cache.get(which + "_perm")
        if perm is None:
            index = self._edge_dst if which == "dst" else self._edge_src
            n = index.shape[0]
            if n < 2 or bool((index[1:] >= index[:-1]).all()):
                perm = torch.arange(n, dtype=torch.int64, device=index.device)
                is_sorted = True
            else:
                perm = _stable_argsort(index)
                is_sorted = False
            counts = torch.bincount(index, minlength=self._num_nodes)
            rowptr = torch.zeros(self._num_nodes + 1, dtype=torch.int64, device=index.device)
            torch.cumsum(counts, 0, out=rowptr[1:])
            cache[which + "_rowptr"] = rowptr
            cache[which + "_sorted"] = torch.tensor(is_sorted)
            cache[which + "_perm"] = perm
        found = cache[which] = (perm, cache[which + "_rowptr"])  # last: a reader that finds the pair finds the rest
        return found

    def _degree_order(self, which: str, rowptr: torch.Tensor) -> torch.Tensor:
        key = which + "_order"
        order = self._cache.get(key)
        if order is None:
            # Stable degree ties retain the node numbering. Each CTA uses the original row of the scheduled node.
            order = self._cache[key] = _stable_argsort(rowptr[:-1] - rowptr[1:])
        return order

    def _triton_csr(self, which: str) -> Tuple[torch.Tensor, torch.Tensor]:
        perm, rowptr = self._cached_csr(which)
        if self._schedule_by_degree:
            key = which + "_scheduled_rowptr"
            packed = self._cache.get(key)
            if packed is None:
                # Include the node order in the device buffer while keeping the public CSR rowptr and the operator
                # schema unchanged. The node kernels write output using the original node index.
                packed = self._cache[key] = torch.cat((rowptr, self._degree_order(which, rowptr)))
            rowptr = packed
        return perm, rowptr

    def _triton_tensors(self, need_src: bool) -> Tuple[torch.Tensor, ...]:
        """Eager operator tuple for the current edge versions, with one consistency check for both views."""
        self._sync()
        key = "triton_both" if need_src else "triton_dst"
        found = self._cache.get(key)
        if found is None:
            dst = self._triton_csr("dst")
            if need_src:
                src = self._triton_csr("src")
            else:
                empty = self._edge_src.new_empty((0,))
                src = (empty, empty)
            found = self._cache[key] = (self._edge_src, self._edge_dst) + dst + src
        return found

    @property
    def dst_perm(self) -> torch.Tensor:
        """Stable permutation sorting the edges by destination."""
        return self._csr("dst")[0]

    @property
    def dst_rowptr(self) -> torch.Tensor:
        """``(num_nodes + 1,)`` offsets into ``dst_perm``."""
        return self._csr("dst")[1]

    @property
    def src_perm(self) -> torch.Tensor:
        """Stable permutation sorting the edges by source."""
        return self._csr("src")[0]

    @property
    def src_rowptr(self) -> torch.Tensor:
        """``(num_nodes + 1,)`` offsets into ``src_perm``."""
        return self._csr("src")[1]

    @property
    def dst_order(self) -> torch.Tensor:
        """Node indices sorted by decreasing destination degree, with ties in index order."""
        return self._degree_order("dst", self.dst_rowptr)

    @property
    def src_order(self) -> torch.Tensor:
        """Node indices sorted by decreasing source degree, with ties in index order."""
        return self._degree_order("src", self.src_rowptr)

    @property
    def is_dst_sorted(self) -> bool:
        self._csr("dst")
        return bool(self._cache["dst_sorted"])

    @property
    def is_src_sorted(self) -> bool:
        self._csr("src")
        return bool(self._cache["src_sorted"])

    # --- conversions ---
    def to(self, device) -> "Graph":
        """Copy of the graph (including the CSR views already built for the current contents) on ``device``."""
        self._sync()
        out = Graph(
            self._edge_src.to(device),
            self._edge_dst.to(device),
            self._num_nodes,
            validate=False,
            schedule_by_degree=self._schedule_by_degree,
        )
        out._validate = self._validate  # (the indices were just checked or are checked at the next change)
        out._cache = {k: v.to(device) for k, v in self._cache.items() if isinstance(v, torch.Tensor)}
        out._adopt()
        return out

    @staticmethod
    def disjoint_union(graphs: Sequence["Graph"]) -> "Graph":
        """Batch several graphs (e.g. frames) into one; node indices of graph ``i`` are shifted by the earlier sizes."""
        graphs = list(graphs)
        if not graphs:
            raise ValueError("disjoint_union needs at least one graph")
        srcs: List[torch.Tensor] = []
        dsts: List[torch.Tensor] = []
        offset = 0
        validate = False
        schedule_by_degree = False
        for g in graphs:
            g._sync()  # a graph whose tensors changed in place is checked again here (if it validates at all)
            validate = validate or g._validate
            schedule_by_degree = schedule_by_degree or g._schedule_by_degree
            srcs.append(g.edge_src + offset)
            dsts.append(g.edge_dst + offset)
            offset += g.num_nodes
        out = Graph(torch.cat(srcs), torch.cat(dsts), offset, validate=False, schedule_by_degree=schedule_by_degree)
        out._validate = validate  # the parts are in range now; later in-place changes of the union are checked
        return out

    def __repr__(self) -> str:
        return f"Graph(num_nodes={self._num_nodes}, num_edges={self.num_edges}, device={self.device})"

    def __getstate__(self):
        self._sync()  # only views of the current contents are saved
        return {
            "edge_src": self._edge_src,
            "edge_dst": self._edge_dst,
            "num_nodes": self._num_nodes,
            "cache": {k: v for k, v in self._cache.items() if isinstance(v, torch.Tensor)},  # (not the pairs)
            "validate": self._validate,
            "schedule_by_degree": self._schedule_by_degree,
            "revision": self._revision,
        }

    def __setstate__(self, state):
        self._edge_src = state["edge_src"]
        self._edge_dst = state["edge_dst"]
        self._num_nodes = state["num_nodes"]
        self._cache = dict(state["cache"])
        self._validate = bool(state.get("validate", True))  # (graphs pickled before the flag was kept)
        self._schedule_by_degree = bool(state.get("schedule_by_degree", False))
        self._revision = int(state.get("revision", 0))
        self._adopt()  # the loaded tensors have new version counters
