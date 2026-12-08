r"""S-form operators: a convolution and its derivatives of every order with four kernels.

With ``g`` a node tensor read at the destinations, the convolution is a partial derivative of the multilinear form

.. math::

    S(g, x, y, w) = \sum_e \sum_p c_p \sum_{u,v,i,j,k} C^{(p)}_{ijk}\, g[\mathrm{dst}_e, o_p, u, k]\,
    x[\mathrm{src}_e, a_p, u, i]\, y[e, b_p, v, j]\, w[e, p, u, v]

and so are the three other kernels:

==============  =====================================  ================
operator        definition                             shape
==============  =====================================  ================
``A(x, y, w)``  :math:`\partial S / \partial g` (conv)  ``[N, dim_out]``
``B(g, y, w)``  :math:`\partial S / \partial x`         ``[N, dim_in1]``
``C(g, x, w)``  :math:`\partial S / \partial y`         ``[E, dim_in2]``
``D(g, x, y)``  :math:`\partial S / \partial w`         ``[E, weight_numel]``
==============  =====================================  ================

Because S is linear in each argument, the derivative of each operator is again one of them (``A``'s backward calls
``B, C, D``; ``B``'s calls ``A, C, D``; ...), so derivatives of any order only ever run these four kernels and only the
inputs are saved for backward (never an ``[E, dim_out]`` tensor).

When ``torch.library.custom_op`` exists (torch >= 2.4) the operators are registered as ``te3nn::sform_{a,b,c,d}``
with fake (meta) implementations, so that ``torch.compile`` and ``torch.export`` can trace them, and with
``register_autograd`` formulas forming the closure above. On older torch the same closure is implemented with
`torch.autograd.Function`. The problem is passed as a self-describing string (``ir.problem``, see
`te3nn.kernels.ir.decode_problem`) that also keys a process-local registry (`register_problem`): a program traced or
exported in one process (``torch.export.save``) runs in another one, where `get_problem` rebuilds the IR from the
string.

**Lifetime of a registration.** The registry does not grow with the problems a process has ever seen (e.g. one per
value assigned to ``conv.edge_scale``). A problem stays registered, with its kernels, while an *owner* is alive: a
`TPProblemIR` object that was passed to `register_problem` (the runners of `te3nn.o3.TensorProductConv` keep theirs).
When the last owner is garbage collected, the kernels and plans derived from the problem are dropped, and so is the
problem itself if its string can rebuild it (`te3nn.kernels.ir.is_self_describing`; a problem lowered with a custom
body function stays registered for good). Programs that only hold the problem string (``torch.export``,
``torch.compile``, autograd graphs) keep working: `get_problem` decodes the string again, and keeps the at most
`MAX_IDLE_PROBLEMS` most recently used of such ownerless problems ready. The strings of the last
`MAX_FORGOTTEN_PROBLEMS` dropped problems are remembered, so that a bare key still finds them.

A problem that changes only by its scale (`te3nn.kernels.ir.TPProblemIR.with_scale`, ``conv.edge_scale``) shares the CG
bodies of its base and, in the folded kernels, the layout tables and index tensors (``ir.base_key``); only the scaled
constants are built per scale. The Triton backend generates kernels whose constants include the scale (one
kernel per scale, compiled on first use); each plan holds a reference on the kernels it loaded, and kernels that no
live plan uses leave the in-process caches (`te3nn.kernels.backends.triton.codegen.release`). Their generated sources
stay in the content-addressed disk cache (``TE3NN_CACHE_DIR``), one file per distinct source.

**Supported differentiation.** `torch.autograd` (``backward``, ``torch.autograd.grad`` with ``create_graph=True``, any
order) is supported. The functorch differentiation transforms (``torch.func.grad``, ``jacrev``, ``jvp``, ...) are not:
torch 2.11 does not run ``register_autograd`` formulas under them (they raise a `RuntimeError`).
"""
import collections
import contextlib
import copy
import threading
import weakref
from typing import Callable, Dict, List

import torch
from torch import Tensor

from te3nn.util._autocast import _active_autocast_dtype, _disable_autocast
from .backends.folded import FoldedKernels
from .graph import _size_differs
from .ir import PROBLEM_PREFIX, TPProblemIR, body_factors_from_key, decode_problem, is_self_describing, problem_key

__all__ = [
    "HAS_CUSTOM_OP",
    "BODY_ATOL",
    "MAX_IDLE_PROBLEMS",
    "MAX_FORGOTTEN_PROBLEMS",
    "register_problem",
    "get_problem",
    "problem_key",
    "add_eviction_hook",
    "sform_a",
    "sform_b",
    "sform_c",
    "sform_d",
]

# Problems without a live owner whose kernels or plans are kept ready (the most recently used ones): what programs that
# only carry problem strings (torch.export, torch.compile) run on. More such problems in rotation still work, but
# rebuild their kernels at every use (tens of milliseconds each): raise the limit then.
MAX_IDLE_PROBLEMS = 64
# Problem strings remembered for dropped problems, so that their bare keys can still be resolved: the most recent ones,
# about 2 KB each for a SpinGNN layer (a string longer than `_FORGOTTEN_MAX_LENGTH` is not remembered).
MAX_FORGOTTEN_PROBLEMS = 256
_FORGOTTEN_MAX_LENGTH = 1 << 16

_LOCK = threading.RLock()
_PROBLEMS: Dict[str, TPProblemIR] = {}  # IR key -> the registry's copy of the first IR registered with that key
_KERNELS: Dict[str, FoldedKernels] = {}
_OWNERS: Dict[str, int] = {}  # IR key -> number of live IR objects registered with it
_TRACKED: Dict[int, str] = {}  # id of a live registered IR object -> its key
_RELEASED = collections.deque()  # (id, key) of collected owners: appended by their finalizers, handled by `_collect`
_IDLE: "collections.OrderedDict[str, None]" = collections.OrderedDict()  # ownerless keys with derived state, LRU first
_FORGOTTEN: "collections.OrderedDict[str, str]" = collections.OrderedDict()  # dropped key -> its problem string
_EVICTION_HOOKS: List[Callable[[str], None]] = []
_SHARED: "weakref.WeakValueDictionary[str, FoldedKernels]" = weakref.WeakValueDictionary()  # base key -> live kernels

# CG bodies are O(1); their last bits depend on the environment (e.g. wigner_3j with and without opt_einsum differ by
# up to ~6e-17), so a problem registered again (unpickled or rebuilt elsewhere) is compared with this tolerance
BODY_ATOL = 1e-12


@contextlib.contextmanager
def _eager():
    """Host-side tensor code (building or comparing CG bodies) runs on real tensors even inside a tracing mode."""
    try:
        from torch.utils._python_dispatch import _disable_current_modes
    except ImportError:  # pragma: no cover - old torch
        yield
        return
    with _disable_current_modes():
        yield


def _matches_decoupled_body(key, dense: Tensor) -> bool:
    lattice, spin = body_factors_from_key(key)
    if tuple(dense.shape) != tuple(i * j for i, j in zip(lattice.shape, spin.shape)):
        return False
    # Check one lattice slice at a time to keep the second IR deferred.
    for row, block in zip(lattice, dense.split(spin.size(0))):
        expected = torch.einsum("bc,pqr->pbqcr", row, spin).reshape_as(block)
        if not torch.allclose(block, expected, rtol=0.0, atol=BODY_ATOL):
            return False
    return True


def _same_bodies(a: TPProblemIR, b: TPProblemIR) -> bool:
    # Two deferred bodies are generated by the same function of their keys. In particular,
    # re-registering a pickled factorized convolution must not materialize either product.
    if a._bodies is None and b._bodies is None:
        return a.body_keys == b.body_keys
    with _eager():
        if a._bodies is None or b._bodies is None:
            deferred, materialized = (a, b) if a._bodies is None else (b, a)
            if all(key[0] == "o3xo3" for key in deferred.body_keys):
                # A folded consumer can have materialized the registry's copy. Check its actual
                # values (including custom bodies with colliding keys) without filling the lazy IR.
                return len(materialized.bodies) == len(deferred.body_keys) and all(
                    _matches_decoupled_body(key, dense) for key, dense in zip(deferred.body_keys, materialized.bodies)
                )
        if len(a.bodies) != len(b.bodies):
            return False
        return all(
            x.shape == y.shape and bool(torch.allclose(x, y, rtol=0.0, atol=BODY_ATOL)) for x, y in zip(a.bodies, b.bodies)
        )


def add_eviction_hook(hook: Callable[[str], None]) -> None:
    """Call ``hook(key)`` whenever the state derived from the problem ``key`` must be dropped (its last owner was
    collected, or it left the idle set): backends drop their plans, variants and library builds of that key. Hooks run
    outside the registry lock and must tolerate keys they never saw."""
    with _LOCK:
        if hook not in _EVICTION_HOOKS:
            _EVICTION_HOOKS.append(hook)


def _notify(dropped: List[str]) -> None:
    for key in dropped:
        for hook in list(_EVICTION_HOOKS):
            hook(key)


def _forget(key: str, dropped: List[str]) -> None:
    """Drop the derived state of ``key`` and, if its string rebuilds it, the problem (lock held)."""
    _IDLE.pop(key, None)
    _KERNELS.pop(key, None)
    dropped.append(key)
    ir = _PROBLEMS.get(key)
    if ir is not None and is_self_describing(ir):
        del _PROBLEMS[key]
        if len(ir.problem) <= _FORGOTTEN_MAX_LENGTH:
            _FORGOTTEN[key] = ir.problem
            _FORGOTTEN.move_to_end(key)
        while len(_FORGOTTEN) > max(0, MAX_FORGOTTEN_PROBLEMS):
            _FORGOTTEN.popitem(last=False)


def _trim(dropped: List[str]) -> None:
    while len(_IDLE) > max(1, MAX_IDLE_PROBLEMS):
        _forget(next(iter(_IDLE)), dropped)


def _collect(dropped: List[str]) -> None:
    """Handle the owners collected since the last call: a problem without owners is forgotten (lock held)."""
    while _RELEASED:
        ident, key = _RELEASED.popleft()
        if _TRACKED.pop(ident, None) is None:
            continue
        count = _OWNERS.get(key, 0) - 1
        if count > 0:
            _OWNERS[key] = count
        else:
            _OWNERS.pop(key, None)
            _forget(key, dropped)


def _sweep() -> None:
    """Handle the owners collected so far now (it otherwise happens at the next registration or decoded string)."""
    dropped: List[str] = []
    with _LOCK:
        _collect(dropped)
    _notify(dropped)


def _track(ir: TPProblemIR) -> None:
    """Count ``ir`` (this object) as an owner of its key until it is garbage collected (lock held, after `_collect`)."""
    ident, key = id(ir), ir.key
    if _TRACKED.get(ident) != key:
        _TRACKED[ident] = key
        _OWNERS[key] = _OWNERS.get(key, 0) + 1
        # the finalizer only queues: it may run at any point of any thread, also while the lock is held
        weakref.finalize(ir, _RELEASED.append, (ident, key)).atexit = False
    _IDLE.pop(key, None)


def _use(key: str) -> None:
    """State derived from the registered problem ``key`` was built or used: an ownerless problem becomes the most
    recently used idle one (the least recently used ones beyond `MAX_IDLE_PROBLEMS` are forgotten)."""
    dropped: List[str] = []
    with _LOCK:
        if key not in _OWNERS and key in _PROBLEMS:
            _IDLE[key] = None
            _IDLE.move_to_end(key)
            _trim(dropped)
    _notify(dropped)


def register_problem(ir: TPProblemIR) -> str:
    """Register ``ir`` in the process-local registry and return its problem string ``ir.problem`` (idempotent).

    The key covers body *keys*, not body values. Registering a key again keeps the first IR; its bodies must agree with
    the new ones within `BODY_ATOL` (bodies computed in another environment differ in the last bits), otherwise (a
    ``key_fn`` that breaks "equal keys mean equal bodies") `ValueError` is raised instead of silently reusing the first
    problem.

    ``ir`` (the object) becomes an owner of the registration: keep it alive for as long as the problem is used through
    its bare key or cannot be rebuilt from its string (see the module documentation). The registry itself keeps a
    shallow copy, which is what `get_problem` returns.
    """
    if not isinstance(ir, TPProblemIR):
        raise TypeError(f"expected a TPProblemIR, got {type(ir).__name__}")
    problem = ir.problem  # (before the copy: it shares the string)
    dropped: List[str] = []
    try:
        with _LOCK:
            _collect(dropped)
            known = _PROBLEMS.get(ir.key)
            if known is None:
                _PROBLEMS[ir.key] = copy.copy(ir)  # (shares the tables and bodies; does not keep the owner alive)
                _FORGOTTEN.pop(ir.key, None)
            elif known is not ir and not _same_bodies(known, ir):
                raise ValueError(f"kernel problem {ir.key[:16]}... is already registered with different CG body values")
            if known is not ir:  # (the registry's own copy is not an owner)
                _track(ir)
    finally:
        _notify(dropped)
    return problem


def get_problem(problem: str) -> TPProblemIR:
    """The registered IR for ``problem`` (a problem string ``ir.problem`` or a bare key).

    A problem string that is not registered (a program saved by another process, or a problem dropped after its last
    owner was collected) is decoded, verified against its key and registered without an owner
    (`te3nn.kernels.ir.decode_problem`); so is the bare key of a recently dropped problem.
    """
    key = problem_key(problem)
    ir = _PROBLEMS.get(key)
    if ir is not None:
        return ir
    text = problem if problem.startswith(PROBLEM_PREFIX) else _FORGOTTEN.get(key)
    if text is None:
        raise KeyError(
            f"kernel problem {problem[:16]!r}... is not registered in this process; construct (or unpickle) the module "
            "that owns it, call te3nn.kernels.ops.register_problem(ir) first, or pass the problem string ir.problem"
        )
    with _eager():
        ir = decode_problem(text)
    dropped: List[str] = []
    try:
        with _LOCK:
            _collect(dropped)
            known = _PROBLEMS.get(ir.key)
            if known is None:
                known = _PROBLEMS[ir.key] = ir
                _FORGOTTEN.pop(ir.key, None)
            elif not _same_bodies(known, ir):
                raise ValueError(f"kernel problem {ir.key[:16]}... is already registered with different CG body values")
            if ir.key not in _OWNERS:
                _IDLE[ir.key] = None
                _IDLE.move_to_end(ir.key)
                _trim(dropped)
    finally:
        _notify(dropped)
    return known


def _kernels(problem: str) -> FoldedKernels:
    key = problem_key(problem)
    k = _KERNELS.get(key)
    if k is None:
        ir = get_problem(problem)
        with _LOCK:
            k = _KERNELS.get(key)
            if k is None:
                # a rescaled problem shares the layout tables of the kernels last built for its base problem
                k = FoldedKernels(ir, _SHARED.get(ir.base_key))
                if _PROBLEMS.get(key) is ir:  # (else it was dropped meanwhile: these kernels serve this call only)
                    _KERNELS[key] = _SHARED[ir.base_key] = k
        _use(key)
    elif key in _IDLE:
        try:
            _IDLE.move_to_end(key)  # most recently used
        except KeyError:  # forgotten by another thread meanwhile
            pass
    return k


def _run(op: str, t1: Tensor, t2: Tensor, t3: Tensor, src: Tensor, dst: Tensor, num_nodes: int, problem: str, chunk: int):
    kernel = getattr(_kernels(problem), op)
    # The kernel uses its input dtype for both contractions and in-place reductions.
    # Backward and low-level operator calls may reach it with autocast still enabled.
    if _active_autocast_dtype(t1) is not None:
        with _disable_autocast(t1.device.type):
            return kernel(t1, t2, t3, src, dst, int(num_nodes), int(chunk))
    return kernel(t1, t2, t3, src, dst, int(num_nodes), int(chunk))


def _out_shape(op: str, t1: Tensor, src: Tensor, num_nodes, problem: str):
    ir = get_problem(problem)
    if op == "a":
        return (num_nodes, ir.dim_out)
    if op == "b":
        return (num_nodes, ir.dim_in1)
    if op == "c":
        return (src.shape[0], ir.dim_in2)
    return (src.shape[0], ir.weight_numel)


# operands of each operator: (label, kind, width attribute of the IR), kind "node" ([num_nodes, .]) or "edge" ([E, .])
_OPERANDS = {
    "a": (("x", "node", "dim_in1"), ("y", "edge", "dim_in2"), ("w", "edge", "weight_numel")),
    "b": (("g", "node", "dim_out"), ("y", "edge", "dim_in2"), ("w", "edge", "weight_numel")),
    "c": (("g", "node", "dim_out"), ("x", "node", "dim_in1"), ("w", "edge", "weight_numel")),
    "d": (("g", "node", "dim_out"), ("x", "node", "dim_in1"), ("y", "edge", "dim_in2")),
}


def _check_operands(op: str, tensors, src: Tensor, num_nodes, problem: str) -> None:
    """Shape validation of the fake implementations (torch.compile / torch.export tracing): symbolic sizes become
    guards, so a compiled program never runs on operands of other widths (`te3nn.kernels.graph._size_differs`)."""
    ir = get_problem(problem)
    num_edges = src.shape[0]
    for (label, kind, width), t in zip(_OPERANDS[op], tensors):
        rows, cols = (num_nodes if kind == "node" else num_edges), getattr(ir, width)
        if t.dim() != 2 or _size_differs(t.shape[0], rows) or _size_differs(t.shape[1], cols):
            raise ValueError(f"te3nn sform_{op}: {label} must have shape [{rows}, {cols}], got {tuple(t.shape)}")


# ---------------------------------------------------------------------------------------------------------------------
# torch.autograd.Function implementation (always available; used on torch < 2.4 or with impl="function")


class _FunctionA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, w, src, dst, num_nodes, problem, chunk):
        ctx.save_for_backward(x, y, w, src, dst)
        ctx.meta = (num_nodes, problem, chunk)
        return _run("a", x, y, w, src, dst, num_nodes, problem, chunk)

    @staticmethod
    def backward(ctx, grad):
        x, y, w, src, dst = ctx.saved_tensors
        n, m = ctx.needs_input_grad, ctx.meta
        return (
            _FunctionB.apply(grad, y, w, src, dst, *m) if n[0] else None,
            _FunctionC.apply(grad, x, w, src, dst, *m) if n[1] else None,
            _FunctionD.apply(grad, x, y, src, dst, *m) if n[2] else None,
        ) + (None,) * 5


class _FunctionB(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, y, w, src, dst, num_nodes, problem, chunk):
        ctx.save_for_backward(g, y, w, src, dst)
        ctx.meta = (num_nodes, problem, chunk)
        return _run("b", g, y, w, src, dst, num_nodes, problem, chunk)

    @staticmethod
    def backward(ctx, grad):
        g, y, w, src, dst = ctx.saved_tensors
        n, m = ctx.needs_input_grad, ctx.meta
        return (
            _FunctionA.apply(grad, y, w, src, dst, *m) if n[0] else None,
            _FunctionC.apply(g, grad, w, src, dst, *m) if n[1] else None,
            _FunctionD.apply(g, grad, y, src, dst, *m) if n[2] else None,
        ) + (None,) * 5


class _FunctionC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, x, w, src, dst, num_nodes, problem, chunk):
        ctx.save_for_backward(g, x, w, src, dst)
        ctx.meta = (num_nodes, problem, chunk)
        return _run("c", g, x, w, src, dst, num_nodes, problem, chunk)

    @staticmethod
    def backward(ctx, grad):
        g, x, w, src, dst = ctx.saved_tensors
        n, m = ctx.needs_input_grad, ctx.meta
        return (
            _FunctionA.apply(x, grad, w, src, dst, *m) if n[0] else None,
            _FunctionB.apply(g, grad, w, src, dst, *m) if n[1] else None,
            _FunctionD.apply(g, x, grad, src, dst, *m) if n[2] else None,
        ) + (None,) * 5


class _FunctionD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, x, y, src, dst, num_nodes, problem, chunk):
        ctx.save_for_backward(g, x, y, src, dst)
        ctx.meta = (num_nodes, problem, chunk)
        return _run("d", g, x, y, src, dst, num_nodes, problem, chunk)

    @staticmethod
    def backward(ctx, grad):
        g, x, y, src, dst = ctx.saved_tensors
        n, m = ctx.needs_input_grad, ctx.meta
        return (
            _FunctionA.apply(x, y, grad, src, dst, *m) if n[0] else None,
            _FunctionB.apply(g, y, grad, src, dst, *m) if n[1] else None,
            _FunctionC.apply(g, x, grad, src, dst, *m) if n[2] else None,
        ) + (None,) * 5


_FUNCTIONS = {"a": _FunctionA, "b": _FunctionB, "c": _FunctionC, "d": _FunctionD}


# ---------------------------------------------------------------------------------------------------------------------
# torch.library custom operators (torch >= 2.4)


def _define_custom_ops() -> bool:
    library = getattr(torch, "library", None)
    if library is None or not hasattr(library, "custom_op") or not hasattr(library, "register_fake"):
        return False
    try:
        existing = torch.ops.te3nn.sform_a  # defined by an earlier import of this module (e.g. importlib.reload)
    except (AttributeError, RuntimeError):
        existing = None
    if existing is not None:
        return False

    @library.custom_op("te3nn::sform_a", mutates_args=())
    def sform_a_op(
        x: Tensor, y: Tensor, w: Tensor, src: Tensor, dst: Tensor, num_nodes: int, problem: str, chunk_size: int
    ) -> Tensor:
        return _run("a", x, y, w, src, dst, num_nodes, problem, chunk_size)

    @library.custom_op("te3nn::sform_b", mutates_args=())
    def sform_b_op(
        g: Tensor, y: Tensor, w: Tensor, src: Tensor, dst: Tensor, num_nodes: int, problem: str, chunk_size: int
    ) -> Tensor:
        return _run("b", g, y, w, src, dst, num_nodes, problem, chunk_size)

    @library.custom_op("te3nn::sform_c", mutates_args=())
    def sform_c_op(
        g: Tensor, x: Tensor, w: Tensor, src: Tensor, dst: Tensor, num_nodes: int, problem: str, chunk_size: int
    ) -> Tensor:
        return _run("c", g, x, w, src, dst, num_nodes, problem, chunk_size)

    @library.custom_op("te3nn::sform_d", mutates_args=())
    def sform_d_op(
        g: Tensor, x: Tensor, y: Tensor, src: Tensor, dst: Tensor, num_nodes: int, problem: str, chunk_size: int
    ) -> Tensor:
        return _run("d", g, x, y, src, dst, num_nodes, problem, chunk_size)

    def fake(op):
        def impl(t1, t2, t3, src, dst, num_nodes, problem, chunk_size):
            _check_operands(op, (t1, t2, t3), src, num_nodes, problem)
            return t1.new_empty(_out_shape(op, t1, src, num_nodes, problem))

        return impl

    def setup_context(ctx, inputs, output):
        t1, t2, t3, src, dst, num_nodes, problem, chunk_size = inputs
        ctx.save_for_backward(t1, t2, t3, src, dst)
        ctx.meta = (num_nodes, problem, chunk_size)

    ops = torch.ops.te3nn

    def backward_a(ctx, grad):
        x, y, w, src, dst = ctx.saved_tensors
        n, m = ctx.needs_input_grad, ctx.meta
        return (
            ops.sform_b(grad, y, w, src, dst, *m) if n[0] else None,
            ops.sform_c(grad, x, w, src, dst, *m) if n[1] else None,
            ops.sform_d(grad, x, y, src, dst, *m) if n[2] else None,
        ) + (None,) * 5

    def backward_b(ctx, grad):
        g, y, w, src, dst = ctx.saved_tensors
        n, m = ctx.needs_input_grad, ctx.meta
        return (
            ops.sform_a(grad, y, w, src, dst, *m) if n[0] else None,
            ops.sform_c(g, grad, w, src, dst, *m) if n[1] else None,
            ops.sform_d(g, grad, y, src, dst, *m) if n[2] else None,
        ) + (None,) * 5

    def backward_c(ctx, grad):
        g, x, w, src, dst = ctx.saved_tensors
        n, m = ctx.needs_input_grad, ctx.meta
        return (
            ops.sform_a(x, grad, w, src, dst, *m) if n[0] else None,
            ops.sform_b(g, grad, w, src, dst, *m) if n[1] else None,
            ops.sform_d(g, x, grad, src, dst, *m) if n[2] else None,
        ) + (None,) * 5

    def backward_d(ctx, grad):
        g, x, y, src, dst = ctx.saved_tensors
        n, m = ctx.needs_input_grad, ctx.meta
        return (
            ops.sform_a(x, y, grad, src, dst, *m) if n[0] else None,
            ops.sform_b(g, y, grad, src, dst, *m) if n[1] else None,
            ops.sform_c(g, x, grad, src, dst, *m) if n[2] else None,
        ) + (None,) * 5

    for name, op, backward in (
        ("a", sform_a_op, backward_a),
        ("b", sform_b_op, backward_b),
        ("c", sform_c_op, backward_c),
        ("d", sform_d_op, backward_d),
    ):
        op.register_fake(fake(name))
        op.register_autograd(backward, setup_context=setup_context)
    return True


HAS_CUSTOM_OP = _define_custom_ops()


def _call(op: str, t1, t2, t3, src, dst, num_nodes, problem: str, chunk_size: int, impl: str):
    if impl not in ("auto", "custom_op", "function"):
        raise ValueError(f"impl must be 'auto', 'custom_op' or 'function', got {impl!r}")
    if impl == "custom_op" and not HAS_CUSTOM_OP:
        raise RuntimeError("te3nn custom operators are not available (they need torch.library.custom_op, torch >= 2.4)")
    dtype = _active_autocast_dtype(t1)
    if (
        dtype is not None
        and t2.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and t3.dtype in (torch.float32, torch.float16, torch.bfloat16)
    ):
        # Cast before autograd saves the operands so its closure uses the forward computation dtype.
        t1, t2, t3 = t1.to(dtype=dtype), t2.to(dtype=dtype), t3.to(dtype=dtype)
    if HAS_CUSTOM_OP and impl != "function":
        return getattr(torch.ops.te3nn, "sform_" + op)(t1, t2, t3, src, dst, num_nodes, problem, chunk_size)
    return _FUNCTIONS[op].apply(t1, t2, t3, src, dst, num_nodes, problem, chunk_size)


def sform_a(x, y, w, src, dst, num_nodes, problem: str, chunk_size: int = 0, impl: str = "auto") -> Tensor:
    r"""Convolution ``A(x, y, w)[n] = sum_{e: dst_e = n} TP(x[src_e], y[e], w[e])`` (``[num_nodes, dim_out]``).

    Parameters
    ----------
    x : `torch.Tensor`
        node features ``[num_nodes, dim_in1]``
    y : `torch.Tensor`
        edge features ``[E, dim_in2]``
    w : `torch.Tensor`
        per-edge weights ``[E, weight_numel]``
    src, dst : `torch.Tensor`
        int64 ``[E]``
    num_nodes : int
    problem : str
        problem string returned by `register_problem` (``ir.problem``)
    chunk_size : int
        edges per chunk; ``<= 0`` picks a default
    impl : {"auto", "custom_op", "function"}
        ``"auto"`` uses the ``te3nn::`` custom operator when available, else `torch.autograd.Function`
    """
    return _call("a", x, y, w, src, dst, num_nodes, problem, chunk_size, impl)


def sform_b(g, y, w, src, dst, num_nodes, problem: str, chunk_size: int = 0, impl: str = "auto") -> Tensor:
    r"""``B(g, y, w) = dS/dx``: scatter of the vector-Jacobian product to the sources (``[num_nodes, dim_in1]``)."""
    return _call("b", g, y, w, src, dst, num_nodes, problem, chunk_size, impl)


def sform_c(g, x, w, src, dst, num_nodes, problem: str, chunk_size: int = 0, impl: str = "auto") -> Tensor:
    r"""``C(g, x, w) = dS/dy`` (``[E, dim_in2]``)."""
    return _call("c", g, x, w, src, dst, num_nodes, problem, chunk_size, impl)


def sform_d(g, x, y, src, dst, num_nodes, problem: str, chunk_size: int = 0, impl: str = "auto") -> Tensor:
    r"""``D(g, x, y) = dS/dw`` (``[E, weight_numel]``)."""
    return _call("d", g, x, y, src, dst, num_nodes, problem, chunk_size, impl)
