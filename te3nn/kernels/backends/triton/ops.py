r"""``te3nn::sform_{a,b,c,d,cd}_triton``: the S-form operators on the Triton kernels, with their own autograd closure.

The operators are defined with `torch.library.triton_op`, so that the Triton kernels launched through
`torch.library.wrap_triton` are visible to torch.compile / Inductor and to AOTInductor (`torch.export` keeps them as
``te3nn.sform_*_triton`` nodes). Their signature is the one of the P1 operators of `te3nn.kernels.ops` plus the graph
tensors (the ``num_nodes + 1`` row pointers and the stable sorting permutations of `te3nn.kernels.Graph`)::

    sform_a_triton(x, y, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes, problem, variant) -> out
    sform_b_triton(g, y, w, ...) -> dx      sform_c_triton(g, x, w, ...) -> dy      sform_d_triton(g, x, y, ...) -> dw
    sform_cd_triton(g, x, y, w, ...) -> (dy, dw)

``problem`` is the self-describing problem string (``ir.problem``) and ``variant`` the launch variant
(`te3nn.kernels.backends.triton.launch.variant`: block configuration and a digest of the generated sources), a constant
of every traced graph so that compile caches never mix kernels of different configurations or code generations; the
Python entry points below take the current variant when it is omitted. ``src_perm`` / ``src_rowptr`` may be empty when no
``B`` is ever needed (``x`` does not require grad). The closure is the one of P1 (``A``'s backward calls ``B, C, D``,
...) except that the two edge kernels are fused whenever both edge gradients are needed: ``A``'s and ``B``'s backward run
the ``CD`` kernels (one launch per merged in2 class or group) instead of a ``C`` and a ``D``, and ``CD``'s own backward
again uses ``CD`` for its two edge gradients. ``needs_input_grad`` is respected and only the inputs are saved for
backward. `torch.autograd` is supported to any order; the functorch transforms (``torch.func.grad``, ``jacrev``, ...)
are not (torch 2.11 does not apply ``register_autograd`` formulas under them).

On CPU without ``TRITON_INTERPRET=1``, on CUDA devices older than sm_80 (unless ``TE3NN_TRITON_ALLOW_SM70=1``) or for a
problem the Triton kernels do not support, the operators evaluate the folded kernels instead, so they are usable on any
device. To run a saved ``torch.export`` program with these operators in a fresh process, import this module first.

**Eager fast path.** Outside of tracing the Python entry points bypass the `torch.library` dispatch (about 70 us per
call): they run the operator implementations directly, through one `torch.autograd.Function` per operator (``_FastA``
... ``_FastCD``: they save the inputs as the operators' ``setup_context`` does and run the same backward formulas) when
a graph is recorded, and without one otherwise. Native static convolutions also group higher-order contractions into
multiterm launches in eager mode. Eligible first adjoints run B, C and D together over source CSR rows. Non-magnetic
O(3) double adjoints factor the product rule in one destination kernel and the requested source kernels. Both orders
reduce edge-gradient partials in a fixed order. The `triton_op` path is kept whenever anything might trace
or intercept the call: torch.compile / dynamo, torch.export, make_fx, fake / functional / proxy or any other dispatch
mode (e.g. ``FlopCounterMode``), a ``__torch_function__`` mode, functorch transforms, ``torch.jit.trace``, or tensor
subclasses. With the profiler on, a fast call is recorded under the operator's name. ``TE3NN_TRITON_FASTPATH=0`` (read
at import) or `set_fast_path` turn the fast path off.

Warm BCD bundles and independent double-adjoint kernels use the caller's CUDA stream and one worker. A join on the
caller stream protects their shared operands and precedes the dy reduction. Other eager gradients can opt into
two-stream overlap with ``TE3NN_TRITON_BACKWARD_STREAMS=1`` or ``auto`` (at least 8192 edges). Set
``TE3NN_TRITON_BACKWARD_STREAMS=0`` to keep all launches on the caller's stream.

``te3nn::nosoc_triton`` is the separate five-slot scalar form for standard decoupled CG bodies. A graph saved with
this operator can be loaded after importing this module, without constructing a convolution or warming the IR registry.
"""
import os
from functools import lru_cache
from typing import Optional, Tuple

import torch
from torch import Tensor
from torch.autograd import profiler as _profiler

from ... import ops as _p1
from ...ir import dual_edge_layout
from . import launch

__all__ = ["HAS_TRITON_OP", "sform_a", "sform_b", "sform_c", "sform_d", "sform_cd", "set_fast_path", "fast_path_enabled"]


def _graph_checks(src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes, need_src_csr=False):
    num_edges = src.shape[0]
    rowptr_sizes = (num_nodes + 1, 2 * num_nodes + 1)  # eager degree order may follow the CSR offsets
    return [
        ("src", src, num_edges),
        ("dst", dst, num_edges),
        ("dst_perm", dst_perm, num_edges),
        ("dst_rowptr", dst_rowptr, rowptr_sizes),
        ("src_perm", src_perm, num_edges if need_src_csr else (num_edges, 0)),
        ("src_rowptr", src_rowptr, rowptr_sizes if need_src_csr else rowptr_sizes + (0,)),
    ]


def _folded(op: str, t1, t2, t3, src, dst, num_nodes, problem):
    """The P1 folded kernels (``te3nn::sform_*`` custom operators when available)."""
    if _p1.HAS_CUSTOM_OP:
        return getattr(torch.ops.te3nn, "sform_" + op)(t1, t2, t3, src, dst, num_nodes, problem, 0)
    return _p1._run(op, t1, t2, t3, src, dst, num_nodes, problem, 0)


def _impl_a(
    x, y, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes: int, problem: str, variant: str, tracing=None
):
    plan = launch.get_plan(problem)  # (memoized per problem string)
    ir = plan.ir
    launch.check_inputs(
        "a",
        ir,
        num_nodes,
        node=[("x", x, ir.dim_in1)],
        edge=[("y", y, ir.dim_in2), ("w", w, ir.weight_numel)],
        graph=_graph_checks(src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes),
    )
    impl = launch.eager_impl_for(x, plan, tracing)
    if impl == "folded":
        return _folded("a", x, y, w, src, dst, num_nodes, problem)
    return launch.run_a(
        x, y, w, src, dst_perm, dst_rowptr, num_nodes, problem, variant, tracing, plan=plan, interpret=impl == "interpreter"
    )


def _impl_b(
    g, y, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes: int, problem: str, variant: str, tracing=None
):
    plan = launch.get_plan(problem)
    ir = plan.ir
    impl = launch.eager_impl_for(g, plan, tracing)
    folded = impl == "folded"
    launch.check_inputs(
        "b",
        ir,
        num_nodes,
        node=[("g", g, ir.dim_out)],
        edge=[("y", y, ir.dim_in2), ("w", w, ir.weight_numel)],
        graph=_graph_checks(src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes, need_src_csr=not folded),
    )
    if folded:
        return _folded("b", g, y, w, src, dst, num_nodes, problem)
    return launch.run_b(
        g, y, w, dst, src_perm, src_rowptr, num_nodes, problem, variant, tracing, plan=plan, interpret=impl == "interpreter"
    )


def _check_edge_op(name, ir, g, x, edge, graph, num_nodes):
    launch.check_inputs(
        name,
        ir,
        num_nodes,
        node=[("g", g, ir.dim_out), ("x", x, ir.dim_in1)],
        edge=edge,
        graph=_graph_checks(*graph, num_nodes),
    )


def _impl_c(
    g, x, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes: int, problem: str, variant: str, tracing=None
):
    plan = launch.get_plan(problem)
    ir = plan.ir
    graph = (src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr)
    _check_edge_op("c", ir, g, x, [("w", w, ir.weight_numel)], graph, num_nodes)
    impl = launch.eager_impl_for(g, plan, tracing)
    if impl == "folded":
        return _folded("c", g, x, w, src, dst, num_nodes, problem)
    return launch.run_cd(
        g,
        x,
        None,
        w,
        src,
        dst,
        problem,
        compute_dy=True,
        compute_dw=False,
        variant=variant,
        tracing=tracing,
        plan=plan,
        interpret=impl == "interpreter",
    )[0]


def _impl_d(
    g, x, y, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes: int, problem: str, variant: str, tracing=None
):
    plan = launch.get_plan(problem)
    ir = plan.ir
    graph = (src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr)
    _check_edge_op("d", ir, g, x, [("y", y, ir.dim_in2)], graph, num_nodes)
    impl = launch.eager_impl_for(g, plan, tracing)
    if impl == "folded":
        return _folded("d", g, x, y, src, dst, num_nodes, problem)
    return launch.run_cd(
        g,
        x,
        y,
        None,
        src,
        dst,
        problem,
        compute_dy=False,
        compute_dw=True,
        variant=variant,
        tracing=tracing,
        plan=plan,
        interpret=impl == "interpreter",
    )[1]


def _impl_cd(
    g, x, y, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes: int, problem: str, variant: str, tracing=None
) -> Tuple[Tensor, Tensor]:
    plan = launch.get_plan(problem)
    ir = plan.ir
    graph = (src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr)
    _check_edge_op("cd", ir, g, x, [("y", y, ir.dim_in2), ("w", w, ir.weight_numel)], graph, num_nodes)
    impl = launch.eager_impl_for(g, plan, tracing)
    if impl == "folded":
        return _folded("c", g, x, w, src, dst, num_nodes, problem), _folded("d", g, x, y, src, dst, num_nodes, problem)
    return launch.run_cd(
        g,
        x,
        y,
        w,
        src,
        dst,
        problem,
        compute_dy=True,
        compute_dw=True,
        variant=variant,
        tracing=tracing,
        plan=plan,
        interpret=impl == "interpreter",
    )


# ---------------------------------------------------------------------------------------------------------------------
# Python entry points (the operators are looked up at call time so that a reload keeps working)


def _v(problem: str, variant: Optional[str]) -> str:
    return launch.variant(problem) if variant is None else variant


_FAST_PATH = [os.environ.get("TE3NN_TRITON_FASTPATH", "1") != "0"]


def set_fast_path(enabled: bool) -> None:
    """Turn the eager fast path on or off (process-wide; on unless ``TE3NN_TRITON_FASTPATH=0`` at import)."""
    _FAST_PATH[0] = bool(enabled)


def fast_path_enabled() -> bool:
    """Whether eager calls may bypass the `torch.library` dispatch (see the module docstring)."""
    return _FAST_PATH[0]


def _eager(tensors, wrappable: int = 3) -> bool:
    """True when a call may launch directly: the fast path is on and nothing traces (dynamo, jit) or intercepts the call
    (no dispatch or ``__torch_function__`` mode, no functorch transform, plain tensors: `launch.plain_eager`)."""
    return (
        launch.plain_eager(tensors, wrappable) and _FAST_PATH[0]
    )  # (under dynamo plain_eager is false first: no guard on the flag)


def _fast(function, impl, name: str, args, x, y, w):
    """Fast call: ``function.apply`` when autograd records a graph, else the implementation itself."""
    if _profiler._is_profiler_enabled:
        with _profiler.record_function(name):
            return _fast_call(function, impl, args, x, y, w)
    return _fast_call(function, impl, args, x, y, w)


def _fast_call(function, impl, args, x, y, w):
    if torch.is_grad_enabled() and (x.requires_grad or y.requires_grad or w.requires_grad):
        return function.apply(*args)
    return impl(*args, tracing=False)


def _fast_a(x, y, w, *graph_and_meta):
    """Call from the runner after its plain-eager check."""
    return _fast(_FastA, _impl_a, "te3nn::sform_a_triton", (x, y, w) + graph_and_meta, x, y, w)


def _runner_a(x, y, w, graph, num_nodes, problem, plan, variant, resolved, submit=None):
    """The runner owns the validated graph and its six CSR tensors. Features and weights are caller-owned."""
    src, _, dst_perm, dst_rowptr, _, _ = graph
    ir = plan.ir
    if x.device != src.device or x.device != y.device or x.device != w.device or x.dtype != y.dtype or x.dtype != w.dtype:
        raise TypeError("te3nn Triton sform_a: inputs must share device and floating dtype with graph indices on that device")
    edges = src.numel()
    if x.ndim != 2 or x.size(0) != num_nodes or x.size(1) != ir.dim_in1:
        raise ValueError(f"x must have shape [{num_nodes}, {ir.dim_in1}]")
    if y.ndim != 2 or y.size(0) != edges or y.size(1) != ir.dim_in2:
        raise ValueError(f"y must have shape [{edges}, {ir.dim_in2}]")
    if w.ndim != 2 or w.size(0) != edges or w.size(1) != ir.weight_numel:
        raise ValueError(f"w must have shape [{edges}, {ir.weight_numel}]")
    if torch.is_grad_enabled() and (x.requires_grad or y.requires_grad or w.requires_grad):
        return _RunnerA.apply(x, y, w, *graph, num_nodes, problem, variant, plan, resolved, submit)
    return launch.run_a(
        x,
        y,
        w,
        src,
        dst_perm,
        dst_rowptr,
        num_nodes,
        problem,
        variant,
        False,
        plan=plan,
        interpret=False,
        resolved=resolved,
        submit=submit,
    )


def sform_a(x, y, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes: int, problem: str, variant=None):
    r"""``A(x, y, w)``: the convolution ``[num_nodes, dim_out]`` (``te3nn::sform_a_triton``)."""
    args = (x, y, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes, problem, _v(problem, variant))
    if _eager(args[:9]):
        return _fast(_FastA, _impl_a, "te3nn::sform_a_triton", args, x, y, w)
    return torch.ops.te3nn.sform_a_triton(*args)


def sform_b(g, y, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes: int, problem: str, variant=None):
    r"""``B(g, y, w) = dS/dx`` (``[num_nodes, dim_in1]``); needs the src CSR."""
    args = (g, y, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes, problem, _v(problem, variant))
    if _eager(args[:9]):
        return _fast(_FastB, _impl_b, "te3nn::sform_b_triton", args, g, y, w)
    return torch.ops.te3nn.sform_b_triton(*args)


def sform_c(g, x, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes: int, problem: str, variant=None):
    r"""``C(g, x, w) = dS/dy`` (``[E, dim_in2]``)."""
    args = (g, x, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes, problem, _v(problem, variant))
    if _eager(args[:9]):
        return _fast(_FastC, _impl_c, "te3nn::sform_c_triton", args, g, x, w)
    return torch.ops.te3nn.sform_c_triton(*args)


def sform_d(g, x, y, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes: int, problem: str, variant=None):
    r"""``D(g, x, y) = dS/dw`` (``[E, weight_numel]``)."""
    args = (g, x, y, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes, problem, _v(problem, variant))
    if _eager(args[:9]):
        return _fast(_FastD, _impl_d, "te3nn::sform_d_triton", args, g, x, y)
    return torch.ops.te3nn.sform_d_triton(*args)


def sform_cd(
    g, x, y, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes: int, problem: str, variant=None
) -> Tuple[Tensor, Tensor]:
    r"""``(C(g, x, w), D(g, x, y))`` with one fused launch per merged in2 class or group."""
    args = (g, x, y, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes, problem, _v(problem, variant))
    if _eager(args[:10], 4):
        if _profiler._is_profiler_enabled:
            with _profiler.record_function("te3nn::sform_cd_triton"):
                out = _fast_cd(args)
        else:
            out = _fast_cd(args)
    else:
        out = torch.ops.te3nn.sform_cd_triton(*args)
    return out[0], out[1]


def _fast_cd(args):
    g, x, y, w = args[:4]
    if torch.is_grad_enabled() and (g.requires_grad or x.requires_grad or y.requires_grad or w.requires_grad):
        return _FastCD.apply(*args)
    return _impl_cd(*args, tracing=False)


def _edge_grads(g, x, y, w, graph, meta, need_dy: bool, need_dw: bool) -> Tuple[Optional[Tensor], Optional[Tensor]]:
    """``(C(g, x, w), D(g, x, y))`` as needed: one CD launch when both are, else the C or D variant."""
    if need_dy and need_dw:
        return sform_cd(g, x, y, w, *graph, *meta)
    if need_dy:
        return sform_c(g, x, w, *graph, *meta), None
    if need_dw:
        return None, sform_d(g, x, y, *graph, *meta)
    return None, None


def _stream_policy():
    raw = os.getenv("TE3NN_TRITON_BACKWARD_STREAMS")
    if raw == "1":
        return True
    if raw == "auto":
        return None
    return False


_BACKWARD_STREAMS = _stream_policy()
_MIN_OVERLAP_EDGES = 8192


def _overlap_allowed(num_edges):
    if _BACKWARD_STREAMS is None:
        return num_edges >= _MIN_OVERLAP_EDGES
    return _BACKWARD_STREAMS and num_edges > 0


@lru_cache(maxsize=None)
def _edge_stream(device):
    return torch.cuda.Stream(device=device)


def _parallel_grads(node_grad, node_args, edge_args, parallel):
    """Fork independent edge gradients onto a second stream and join before returning to autograd."""
    g, x, y, w, graph, _, need_dy, need_dw = edge_args
    if (
        parallel
        and node_grad is not None
        and (need_dy or need_dw)
        and g.device.type == "cuda"
        and _overlap_allowed(graph[0].numel())
        and launch.plain_eager((g, x, y, w, *graph[:2]), 4)
    ):
        device = g.device
        with launch._device_guard(g, False):
            if not torch.cuda.is_current_stream_capturing():
                primary, side = torch.cuda.current_stream(device), _edge_stream(device)
                if primary != side:  # a higher-order edge op may already run on the cached stream
                    side.wait_stream(primary)
                    node = node_grad(*node_args)
                    # Both streams are on the device guarded above and that stream is already known.
                    torch.cuda.set_stream(side)
                    try:
                        # The two streams consume disjoint outputs, but their input storage can belong to either
                        # stream or to the caller. Record the side uses for the caching allocator before launching.
                        for tensor in (g, x, y if need_dw else None, w if need_dy else None, *graph[:2]):
                            if tensor is not None:
                                tensor.record_stream(side)
                        edge = _edge_grads(*edge_args)
                    finally:
                        torch.cuda.set_stream(primary)
                    primary.wait_stream(side)
                    for tensor in edge:
                        if tensor is not None:
                            tensor.record_stream(primary)
                    return node, edge
    return (None if node_grad is None else node_grad(*node_args)), _edge_grads(*edge_args)


def _add(a: Optional[Tensor], b: Optional[Tensor]) -> Optional[Tensor]:
    if a is None:
        return b
    if b is None:
        return a
    return a + b


_NONE9 = (None,) * 9  # the six graph tensors, num_nodes, problem and variant


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:-3])
    ctx.meta = tuple(inputs[-3:])
    # an unused output (e.g. the dw of a fused CD whose consumer only needs dy) gets None instead of a zero tensor, so
    # the backward formulas skip its terms instead of launching kernels on zeros
    ctx.set_materialize_grads(False)


def _backward_a(ctx, grad, parallel=False):
    if grad is None:
        return (None,) * 12
    saved = ctx.saved_tensors
    x, y, w, graph = saved[0], saved[1], saved[2], saved[3:]
    n, m = ctx.needs_input_grad, ctx.meta
    if parallel and _eager((grad, x, y, w), 4):
        plan = _native_a_plan(grad, graph, m, n[0])
        bcd = plan is not None and plan.bcd_enabled(m[2], grad.device, launch.interpret_mode())
        if plan is not None and (bcd or not _overlap_allowed(graph[0].numel())):
            if not torch.is_grad_enabled():
                split_cd = getattr(ctx, "split_cd", False)
                return _first_adjoint(plan, (grad, x, y, w), graph, m, n[:3], split_cd=split_cd) + _NONE9
            use_adjoint = bcd
            if not use_adjoint:
                config, policy = launch.parse_variant(m[2]), launch.merged.parse_merge(m[2])
                use_adjoint = (
                    plan.operator_node_budget("a", config, policy, grad.dtype)
                    and (not n[0] or plan.operator_node_budget("b", config, policy, grad.dtype))
                    and (not (n[1] or n[2]) or plan._static_cd_enabled(grad.dtype, config, policy, grad.device))
                )
            if use_adjoint:
                ctx.split_cd = grad.dtype == torch.float64 and plan.single_term_adjoint(grad.dtype)
                values = _FastBackwardA.apply(n[:3], ctx.split_cd, grad, x, y, w, *graph, *m)
                return values + _NONE9
    gx, (gy, gw) = _parallel_grads(
        sform_b if n[0] else None,
        (grad, y, w, *graph, *m),
        (grad, x, y, w, graph, m, n[1], n[2]),
        parallel,
    )
    return (gx, gy, gw) + _NONE9


def _backward_b(ctx, grad, parallel=False):
    if grad is None:
        return (None,) * 12
    saved = ctx.saved_tensors
    g, y, w, graph = saved[0], saved[1], saved[2], saved[3:]
    n, m = ctx.needs_input_grad, ctx.meta
    gg, (gy, gw) = _parallel_grads(
        sform_a if n[0] else None,
        (grad, y, w, *graph, *m),
        (g, grad, y, w, graph, m, n[1], n[2]),
        parallel,
    )
    return (gg, gy, gw) + _NONE9


def _backward_c(ctx, grad):
    if grad is None:
        return (None,) * 12
    saved = ctx.saved_tensors
    g, x, w, graph = saved[0], saved[1], saved[2], saved[3:]
    n, m = ctx.needs_input_grad, ctx.meta
    return (
        sform_a(x, grad, w, *graph, *m) if n[0] else None,
        sform_b(g, grad, w, *graph, *m) if n[1] else None,
        sform_d(g, x, grad, *graph, *m) if n[2] else None,
    ) + _NONE9


def _backward_d(ctx, grad):
    if grad is None:
        return (None,) * 12
    saved = ctx.saved_tensors
    g, x, y, graph = saved[0], saved[1], saved[2], saved[3:]
    n, m = ctx.needs_input_grad, ctx.meta
    return (
        sform_a(x, y, grad, *graph, *m) if n[0] else None,
        sform_b(g, y, grad, *graph, *m) if n[1] else None,
        sform_c(g, x, grad, *graph, *m) if n[2] else None,
    ) + _NONE9


def _cd_node_grads(g, x, y, w, graph, m, grad_dy, grad_dw, n):
    gg = gx = None
    if n[0]:
        gg = _add(
            sform_a(x, grad_dy, w, *graph, *m) if grad_dy is not None else None,
            sform_a(x, y, grad_dw, *graph, *m) if grad_dw is not None else None,
        )
    if n[1]:
        gx = _add(
            sform_b(g, grad_dy, w, *graph, *m) if grad_dy is not None else None,
            sform_b(g, y, grad_dw, *graph, *m) if grad_dw is not None else None,
        )
    return gg, gx


def _backward_cd(ctx, grad_dy, grad_dw, parallel=False):
    if grad_dy is None and grad_dw is None:
        return (None,) * 13
    saved = ctx.saved_tensors
    g, x, y, w, graph = saved[0], saved[1], saved[2], saved[3], saved[4:]
    n, m = ctx.needs_input_grad, ctx.meta
    # d/dy <grad_dw, D(g, x, y)> = C(g, x, grad_dw) and d/dw <grad_dy, C(g, x, w)> = D(g, x, grad_dy):
    # both edge gradients are again one fused CD(g, x, grad_dy, grad_dw)
    node, (gy, gw) = _parallel_grads(
        _cd_node_grads if n[0] or n[1] else None,
        (g, x, y, w, graph, m, grad_dy, grad_dw, n),
        (g, x, grad_dy, grad_dw, graph, m, n[2] and grad_dw is not None, n[3] and grad_dy is not None),
        parallel,
    )
    gg, gx = node if node is not None else (None, None)
    return (gg, gx, gy, gw) + _NONE9


# The omitted operand of S(g, x, y, w) determines the partial operator.
_S_OPERANDS = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
# O2 returns (dg, dx, dy, dw). O3 also differentiates (gx, gy, gw),
# whose edge cotangents can share the same combined C/D launch.
_EDGE_RESULT_PAIRS = ((2, 3), (5, 6))


def _native_a_plan(grad, graph, meta, need_dx):
    plan = launch.get_plan(meta[1])
    if grad.device.type == "cpu" and not launch.interpret_mode():
        return None
    if launch.eager_impl_for(grad, plan, False) == "folded":
        return None
    num_nodes = meta[0]
    if need_dx and (graph[4].shape != graph[0].shape or graph[5].shape[0] not in (num_nodes + 1, 2 * num_nodes + 1)):
        return None
    return plan


def _first_adjoint(plan, inputs, graph, meta, needs, *, split_cd=False):
    """The forward verified the native operands and graph before saving them."""
    g, x, y, w = inputs
    src, dst, _, _, src_perm, src_rowptr = graph
    num_nodes, problem, variant = meta
    need_dx, need_dy, need_dw = needs
    interpret = launch.interpret_mode()
    fused = launch.run_bcd(
        g,
        x,
        y,
        w,
        src,
        dst,
        src_perm,
        src_rowptr,
        num_nodes,
        problem,
        needs,
        variant,
        plan=plan,
        interpret=interpret,
    )
    if fused is not None:
        return fused
    split_cd = split_cd and need_dy and need_dw
    dx = (
        launch.run_b(g, y, w, dst, src_perm, src_rowptr, num_nodes, problem, variant, False, plan=plan, interpret=interpret)
        if need_dx
        else None
    )
    dy, dw = (
        launch.run_cd(
            g,
            x,
            y,
            w,
            src,
            dst,
            problem,
            compute_dy=need_dy,
            compute_dw=need_dw and not split_cd,
            variant=variant,
            tracing=False,
            plan=plan,
            interpret=interpret,
        )
        if need_dy or need_dw
        else (None, None)
    )
    if split_cd:
        # Higher adjoints of large FP64 plans reuse C and D independently.
        # Warming both masks here also covers a terminal backward through this saved forward.
        _, dw = launch.run_cd(
            g,
            x,
            y,
            None,
            src,
            dst,
            problem,
            compute_dy=False,
            compute_dw=True,
            variant=variant,
            tracing=False,
            plan=plan,
            interpret=interpret,
        )
    return dx, dy, dw


def _adjoint_program(program, cotangents, needs):
    """Insert each cotangent into the omitted slot, then omit the slot being differentiated."""
    result = [[] for _ in needs]
    for index, (terms, cotangent) in enumerate(zip(program, cotangents)):
        if cotangent is None:
            continue
        for op, args in terms:
            physical = [None] * 4
            physical[op] = len(needs) + index
            for slot, arg in zip(_S_OPERANDS[op], args):
                physical[slot] = arg
            for slot, arg in zip(_S_OPERANDS[op], args):
                if needs[arg]:
                    result[arg].append((slot, tuple(physical[i] for i in _S_OPERANDS[slot])))
    return tuple(tuple(terms) for terms in result)


def _save_adjoint(ctx, inputs, graph, meta, program, needs):
    # Save an operand only when it appears in the derivative of a requested
    # output. This avoids retaining weight-sized buffers solely as placeholders.
    used = set()
    for terms in program:
        for _, args in terms:
            for i in args:
                if any(j != i and needs[j] for j in args):
                    used.add(i)
    ctx.save_for_backward(*(value if i in used else None for i, value in enumerate(inputs)), *graph)
    ctx.meta = meta
    ctx.program = program
    ctx.set_materialize_grads(False)


def _standard_terms(terms, graph, meta, *, accumulate=False):
    result = None
    fns = (sform_a, sform_b, sform_c, sform_d)
    for op, operands in terms:
        value = fns[op](*operands, *graph, *meta)
        if result is not None and accumulate:
            result.add_(value)
        else:
            result = _add(result, value)
    return result


@lru_cache(maxsize=128)
def _o2_operands(program):
    """The adjoint program already encodes structural zeros and partial requires_grad."""
    used = {i for group in program for _, args in group for i in args}
    return tuple(bool(group) for group in program), tuple(i in used for i in range(7))


def _evaluate_adjoint(program, inputs, graph, meta, *, fused):
    if fused and len(inputs) == 11 and len(program) == 7:
        # The canonical third adjoint differentiates the four double-adjoint outputs.
        needs, used = _o3_operands(program)
        values = tuple(value if keep else None for value, keep in zip(inputs, used))
        result = launch.run_o3(values, graph, meta, needs, plan=launch.get_plan(meta[1]), interpret=launch.interpret_mode())
        if result is not None:
            return result
    if fused and len(inputs) == 7 and len(program) == 4:
        # Only the first adjoint's derivative has the seven slots g,x,y,w,rx,ry,rw.
        # Pruning before normalization avoids copying unused non-contiguous operands.
        needs, used = _o2_operands(program)
        values = tuple(t if keep else None for t, keep in zip(inputs, used))
        result = launch.run_o2(values, graph, meta, needs, plan=launch.get_plan(meta[1]), interpret=launch.interpret_mode())
        if result is not None:
            return result
    terms = tuple(tuple((op, tuple(inputs[i] for i in args)) for op, args in out) for out in program)
    if not fused:
        return tuple(_standard_terms(t, graph, meta) for t in terms)
    src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr = graph
    num_nodes, problem, variant = meta
    plan, interpret = launch.get_plan(problem), launch.interpret_mode()
    results = [None] * len(terms)
    for c_index, d_index in _EDGE_RESULT_PAIRS:
        if d_index < len(terms):
            c, d = terms[c_index], terms[d_index]
            if c or d:
                pair = launch.run_cd_multi(
                    tuple(args for _, args in c),
                    tuple(args for _, args in d),
                    src,
                    dst,
                    problem,
                    variant,
                    plan=plan,
                    interpret=interpret,
                )
                if pair is not None:
                    results[c_index], results[d_index] = pair
    for index, group in enumerate(terms):
        if group and results[index] is None:
            op = group[0][0]
            if op == 0:
                results[index] = launch.run_a_multi(
                    tuple(args for _, args in group),
                    src,
                    dst_perm,
                    dst_rowptr,
                    num_nodes,
                    problem,
                    variant,
                    plan=plan,
                    interpret=interpret,
                )
            elif op == 1:
                results[index] = launch.run_b_multi(
                    tuple(args for _, args in group),
                    dst,
                    src_perm,
                    src_rowptr,
                    num_nodes,
                    problem,
                    variant,
                    plan=plan,
                    interpret=interpret,
                )
            if results[index] is None:
                results[index] = _standard_terms(group, graph, meta, accumulate=True)
    return tuple(results)


@lru_cache(maxsize=128)
def _o3_operands(program):
    """Return requested third-adjoint outputs and the operands used by their terms."""
    used = {index for group in program for _, args in group for index in args}
    return tuple(bool(group) for group in program), tuple(index in used for index in range(11))


class _FastBackwardA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, needs, split_cd, g, x, y, w, *graph_and_meta):
        graph, meta = graph_and_meta[:6], graph_and_meta[6:]
        inputs = (g, x, y, w)
        program = tuple(((op, _S_OPERANDS[op]),) if need else () for op, need in enumerate(needs, 1))
        _save_adjoint(ctx, inputs, graph, meta, program, ctx.needs_input_grad[2:6])
        return _first_adjoint(launch.get_plan(meta[1]), inputs, graph, meta, needs, split_cd=split_cd)

    @staticmethod
    def backward(ctx, *cotangents):
        inputs, graph = ctx.saved_tensors[:4] + cotangents, ctx.saved_tensors[4:]
        program = _adjoint_program(ctx.program, cotangents, ctx.needs_input_grad[2:6])
        fused = _eager(inputs, len(inputs))
        if fused and torch.is_grad_enabled() and any(program):
            results = _FastDoubleBackwardA.apply(program, *inputs, *graph, *ctx.meta)
        else:
            results = _evaluate_adjoint(program, inputs, graph, ctx.meta, fused=fused)
        return (None, None) + results + _NONE9


class _FastDoubleBackwardA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, program, *args):
        inputs, graph, meta = args[:7], args[7:13], args[13:]
        _save_adjoint(ctx, inputs, graph, meta, program, ctx.needs_input_grad[1:8])
        return _evaluate_adjoint(program, inputs, graph, meta, fused=True)

    @staticmethod
    def backward(ctx, *cotangents):
        inputs, graph = ctx.saved_tensors[:7] + cotangents, ctx.saved_tensors[7:]
        program = _adjoint_program(ctx.program, cotangents, ctx.needs_input_grad[1:8])
        # Preserve PyTorch's autograd graph for fourth and higher derivatives.
        fused = not torch.is_grad_enabled() and _eager(inputs, len(inputs))
        return (None,) + _evaluate_adjoint(program, inputs, graph, ctx.meta, fused=fused) + _NONE9


# ---------------------------------------------------------------------------------------------------------------------
# eager fast path: the same implementations and closure as autograd Functions (combined forward(ctx, ...): no per-call
# signature binding)


class _FastA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        _setup_context(ctx, args, None)
        return _impl_a(*args, tracing=False)

    @staticmethod
    def backward(ctx, grad):
        return _backward_a(ctx, grad, parallel=True)


class _RunnerA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, w, src, dst, dp, dr, sp, sr, nodes, problem, variant, plan, resolved, submit):
        _setup_context(ctx, (x, y, w, src, dst, dp, dr, sp, sr, nodes, problem, variant), None)
        return launch.run_a(
            x, y, w, src, dp, dr, nodes, problem, variant, False, plan=plan, interpret=False, resolved=resolved, submit=submit
        )

    @staticmethod
    def backward(ctx, grad):
        return _backward_a(ctx, grad, parallel=True) + (None, None, None)


class _FastB(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        _setup_context(ctx, args, None)
        return _impl_b(*args, tracing=False)

    @staticmethod
    def backward(ctx, grad):
        return _backward_b(ctx, grad, parallel=True)


class _FastC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        _setup_context(ctx, args, None)
        return _impl_c(*args, tracing=False)

    @staticmethod
    def backward(ctx, grad):
        return _backward_c(ctx, grad)


class _FastD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        _setup_context(ctx, args, None)
        return _impl_d(*args, tracing=False)

    @staticmethod
    def backward(ctx, grad):
        return _backward_d(ctx, grad)


class _FastCD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        _setup_context(ctx, args, None)
        return _impl_cd(*args, tracing=False)

    @staticmethod
    def backward(ctx, grad_dy, grad_dw):
        return _backward_cd(ctx, grad_dy, grad_dw, parallel=True)


def _define_triton_ops() -> bool:
    library = getattr(torch, "library", None)
    if library is None or not hasattr(library, "triton_op") or not hasattr(library, "wrap_triton"):
        return False
    try:
        existing = torch.ops.te3nn.sform_a_triton  # defined by an earlier import of this module (importlib.reload)
    except (AttributeError, RuntimeError):
        existing = None
    if existing is not None:
        return True

    @library.triton_op("te3nn::sform_a_triton", mutates_args=())
    def sform_a_triton(
        x: Tensor,
        y: Tensor,
        w: Tensor,
        src: Tensor,
        dst: Tensor,
        dst_perm: Tensor,
        dst_rowptr: Tensor,
        src_perm: Tensor,
        src_rowptr: Tensor,
        num_nodes: int,
        problem: str,
        variant: str,
    ) -> Tensor:
        return _impl_a(x, y, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes, problem, variant)

    @library.triton_op("te3nn::sform_b_triton", mutates_args=())
    def sform_b_triton(
        g: Tensor,
        y: Tensor,
        w: Tensor,
        src: Tensor,
        dst: Tensor,
        dst_perm: Tensor,
        dst_rowptr: Tensor,
        src_perm: Tensor,
        src_rowptr: Tensor,
        num_nodes: int,
        problem: str,
        variant: str,
    ) -> Tensor:
        return _impl_b(g, y, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes, problem, variant)

    @library.triton_op("te3nn::sform_c_triton", mutates_args=())
    def sform_c_triton(
        g: Tensor,
        x: Tensor,
        w: Tensor,
        src: Tensor,
        dst: Tensor,
        dst_perm: Tensor,
        dst_rowptr: Tensor,
        src_perm: Tensor,
        src_rowptr: Tensor,
        num_nodes: int,
        problem: str,
        variant: str,
    ) -> Tensor:
        return _impl_c(g, x, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes, problem, variant)

    @library.triton_op("te3nn::sform_d_triton", mutates_args=())
    def sform_d_triton(
        g: Tensor,
        x: Tensor,
        y: Tensor,
        src: Tensor,
        dst: Tensor,
        dst_perm: Tensor,
        dst_rowptr: Tensor,
        src_perm: Tensor,
        src_rowptr: Tensor,
        num_nodes: int,
        problem: str,
        variant: str,
    ) -> Tensor:
        return _impl_d(g, x, y, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes, problem, variant)

    @library.triton_op("te3nn::sform_cd_triton", mutates_args=())
    def sform_cd_triton(
        g: Tensor,
        x: Tensor,
        y: Tensor,
        w: Tensor,
        src: Tensor,
        dst: Tensor,
        dst_perm: Tensor,
        dst_rowptr: Tensor,
        src_perm: Tensor,
        src_rowptr: Tensor,
        num_nodes: int,
        problem: str,
        variant: str,
    ) -> Tuple[Tensor, Tensor]:
        return _impl_cd(g, x, y, w, src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr, num_nodes, problem, variant)

    for op, backward in (
        (sform_a_triton, _backward_a),
        (sform_b_triton, _backward_b),
        (sform_c_triton, _backward_c),
        (sform_d_triton, _backward_d),
        (sform_cd_triton, _backward_cd),
    ):
        op.register_autograd(backward, setup_context=_setup_context)
    return True


HAS_TRITON_OP = _define_triton_ops()


# ---------------------------------------------------------------------------------------------------------------------
# No-SOC lattice-spin scalar form and its five-slot autograd closure


def _nosoc_contract_reference(slot, values, indices, num_nodes, ir):
    """Contract the dual layout without ever building an edge tensor product."""
    src, dst, dst_perm, dst_rowptr, src_perm, src_rowptr = indices
    x, lattice, spin, weight, g = values
    like = next(value for value in values if value is not None)
    edges = src.shape[0]
    lattice_width, spin_width, offsets = dual_edge_layout(ir)
    totals = (ir.dim_in1, lattice_width, spin_width, ir.weight_numel, ir.dim_out)
    rows = num_nodes if slot in (0, 4) else edges
    contributions = {}
    for path in ir.paths:
        if not path.weight_numel:
            continue
        x_block, g_block = ir.in1[path.i_in1], ir.out[path.i_out]
        _, l, s = ir.body_keys[path.body]
        dl = tuple(2 * degree + 1 for degree in l)
        ds = tuple(2 * degree + 1 for degree in s)
        lo, so = offsets[path.i_in2]
        cg_l, cg_s = like.new_tensor(_nosoc_cg(l)), like.new_tensor(_nosoc_cg(s))
        cg_l, cg_s = cg_l.reshape(dl), cg_s.reshape(ds)
        if slot != 0:
            xe = x[:, x_block.offset : x_block.offset + x_block.size].index_select(0, src)
            xe = xe.reshape(edges, x_block.mul, dl[0], ds[0])
        if slot != 4:
            ge = g[:, g_block.offset : g_block.offset + g_block.size].index_select(0, dst)
            ge = ge.reshape(edges, g_block.mul, dl[2], ds[2])
        # Two-operand einsums keep the edge count symbolic. opt_einsum specializes that count when computing
        # a contraction path for three or more operands.
        if slot != 1:
            lat_body = torch.einsum("ej,ijk->eik", lattice[:, lo : lo + dl[1]], cg_l)
        if slot != 2:
            spin_body = torch.einsum("eq,pqr->epr", spin[:, so : so + ds[1]], cg_s)
        w_offset = path.weight_offset
        if slot != 3:
            w = weight[:, w_offset : w_offset + path.weight_numel]
        if slot == 0:
            t = torch.einsum("eukr,epr->eukp", ge, spin_body)
            t = torch.einsum("eukp,eik->euip", t, lat_body)
            t = t * w[:, :, None, None]
            target = x_block.offset, x_block.size
        elif slot in (1, 3, 4):
            t = torch.einsum("euip,epr->euir", xe, spin_body)
            if slot == 1:
                t = torch.einsum("euik,ijk->euj", torch.einsum("euir,eukr->euik", t, ge), cg_l)
                t = (t * w[:, :, None]).sum(1)
                target = lo, dl[1]
            else:
                t = torch.einsum("euir,eik->eukr", t, lat_body)
                if slot == 3:
                    t = torch.einsum("eukr,eukr->eu", t, ge)
                    target = w_offset, path.weight_numel
                else:
                    t = t * w[:, :, None, None]
                    target = g_block.offset, g_block.size
        else:
            t = torch.einsum("euip,eik->eukp", xe, lat_body)
            t = torch.einsum("eupr,pqr->euq", torch.einsum("eukp,eukr->eupr", t, ge), cg_s)
            t = (t * w[:, :, None]).sum(1)
            target = so, ds[1]
        offset, width = target
        part = t.reshape(edges, width) * (path.path_weight * ir.scale)
        if slot in (0, 4):
            # Stable CSR keeps reductions deterministic on CUDA devices below the native code gate.
            perm, rowptr = (src_perm, src_rowptr) if slot == 0 else (dst_perm, dst_rowptr)
            part = torch.segment_reduce(
                part.index_select(0, perm), "sum", lengths=rowptr[1 : rows + 1] - rowptr[:rows], unsafe=True
            )
        contributions[offset] = part if offset not in contributions else contributions[offset] + part

    # Count only the populated degree/block slices and fill gaps, including unused input columns, with zeros.
    parts, col = [], 0
    for offset, part in sorted(contributions.items()):
        if offset != col:
            parts.append(like.new_zeros(rows, offset - col))
        parts.append(part)
        col = offset + part.shape[1]
    if not parts or col < totals[slot]:
        parts.append(like.new_zeros(rows, totals[slot] - col))
    result = torch.cat(parts, dim=1)
    if not contributions:
        for value in values:
            if value is not None:
                result = result + value.reshape(-1)[:0].sum()
    return result


@lru_cache(maxsize=128)
def _nosoc_cg(degrees):
    from te3nn.o3._wigner import wigner_3j

    with launch._eager(), torch.inference_mode(False):
        return tuple(wigner_3j(*degrees, device="cpu", dtype=torch.float64).flatten().tolist())


def _nosoc_implementation(*args, tracing=False):
    from . import factorized_nosoc

    values, indices = args[:5], args[5:11]
    num_nodes, problem, slot, edge_layout, version = args[11:]
    if version != factorized_nosoc.VERSION:
        raise ValueError("unsupported no-SOC kernel version")
    if edge_layout not in ("expanded", "dual"):
        raise ValueError("no-SOC edge layout must be expanded or dual")
    if not 0 <= slot < 5 or (edge_layout == "expanded" and slot == 2):
        raise ValueError("invalid output slot for no-SOC contraction")
    ir = _p1.get_problem(problem)
    lattice_width, spin_width = dual_edge_layout(ir)[:2] if edge_layout == "dual" else (ir.dim_in2, 0)
    widths = (ir.dim_in1, lattice_width, spin_width, ir.weight_numel, ir.dim_out)
    labels = ("x", "y_lattice" if edge_layout == "dual" else "y", "y_spin", "w", "g")
    node, edge = [], []
    for i, (label, value, width) in enumerate(zip(labels, values, widths)):
        omit = i == slot or (edge_layout == "expanded" and i == 2)
        if omit and value is None:
            continue
        if omit or value is None:
            raise ValueError(f"invalid tensor for no-SOC {label} slot")
        (node if i in (0, 4) else edge).append((label, value, width))
    mode = launch.impl_for((node or edge)[0][1].device)
    checks = _graph_checks(*indices, num_nodes, need_src_csr=slot == 0 and (edge_layout == "dual" or mode != "folded"))
    launch.check_inputs("nosoc", ir, num_nodes, node, edge, checks)
    if mode == "folded" or (mode == "interpreter" and tracing):
        if edge_layout == "dual":
            return _nosoc_contract_reference(slot, values, indices, num_nodes, ir)
        x, y, _, w, g = values
        op, operands = {0: ("b", (g, y, w)), 1: ("c", (g, x, w)), 3: ("d", (g, x, y)), 4: ("a", (x, y, w))}[slot]
        return _folded(op, *operands, *indices[:2], num_nodes, problem)
    plan = factorized_nosoc.get_plan(problem)
    return factorized_nosoc.contract(plan, slot, values, indices, num_nodes, edge_layout=edge_layout, tracing=tracing)


def _nosoc_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:11])
    ctx.meta = inputs[11:]
    ctx.set_materialize_grads(False)


def _nosoc_backward(context, grad):
    # The kernel contracts a scalar form in every slot except the output. Each derivative inserts the new
    # cotangent there and replaces the differentiated input with the next output slot.
    outputs = [None] * 16
    if grad is not None:
        num_nodes, problem, slot, edge_layout, version = context.meta
        saved = context.saved_tensors
        values, indices = list(saved[:5]), saved[5:]
        values[slot] = grad
        for i, need in enumerate(context.needs_input_grad[:5]):
            if need:
                operands = tuple(None if j == i else value for j, value in enumerate(values))
                outputs[i] = _nosoc_contract(i, operands, indices, num_nodes, problem, edge_layout, version)
    return tuple(outputs)


class _FastNoSOC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        _nosoc_setup(ctx, args, None)
        return _nosoc_implementation(*args)

    @staticmethod
    def backward(ctx, grad):
        return _nosoc_backward(ctx, grad)


def _nosoc_contract(slot, values, indices, num_nodes, problem, edge_layout, version):
    args = values + indices + (num_nodes, problem, slot, edge_layout, version)
    if fast_path_enabled() and launch.plain_eager(args[:11], 5):
        call = (
            _FastNoSOC.apply
            if torch.is_grad_enabled() and any(v is not None and v.requires_grad for v in values)
            else _nosoc_implementation
        )
        if _profiler._is_profiler_enabled:
            with _profiler.record_function("te3nn::nosoc_triton"):
                return call(*args)
        return call(*args)
    return torch.ops.te3nn.nosoc_triton(*args)


def _nosoc_packed_forward(x, edges, w, lattice_width, *meta, tracing=False):
    *indices, num_nodes, problem, version = meta
    return _nosoc_implementation(
        x,
        edges[:, :lattice_width],
        edges[:, lattice_width:],
        w,
        None,
        *indices,
        num_nodes,
        problem,
        4,
        "dual",
        version,
        tracing=tracing,
    )


def _nosoc_packed_setup(ctx, inputs, output):
    x, edges, w, lattice_width, *meta = inputs
    ctx.save_for_backward(x, edges, w, *meta[:6])
    ctx.meta = (lattice_width, *meta[6:])
    ctx.set_materialize_grads(False)


def _nosoc_packed_backward(ctx, grad):
    result = [None] * 13
    if grad is None:
        return tuple(result)
    lattice_width, num_nodes, problem, version = ctx.meta
    x, edges, w, *indices = ctx.saved_tensors
    lattice, spin = edges[:, :lattice_width], edges[:, lattice_width:]
    args = tuple(indices), num_nodes, problem, "dual", version
    if ctx.needs_input_grad[0]:
        result[0] = _nosoc_contract(0, (None, lattice, spin, w, grad), *args)
    if ctx.needs_input_grad[1]:
        if (
            not torch.is_grad_enabled()
            and x.device.type == "cuda"
            and launch.plain_eager((x, edges, w, grad, *indices), 4)
            and launch.impl_for(x.device) == "triton"
        ):
            from . import factorized_nosoc, nosoc_edge

            result[1], result[2] = nosoc_edge.fused_backward(
                factorized_nosoc.get_plan(problem),
                x,
                lattice,
                spin,
                w,
                grad,
                *indices[:2],
                need_weight=ctx.needs_input_grad[2],
            )
            return tuple(result)
        dl = _nosoc_contract(1, (x, None, spin, w, grad), *args)
        ds = _nosoc_contract(2, (x, lattice, None, w, grad), *args)
        result[1] = torch.cat((dl, ds), dim=1)
    if ctx.needs_input_grad[2]:
        result[2] = _nosoc_contract(3, (x, lattice, spin, None, grad), *args)
    return tuple(result)


class _FastPackedNoSOC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *args):
        _nosoc_packed_setup(ctx, args, None)
        return _nosoc_packed_forward(*args)

    @staticmethod
    def backward(ctx, grad):
        return _nosoc_packed_backward(ctx, grad)


def nosoc_contract(slot, values, indices, num_nodes, problem, edge_layout, version):
    if slot != 4 or edge_layout != "dual" or not torch.is_grad_enabled():
        return _nosoc_contract(slot, values, indices, num_nodes, problem, edge_layout, version)
    x, lattice, spin, w, _ = values
    if not (lattice.requires_grad and spin.requires_grad) or (x.device.type == "cpu" and launch.interpret_mode()):
        return _nosoc_contract(slot, values, indices, num_nodes, problem, edge_layout, version)
    # The CUDA engine schedules nodes created on separate threads using thread-local sequence numbers.
    # One compact edge leaf makes the two adjoint contributions reach their shared branch together.
    # Inference and single-factor gradients can pass the original independent tensors directly.
    edges = torch.cat((lattice, spin), dim=1)
    args = (x, edges, w, lattice.shape[1], *indices, num_nodes, problem, version)
    if fast_path_enabled() and launch.plain_eager((x, edges, w, *indices), 3):
        if _profiler._is_profiler_enabled:
            with _profiler.record_function("te3nn::nosoc_packed_triton"):
                return _FastPackedNoSOC.apply(*args)
        return _FastPackedNoSOC.apply(*args)
    return torch.ops.te3nn.nosoc_packed_triton(*args)


def _nosoc_define():
    @torch.library.triton_op("te3nn::nosoc_triton", mutates_args=())
    def nosoc_triton(
        x: Optional[Tensor],
        y: Optional[Tensor],
        spin: Optional[Tensor],
        w: Optional[Tensor],
        g: Optional[Tensor],
        src: Tensor,
        dst: Tensor,
        dst_perm: Tensor,
        dst_rowptr: Tensor,
        src_perm: Tensor,
        src_rowptr: Tensor,
        num_nodes: int,
        problem: str,
        slot: int,
        edge_layout: str,
        version: int,
    ) -> Tensor:
        return _nosoc_implementation(
            x,
            y,
            spin,
            w,
            g,
            src,
            dst,
            dst_perm,
            dst_rowptr,
            src_perm,
            src_rowptr,
            num_nodes,
            problem,
            slot,
            edge_layout,
            version,
            tracing=True,
        )

    nosoc_triton.register_autograd(_nosoc_backward, setup_context=_nosoc_setup)

    @torch.library.triton_op("te3nn::nosoc_packed_triton", mutates_args=())
    def nosoc_packed_triton(
        x: Tensor,
        edges: Tensor,
        w: Tensor,
        lattice_width: int,
        src: Tensor,
        dst: Tensor,
        dst_perm: Tensor,
        dst_rowptr: Tensor,
        src_perm: Tensor,
        src_rowptr: Tensor,
        num_nodes: int,
        problem: str,
        version: int,
    ) -> Tensor:
        return _nosoc_packed_forward(
            x,
            edges,
            w,
            lattice_width,
            src,
            dst,
            dst_perm,
            dst_rowptr,
            src_perm,
            src_rowptr,
            num_nodes,
            problem,
            version,
            tracing=True,
        )

    nosoc_packed_triton.register_autograd(_nosoc_packed_backward, setup_context=_nosoc_packed_setup)


if HAS_TRITON_OP:
    try:
        torch.ops.te3nn.nosoc_triton
    except AttributeError:
        _nosoc_define()
