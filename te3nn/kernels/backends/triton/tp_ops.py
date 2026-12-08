r"""Triton S-form closure for a batch of independent tensor products.

The scalar form is linear in each of (g, x, y, w). Differentiating one of
its four partial evaluations inserts the output cotangent into the missing
operand and omits the differentiated operand. The resulting evaluation is
another member of the same family, regardless of derivative order.
"""

from functools import lru_cache
import os

import torch
from torch import Tensor
from torch.autograd import profiler

from ...tp_ir import decode_problem
from .launch import plain_eager
from . import tp_launch

_NAMES = ("a", "b", "c", "d")
# Physical operands are (g, x, y, w). Each operator produces the omitted operand.
_OPERANDS = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
_FAST_PATH = os.environ.get("TE3NN_TP_TRITON_FASTPATH", "1") != "0"
_BACKWARD_STREAMS = os.environ.get("TE3NN_TP_TRITON_BACKWARD_STREAMS", "1") != "0"
_MIN_PARALLEL_BATCH = 16384
_MERGE_BACKWARD = os.environ.get("TE3NN_TP_TRITON_MERGE_BACKWARD", "1") != "0"
_SHARED_UVW = os.environ.get("TE3NN_TP_SHARED_UVW", "fused")


@lru_cache(maxsize=128)
def _shared_plan(problem, dtype):
    from . import tp_shared

    ir = decode_problem(problem)
    return tp_shared.prepare(ir, dtype) if ir.shared_weights else None


def _candidate(problem, tensor):
    if _SHARED_UVW == "legacy" or not (tensor.is_cuda or tp_launch._INTERPRETED) or not tensor.shape[0]:
        return None
    if _SHARED_UVW not in ("auto", "fused"):
        raise ValueError("TE3NN_TP_SHARED_UVW supports auto, fused or legacy")
    return _shared_plan(problem, tensor.dtype)


def _impl(which, first, second, third, problem, tracing=False, output=None):
    if not tracing and (which == 3 or third.ndim == 1):
        candidate = _candidate(problem, first)
        if candidate is not None:
            if first.is_cuda and first.device.index != tp_launch._CURRENT_DEVICE():
                with torch.cuda.device(first.device):
                    return candidate.run(which, first, second, third, output=output)
            return candidate.run(which, first, second, third, output=output)
    operands = (first.contiguous(), second.contiguous(), third.contiguous())
    if which == 0 and not tracing and first.is_cuda and not tp_launch._INTERPRETED and output is None:
        n = first.shape[0]
        device = first.device
        if n and device.index == tp_launch._CURRENT_DEVICE():
            return tp_launch.bind_forward(problem, first.dtype, device, n)(*operands)
    ir = decode_problem(problem)
    if output is not None:
        return tp_launch.run(_NAMES[which], *operands, ir, output=output)
    return tp_launch.run(_NAMES[which], *operands, ir, tracing=tracing)


def _profiled_impl(which, *tensors, output=None):
    with profiler.record_function("te3nn::tp_" + _NAMES[which] + "_triton"):
        return _impl(which, *tensors, output=output)


def _setup(ctx, inputs, output):
    first, second, third, problem, which = inputs
    a, b, c = ctx.needs_input_grad[:3]
    # A term never reads the operand it differentiates, so one input needs no saved copy when it is the only target.
    ctx.save_for_backward(
        first if b or c else None,
        second if a or c else None,
        third if a or b else None,
    )
    ctx.which = which
    ctx.problem = problem
    ctx.set_materialize_grads(False)


@lru_cache(maxsize=None)
def _side_streams(primary):
    # Each primary stream owns its side pair so independent primaries cannot introduce cross-stream dependency cycles.
    return tuple(torch.cuda.Stream(device=primary.device) for _ in range(2))


def _parallel_terms(terms, primary, problem, evaluate):
    pending = []
    sides = _side_streams(primary)
    for (index, which, operands), stream in zip(terms[1:], sides):
        stream.wait_stream(primary)
        with torch.cuda.stream(stream):
            for operand in operands:
                operand.record_stream(stream)
            pending.append((index, evaluate(which, *operands, problem), stream))
    index, which, operands = terms[0]
    results = [(index, evaluate(which, *operands, problem))]
    for index, value, stream in pending:
        primary.wait_stream(stream)
        value.record_stream(primary)
        results.append((index, value))
    return results


def _backward(ctx, grad, parallel=False):
    if grad is None:
        return None, None, None, None, None
    # A graph reuses its original forward node when the nonlinear output
    # participates in higher derivatives. Keep that node serial on later visits.
    record_graph = torch.is_grad_enabled()
    if parallel and record_graph:
        ctx.parallel_backward = False
        ctx.terminal_forward = False
    targets = _OPERANDS[ctx.which]
    physical = [None] * 4
    physical[ctx.which] = grad
    for operand, value in zip(targets, ctx.saved_tensors):
        physical[operand] = value
    needs = ctx.needs_input_grad[:3]
    problem = ctx.problem
    eager = parallel and plain_eager(tuple(physical))
    if eager and _MERGE_BACKWARD and not record_graph and ctx.terminal_forward and all(needs):
        shared_plan = _candidate(problem, grad)
        if shared_plan is not None:
            if grad.is_cuda and grad.device.index != tp_launch._CURRENT_DEVICE():
                with torch.cuda.device(grad.device):
                    return (*shared_plan.backward(*physical), None, None)
            return (*shared_plan.backward(*physical), None, None)
        ir = decode_problem(problem)
        if profiler._is_profiler_enabled:
            with profiler.record_function("te3nn::tp_bcd_triton"):
                values = tp_launch.run_backward(*physical, ir)
        else:
            values = tp_launch.run_backward(*physical, ir)
        if values is not None:
            return (*values, None, None)
    if eager and record_graph and sum(needs) > 1:
        # One node owns all adjoints. A later derivative can add successive
        # contributions directly into a uniquely owned output allocation.
        outputs = tuple(((which, _OPERANDS[which]),) if need else () for which, need in zip(targets, needs))
        return (*_Combined.apply(problem, outputs, *physical), None, None)
    terms = [
        (index, which, tuple(physical[i] for i in _OPERANDS[which]))
        for index, (which, need) in enumerate(zip(targets, needs))
        if need
    ]
    eager = eager and not record_graph
    # A terminal eager adjoint has no graph to record. All possible operands
    # have already passed the dispatcher check once above.
    evaluate = (_profiled_impl if profiler._is_profiler_enabled else _impl) if eager else apply
    values = None
    # Keep higher-order partials on the primary stream. Otherwise the autograd
    # engine may see their contributions at a shared input in different orders.
    # Higher-order terminal calls also belong to that graph's scheduling order.
    if eager and _BACKWARD_STREAMS and ctx.parallel_backward and len(terms) > 1 and grad.is_cuda:
        with torch.cuda.device(grad.device):
            if not torch.cuda.is_current_stream_capturing():
                values = _parallel_terms(terms, torch.cuda.current_stream(grad.device), problem, evaluate)
    if values is None:
        values = [(index, evaluate(which, *operands, problem)) for index, which, operands in terms]
    result = [None] * 5
    for index, value in values:
        result[index] = value
    return tuple(result)


def _adjoint_program(program, cotangents, needs):
    # Each term is an ordinary S-form partial. Its cotangent fills its omitted
    # slot, while differentiation omits one of its three original arguments.
    offset = len(needs)
    outputs = [[] for _ in needs]
    for out, grad in enumerate(cotangents):
        if grad is None:
            continue
        for which, argument_ids in program[out]:
            physical = [None] * 4
            physical[which] = offset + out
            for slot, argument in zip(_OPERANDS[which], argument_ids):
                physical[slot] = argument
            for slot, argument in zip(_OPERANDS[which], argument_ids):
                if needs[argument]:
                    outputs[argument].append((slot, tuple(physical[i] for i in _OPERANDS[slot])))
    return tuple(tuple(terms) for terms in outputs)


def _evaluate_program(problem, program, operands, accumulate):
    evaluate = _profiled_impl if profiler._is_profiler_enabled else _impl
    outputs = []
    for terms in program:
        result = None
        for which, argument_ids in terms:
            tensors = tuple(operands[index] for index in argument_ids)
            if accumulate:
                result = evaluate(which, *tensors, problem, output=result)
            else:
                term = apply(which, *tensors, problem)
                result = term if result is None else result + term
        outputs.append(result)
    return tuple(outputs)


class _Combined(torch.autograd.Function):
    """Eager higher-order VJP with a fixed accumulation order for each operand."""

    @staticmethod
    def forward(ctx, problem, program, *operands):
        ctx.problem = problem
        ctx.program = program
        needs = ctx.needs_input_grad[2:]
        # A contribution never reads the operand it differentiates. In
        # particular, an unused weight-sized cotangent must not prolong
        # another node's lifetime when an adjoint is differentiated again.
        used = set()
        for terms in program:
            for _, arguments in terms:
                a, b, c = arguments
                if needs[b] or needs[c]:
                    used.add(a)
                if needs[a] or needs[c]:
                    used.add(b)
                if needs[a] or needs[b]:
                    used.add(c)
        ctx.save_for_backward(*(value if i in used else None for i, value in enumerate(operands)))
        ctx.set_materialize_grads(False)
        return _evaluate_program(problem, program, operands, accumulate=True)

    @staticmethod
    def backward(ctx, *cotangents):
        operands = ctx.saved_tensors
        program = _adjoint_program(ctx.program, cotangents, ctx.needs_input_grad[2:])
        inputs = operands + cotangents
        if plain_eager(inputs):
            result = (
                _Combined.apply(ctx.problem, program, *inputs)
                if torch.is_grad_enabled()
                else _evaluate_program(ctx.problem, program, inputs, accumulate=True)
            )
        else:
            result = _evaluate_program(ctx.problem, program, inputs, accumulate=False)
        return None, None, *result


class _Fast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, first, second, third, problem, which, parallel_backward):
        _setup(ctx, (first, second, third, problem, which), None)
        ctx.terminal_forward = parallel_backward
        ctx.parallel_backward = parallel_backward and first.shape[0] >= _MIN_PARALLEL_BATCH
        return _impl(which, first, second, third, problem)

    @staticmethod
    def backward(ctx, grad):
        return _backward(ctx, grad, parallel=True) + (None,)


def _eager(which, first, second, third, problem, parallel_backward):
    if torch.is_grad_enabled() and (first.requires_grad or second.requires_grad or third.requires_grad):
        return _Fast.apply(first, second, third, problem, which, parallel_backward)
    return _impl(which, first, second, third, problem)


def apply(which, first, second, third, problem, *, parallel_backward=False):
    """Launch a partial evaluation as an eager kernel or a traceable torch operation."""
    if _FAST_PATH and plain_eager((first, second, third)):
        return apply_eager(which, first, second, third, problem, parallel_backward)
    return torch.ops.te3nn.tp_triton(first, second, third, problem, which)


def apply_eager(which, first, second, third, problem, parallel_backward):
    if profiler._is_profiler_enabled:
        with profiler.record_function("te3nn::tp_" + _NAMES[which] + "_triton"):
            return _eager(which, first, second, third, problem, parallel_backward)
    return _eager(which, first, second, third, problem, parallel_backward)


def _define():
    from torch.library import triton_op

    @triton_op("te3nn::tp_triton", mutates_args=())
    def tp_triton(first: Tensor, second: Tensor, third: Tensor, problem: str, which: int) -> Tensor:
        return _impl(which, first, second, third, problem, tracing=True)

    tp_triton.register_autograd(_backward, setup_context=_setup)


if getattr(getattr(torch, "library", None), "triton_op", None) is not None:
    try:
        torch.ops.te3nn.tp_triton
    except AttributeError:
        _define()
