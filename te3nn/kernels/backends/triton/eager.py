"""Cache the prepared CUDA launcher of a resolved S-form kernel."""

import os
from contextlib import ExitStack
import threading
from operator import itemgetter

import torch

from . import arch

_ENABLED = os.environ.get("TE3NN_TRITON_COMPILED_LAUNCH", "1") != "0"
_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_CACHE_SIZE = 16
_FORK_WORKERS = {}
_FORK_WORKERS_LOCK = threading.Lock()


def launch_state(tensors, device, *, same_device=False, alignment_agnostic=()):
    """Resolve pointer specialization and current stream once for a set of kernel launches."""
    if _RAW_STREAM is None:
        return None
    pointers = []
    for index, tensor in enumerate(tensors):
        if type(tensor) is not torch.Tensor or (not same_device and tensor.device != device):
            return None
        pointer = tensor.data_ptr()
        if pointer & 15 and index not in alignment_agnostic:
            return None
        pointers.append(pointer)
    return tuple(pointers), _RAW_STREAM(device.index)


def _has_launch_hooks(runtime):
    for hook in (getattr(runtime, "launch_enter_hook", None), getattr(runtime, "launch_exit_hook", None)):
        if hook is not None and (getattr(hook, "calls", None) is None or hook.calls):
            return True
    return False


def _bind_direct(compiled, grid, runtime):
    """Bind the Triton 3.6 NVIDIA launcher for kernels without scratch or launch hooks."""
    run = compiled.run
    try:
        launch = run.launch
        if run.global_scratch_size or run.profile_scratch_size or compiled.src.fn.launch_metadata is not None:
            return None
        suffix = (compiled.function, run.launch_cooperative_grid, run.launch_pdl, None, None, compiled.packed_metadata)
    except AttributeError:
        return None

    def direct(args, stream):
        # Instrumentation hooks are installed dynamically. Route those launches through the public compiled runner.
        if _has_launch_hooks(runtime):
            return False
        launch(*grid, stream, *suffix, None, None, None, *args)
        return True

    return direct


def _fork_worker(device):
    cached = _FORK_WORKERS.get(device)
    if cached is None:
        with _FORK_WORKERS_LOCK:
            cached = _FORK_WORKERS.get(device)
            if cached is None:
                cached = torch.cuda.Stream(device=device), torch.cuda.Event(), torch.cuda.Event(), threading.Lock()
                _FORK_WORKERS[device] = cached
    return cached


def _join_worker(worker, done, primary):
    try:
        done.record(worker)
        done.wait(primary)
    except BaseException:
        worker.synchronize()
        raise


def _fork_many(device, groups, submitters, tensors, state, primary):
    worker, start, done, lock = _fork_worker(device)
    if primary == worker:
        return False
    with lock:
        workers = [(worker, done)]
        for slot in range(1, len(groups) - 1):
            key = (device, slot)
            if key not in _FORK_WORKERS:
                _FORK_WORKERS[key] = torch.cuda.Stream(device=device), torch.cuda.Event()
            workers.append(_FORK_WORKERS[key])
        if any(primary == stream for stream, _ in workers):
            return False
        pointers, primary_handle = state
        deferred = []
        start.record(primary)
        with ExitStack() as joins:
            for indices, (stream, finished) in zip(groups[1:], workers):
                start.wait(stream)
                joins.callback(_join_worker, stream, finished, primary)
                for i in indices:
                    if not submitters[i].raw(pointers, stream.cuda_stream):
                        deferred.append(submitters[i])
            for i in groups[0]:
                if not submitters[i].raw(pointers, primary_handle):
                    deferred.append(submitters[i])
    for submit in deferred:
        submit(*tensors)
    return True


def fork_join(device, submitters, tensors, *, worker_indices=None, stream_groups=None):
    """Submit independent warm kernels and join every participating worker before returning."""
    if not all(submit.raw_ready() for submit in submitters):
        return False
    state = launch_state(tensors, device, same_device=True)
    if state is None or torch.cuda.is_current_stream_capturing():
        return False
    pointers, primary_handle = state
    primary = torch.cuda.current_stream(device)
    if stream_groups is not None:
        if arch.device_tile_class(device) != "sm_90":
            return False
        if worker_indices is not None or not 2 <= len(stream_groups) <= 4:
            raise ValueError("invalid fork-join stream groups")
        if sorted(i for group in stream_groups for i in group) != list(range(len(submitters))):
            raise ValueError("each submitter must belong to exactly one stream")
        return _fork_many(device, stream_groups, submitters, tensors, state, primary)
    worker, start, done, lock = _fork_worker(device)
    if primary == worker:
        return False
    worker_handle = worker.cuda_stream
    deferred = []
    if worker_indices is None:
        primary_calls, worker_calls = submitters[::2], submitters[1::2]
    else:
        primary_calls = [s for i, s in enumerate(submitters) if i not in worker_indices]
        worker_calls = [s for i, s in enumerate(submitters) if i in worker_indices]
    # Wait uses the event record current at enqueue time. Serializing each
    # record/wait pair lets callers on different streams share the worker.
    with lock:
        start.record(primary)
        start.wait(worker)
        recorded = False
        try:
            for submit in worker_calls:
                if not submit.raw(pointers, worker_handle):
                    deferred.append(submit)
            done.record(worker)
            recorded = True
            for submit in primary_calls:
                if not submit.raw(pointers, primary_handle):
                    deferred.append(submit)
        finally:
            # Caller-owned buffers can go out of scope after this wait is
            # enqueued, even when submission raised partway through the split.
            try:
                if not recorded:
                    done.record(worker)
                done.wait(primary)
            except BaseException:
                worker.synchronize()
                raise
    for submit in deferred:
        submit(*tensors)
    return True


class CompiledLaunch:
    """One dtype, device, and launch configuration from ``Plan.resolve``.

    The JIT prepares the first launch, including specialization and loading the CUDA module. The prepared
    runner retains Triton's stream lookup and launch hooks. A plan's kernel signatures have a fixed tensor
    prefix followed by positional scalars and constexpr keyword arguments.
    """

    def __init__(self, kernel, meta, num_warps, knobs, direct):
        self.kernel = kernel
        self.meta = meta
        self.num_warps = num_warps
        self.runtime = knobs.runtime
        self.compilation = knobs.compilation
        self.direct = direct
        unspecialized = getattr(kernel, "do_not_specialize", ())
        self.unspecialized = frozenset(
            index
            for index, name in enumerate(getattr(kernel, "arg_names", ()))
            if index in unspecialized or name in unspecialized
        )
        alignment = getattr(kernel, "do_not_specialize_on_alignment", ())
        self.alignment_agnostic = frozenset(
            index for index, name in enumerate(getattr(kernel, "arg_names", ())) if index in alignment or name in alignment
        )
        self.tensor_count = None
        self.constexprs = None
        self.runners = {}
        self.last = (None, None)

    def _jit(self, grid, args):
        return self.kernel.run(*args, grid=grid, warmup=False, **self.meta, num_warps=self.num_warps)

    def _runner_key(self, grid, scalars, tensor_count):
        if self.unspecialized:
            scalars = tuple(arg for i, arg in enumerate(scalars, tensor_count) if i not in self.unspecialized)
        return grid, scalars

    def bind_static_a(self, grid, scalars, device):
        """Fix the static A geometry and scalar specialization, but never the input addresses or CUDA stream."""
        selected = None
        # Seven tensors and two unused table pointers precede A's scalar arguments.
        key = self._runner_key(grid, scalars, 9)

        def submit(x, y, w, out, src, perm, rowptr):
            nonlocal selected
            # Each invocation can carry new addresses, including unaligned narrow
            # views. The unused table arguments alias src and x.
            xp, yp, wp, op = x.data_ptr(), y.data_ptr(), w.data_ptr(), out.data_ptr()
            sp, pp, rp = src.data_ptr(), perm.data_ptr(), rowptr.data_ptr()
            pointers = None if (xp | yp | wp | op | sp | pp | rp) & 15 else (xp, yp, wp, op, sp, pp, rp, sp, xp)
            if pointers is not None and _RAW_STREAM is not None:
                stream = _RAW_STREAM(device.index)
                if selected is not None and not (
                    self.kernel.pre_run_hooks or self.runtime.debug or self.compilation.instrumentation_mode
                ):
                    runner, direct, suffix = selected
                    if direct(pointers + suffix, stream):
                        return
                    # Dynamic hooks declined the raw launch. Go straight to the
                    # public compiled runner instead of probing the hooks again.
                    runner(x, y, w, out, src, perm, rowptr, src, x, *suffix, stream=stream)
                    return
                state = pointers, stream
            else:
                state = None
            self(grid, (x, y, w, out, src, perm, rowptr, src, x) + scalars, state)
            bound = self.runners.get(key)
            if bound is not None and bound[1] is not None:
                selected = bound[0], bound[1], scalars + self.constexprs

        return submit

    def bind(self, grid, scalars, device, tensor_count):
        """Bind fixed geometry while resolving pointer specialization and stream at each launch."""
        selected = None
        key = self._runner_key(grid, scalars, tensor_count)

        def raw_ready():
            return selected is not None and not (self._requires_jit() or _has_launch_hooks(self.runtime))

        def raw(pointers, stream):
            if self._requires_jit():
                return False
            _, direct, suffix = selected
            return direct(pointers + suffix, stream)

        def submit(*tensors):
            nonlocal selected
            state = launch_state(tensors, device, same_device=True, alignment_agnostic=self.alignment_agnostic)
            if state is None:
                self._jit(grid, tensors + scalars)
                return
            if selected is not None and not self._requires_jit():
                pointers, stream = state
                runner, direct, suffix = selected
                if direct(pointers + suffix, stream):
                    return
                runner(*tensors, *suffix, stream=stream)
                return
            self(grid, tensors + scalars, state)
            bound = self.runners.get(key)
            if bound is not None and bound[1] is not None:
                selected = bound[0], bound[1], scalars + self.constexprs

        submit.raw_ready = raw_ready
        submit.raw = raw
        return submit

    def bind_operands(self, grid, scalars, device, indices):
        """Select this kernel's ABI from the shared operands of a multi-kernel fork."""
        pick = itemgetter(*indices)
        bound = self.bind(grid, scalars, device, len(indices))

        def submit(*tensors):
            bound(*pick(tensors))

        submit.raw_ready = bound.raw_ready
        submit.raw = lambda pointers, stream: bound.raw(pick(pointers), stream)
        return submit

    def _requires_jit(self):
        return self.kernel.pre_run_hooks or self.runtime.debug or self.compilation.instrumentation_mode

    def __call__(self, grid, args, state=None):
        if self._requires_jit():
            self._jit(grid, args)
            return
        if self.tensor_count is None:
            count = next((i for i, arg in enumerate(args) if not isinstance(arg, torch.Tensor)), len(args))
            names = self.kernel.arg_names[len(args) :]
            if any(name not in self.meta for name in names) or any(type(arg) not in (int, bool) for arg in args[count:]):
                self._jit(grid, args)
                return
            self.constexprs = tuple(self.meta[name] for name in names)
            self.tensor_count = count
        # The containing plan fixes tensor dtypes. Recheck actual pointer alignment: even contiguous tensors can
        # be narrow views or have externally allocated storage. Triton's JIT specializes aligned pointers.
        pointers = stream = None
        if state is None:
            if any(
                type(arg) is not torch.Tensor or (arg.data_ptr() & 15 and i not in self.alignment_agnostic)
                for i, arg in enumerate(args[: self.tensor_count])
            ):
                self._jit(grid, args)
                return
        else:
            pointers, stream = state
            if len(pointers) != self.tensor_count:
                self._jit(grid, args)
                return
        # Keep Triton's scalar specializations while forwarding the live values of runtime flags.
        scalars = args[self.tensor_count :]
        key = self._runner_key(grid, scalars, self.tensor_count)
        previous, bound = self.last
        if key != previous:
            bound = self.runners.get(key)
        if bound is not None:
            runner, direct = bound
            # The caller supplies the live CUDA tensor tuple. Passing its integer pointers uses the
            # launcher's native pointer path and avoids duplicate Python calls and driver lookups.
            if direct is not None and pointers is not None and direct(pointers + scalars + self.constexprs, stream):
                return
            runner(*args, *self.constexprs, stream=stream)
            return
        compiled = self._jit(grid, args)
        if compiled is not None:
            if len(self.runners) >= _CACHE_SIZE:
                self.runners.clear()
            padded = grid + (1,) * (3 - len(grid))
            runner = compiled[padded]
            direct = _bind_direct(compiled, padded, self.runtime) if self.direct else None
            bound = self.runners[key] = runner, direct
            self.last = key, bound


def prepare(kernel, device, meta, num_warps):
    """Create a prepared launcher when the NVIDIA Triton runtime exposes its launch controls."""
    if not _ENABLED or device is None or device.type != "cuda" or torch.version.hip is not None:
        return None
    import triton

    knobs = getattr(triton, "knobs", None)
    if knobs is None or not hasattr(knobs.compilation, "instrumentation_mode") or not hasattr(kernel, "pre_run_hooks"):
        return None
    direct = getattr(triton, "__version__", "") == "3.6.0"
    return CompiledLaunch(kernel, meta, num_warps, knobs, direct)
