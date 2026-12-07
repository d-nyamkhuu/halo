"""Gradient all-reduce primitives for every post-backward sync path."""

from __future__ import annotations

import sys
import threading
import weakref
from collections import defaultdict
from collections.abc import Callable
from typing import Any, NamedTuple

import torch
import torch.distributed as dist

from halo.env import env_flag, env_positive_int
from halo.log import report_backend
from halo.runtime.collectives import collective_device, same_group_ranks

# Flat-buffer cap for bucketed reduction: bounds the transient cat allocation while keeping collectives few.
GRAD_BUCKET_MB = env_positive_int("HALO_GRAD_BUCKET_MB", 256)
BUCKET_MAX_BYTES = GRAD_BUCKET_MB * 1024 * 1024
# Buckets in flight: after backward the only latency to hide is the sweep's own framing (cat, fp32
# upcast, scatter-back). Peak transient is this many flat buffers, 3x under ``fp32`` (bf16 flat + upcast).
BUCKET_MAX_INFLIGHT = 2


class _PendingChunk(NamedTuple):
    """One chunk's in-flight all-reduce: ``buf`` is ``flat`` or its fp32 upcast; ``scatter`` marks a
    concatenated ``flat`` that must be copied back into ``bucket``."""

    bucket: list[torch.Tensor]
    flat: torch.Tensor
    buf: torch.Tensor
    work: dist.Work
    scatter: bool


def _scale_and_write_back(buf: torch.Tensor, target: torch.Tensor, divisor: float | None) -> None:
    if divisor is not None:
        buf.div_(divisor)
    if buf is not target:
        target.copy_(buf)


def reduce_grad(
    grad: torch.Tensor,
    *,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    divisor: float | None = None,
    group: dist.ProcessGroup | None = None,
    fp32: bool = False,
) -> None:
    """All-reduce a gradient in place over ``group``, then divide by ``divisor`` if given. ``fp32`` reduces an fp32
    copy (FSDP2's ``reduce_dtype=fp32``), since a bf16 reduce loses ~10^4x precision."""
    t = grad if grad.is_contiguous() else grad.contiguous()
    buf = t.float() if fp32 and t.dtype != torch.float32 else t
    dist.all_reduce(buf, op=op, group=group)
    _scale_and_write_back(buf, t, divisor)
    if t is not grad:
        grad.copy_(t)


class _PendingAsyncGrad(NamedTuple):
    param: torch.nn.Parameter
    grad: torch.Tensor
    contiguous: torch.Tensor
    buf: torch.Tensor
    stream: torch.cuda.Stream
    event: torch.cuda.Event


_async_grad_local = threading.local()
# Weak reference to the active 1-D FSDP2 root param group so async router/replicated grad reductions share
# FSDP2's single ``reduce_scatter_stream`` and NCCL communicator rather than running a competing second ring.
_fsdp2_grad_comm_ref: weakref.ReferenceType[Any] | None = None


def register_fsdp2_grad_comm(root_group: Any | None) -> None:
    """Register the FSDP2 root param group whose ``reduce_scatter_stream`` and process group carry overlapped
    async gradient reductions; pass ``None`` to clear."""
    global _fsdp2_grad_comm_ref
    _fsdp2_grad_comm_ref = weakref.ref(root_group) if root_group is not None else None


def async_grad_reduce_enabled() -> bool:
    """Whether ``reduce_grad_async`` overlaps reductions on FSDP2's ``reduce_scatter_stream`` (default on)."""
    return env_flag("HALO_ASYNC_GRAD_REDUCE", True)


def _resolve_async_grad_comm(
    group: dist.ProcessGroup | None, device: torch.device
) -> tuple[torch.cuda.Stream, dist.ProcessGroup] | None:
    if not async_grad_reduce_enabled():
        return None
    if _fsdp2_grad_comm_ref is None:
        return None
    root_group = _fsdp2_grad_comm_ref()
    if root_group is None:
        return None
    comm_ctx = getattr(root_group, "comm_ctx", None)
    side = getattr(comm_ctx, "reduce_scatter_stream", None)
    fsdp_pg = getattr(root_group, "_reduce_scatter_process_group", None)
    if not isinstance(side, torch.cuda.Stream) or fsdp_pg is None:
        return None
    if side.device != device or dist.get_backend(fsdp_pg) != dist.Backend.NCCL:
        return None
    if not same_group_ranks(group, fsdp_pg):
        return None
    report_backend("async_grad_reduce", "on")
    return side, fsdp_pg


def defer_async_grad_flush(active: bool) -> bool:
    """Nestable deferral for :func:`reduce_grad_async` past nested reentrant checkpoint backwards until the
    outermost backward / ``training_step`` exits. Returns ``True`` when leaving the outermost deferred scope."""
    depth = getattr(_async_grad_local, "defer_depth", 0)
    if active:
        _async_grad_local.defer_depth = depth + 1
        return False
    depth = max(0, depth - 1)
    _async_grad_local.defer_depth = depth
    return depth == 0


def _pending_async_grads() -> list[_PendingAsyncGrad]:
    pending = getattr(_async_grad_local, "pending", None)
    if pending is None:
        pending = _async_grad_local.pending = []
    return pending


def _completed_async_grads() -> dict[int, tuple[torch.nn.Parameter, torch.Tensor]]:
    """Side buffer holding already-reduced gradients until :func:`flush_async_grad_reduces` runs.

    Keeping completed grads off ``param.grad`` mid-backward prevents a multi-visit / looped parameter
    (e.g. Inkling-2-Mini ``Inkling2Loop`` or reentrant GC) from having a reduced gradient accumulated
    into a second visit and reduced/divided a second time (non-deterministically across ranks)."""
    completed = getattr(_async_grad_local, "completed", None)
    if completed is None:
        completed = _async_grad_local.completed = {}
    return completed


def _accumulate_completed_grad(param: torch.nn.Parameter, grad: torch.Tensor, current: torch.cuda.Stream) -> None:
    grad.record_stream(current)
    completed = _completed_async_grads()
    key = id(param)
    existing = completed.get(key)
    if existing is None:
        completed[key] = (param, grad)
    else:
        existing[1].add_(grad)


def _restore_param_grad(param: torch.nn.Parameter, grad: torch.Tensor, current: torch.cuda.Stream) -> None:
    grad.record_stream(current)
    if param.grad is None:
        param.grad = grad
    else:
        param.grad.add_(grad)


def _drain_completed_async_grads() -> None:
    """Release already-finished front items' transient fp32 upcast buffers without restoring ``param.grad`` yet."""
    pending = _pending_async_grads()
    while pending and pending[0].event.query():
        item = pending.pop(0)
        current = torch.cuda.current_stream(item.grad.device)
        current.wait_event(item.event)
        _accumulate_completed_grad(item.param, item.grad, current)


def _deferred_flush_callbacks() -> list[Callable[[], None]]:
    callbacks = getattr(_async_grad_local, "flush_callbacks", None)
    if callbacks is None:
        callbacks = _async_grad_local.flush_callbacks = []
    return callbacks


def queue_post_backward_flush(callback: Callable[[], None]) -> None:
    """Schedule a zero-argument callback to run once when :func:`flush_async_grad_reduces` drains the current
    backward (deferred past nested reentrant checkpoint backwards while :func:`defer_async_grad_flush` is active).
    Duplicate registrations before the flush are coalesced by identity."""
    callbacks = _deferred_flush_callbacks()
    if callback in callbacks:
        return
    need_callback = (
        not callbacks
        and not _pending_async_grads()
        and not _completed_async_grads()
        and getattr(_async_grad_local, "defer_depth", 0) == 0
    )
    callbacks.append(callback)
    if need_callback:
        try:
            torch.autograd.Variable._execution_engine.queue_callback(flush_async_grad_reduces)
        except RuntimeError:
            flush_async_grad_reduces()


def discard_async_grad_reduces() -> None:
    """Drop every pending async gradient reduction and callback without launching CUDA work (exception unwind)."""
    _pending_async_grads().clear()
    _completed_async_grads().clear()
    _deferred_flush_callbacks().clear()


def flush_async_grad_reduces() -> None:
    """Wait on the GPU for every in-flight :func:`reduce_grad_async` on this thread, restore ``param.grad``,
    and run any queued post-backward flush callbacks."""
    pending = _pending_async_grads()
    completed = _completed_async_grads()
    callbacks = _deferred_flush_callbacks()
    if not pending and not completed and not callbacks:
        return
    if pending or completed:
        items = list(pending)
        pending.clear()
        streams_by_device: dict[torch.device, torch.cuda.Stream] = {}
        for item in items:
            streams_by_device[item.grad.device] = item.stream
        for device, side in streams_by_device.items():
            torch.cuda.current_stream(device).wait_stream(side)
        for item in items:
            _accumulate_completed_grad(item.param, item.grad, torch.cuda.current_stream(item.grad.device))
        drained = list(completed.values())
        completed.clear()
        for param, grad in drained:
            _restore_param_grad(param, grad, torch.cuda.current_stream(grad.device))
    if callbacks:
        to_run = list(callbacks)
        callbacks.clear()
        # Avoid launching new collectives while unwinding an exception (e.g. a single-rank OOM).
        if sys.exc_info()[0] is None:
            for cb in to_run:
                cb()


def reduce_grad_async(
    param: torch.nn.Parameter,
    *,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    divisor: float | None = None,
    group: dist.ProcessGroup | None = None,
    fp32: bool = False,
) -> None:
    """Overlap a parameter's gradient all-reduce with the rest of backward on FSDP2's ``reduce_scatter_stream``
    and communicator (one NCCL ring, one comm stream, zero SM contention with a second ring). Numerically identical
    to :func:`reduce_grad`; falls back synchronously off CUDA or when no matching FSDP2 comm stream is registered."""
    grad = param.grad
    if grad is None:
        return
    resolved = _resolve_async_grad_comm(group, grad.device) if grad.is_cuda else None
    if resolved is None:
        reduce_grad(grad, op=op, divisor=divisor, group=group, fp32=fp32)
        return

    _drain_completed_async_grads()
    side, comm_group = resolved
    param.grad = None
    current = torch.cuda.current_stream(grad.device)
    side.wait_stream(current)
    with torch.cuda.stream(side):
        grad.record_stream(side)
        t = grad if grad.is_contiguous() else grad.contiguous()
        buf = t.float() if fp32 and t.dtype != torch.float32 else t
        dist.all_reduce(buf, op=op, group=comm_group)
        _scale_and_write_back(buf, t, divisor)
        if t is not grad:
            grad.copy_(t)
        event = side.record_event()

    pending = _pending_async_grads()
    need_callback = (
        not pending
        and not _completed_async_grads()
        and not _deferred_flush_callbacks()
        and getattr(_async_grad_local, "defer_depth", 0) == 0
    )
    pending.append(_PendingAsyncGrad(param, grad, t, buf, side, event))
    if need_callback:
        try:
            torch.autograd.Variable._execution_engine.queue_callback(flush_async_grad_reduces)
        except RuntimeError:
            flush_async_grad_reduces()


class SumAcrossGroup(torch.autograd.Function):
    """In-place SUM all-reduce in forward, identity backward, for a partial output each rank of ``group`` holds a share
    of (a rowwise TP linear's, expert-TP's combined MoE output). Hand it a tensor nothing else reads."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group):
        dist.all_reduce(x, group=group)
        ctx.mark_dirty(x)
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class SumGradAcrossGroup(torch.autograd.Function):
    """Identity forward; SUM all-reduce of the gradient in backward, for an activation whose consumers are sharded over
    ``group`` (expert-TP's MoE input, TP's MLA rope rows). A hook on the weight would re-reduce per micro-step."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group):
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        reduce_grad(grad, group=ctx.group)
        return grad, None


def agree_grad_presence(
    params: list[torch.nn.Parameter], group: dist.ProcessGroup | None = None
) -> list[torch.nn.Parameter]:
    """COLLECTIVE over ``group``: the ``params`` some rank has a gradient for, zero-filled where absent; the rest keep
    ``grad is None``. Grad presence is rank-local (a router tie-break, a text-only batch), so a sweep reducing only its
    own grads would skip a collective its peers enter. ``params`` must be the same list on every rank."""
    if not params:
        return []
    local = [p.grad is not None for p in params]
    device = collective_device()
    full = all(local)
    present = (
        torch.ones(len(params), dtype=torch.uint8, device=device)
        if full
        else torch.tensor(local, dtype=torch.uint8, device=device)
    )
    dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group)
    if full:
        return list(params)
    entering = []
    for param, any_rank_has_grad in zip(params, present.tolist(), strict=True):
        if any_rank_has_grad:
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            entering.append(param)
    return entering


def _launch_flat_chunk(
    bucket: list[torch.Tensor], *, op: dist.ReduceOp, group: dist.ProcessGroup | None, fp32: bool
) -> _PendingChunk:
    """Flatten one same-dtype chunk and start its all-reduce. A lone contiguous gradient (a fused expert above the
    bucket cap) reduces in its own storage, since ``torch.cat`` would cost two full copies."""
    if len(bucket) == 1 and bucket[0].is_contiguous():
        flat, scatter = bucket[0].view(-1), False
    else:
        flat, scatter = torch.cat([g.reshape(-1) for g in bucket]), True
    buf = flat.float() if fp32 and flat.dtype != torch.float32 else flat
    work = dist.all_reduce(buf, op=op, group=group, async_op=True)
    return _PendingChunk(bucket, flat, buf, work, scatter)


def _finish_flat_chunk(pending: _PendingChunk, *, divisor: float | None) -> None:
    pending.work.wait()
    _scale_and_write_back(pending.buf, pending.flat, divisor)
    if not pending.scatter:
        return
    offset = 0
    for g in pending.bucket:
        n = g.numel()
        g.copy_(pending.flat[offset : offset + n].view_as(g))
        offset += n


def reduce_grads_bucketed(
    grads: list[torch.Tensor],
    *,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    divisor: float | None = None,
    group: dist.ProcessGroup | None = None,
    fp32: bool = False,
) -> None:
    """Reduce many gradients in few collectives per dtype, numerically identical to :func:`reduce_grad` per tensor.
    Every rank of ``group`` must pass matching shapes in the same order so chunk boundaries line up."""
    if not grads:
        return
    by_dtype: dict[torch.dtype, list[torch.Tensor]] = defaultdict(list)
    for grad in grads:
        by_dtype[grad.dtype].append(grad)
    chunks: list[list[torch.Tensor]] = []
    for dtype in sorted(by_dtype, key=str):
        itemsize = torch.empty(0, dtype=dtype).element_size()
        max_numel = max(1, BUCKET_MAX_BYTES // itemsize)
        chunk: list[torch.Tensor] = []
        chunk_numel = 0
        for grad in by_dtype[dtype]:
            # A param above the cap forms its own chunk, never split, so offsets align.
            if chunk and chunk_numel + grad.numel() > max_numel:
                chunks.append(chunk)
                chunk, chunk_numel = [], 0
            chunk.append(grad)
            chunk_numel += grad.numel()
        if chunk:
            chunks.append(chunk)

    with torch.profiler.record_function("grad_sync.reduce_bucketed"):
        inflight: list[_PendingChunk] = []
        for chunk in chunks:
            inflight.append(_launch_flat_chunk(chunk, op=op, group=group, fp32=fp32))
            if len(inflight) >= BUCKET_MAX_INFLIGHT:
                _finish_flat_chunk(inflight.pop(0), divisor=divisor)
        for pending in inflight:
            _finish_flat_chunk(pending, divisor=divisor)
