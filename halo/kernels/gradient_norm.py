"""In-place expert gradient normalization and vectorized persistent Triton L2 gradient norm."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.hardware import device_sm_count

_L2_BLOCK = 2048
_L2_NUM_WARPS = 8
_L2_SMS_MULT = 8
_L2_ALIGN_BYTES = 16
# Minimum total elements before launching the persistent Triton path over torch._foreach_norm.
_L2_MIN_NUMEL = 1 << 18

# Per-device reusable device-side partial output buffer (lowercase mutable state).
_l2_buffers: dict[int, dict[str, torch.Tensor]] = {}


def fused_grad_norm_enabled() -> bool:
    """Whether the persistent Triton multi-tensor gradient-norm kernels are enabled.

    Default-on across all CUDA architectures (portable Triton with SM-scaled persistent grid ``8 * num_sms``).
    Set ``HALO_FUSED_GRAD_NORM=0`` to fall back to ``torch._foreach_norm`` / eager division."""
    return env_flag("HALO_FUSED_GRAD_NORM", default=True)


@triton.jit(do_not_specialize=["n", "reciprocal"], do_not_specialize_on_alignment=["grad", "n"])
def _normalize_and_sum(grad, partial, n, reciprocal, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    idx = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(grad + idx, idx < n, 0.0).to(tl.float32)
    rounded = (vals * reciprocal).to(grad.dtype.element_ty)
    tl.store(grad + idx, rounded, idx < n)
    vals = rounded.to(tl.float32)
    tl.store(partial + block, tl.sum(vals * vals, 0))


@triton.jit(do_not_specialize=["n_tensors"])
def _l2_norm_sq_persistent_kernel(
    ptrs_ptr,
    numels_ptr,
    n_tensors,
    out_ptr,
    IS_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    """Single-launch persistent multi-tensor squared L2 norm using 128-bit vectorized loads."""
    pid = tl.program_id(0).to(tl.int64)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    global_block = pid
    for t in range(n_tensors):
        n = tl.load(numels_ptr + t)
        n_blocks = (n + BLOCK - 1) // BLOCK
        if global_block < n_blocks:
            raw_ptr = tl.load(ptrs_ptr + t)
            if IS_BF16:
                ptr = tl.multiple_of(raw_ptr.to(tl.pointer_type(tl.bfloat16)), 8)
            else:
                ptr = tl.multiple_of(raw_ptr.to(tl.pointer_type(tl.float32)), 4)
            while global_block < n_blocks:
                base = global_block * BLOCK
                offs = base + tl.arange(0, BLOCK)
                if base + BLOCK <= n:
                    x = tl.load(ptr + offs).to(tl.float32)
                else:
                    x = tl.load(ptr + offs, mask=offs < n, other=0.0).to(tl.float32)
                acc += x * x
                global_block += NUM_PROGS
        global_block -= n_blocks
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


@triton.jit(do_not_specialize=["n_tensors", "reciprocal"])
def _normalize_and_sum_persistent_kernel(
    ptrs_ptr,
    numels_ptr,
    n_tensors,
    reciprocal,
    out_ptr,
    IS_BF16: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    """Single-launch persistent multi-tensor divide in storage precision + FP32 squared L2 norm."""
    pid = tl.program_id(0).to(tl.int64)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    global_block = pid
    for t in range(n_tensors):
        n = tl.load(numels_ptr + t)
        n_blocks = (n + BLOCK - 1) // BLOCK
        if global_block < n_blocks:
            raw_ptr = tl.load(ptrs_ptr + t)
            if IS_BF16:
                ptr = tl.multiple_of(raw_ptr.to(tl.pointer_type(tl.bfloat16)), 8)
            else:
                ptr = tl.multiple_of(raw_ptr.to(tl.pointer_type(tl.float32)), 4)
            while global_block < n_blocks:
                base = global_block * BLOCK
                offs = base + tl.arange(0, BLOCK)
                if base + BLOCK <= n:
                    vals = tl.load(ptr + offs).to(tl.float32)
                    rounded = (vals * reciprocal).to(ptr.dtype.element_ty)
                    tl.store(ptr + offs, rounded)
                    r = rounded.to(tl.float32)
                else:
                    mask = offs < n
                    vals = tl.load(ptr + offs, mask=mask, other=0.0).to(tl.float32)
                    rounded = (vals * reciprocal).to(ptr.dtype.element_ty)
                    tl.store(ptr + offs, rounded, mask=mask)
                    r = tl.where(mask, rounded.to(tl.float32), 0.0)
                acc += r * r
                global_block += NUM_PROGS
        global_block -= n_blocks
    tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def _ensure_l2_buffers(device: torch.device, num_progs: int) -> dict[str, torch.Tensor]:
    """The reusable device-side partial-sum buffer. Only device memory is reused: stream order protects it, while a
    reused pinned host slab would be rewritten by the CPU before an earlier non-blocking copy out of it had run."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    bufs = _l2_buffers.get(idx)
    if bufs is None or bufs["partial"].numel() < num_progs:
        bufs = {"partial": torch.empty(num_progs, dtype=torch.float32, device=device)}
        _l2_buffers[idx] = bufs
    return bufs


def _launch_l2_norm_sq_group(tensors: list[torch.Tensor], device: torch.device, *, is_bf16: bool) -> torch.Tensor:
    n = len(tensors)
    num_progs = _L2_SMS_MULT * device_sm_count(device)
    bufs = _ensure_l2_buffers(device, num_progs)
    # A fresh pinned block per launch: the caching host allocator records the copy's stream and does not hand the
    # block out again until that copy has run, so a later launch (the fp32 group, or the next step while the GPU
    # lags the host) can never overwrite pointers an in-flight copy has yet to read.
    meta = torch.tensor(
        [[t.data_ptr() for t in tensors], [t.numel() for t in tensors]], dtype=torch.int64
    ).pin_memory()
    dev_view = meta.to(device, non_blocking=True)
    partial = bufs["partial"][:num_progs]
    _l2_norm_sq_persistent_kernel[(num_progs,)](
        dev_view[0],
        dev_view[1],
        n,
        partial,
        IS_BF16=is_bf16,
        BLOCK=_L2_BLOCK,
        NUM_PROGS=num_progs,
        num_warps=_L2_NUM_WARPS,
    )
    return partial.sum()


def fused_grad_norm_sq(shards: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    """Summed FP32 squared L2 norm across ``shards`` on ``device``.

    Routes contiguous 16-byte-aligned CUDA bf16/fp32 gradient lists through a single persistent Triton launch,
    falling back to ``torch._foreach_norm`` when ``HALO_FUSED_GRAD_NORM=0``, for small lists, CPU tensors, or
    other dtypes/layouts."""
    if not shards:
        return torch.zeros((), device=device, dtype=torch.float32)

    if not fused_grad_norm_enabled():
        norms = torch._foreach_norm(shards, dtype=torch.float32)
        return torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)

    bf16_fast: list[torch.Tensor] = []
    fp32_fast: list[torch.Tensor] = []
    fallback: list[torch.Tensor] = []
    fast_numel = 0
    for g in shards:
        if (
            g.is_cuda
            and g.device == device
            and g.numel() > 0
            and g.is_contiguous()
            and g.data_ptr() % _L2_ALIGN_BYTES == 0
            and g.dtype in (torch.bfloat16, torch.float32)
        ):
            if g.dtype == torch.bfloat16:
                bf16_fast.append(g)
            else:
                fp32_fast.append(g)
            fast_numel += g.numel()
        else:
            fallback.append(g)

    if fast_numel < _L2_MIN_NUMEL:
        norms = torch._foreach_norm(shards, dtype=torch.float32)
        return torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)

    total = torch.zeros((), device=device, dtype=torch.float32)
    if bf16_fast:
        total = total + _launch_l2_norm_sq_group(bf16_fast, device, is_bf16=True)
    if fp32_fast:
        total = total + _launch_l2_norm_sq_group(fp32_fast, device, is_bf16=False)
    if fallback:
        norms = torch._foreach_norm(fallback, dtype=torch.float32)
        total = total + torch.linalg.vector_norm(torch.stack(norms)).pow(2).to(device)
    return total


def _launch_normalize_and_sum_group(
    tensors: list[torch.Tensor], device: torch.device, reciprocal: float, *, is_bf16: bool
) -> torch.Tensor:
    n = len(tensors)
    num_progs = _L2_SMS_MULT * device_sm_count(device)
    bufs = _ensure_l2_buffers(device, num_progs)
    # Fresh pinned block per launch, matching _launch_l2_norm_sq_group so GPU-lagging back-to-back calls never race.
    meta = torch.tensor(
        [[t.data_ptr() for t in tensors], [t.numel() for t in tensors]], dtype=torch.int64
    ).pin_memory()
    dev_view = meta.to(device, non_blocking=True)
    partial = bufs["partial"][:num_progs]
    _normalize_and_sum_persistent_kernel[(num_progs,)](
        dev_view[0],
        dev_view[1],
        n,
        reciprocal,
        partial,
        IS_BF16=is_bf16,
        BLOCK=_L2_BLOCK,
        NUM_PROGS=num_progs,
        num_warps=_L2_NUM_WARPS,
    )
    for t in tensors:
        torch.autograd.graph.increment_version(t)
    return partial.sum()


def normalize_expert_grad_(grad, divisor):
    """Divide in storage precision and return the normalized gradient's FP32 L2 norm."""
    if not grad.numel():
        return grad.new_zeros((), dtype=torch.float32)
    blocks = triton.cdiv(grad.numel(), 1024)
    sums = torch.empty(blocks, device=grad.device, dtype=torch.float32)
    _normalize_and_sum[(blocks,)](grad, sums, grad.numel(), 1.0 / divisor, BLOCK=1024)
    torch.autograd.graph.increment_version(grad)
    return sums.sum().sqrt()


def fused_normalize_expert_grads_(
    grads: list[torch.Tensor], divisor: int | float, *, device: torch.device | None = None
) -> torch.Tensor:
    """Divide every tensor in ``grads`` by ``divisor`` in storage precision and return their summed FP32 squared L2 norm.

    Fuses all contiguous 16-byte-aligned CUDA bf16/fp32 expert gradients into one persistent 128-bit-vectorized Triton
    launch per dtype (replacing N per-tensor launches, N temporary allocations, and N per-tensor reductions)."""
    if not grads:
        return torch.zeros((), device=device, dtype=torch.float32)
    device = grads[0].device if device is None else device
    if not fused_grad_norm_enabled():
        total = torch.zeros((), device=device, dtype=torch.float32)
        for g in grads:
            g.div_(divisor)
            if g.numel() > 0:
                total = total + g.norm(dtype=torch.float32).pow(2).to(device)
        return total
    reciprocal = 1.0 / divisor
    bf16_fast: list[torch.Tensor] = []
    fp32_fast: list[torch.Tensor] = []
    fallback: list[torch.Tensor] = []
    for g in grads:
        if (
            g.is_cuda
            and g.device == device
            and g.numel() > 0
            and g.is_contiguous()
            and g.data_ptr() % _L2_ALIGN_BYTES == 0
            and g.dtype in (torch.bfloat16, torch.float32)
        ):
            if g.dtype == torch.bfloat16:
                bf16_fast.append(g)
            else:
                fp32_fast.append(g)
        else:
            fallback.append(g)

    total = torch.zeros((), device=device, dtype=torch.float32)
    if bf16_fast:
        total = total + _launch_normalize_and_sum_group(bf16_fast, device, reciprocal, is_bf16=True)
    if fp32_fast:
        total = total + _launch_normalize_and_sum_group(fp32_fast, device, reciprocal, is_bf16=False)
    for g in fallback:
        if g.is_cuda and g.is_contiguous() and g.numel() > 0:
            total = total + normalize_expert_grad_(g, divisor).pow(2).to(device)
        else:
            g.div_(divisor)
            if g.numel() > 0:
                total = total + g.norm(dtype=torch.float32).pow(2).to(device)
    return total
