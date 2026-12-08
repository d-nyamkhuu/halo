"""Mamba-2's chunked scan (SSD) on CUDA, forward and backward: batched tensor-core contractions (fp32-accumulated for
half inputs, exact fp32 for fp32 inputs) paired with fused Triton pack, decay, scaling and state-passing kernels,
keeping ``[chunk, chunk]`` planes bounded to a small chunk tile and never saved for backward. A group's heads share B
and C; state passing is linear in the chunk count; packed documents stay isolated on the device through ``first``."""

from __future__ import annotations

import math
from functools import cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag, env_non_negative_int
from halo.kernels.fp32_matmul import gemm_dtype
from halo.log import report_backend

_compiled_launch_cache: dict[tuple, tuple] = {}
_layout_cache: dict[tuple, _Layout] = {}
_none_doc_starts_cache: dict[tuple, torch.Tensor] = {}
_doc_starts_memo: tuple[torch.Tensor, tuple, torch.Tensor] | None = None
_I32_MAX = 0x7FFFFFFF


def mamba_fast_host_enabled() -> bool:
    """Resolved ``HALO_MAMBA_FAST_HOST`` flag (default on)."""
    return env_flag("HALO_MAMBA_FAST_HOST", default=True)


def mamba_fast_kernels_enabled() -> bool:
    """Resolved ``HALO_MAMBA_FAST_KERNELS`` flag (default on)."""
    return env_flag("HALO_MAMBA_FAST_KERNELS", default=True)


@cache
def _mamba_kernel_config(device_index: int) -> tuple[int, int, int, int, int, int]:
    """Per-architecture kernel tuning tuple:
    ``(conv_fwd_tile, conv_bwd_tile, conv_num_warps, diag_fwd_bm, diag_bwd_bn, diag_bwd_cb_warps)``.

    Gated on exact ``(major, minor)`` compute capability with a portable fallback; respects SM120's
    48 warps/SM and 99 KiB shared-memory limit.
    """
    if device_index < 0:
        return (256, 256, 4, 32, 32, 4)
    props = torch.cuda.get_device_properties(device_index)
    cap = (props.major, props.minor)
    if cap == (9, 0):  # Hopper (H100/H200): 64 warps/SM, 227 KiB SMEM, 4.8 TB/s HBM3e
        return (512, 512, 4, 64, 64, 4)
    if cap in ((10, 0), (10, 3)):  # Datacenter Blackwell (B200/B300): 64 warps/SM, 227 KiB SMEM, 8 TB/s HBM3e
        return (512, 512, 4, 64, 64, 4)
    if cap in ((12, 0), (12, 1)):  # Workstation Blackwell (SM120/121): 48 warps/SM, 99 KiB SMEM, 1.6 TB/s GDDR7
        return (256, 256, 4, 64, 64, 4)
    # Portable fallback for any other compute capability.
    smem = getattr(props, "shared_memory_per_block", 0) or 0
    return (256, 256, 4, 64 if smem >= 65536 else 32, 32, 4)


def _hook_active(hook) -> bool:
    if hook is None:
        return False
    calls = getattr(hook, "calls", None)
    return bool(calls) if calls is not None else True


def _triton_hooks_active(kernel) -> bool:
    if not isinstance(kernel, triton.runtime.JITFunction) or kernel.pre_run_hooks:
        return True
    rt = getattr(getattr(triton, "knobs", None), "runtime", None)
    return rt is not None and (
        bool(getattr(rt, "debug", False))
        or bool(getattr(rt, "interpret", False))
        or _hook_active(getattr(rt, "launch_enter_hook", None))
        or _hook_active(getattr(rt, "launch_exit_hook", None))
        or getattr(rt, "add_stages_inspection_hook", None) is not None
        or getattr(rt, "jit_cache_hook", None) is not None
        or getattr(rt, "jit_post_compile_hook", None) is not None
    )


@cache
def _report_mamba_kernels(mode: str, diag_fwd_bm: int, diag_bwd_bn: int) -> None:
    report_backend("mamba_kernels", mode, diag_fwd_bm=diag_fwd_bm, diag_bwd_bn=diag_bwd_bn)


def _direct_ready(
    fast_host: bool, tensor: torch.Tensor, ptrs: tuple[int, ...], strides: tuple[int, ...]
) -> tuple[int, int]:
    """Return ``(dev_idx, raw_stream)`` when direct cached Triton dispatch is safe, else ``(-1, 0)``."""
    if not (fast_host and tensor.is_cuda):
        return -1, 0
    for s in strides:
        if s >= _I32_MAX:
            return -1, 0
    acc = 0
    for p in ptrs:
        acc |= p
    if acc & 15:
        return -1, 0
    dev = torch.cuda.current_device()
    if tensor.device.index is not None and tensor.device.index != dev:
        return -1, 0
    return dev, torch._C._cuda_getCurrentRawStream(dev)


def _launch_triton(
    kernel, grid: tuple[int, int, int], stream: int, key: tuple | None, ce: tuple, *args, num_warps: int = 4
) -> None:
    """Dispatch a Triton kernel via its cached ``CompiledKernel.run`` handle when safe, skipping ``JITFunction.run``."""
    if key is not None:
        entry = _compiled_launch_cache.get(key)
        if entry is not None:
            run_fn, cu_fn, packed_meta, cached_ce, _ = entry
            run_fn(grid[0], grid[1], grid[2], stream, cu_fn, packed_meta, None, None, None, *args, *cached_ce)
            return
        if not _triton_hooks_active(kernel):
            compiled = kernel[grid](*args, *ce) if num_warps == 4 else kernel[grid](*args, *ce, num_warps=num_warps)
            if compiled is not None and hasattr(compiled, "run") and hasattr(compiled, "packed_metadata"):
                if len(_compiled_launch_cache) >= 512:
                    _compiled_launch_cache.clear()
                _compiled_launch_cache[key] = (
                    compiled.run, compiled.function, compiled.packed_metadata, ce, compiled,
                )  # fmt: skip
                report_backend("mamba_scan_host", "launch_cache")
            return
        report_backend("mamba_scan_host", "jit_fallback", reason="triton_hooks")
    if num_warps == 4:
        kernel[grid](*args, *ce)
    else:
        kernel[grid](*args, *ce, num_warps=num_warps)


# State elements per program: a head's state is head_dim x state_size (64 x 128 on Nemotron 3.5 Lightning).
_STATE_BLOCK = 1024
# Positions of a chunk per program in the diagonal decay kernels.
_ROW_BLOCK = 32
# Cap on the transient [tile_chunks, heads, chunk, chunk] fp32 score tile (32 MiB) regardless of sequence length.
_DEFAULT_DIAG_TILE_BYTES = 32 * 1024 * 1024
_MIN_DIAG_TILE_BYTES = 8 * 1024 * 1024
_DIAG_TILE_BYTES = _DEFAULT_DIAG_TILE_BYTES
# Adaptive diagonal score tile budget:
# - Datacenter Blackwell (10, 0) / (10, 3) scales with device memory (total_memory // 512, capped at 256 MiB)
#   to collapse fragmented per-tile bmm/diag launches while keeping transient tiles under ~0.3% of HBM.
# - Other architectures cap the tile so gx_tile (fp32) + m_bwd_tile (bf16) = 1.5x tile fits within
#   props.L2_cache_size (<= 32 MiB, floored at 8 MiB).
_LARGE_HBM_DIAG_TILE_BYTES = 256 * 1024 * 1024
_LARGE_TILE_HBM_DIVISOR = 512
_LARGE_TILE_CAPS = ((10, 0), (10, 3))


@cache
def _adaptive_diag_tile_bytes(device_index: int) -> int:
    props = torch.cuda.get_device_properties(device_index)
    l2_bytes = getattr(props, "L2_cache_size", 0) or 0
    l2_tile = (
        min(_DEFAULT_DIAG_TILE_BYTES, max(_MIN_DIAG_TILE_BYTES, (l2_bytes * 2) // 3))
        if l2_bytes > 0
        else _DEFAULT_DIAG_TILE_BYTES
    )
    cap = (props.major, props.minor)
    if cap in _LARGE_TILE_CAPS:
        hbm_tile = min(_LARGE_HBM_DIAG_TILE_BYTES, props.total_memory // _LARGE_TILE_HBM_DIVISOR)
        return max(l2_tile, hbm_tile)
    return l2_tile


def diag_tile_bytes(x: torch.Tensor) -> int:
    """Effective diagonal score tile budget in bytes for ``x``'s device."""
    diag_mb = env_non_negative_int("HALO_MAMBA_DIAG_TILE_MB", 0)
    if diag_mb > 0:
        return diag_mb * 1024 * 1024
    if (
        x.is_cuda
        and _DIAG_TILE_BYTES == _DEFAULT_DIAG_TILE_BYTES
        and env_flag("HALO_MAMBA_DIAG_ADAPTIVE", default=True)
    ):
        dev_idx = torch.cuda.current_device() if x.device.index is None else x.device.index
        return _adaptive_diag_tile_bytes(dev_idx)
    return _DIAG_TILE_BYTES


# Integers that change with batch size, length or tile position, held unspecialized so one compile serves every step.
_LENGTH_ARGUMENTS = ["seqlen", "n_chunks", "stride_xb"]
_GROUP_PACK_ARGUMENTS = ["seqlen", "n_chunks", "stride_b", "stride_t", "stride_g"]
_GROUP_UNPACK_ARGUMENTS = ["seqlen", "n_chunks"]
_TILE_ARGUMENTS = ["n_chunks", "tile_chunks", "chunk_offset"]


@triton.jit(do_not_specialize=["n_chunks"])
def _state_passing_fwd_kernel(
    local_ptr, log_decay_ptr, initial_ptr, start_ptr, start_bmm_ptr, final_ptr, n_chunks, heads, dim,
    HAS_INITIAL: tl.constexpr, WRITE_BMM: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # start[c] = state entering chunk c; state[c + 1] = exp(log_decay[c]) * state[c] + local[c].
    batch, head = tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < dim
    row = batch * heads + head
    if HAS_INITIAL:
        state = tl.load(initial_ptr + row * dim + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        state = tl.zeros((BLOCK,), dtype=tl.float32)
    for chunk in range(0, n_chunks):
        at = ((batch * n_chunks + chunk) * heads + head) * dim + offs
        tl.store(start_ptr + at, state, mask=mask)
        if WRITE_BMM:
            tl.store(start_bmm_ptr + at, state.to(start_bmm_ptr.dtype.element_ty), mask=mask)
        decay = tl.exp(tl.load(log_decay_ptr + row * n_chunks + chunk))
        state = decay * state + tl.load(local_ptr + at, mask=mask, other=0.0)
    tl.store(final_ptr + row * dim + offs, state, mask=mask)


@triton.jit(do_not_specialize=["n_chunks"])
def _state_passing_bwd_kernel(
    start_ptr, log_decay_ptr, grad_start_ptr, grad_final_ptr, grad_local_ptr, start_bmm_ptr, grad_log_decay_ptr,
    grad_initial_ptr, n_chunks, heads, dim, HAS_GRAD_START: tl.constexpr, HAS_GRAD_FINAL: tl.constexpr,
    WRITE_START_BMM: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # The recurrence backwards: grad_local[c] = g, the gradient of state[c + 1]; the log decay's per block, summed by
    # the caller so no float lands by atomic.
    block = tl.program_id(0)
    batch, head = tl.program_id(1).to(tl.int64), tl.program_id(2).to(tl.int64)
    offs = block * BLOCK + tl.arange(0, BLOCK)
    mask = offs < dim
    row = batch * heads + head
    if HAS_GRAD_FINAL:
        grad = tl.load(grad_final_ptr + row * dim + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        grad = tl.zeros((BLOCK,), dtype=tl.float32)
    for step in range(0, n_chunks):
        chunk = n_chunks - 1 - step
        at = ((batch * n_chunks + chunk) * heads + head) * dim + offs
        tl.store(grad_local_ptr + at, grad.to(grad_local_ptr.dtype.element_ty), mask=mask)
        decay = tl.exp(tl.load(log_decay_ptr + row * n_chunks + chunk))
        start = tl.load(start_ptr + at, mask=mask, other=0.0)
        if WRITE_START_BMM:
            tl.store(start_bmm_ptr + at, start.to(start_bmm_ptr.dtype.element_ty), mask=mask)
        tl.store(
            grad_log_decay_ptr + (row * n_chunks + chunk) * tl.num_programs(0) + block, decay * tl.sum(grad * start)
        )
        grad = decay * grad
        if HAS_GRAD_START:
            grad += tl.load(grad_start_ptr + at, mask=mask, other=0.0).to(tl.float32)
    tl.store(grad_initial_ptr + row * dim + offs, grad, mask=mask)


@triton.jit(do_not_specialize=_LENGTH_ARGUMENTS)
def _pack_x_kernel(
    x_ptr, scale_ptr, out_ptr, seqlen, n_chunks, stride_xb, stride_xt, stride_xh,
    HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, CHUNK: tl.constexpr, GROUP_HEADS: tl.constexpr,
    HAS_SCALE: tl.constexpr, GROUP_MAJOR: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_P: tl.constexpr,
    EXACT_P: tl.constexpr,
):  # fmt: skip
    # Pack strided x [B, T, H, P] into contiguous fp32 chunks, zero past seqlen, optionally multiplying by scale
    # [B, H, n_chunks, C]. GROUP_MAJOR=False writes [B, n_chunks, H, C, P]; GROUP_MAJOR=True writes
    # [B, n_chunks, G, C, GROUP_HEADS, P] so cuBLAS bmm contracts (GROUP_HEADS * P) or C with zero extra copy.
    pid = tl.program_id(0).to(tl.int64)
    head = pid % HEADS
    chunk = (pid // HEADS) % n_chunks
    batch = pid // (HEADS * n_chunks)
    i = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
    p = tl.max_contiguous(tl.arange(0, BLOCK_P), BLOCK_P)
    t_i = chunk * CHUNK + i
    in_chunk = i < CHUNK
    rows = in_chunk & (t_i < seqlen)
    if EXACT_P:
        load_mask = rows[:, None]
        store_mask = in_chunk[:, None]
    else:
        valid_p = p < HEAD_DIM
        load_mask = rows[:, None] & valid_p[None, :]
        store_mask = in_chunk[:, None] & valid_p[None, :]
    vals = tl.load(
        x_ptr + batch * stride_xb + head * stride_xh + t_i[:, None] * stride_xt + p[None, :],
        mask=load_mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_SCALE:
        scale = tl.load(scale_ptr + ((batch * HEADS + head) * n_chunks + chunk) * CHUNK + i, mask=in_chunk, other=0.0)
        vals = vals * scale[:, None]
    if GROUP_MAJOR:
        groups = HEADS // GROUP_HEADS
        group = head // GROUP_HEADS
        q = head % GROUP_HEADS
        out_base = (((batch * n_chunks + chunk) * groups + group) * CHUNK + i[:, None]) * (
            GROUP_HEADS * HEAD_DIM
        ) + q * HEAD_DIM
    else:
        out_base = (pid * CHUNK + i[:, None]) * HEAD_DIM
    tl.store(out_ptr + out_base + p[None, :], vals.to(out_ptr.dtype.element_ty), mask=store_mask)


@triton.jit(do_not_specialize=_GROUP_PACK_ARGUMENTS)
def _pack_group_kernel(
    in_ptr, out_ptr, seqlen, n_chunks, stride_b, stride_t, stride_g,
    GROUPS: tl.constexpr, STATE: tl.constexpr, CHUNK: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr,
    EXACT_N: tl.constexpr,
):  # fmt: skip
    # Pack strided B or C [B, T, G, N] into contiguous [B * n_chunks * G, C, N] in out_ptr's dtype, zero past seqlen.
    pid = tl.program_id(0).to(tl.int64)
    group = pid % GROUPS
    chunk = (pid // GROUPS) % n_chunks
    batch = pid // (GROUPS * n_chunks)
    i = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
    n = tl.max_contiguous(tl.arange(0, BLOCK_N), BLOCK_N)
    t_i = chunk * CHUNK + i
    in_chunk = i < CHUNK
    rows = in_chunk & (t_i < seqlen)
    if EXACT_N:
        load_mask = rows[:, None]
        store_mask = in_chunk[:, None]
    else:
        valid_n = n < STATE
        load_mask = rows[:, None] & valid_n[None, :]
        store_mask = in_chunk[:, None] & valid_n[None, :]
    vals = tl.load(
        in_ptr + batch * stride_b + t_i[:, None] * stride_t + group * stride_g + n[None, :],
        mask=load_mask,
        other=0.0,
    )
    tl.store(
        out_ptr + (pid * CHUNK + i[:, None]) * STATE + n[None, :],
        vals.to(out_ptr.dtype.element_ty),
        mask=store_mask,
    )


@triton.jit(do_not_specialize=_GROUP_UNPACK_ARGUMENTS)
def _unpack_group_kernel(
    in_ptr, out_ptr, seqlen, n_chunks,
    GROUPS: tl.constexpr, STATE: tl.constexpr, CHUNK: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr,
    EXACT_N: tl.constexpr,
):  # fmt: skip
    # Unpack [B * n_chunks * G, C, N] back to contiguous [B, seqlen, G, N] in out_ptr's dtype.
    pid = tl.program_id(0).to(tl.int64)
    group = pid % GROUPS
    chunk = (pid // GROUPS) % n_chunks
    batch = pid // (GROUPS * n_chunks)
    i = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
    n = tl.max_contiguous(tl.arange(0, BLOCK_N), BLOCK_N)
    t_i = chunk * CHUNK + i
    rows = (i < CHUNK) & (t_i < seqlen)
    cell = rows[:, None] if EXACT_N else rows[:, None] & (n[None, :] < STATE)
    vals = tl.load(in_ptr + (pid * CHUNK + i[:, None]) * STATE + n[None, :], mask=cell, other=0.0)
    out = out_ptr + ((batch * seqlen + t_i[:, None]) * GROUPS + group) * STATE + n[None, :]
    tl.store(out, vals.to(out_ptr.dtype.element_ty), mask=cell)


@triton.jit(do_not_specialize=_TILE_ARGUMENTS)
def _diag_weights_fwd_kernel(
    cb_ptr, dt_ptr, acs_ptr, first_ptr, out_ptr, n_chunks, tile_chunks, chunk_offset,
    HEADS: tl.constexpr, CHUNK: tl.constexpr, GROUP_HEADS: tl.constexpr, BLOCK_R: tl.constexpr,
):  # fmt: skip
    # Build one tile of M[tc, h, i, j] = cb[bc, g, i, j] * exp(acs_i - acs_j) * dt_j for first_i <= j <= i, else 0.
    pid = tl.program_id(0).to(tl.int64)
    head = pid % HEADS
    tc = pid // HEADS
    i_block, j_block = tl.program_id(1), tl.program_id(2)
    i = i_block * BLOCK_R + tl.arange(0, BLOCK_R)
    j = j_block * BLOCK_R + tl.arange(0, BLOCK_R)
    in_chunk = (i[:, None] < CHUNK) & (j[None, :] < CHUNK)
    out_tile = out_ptr + pid * CHUNK * CHUNK + i[:, None] * CHUNK + j[None, :]
    if j_block > i_block:
        tl.store(out_tile, tl.zeros((BLOCK_R, BLOCK_R), dtype=out_ptr.dtype.element_ty), mask=in_chunk)
        return
    bc = chunk_offset + tc
    batch = bc // n_chunks
    chunk = bc % n_chunks
    groups = HEADS // GROUP_HEADS
    group = head // GROUP_HEADS
    head_row = ((batch * HEADS + head) * n_chunks + chunk) * CHUNK
    first_i = tl.load(first_ptr + bc * CHUNK + i, mask=i < CHUNK, other=0)
    acs_i = tl.load(acs_ptr + head_row + i, mask=i < CHUNK, other=0.0)
    acs_j = tl.load(acs_ptr + head_row + j, mask=j < CHUNK, other=0.0)
    dt_j = tl.load(dt_ptr + head_row + j, mask=j < CHUNK, other=0.0)
    cb = tl.load(
        cb_ptr + (bc * groups + group) * CHUNK * CHUNK + i[:, None] * CHUNK + j[None, :],
        mask=in_chunk,
        other=0.0,
    )
    causal = in_chunk & (i[:, None] >= j[None, :]) & (j[None, :] >= first_i[:, None])
    diff = (acs_i[:, None] - acs_j[None, :]).to(tl.float32)
    decay = tl.exp(tl.where(causal, diff, float("-inf")))
    tl.store(out_tile, (cb * decay * dt_j[None, :]).to(out_ptr.dtype.element_ty), mask=in_chunk)


@triton.jit(do_not_specialize=_LENGTH_ARGUMENTS)
def _chunk_scan_fwd_kernel(
    x_ptr, y_diag_ptr, y_off_ptr, start_scale_ptr, d_ptr, out_ptr, seqlen, n_chunks, stride_xb, stride_xt, stride_xh,
    HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, CHUNK: tl.constexpr, GROUP_HEADS: tl.constexpr,
    BLOCK_R: tl.constexpr, BLOCK_P: tl.constexpr, EXACT_P: tl.constexpr,
):  # fmt: skip
    # Combine y_diag [B, n_chunks, H, C, P], y_off [B, n_chunks, G, C, Q, P] * start_scale, and D * x into
    # out [B, seqlen, H, P].
    pid = tl.program_id(0).to(tl.int64)
    head = pid % HEADS
    chunk = (pid // HEADS) % n_chunks
    batch = pid // (HEADS * n_chunks)
    groups = HEADS // GROUP_HEADS
    group = head // GROUP_HEADS
    q = head % GROUP_HEADS
    i = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
    p = tl.max_contiguous(tl.arange(0, BLOCK_P), BLOCK_P)
    t_i = chunk * CHUNK + i
    rows = (i < CHUNK) & (t_i < seqlen)
    cell = rows[:, None] if EXACT_P else rows[:, None] & (p[None, :] < HEAD_DIM)
    y_diag = tl.load(y_diag_ptr + (pid * CHUNK + i[:, None]) * HEAD_DIM + p[None, :], mask=cell, other=0.0)
    y_off_base = (((batch * n_chunks + chunk) * groups + group) * CHUNK + i[:, None]) * (
        GROUP_HEADS * HEAD_DIM
    ) + q * HEAD_DIM
    y_off = tl.load(y_off_ptr + y_off_base + p[None, :], mask=cell, other=0.0)
    scale = tl.load(start_scale_ptr + ((batch * HEADS + head) * n_chunks + chunk) * CHUNK + i, mask=rows, other=0.0)
    x_i = tl.load(
        x_ptr + batch * stride_xb + head * stride_xh + t_i[:, None] * stride_xt + p[None, :], mask=cell, other=0.0
    ).to(tl.float32)
    d_h = tl.load(d_ptr + head)
    acc = y_diag + y_off * scale[:, None] + d_h * x_i
    out = out_ptr + ((batch * seqlen + t_i[:, None]) * HEADS + head) * HEAD_DIM + p[None, :]
    tl.store(out, acc, mask=cell)


@triton.jit(do_not_specialize=_TILE_ARGUMENTS)
def _diag_bwd_scores_kernel(
    gx_ptr, m_bwd_ptr, cb_ptr, dt_ptr, acs_ptr, first_ptr, grad_cb_ptr, row_sum_ptr, col_sum_ptr, n_chunks,
    tile_chunks, chunk_offset, HEADS: tl.constexpr, CHUNK: tl.constexpr, GROUP_HEADS: tl.constexpr,
    BLOCK_R: tl.constexpr, NO_MEMSET: tl.constexpr,
):  # fmt: skip
    # For one [i, j] tile of a group in the current chunk tile:
    # - grad_cb[bc, g, i, j] = sum_q gx[tc, h, i, j] * decay * dt_j
    # - row_sum / col_sum partials for grad_acs
    # - write cb * decay into m_bwd[tc, h, i, j] (in m_bwd_ptr's dtype) so bmm(m_bwd^T, grad_out) yields du_diag.
    pid = tl.program_id(0).to(tl.int64)
    groups = HEADS // GROUP_HEADS
    group = pid % groups
    tc = pid // groups
    bc = chunk_offset + tc
    i_block, j_block = tl.program_id(1), tl.program_id(2)
    i = i_block * BLOCK_R + tl.arange(0, BLOCK_R)
    j = j_block * BLOCK_R + tl.arange(0, BLOCK_R)
    in_chunk = (i[:, None] < CHUNK) & (j[None, :] < CHUNK)
    tile = i[:, None] * CHUNK + j[None, :]
    batch = bc // n_chunks
    chunk = bc % n_chunks
    blocks = tl.num_programs(2)
    if j_block > i_block:
        tl.store(
            grad_cb_ptr + (bc * groups + group) * CHUNK * CHUNK + tile,
            tl.zeros((BLOCK_R, BLOCK_R), dtype=grad_cb_ptr.dtype.element_ty),
            mask=in_chunk,
        )
        m_zeros = tl.zeros((BLOCK_R, BLOCK_R), dtype=m_bwd_ptr.dtype.element_ty)
        z_sum = tl.zeros((BLOCK_R,), dtype=tl.float64)
        for q in range(0, GROUP_HEADS):
            head = group * GROUP_HEADS + q
            tl.store(m_bwd_ptr + (tc * HEADS + head) * CHUNK * CHUNK + tile, m_zeros, mask=in_chunk)
            if NO_MEMSET:
                head_row = ((batch * HEADS + head) * n_chunks + chunk) * CHUNK
                tl.store(row_sum_ptr + head_row * blocks + j_block * CHUNK + i, z_sum, mask=i < CHUNK)
                tl.store(col_sum_ptr + head_row * blocks + i_block * CHUNK + j, z_sum, mask=j < CHUNK)
        return
    first_i = tl.load(first_ptr + bc * CHUNK + i, mask=i < CHUNK, other=0)
    causal = in_chunk & (i[:, None] >= j[None, :]) & (j[None, :] >= first_i[:, None])
    cb = tl.load(cb_ptr + (bc * groups + group) * CHUNK * CHUNK + tile, mask=in_chunk, other=0.0)
    grad_cb = tl.zeros((BLOCK_R, BLOCK_R), dtype=tl.float32)
    for q in range(0, GROUP_HEADS):
        head = group * GROUP_HEADS + q
        head_row = ((batch * HEADS + head) * n_chunks + chunk) * CHUNK
        acs_i = tl.load(acs_ptr + head_row + i, mask=i < CHUNK, other=0.0)
        acs_j = tl.load(acs_ptr + head_row + j, mask=j < CHUNK, other=0.0)
        dt_j = tl.load(dt_ptr + head_row + j, mask=j < CHUNK, other=0.0)
        tile_off = (tc * HEADS + head) * CHUNK * CHUNK + tile
        gx = tl.load(gx_ptr + tile_off, mask=in_chunk, other=0.0)
        diff = (acs_i[:, None] - acs_j[None, :]).to(tl.float32)
        decay = tl.exp(tl.where(causal, diff, float("-inf")))
        term = gx * decay * dt_j[None, :]
        grad_cb += term
        weighted = tl.where(i[:, None] > j[None, :], term * cb, 0.0).to(tl.float64)
        tl.store(row_sum_ptr + head_row * blocks + j_block * CHUNK + i, tl.sum(weighted, axis=1), mask=i < CHUNK)
        tl.store(col_sum_ptr + head_row * blocks + i_block * CHUNK + j, tl.sum(weighted, axis=0), mask=j < CHUNK)
        tl.store(m_bwd_ptr + tile_off, (cb * decay).to(m_bwd_ptr.dtype.element_ty), mask=in_chunk)
    tl.store(
        grad_cb_ptr + (bc * groups + group) * CHUNK * CHUNK + tile,
        grad_cb.to(grad_cb_ptr.dtype.element_ty),
        mask=in_chunk,
    )


@triton.jit(do_not_specialize=_LENGTH_ARGUMENTS)
def _chunk_scan_bwd_epilogue_kernel(
    x_ptr, grad_out_ptr, du_diag_ptr, du_state_raw_ptr, y_off_raw_ptr, dt_ptr, local_exp_ptr, start_scale_ptr, d_ptr,
    grad_x_ptr, grad_dt_ptr, state_term_ptr, start_term_ptr, grad_d_ptr, seqlen, n_chunks, stride_xb, stride_xt,
    stride_xh, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, CHUNK: tl.constexpr, GROUP_HEADS: tl.constexpr,
    BLOCK_R: tl.constexpr, BLOCK_P: tl.constexpr, EXACT_P: tl.constexpr,
):  # fmt: skip
    # Combine du_diag [B, n_chunks, H, C, P] and du_state_raw [B, n_chunks, G, C, Q, P] * local_exp to produce grad_x,
    # grad_dt, state_term, start_term, and per-block grad_d partials.
    pid = tl.program_id(0).to(tl.int64)
    head = pid % HEADS
    chunk = (pid // HEADS) % n_chunks
    batch = pid // (HEADS * n_chunks)
    groups = HEADS // GROUP_HEADS
    group = head // GROUP_HEADS
    q = head % GROUP_HEADS
    block = tl.program_id(1)
    j = block * BLOCK_R + tl.arange(0, BLOCK_R)
    p = tl.max_contiguous(tl.arange(0, BLOCK_P), BLOCK_P)
    t_j = chunk * CHUNK + j
    in_chunk = j < CHUNK
    rows = in_chunk & (t_j < seqlen)
    cell = rows[:, None] if EXACT_P else rows[:, None] & (p[None, :] < HEAD_DIM)
    head_row = ((batch * HEADS + head) * n_chunks + chunk) * CHUNK
    dt_j = tl.load(dt_ptr + head_row + j, mask=in_chunk, other=0.0)
    local_exp = tl.load(local_exp_ptr + head_row + j, mask=in_chunk, other=0.0)
    start_scale = tl.load(start_scale_ptr + head_row + j, mask=in_chunk, other=0.0)
    x_j = tl.load(
        x_ptr + batch * stride_xb + head * stride_xh + t_j[:, None] * stride_xt + p[None, :], mask=cell, other=0.0
    ).to(tl.float32)
    grad_j = tl.load(
        grad_out_ptr + ((batch * seqlen + t_j[:, None]) * HEADS + head) * HEAD_DIM + p[None, :], mask=cell, other=0.0
    ).to(tl.float32)
    group_base = (((batch * n_chunks + chunk) * groups + group) * CHUNK + j[:, None]) * (
        GROUP_HEADS * HEAD_DIM
    ) + q * HEAD_DIM
    du_state = tl.load(du_state_raw_ptr + group_base + p[None, :], mask=cell, other=0.0) * local_exp[:, None]
    y_off_raw = tl.load(y_off_raw_ptr + group_base + p[None, :], mask=cell, other=0.0)
    du_diag = tl.load(du_diag_ptr + (pid * CHUNK + j[:, None]) * HEAD_DIM + p[None, :], mask=cell, other=0.0)
    du = du_diag + du_state
    grad_x = dt_j[:, None] * du + tl.load(d_ptr + head) * grad_j
    out = grad_x_ptr + ((batch * seqlen + t_j[:, None]) * HEADS + head) * HEAD_DIM + p[None, :]
    tl.store(out, grad_x.to(grad_x_ptr.dtype.element_ty), mask=cell)
    tl.store(grad_dt_ptr + head_row + j, tl.sum(x_j * du, axis=1), mask=in_chunk)
    tl.store(state_term_ptr + head_row + j, dt_j * tl.sum(x_j * du_state, axis=1), mask=in_chunk)
    tl.store(start_term_ptr + head_row + j, start_scale * tl.sum(grad_j * y_off_raw, axis=1), mask=in_chunk)
    tl.store(grad_d_ptr + pid * tl.num_programs(1) + block, tl.sum(tl.sum(grad_j * x_j, axis=1), axis=0))


@triton.jit(
    do_not_specialize=["seqlen", "n_chunks", "stride_dtb", "stride_dtt", "stride_dth"],
    do_not_specialize_on_alignment=["dt_ptr", "a_ptr"],
)
def _scan_prep_a_dt_kernel(
    dt_ptr, a_ptr, dt_out_ptr, a_dt_ptr, acs_diag_ptr,
    seqlen, n_chunks, stride_dtb, stride_dtt, stride_dth,
    HEADS: tl.constexpr, CHUNK: tl.constexpr, BLOCK_C: tl.constexpr,
):  # fmt: skip
    # Merge dt pad+permute, A*dt, and fp64 acs_diag cumsum; fp32 acs stays on torch.cumsum for exact upstream parity.
    pid = tl.program_id(0).to(tl.int64)
    chunk, bh = pid % n_chunks, pid // n_chunks
    head, batch = bh % HEADS, bh // HEADS
    i = tl.arange(0, BLOCK_C)
    in_chunk = i < CHUNK
    t_i = chunk * CHUNK + i
    dt_i = tl.load(
        dt_ptr + batch * stride_dtb + t_i * stride_dtt + head * stride_dth, mask=in_chunk & (t_i < seqlen), other=0.0
    ).to(tl.float32)
    head_row = pid * CHUNK + i
    tl.store(dt_out_ptr + head_row, dt_i, mask=in_chunk)
    a_dt = tl.load(a_ptr + head).to(tl.float32) * dt_i
    tl.store(a_dt_ptr + head_row, a_dt, mask=in_chunk)
    tl.store(acs_diag_ptr + head_row, tl.cumsum(a_dt.to(tl.float64), axis=0), mask=in_chunk)


@triton.jit(do_not_specialize=["n_chunks"])
def _state_scales_kernel(
    dt_ptr, acs_ptr, first_ptr, local_exp_ptr, local_scale_ptr, start_scale_ptr, log_decay_ptr, n_chunks,
    HEADS: tl.constexpr, CHUNK: tl.constexpr, BLOCK_C: tl.constexpr, WRITE_LOCAL_EXP: tl.constexpr,
):  # fmt: skip
    # Merge the 12 eager ops of _state_scales into one per-chunk launch for forward and backward.
    pid = tl.program_id(0).to(tl.int64)
    chunk, batch = pid % n_chunks, (pid // n_chunks) // HEADS
    bc = batch * n_chunks + chunk
    i = tl.arange(0, BLOCK_C)
    in_chunk = i < CHUNK
    head_row = pid * CHUNK + i
    dt_i = tl.load(dt_ptr + head_row, mask=in_chunk, other=0.0)
    acs = tl.load(acs_ptr + head_row, mask=in_chunk, other=0.0)
    first_i = tl.load(first_ptr + bc * CHUNK + i, mask=in_chunk, other=-1)
    first_last = tl.load(first_ptr + bc * CHUNK + (CHUNK - 1))
    acs_last = tl.load(acs_ptr + pid * CHUNK + (CHUNK - 1))
    local_exp = tl.exp(tl.where(i >= first_last, acs_last - acs, float("-inf")))
    if WRITE_LOCAL_EXP:
        tl.store(local_exp_ptr + head_row, local_exp, mask=in_chunk)
    tl.store(local_scale_ptr + head_row, dt_i * local_exp, mask=in_chunk)
    tl.store(start_scale_ptr + head_row, tl.exp(tl.where(first_i < 0, acs, float("-inf"))), mask=in_chunk)
    tl.store(log_decay_ptr + pid, tl.where(first_last < 0, acs_last, float("-inf")))


@triton.jit(do_not_specialize=["seqlen", "n_chunks"])
def _scan_bwd_dt_a_kernel(
    row_sum_ptr, col_sum_ptr, start_term_ptr, state_term_ptr, grad_log_decay_ptr, dt_c_ptr, grad_dt_c_ptr,
    a_ptr, grad_d_ptr, grad_dt_out_ptr, grad_ad_part_ptr, seqlen, n_chunks,
    HEADS: tl.constexpr, CHUNK: tl.constexpr, BLOCK_C: tl.constexpr, ROW_BLOCK: tl.constexpr,
    ROW_BLOCKS: tl.constexpr, D_BLOCKS: tl.constexpr, STATE_BLOCKS: tl.constexpr,
):  # fmt: skip
    # Merge grad_acs assembly, fp64 reverse cumsum, grad_dt un-permute, and per-chunk grad_A/grad_D partials.
    pid = tl.program_id(0).to(tl.int64)
    total_progs = tl.num_programs(0).to(tl.int64)
    chunk, bh = pid % n_chunks, pid // n_chunks
    head, batch = bh % HEADS, bh // HEADS
    bc = batch * n_chunks + chunk
    i = tl.arange(0, BLOCK_C)
    in_chunk = i < CHUNK
    head_row = pid * CHUNK + i
    block_idx = i // ROW_BLOCK

    rsum = tl.zeros((BLOCK_C,), dtype=tl.float64)
    csum = tl.zeros((BLOCK_C,), dtype=tl.float64)
    for rb in tl.static_range(ROW_BLOCKS):
        rb_off = (pid * ROW_BLOCKS + rb) * CHUNK + i
        rsum += tl.load(row_sum_ptr + rb_off, mask=in_chunk & (rb <= block_idx), other=0.0)
        csum += tl.load(col_sum_ptr + rb_off, mask=in_chunk & (rb >= block_idx), other=0.0)

    start_t = tl.load(start_term_ptr + head_row, mask=in_chunk, other=0.0).to(tl.float64)
    state_t = tl.load(state_term_ptr + head_row, mask=in_chunk, other=0.0).to(tl.float64)
    state_masked = tl.where(i < CHUNK - 1, state_t, 0.0)
    state_sum = tl.sum(state_masked, axis=0)
    glast = tl.load(grad_log_decay_ptr + pid * STATE_BLOCKS).to(tl.float64)
    for sb in range(1, STATE_BLOCKS):
        glast += tl.load(grad_log_decay_ptr + pid * STATE_BLOCKS + sb).to(tl.float64)

    grad_acs = tl.where(
        in_chunk, rsum - csum + start_t - state_masked + tl.where(i == CHUNK - 1, state_sum + glast, 0.0), 0.0
    )
    grad_a_dt = tl.cumsum(grad_acs, axis=0, reverse=True).to(tl.float32)

    dt_i = tl.load(dt_c_ptr + head_row, mask=in_chunk, other=0.0)
    gdt_total = tl.load(grad_dt_c_ptr + head_row, mask=in_chunk, other=0.0) + grad_a_dt * tl.load(a_ptr + head).to(
        tl.float32
    )
    t_i = chunk * CHUNK + i
    tl.store(
        grad_dt_out_ptr + ((batch * seqlen + t_i) * HEADS + head),
        gdt_total.to(grad_dt_out_ptr.dtype.element_ty),
        mask=in_chunk & (t_i < seqlen),
    )
    tl.store(grad_ad_part_ptr + pid, tl.sum(tl.where(in_chunk, grad_a_dt * dt_i, 0.0), axis=0))
    gd_base = (bc * HEADS + head) * D_BLOCKS
    gd_chunk = tl.load(grad_d_ptr + gd_base)
    for rb in range(1, D_BLOCKS):
        gd_chunk += tl.load(grad_d_ptr + gd_base + rb)
    tl.store(grad_ad_part_ptr + total_progs + pid, gd_chunk)


@triton.jit(do_not_specialize=_LENGTH_ARGUMENTS)
def _fused_diag_scan_fwd_kernel(
    x_ptr, cb_ptr, y_off_ptr, dt_ptr, acs_ptr, start_scale_ptr, first_ptr, d_ptr, out_ptr,
    seqlen, n_chunks, stride_xb, stride_xt, stride_xh,
    HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, CHUNK: tl.constexpr, GROUP_HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_P: tl.constexpr,
    EXACT_P: tl.constexpr, STRIDE_ALIGN8: tl.constexpr,
):  # fmt: skip
    # Fuses _pack_x(x_pad) + _diag_weights_fwd + y_diag=M@x + _chunk_scan_fwd in one lower-triangular TC pass.
    # Tile indices are innermost on program_id(0) so all tiles of a head-chunk share x/cb in L2.
    n_i: tl.constexpr = (CHUNK + BLOCK_M - 1) // BLOCK_M
    n_p: tl.constexpr = (HEAD_DIM + BLOCK_P - 1) // BLOCK_P
    linear = tl.program_id(0).to(tl.int64)
    p_block = (linear % n_p).to(tl.int32)
    rem = linear // n_p
    i_block = (rem % n_i).to(tl.int32)
    pid = rem // n_i
    head = pid % HEADS
    chunk = (pid // HEADS) % n_chunks
    batch = pid // (HEADS * n_chunks)
    bc = batch * n_chunks + chunk
    groups = HEADS // GROUP_HEADS
    group = head // GROUP_HEADS
    q = head % GROUP_HEADS
    i = i_block * BLOCK_M + tl.arange(0, BLOCK_M)
    p = p_block * BLOCK_P + tl.max_contiguous(tl.arange(0, BLOCK_P), BLOCK_P)
    t_i = chunk * CHUNK + i
    in_i = i < CHUNK
    rows_i = in_i & (t_i < seqlen)
    cell_i = rows_i[:, None] if EXACT_P else rows_i[:, None] & (p[None, :] < HEAD_DIM)
    head_row = ((batch * HEADS + head) * n_chunks + chunk) * CHUNK
    sb_eff = (stride_xb // 8) * 8 if STRIDE_ALIGN8 else stride_xb
    st_eff = (stride_xt // 8) * 8 if STRIDE_ALIGN8 else stride_xt
    x_base = x_ptr + batch * sb_eff + head * stride_xh

    y_off_base = (((batch * n_chunks + chunk) * groups + group) * CHUNK + i[:, None]) * (
        GROUP_HEADS * HEAD_DIM
    ) + q * HEAD_DIM
    y_off = tl.load(y_off_ptr + y_off_base + p[None, :], mask=cell_i, other=0.0)
    scale = tl.load(start_scale_ptr + head_row + i, mask=rows_i, other=0.0)
    acc = y_off * scale[:, None]

    first_i = tl.load(first_ptr + bc * CHUNK + i, mask=in_i, other=0)
    acs_i = tl.load(acs_ptr + head_row + i, mask=in_i, other=0.0)
    cb_base = cb_ptr + (bc * groups + group) * CHUNK * CHUNK
    num_k = tl.cdiv(tl.minimum((i_block + 1) * BLOCK_M, CHUNK), BLOCK_K)
    for kb in range(0, num_k):
        j = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        in_j = j < CHUNK
        t_j = chunk * CHUNK + j
        rows_j = in_j & (t_j < seqlen)
        in_tile = in_i[:, None] & in_j[None, :]
        cb_tile = tl.load(cb_base + i[:, None] * CHUNK + j[None, :], mask=in_tile, other=0.0)
        acs_j = tl.load(acs_ptr + head_row + j, mask=in_j, other=0.0)
        dt_j = tl.load(dt_ptr + head_row + j, mask=in_j, other=0.0)
        causal = in_tile & (i[:, None] >= j[None, :]) & (j[None, :] >= first_i[:, None])
        diff = (acs_i[:, None] - acs_j[None, :]).to(tl.float32)
        decay = tl.exp(tl.where(causal, diff, float("-inf")))
        m_blk = (cb_tile * decay * dt_j[None, :]).to(x_ptr.dtype.element_ty)
        cell_j = rows_j[:, None] if EXACT_P else rows_j[:, None] & (p[None, :] < HEAD_DIM)
        x_blk = tl.load(x_base + t_j[:, None] * st_eff + p[None, :], mask=cell_j, other=0.0)
        acc = tl.dot(m_blk, x_blk, acc, input_precision="ieee")

    x_i = tl.load(x_base + t_i[:, None] * st_eff + p[None, :], mask=cell_i, other=0.0).to(tl.float32)
    acc += tl.load(d_ptr + head) * x_i
    out = out_ptr + ((batch * seqlen + t_i[:, None]) * HEADS + head) * HEAD_DIM + p[None, :]
    tl.store(out, acc, mask=cell_i)


@triton.jit(do_not_specialize=_LENGTH_ARGUMENTS + ["stride_gb"])
def _fused_diag_bwd_cb_kernel(
    x_ptr, grad_out_ptr, cb_ptr, dt_ptr, acs_ptr, first_ptr, grad_cb_ptr, row_sum_ptr, col_sum_ptr,
    seqlen, n_chunks, stride_xb, stride_xt, stride_xh, stride_gb,
    HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, CHUNK: tl.constexpr, GROUP_HEADS: tl.constexpr,
    BLOCK_R: tl.constexpr, BLOCK_P: tl.constexpr, EXACT_P: tl.constexpr, STRIDE_ALIGN8: tl.constexpr,
    FP32_SUM: tl.constexpr, ZERO_UPPER_SUMS: tl.constexpr,
):  # fmt: skip
    # Fuses _pack_x(x_pad, g_pad) + gx=g@x^T + _diag_bwd_scores without materialising gx or m_bwd.
    # Tile (i_block, j_block) is innermost on program_id(0) so all tiles of a group-chunk share x/grad_out in L2.
    blocks: tl.constexpr = (CHUNK + BLOCK_R - 1) // BLOCK_R
    linear = tl.program_id(0).to(tl.int64)
    tile_id = (linear % (blocks * blocks)).to(tl.int32)
    pid = linear // (blocks * blocks)
    groups = HEADS // GROUP_HEADS
    group = pid % groups
    bc = pid // groups
    batch = bc // n_chunks
    chunk = bc % n_chunks
    i_block, j_block = tile_id // blocks, tile_id % blocks
    i = i_block * BLOCK_R + tl.arange(0, BLOCK_R)
    j = j_block * BLOCK_R + tl.arange(0, BLOCK_R)
    in_i = i < CHUNK
    in_j = j < CHUNK
    in_chunk = in_i[:, None] & in_j[None, :]
    tile = i[:, None] * CHUNK + j[None, :]
    if j_block > i_block:
        tl.store(
            grad_cb_ptr + (bc * groups + group) * CHUNK * CHUNK + tile,
            tl.zeros((BLOCK_R, BLOCK_R), dtype=grad_cb_ptr.dtype.element_ty),
            mask=in_chunk,
        )
        if ZERO_UPPER_SUMS:
            z_sum = tl.zeros((BLOCK_R,), dtype=tl.float64)
            for q in range(0, GROUP_HEADS):
                head = group * GROUP_HEADS + q
                head_row = ((batch * HEADS + head) * n_chunks + chunk) * CHUNK
                tl.store(row_sum_ptr + head_row * blocks + j_block * CHUNK + i, z_sum, mask=in_i)
                tl.store(col_sum_ptr + head_row * blocks + i_block * CHUNK + j, z_sum, mask=in_j)
        return

    t_i = chunk * CHUNK + i
    t_j = chunk * CHUNK + j
    rows_i = in_i & (t_i < seqlen)
    rows_j = in_j & (t_j < seqlen)
    first_i = tl.load(first_ptr + bc * CHUNK + i, mask=in_i, other=0)
    causal = in_chunk & (i[:, None] >= j[None, :]) & (j[None, :] >= first_i[:, None])
    strict_lower = i[:, None] > j[None, :]
    cb = tl.load(cb_ptr + (bc * groups + group) * CHUNK * CHUNK + tile, mask=in_chunk, other=0.0)
    grad_cb = tl.zeros((BLOCK_R, BLOCK_R), dtype=tl.float32)

    sb_eff = (stride_xb // 8) * 8 if STRIDE_ALIGN8 else stride_xb
    st_eff = (stride_xt // 8) * 8 if STRIDE_ALIGN8 else stride_xt
    x_batch_base = x_ptr + batch * sb_eff
    g_batch_base = grad_out_ptr + batch * stride_gb
    g_stride_t = HEADS * HEAD_DIM

    for q in range(0, GROUP_HEADS):
        head = group * GROUP_HEADS + q
        head_row = ((batch * HEADS + head) * n_chunks + chunk) * CHUNK
        gx = tl.zeros((BLOCK_R, BLOCK_R), dtype=tl.float32)
        for p0 in range(0, HEAD_DIM, BLOCK_P):
            p = p0 + tl.max_contiguous(tl.arange(0, BLOCK_P), BLOCK_P)
            if EXACT_P:
                mask_i = rows_i[:, None]
                mask_j = rows_j[:, None]
            else:
                vp = p[None, :] < HEAD_DIM
                mask_i = rows_i[:, None] & vp
                mask_j = rows_j[:, None] & vp
            g_i = tl.load(
                g_batch_base + t_i[:, None] * g_stride_t + head * HEAD_DIM + p[None, :], mask=mask_i, other=0.0
            ).to(x_ptr.dtype.element_ty)
            x_j = tl.load(x_batch_base + head * stride_xh + t_j[:, None] * st_eff + p[None, :], mask=mask_j, other=0.0)
            gx = tl.dot(g_i, tl.trans(x_j), gx, input_precision="ieee")
        acs_i = tl.load(acs_ptr + head_row + i, mask=in_i, other=0.0)
        acs_j = tl.load(acs_ptr + head_row + j, mask=in_j, other=0.0)
        dt_j = tl.load(dt_ptr + head_row + j, mask=in_j, other=0.0)
        diff = (acs_i[:, None] - acs_j[None, :]).to(tl.float32)
        decay = tl.exp(tl.where(causal, diff, float("-inf")))
        term = gx * decay * dt_j[None, :]
        grad_cb += term
        if FP32_SUM:
            weighted = tl.where(strict_lower, term * cb, 0.0)
            tl.store(
                row_sum_ptr + head_row * blocks + j_block * CHUNK + i,
                tl.sum(weighted, axis=1).to(tl.float64),
                mask=in_i,
            )
            tl.store(
                col_sum_ptr + head_row * blocks + i_block * CHUNK + j,
                tl.sum(weighted, axis=0).to(tl.float64),
                mask=in_j,
            )
        else:
            weighted = tl.where(strict_lower, term * cb, 0.0).to(tl.float64)
            tl.store(row_sum_ptr + head_row * blocks + j_block * CHUNK + i, tl.sum(weighted, axis=1), mask=in_i)
            tl.store(col_sum_ptr + head_row * blocks + i_block * CHUNK + j, tl.sum(weighted, axis=0), mask=in_j)
    tl.store(
        grad_cb_ptr + (bc * groups + group) * CHUNK * CHUNK + tile,
        grad_cb.to(grad_cb_ptr.dtype.element_ty),
        mask=in_chunk,
    )


@triton.jit(do_not_specialize=_LENGTH_ARGUMENTS + ["stride_gb"])
def _fused_diag_bwd_du_epilogue_kernel(
    x_ptr, grad_out_ptr, cb_ptr, acs_ptr, first_ptr, du_state_raw_ptr, y_off_raw_ptr, dt_ptr,
    local_exp_ptr, start_scale_ptr, d_ptr, grad_x_ptr, grad_dt_ptr, state_term_ptr, start_term_ptr, grad_d_ptr,
    seqlen, n_chunks, stride_xb, stride_xt, stride_xh, stride_gb,
    HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, CHUNK: tl.constexpr, GROUP_HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_P: tl.constexpr,
    EXACT_P: tl.constexpr, STRIDE_ALIGN8: tl.constexpr,
):  # fmt: skip
    # Fuses du_diag=m_bwd^T@g + _chunk_scan_bwd_epilogue without materialising m_bwd, g_pad, or du_diag.
    # j_block is innermost on program_id(0) so all tiles of a head-chunk share cb/grad_out in L2.
    n_j: tl.constexpr = (CHUNK + BLOCK_N - 1) // BLOCK_N
    linear = tl.program_id(0).to(tl.int64)
    j_block = (linear % n_j).to(tl.int32)
    pid = linear // n_j
    head = pid % HEADS
    chunk = (pid // HEADS) % n_chunks
    batch = pid // (HEADS * n_chunks)
    bc = batch * n_chunks + chunk
    groups = HEADS // GROUP_HEADS
    group = head // GROUP_HEADS
    q = head % GROUP_HEADS
    j = j_block * BLOCK_N + tl.arange(0, BLOCK_N)
    p = tl.max_contiguous(tl.arange(0, BLOCK_P), BLOCK_P)
    in_j = j < CHUNK
    t_j = chunk * CHUNK + j
    rows_j = in_j & (t_j < seqlen)
    cell_j = rows_j[:, None] if EXACT_P else rows_j[:, None] & (p[None, :] < HEAD_DIM)
    head_row = ((batch * HEADS + head) * n_chunks + chunk) * CHUNK
    sb_eff = (stride_xb // 8) * 8 if STRIDE_ALIGN8 else stride_xb
    st_eff = (stride_xt // 8) * 8 if STRIDE_ALIGN8 else stride_xt
    x_base = x_ptr + batch * sb_eff + head * stride_xh
    g_base = grad_out_ptr + batch * stride_gb + head * HEAD_DIM
    g_stride_t = HEADS * HEAD_DIM

    acs_j = tl.load(acs_ptr + head_row + j, mask=in_j, other=0.0)
    cb_base = cb_ptr + (bc * groups + group) * CHUNK * CHUNK
    du_diag = tl.zeros((BLOCK_N, BLOCK_P), dtype=tl.float32)
    ib_start = (j_block * BLOCK_N) // BLOCK_M
    num_m = tl.cdiv(CHUNK, BLOCK_M)
    for ib in range(ib_start, num_m):
        i = ib * BLOCK_M + tl.arange(0, BLOCK_M)
        in_i = i < CHUNK
        t_i = chunk * CHUNK + i
        rows_i = in_i & (t_i < seqlen)
        in_tile = in_i[:, None] & in_j[None, :]
        cb_tile = tl.load(cb_base + i[:, None] * CHUNK + j[None, :], mask=in_tile, other=0.0)
        first_i = tl.load(first_ptr + bc * CHUNK + i, mask=in_i, other=0)
        acs_i = tl.load(acs_ptr + head_row + i, mask=in_i, other=0.0)
        causal = in_tile & (i[:, None] >= j[None, :]) & (j[None, :] >= first_i[:, None])
        diff = (acs_i[:, None] - acs_j[None, :]).to(tl.float32)
        decay = tl.exp(tl.where(causal, diff, float("-inf")))
        m_bwd = (cb_tile * decay).to(x_ptr.dtype.element_ty)
        cell_i = rows_i[:, None] if EXACT_P else rows_i[:, None] & (p[None, :] < HEAD_DIM)
        g_i = tl.load(g_base + t_i[:, None] * g_stride_t + p[None, :], mask=cell_i, other=0.0).to(
            x_ptr.dtype.element_ty
        )
        du_diag = tl.dot(tl.trans(m_bwd), g_i, du_diag, input_precision="ieee")

    # Stage epilogue loads so at most 3 [BLOCK_N, BLOCK_P] fp32 tiles are live at once.
    dt_j = tl.load(dt_ptr + head_row + j, mask=in_j, other=0.0)
    local_exp = tl.load(local_exp_ptr + head_row + j, mask=in_j, other=0.0)
    group_base = (((batch * n_chunks + chunk) * groups + group) * CHUNK + j[:, None]) * (
        GROUP_HEADS * HEAD_DIM
    ) + q * HEAD_DIM
    du_state = tl.load(du_state_raw_ptr + group_base + p[None, :], mask=cell_j, other=0.0) * local_exp[:, None]
    x_j = tl.load(x_base + t_j[:, None] * st_eff + p[None, :], mask=cell_j, other=0.0).to(tl.float32)
    tl.store(state_term_ptr + head_row + j, dt_j * tl.sum(x_j * du_state, axis=1), mask=in_j)
    du = tl.where(cell_j, du_diag, 0.0) + du_state
    tl.store(grad_dt_ptr + head_row + j, tl.sum(x_j * du, axis=1), mask=in_j)
    du_scaled = dt_j[:, None] * du
    grad_j = tl.load(g_base + t_j[:, None] * g_stride_t + p[None, :], mask=cell_j, other=0.0).to(tl.float32)
    out = grad_x_ptr + ((batch * seqlen + t_j[:, None]) * HEADS + head) * HEAD_DIM + p[None, :]
    tl.store(out, (du_scaled + tl.load(d_ptr + head) * grad_j).to(grad_x_ptr.dtype.element_ty), mask=cell_j)
    tl.store(grad_d_ptr + pid * n_j + j_block, tl.sum(tl.sum(grad_j * x_j, axis=1), axis=0))
    start_scale = tl.load(start_scale_ptr + head_row + j, mask=in_j, other=0.0)
    y_off_raw = tl.load(y_off_raw_ptr + group_base + p[None, :], mask=cell_j, other=0.0)
    tl.store(start_term_ptr + head_row + j, start_scale * tl.sum(grad_j * y_off_raw, axis=1), mask=in_j)


@triton.jit(do_not_specialize=_LENGTH_ARGUMENTS)
def _fused_local_state_fwd_kernel(
    x_ptr, scale_ptr, b_g_ptr, local_ptr, seqlen, n_chunks, stride_xb, stride_xt, stride_xh,
    HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, STATE: tl.constexpr, CHUNK: tl.constexpr,
    GROUP_HEADS: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr,
    EXACT_P: tl.constexpr, EXACT_N: tl.constexpr, STRIDE_ALIGN8: tl.constexpr,
):  # fmt: skip
    # Fuses _pack_x(x, local_scale, group_major=True) + local=x_g^T@b_g without writing x_g.
    # Tile (p_block, n_block) is innermost on program_id(0) so tiles of a head-chunk share x/scale in L2.
    n_p: tl.constexpr = (HEAD_DIM + BLOCK_P - 1) // BLOCK_P
    n_n: tl.constexpr = (STATE + BLOCK_N - 1) // BLOCK_N
    linear = tl.program_id(0).to(tl.int64)
    n_block = (linear % n_n).to(tl.int32)
    rem = linear // n_n
    p_block = (rem % n_p).to(tl.int32)
    pid = rem // n_p
    head = pid % HEADS
    chunk = (pid // HEADS) % n_chunks
    batch = pid // (HEADS * n_chunks)
    bc = batch * n_chunks + chunk
    groups = HEADS // GROUP_HEADS
    group = head // GROUP_HEADS
    p = p_block * BLOCK_P + tl.max_contiguous(tl.arange(0, BLOCK_P), BLOCK_P)
    n = n_block * BLOCK_N + tl.max_contiguous(tl.arange(0, BLOCK_N), BLOCK_N)
    sb_eff = (stride_xb // 8) * 8 if STRIDE_ALIGN8 else stride_xb
    st_eff = (stride_xt // 8) * 8 if STRIDE_ALIGN8 else stride_xt
    x_base = x_ptr + batch * sb_eff + head * stride_xh
    b_base = b_g_ptr + (bc * groups + group) * CHUNK * STATE
    head_row = ((batch * HEADS + head) * n_chunks + chunk) * CHUNK
    acc = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    for kb in range(0, tl.cdiv(CHUNK, BLOCK_K)):
        k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        in_k = k < CHUNK
        t_k = chunk * CHUNK + k
        rows_k = in_k & (t_k < seqlen)
        mask_x = rows_k[:, None] if EXACT_P else rows_k[:, None] & (p[None, :] < HEAD_DIM)
        mask_b = in_k[:, None] if EXACT_N else in_k[:, None] & (n[None, :] < STATE)
        x_blk = tl.load(x_base + t_k[:, None] * st_eff + p[None, :], mask=mask_x, other=0.0).to(tl.float32)
        sc_k = tl.load(scale_ptr + head_row + k, mask=in_k, other=0.0)
        x_s = (x_blk * sc_k[:, None]).to(b_g_ptr.dtype.element_ty)
        b_blk = tl.load(b_base + k[:, None] * STATE + n[None, :], mask=mask_b, other=0.0)
        acc = tl.dot(tl.trans(x_s), b_blk, acc, input_precision="ieee")
    out_base = local_ptr + pid * HEAD_DIM * STATE + p[:, None] * STATE + n[None, :]
    if EXACT_P and EXACT_N:
        tl.store(out_base, acc)
    else:
        tl.store(out_base, acc, mask=(p[:, None] < HEAD_DIM) & (n[None, :] < STATE))


@triton.jit(do_not_specialize=_LENGTH_ARGUMENTS)
def _fused_grad_b_bwd_kernel(
    x_ptr, scale_ptr, grad_local_ptr, grad_b_g_ptr, seqlen, n_chunks, stride_xb, stride_xt, stride_xh,
    HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, STATE: tl.constexpr, CHUNK: tl.constexpr,
    GROUP_HEADS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr,
    EXACT_P: tl.constexpr, EXACT_N: tl.constexpr, STRIDE_ALIGN8: tl.constexpr,
):  # fmt: skip
    # Fuses _pack_x(x, local_scale, group_major=True) + grad_b_g=x_scaled@grad_local_g without writing x_scaled.
    # Tile (i_block, n_block) is innermost on program_id(0) so tiles of a group-chunk share x/grad_local in L2.
    n_i: tl.constexpr = (CHUNK + BLOCK_M - 1) // BLOCK_M
    n_n: tl.constexpr = (STATE + BLOCK_N - 1) // BLOCK_N
    linear = tl.program_id(0).to(tl.int64)
    n_block = (linear % n_n).to(tl.int32)
    rem = linear // n_n
    i_block = (rem % n_i).to(tl.int32)
    pid = rem // n_i
    groups = HEADS // GROUP_HEADS
    group = pid % groups
    bc = pid // groups
    batch = bc // n_chunks
    chunk = bc % n_chunks
    i = i_block * BLOCK_M + tl.arange(0, BLOCK_M)
    n = n_block * BLOCK_N + tl.max_contiguous(tl.arange(0, BLOCK_N), BLOCK_N)
    in_i = i < CHUNK
    t_i = chunk * CHUNK + i
    rows_i = in_i & (t_i < seqlen)
    sb_eff = (stride_xb // 8) * 8 if STRIDE_ALIGN8 else stride_xb
    st_eff = (stride_xt // 8) * 8 if STRIDE_ALIGN8 else stride_xt
    x_batch_base = x_ptr + batch * sb_eff
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for q in range(0, GROUP_HEADS):
        head = group * GROUP_HEADS + q
        head_row = ((batch * HEADS + head) * n_chunks + chunk) * CHUNK
        sc_i = tl.load(scale_ptr + head_row + i, mask=in_i, other=0.0)
        gl_head_base = grad_local_ptr + (bc * HEADS + head) * HEAD_DIM * STATE
        for p0 in range(0, HEAD_DIM, BLOCK_P):
            p = p0 + tl.max_contiguous(tl.arange(0, BLOCK_P), BLOCK_P)
            mask_x = rows_i[:, None] if EXACT_P else rows_i[:, None] & (p[None, :] < HEAD_DIM)
            x_blk = tl.load(
                x_batch_base + head * stride_xh + t_i[:, None] * st_eff + p[None, :], mask=mask_x, other=0.0
            ).to(tl.float32)
            x_s = (x_blk * sc_i[:, None]).to(grad_local_ptr.dtype.element_ty)
            if EXACT_P and EXACT_N:
                gl_blk = tl.load(gl_head_base + p[:, None] * STATE + n[None, :])
            else:
                gl_blk = tl.load(
                    gl_head_base + p[:, None] * STATE + n[None, :],
                    mask=(p[:, None] < HEAD_DIM) & (n[None, :] < STATE),
                    other=0.0,
                )
            acc = tl.dot(x_s, gl_blk, acc, input_precision="ieee")
    out_mask = in_i[:, None] if EXACT_N else in_i[:, None] & (n[None, :] < STATE)
    tl.store(grad_b_g_ptr + (pid * CHUNK + i[:, None]) * STATE + n[None, :], acc, mask=out_mask)


def _pass_states_forward(
    local: torch.Tensor,
    log_decay: torch.Tensor,
    initial: torch.Tensor | None,
    *,
    start_bmm: torch.Tensor | None = None,
    stream: int = 0,
    cache_key: tuple | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, chunks, heads = local.shape[:3]
    dim = math.prod(local.shape[3:])
    start = torch.empty_like(local)
    write_bmm = start_bmm is not None
    final = torch.empty((batch, heads, *local.shape[3:]), dtype=local.dtype, device=local.device)
    if initial is not None:
        initial = initial.to(local.dtype).contiguous()
    _launch_triton(
        _state_passing_fwd_kernel, (triton.cdiv(dim, _STATE_BLOCK), batch, heads), stream, cache_key,
        (initial is not None, write_bmm, _STATE_BLOCK),
        local, log_decay, local if initial is None else initial, start, start if start_bmm is None else start_bmm,
        final, chunks, heads, dim,
    )  # fmt: skip
    return start, final


def _pass_states_backward(
    start: torch.Tensor,
    log_decay: torch.Tensor,
    grad_start: torch.Tensor | None,
    grad_final: torch.Tensor | None,
    *,
    grad_local_dtype: torch.dtype | None = None,
    start_bmm: torch.Tensor | None = None,
    reduce_log_decay: bool = True,
    stream: int = 0,
    cache_key: tuple | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The gradients of the local states, the log decays, and the start state."""
    batch, chunks, heads = start.shape[:3]
    dim = math.prod(start.shape[3:])
    blocks = triton.cdiv(dim, _STATE_BLOCK)
    grad_local = torch.empty(
        start.shape, dtype=start.dtype if grad_local_dtype is None else grad_local_dtype, device=start.device
    )
    write_start_bmm = start_bmm is not None
    grad_log_decay = torch.empty((batch, heads, chunks, blocks), dtype=start.dtype, device=start.device)
    grad_initial = torch.empty((batch, heads, *start.shape[3:]), dtype=start.dtype, device=start.device)
    gs = start if grad_start is None else grad_start.contiguous()
    gf = start if grad_final is None else grad_final.contiguous()
    _launch_triton(
        _state_passing_bwd_kernel, (blocks, batch, heads), stream, cache_key,
        (grad_start is not None, grad_final is not None, write_start_bmm, _STATE_BLOCK),
        start, log_decay, gs, gf, grad_local, start if start_bmm is None else start_bmm, grad_log_decay, grad_initial,
        chunks, heads, dim,
    )  # fmt: skip
    return grad_local, grad_log_decay.sum(-1) if reduce_log_decay else grad_log_decay, grad_initial


class _Layout:
    """The launch geometry one scan shares across its kernels."""

    def __init__(self, x: torch.Tensor, b: torch.Tensor, c: torch.Tensor, chunk_size: int):
        self.batch, self.seqlen, self.heads, self.head_dim = x.shape
        self.groups, self.state = b.shape[2:]
        self.group_heads = self.heads // self.groups
        self.chunk = chunk_size
        self.n_chunks = triton.cdiv(self.seqlen, chunk_size)
        self.total_chunks = self.batch * self.n_chunks
        self.n_group_chunks = self.total_chunks * self.groups
        self.total_head_chunks = self.total_chunks * self.heads
        self.group_width = self.group_heads * self.head_dim
        self.row_block = min(_ROW_BLOCK, max(16, triton.next_power_of_2(chunk_size)))
        self.row_blocks = triton.cdiv(chunk_size, self.row_block)
        self.block_c = max(16, triton.next_power_of_2(chunk_size))
        self.block_p = max(16, triton.next_power_of_2(self.head_dim))
        self.block_n = max(16, triton.next_power_of_2(self.state))
        self.state_dim = self.head_dim * self.state
        self.state_blocks = triton.cdiv(self.state_dim, _STATE_BLOCK)
        self.bmm_dtype = gemm_dtype(x) if x.dtype == b.dtype == c.dtype else torch.float32
        self.is_half_bmm = self.bmm_dtype != torch.float32
        chunk_score_bytes = self.heads * chunk_size * chunk_size * 4
        tile_bytes = diag_tile_bytes(x)
        self.diag_tile_bytes = tile_bytes
        self.tile_chunks = max(1, min(self.total_chunks, tile_bytes // max(1, chunk_score_bytes)))
        exact_p, exact_n = self.head_dim == self.block_p, self.state == self.block_n
        self.diag_ce = (self.heads, chunk_size, self.group_heads, self.row_block)
        self.diag_bwd_ce = ((*self.diag_ce, False), (*self.diag_ce, True))
        self.pack_ce_f = (self.heads, self.head_dim, chunk_size, self.group_heads, False, False, self.row_block, self.block_p, exact_p)  # fmt: skip
        self.pack_ce_t = (self.heads, self.head_dim, chunk_size, self.group_heads, True, True, self.row_block, self.block_p, exact_p)  # fmt: skip
        self.fwd_ce = (self.heads, self.head_dim, chunk_size, self.group_heads, self.row_block, self.block_p, exact_p)
        self.group_ce = (self.groups, self.state, chunk_size, self.row_block, self.block_n, exact_n)
        self.prep_ce = (self.heads, chunk_size, self.block_c)
        self.scales_ce = ((*self.prep_ce, False), (*self.prep_ce, True))
        self.bwd_dt_a_ce = (
            self.heads, chunk_size, self.block_c, self.row_block, self.row_blocks, self.row_blocks, self.state_blocks,
        )  # fmt: skip
        self.grid_group = (self.n_group_chunks, self.row_blocks, 1)
        self.grid_head_rows = (self.total_head_chunks, self.row_blocks, 1)
        self.grid_prep = (self.total_head_chunks, 1, 1)

        dev_idx = (torch.cuda.current_device() if x.device.index is None else x.device.index) if x.is_cuda else -1
        _, _, _, diag_fwd_bm, diag_bwd_bn, diag_bwd_cb_warps = _mamba_kernel_config(dev_idx)
        self.fused_fwd_bm = min(diag_fwd_bm, self.block_c)
        self.fused_fwd_bk = min(32, self.block_c)
        self.fused_fwd_bp = min(64, self.block_p)
        self.fused_bwd_bm = min(32, self.block_c)
        self.fused_bwd_bn = min(diag_bwd_bn, self.block_c)
        self.fused_bwd_cb_warps = diag_bwd_cb_warps
        self.fused_d_blocks = triton.cdiv(chunk_size, self.fused_bwd_bn)
        self.fused_local_bk = min(32, self.block_c)
        self.fused_local_bn = min(64, self.block_n)
        self.fused_gb_bm = min(64, self.block_c)
        f_exact_p = (self.head_dim % self.fused_fwd_bp) == 0
        f_exact_n = (self.state % self.fused_local_bn) == 0
        self.fused_fwd_ce = tuple(
            (
                self.heads,
                self.head_dim,
                chunk_size,
                self.group_heads,
                self.fused_fwd_bm,
                self.fused_fwd_bk,
                self.fused_fwd_bp,
                f_exact_p,
                align8,
            )
            for align8 in (False, True)
        )
        self.fused_bwd_cb_ce = tuple(
            tuple(
                (
                    self.heads,
                    self.head_dim,
                    chunk_size,
                    self.group_heads,
                    self.row_block,
                    self.fused_fwd_bp,
                    f_exact_p,
                    align8,
                    True,
                    zero_upper,
                )
                for zero_upper in (False, True)
            )
            for align8 in (False, True)
        )
        self.fused_bwd_du_ce = tuple(
            (
                self.heads,
                self.head_dim,
                chunk_size,
                self.group_heads,
                self.fused_bwd_bm,
                self.fused_bwd_bn,
                self.fused_fwd_bp,
                f_exact_p,
                align8,
            )
            for align8 in (False, True)
        )
        self.fused_local_ce = tuple(
            (
                self.heads,
                self.head_dim,
                self.state,
                chunk_size,
                self.group_heads,
                self.fused_local_bk,
                self.fused_fwd_bp,
                self.fused_local_bn,
                f_exact_p,
                f_exact_n,
                align8,
            )
            for align8 in (False, True)
        )
        self.fused_gb_ce = tuple(
            (
                self.heads,
                self.head_dim,
                self.state,
                chunk_size,
                self.group_heads,
                self.fused_gb_bm,
                self.fused_fwd_bp,
                self.fused_local_bn,
                f_exact_p,
                f_exact_n,
                align8,
            )
            for align8 in (False, True)
        )
        self.bwd_dt_a_ce_fused = (
            self.heads, chunk_size, self.block_c, self.row_block, self.row_blocks, self.fused_d_blocks,
            self.state_blocks,
        )  # fmt: skip
        self.grid_fused_fwd = (
            self.total_head_chunks * triton.cdiv(chunk_size, self.fused_fwd_bm) * triton.cdiv(self.head_dim, self.fused_fwd_bp),
            1, 1,
        )  # fmt: skip
        self.grid_fused_bwd_cb = (self.n_group_chunks * self.row_blocks * self.row_blocks, 1, 1)
        self.grid_fused_bwd_du = (self.total_head_chunks * self.fused_d_blocks, 1, 1)
        self.grid_fused_local = (
            self.total_head_chunks * triton.cdiv(self.head_dim, self.fused_fwd_bp) * triton.cdiv(self.state, self.fused_local_bn),
            1, 1,
        )  # fmt: skip
        self.grid_fused_gb = (
            self.n_group_chunks * triton.cdiv(chunk_size, self.fused_gb_bm) * triton.cdiv(self.state, self.fused_local_bn),
            1, 1,
        )  # fmt: skip

    def group_chunks(self, tensor: torch.Tensor, stream: int = 0, key: tuple | None = None) -> torch.Tensor:
        """``[batch, seqlen, groups, state]`` as contiguous ``[batch * chunks * groups, chunk, state]``."""
        out = torch.empty((self.n_group_chunks, self.chunk, self.state), dtype=self.bmm_dtype, device=tensor.device)
        _launch_triton(
            _pack_group_kernel, self.grid_group, stream, key, self.group_ce,
            tensor, out, self.seqlen, self.n_chunks, tensor.stride(0), tensor.stride(1), tensor.stride(2),
        )  # fmt: skip
        return out

    def unchunk_group(
        self, tensor: torch.Tensor, out_dtype: torch.dtype, stream: int = 0, key: tuple | None = None
    ) -> torch.Tensor:
        """``[batch * chunks * groups, chunk, state]`` back to contiguous ``[batch, seqlen, groups, state]``."""
        out = torch.empty((self.batch, self.seqlen, self.groups, self.state), dtype=out_dtype, device=tensor.device)
        _launch_triton(
            _unpack_group_kernel, self.grid_group, stream, key, self.group_ce, tensor, out, self.seqlen, self.n_chunks
        )
        return out


def _get_layout(x: torch.Tensor, b: torch.Tensor, c: torch.Tensor, chunk_size: int) -> _Layout:
    dev = (torch.cuda.current_device() if x.device.index is None else x.device.index) if x.is_cuda else -1
    bmm_dtype = gemm_dtype(x) if x.dtype == b.dtype == c.dtype else torch.float32
    key = (dev, *x.shape, b.shape[2], b.shape[3], chunk_size, bmm_dtype, diag_tile_bytes(x), _ROW_BLOCK, _STATE_BLOCK)
    layout = _layout_cache.get(key)
    if layout is None:
        if len(_layout_cache) >= 64:
            _layout_cache.clear()
        layout = _Layout(x, b, c, chunk_size)
        _layout_cache[key] = layout
    return layout


def _bmm(is_half: bool, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    if is_half:
        return torch.bmm(a, b, out_dtype=torch.float32) if out is None else torch.baddbmm(out, a, b, out_dtype=torch.float32, out=out)  # fmt: skip
    product = torch.bmm(a, b)
    return product if out is None else out.add_(product)


def _bmm_out(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, is_half: bool | None = None) -> None:
    if (gemm_dtype(a) != torch.float32) if is_half is None else is_half:
        torch.bmm(a, b, out_dtype=torch.float32, out=out)
    else:
        torch.bmm(a, b, out=out)


def _masked_exp(keep: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    """``exp(exponent)`` where ``keep`` holds, else exactly 0."""
    return torch.exp(torch.where(keep, exponent, float("-inf")))


def _pack_x(
    layout: _Layout, x: torch.Tensor, scale: torch.Tensor | None, *, group_major: bool, stream: int = 0, key: tuple | None = None
) -> torch.Tensor:  # fmt: skip
    shape = (
        (layout.n_group_chunks, layout.chunk, layout.group_width)
        if group_major
        else (layout.total_chunks, layout.heads, layout.chunk, layout.head_dim)
    )
    out = torch.empty(shape, dtype=layout.bmm_dtype, device=x.device)
    ce = layout.pack_ce_t if (scale is not None and group_major) else layout.pack_ce_f
    _launch_triton(
        _pack_x_kernel, layout.grid_head_rows, stream, key, ce,
        x, out if scale is None else scale, out, layout.seqlen, layout.n_chunks, x.stride(0), x.stride(1), x.stride(2),
    )  # fmt: skip
    return out


def _state_scales(dt, acs, first) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per position, the chunk-end decay ``exp(acs_last - acs_j)`` (zero outside the chunk's final document), the local
    state weight ``dt_j * local_exp``, the start state weight ``exp(acs_i)`` (positions continuing an earlier chunk),
    and per chunk the log decay carrying the state on, ``-inf`` where a document opens inside the chunk."""
    first = first[:, None]
    first_last = first[..., -1:]
    sources = torch.arange(acs.shape[-1], device=acs.device) >= first_last
    local_exp = _masked_exp(sources, acs[..., -1:] - acs)
    local = dt * local_exp
    start = _masked_exp(first < 0, acs)
    log_decay = torch.where(first_last[..., 0] < 0, acs[..., -1], float("-inf")).contiguous()
    return local_exp, local, start, log_decay


class _ChunkScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dt, a, acs, acs_diag, b, c, d, initial, first, chunk_size, fast_host):
        layout = _get_layout(x, b, c, chunk_size) if fast_host else _Layout(x, b, c, chunk_size)
        fast_kernels = mamba_fast_kernels_enabled()
        use_fused = fast_kernels and layout.is_half_bmm and layout.head_dim <= 64 and x.dtype == layout.bmm_dtype
        if x.is_cuda:
            _report_mamba_kernels("fused_n2" if use_fused else "base", layout.fused_fwd_bm, layout.fused_bwd_bn)
        d32 = d.float().contiguous()
        ptrs = (x.data_ptr(), b.data_ptr(), c.data_ptr(), d32.data_ptr(), first.data_ptr(), 0 if initial is None else initial.data_ptr())  # fmt: skip
        dev, stream = _direct_ready(fast_host, x, ptrs, (x.stride(0), b.stride(0), c.stride(0), dt.stride(0)))
        ok = dev >= 0
        x_s12 = (x.stride(1), x.stride(2))
        x_align8 = (x.data_ptr() & 15 == 0) and (x.stride(0) & 7 == 0) and (x.stride(1) & 7 == 0)

        b_g = layout.group_chunks(b, stream, ("pg", dev, b.dtype, layout.bmm_dtype, layout.group_ce) if ok else None)
        c_g = layout.group_chunks(c, stream, ("pg", dev, c.dtype, layout.bmm_dtype, layout.group_ce) if ok else None)
        cb = _bmm(layout.is_half_bmm, c_g, b_g.transpose(1, 2)).view(
            layout.batch, layout.n_chunks, layout.groups, layout.chunk, layout.chunk
        )

        if fast_host:
            a32 = a.float().contiguous()
            dt_shape = (layout.batch, layout.heads, layout.n_chunks, layout.chunk)
            dt_c = torch.empty(dt_shape, dtype=torch.float32, device=x.device)
            a_dt = torch.empty(dt_shape, dtype=torch.float32, device=x.device)
            acs_diag = torch.empty(dt_shape, dtype=torch.float64, device=x.device)
            _launch_triton(
                _scan_prep_a_dt_kernel, layout.grid_prep, stream,
                ("prep", dev, dt.dtype, layout.prep_ce) if ok else None, layout.prep_ce,
                dt, a32, dt_c, a_dt, acs_diag, layout.seqlen, layout.n_chunks, dt.stride(0), dt.stride(1), dt.stride(2),
            )  # fmt: skip
            acs = torch.cumsum(a_dt, dim=-1)
            del a_dt
            local_scale = torch.empty(dt_shape, dtype=torch.float32, device=x.device)
            start_scale = torch.empty(dt_shape, dtype=torch.float32, device=x.device)
            log_decay = torch.empty(
                (layout.batch, layout.heads, layout.n_chunks), dtype=torch.float32, device=x.device
            )
            scales_ce = layout.scales_ce[0]
            _launch_triton(
                _state_scales_kernel, layout.grid_prep, stream,
                ("ss", dev, scales_ce) if ok else None, scales_ce,
                dt_c, acs, first, local_scale, local_scale, start_scale, log_decay, layout.n_chunks,
            )  # fmt: skip
            dt_dtype, a_dtype = dt.dtype, a.dtype
        else:
            a32, dt_c, dt_dtype, a_dtype = None, dt, None, None
            _, local_scale, start_scale, log_decay = _state_scales(dt_c, acs, first)

        if use_fused:
            local = torch.empty(
                (layout.batch, layout.n_chunks, layout.heads, layout.head_dim, layout.state),
                dtype=torch.float32,
                device=x.device,
            )
            fl_ce = layout.fused_local_ce[x_align8]
            _launch_triton(
                _fused_local_state_fwd_kernel, layout.grid_fused_local, stream,
                ("flf", dev, x.dtype, layout.bmm_dtype, x_s12, fl_ce) if ok else None, fl_ce,
                x, local_scale, b_g, local, layout.seqlen, layout.n_chunks, x.stride(0), x.stride(1), x.stride(2),
            )  # fmt: skip
            del b_g, local_scale
        else:
            x_g = _pack_x(
                layout, x, local_scale, group_major=True, stream=stream,
                key=("px", dev, x.dtype, layout.bmm_dtype, x_s12, layout.pack_ce_t) if ok else None,
            )  # fmt: skip
            local = _bmm(layout.is_half_bmm, x_g.transpose(1, 2), b_g).view(
                layout.batch, layout.n_chunks, layout.heads, layout.head_dim, layout.state
            )
            del b_g, x_g, local_scale

        cast_bmm = layout.bmm_dtype != local.dtype
        start_bmm = torch.empty(local.shape, dtype=layout.bmm_dtype, device=local.device) if cast_bmm else None
        spf_key = ("spf", dev, local.dtype, layout.bmm_dtype, initial is not None, cast_bmm, layout.heads, layout.state_dim, _STATE_BLOCK) if ok else None  # fmt: skip
        start, final = _pass_states_forward(local, log_decay, initial, start_bmm=start_bmm, stream=stream, cache_key=spf_key)  # fmt: skip
        del local, log_decay

        start_src = start if start_bmm is None else start_bmm
        start_g = start_src.view(layout.n_group_chunks, layout.group_width, layout.state)
        y_off = _bmm(layout.is_half_bmm, c_g, start_g.transpose(1, 2))
        del c_g, start_bmm, start_src, start_g

        out = torch.empty(
            (layout.batch, layout.seqlen, layout.heads, layout.head_dim), dtype=torch.float32, device=x.device
        )
        if use_fused:
            ff_ce = layout.fused_fwd_ce[x_align8]
            _launch_triton(
                _fused_diag_scan_fwd_kernel, layout.grid_fused_fwd, stream,
                ("fdsf", dev, x.dtype, x_s12, ff_ce) if ok else None, ff_ce,
                x, cb, y_off, dt_c, acs_diag, start_scale, first, d32, out,
                layout.seqlen, layout.n_chunks, x.stride(0), x.stride(1), x.stride(2),
            )  # fmt: skip
        else:
            x_pad = _pack_x(
                layout, x, None, group_major=False, stream=stream,
                key=("px", dev, x.dtype, layout.bmm_dtype, x_s12, layout.pack_ce_f) if ok else None,
            )  # fmt: skip
            y_diag = torch.empty(x_pad.shape, dtype=torch.float32, device=x.device)
            m_buf = torch.empty(
                (layout.tile_chunks, layout.heads, layout.chunk, layout.chunk), dtype=layout.bmm_dtype, device=x.device
            )
            dwf_key = ("dwf", dev, layout.bmm_dtype, layout.diag_ce) if ok else None
            for c0 in range(0, layout.total_chunks, layout.tile_chunks):
                tc = min(layout.tile_chunks, layout.total_chunks - c0)
                m_tile = m_buf[:tc]
                _launch_triton(
                    _diag_weights_fwd_kernel, (tc * layout.heads, layout.row_blocks, layout.row_blocks), stream, dwf_key,
                    layout.diag_ce, cb, dt_c, acs_diag, first, m_tile, layout.n_chunks, tc, c0,
                )  # fmt: skip
                _bmm_out(
                    m_tile.view(tc * layout.heads, layout.chunk, layout.chunk),
                    x_pad[c0 : c0 + tc].view(tc * layout.heads, layout.chunk, layout.head_dim),
                    y_diag[c0 : c0 + tc].view(tc * layout.heads, layout.chunk, layout.head_dim),
                    is_half=layout.is_half_bmm,
                )
            del m_buf, x_pad
            _launch_triton(
                _chunk_scan_fwd_kernel, layout.grid_head_rows, stream,
                ("csf", dev, x.dtype, x_s12, layout.fwd_ce) if ok else None, layout.fwd_ce,
                x, y_diag, y_off, start_scale, d32, out, layout.seqlen, layout.n_chunks, x.stride(0), x.stride(1), x.stride(2),
            )  # fmt: skip
        saved = (x, b, c, dt_c, a32, acs, acs_diag, first, d32, cb, start) if fast_host else (x, b, c, dt_c, acs, acs_diag, first, d32, cb, start)  # fmt: skip
        ctx.save_for_backward(*saved)
        ctx.layout = layout
        ctx.fast_host = fast_host
        ctx.fast_kernels = fast_kernels
        ctx.input_dtypes = (b.dtype, d.dtype, None if initial is None else initial.dtype, dt_dtype, a_dtype)
        ctx.set_materialize_grads(False)
        return out, final

    @staticmethod
    def backward(ctx, grad_out, grad_final):
        fast_host = ctx.fast_host
        if fast_host:
            x, b, c, dt, a32, acs, acs_diag, first, d32, cb, start = ctx.saved_tensors
        else:
            x, b, c, dt, acs, acs_diag, first, d32, cb, start = ctx.saved_tensors
            a32 = None
        layout = ctx.layout
        use_fused = ctx.fast_kernels and layout.is_half_bmm and layout.head_dim <= 64 and x.dtype == layout.bmm_dtype
        b_dtype, d_dtype, initial_dtype, dt_dtype, a_dtype = ctx.input_dtypes
        grad_out = torch.zeros(x.shape, dtype=x.dtype, device=x.device) if grad_out is None else grad_out.contiguous()

        ptrs = (
            x.data_ptr(), b.data_ptr(), c.data_ptr(), grad_out.data_ptr(), d32.data_ptr(), first.data_ptr(),
            0 if a32 is None else a32.data_ptr(), 0 if grad_final is None else grad_final.data_ptr(),
        )  # fmt: skip
        dev, stream = _direct_ready(fast_host, x, ptrs, (x.stride(0), b.stride(0), c.stride(0), grad_out.stride(0)))
        ok = dev >= 0
        x_s12, g_s12 = (x.stride(1), x.stride(2)), (grad_out.stride(1), grad_out.stride(2))
        x_align8 = (x.data_ptr() & 15 == 0) and (x.stride(0) & 7 == 0) and (x.stride(1) & 7 == 0)

        b_g = layout.group_chunks(b, stream, ("pg", dev, b.dtype, layout.bmm_dtype, layout.group_ce) if ok else None)
        c_g = layout.group_chunks(c, stream, ("pg", dev, c.dtype, layout.bmm_dtype, layout.group_ce) if ok else None)
        if fast_host:
            local_exp = torch.empty_like(dt)
            local_scale = torch.empty_like(dt)
            start_scale = torch.empty_like(dt)
            log_decay = torch.empty(
                (layout.batch, layout.heads, layout.n_chunks), dtype=torch.float32, device=x.device
            )
            scales_ce = layout.scales_ce[1]
            _launch_triton(
                _state_scales_kernel, layout.grid_prep, stream,
                ("ss", dev, scales_ce) if ok else None, scales_ce,
                dt, acs, first, local_exp, local_scale, start_scale, log_decay, layout.n_chunks,
            )  # fmt: skip
        else:
            local_exp, local_scale, start_scale, log_decay = _state_scales(dt, acs, first)

        g_scaled = _pack_x(
            layout, grad_out, start_scale, group_major=True, stream=stream,
            key=("px", dev, grad_out.dtype, layout.bmm_dtype, g_s12, layout.pack_ce_t) if ok else None,
        )  # fmt: skip
        grad_start = _bmm(layout.is_half_bmm, g_scaled.transpose(1, 2), c_g).view(
            layout.batch, layout.n_chunks, layout.heads, layout.head_dim, layout.state
        )
        cast_bmm = layout.bmm_dtype != start.dtype
        start_bmm = torch.empty(start.shape, dtype=layout.bmm_dtype, device=start.device) if cast_bmm else None
        spb_key = ("spb", dev, start.dtype, layout.bmm_dtype, grad_final is not None, None if grad_final is None else grad_final.dtype, cast_bmm, layout.heads, layout.state_dim, _STATE_BLOCK) if ok else None  # fmt: skip
        grad_local_bmm, grad_last_or_parts, grad_initial = _pass_states_backward(
            start, log_decay, grad_start, grad_final, grad_local_dtype=layout.bmm_dtype, start_bmm=start_bmm,
            reduce_log_decay=not fast_host, stream=stream, cache_key=spb_key,
        )  # fmt: skip
        del grad_start, log_decay

        n_group_chunks, group_width = layout.n_group_chunks, layout.group_width
        start_src = start if start_bmm is None else start_bmm
        start_g = start_src.view(n_group_chunks, group_width, layout.state)
        grad_local_g = grad_local_bmm.view(n_group_chunks, group_width, layout.state)

        grad_c_g = _bmm(layout.is_half_bmm, g_scaled, start_g)
        del g_scaled
        if use_fused:
            grad_b_g = torch.empty((n_group_chunks, layout.chunk, layout.state), dtype=torch.float32, device=x.device)
            fgb_ce = layout.fused_gb_ce[x_align8]
            _launch_triton(
                _fused_grad_b_bwd_kernel, layout.grid_fused_gb, stream,
                ("fgbb", dev, x.dtype, layout.bmm_dtype, x_s12, fgb_ce) if ok else None, fgb_ce,
                x, local_scale, grad_local_bmm, grad_b_g, layout.seqlen, layout.n_chunks,
                x.stride(0), x.stride(1), x.stride(2),
            )  # fmt: skip
            del local_scale
        else:
            x_scaled = _pack_x(
                layout, x, local_scale, group_major=True, stream=stream,
                key=("px", dev, x.dtype, layout.bmm_dtype, x_s12, layout.pack_ce_t) if ok else None,
            )  # fmt: skip
            grad_b_g = _bmm(layout.is_half_bmm, x_scaled, grad_local_g)
            del x_scaled, local_scale

        y_off_raw = _bmm(layout.is_half_bmm, c_g, start_g.transpose(1, 2))
        du_state_raw = _bmm(layout.is_half_bmm, b_g, grad_local_g.transpose(1, 2))
        del grad_local_bmm, grad_local_g, start_bmm, start_src, start_g

        grad_cb = torch.empty(cb.shape, dtype=layout.bmm_dtype, device=x.device)
        sums = (layout.batch, layout.heads, layout.n_chunks, layout.row_blocks, layout.chunk)
        grad_x = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        grad_dt = torch.empty_like(dt)
        state_term = torch.empty_like(dt)
        start_term = torch.empty_like(dt)

        if use_fused:
            row_sum = torch.empty(sums, dtype=torch.float64, device=x.device)
            col_sum = torch.empty(sums, dtype=torch.float64, device=x.device)
            zero_upper = not fast_host
            fcb_ce = layout.fused_bwd_cb_ce[x_align8][zero_upper]
            cb_warps = layout.fused_bwd_cb_warps
            _launch_triton(
                _fused_diag_bwd_cb_kernel, layout.grid_fused_bwd_cb, stream,
                ("fdbc", dev, x.dtype, grad_out.dtype, layout.bmm_dtype, x_s12, fcb_ce, cb_warps) if ok else None,
                fcb_ce,
                x, grad_out, cb, dt, acs_diag, first, grad_cb, row_sum, col_sum,
                layout.seqlen, layout.n_chunks, x.stride(0), x.stride(1), x.stride(2), grad_out.stride(0),
                num_warps=cb_warps,
            )  # fmt: skip
            grad_d = torch.empty(
                (layout.total_head_chunks, layout.fused_d_blocks), dtype=torch.float32, device=x.device
            )
            fdu_ce = layout.fused_bwd_du_ce[x_align8]
            _launch_triton(
                _fused_diag_bwd_du_epilogue_kernel, layout.grid_fused_bwd_du, stream,
                ("fdbd", dev, x.dtype, grad_out.dtype, x_s12, fdu_ce) if ok else None, fdu_ce,
                x, grad_out, cb, acs_diag, first, du_state_raw, y_off_raw, dt, local_exp, start_scale, d32,
                grad_x, grad_dt, state_term, start_term, grad_d,
                layout.seqlen, layout.n_chunks, x.stride(0), x.stride(1), x.stride(2), grad_out.stride(0),
            )  # fmt: skip
            del du_state_raw, y_off_raw, local_exp, start_scale
            bda_ce = layout.bwd_dt_a_ce_fused
        else:
            x_pad = _pack_x(
                layout, x, None, group_major=False, stream=stream,
                key=("px", dev, x.dtype, layout.bmm_dtype, x_s12, layout.pack_ce_f) if ok else None,
            )  # fmt: skip
            g_pad = _pack_x(
                layout, grad_out, None, group_major=False, stream=stream,
                key=("px", dev, grad_out.dtype, layout.bmm_dtype, g_s12, layout.pack_ce_f) if ok else None,
            )  # fmt: skip
            du_diag = torch.empty(g_pad.shape, dtype=torch.float32, device=x.device)
            no_memset = env_flag("HALO_MAMBA_DIAG_NO_MEMSET", default=True)
            alloc_sums = torch.empty if no_memset else torch.zeros
            row_sum = alloc_sums(sums, dtype=torch.float64, device=x.device)
            col_sum = alloc_sums(sums, dtype=torch.float64, device=x.device)
            gx_buf = torch.empty(
                (layout.tile_chunks, layout.heads, layout.chunk, layout.chunk), dtype=torch.float32, device=x.device
            )
            m_bwd_buf = (
                gx_buf
                if not layout.is_half_bmm
                else torch.empty(
                    (layout.tile_chunks, layout.heads, layout.chunk, layout.chunk),
                    dtype=layout.bmm_dtype,
                    device=x.device,
                )
            )
            diag_bwd_ce = layout.diag_bwd_ce[no_memset]
            dbs_key = ("dbs", dev, layout.bmm_dtype, diag_bwd_ce) if ok else None
            for c0 in range(0, layout.total_chunks, layout.tile_chunks):
                tc = min(layout.tile_chunks, layout.total_chunks - c0)
                gx_tile, m_bwd_tile = gx_buf[:tc], m_bwd_buf[:tc]
                g_slice = g_pad[c0 : c0 + tc].view(tc * layout.heads, layout.chunk, layout.head_dim)
                x_slice = x_pad[c0 : c0 + tc].view(tc * layout.heads, layout.chunk, layout.head_dim)
                _bmm_out(g_slice, x_slice.transpose(1, 2), gx_tile.view(tc * layout.heads, layout.chunk, layout.chunk), is_half=layout.is_half_bmm)  # fmt: skip
                _launch_triton(
                    _diag_bwd_scores_kernel, (tc * layout.groups, layout.row_blocks, layout.row_blocks), stream, dbs_key,
                    diag_bwd_ce, gx_tile, m_bwd_tile, cb, dt, acs_diag, first, grad_cb, row_sum, col_sum, layout.n_chunks, tc, c0,
                )  # fmt: skip
                _bmm_out(
                    m_bwd_tile.view(tc * layout.heads, layout.chunk, layout.chunk).transpose(1, 2), g_slice,
                    du_diag[c0 : c0 + tc].view(tc * layout.heads, layout.chunk, layout.head_dim), is_half=layout.is_half_bmm,
                )  # fmt: skip
            del gx_buf, m_bwd_buf, x_pad, g_pad
            grad_d = torch.empty((layout.total_head_chunks, layout.row_blocks), dtype=torch.float32, device=x.device)
            _launch_triton(
                _chunk_scan_bwd_epilogue_kernel, layout.grid_head_rows, stream,
                ("csbe", dev, x.dtype, grad_out.dtype, x_s12, layout.fwd_ce) if ok else None, layout.fwd_ce,
                x, grad_out, du_diag, du_state_raw, y_off_raw, dt, local_exp, start_scale, d32, grad_x, grad_dt,
                state_term, start_term, grad_d, layout.seqlen, layout.n_chunks, x.stride(0), x.stride(1), x.stride(2),
            )  # fmt: skip
            del du_diag, du_state_raw, y_off_raw, local_exp, start_scale
            bda_ce = layout.bwd_dt_a_ce

        grad_cb_g = grad_cb.view(n_group_chunks, layout.chunk, layout.chunk)
        _bmm(layout.is_half_bmm, grad_cb_g, b_g, out=grad_c_g)
        _bmm(layout.is_half_bmm, grad_cb_g.transpose(1, 2), c_g, out=grad_b_g)
        ug_key = ("ug", dev, b_dtype, layout.group_ce) if ok else None
        grad_c = layout.unchunk_group(grad_c_g, b_dtype, stream, ug_key)
        grad_b = layout.unchunk_group(grad_b_g, b_dtype, stream, ug_key)

        grad_initial = None if initial_dtype is None else grad_initial.to(initial_dtype)
        if fast_host:
            grad_dt_out = torch.empty((layout.batch, layout.seqlen, layout.heads), dtype=dt_dtype, device=x.device)
            grad_ad_part = torch.empty(
                (2, layout.batch, layout.heads, layout.n_chunks), dtype=torch.float32, device=x.device
            )
            _launch_triton(
                _scan_bwd_dt_a_kernel, layout.grid_prep, stream,
                ("bda", dev, dt_dtype, bda_ce) if ok else None, bda_ce,
                row_sum, col_sum, start_term, state_term, grad_last_or_parts, dt, grad_dt, a32, grad_d,
                grad_dt_out, grad_ad_part, layout.seqlen, layout.n_chunks,
            )  # fmt: skip
            grad_ad = grad_ad_part.sum((1, 3))
            grad_a = grad_ad[0] if a_dtype == torch.float32 else grad_ad[0].to(a_dtype)
            grad_d_out = grad_ad[1] if d_dtype == torch.float32 else grad_ad[1].to(d_dtype)
            return grad_x, grad_dt_out, grad_a, None, None, grad_b, grad_c, grad_d_out, grad_initial, None, None, None

        state_term[..., -1] = 0.0
        grad_acs = row_sum.double().sum(3) - col_sum.double().sum(3) + start_term.double() - state_term.double()
        grad_acs[..., -1] += state_term.double().sum(-1) + grad_last_or_parts.double()
        grad_d = grad_d.view(layout.batch, layout.n_chunks, layout.heads, -1).sum((0, 1, 3)).to(d_dtype)
        return grad_x, grad_dt, None, None, grad_acs, grad_b, grad_c, grad_d, grad_initial, None, None, None


def _chunk_document_starts(
    starts: torch.Tensor | None, batch: int, chunks: int, chunk_size: int, device, *, use_cache: bool = True
) -> torch.Tensor:
    """int32 ``[batch, chunks, chunk_size]``: where each position's document opens, as an offset into the position's
    chunk, or -1 where it opened in an earlier chunk. Without markers a row is one document that continues the start
    state, so every entry is -1. Built on the device: no host read."""
    global _doc_starts_memo
    cache_ok = use_cache and not torch.is_inference_mode_enabled()
    if starts is None:
        if not cache_ok:
            return torch.full((batch, chunks, chunk_size), -1, dtype=torch.int32, device=device)
        key = (device, batch, chunks, chunk_size)
        if (cached := _none_doc_starts_cache.get(key)) is not None:
            return cached
        first = torch.full((batch, chunks, chunk_size), -1, dtype=torch.int32, device=device)
        if len(_none_doc_starts_cache) >= 8:
            _none_doc_starts_cache.clear()
        _none_doc_starts_cache[key] = first
        return first
    key = None
    if cache_ok and not starts.is_inference():
        key = (
            starts.device, starts.untyped_storage().data_ptr(), starts.storage_offset(),
            tuple(starts.shape), starts.stride(), starts._version, chunks, chunk_size,
        )  # fmt: skip
        if _doc_starts_memo is not None and _doc_starts_memo[1] == key:
            return _doc_starts_memo[2]
    pad = chunks * chunk_size - starts.shape[1]
    padded = starts if pad == 0 else torch.cat([starts, starts[:, -1:].expand(-1, pad)], dim=1)
    chunk_starts = torch.arange(0, chunks * chunk_size, chunk_size, device=device)[:, None]
    first = (padded.reshape(batch, chunks, chunk_size) - chunk_starts).clamp_min(-1).to(torch.int32)
    if key is not None:
        _doc_starts_memo = (starts, key, first)
    return first


# Eager under torch.compile, as the kernels are already fused.
@torch.compiler.disable
def mamba2_chunk_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    chunk_size: int,
    initial_states: torch.Tensor | None = None,
    document_starts: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 output ``[batch, seqlen, heads, head_dim]`` and the state past the last chunk of the scan over ``x``
    ``[batch, seqlen, heads, head_dim]`` with time steps ``dt`` ``[batch, seqlen, heads]`` already biased, activated and
    clamped, decay rates ``A`` and skip weights ``D`` ``[heads]``, and ``B``, ``C`` ``[batch, seqlen, groups,
    state]``, chunks counted from the first position and the state starting from ``initial_states`` or zero. With
    ``document_starts`` holding the position of each token's document start, each document starts from zero; the final
    state is then the last document's. Differentiable in every float tensor; reads strided views in place where the last
    dimension is dense. Raises ``ValueError`` on ``document_starts`` with ``initial_states``, which no document would
    take."""
    if document_starts is not None and initial_states is not None:
        raise ValueError(
            "mamba2_chunk_scan takes document starts or initial_states: a packed row's documents start from zero."
        )
    x, B, C = (tensor if tensor.stride(-1) == 1 else tensor.contiguous() for tensor in (x, B, C))
    batch, length, heads, _ = x.shape
    chunks = triton.cdiv(length, chunk_size)
    fast_host = mamba_fast_host_enabled()
    first = _chunk_document_starts(document_starts, batch, chunks, chunk_size, x.device, use_cache=fast_host)
    if fast_host:
        return _ChunkScan.apply(x, dt, A, None, None, B, C, D, initial_states, first, chunk_size, True)
    dt = F.pad(dt.float(), (0, 0, 0, chunks * chunk_size - length)).view(batch, chunks, chunk_size, heads)
    dt = dt.permute(0, 3, 1, 2)
    a_dt = A.float()[:, None, None] * dt
    acs = torch.cumsum(a_dt.detach(), dim=-1)
    # fp64 cumsum for intra-chunk acs_i - acs_j and its reverse-cumsum gradient avoids fp32 cancellation.
    acs_diag = torch.cumsum(a_dt.double(), dim=-1)
    return _ChunkScan.apply(
        x, dt.contiguous(), None, acs.contiguous(), acs_diag.contiguous(), B, C, D, initial_states, first, chunk_size, False
    )  # fmt: skip


def warm_chunk_scan_kernels(
    heads: int, head_dim: int, groups: int, state: int, chunk_size: int, dtype: torch.dtype, device: torch.device
) -> None:
    """Compile every kernel of the scan, forward and backward, on views into one convolved row as the mixer splits it
    and on contiguous copies, with and without a start state. One call covers every length and every packing, as the
    document starts are a tensor of their own. Rank-local."""
    inner, length = heads * head_dim, chunk_size + 1
    convolved = torch.zeros((1, length, inner + 2 * groups * state), dtype=dtype, device=device, requires_grad=True)
    x, b, c = convolved.split([inner, groups * state, groups * state], dim=-1)
    x, b, c = x.view(1, length, heads, head_dim), b.view(1, length, groups, state), c.view(1, length, groups, state)
    dt = torch.zeros((1, length, heads), device=device, requires_grad=True)
    a = torch.full((heads,), -1.0, device=device, requires_grad=True)
    d = torch.ones(heads, dtype=dtype, device=device, requires_grad=True)
    for inputs in ((x, b, c), (x.contiguous(), b.contiguous(), c.contiguous())):
        out, _ = mamba2_chunk_scan(inputs[0], dt, a, *inputs[1:], d, chunk_size)
        torch.autograd.grad(out.sum(), (convolved, dt, a, d))
    initial = torch.zeros((1, heads, head_dim, state), device=device, requires_grad=True)
    out, final = mamba2_chunk_scan(x, dt, a, b, c, d, chunk_size, initial)
    torch.autograd.grad(out.sum() + final.sum(), (convolved, initial))
