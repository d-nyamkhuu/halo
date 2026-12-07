"""Mamba-2's chunked scan (SSD) on CUDA, forward and backward: batched tensor-core contractions (fp32-accumulated for
half inputs, exact fp32 for fp32 inputs) paired with fused Triton pack, decay, scaling and state-passing kernels,
keeping ``[chunk, chunk]`` planes bounded to a small chunk tile and never saved for backward. A group's heads share B
and C; state passing is linear in the chunk count; packed documents stay isolated on the device through ``first``."""

from __future__ import annotations

from functools import cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag, env_non_negative_int
from halo.kernels.fp32_matmul import bmm_fp32, gemm_dtype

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


def _pass_states_forward(
    local: torch.Tensor,
    log_decay: torch.Tensor,
    initial: torch.Tensor | None,
    *,
    start_bmm: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, chunks, heads = local.shape[:3]
    dim = local[0, 0, 0].numel()
    start = torch.empty_like(local)
    write_bmm = start_bmm is not None
    final = torch.empty((batch, heads, *local.shape[3:]), dtype=local.dtype, device=local.device)
    if initial is not None:
        initial = initial.to(local.dtype).contiguous()
    _state_passing_fwd_kernel[(triton.cdiv(dim, _STATE_BLOCK), batch, heads)](
        local, log_decay, local if initial is None else initial, start, start if start_bmm is None else start_bmm,
        final, chunks, heads, dim, HAS_INITIAL=initial is not None, WRITE_BMM=write_bmm, BLOCK=_STATE_BLOCK,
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The gradients of the local states, the log decays, and the start state."""
    batch, chunks, heads = start.shape[:3]
    dim = start[0, 0, 0].numel()
    blocks = triton.cdiv(dim, _STATE_BLOCK)
    grad_local = torch.empty(
        start.shape, dtype=start.dtype if grad_local_dtype is None else grad_local_dtype, device=start.device
    )
    write_start_bmm = start_bmm is not None
    grad_log_decay = torch.empty((batch, heads, chunks, blocks), dtype=start.dtype, device=start.device)
    grad_initial = torch.empty((batch, heads, *start.shape[3:]), dtype=start.dtype, device=start.device)
    _state_passing_bwd_kernel[(blocks, batch, heads)](
        start, log_decay,
        start if grad_start is None else grad_start.contiguous(),
        start if grad_final is None else grad_final.contiguous(),
        grad_local, start if start_bmm is None else start_bmm, grad_log_decay, grad_initial, chunks, heads, dim,
        HAS_GRAD_START=grad_start is not None, HAS_GRAD_FINAL=grad_final is not None,
        WRITE_START_BMM=write_start_bmm, BLOCK=_STATE_BLOCK,
    )  # fmt: skip
    return grad_local, grad_log_decay.sum(-1), grad_initial


class _Layout:
    """The launch geometry one scan shares across its kernels."""

    def __init__(self, x: torch.Tensor, b: torch.Tensor, c: torch.Tensor, chunk_size: int):
        self.batch, self.seqlen, self.heads, self.head_dim = x.shape
        self.groups, self.state = b.shape[2:]
        self.group_heads = self.heads // self.groups
        self.chunk = chunk_size
        self.n_chunks = triton.cdiv(self.seqlen, chunk_size)
        self.total_chunks = self.batch * self.n_chunks
        self.row_block = min(_ROW_BLOCK, max(16, triton.next_power_of_2(chunk_size)))
        self.row_blocks = triton.cdiv(chunk_size, self.row_block)
        self.block_p = max(16, triton.next_power_of_2(self.head_dim))
        self.block_n = max(16, triton.next_power_of_2(self.state))
        self.bmm_dtype = gemm_dtype(x) if x.dtype == b.dtype == c.dtype else torch.float32
        chunk_score_bytes = self.heads * chunk_size * chunk_size * 4
        tile_bytes = diag_tile_bytes(x)
        self.diag_tile_bytes = tile_bytes
        self.tile_chunks = max(1, min(self.total_chunks, tile_bytes // max(1, chunk_score_bytes)))
        self.diag_constexprs = {
            "HEADS": self.heads,
            "CHUNK": chunk_size,
            "GROUP_HEADS": self.group_heads,
            "BLOCK_R": self.row_block,
        }
        self.pack_constexprs = {
            **self.diag_constexprs,
            "HEAD_DIM": self.head_dim,
            "BLOCK_P": self.block_p,
            "EXACT_P": self.head_dim == self.block_p,
        }
        self.group_constexprs = {
            "GROUPS": self.groups,
            "STATE": self.state,
            "CHUNK": chunk_size,
            "BLOCK_R": self.row_block,
            "BLOCK_N": self.block_n,
            "EXACT_N": self.state == self.block_n,
        }

    def x_strides(self, x: torch.Tensor) -> tuple[int, ...]:
        return (self.seqlen, self.n_chunks, x.stride(0), x.stride(1), x.stride(2))

    def group_chunks(self, tensor: torch.Tensor) -> torch.Tensor:
        """``[batch, seqlen, groups, state]`` as contiguous ``[batch * chunks * groups, chunk, state]``."""
        out = torch.empty(
            (self.total_chunks * self.groups, self.chunk, self.state), dtype=self.bmm_dtype, device=tensor.device
        )
        _pack_group_kernel[(self.total_chunks * self.groups, self.row_blocks)](
            tensor,
            out,
            self.seqlen,
            self.n_chunks,
            tensor.stride(0),
            tensor.stride(1),
            tensor.stride(2),
            **self.group_constexprs,
        )
        return out

    def unchunk_group(self, tensor: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """``[batch * chunks * groups, chunk, state]`` back to contiguous ``[batch, seqlen, groups, state]``."""
        out = torch.empty((self.batch, self.seqlen, self.groups, self.state), dtype=out_dtype, device=tensor.device)
        _unpack_group_kernel[(self.total_chunks * self.groups, self.row_blocks)](
            tensor, out, self.seqlen, self.n_chunks, **self.group_constexprs
        )
        return out


def _bmm_out(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    if gemm_dtype(a) != torch.float32:
        torch.bmm(a, b, out_dtype=torch.float32, out=out)
    else:
        torch.bmm(a, b, out=out)


def _masked_exp(keep: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    """``exp(exponent)`` where ``keep`` holds, else exactly 0."""
    return torch.exp(torch.where(keep, exponent, float("-inf")))


def _pack_x(layout: _Layout, x: torch.Tensor, scale: torch.Tensor | None, *, group_major: bool) -> torch.Tensor:
    shape = (
        (layout.total_chunks * layout.groups, layout.chunk, layout.group_heads * layout.head_dim)
        if group_major
        else (layout.total_chunks, layout.heads, layout.chunk, layout.head_dim)
    )
    out = torch.empty(shape, dtype=layout.bmm_dtype, device=x.device)
    _pack_x_kernel[(layout.total_chunks * layout.heads, layout.row_blocks)](
        x, out if scale is None else scale, out, *layout.x_strides(x),
        HAS_SCALE=scale is not None, GROUP_MAJOR=group_major, **layout.pack_constexprs,
    )  # fmt: skip
    return out


def _chunk_outer(layout: _Layout, x: torch.Tensor, y_g: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    x_g = _pack_x(layout, x, scale, group_major=True)
    return bmm_fp32(x_g.transpose(1, 2), y_g).view(
        layout.batch, layout.n_chunks, layout.heads, layout.head_dim, layout.state
    )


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
    def forward(ctx, x, dt, acs, acs_diag, b, c, d, initial, first, chunk_size):
        layout = _Layout(x, b, c, chunk_size)
        d32 = d.float().contiguous()
        b_g = layout.group_chunks(b)
        c_g = layout.group_chunks(c)
        cb = bmm_fp32(c_g, b_g.transpose(1, 2)).view(
            layout.batch, layout.n_chunks, layout.groups, layout.chunk, layout.chunk
        )
        _, local_scale, start_scale, log_decay = _state_scales(dt, acs, first)
        local = _chunk_outer(layout, x, b_g, local_scale)
        del b_g, local_scale
        cast_bmm = layout.bmm_dtype != local.dtype
        start_bmm = torch.empty(local.shape, dtype=layout.bmm_dtype, device=local.device) if cast_bmm else None
        start, final = _pass_states_forward(local, log_decay, initial, start_bmm=start_bmm)
        del local, log_decay

        start_src = start if start_bmm is None else start_bmm
        start_g = start_src.view(
            layout.total_chunks * layout.groups, layout.group_heads * layout.head_dim, layout.state
        )
        y_off = bmm_fp32(c_g, start_g.transpose(1, 2))
        del c_g, start_bmm, start_src, start_g

        x_pad = _pack_x(layout, x, None, group_major=False)
        y_diag = torch.empty(x_pad.shape, dtype=torch.float32, device=x.device)
        m_buf = torch.empty(
            (layout.tile_chunks, layout.heads, layout.chunk, layout.chunk), dtype=layout.bmm_dtype, device=x.device
        )
        for c0 in range(0, layout.total_chunks, layout.tile_chunks):
            tc = min(layout.tile_chunks, layout.total_chunks - c0)
            m_tile = m_buf[:tc]
            _diag_weights_fwd_kernel[(tc * layout.heads, layout.row_blocks, layout.row_blocks)](
                cb, dt, acs_diag, first, m_tile, layout.n_chunks, tc, c0, **layout.diag_constexprs
            )
            _bmm_out(
                m_tile.view(tc * layout.heads, layout.chunk, layout.chunk),
                x_pad[c0 : c0 + tc].view(tc * layout.heads, layout.chunk, layout.head_dim),
                y_diag[c0 : c0 + tc].view(tc * layout.heads, layout.chunk, layout.head_dim),
            )
        del m_buf, x_pad

        out = torch.empty(
            (layout.batch, layout.seqlen, layout.heads, layout.head_dim), dtype=torch.float32, device=x.device
        )
        _chunk_scan_fwd_kernel[(layout.total_chunks * layout.heads, layout.row_blocks)](
            x, y_diag, y_off, start_scale, d32, out, *layout.x_strides(x), **layout.pack_constexprs
        )
        ctx.save_for_backward(x, b, c, dt, acs, acs_diag, first, d32, cb, start)
        ctx.layout = layout
        ctx.input_dtypes = (b.dtype, d.dtype, None if initial is None else initial.dtype)
        ctx.set_materialize_grads(False)
        return out, final

    @staticmethod
    def backward(ctx, grad_out, grad_final):
        x, b, c, dt, acs, acs_diag, first, d32, cb, start = ctx.saved_tensors
        layout = ctx.layout
        b_dtype, d_dtype, initial_dtype = ctx.input_dtypes
        grad_out = torch.zeros(x.shape, dtype=x.dtype, device=x.device) if grad_out is None else grad_out
        grad_out = grad_out.contiguous()

        b_g = layout.group_chunks(b)
        c_g = layout.group_chunks(c)
        local_exp, local_scale, start_scale, log_decay = _state_scales(dt, acs, first)
        g_scaled = _pack_x(layout, grad_out, start_scale, group_major=True)
        grad_start = bmm_fp32(g_scaled.transpose(1, 2), c_g).view(
            layout.batch, layout.n_chunks, layout.heads, layout.head_dim, layout.state
        )
        cast_bmm = layout.bmm_dtype != start.dtype
        start_bmm = torch.empty(start.shape, dtype=layout.bmm_dtype, device=start.device) if cast_bmm else None
        grad_local_bmm, grad_last, grad_initial = _pass_states_backward(
            start, log_decay, grad_start, grad_final, grad_local_dtype=layout.bmm_dtype, start_bmm=start_bmm
        )
        del grad_start, log_decay

        n_group_chunks = layout.total_chunks * layout.groups
        group_width = layout.group_heads * layout.head_dim
        start_src = start if start_bmm is None else start_bmm
        start_g = start_src.view(n_group_chunks, group_width, layout.state)
        grad_local_g = grad_local_bmm.view(n_group_chunks, group_width, layout.state)

        grad_c_g = bmm_fp32(g_scaled, start_g)
        del g_scaled
        x_scaled = _pack_x(layout, x, local_scale, group_major=True)
        grad_b_g = bmm_fp32(x_scaled, grad_local_g)
        del x_scaled, local_scale

        y_off_raw = bmm_fp32(c_g, start_g.transpose(1, 2))
        du_state_raw = bmm_fp32(b_g, grad_local_g.transpose(1, 2))
        del grad_local_bmm, grad_local_g, start_bmm, start_src, start_g

        x_pad = _pack_x(layout, x, None, group_major=False)
        g_pad = _pack_x(layout, grad_out, None, group_major=False)
        du_diag = torch.empty(g_pad.shape, dtype=torch.float32, device=x.device)
        grad_cb = torch.empty(cb.shape, dtype=layout.bmm_dtype, device=x.device)
        sums = (layout.batch, layout.heads, layout.n_chunks, layout.row_blocks, layout.chunk)
        no_memset = env_flag("HALO_MAMBA_DIAG_NO_MEMSET", default=True)
        alloc_sums = torch.empty if no_memset else torch.zeros
        row_sum = alloc_sums(sums, dtype=torch.float64, device=x.device)
        col_sum = alloc_sums(sums, dtype=torch.float64, device=x.device)
        gx_buf = torch.empty(
            (layout.tile_chunks, layout.heads, layout.chunk, layout.chunk), dtype=torch.float32, device=x.device
        )
        m_bwd_buf = (
            gx_buf
            if layout.bmm_dtype == torch.float32
            else torch.empty(
                (layout.tile_chunks, layout.heads, layout.chunk, layout.chunk), dtype=layout.bmm_dtype, device=x.device
            )
        )
        for c0 in range(0, layout.total_chunks, layout.tile_chunks):
            tc = min(layout.tile_chunks, layout.total_chunks - c0)
            gx_tile = gx_buf[:tc]
            m_bwd_tile = m_bwd_buf[:tc]
            g_slice = g_pad[c0 : c0 + tc].view(tc * layout.heads, layout.chunk, layout.head_dim)
            x_slice = x_pad[c0 : c0 + tc].view(tc * layout.heads, layout.chunk, layout.head_dim)
            _bmm_out(g_slice, x_slice.transpose(1, 2), gx_tile.view(tc * layout.heads, layout.chunk, layout.chunk))
            _diag_bwd_scores_kernel[(tc * layout.groups, layout.row_blocks, layout.row_blocks)](
                gx_tile, m_bwd_tile, cb, dt, acs_diag, first, grad_cb, row_sum, col_sum, layout.n_chunks, tc, c0,
                NO_MEMSET=no_memset, **layout.diag_constexprs,
            )  # fmt: skip
            _bmm_out(
                m_bwd_tile.view(tc * layout.heads, layout.chunk, layout.chunk).transpose(1, 2),
                g_slice,
                du_diag[c0 : c0 + tc].view(tc * layout.heads, layout.chunk, layout.head_dim),
            )
        del gx_buf, m_bwd_buf, x_pad, g_pad

        rows = (layout.total_chunks * layout.heads, layout.row_blocks)
        grad_x = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        grad_dt = torch.empty_like(dt)
        state_term = torch.empty_like(dt)
        start_term = torch.empty_like(dt)
        grad_d = torch.empty(rows, dtype=torch.float32, device=x.device)
        _chunk_scan_bwd_epilogue_kernel[rows](
            x, grad_out, du_diag, du_state_raw, y_off_raw, dt, local_exp, start_scale, d32, grad_x, grad_dt,
            state_term, start_term, grad_d, *layout.x_strides(x), **layout.pack_constexprs,
        )  # fmt: skip
        del du_diag, du_state_raw, y_off_raw, local_exp, start_scale

        grad_cb_g = grad_cb.view(n_group_chunks, layout.chunk, layout.chunk)
        bmm_fp32(grad_cb_g, b_g, out=grad_c_g)
        bmm_fp32(grad_cb_g.transpose(1, 2), c_g, out=grad_b_g)
        grad_c = layout.unchunk_group(grad_c_g, b_dtype)
        grad_b = layout.unchunk_group(grad_b_g, b_dtype)

        state_term[..., -1] = 0.0
        grad_acs = row_sum.double().sum(3) - col_sum.double().sum(3) + start_term.double() - state_term.double()
        grad_acs[..., -1] += state_term.double().sum(-1) + grad_last.double()
        grad_d = grad_d.view(layout.batch, layout.n_chunks, layout.heads, -1).sum((0, 1, 3)).to(d_dtype)
        grad_initial = None if initial_dtype is None else grad_initial.to(initial_dtype)
        return grad_x, grad_dt, None, grad_acs, grad_b, grad_c, grad_d, grad_initial, None, None


def _chunk_document_starts(
    starts: torch.Tensor | None, batch: int, chunks: int, chunk_size: int, device
) -> torch.Tensor:
    """int32 ``[batch, chunks, chunk_size]``: where each position's document opens, as an offset into the position's
    chunk, or -1 where it opened in an earlier chunk. Without markers a row is one document that continues the start
    state, so every entry is -1. Built on the device: no host read."""
    if starts is None:
        return torch.full((batch, chunks, chunk_size), -1, dtype=torch.int32, device=device)
    length = starts.shape[1]
    starts = torch.cat([starts, starts[:, -1:].expand(-1, chunks * chunk_size - length)], dim=1)
    chunk_starts = torch.arange(0, chunks * chunk_size, chunk_size, device=device)[:, None]
    return (starts.view(batch, chunks, chunk_size) - chunk_starts).clamp_min(-1).to(torch.int32)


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
    first = _chunk_document_starts(document_starts, batch, chunks, chunk_size, x.device)
    dt = F.pad(dt.float(), (0, 0, 0, chunks * chunk_size - length)).view(batch, chunks, chunk_size, heads)
    dt = dt.permute(0, 3, 1, 2)
    a_dt = A.float()[:, None, None] * dt
    acs = torch.cumsum(a_dt.detach(), dim=-1)
    # fp64 cumsum for intra-chunk acs_i - acs_j and its reverse-cumsum gradient avoids fp32 cancellation.
    acs_diag = torch.cumsum(a_dt.double(), dim=-1)
    return _ChunkScan.apply(
        x, dt.contiguous(), acs.contiguous(), acs_diag.contiguous(), B, C, D, initial_states, first, chunk_size
    )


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
