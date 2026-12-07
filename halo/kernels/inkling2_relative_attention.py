"""Triton FlashAttention for Inkling 2's relative-position logits and query-conditioned sinks: fuses the virtual sink
column into online softmax, transposes outputs to ``[B, L, H, D]``, skips out-of-window / cross-document tiles via
per-query ``first`` bounds, and computes ``d_position_bias`` in the ``dQ`` pass with direct stores and zero atomics."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd import Function

from halo.env import env_flag
from halo.hardware import device_capability, device_smem_optin_bytes, device_total_memory

_LOG2E = tl.constexpr(1.4426950408889634)
_SUPPORTED_HEAD_DIMS = (16, 32, 64, 128)


def _resolve_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def inkling2_triton_attn_enabled() -> bool:
    """Whether Inkling 2's fused Triton relative-bias FlashAttention kernel is enabled."""
    return env_flag("HALO_INKLING2_TRITON_ATTN", default=True)


@triton.jit(do_not_specialize=["L", "extent", "sb_b", "sb_m", "sb_h", "sf_b", "ss_b", "ss_h", "ss_m"])
def _rel_attn_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bias_ptr,
    sink_ptr,
    first_ptr,
    valid_ptr,
    out_ptr,
    lse_ptr,
    scaling,
    L,
    extent,
    sb_b,
    sb_m,
    sb_h,
    sf_b,
    ss_b,
    ss_h,
    ss_m,
    H: tl.constexpr,
    KV_H: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    REVERSE_CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    q_tile = (tl.num_programs(0) - 1 - tl.program_id(0)) if REVERSE_CAUSAL else tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    kv_h = h // GQA_GROUPS
    bkv = b * KV_H + kv_h

    q_start = q_tile * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < L

    q_base = q_ptr + bh.to(tl.int64) * L * HEAD_DIM
    k_base = k_ptr + bkv.to(tl.int64) * L * HEAD_DIM
    v_base = v_ptr + bkv.to(tl.int64) * L * HEAD_DIM
    bias_base = bias_ptr + b.to(tl.int64) * sb_b + h.to(tl.int64) * sb_h
    bias_row_ptr = bias_base + offs_m.to(tl.int64) * sb_m

    q = tl.load(q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=m_mask[:, None], other=0.0)
    first_q = tl.load(first_ptr + b.to(tl.int64) * sf_b + offs_m, mask=m_mask, other=L)
    sink = tl.load(
        sink_ptr + b.to(tl.int64) * ss_b + h.to(tl.int64) * ss_h + offs_m.to(tl.int64) * ss_m,
        mask=m_mask,
        other=0.0,
    ).to(tl.float32)

    qk_scale_log2 = scaling * _LOG2E
    # Initialize online softmax with the virtual sink column (logit=sink, value=0): exact and NaN-free on padded rows.
    m_i = sink * _LOG2E
    l_i = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    kv_lo = tl.maximum((tl.min(first_q, axis=0) // BLOCK_N) * BLOCK_N, 0)
    kv_hi = tl.minimum(q_start + BLOCK_M, L)
    # Tiles strictly before the relative-bias reach need neither bias loads nor causal masking.
    nobias_raw = (tl.maximum(q_start - extent + 1, 0) // BLOCK_N) * BLOCK_N
    nobias_hi = tl.minimum(tl.maximum(nobias_raw, kv_lo), kv_hi)
    offs_n_rel = tl.arange(0, BLOCK_N)

    for kv0 in range(kv_lo, nobias_hi, BLOCK_N):
        offs_n = kv0 + offs_n_rel
        n_mask = offs_n < L
        kv_offs = offs_n[:, None] * HEAD_DIM + offs_d[None, :]
        k = tl.load(k_base + kv_offs, mask=n_mask[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale_log2

        valid_pair = (offs_n[None, :] >= first_q[:, None]) & m_mask[:, None] & n_mask[None, :]
        if HAS_PADDING:
            valid_k = tl.load(valid_ptr + b.to(tl.int64) * sf_b + offs_n, mask=n_mask, other=0)
            valid_pair = valid_pair & (valid_k[None, :] > 0)

        qk = tl.where(valid_pair, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.math.exp2(qk - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(v_base + kv_offs, mask=n_mask[:, None], other=0.0)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision="ieee")
        m_i = m_ij

    for kv0 in range(nobias_hi, kv_hi, BLOCK_N):
        offs_n = kv0 + offs_n_rel
        n_mask = offs_n < L
        kv_offs = offs_n[:, None] * HEAD_DIM + offs_d[None, :]
        k = tl.load(k_base + kv_offs, mask=n_mask[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale_log2

        dist = offs_m[:, None] - offs_n[None, :]
        in_rel = (dist >= 0) & (dist < extent) & m_mask[:, None] & n_mask[None, :]
        dist_safe = tl.where(in_rel, dist, 0)
        b_val = tl.load(bias_row_ptr[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
        qk = qk + b_val * _LOG2E

        valid_pair = (
            (offs_n[None, :] <= offs_m[:, None])
            & (offs_n[None, :] >= first_q[:, None])
            & m_mask[:, None]
            & n_mask[None, :]
        )
        if HAS_PADDING:
            valid_k = tl.load(valid_ptr + b.to(tl.int64) * sf_b + offs_n, mask=n_mask, other=0)
            valid_pair = valid_pair & (valid_k[None, :] > 0)

        qk = tl.where(valid_pair, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.math.exp2(qk - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(v_base + kv_offs, mask=n_mask[:, None], other=0.0)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc=acc, input_precision="ieee")
        m_i = m_ij

    lse_log2 = m_i + tl.math.log2(l_i)
    tl.store(lse_ptr + bh.to(tl.int64) * L + offs_m, lse_log2, mask=m_mask)
    out = acc / l_i[:, None]
    out_base = out_ptr + b.to(tl.int64) * L * H * HEAD_DIM + h.to(tl.int64) * HEAD_DIM
    tl.store(
        out_base + offs_m[:, None].to(tl.int64) * (H * HEAD_DIM) + offs_d[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None],
    )


@triton.jit(do_not_specialize=["L", "ss_b", "ss_h", "ss_m"])
def _rel_attn_bwd_prep_kernel(
    out_ptr,
    do_ptr,
    lse_ptr,
    sink_ptr,
    delta_ptr,
    dsink_ptr,
    L,
    ss_b,
    ss_h,
    ss_m,
    H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    q_tile = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    offs_m = q_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < L

    out_base = out_ptr + b.to(tl.int64) * L * H * HEAD_DIM + h.to(tl.int64) * HEAD_DIM
    do_base = do_ptr + b.to(tl.int64) * L * H * HEAD_DIM + h.to(tl.int64) * HEAD_DIM
    row_offs = offs_m[:, None].to(tl.int64) * (H * HEAD_DIM) + offs_d[None, :]
    o = tl.load(out_base + row_offs, mask=m_mask[:, None], other=0.0).to(tl.float32)
    do = tl.load(do_base + row_offs, mask=m_mask[:, None], other=0.0).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(delta_ptr + bh.to(tl.int64) * L + offs_m, delta, mask=m_mask)

    lse = tl.load(lse_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0)
    sink = tl.load(
        sink_ptr + b.to(tl.int64) * ss_b + h.to(tl.int64) * ss_h + offs_m.to(tl.int64) * ss_m,
        mask=m_mask,
        other=0.0,
    ).to(tl.float32)
    p_sink = tl.math.exp2(sink * _LOG2E - lse)
    dsink = -p_sink * delta
    tl.store(
        dsink_ptr + (b.to(tl.int64) * L + offs_m.to(tl.int64)) * H + h.to(tl.int64),
        dsink.to(dsink_ptr.dtype.element_ty),
        mask=m_mask,
    )


@triton.jit(do_not_specialize=["L", "extent", "sb_b", "sb_m", "sb_h", "sf_b"])
def _rel_attn_bwd_dq_dbias_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bias_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    first_ptr,
    valid_ptr,
    dq_ptr,
    dbias_ptr,
    scaling,
    L,
    extent,
    sb_b,
    sb_m,
    sb_h,
    sf_b,
    H: tl.constexpr,
    KV_H: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    NEEDS_DBIAS: tl.constexpr,
    REVERSE_CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One CTA owns a ``[BLOCK_M]`` query slice of ``(b, h)`` exclusively, so ``d_position_bias`` writes directly
    without atomic adds."""
    q_tile = (tl.num_programs(0) - 1 - tl.program_id(0)) if REVERSE_CAUSAL else tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    kv_h = h // GQA_GROUPS
    bkv = b * KV_H + kv_h

    q_start = q_tile * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    m_mask = offs_m < L

    q_base = q_ptr + bh.to(tl.int64) * L * HEAD_DIM
    k_base = k_ptr + bkv.to(tl.int64) * L * HEAD_DIM
    v_base = v_ptr + bkv.to(tl.int64) * L * HEAD_DIM
    do_base = do_ptr + b.to(tl.int64) * L * H * HEAD_DIM + h.to(tl.int64) * HEAD_DIM
    bias_row_ptr = bias_ptr + b.to(tl.int64) * sb_b + h.to(tl.int64) * sb_h + offs_m.to(tl.int64) * sb_m
    dbias_row_ptr = dbias_ptr + b.to(tl.int64) * sb_b + h.to(tl.int64) * sb_h + offs_m.to(tl.int64) * sb_m

    q = tl.load(q_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :], mask=m_mask[:, None], other=0.0)
    do = tl.load(
        do_base + offs_m[:, None].to(tl.int64) * (H * HEAD_DIM) + offs_d[None, :], mask=m_mask[:, None], other=0.0
    )
    lse = tl.load(lse_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0)
    delta = tl.load(delta_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0)
    first_q = tl.load(first_ptr + b.to(tl.int64) * sf_b + offs_m, mask=m_mask, other=L)

    qk_scale_log2 = scaling * _LOG2E
    dq = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    kv_lo = tl.maximum((tl.min(first_q, axis=0) // BLOCK_N) * BLOCK_N, 0)
    kv_hi = tl.minimum(q_start + BLOCK_M, L)
    nobias_raw = (tl.maximum(q_start - extent + 1, 0) // BLOCK_N) * BLOCK_N
    nobias_hi = tl.minimum(tl.maximum(nobias_raw, kv_lo), kv_hi)
    offs_n_rel = tl.arange(0, BLOCK_N)

    for kv0 in range(kv_lo, nobias_hi, BLOCK_N):
        offs_n = kv0 + offs_n_rel
        n_mask = offs_n < L
        kv_offs = offs_n[:, None] * HEAD_DIM + offs_d[None, :]
        k = tl.load(k_base + kv_offs, mask=n_mask[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale_log2

        valid_pair = (offs_n[None, :] >= first_q[:, None]) & m_mask[:, None] & n_mask[None, :]
        if HAS_PADDING:
            valid_k = tl.load(valid_ptr + b.to(tl.int64) * sf_b + offs_n, mask=n_mask, other=0)
            valid_pair = valid_pair & (valid_k[None, :] > 0)

        p = tl.where(valid_pair, tl.math.exp2(qk - lse[:, None]), 0.0)
        v = tl.load(v_base + kv_offs, mask=n_mask[:, None], other=0.0)
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        ds = p * (dp - delta[:, None])
        dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision="ieee")

    for kv0 in range(nobias_hi, kv_hi, BLOCK_N):
        offs_n = kv0 + offs_n_rel
        n_mask = offs_n < L
        kv_offs = offs_n[:, None] * HEAD_DIM + offs_d[None, :]
        k = tl.load(k_base + kv_offs, mask=n_mask[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale_log2

        dist = offs_m[:, None] - offs_n[None, :]
        in_rel = (dist >= 0) & (dist < extent) & m_mask[:, None] & n_mask[None, :]
        dist_safe = tl.where(in_rel, dist, 0)
        b_val = tl.load(bias_row_ptr[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
        qk = qk + b_val * _LOG2E

        valid_pair = (
            (offs_n[None, :] <= offs_m[:, None])
            & (offs_n[None, :] >= first_q[:, None])
            & m_mask[:, None]
            & n_mask[None, :]
        )
        if HAS_PADDING:
            valid_k = tl.load(valid_ptr + b.to(tl.int64) * sf_b + offs_n, mask=n_mask, other=0)
            valid_pair = valid_pair & (valid_k[None, :] > 0)

        p = tl.where(valid_pair, tl.math.exp2(qk - lse[:, None]), 0.0)
        v = tl.load(v_base + kv_offs, mask=n_mask[:, None], other=0.0)
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        ds = p * (dp - delta[:, None])
        dq = tl.dot(ds.to(k.dtype), k, acc=dq, input_precision="ieee")

        if NEEDS_DBIAS:
            tl.store(
                dbias_row_ptr[:, None] + dist_safe,
                ds.to(dbias_ptr.dtype.element_ty),
                mask=in_rel,
            )

    if NEEDS_DBIAS:
        # Zero only unwritten distances d > offs_m - nobias_hi (non-empty only near seq/doc starts), avoiding zeros_like.
        min_written_d = tl.maximum(q_start - nobias_hi + 1, 0)
        if min_written_d < extent:
            max_d_per_row = offs_m - nobias_hi
            for d0 in range((min_written_d // BLOCK_N) * BLOCK_N, extent, BLOCK_N):
                offs_d_rel = d0 + offs_n_rel
                zero_mask = (
                    m_mask[:, None]
                    & (offs_d_rel[None, :] >= 0)
                    & (offs_d_rel[None, :] < extent)
                    & (offs_d_rel[None, :] > max_d_per_row[:, None])
                )
                tl.store(
                    dbias_row_ptr[:, None] + offs_d_rel[None, :],
                    tl.zeros((BLOCK_M, BLOCK_N), dtype=dbias_ptr.dtype.element_ty),
                    mask=zero_mask,
                )

    dq_base = dq_ptr + bh.to(tl.int64) * L * HEAD_DIM
    tl.store(
        dq_base + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
        (dq * scaling).to(dq_ptr.dtype.element_ty),
        mask=m_mask[:, None],
    )


@triton.jit(do_not_specialize=["L", "extent", "window", "sb_b", "sb_m", "sb_h", "sf_b"])
def _rel_attn_bwd_dkv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bias_ptr,
    do_ptr,
    lse_ptr,
    delta_ptr,
    first_ptr,
    valid_ptr,
    dk_ptr,
    dv_ptr,
    scaling,
    L,
    extent,
    window,
    sb_b,
    sb_m,
    sb_h,
    sf_b,
    H: tl.constexpr,
    KV_H: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    SPLIT_HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """When ``SPLIT_HEADS`` is False, one CTA owns ``(b, kv_h, kv_tile)`` and accumulates across all ``GQA_GROUPS``
    query heads, loading K/V once with zero atomics. When True, one CTA owns ``(b, h, kv_tile)`` and writes per-head
    ``dK/dV`` reduced afterwards."""
    kv_tile = tl.program_id(0)
    bh_idx = tl.program_id(1)
    if SPLIT_HEADS:
        b = bh_idx // H
        h_start = bh_idx % H
        kv_h = h_start // GQA_GROUPS
    else:
        b = bh_idx // KV_H
        kv_h = bh_idx % KV_H
        h_start = kv_h * GQA_GROUPS
    bkv = b * KV_H + kv_h

    kv0 = kv_tile * BLOCK_N
    offs_n = kv0 + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    n_mask = offs_n < L

    k_base = k_ptr + bkv.to(tl.int64) * L * HEAD_DIM
    v_base = v_ptr + bkv.to(tl.int64) * L * HEAD_DIM
    kv_offs = offs_n[:, None] * HEAD_DIM + offs_d[None, :]
    k = tl.load(k_base + kv_offs, mask=n_mask[:, None], other=0.0)
    v = tl.load(v_base + kv_offs, mask=n_mask[:, None], other=0.0)

    if HAS_PADDING:
        valid_k = tl.load(valid_ptr + b.to(tl.int64) * sf_b + offs_n, mask=n_mask, other=0)
    else:
        valid_k = tl.full((BLOCK_N,), 1, dtype=tl.int32)

    dk = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)

    q_lo = (kv0 // BLOCK_M) * BLOCK_M
    q_hi = tl.minimum(kv0 + BLOCK_N + window - 1, L) if window > 0 else L
    qk_scale_log2 = scaling * _LOG2E
    offs_m_rel = tl.arange(0, BLOCK_M)
    kv_max = kv0 + BLOCK_N - 1

    num_g = 1 if SPLIT_HEADS else GQA_GROUPS
    bias_hi_raw = ((kv_max + extent + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
    bias_hi = tl.minimum(tl.maximum(bias_hi_raw, q_lo), q_hi)

    for q0 in range(q_lo, bias_hi, BLOCK_M):
        offs_m = q0 + offs_m_rel
        m_mask = offs_m < L
        first_q = tl.load(first_ptr + b.to(tl.int64) * sf_b + offs_m, mask=m_mask, other=L)
        if tl.min(first_q, axis=0) <= kv_max:
            valid_pair = (
                (offs_n[None, :] <= offs_m[:, None])
                & (offs_n[None, :] >= first_q[:, None])
                & m_mask[:, None]
                & n_mask[None, :]
            )
            if HAS_PADDING:
                valid_pair = valid_pair & (valid_k[None, :] > 0)
            q_offs = offs_m[:, None] * HEAD_DIM + offs_d[None, :]
            do_offs = offs_m[:, None].to(tl.int64) * (H * HEAD_DIM) + offs_d[None, :]
            dist = offs_m[:, None] - offs_n[None, :]
            in_rel = (dist >= 0) & (dist < extent) & m_mask[:, None] & n_mask[None, :]
            dist_safe = tl.where(in_rel, dist, 0)

            for g in range(num_g):
                h = h_start + g
                bh = b * H + h
                q_base = q_ptr + bh.to(tl.int64) * L * HEAD_DIM
                do_base = do_ptr + b.to(tl.int64) * L * H * HEAD_DIM + h.to(tl.int64) * HEAD_DIM
                q = tl.load(q_base + q_offs, mask=m_mask[:, None], other=0.0)
                do = tl.load(do_base + do_offs, mask=m_mask[:, None], other=0.0)
                lse = tl.load(lse_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0)
                delta = tl.load(delta_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0)

                qk = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale_log2
                bias_row_ptr = bias_ptr + b.to(tl.int64) * sb_b + h.to(tl.int64) * sb_h + offs_m.to(tl.int64) * sb_m
                b_val = tl.load(bias_row_ptr[:, None] + dist_safe, mask=in_rel, other=0.0).to(tl.float32)
                qk = qk + b_val * _LOG2E

                p = tl.where(valid_pair, tl.math.exp2(qk - lse[:, None]), 0.0)
                dv = tl.dot(tl.trans(p.to(do.dtype)), do, acc=dv, input_precision="ieee")
                dp = tl.dot(do, tl.trans(v), input_precision="ieee")
                ds = p * (dp - delta[:, None])
                dk = tl.dot(tl.trans(ds.to(q.dtype)), q, acc=dk, input_precision="ieee")

    for q0 in range(bias_hi, q_hi, BLOCK_M):
        offs_m = q0 + offs_m_rel
        m_mask = offs_m < L
        first_q = tl.load(first_ptr + b.to(tl.int64) * sf_b + offs_m, mask=m_mask, other=L)
        if tl.min(first_q, axis=0) <= kv_max:
            valid_pair = (offs_n[None, :] >= first_q[:, None]) & m_mask[:, None] & n_mask[None, :]
            if HAS_PADDING:
                valid_pair = valid_pair & (valid_k[None, :] > 0)
            q_offs = offs_m[:, None] * HEAD_DIM + offs_d[None, :]
            do_offs = offs_m[:, None].to(tl.int64) * (H * HEAD_DIM) + offs_d[None, :]

            for g in range(num_g):
                h = h_start + g
                bh = b * H + h
                q_base = q_ptr + bh.to(tl.int64) * L * HEAD_DIM
                do_base = do_ptr + b.to(tl.int64) * L * H * HEAD_DIM + h.to(tl.int64) * HEAD_DIM
                q = tl.load(q_base + q_offs, mask=m_mask[:, None], other=0.0)
                do = tl.load(do_base + do_offs, mask=m_mask[:, None], other=0.0)
                lse = tl.load(lse_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0)
                delta = tl.load(delta_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0)

                qk = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale_log2
                p = tl.where(valid_pair, tl.math.exp2(qk - lse[:, None]), 0.0)
                dv = tl.dot(tl.trans(p.to(do.dtype)), do, acc=dv, input_precision="ieee")
                dp = tl.dot(do, tl.trans(v), input_precision="ieee")
                ds = p * (dp - delta[:, None])
                dk = tl.dot(tl.trans(ds.to(q.dtype)), q, acc=dk, input_precision="ieee")

    out_slot = bh_idx.to(tl.int64) * L * HEAD_DIM
    tl.store(
        dk_ptr + out_slot + kv_offs,
        (dk * scaling).to(dk_ptr.dtype.element_ty),
        mask=n_mask[:, None],
    )
    tl.store(
        dv_ptr + out_slot + kv_offs,
        dv.to(dv_ptr.dtype.element_ty),
        mask=n_mask[:, None],
    )


def supports_inkling2_relative_triton(query: torch.Tensor) -> bool:
    """Whether the custom Triton relative-bias FlashAttention kernel serves ``query``."""
    return (
        inkling2_triton_attn_enabled()
        and query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and query.shape[-1] in _SUPPORTED_HEAD_DIMS
    )


def _fwd_tiles(head_dim: int, dtype: torch.dtype, device_index: int) -> tuple[int, int, int, int]:
    if dtype == torch.float32:
        return (32, 32, 4, 2) if head_dim >= 128 else (64, 32, 4, 2)
    return (64, 32, 4, 2) if head_dim >= 128 else (64, 64, 4, 2)


def _bwd_tiles(head_dim: int, dtype: torch.dtype, device_index: int) -> tuple[int, int, int, int]:
    if dtype == torch.float32:
        return (32, 32, 4, 2) if head_dim >= 128 else (64, 32, 4, 2)
    if head_dim >= 128:
        cap = device_capability(device_index)
        if cap in ((12, 0), (12, 1)):
            return (64, 64, 8, 2)
        # Smaller KV tile at D>=128 avoids register spills under relative-position bias gathers; clamp to 2 stages on
        # GPUs with <128 KiB opt-in shared memory so 3-stage pipelines never exceed the per-block smem limit.
        stages = 3 if device_smem_optin_bytes(device_index) >= 128 * 1024 else 2
        return (64, 32, 4, stages)
    return (64, 64, 4, 2)


_SPLIT_DKV_MAX_BYTES = 1024 * 1024 * 1024
_FULL_BUDGET_MIN_TOTAL_BYTES = 75 * 1024**3


def _split_dkv_budget_bytes(device: torch.device | None) -> int:
    if _SPLIT_DKV_MAX_BYTES <= 0 or device is None or device.type != "cuda":
        return _SPLIT_DKV_MAX_BYTES
    total = device_total_memory(_resolve_device_index(device))
    # Full 1 GiB on >=75 GiB GPUs (H100 80 GB reports ~79.6 GiB, so a pure 1.25% rule would shrink it); 1.25% of
    # VRAM capped at 1 GiB below that, scaling down on 16-48 GiB cards.
    if total >= _FULL_BUDGET_MIN_TOTAL_BYTES:
        return _SPLIT_DKV_MAX_BYTES
    return min(_SPLIT_DKV_MAX_BYTES, int(total * 0.0125))


def _choose_split_dkv(
    B: int,
    H: int,
    KV_H: int,
    L: int,
    D: int,
    split_dkv_heads: bool | None,
    device: torch.device | None = None,
) -> bool:
    if H == KV_H:
        return False
    if split_dkv_heads is not None:
        return split_dkv_heads
    # Two fp32 [B, H, L, D] reduction buffers: fast up to ~16k tokens on >=80 GiB GPUs, grouped at larger sizes.
    buffer_bytes = B * H * L * D * 8
    return buffer_bytes <= _split_dkv_budget_bytes(device)


class _Inkling2RelativeAttentionFactored(Function):
    """Fused Triton relative-bias + sink FlashAttention saving ``(rel_states, rel_proj)`` instead of dense bias."""

    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        rel_states: torch.Tensor,
        rel_proj: torch.Tensor,
        sinks: torch.Tensor,
        first: torch.Tensor,
        valid: torch.Tensor | None,
        scaling: float,
        window: int,
        split_dkv_heads: bool,
    ) -> torch.Tensor:
        B, H, L, D = query.shape
        KV_H = key.shape[1]
        gqa = H // KV_H
        extent = rel_proj.shape[-1]
        has_padding = valid is not None

        q = query.contiguous()
        k = key.contiguous()
        v = value.contiguous()
        bias = torch.matmul(rel_states, rel_proj).contiguous()
        sink_3d = sinks.squeeze(-1)
        first_c = first.to(torch.int32).contiguous()
        valid_c = valid.to(torch.int32).contiguous() if has_padding else first_c

        out = torch.empty((B, L, H, D), dtype=q.dtype, device=q.device)
        lse = torch.empty((B, H, L), dtype=torch.float32, device=q.device)

        bm, bn, nw, ns = _fwd_tiles(D, q.dtype, _resolve_device_index(q.device))
        _rel_attn_fwd_kernel[(triton.cdiv(L, bm), B * H)](
            q,
            k,
            v,
            bias,
            sink_3d,
            first_c,
            valid_c,
            out,
            lse,
            scaling,
            L,
            extent,
            bias.stride(0),
            bias.stride(1),
            bias.stride(2),
            first_c.stride(0),
            sink_3d.stride(0),
            sink_3d.stride(1),
            sink_3d.stride(2),
            H=H,
            KV_H=KV_H,
            GQA_GROUPS=gqa,
            HEAD_DIM=D,
            HAS_PADDING=has_padding,
            REVERSE_CAUSAL=True,
            BLOCK_M=bm,
            BLOCK_N=bn,
            num_warps=nw,
            num_stages=ns,
        )
        del bias
        ctx.save_for_backward(
            q, k, v, rel_states, rel_proj, sink_3d, out, lse, first_c, valid_c if has_padding else None
        )
        ctx.scaling = scaling
        ctx.window = window
        ctx.split_dkv_heads = split_dkv_heads
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        q, k, v, rel_states, rel_proj, sink_3d, out, lse, first_c, valid_c = ctx.saved_tensors
        has_padding = valid_c is not None
        valid_arg = valid_c if has_padding else first_c
        B, H, L, D = q.shape
        KV_H = k.shape[1]
        gqa = H // KV_H
        extent = rel_proj.shape[-1]

        bias = torch.matmul(rel_states, rel_proj).contiguous()
        do = grad_output.contiguous()
        delta = torch.empty((B, H, L), dtype=torch.float32, device=q.device)
        dsink = torch.empty((B, L, H), dtype=sink_3d.dtype, device=q.device)
        prep_bm = 64 if D >= 128 else 128
        _rel_attn_bwd_prep_kernel[(triton.cdiv(L, prep_bm), B * H)](
            out,
            do,
            lse,
            sink_3d,
            delta,
            dsink,
            L,
            sink_3d.stride(0),
            sink_3d.stride(1),
            sink_3d.stride(2),
            H=H,
            HEAD_DIM=D,
            BLOCK_M=prep_bm,
            num_warps=4,
        )

        bm, bn, nw, ns = _bwd_tiles(D, q.dtype, _resolve_device_index(q.device))
        needs_dq = ctx.needs_input_grad[0]
        needs_dk = ctx.needs_input_grad[1]
        needs_dv = ctx.needs_input_grad[2]
        needs_drel = ctx.needs_input_grad[3]
        needs_dproj = ctx.needs_input_grad[4]
        needs_dbias = needs_drel or needs_dproj

        dq = torch.empty_like(q) if (needs_dq or needs_dbias) else None
        dbias = torch.empty_like(bias) if needs_dbias else bias

        if needs_dq or needs_dbias:
            _rel_attn_bwd_dq_dbias_kernel[(triton.cdiv(L, bm), B * H)](
                q,
                k,
                v,
                bias,
                do,
                lse,
                delta,
                first_c,
                valid_arg,
                dq,
                dbias,
                ctx.scaling,
                L,
                extent,
                bias.stride(0),
                bias.stride(1),
                bias.stride(2),
                first_c.stride(0),
                H=H,
                KV_H=KV_H,
                GQA_GROUPS=gqa,
                HEAD_DIM=D,
                HAS_PADDING=has_padding,
                NEEDS_DBIAS=needs_dbias,
                REVERSE_CAUSAL=True,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=ns,
            )

        dk = dv = None
        if needs_dk or needs_dv:
            split = ctx.split_dkv_heads and gqa > 1
            if split:
                dk_buf = torch.empty((B, H, L, D), dtype=torch.float32, device=q.device)
                dv_buf = torch.empty((B, H, L, D), dtype=torch.float32, device=q.device)
                dkv_grid = (triton.cdiv(L, bn), B * H)
            else:
                dk_buf = torch.empty_like(k)
                dv_buf = torch.empty_like(v)
                dkv_grid = (triton.cdiv(L, bn), B * KV_H)
            _rel_attn_bwd_dkv_kernel[dkv_grid](
                q,
                k,
                v,
                bias,
                do,
                lse,
                delta,
                first_c,
                valid_arg,
                dk_buf,
                dv_buf,
                ctx.scaling,
                L,
                extent,
                ctx.window,
                bias.stride(0),
                bias.stride(1),
                bias.stride(2),
                first_c.stride(0),
                H=H,
                KV_H=KV_H,
                GQA_GROUPS=gqa,
                HEAD_DIM=D,
                HAS_PADDING=has_padding,
                SPLIT_HEADS=split,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=ns,
            )
            if split:
                dk = dk_buf.view(B, KV_H, gqa, L, D).sum(dim=2).to(k.dtype)
                dv = dv_buf.view(B, KV_H, gqa, L, D).sum(dim=2).to(v.dtype)
            else:
                dk, dv = dk_buf, dv_buf
        del bias

        d_rel_states = torch.matmul(dbias, rel_proj.t()) if needs_drel else None
        d_rel_proj = (
            torch.matmul(rel_states.reshape(-1, rel_states.shape[-1]).t(), dbias.reshape(-1, extent))
            if needs_dproj
            else None
        )
        return (
            dq if needs_dq else None,
            dk if needs_dk else None,
            dv if needs_dv else None,
            d_rel_states,
            d_rel_proj,
            dsink.transpose(1, 2).unsqueeze(-1) if ctx.needs_input_grad[5] else None,
            None,
            None,
            None,
            None,
            None,
        )


def inkling2_relative_attention_factored(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    *,
    scaling: float,
    sliding_window: int | None = None,
    split_dkv_heads: bool | None = None,
) -> torch.Tensor:
    """Fused Triton relative-bias + sink FlashAttention saving ``(rel_states, rel_proj)`` instead of ``bias``."""
    B, H, L, D = query.shape
    KV_H = key.shape[1]
    return _Inkling2RelativeAttentionFactored.apply(
        query,
        key,
        value,
        rel_states,
        rel_proj,
        sinks,
        first,
        valid,
        scaling,
        0 if sliding_window is None else int(sliding_window),
        _choose_split_dkv(B, H, KV_H, L, D, split_dkv_heads, query.device),
    )


def warm_inkling2_relative_triton_kernels(
    heads: int,
    kv_heads: int,
    head_dim: int,
    extent: int,
    scaling: float,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Compile all Triton kernel variants (padding on/off, dbias on/off, split/grouped dKV) for one signature."""
    if not (
        inkling2_triton_attn_enabled()
        and device.type == "cuda"
        and dtype in (torch.bfloat16, torch.float16, torch.float32)
        and head_dim in _SUPPORTED_HEAD_DIMS
    ):
        return
    seq = max(64, min(extent + 64, 192))
    rel_rank = 16
    first = torch.zeros((1, seq), dtype=torch.int32, device=device)
    valid_ones = torch.ones((1, seq), dtype=torch.int32, device=device)
    split_modes = (True, False) if heads != kv_heads else (False,)
    for has_padding in (False, True):
        valid = valid_ones if has_padding else None
        for split in split_modes:
            for needs_dbias in (True, False):
                q = torch.zeros((1, heads, seq, head_dim), dtype=dtype, device=device, requires_grad=True)
                k = torch.zeros((1, kv_heads, seq, head_dim), dtype=dtype, device=device, requires_grad=True)
                v = torch.zeros((1, kv_heads, seq, head_dim), dtype=dtype, device=device, requires_grad=True)
                rel_states = torch.zeros(
                    (1, seq, heads, rel_rank), dtype=dtype, device=device, requires_grad=needs_dbias
                )
                rel_proj = torch.zeros((rel_rank, extent), dtype=dtype, device=device, requires_grad=False)
                sinks = torch.zeros((1, heads, seq, 1), dtype=dtype, device=device, requires_grad=True)
                out = inkling2_relative_attention_factored(
                    q,
                    k,
                    v,
                    rel_states,
                    rel_proj,
                    sinks,
                    first,
                    valid,
                    scaling=scaling,
                    sliding_window=extent,
                    split_dkv_heads=split,
                )
                out.sum().backward()
