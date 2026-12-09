"""Triton FlashAttention for Inkling 2's relative-position logits and query-conditioned sinks: fuses the virtual sink
column into online softmax, transposes outputs to ``[B, L, H, D]``, skips out-of-window / cross-document tiles via
per-query ``first`` bounds, and computes ``d_position_bias`` in the ``dQ`` pass with direct stores and zero atomics."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd import Function

from halo.env import env_flag
from halo.hardware import device_capability, device_sm_count, device_smem_optin_bytes, device_total_memory

try:
    from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor
except Exception:  # pragma: no cover - older Triton fallback
    _TensorDescriptor = None

_LOG2E = tl.constexpr(1.4426950408889634)
_SUPPORTED_HEAD_DIMS = (16, 32, 64, 128)


def _resolve_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def inkling2_triton_attn_enabled() -> bool:
    """Whether Inkling 2's fused Triton relative-bias FlashAttention kernel is enabled."""
    return env_flag("HALO_INKLING2_TRITON_ATTN", default=True)


def inkling2_triton_attn_tma_enabled() -> bool:
    """Whether the SM90/SM100/SM120 zero-spill TMA + transposed-dKV relative-attention kernels are enabled."""
    return env_flag("HALO_INKLING2_TRITON_ATTN_TMA", default=True)


def inkling2_bias_ring_direct_enabled() -> bool:
    """Whether the gather-free direct bias-ring helper kernels are enabled on the Ring-TMA path."""
    return env_flag("HALO_INKLING2_BIAS_RING_DIRECT", default=True)


@triton.jit(do_not_specialize=["L", "extent", "sb_b", "sb_m", "sb_h", "sf_b"])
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
    sink = tl.load(sink_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0).to(tl.float32)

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


@triton.jit(do_not_specialize=["L"])
def _rel_attn_bwd_prep_kernel(
    out_ptr,
    do_ptr,
    lse_ptr,
    sink_ptr,
    delta_ptr,
    dsink_ptr,
    L,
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
    sink = tl.load(sink_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0).to(tl.float32)
    p_sink = tl.math.exp2(sink * _LOG2E - lse)
    dsink = -p_sink * delta
    tl.store(dsink_ptr + bh.to(tl.int64) * L + offs_m, dsink.to(dsink_ptr.dtype.element_ty), mask=m_mask)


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


_RING_TILE = 64
_RING_DIRECT_BM = 64
_D_REL_PROJ_STRIPES = 64


def _ring_extent(extent: int) -> int:
    """Collision-free ring width ``E_ring`` (multiple of 64, 128B-aligned for bf16/fp16) for ``BM=64, BN in (32, 64)``."""
    return triton.cdiv(extent, _RING_TILE) * _RING_TILE + _RING_TILE


@triton.jit(do_not_specialize=["L", "extent", "E_ring", "srs_b", "srs_m", "srs_h"])
def _build_bias_ring_kernel(
    rel_states_ptr,
    rel_proj_ptr,
    desc_bias_ring,
    L,
    extent,
    E_ring,
    srs_b,
    srs_m,
    srs_h,
    H: tl.constexpr,
    D_REL: tl.constexpr,
    BM: tl.constexpr,
    BC: tl.constexpr,
):
    """Project ``rel_states @ rel_proj`` directly into cyclic ring layout ``bias_ring[bh, m, n % E_ring]`` via
    128B-aligned TMA stores so all attention kernels load/store relative bias via hardware TMA with zero scalar ops."""
    q_tile = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H

    q_start = q_tile * BM
    offs_m = tl.arange(0, BM)
    offs_c = tl.arange(0, BC)
    offs_r = tl.arange(0, D_REL)
    m_mask = (q_start + offs_m) < L

    rs_base = rel_states_ptr + b.to(tl.int64) * srs_b + h.to(tl.int64) * srs_h + q_start.to(tl.int64) * srs_m
    rs = tl.load(rs_base + offs_m[:, None] * srs_m + offs_r[None, :], mask=m_mask[:, None], other=0.0)

    diff = offs_m[:, None] - offs_c[None, :]
    use_hi = diff >= 0
    idx_hi = tl.where(use_hi, diff, 0)
    idx_lo = tl.where(use_hi, 0, diff + BC)

    d_init = q_start % E_ring
    d_hi_offs = d_init + offs_c
    rp_hi = tl.load(
        rel_proj_ptr + offs_r[:, None] * extent + d_hi_offs[None, :],
        mask=d_hi_offs[None, :] < extent,
        other=0.0,
    )
    B_hi = tl.dot(rs, rp_hi).to(rs.dtype)

    for c0 in tl.range(0, E_ring, BC):
        d_lo = (q_start - c0 - BC) % E_ring
        d_lo = tl.where(d_lo < 0, d_lo + E_ring, d_lo)
        d_lo_offs = d_lo + offs_c
        rp_lo = tl.load(
            rel_proj_ptr + offs_r[:, None] * extent + d_lo_offs[None, :],
            mask=d_lo_offs[None, :] < extent,
            other=0.0,
        )
        B_lo = tl.dot(rs, rp_lo).to(rs.dtype)
        out = tl.where(use_hi, tl.gather(B_hi, idx_hi, axis=1), tl.gather(B_lo, idx_lo, axis=1))
        desc_bias_ring.store([bh, q_start, c0], out.to(desc_bias_ring.dtype).reshape(1, BM, BC))
        B_hi = B_lo


@triton.jit(do_not_specialize=["L", "extent", "E_ring", "sf_b", "srs_b", "srs_m", "srs_h"])
def _bwd_bias_ring_kernel(
    desc_dbias_ring,
    rel_states_ptr,
    rel_proj_ptr,
    first_ptr,
    d_rel_states_ptr,
    d_rel_proj_ptr,
    L,
    extent,
    E_ring,
    sf_b,
    srs_b,
    srs_m,
    srs_h,
    H: tl.constexpr,
    D_REL: tl.constexpr,
    N_STRIPES: tl.constexpr,
    NEEDS_DREL: tl.constexpr,
    NEEDS_DPROJ: tl.constexpr,
    BM: tl.constexpr,
    BC: tl.constexpr,
):
    """Single-pass TMA backward from ``dbias_ring[bh, m, n % E_ring]`` to ``(d_rel_states, d_rel_proj)``,
    masking ``m - d >= first_q`` so ``dbias_ring`` never needs zero-initialization."""
    q_tile = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H

    q_start = q_tile * BM
    offs_m = tl.arange(0, BM)
    offs_c = tl.arange(0, BC)
    offs_r = tl.arange(0, D_REL)
    m_abs = q_start + offs_m
    m_mask = m_abs < L

    first_q = tl.load(first_ptr + b.to(tl.int64) * sf_b + m_abs, mask=m_mask, other=L)
    rs_off = b.to(tl.int64) * srs_b + h.to(tl.int64) * srs_h + q_start.to(tl.int64) * srs_m
    if NEEDS_DPROJ:
        rs = tl.load(
            rel_states_ptr + rs_off + offs_m[:, None] * srs_m + offs_r[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )

    d_rs_acc = tl.zeros((BM, D_REL), dtype=tl.float32)
    stripe = (bh + q_tile) % N_STRIPES
    drp_base = d_rel_proj_ptr + stripe.to(tl.int64) * (D_REL * extent)

    diff = offs_m[:, None] - offs_c[None, :]
    use_hi = diff >= 0
    idx_hi = tl.where(use_hi, diff, 0)
    idx_lo = tl.where(use_hi, 0, diff + BC)

    c_init = q_start % E_ring
    T_hi = desc_dbias_ring.load([bh, q_start, c_init]).reshape(BM, BC)

    for d0 in tl.range(0, extent, BC):
        c_lo = (q_start - d0 - BC) % E_ring
        c_lo = tl.where(c_lo < 0, c_lo + E_ring, c_lo)
        T_lo = desc_dbias_ring.load([bh, q_start, c_lo]).reshape(BM, BC)
        db_d = tl.where(use_hi, tl.gather(T_hi, idx_hi, axis=1), tl.gather(T_lo, idx_lo, axis=1))
        T_hi = T_lo

        d_offs = d0 + offs_c
        n_abs = m_abs[:, None] - d_offs[None, :]
        valid_d = (d_offs[None, :] < extent) & (n_abs >= first_q[:, None]) & (n_abs >= 0) & m_mask[:, None]
        db_d = tl.where(valid_d, db_d, 0.0).to(rel_proj_ptr.dtype.element_ty)

        if NEEDS_DREL:
            rp = tl.load(
                rel_proj_ptr + offs_r[:, None] * extent + d_offs[None, :],
                mask=d_offs[None, :] < extent,
                other=0.0,
            )
            d_rs_acc = tl.dot(db_d, tl.trans(rp), acc=d_rs_acc)
        if NEEDS_DPROJ:
            drp_chunk = tl.dot(tl.trans(rs), db_d)
            tl.atomic_add(
                drp_base + offs_r[:, None] * extent + d_offs[None, :],
                drp_chunk,
                mask=d_offs[None, :] < extent,
            )

    if NEEDS_DREL:
        tl.store(
            d_rel_states_ptr + rs_off + offs_m[:, None] * srs_m + offs_r[None, :],
            d_rs_acc.to(d_rel_states_ptr.dtype.element_ty),
            mask=m_mask[:, None],
        )


@triton.jit(do_not_specialize=["L", "extent", "E_ring", "srs_b", "srs_m", "srs_h"])
def _build_bias_ring_direct_kernel(
    rel_states_ptr,
    rel_proj_rev_ptr,
    bias_ring_ptr,
    L,
    extent,
    E_ring,
    srs_b,
    srs_m,
    srs_h,
    H: tl.constexpr,
    D_REL: tl.constexpr,
    BM: tl.constexpr,
    BC: tl.constexpr,
):
    """Project ``rel_states @ rel_proj`` directly into ``bias_ring[bh, m, (m - d) % E_ring]`` along stride-+1
    columns using reversed ``rel_proj`` (zero ``tl.gather`` warp shuffles, skips causal-unreachable ``d >= q_start + BM``)."""
    q_tile = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H

    q_start = q_tile * BM
    offs_m = tl.arange(0, BM)
    offs_c = tl.arange(0, BC)
    offs_r = tl.arange(0, D_REL)
    m_abs = q_start + offs_m
    m_mask = m_abs < L

    rs_base = rel_states_ptr + b.to(tl.int64) * srs_b + h.to(tl.int64) * srs_h + q_start.to(tl.int64) * srs_m
    rs = tl.load(rs_base + offs_m[:, None] * srs_m + offs_r[None, :], mask=m_mask[:, None], other=0.0)
    row_base = bias_ring_ptr + (bh.to(tl.int64) * L + m_abs[:, None]) * E_ring
    d_limit = tl.minimum(extent, q_start + BM)

    for d0 in tl.range(0, d_limit, BC):
        k_offs = (extent - d0 - BC) + offs_c
        k_valid = (k_offs >= 0) & (k_offs < extent)
        rp = tl.load(rel_proj_rev_ptr + offs_r[:, None] * extent + k_offs[None, :], mask=k_valid[None, :], other=0.0)
        out = tl.dot(rs, rp).to(bias_ring_ptr.dtype.element_ty)

        c_base = (q_start - d0 - BC + 1) % E_ring
        c_base = tl.where(c_base < 0, c_base + E_ring, c_base)
        c_raw = c_base + offs_m[:, None] + offs_c[None, :]
        valid = m_mask[:, None] & k_valid[None, :]
        if c_base + BM + BC <= E_ring:
            tl.store(row_base + c_raw, out, mask=valid)
        else:
            no_wrap = c_raw < E_ring
            tl.store(row_base + c_raw, out, mask=valid & no_wrap)
            tl.store(row_base + (c_raw - E_ring), out, mask=valid & (~no_wrap))


@triton.jit(do_not_specialize=["L", "extent", "E_ring", "sf_b", "srs_b", "srs_m", "srs_h"])
def _bwd_bias_ring_direct_kernel(
    dbias_ring_ptr,
    rel_states_ptr,
    rel_proj_rev_ptr,
    first_ptr,
    d_rel_states_ptr,
    d_rel_proj_rev_ptr,
    L,
    extent,
    E_ring,
    sf_b,
    srs_b,
    srs_m,
    srs_h,
    H: tl.constexpr,
    D_REL: tl.constexpr,
    N_STRIPES: tl.constexpr,
    NEEDS_DREL: tl.constexpr,
    NEEDS_DPROJ: tl.constexpr,
    BM: tl.constexpr,
    BC: tl.constexpr,
):
    """Gather-free single-pass backward from ``dbias_ring[bh, m, (m - d) % E_ring]`` to ``(d_rel_states, d_rel_proj_rev)``
    reading stride-+1 columns with split-at-wrap loads and skipping ``d`` beyond ``q_start + BM - min(first_q)``."""
    q_tile = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H

    q_start = q_tile * BM
    offs_m = tl.arange(0, BM)
    offs_c = tl.arange(0, BC)
    offs_r = tl.arange(0, D_REL)
    m_abs = q_start + offs_m
    m_mask = m_abs < L

    first_q = tl.load(first_ptr + b.to(tl.int64) * sf_b + m_abs, mask=m_mask, other=L)
    rs_off = b.to(tl.int64) * srs_b + h.to(tl.int64) * srs_h + q_start.to(tl.int64) * srs_m
    if NEEDS_DPROJ:
        rs = tl.load(
            rel_states_ptr + rs_off + offs_m[:, None] * srs_m + offs_r[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )

    d_rs_acc = tl.zeros((BM, D_REL), dtype=tl.float32)
    stripe = (bh + q_tile) % N_STRIPES
    drp_base = d_rel_proj_rev_ptr + stripe.to(tl.int64) * (D_REL * extent)
    row_base = dbias_ring_ptr + (bh.to(tl.int64) * L + m_abs[:, None]) * E_ring
    d_limit = tl.minimum(extent, tl.maximum((q_start + BM) - tl.min(first_q, axis=0), 0))

    for d0 in tl.range(0, d_limit, BC):
        k_offs = (extent - d0 - BC) + offs_c
        d_offs = d0 + (BC - 1) - offs_c
        n_abs = m_abs[:, None] - d_offs[None, :]
        k_valid = (k_offs >= 0) & (k_offs < extent)
        valid_d = k_valid[None, :] & (n_abs >= first_q[:, None]) & (n_abs >= 0) & m_mask[:, None]

        c_base = (q_start - d0 - BC + 1) % E_ring
        c_base = tl.where(c_base < 0, c_base + E_ring, c_base)
        c_raw = c_base + offs_m[:, None] + offs_c[None, :]
        if c_base + BM + BC <= E_ring:
            db_d = tl.load(row_base + c_raw, mask=valid_d, other=0.0).to(rel_proj_rev_ptr.dtype.element_ty)
        else:
            no_wrap = c_raw < E_ring
            db_lo = tl.load(row_base + c_raw, mask=valid_d & no_wrap, other=0.0)
            db_hi = tl.load(row_base + (c_raw - E_ring), mask=valid_d & (~no_wrap), other=0.0)
            db_d = tl.where(no_wrap, db_lo, db_hi).to(rel_proj_rev_ptr.dtype.element_ty)

        if NEEDS_DREL:
            rp = tl.load(
                rel_proj_rev_ptr + offs_r[:, None] * extent + k_offs[None, :],
                mask=k_valid[None, :],
                other=0.0,
            )
            d_rs_acc = tl.dot(db_d, tl.trans(rp), acc=d_rs_acc)
        if NEEDS_DPROJ:
            drp_chunk = tl.dot(tl.trans(rs), db_d)
            tl.atomic_add(
                drp_base + offs_r[:, None] * extent + k_offs[None, :],
                drp_chunk,
                mask=k_valid[None, :],
            )

    if NEEDS_DREL:
        tl.store(
            d_rel_states_ptr + rs_off + offs_m[:, None] * srs_m + offs_r[None, :],
            d_rs_acc.to(d_rel_states_ptr.dtype.element_ty),
            mask=m_mask[:, None],
        )


@triton.jit(do_not_specialize=["L", "extent", "E_ring", "sf_b"])
def _rel_attn_fwd_tma_kernel(
    desc_q,
    desc_k,
    desc_v,
    desc_bias,
    desc_o,
    sink_ptr,
    first_ptr,
    valid_ptr,
    lse_ptr,
    scaling,
    L,
    extent,
    E_ring,
    sf_b,
    H: tl.constexpr,
    KV_H: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    REVERSE_CAUSAL: tl.constexpr,
    TWO_LOOPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Zero-spill Ring-TMA forward pass loading Q, K, V, and cyclic ``bias_ring`` via hardware TMA descriptors."""
    q_tile = (tl.num_programs(0) - 1 - tl.program_id(0)) if REVERSE_CAUSAL else tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    bkv = b * KV_H + (h // GQA_GROUPS)

    q_start = q_tile * BLOCK_M
    offs_m_rel = tl.arange(0, BLOCK_M)
    offs_m = q_start + offs_m_rel
    m_mask = offs_m < L

    q = desc_q.load([bh, q_start, 0]).reshape(BLOCK_M, HEAD_DIM)
    first_q = tl.load(first_ptr + b.to(tl.int64) * sf_b + offs_m, mask=m_mask, other=L)
    sink = tl.load(sink_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0).to(tl.float32)

    qk_scale_log2 = scaling * _LOG2E
    m_i = sink * _LOG2E
    l_i = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    kv_lo = tl.maximum((tl.min(first_q, axis=0) // BLOCK_N) * BLOCK_N, 0)
    kv_hi = tl.minimum(q_start + BLOCK_M, L)
    nobias_raw = (tl.maximum(q_start - extent + 1, 0) // BLOCK_N) * BLOCK_N
    nobias_hi = tl.minimum(tl.maximum(nobias_raw, kv_lo), kv_hi)
    offs_n_rel = tl.arange(0, BLOCK_N)

    if TWO_LOOPS:
        for kv0 in tl.range(kv_lo, nobias_hi, BLOCK_N):
            offs_n = kv0 + offs_n_rel
            n_mask = offs_n < L
            k = desc_k.load([bkv, kv0, 0]).reshape(BLOCK_N, HEAD_DIM)
            qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
            valid_pair = (offs_n[None, :] >= first_q[:, None]) & m_mask[:, None] & n_mask[None, :]
            if HAS_PADDING:
                valid_k = tl.load(valid_ptr + b.to(tl.int64) * sf_b + offs_n, mask=n_mask, other=0)
                valid_pair = valid_pair & (valid_k[None, :] > 0)
            qk = tl.where(valid_pair, qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.math.exp2(qk - m_ij[:, None])
            l_ij = tl.sum(p, axis=1)
            v = desc_v.load([bkv, kv0, 0]).reshape(BLOCK_N, HEAD_DIM)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q.dtype), v, acc=acc)
            l_i = l_i * alpha + l_ij
            m_i = m_ij

        for kv0 in tl.range(nobias_hi, kv_hi, BLOCK_N):
            offs_n = kv0 + offs_n_rel
            n_mask = offs_n < L
            k = desc_k.load([bkv, kv0, 0]).reshape(BLOCK_N, HEAD_DIM)
            qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
            c0 = kv0 % E_ring
            b_val = desc_bias.load([bh, q_start, c0]).reshape(BLOCK_M, BLOCK_N).to(tl.float32)
            dist = offs_m[:, None] - offs_n[None, :]
            in_rel = (dist >= 0) & (dist < extent)
            qk = qk + tl.where(in_rel, b_val, 0.0) * _LOG2E
            valid_pair = (dist >= 0) & (offs_n[None, :] >= first_q[:, None]) & m_mask[:, None] & n_mask[None, :]
            if HAS_PADDING:
                valid_k = tl.load(valid_ptr + b.to(tl.int64) * sf_b + offs_n, mask=n_mask, other=0)
                valid_pair = valid_pair & (valid_k[None, :] > 0)
            qk = tl.where(valid_pair, qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.math.exp2(qk - m_ij[:, None])
            l_ij = tl.sum(p, axis=1)
            v = desc_v.load([bkv, kv0, 0]).reshape(BLOCK_N, HEAD_DIM)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q.dtype), v, acc=acc)
            l_i = l_i * alpha + l_ij
            m_i = m_ij
    else:
        for kv0 in tl.range(kv_lo, kv_hi, BLOCK_N):
            offs_n = kv0 + offs_n_rel
            n_mask = offs_n < L
            k = desc_k.load([bkv, kv0, 0]).reshape(BLOCK_N, HEAD_DIM)
            qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
            valid_pair = (offs_n[None, :] >= first_q[:, None]) & m_mask[:, None] & n_mask[None, :]
            if kv0 >= nobias_hi:
                c0 = kv0 % E_ring
                b_val = desc_bias.load([bh, q_start, c0]).reshape(BLOCK_M, BLOCK_N).to(tl.float32)
                dist = offs_m[:, None] - offs_n[None, :]
                in_rel = (dist >= 0) & (dist < extent)
                qk = qk + tl.where(in_rel, b_val, 0.0) * _LOG2E
                valid_pair = valid_pair & (dist >= 0)
            if HAS_PADDING:
                valid_k = tl.load(valid_ptr + b.to(tl.int64) * sf_b + offs_n, mask=n_mask, other=0)
                valid_pair = valid_pair & (valid_k[None, :] > 0)
            qk = tl.where(valid_pair, qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.math.exp2(m_i - m_ij)
            p = tl.math.exp2(qk - m_ij[:, None])
            l_ij = tl.sum(p, axis=1)
            v = desc_v.load([bkv, kv0, 0]).reshape(BLOCK_N, HEAD_DIM)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(q.dtype), v, acc=acc)
            l_i = l_i * alpha + l_ij
            m_i = m_ij

    lse_log2 = m_i + tl.math.log2(l_i)
    tl.store(lse_ptr + bh.to(tl.int64) * L + offs_m, lse_log2, mask=m_mask)
    out = (acc / l_i[:, None]).to(desc_o.dtype)
    desc_o.store([b, q_start, h * HEAD_DIM], out.reshape(1, BLOCK_M, HEAD_DIM))


@triton.jit(do_not_specialize=["L", "extent", "E_ring", "sf_b"])
def _rel_attn_bwd_dq_dbias_tma_kernel(
    desc_q,
    desc_k,
    desc_v,
    desc_do,
    desc_bias,
    desc_dq,
    desc_dbias,
    lse_ptr,
    delta_ptr,
    first_ptr,
    valid_ptr,
    scaling,
    L,
    extent,
    E_ring,
    sf_b,
    H: tl.constexpr,
    KV_H: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    NEEDS_DBIAS: tl.constexpr,
    REVERSE_CAUSAL: tl.constexpr,
    TWO_LOOPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Zero-spill Ring-TMA ``dQ`` + ``dbias_ring`` pass with hardware TMA loads and stores (zero scalar ``b16`` ops)."""
    q_tile = (tl.num_programs(0) - 1 - tl.program_id(0)) if REVERSE_CAUSAL else tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    bkv = b * KV_H + (h // GQA_GROUPS)

    q_start = q_tile * BLOCK_M
    offs_m_rel = tl.arange(0, BLOCK_M)
    offs_m = q_start + offs_m_rel
    m_mask = offs_m < L

    q = desc_q.load([bh, q_start, 0]).reshape(BLOCK_M, HEAD_DIM)
    do = desc_do.load([b, q_start, h * HEAD_DIM]).reshape(BLOCK_M, HEAD_DIM)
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

    if TWO_LOOPS:
        for kv0 in tl.range(kv_lo, nobias_hi, BLOCK_N):
            offs_n = kv0 + offs_n_rel
            n_mask = offs_n < L
            k = desc_k.load([bkv, kv0, 0]).reshape(BLOCK_N, HEAD_DIM)
            qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
            valid_pair = (offs_n[None, :] >= first_q[:, None]) & m_mask[:, None] & n_mask[None, :]
            if HAS_PADDING:
                valid_k = tl.load(valid_ptr + b.to(tl.int64) * sf_b + offs_n, mask=n_mask, other=0)
                valid_pair = valid_pair & (valid_k[None, :] > 0)
            p = tl.where(valid_pair, tl.math.exp2(qk - lse[:, None]), 0.0)
            v = desc_v.load([bkv, kv0, 0]).reshape(BLOCK_N, HEAD_DIM)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq = tl.dot(ds.to(k.dtype), k, acc=dq)

        for kv0 in tl.range(nobias_hi, kv_hi, BLOCK_N):
            offs_n = kv0 + offs_n_rel
            n_mask = offs_n < L
            k = desc_k.load([bkv, kv0, 0]).reshape(BLOCK_N, HEAD_DIM)
            qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
            c0 = kv0 % E_ring
            b_val = desc_bias.load([bh, q_start, c0]).reshape(BLOCK_M, BLOCK_N).to(tl.float32)
            dist = offs_m[:, None] - offs_n[None, :]
            in_rel = (dist >= 0) & (dist < extent)
            qk = qk + tl.where(in_rel, b_val, 0.0) * _LOG2E
            valid_pair = (dist >= 0) & (offs_n[None, :] >= first_q[:, None]) & m_mask[:, None] & n_mask[None, :]
            if HAS_PADDING:
                valid_k = tl.load(valid_ptr + b.to(tl.int64) * sf_b + offs_n, mask=n_mask, other=0)
                valid_pair = valid_pair & (valid_k[None, :] > 0)
            p = tl.where(valid_pair, tl.math.exp2(qk - lse[:, None]), 0.0)
            v = desc_v.load([bkv, kv0, 0]).reshape(BLOCK_N, HEAD_DIM)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq = tl.dot(ds.to(k.dtype), k, acc=dq)
            if NEEDS_DBIAS:
                desc_dbias.store([bh, q_start, c0], ds.to(desc_dbias.dtype).reshape(1, BLOCK_M, BLOCK_N))
    else:
        for kv0 in tl.range(kv_lo, kv_hi, BLOCK_N):
            offs_n = kv0 + offs_n_rel
            n_mask = offs_n < L
            k = desc_k.load([bkv, kv0, 0]).reshape(BLOCK_N, HEAD_DIM)
            qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
            valid_pair = (offs_n[None, :] >= first_q[:, None]) & m_mask[:, None] & n_mask[None, :]
            if kv0 >= nobias_hi:
                c0 = kv0 % E_ring
                b_val = desc_bias.load([bh, q_start, c0]).reshape(BLOCK_M, BLOCK_N).to(tl.float32)
                dist = offs_m[:, None] - offs_n[None, :]
                in_rel = (dist >= 0) & (dist < extent)
                qk = qk + tl.where(in_rel, b_val, 0.0) * _LOG2E
                valid_pair = valid_pair & (dist >= 0)
            if HAS_PADDING:
                valid_k = tl.load(valid_ptr + b.to(tl.int64) * sf_b + offs_n, mask=n_mask, other=0)
                valid_pair = valid_pair & (valid_k[None, :] > 0)
            p = tl.where(valid_pair, tl.math.exp2(qk - lse[:, None]), 0.0)
            v = desc_v.load([bkv, kv0, 0]).reshape(BLOCK_N, HEAD_DIM)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq = tl.dot(ds.to(k.dtype), k, acc=dq)
            if NEEDS_DBIAS:  # noqa: SIM102
                if kv0 >= nobias_hi:
                    c0 = kv0 % E_ring
                    desc_dbias.store([bh, q_start, c0], ds.to(desc_dbias.dtype).reshape(1, BLOCK_M, BLOCK_N))

    desc_dq.store([bh, q_start, 0], (dq * scaling).to(desc_dq.dtype).reshape(1, BLOCK_M, HEAD_DIM))


@triton.jit(do_not_specialize=["L", "extent", "E_ring", "window", "sf_b"])
def _rel_attn_bwd_dkv_tma_kernel(
    desc_q,
    desc_k,
    desc_v,
    desc_do,
    desc_bias,
    desc_dk,
    desc_dv,
    lse_ptr,
    delta_ptr,
    first_ptr,
    valid_ptr,
    scaling,
    L,
    extent,
    E_ring,
    window,
    sf_b,
    H: tl.constexpr,
    KV_H: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_PADDING: tl.constexpr,
    SPLIT_HEADS: tl.constexpr,
    TWO_LOOPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Transposed Ring-TMA ``dKV`` pass (``qkT = k @ q^T``, ``dpT = v @ do^T``) loading ``bias_ring`` at constant
    ring column ``c0 = kv0 % E_ring`` via hardware TMA with pre-loop binary search on monotonic ``first``."""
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
    c0 = kv0 % E_ring
    offs_n = kv0 + tl.arange(0, BLOCK_N)
    n_mask = offs_n < L

    k = desc_k.load([bkv, kv0, 0]).reshape(BLOCK_N, HEAD_DIM)
    v = desc_v.load([bkv, kv0, 0]).reshape(BLOCK_N, HEAD_DIM)

    if HAS_PADDING:
        valid_k = tl.load(valid_ptr + b.to(tl.int64) * sf_b + offs_n, mask=n_mask, other=0)
    else:
        valid_k = tl.full((BLOCK_N,), 1, dtype=tl.int32)

    dk = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)

    q_lo = (kv0 // BLOCK_M) * BLOCK_M
    q_hi = tl.minimum(kv0 + BLOCK_N + window - 1, L) if window > 0 else L
    kv_max = tl.minimum(kv0 + BLOCK_N - 1, L - 1)

    first_base = first_ptr + b.to(tl.int64) * sf_b
    lo_bs = q_lo
    hi_bs = q_hi
    for _ in tl.static_range(20):
        mid = (lo_bs + hi_bs) >> 1
        f_mid = tl.load(first_base + mid, mask=mid < L, other=L)
        lo_bs = tl.where(f_mid <= kv_max, mid + 1, lo_bs)
        hi_bs = tl.where(f_mid <= kv_max, hi_bs, mid)
    q_hi = tl.minimum(lo_bs, q_hi)

    qk_scale_log2 = scaling * _LOG2E
    offs_m_rel = tl.arange(0, BLOCK_M)

    bias_hi_raw = ((kv_max + extent + BLOCK_M - 1) // BLOCK_M) * BLOCK_M
    bias_hi = tl.minimum(tl.maximum(bias_hi_raw, q_lo), q_hi)
    num_g: tl.constexpr = 1 if SPLIT_HEADS else GQA_GROUPS

    for g in range(num_g):
        h = h_start + g
        bh = b * H + h

        if TWO_LOOPS:
            for q0 in tl.range(q_lo, bias_hi, BLOCK_M):
                offs_m = q0 + offs_m_rel
                m_mask = offs_m < L
                first_q = tl.load(first_base + offs_m, mask=m_mask, other=L)
                q = desc_q.load([bh, q0, 0]).reshape(BLOCK_M, HEAD_DIM)
                do = desc_do.load([b, q0, h * HEAD_DIM]).reshape(BLOCK_M, HEAD_DIM)
                lse = tl.load(lse_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0)
                delta = tl.load(delta_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0)

                qkT = tl.dot(k, tl.trans(q)) * qk_scale_log2
                b_val = desc_bias.load([bh, q0, c0]).reshape(BLOCK_M, BLOCK_N)
                dist_T = offs_m[None, :] - offs_n[:, None]
                in_rel_T = (dist_T >= 0) & (dist_T < extent)
                qkT = qkT + tl.where(in_rel_T, tl.trans(b_val).to(tl.float32), 0.0) * _LOG2E

                valid_T = (dist_T >= 0) & (offs_n[:, None] >= first_q[None, :]) & m_mask[None, :] & n_mask[:, None]
                if HAS_PADDING:
                    valid_T = valid_T & (valid_k[:, None] > 0)

                pT = tl.where(valid_T, tl.math.exp2(qkT - lse[None, :]), 0.0)
                dv = tl.dot(pT.to(do.dtype), do, acc=dv)
                dpT = tl.dot(v, tl.trans(do))
                dsT = pT * (dpT - delta[None, :])
                dk = tl.dot(dsT.to(q.dtype), q, acc=dk)

            for q0 in tl.range(bias_hi, q_hi, BLOCK_M):
                offs_m = q0 + offs_m_rel
                m_mask = offs_m < L
                first_q = tl.load(first_base + offs_m, mask=m_mask, other=L)
                q = desc_q.load([bh, q0, 0]).reshape(BLOCK_M, HEAD_DIM)
                do = desc_do.load([b, q0, h * HEAD_DIM]).reshape(BLOCK_M, HEAD_DIM)
                lse = tl.load(lse_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0)
                delta = tl.load(delta_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0)

                qkT = tl.dot(k, tl.trans(q)) * qk_scale_log2
                valid_T = (offs_n[:, None] >= first_q[None, :]) & m_mask[None, :] & n_mask[:, None]
                if HAS_PADDING:
                    valid_T = valid_T & (valid_k[:, None] > 0)

                pT = tl.where(valid_T, tl.math.exp2(qkT - lse[None, :]), 0.0)
                dv = tl.dot(pT.to(do.dtype), do, acc=dv)
                dpT = tl.dot(v, tl.trans(do))
                dsT = pT * (dpT - delta[None, :])
                dk = tl.dot(dsT.to(q.dtype), q, acc=dk)
        else:
            for q0 in tl.range(q_lo, q_hi, BLOCK_M):
                offs_m = q0 + offs_m_rel
                m_mask = offs_m < L
                first_q = tl.load(first_base + offs_m, mask=m_mask, other=L)
                q = desc_q.load([bh, q0, 0]).reshape(BLOCK_M, HEAD_DIM)
                do = desc_do.load([b, q0, h * HEAD_DIM]).reshape(BLOCK_M, HEAD_DIM)
                lse = tl.load(lse_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0)
                delta = tl.load(delta_ptr + bh.to(tl.int64) * L + offs_m, mask=m_mask, other=0.0)

                qkT = tl.dot(k, tl.trans(q)) * qk_scale_log2
                valid_T = (offs_n[:, None] >= first_q[None, :]) & m_mask[None, :] & n_mask[:, None]
                if q0 < bias_hi:
                    b_val = desc_bias.load([bh, q0, c0]).reshape(BLOCK_M, BLOCK_N)
                    dist_T = offs_m[None, :] - offs_n[:, None]
                    in_rel_T = (dist_T >= 0) & (dist_T < extent)
                    qkT = qkT + tl.where(in_rel_T, tl.trans(b_val).to(tl.float32), 0.0) * _LOG2E
                    valid_T = valid_T & (dist_T >= 0)
                if HAS_PADDING:
                    valid_T = valid_T & (valid_k[:, None] > 0)

                pT = tl.where(valid_T, tl.math.exp2(qkT - lse[None, :]), 0.0)
                dv = tl.dot(pT.to(do.dtype), do, acc=dv)
                dpT = tl.dot(v, tl.trans(do))
                dsT = pT * (dpT - delta[None, :])
                dk = tl.dot(dsT.to(q.dtype), q, acc=dk)

    desc_dk.store([bh_idx, kv0, 0], (dk * scaling).to(desc_dk.dtype).reshape(1, BLOCK_N, HEAD_DIM))
    desc_dv.store([bh_idx, kv0, 0], dv.to(desc_dv.dtype).reshape(1, BLOCK_N, HEAD_DIM))


def supports_inkling2_relative_triton(query: torch.Tensor) -> bool:
    """Whether the custom Triton relative-bias FlashAttention kernel serves ``query``."""
    return (
        inkling2_triton_attn_enabled()
        and query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and query.shape[-1] in _SUPPORTED_HEAD_DIMS
    )


def _supports_tma_rel_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj: torch.Tensor,
    device_index: int,
    extra: torch.Tensor | None = None,
) -> bool:
    d_rel = rel_states.shape[-1]
    if (
        not inkling2_triton_attn_tma_enabled()
        or _TensorDescriptor is None
        or query.dtype not in (torch.bfloat16, torch.float16)
        or rel_states.dtype != query.dtype
        or rel_proj.dtype != query.dtype
        or query.shape[-1] < 64
        or d_rel < 16
        or (d_rel & (d_rel - 1)) != 0
        or rel_proj.shape[-1] <= 0
        or device_capability(device_index) < (9, 0)
    ):
        return False
    tensors = (query, key, value) if extra is None else (query, key, value, extra)
    return all(t.data_ptr() % 16 == 0 for t in tensors)


def _fwd_tma_tiles(head_dim: int, device_index: int) -> tuple[int, int, int, int, bool]:
    """Return ``(BLOCK_M, BLOCK_N, num_warps, num_stages, two_loops)`` for zero-spill Ring-TMA forward."""
    cap = device_capability(device_index)
    smem = device_smem_optin_bytes(device_index)
    if head_dim < 128:
        return (64, 64, 4, 2, cap not in ((12, 0), (12, 1)))
    if cap == (9, 0):
        stages = 3 if smem >= 96 * 1024 else 2
        return (64, 32, 4, stages, True)
    if cap in ((10, 0), (10, 3)):
        stages = 3 if smem >= 96 * 1024 else 2
        return (64, 32, 4, stages, True)
    if cap in ((12, 0), (12, 1)):
        # SM120 (99 KiB SMEM): single pipelined loop compiles to 168 regs, 0/0B spills (36 KiB SMEM, 2 CTAs/SM).
        return (64, 32, 4, 2, False)
    return (64, 32, 4, 2, False)


def _bwd_dq_tma_tiles(head_dim: int, device_index: int) -> tuple[int, int, int, int, bool]:
    """Return ``(BLOCK_M, BLOCK_N, num_warps, num_stages, two_loops)`` for zero-spill Ring-TMA backward ``dQ``."""
    cap = device_capability(device_index)
    smem = device_smem_optin_bytes(device_index)
    if head_dim < 128:
        return (64, 64, 4, 2, cap not in ((12, 0), (12, 1)))
    if cap == (9, 0):
        stages = 3 if smem >= 112 * 1024 else 2
        return (64, 32, 4, stages, True)
    if cap in ((10, 0), (10, 3)):
        stages = 3 if smem >= 112 * 1024 else 2
        return (64, 32, 4, stages, True)
    if cap in ((12, 0), (12, 1)):
        return (64, 64, 8, 2, False)
    return (64, 32, 4, 2, False)


def _bwd_dkv_tma_tiles(head_dim: int, device_index: int, split_heads: bool) -> tuple[int, int, int, int, bool]:
    """Return ``(BLOCK_M, BLOCK_N, num_warps, num_stages, two_loops)`` for zero-spill Ring-TMA backward ``dKV``."""
    cap = device_capability(device_index)
    smem = device_smem_optin_bytes(device_index)
    if head_dim < 128:
        return (64, 64, 4, 2, cap not in ((12, 0), (12, 1)))
    if cap == (9, 0):
        stages = 3 if smem >= 96 * 1024 else 2
        return (32, 64, 4, stages, split_heads)
    if cap in ((10, 0), (10, 3)):
        return (32, 64, 8, 2, True)
    if cap in ((12, 0), (12, 1)):
        return (64, 64, 8, 2, False)
    return (32, 64, 8, 2, False)


def _make_3d_desc(t: torch.Tensor, shape: list[int], block_shape: list[int]):
    d0, d1, d2 = shape
    return _TensorDescriptor(t.view(d0, d1, d2), shape=[d0, d1, d2], strides=[d1 * d2, d2, 1], block_shape=block_shape)


def _use_direct_bias_ring_build(device_index: int, seq_len: int) -> bool:
    """Use direct gather-free forward build on HBM GPUs and small-L SM120; large-L SM120 keeps aligned TMA stores."""
    if not inkling2_bias_ring_direct_enabled():
        return False
    return not (device_capability(device_index) in ((12, 0), (12, 1)) and seq_len > 1024)


def _launch_build_bias_ring(
    rel_states_c: torch.Tensor,
    rel_proj_c: torch.Tensor,
    bias_ring: torch.Tensor,
    B: int,
    H: int,
    L: int,
    extent: int,
    e_ring: int,
    *,
    rel_proj_rev: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Populate ``bias_ring`` using the direct gather-free kernel (default) or legacy ``tl.gather`` fallback."""
    d_rel = rel_states_c.shape[-1]
    dev_idx = _resolve_device_index(bias_ring.device)
    if _use_direct_bias_ring_build(dev_idx, L):
        rp_rev = rel_proj_c.flip(-1).contiguous() if rel_proj_rev is None else rel_proj_rev
        _build_bias_ring_direct_kernel[(triton.cdiv(L, _RING_DIRECT_BM), B * H)](
            rel_states_c,
            rp_rev,
            bias_ring,
            L,
            extent,
            e_ring,
            rel_states_c.stride(0),
            rel_states_c.stride(1),
            rel_states_c.stride(2),
            H=H,
            D_REL=d_rel,
            BM=_RING_DIRECT_BM,
            BC=_RING_TILE,
            num_warps=4,
            num_stages=2,
        )
        return rp_rev
    _build_bias_ring_kernel[(triton.cdiv(L, _RING_TILE), B * H)](
        rel_states_c,
        rel_proj_c,
        _make_3d_desc(bias_ring, [B * H, L, e_ring], [1, _RING_TILE, _RING_TILE]),
        L,
        extent,
        e_ring,
        rel_states_c.stride(0),
        rel_states_c.stride(1),
        rel_states_c.stride(2),
        H=H,
        D_REL=d_rel,
        BM=_RING_TILE,
        BC=_RING_TILE,
        num_warps=8,
        num_stages=2,
    )
    return None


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
    # Two fp32 [B, H, L, D] reduction buffers: skip splitting when grouped CTAs already saturate the GPU (>=8x SMs),
    # saving both the fp32 reduction buffers and the two reduction launches per layer on large-batch / long-seq steps.
    if device is not None and device.type == "cuda" and inkling2_triton_attn_tma_enabled():
        dev_idx = _resolve_device_index(device)
        if device_capability(dev_idx) >= (9, 0) and D >= 64:
            _, bn, _, _, _ = _bwd_dkv_tma_tiles(D, dev_idx, False)
            grouped_ctas = B * KV_H * triton.cdiv(L, bn)
            if grouped_ctas >= 8 * device_sm_count(dev_idx):
                return False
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
        sink_3d = sinks.squeeze(-1).contiguous()
        first_c = first.to(torch.int32).contiguous()
        valid_c = valid.to(torch.int32).contiguous() if has_padding else first_c

        out = torch.empty((B, L, H, D), dtype=q.dtype, device=q.device)
        lse = torch.empty((B, H, L), dtype=torch.float32, device=q.device)

        dev_idx = _resolve_device_index(q.device)
        if _supports_tma_rel_attn(q, k, v, rel_states, rel_proj, dev_idx, out):
            rel_states_c = rel_states.contiguous()
            rel_proj_c = rel_proj.contiguous()
            e_ring = _ring_extent(extent)
            bias_ring = torch.empty((B * H, L, e_ring), dtype=q.dtype, device=q.device)
            _launch_build_bias_ring(rel_states_c, rel_proj_c, bias_ring, B, H, L, extent, e_ring)
            bm, bn, nw, ns, two_loops = _fwd_tma_tiles(D, dev_idx)
            _rel_attn_fwd_tma_kernel[(triton.cdiv(L, bm), B * H)](
                _make_3d_desc(q, [B * H, L, D], [1, bm, D]),
                _make_3d_desc(k, [B * KV_H, L, D], [1, bn, D]),
                _make_3d_desc(v, [B * KV_H, L, D], [1, bn, D]),
                _make_3d_desc(bias_ring, [B * H, L, e_ring], [1, bm, bn]),
                _make_3d_desc(out, [B, L, H * D], [1, bm, D]),
                sink_3d,
                first_c,
                valid_c,
                lse,
                scaling,
                L,
                extent,
                e_ring,
                first_c.stride(0),
                H=H,
                KV_H=KV_H,
                GQA_GROUPS=gqa,
                HEAD_DIM=D,
                HAS_PADDING=has_padding,
                REVERSE_CAUSAL=True,
                TWO_LOOPS=two_loops,
                BLOCK_M=bm,
                BLOCK_N=bn,
                num_warps=nw,
                num_stages=ns,
            )
            del bias_ring
        else:
            bias = torch.matmul(rel_states, rel_proj).contiguous()
            bm, bn, nw, ns = _fwd_tiles(D, q.dtype, dev_idx)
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

        do = grad_output.contiguous()
        dev_idx = _resolve_device_index(q.device)
        use_tma = _supports_tma_rel_attn(q, k, v, rel_states, rel_proj, dev_idx, do)
        delta = torch.empty((B, H, L), dtype=torch.float32, device=q.device)
        dsink = torch.empty((B, H, L), dtype=sink_3d.dtype, device=q.device)
        prep_bm = 64 if D >= 128 else 128
        _rel_attn_bwd_prep_kernel[(triton.cdiv(L, prep_bm), B * H)](
            out,
            do,
            lse,
            sink_3d,
            delta,
            dsink,
            L,
            H=H,
            HEAD_DIM=D,
            BLOCK_M=prep_bm,
            num_warps=4,
        )

        needs_dq = ctx.needs_input_grad[0]
        needs_dk = ctx.needs_input_grad[1]
        needs_dv = ctx.needs_input_grad[2]
        needs_drel = ctx.needs_input_grad[3]
        needs_dproj = ctx.needs_input_grad[4]
        needs_dbias = needs_drel or needs_dproj

        dq = torch.empty_like(q) if (needs_dq or needs_dbias) else None
        dk = dv = None

        if use_tma:
            rel_states_c = rel_states.contiguous()
            rel_proj_c = rel_proj.contiguous()
            d_rel = rel_states_c.shape[-1]
            e_ring = _ring_extent(extent)
            bias_ring = torch.empty((B * H, L, e_ring), dtype=q.dtype, device=q.device)
            rel_proj_rev = _launch_build_bias_ring(rel_states_c, rel_proj_c, bias_ring, B, H, L, extent, e_ring)
            dbias_ring = torch.empty((B * H, L, e_ring), dtype=q.dtype, device=q.device) if needs_dbias else bias_ring

            if needs_dq or needs_dbias:
                bm, bn, nw, ns, two_loops = _bwd_dq_tma_tiles(D, dev_idx)
                _rel_attn_bwd_dq_dbias_tma_kernel[(triton.cdiv(L, bm), B * H)](
                    _make_3d_desc(q, [B * H, L, D], [1, bm, D]),
                    _make_3d_desc(k, [B * KV_H, L, D], [1, bn, D]),
                    _make_3d_desc(v, [B * KV_H, L, D], [1, bn, D]),
                    _make_3d_desc(do, [B, L, H * D], [1, bm, D]),
                    _make_3d_desc(bias_ring, [B * H, L, e_ring], [1, bm, bn]),
                    _make_3d_desc(dq, [B * H, L, D], [1, bm, D]),
                    _make_3d_desc(dbias_ring, [B * H, L, e_ring], [1, bm, bn]),
                    lse,
                    delta,
                    first_c,
                    valid_arg,
                    ctx.scaling,
                    L,
                    extent,
                    e_ring,
                    first_c.stride(0),
                    H=H,
                    KV_H=KV_H,
                    GQA_GROUPS=gqa,
                    HEAD_DIM=D,
                    HAS_PADDING=has_padding,
                    NEEDS_DBIAS=needs_dbias,
                    REVERSE_CAUSAL=True,
                    TWO_LOOPS=two_loops,
                    BLOCK_M=bm,
                    BLOCK_N=bn,
                    num_warps=nw,
                    num_stages=ns,
                )

            if needs_dk or needs_dv:
                split = ctx.split_dkv_heads and gqa > 1
                dkv_bm, dkv_bn, dkv_nw, dkv_ns, dkv_two_loops = _bwd_dkv_tma_tiles(D, dev_idx, split)
                if split:
                    dk_buf = torch.empty((B, H, L, D), dtype=torch.float32, device=q.device)
                    dv_buf = torch.empty((B, H, L, D), dtype=torch.float32, device=q.device)
                    dkv_out_bh = B * H
                else:
                    dk_buf = torch.empty_like(k)
                    dv_buf = torch.empty_like(v)
                    dkv_out_bh = B * KV_H
                dkv_grid = (triton.cdiv(L, dkv_bn), dkv_out_bh)
                _rel_attn_bwd_dkv_tma_kernel[dkv_grid](
                    _make_3d_desc(q, [B * H, L, D], [1, dkv_bm, D]),
                    _make_3d_desc(k, [B * KV_H, L, D], [1, dkv_bn, D]),
                    _make_3d_desc(v, [B * KV_H, L, D], [1, dkv_bn, D]),
                    _make_3d_desc(do, [B, L, H * D], [1, dkv_bm, D]),
                    _make_3d_desc(bias_ring, [B * H, L, e_ring], [1, dkv_bm, dkv_bn]),
                    _make_3d_desc(dk_buf, [dkv_out_bh, L, D], [1, dkv_bn, D]),
                    _make_3d_desc(dv_buf, [dkv_out_bh, L, D], [1, dkv_bn, D]),
                    lse,
                    delta,
                    first_c,
                    valid_arg,
                    ctx.scaling,
                    L,
                    extent,
                    e_ring,
                    ctx.window,
                    first_c.stride(0),
                    H=H,
                    KV_H=KV_H,
                    GQA_GROUPS=gqa,
                    HEAD_DIM=D,
                    HAS_PADDING=has_padding,
                    SPLIT_HEADS=split,
                    TWO_LOOPS=dkv_two_loops,
                    BLOCK_M=dkv_bm,
                    BLOCK_N=dkv_bn,
                    num_warps=dkv_nw,
                    num_stages=dkv_ns,
                )
                if split:
                    dk = dk_buf.view(B, KV_H, gqa, L, D).sum(dim=2).to(k.dtype)
                    dv = dv_buf.view(B, KV_H, gqa, L, D).sum(dim=2).to(v.dtype)
                else:
                    dk, dv = dk_buf, dv_buf
            del bias_ring

            if needs_dbias:
                d_rel_states_buf = torch.empty_like(rel_states_c) if needs_drel else rel_states_c
                d_rel_proj_stripes = (
                    torch.zeros((_D_REL_PROJ_STRIPES, d_rel, extent), dtype=torch.float32, device=q.device)
                    if needs_dproj
                    else lse
                )
                if inkling2_bias_ring_direct_enabled():
                    rp_rev = rel_proj_c.flip(-1).contiguous() if rel_proj_rev is None else rel_proj_rev
                    _bwd_bias_ring_direct_kernel[(triton.cdiv(L, _RING_DIRECT_BM), B * H)](
                        dbias_ring,
                        rel_states_c,
                        rp_rev,
                        first_c,
                        d_rel_states_buf,
                        d_rel_proj_stripes,
                        L,
                        extent,
                        e_ring,
                        first_c.stride(0),
                        rel_states_c.stride(0),
                        rel_states_c.stride(1),
                        rel_states_c.stride(2),
                        H=H,
                        D_REL=d_rel,
                        N_STRIPES=_D_REL_PROJ_STRIPES,
                        NEEDS_DREL=needs_drel,
                        NEEDS_DPROJ=needs_dproj,
                        BM=_RING_DIRECT_BM,
                        BC=_RING_TILE,
                        num_warps=4,
                        num_stages=2,
                    )
                    del dbias_ring
                    d_rel_states = d_rel_states_buf if needs_drel else None
                    d_rel_proj = d_rel_proj_stripes.sum(dim=0).flip(-1).to(rel_proj.dtype) if needs_dproj else None
                else:
                    _bwd_bias_ring_kernel[(triton.cdiv(L, _RING_TILE), B * H)](
                        _make_3d_desc(dbias_ring, [B * H, L, e_ring], [1, _RING_TILE, _RING_TILE]),
                        rel_states_c,
                        rel_proj_c,
                        first_c,
                        d_rel_states_buf,
                        d_rel_proj_stripes,
                        L,
                        extent,
                        e_ring,
                        first_c.stride(0),
                        rel_states_c.stride(0),
                        rel_states_c.stride(1),
                        rel_states_c.stride(2),
                        H=H,
                        D_REL=d_rel,
                        N_STRIPES=_D_REL_PROJ_STRIPES,
                        NEEDS_DREL=needs_drel,
                        NEEDS_DPROJ=needs_dproj,
                        BM=_RING_TILE,
                        BC=_RING_TILE,
                        num_warps=8,
                        num_stages=2,
                    )
                    del dbias_ring
                    d_rel_states = d_rel_states_buf if needs_drel else None
                    d_rel_proj = d_rel_proj_stripes.sum(dim=0).to(rel_proj.dtype) if needs_dproj else None
            else:
                d_rel_states = None
                d_rel_proj = None
        else:
            bias = torch.matmul(rel_states, rel_proj).contiguous()
            dbias = torch.zeros_like(bias) if needs_dbias else bias

            if needs_dq or needs_dbias:
                bm, bn, nw, ns = _bwd_tiles(D, q.dtype, dev_idx)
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

            if needs_dk or needs_dv:
                split = ctx.split_dkv_heads and gqa > 1
                dkv_bm, dkv_bn, dkv_nw, dkv_ns = _bwd_tiles(D, q.dtype, dev_idx)
                if split:
                    dk_buf = torch.empty((B, H, L, D), dtype=torch.float32, device=q.device)
                    dv_buf = torch.empty((B, H, L, D), dtype=torch.float32, device=q.device)
                    dkv_out_bh = B * H
                else:
                    dk_buf = torch.empty_like(k)
                    dv_buf = torch.empty_like(v)
                    dkv_out_bh = B * KV_H
                dkv_grid = (triton.cdiv(L, dkv_bn), dkv_out_bh)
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
                    BLOCK_M=dkv_bm,
                    BLOCK_N=dkv_bn,
                    num_warps=dkv_nw,
                    num_stages=dkv_ns,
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
            dsink.unsqueeze(-1) if ctx.needs_input_grad[5] else None,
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
            grad_modes = (
                ((True, False), (False, False), (True, True))
                if (not has_padding and split == split_modes[0])
                else ((True, False), (False, False))
            )
            for needs_drel, needs_dproj in grad_modes:
                q = torch.zeros((1, heads, seq, head_dim), dtype=dtype, device=device, requires_grad=True)
                k = torch.zeros((1, kv_heads, seq, head_dim), dtype=dtype, device=device, requires_grad=True)
                v = torch.zeros((1, kv_heads, seq, head_dim), dtype=dtype, device=device, requires_grad=True)
                rel_states = torch.zeros(
                    (1, seq, heads, rel_rank), dtype=dtype, device=device, requires_grad=needs_drel
                )
                rel_proj = torch.zeros((rel_rank, extent), dtype=dtype, device=device, requires_grad=needs_dproj)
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
