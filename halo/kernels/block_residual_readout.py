"""Streaming Triton kernel for Inkling 2's block attention residual readout.

Computes unweighted RMSNorm over ``[block_states, partial]``, query dot-product softmax, and weighted sum
directly from the raw states without materializing or saving ``[B, S, blocks, H]`` fp32 stacks."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.hardware import device_capability

_MAX_QUERIES = 8
_MAX_STATES = 64
_SPLIT_H_MAX_MAIN = 2048
_SPLIT_H_DEFAULT_OFF_CAPS = frozenset({(12, 0), (12, 1)})

_FWD_NO_SPECIALIZE = [
    "stride_b_tok",
    "stride_b_blk",
    "stride_p_tok",
    "num_tokens",
    "num_blocks",
    "num_states",
]
_BWD_NO_SPECIALIZE = [
    "stride_b_tok",
    "stride_b_blk",
    "stride_p_tok",
    "stride_db_tok",
    "stride_db_blk",
    "stride_dp_tok",
    "num_tokens",
    "num_blocks",
    "num_states",
]


def block_residual_split_h_enabled(device_index: int | None = None) -> bool:
    """Split non-power-of-2 Q=1 hidden dimensions into ``(H_main, H_tail)`` tiles (default off on SM120/121)."""
    default = not torch.cuda.is_available() or device_capability(device_index) not in _SPLIT_H_DEFAULT_OFF_CAPS
    return env_flag("HALO_BLOCK_RESIDUAL_SPLIT_H", default=default)


def block_residual_fused_norm_enabled() -> bool:
    """Fuse Q=1 BlockResidual readout with downstream weighted RMSNorm+cast on un-gated sites."""
    return env_flag("HALO_BLOCK_RESIDUAL_FUSED_NORM", default=True)


def _split_h_dims(hidden_size: int) -> tuple[int, int] | None:
    """Return ``(h_main, h_tail)`` power-of-two tiles when ``hidden_size`` would waste >=25% lanes if padded."""
    if hidden_size <= 64 or (hidden_size & (hidden_size - 1)) == 0:
        return None
    h_main = 1 << (hidden_size.bit_length() - 1)
    if h_main > _SPLIT_H_MAX_MAIN:
        return None
    h_tail = max(64, triton.next_power_of_2(hidden_size - h_main))
    if h_tail > h_main // 2:
        return None
    return h_main, h_tail


def _block_h(hidden_size: int, num_queries: int) -> int:
    cap = 4096 if num_queries == 1 else 1024
    return min(cap, max(64, triton.next_power_of_2(hidden_size)))


def _num_warps(block_h: int, num_queries: int) -> int:
    if num_queries == 1:
        return 8 if block_h >= 2048 else 4
    return 4


def _block_q(num_queries: int) -> int:
    return max(2, triton.next_power_of_2(num_queries))


def _block_n(num_states: int) -> int:
    return max(16, triton.next_power_of_2(num_states))


@triton.jit(do_not_specialize=_FWD_NO_SPECIALIZE)
def _block_residual_fwd_q1_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    rstd_ptr,
    weights_ptr,
    norm_w_ptr,
    out_rstd_ptr,
    stride_b_tok,
    stride_b_blk,
    stride_p_tok,
    num_tokens,
    num_blocks,
    num_states,
    hidden_size,
    eps,
    scale,
    norm_eps,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    H_TAIL: tl.constexpr,
    FUSED_NORM: tl.constexpr = False,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= num_tokens:
        return

    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < num_states
    rstd_vec = tl.zeros((BLOCK_N,), dtype=tl.float32)
    logit_vec = tl.full((BLOCK_N,), -float("inf"), dtype=tl.float32)

    if SINGLE_TILE:
        h_offs = tl.arange(0, BLOCK_H)
        if HAS_TAIL:
            h_mask = None
            h_other = None
            t_offs = BLOCK_H + tl.arange(0, H_TAIL)
            t_mask = t_offs < hidden_size
        else:
            h_mask = h_offs < hidden_size
            h_other = 0.0
        q_vec = tl.load(query_ptr + h_offs, mask=h_mask, other=h_other).to(tl.float32)
        if HAS_TAIL:
            q_t = tl.load(query_ptr + t_offs, mask=t_mask, other=0.0).to(tl.float32)

    for n in range(num_blocks):
        s_base = block_ptr + tok * stride_b_tok + n * stride_b_blk
        if SINGLE_TILE:
            s_vec = tl.load(s_base + h_offs, mask=h_mask, other=h_other).to(tl.float32)
            if HAS_TAIL:
                s_t = tl.load(s_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
            sq_sum = tl.sum(s_vec * s_vec, axis=0)
            dot_raw = tl.sum(q_vec * s_vec, axis=0)
            if HAS_TAIL:
                sq_sum += tl.sum(s_t * s_t, axis=0)
                dot_raw += tl.sum(q_t * s_t, axis=0)
        else:
            sq_sum = tl.full((), 0.0, dtype=tl.float32)
            dot_raw = tl.full((), 0.0, dtype=tl.float32)
            for start in range(0, hidden_size, BLOCK_H):
                h = start + tl.arange(0, BLOCK_H)
                m = h < hidden_size
                s_vec = tl.load(s_base + h, mask=m, other=0.0).to(tl.float32)
                q_tile = tl.load(query_ptr + h, mask=m, other=0.0).to(tl.float32)
                sq_sum += tl.sum(s_vec * s_vec, axis=0)
                dot_raw += tl.sum(q_tile * s_vec, axis=0)
        rstd = tl.rsqrt(sq_sum / hidden_size + eps)
        logit = dot_raw * (rstd * scale)
        rstd_vec = tl.where(n_offs == n, rstd, rstd_vec)
        logit_vec = tl.where(n_offs == n, logit, logit_vec)

    p_base = partial_ptr + tok * stride_p_tok
    if SINGLE_TILE:
        p_vec = tl.load(p_base + h_offs, mask=h_mask, other=h_other).to(tl.float32)
        if HAS_TAIL:
            p_t = tl.load(p_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
        p_sq = tl.sum(p_vec * p_vec, axis=0)
        p_dot = tl.sum(q_vec * p_vec, axis=0)
        if HAS_TAIL:
            p_sq += tl.sum(p_t * p_t, axis=0)
            p_dot += tl.sum(q_t * p_t, axis=0)
    else:
        p_sq = tl.full((), 0.0, dtype=tl.float32)
        p_dot = tl.full((), 0.0, dtype=tl.float32)
        for start in range(0, hidden_size, BLOCK_H):
            h = start + tl.arange(0, BLOCK_H)
            m = h < hidden_size
            p_tile = tl.load(p_base + h, mask=m, other=0.0).to(tl.float32)
            q_tile = tl.load(query_ptr + h, mask=m, other=0.0).to(tl.float32)
            p_sq += tl.sum(p_tile * p_tile, axis=0)
            p_dot += tl.sum(q_tile * p_tile, axis=0)
    p_rstd = tl.rsqrt(p_sq / hidden_size + eps)
    p_logit = p_dot * (p_rstd * scale)
    rstd_vec = tl.where(n_offs == num_blocks, p_rstd, rstd_vec)
    logit_vec = tl.where(n_offs == num_blocks, p_logit, logit_vec)

    max_logit = tl.max(logit_vec, axis=0)
    ex = tl.where(n_mask, tl.exp(logit_vec - max_logit), 0.0)
    w_vec = ex / tl.sum(ex, axis=0)

    tl.store(rstd_ptr + tok * num_states + n_offs, rstd_vec, mask=n_mask)
    tl.store(weights_ptr + tok * num_states + n_offs, w_vec, mask=n_mask)

    coeff_vec = w_vec * rstd_vec
    p_coeff = tl.sum(tl.where(n_offs == num_blocks, coeff_vec, 0.0), axis=0)

    if SINGLE_TILE:
        out_vec = p_coeff * p_vec
        if HAS_TAIL:
            out_t = p_coeff * p_t
        for n in range(num_blocks):
            s_base = block_ptr + tok * stride_b_tok + n * stride_b_blk
            s_vec = tl.load(s_base + h_offs, mask=h_mask, other=h_other).to(tl.float32)
            if HAS_TAIL:
                s_t = tl.load(s_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
            coeff = tl.sum(tl.where(n_offs == n, coeff_vec, 0.0), axis=0)
            out_vec += coeff * s_vec
            if HAS_TAIL:
                out_t += coeff * s_t
        if FUSED_NORM:
            o_sq = tl.sum(out_vec * out_vec, axis=0)
            if HAS_TAIL:
                o_sq += tl.sum(out_t * out_t, axis=0)
            out_rstd = tl.rsqrt(o_sq / hidden_size + norm_eps)
            tl.store(out_rstd_ptr + tok, out_rstd)
            nw_vec = tl.load(norm_w_ptr + h_offs, mask=h_mask, other=h_other).to(tl.float32)
            out_vec = (out_vec * out_rstd) * nw_vec
            if HAS_TAIL:
                nw_t = tl.load(norm_w_ptr + t_offs, mask=t_mask, other=0.0).to(tl.float32)
                out_t = (out_t * out_rstd) * nw_t
        out_base = out_ptr + tok * hidden_size
        tl.store(out_base + h_offs, out_vec, mask=h_mask)
        if HAS_TAIL:
            tl.store(out_base + t_offs, out_t, mask=t_mask)
    else:
        for start in range(0, hidden_size, BLOCK_H):
            h = start + tl.arange(0, BLOCK_H)
            m = h < hidden_size
            out_vec = p_coeff * tl.load(p_base + h, mask=m, other=0.0).to(tl.float32)
            for n in range(num_blocks):
                s_vec = tl.load(block_ptr + tok * stride_b_tok + n * stride_b_blk + h, mask=m, other=0.0).to(
                    tl.float32
                )
                coeff = tl.sum(tl.where(n_offs == n, coeff_vec, 0.0), axis=0)
                out_vec += coeff * s_vec
            tl.store(out_ptr + tok * hidden_size + h, out_vec, mask=m)


@triton.jit(do_not_specialize=_FWD_NO_SPECIALIZE)
def _block_residual_fwd_multi_kernel(
    block_ptr,
    partial_ptr,
    queries_ptr,
    out_ptr,
    rstd_ptr,
    weights_ptr,
    stride_b_tok,
    stride_b_blk,
    stride_p_tok,
    num_tokens,
    num_blocks,
    num_states,
    hidden_size,
    eps,
    scale,
    NUM_QUERIES: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    H_TAIL: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= num_tokens:
        return
    q_offs = tl.arange(0, BLOCK_Q)
    q_mask = q_offs < NUM_QUERIES
    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < num_states

    rstd_vec = tl.zeros((BLOCK_N,), dtype=tl.float32)
    logit_mat = tl.full((BLOCK_N, BLOCK_Q), -float("inf"), dtype=tl.float32)

    if SINGLE_TILE:
        h_offs = tl.arange(0, BLOCK_H)
        if HAS_TAIL:
            h_mask, h_other = None, None
            t_offs = BLOCK_H + tl.arange(0, H_TAIL)
            t_mask = t_offs < hidden_size
            q_mat = tl.load(
                queries_ptr + q_offs[:, None] * hidden_size + h_offs[None, :],
                mask=q_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            q_t = tl.load(
                queries_ptr + q_offs[:, None] * hidden_size + t_offs[None, :],
                mask=q_mask[:, None] & t_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            h_mask, h_other = h_offs < hidden_size, 0.0
            q_mat = tl.load(
                queries_ptr + q_offs[:, None] * hidden_size + h_offs[None, :],
                mask=q_mask[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)

    for n in range(num_blocks):
        s_base = block_ptr + tok * stride_b_tok + n * stride_b_blk
        if SINGLE_TILE:
            s_vec = tl.load(s_base + h_offs, mask=h_mask, other=h_other).to(tl.float32)
            if HAS_TAIL:
                s_t = tl.load(s_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
            sq_sum = tl.sum(s_vec * s_vec, axis=0)
            dot_raw = tl.sum(q_mat * s_vec[None, :], axis=1)
            if HAS_TAIL:
                sq_sum += tl.sum(s_t * s_t, axis=0)
                dot_raw += tl.sum(q_t * s_t[None, :], axis=1)
        else:
            sq_sum = tl.full((), 0.0, dtype=tl.float32)
            dot_raw = tl.zeros((BLOCK_Q,), dtype=tl.float32)
            for start in range(0, hidden_size, BLOCK_H):
                h = start + tl.arange(0, BLOCK_H)
                m = h < hidden_size
                s_vec = tl.load(s_base + h, mask=m, other=0.0).to(tl.float32)
                sq_sum += tl.sum(s_vec * s_vec, axis=0)
                q_tile = tl.load(
                    queries_ptr + q_offs[:, None] * hidden_size + h[None, :],
                    mask=q_mask[:, None] & m[None, :],
                    other=0.0,
                ).to(tl.float32)
                dot_raw += tl.sum(q_tile * s_vec[None, :], axis=1)
        rstd = tl.rsqrt(sq_sum / hidden_size + eps)
        logits = dot_raw * (rstd * scale)
        rstd_vec = tl.where(n_offs == n, rstd, rstd_vec)
        logit_mat = tl.where(n_offs[:, None] == n, logits[None, :], logit_mat)

    p_base = partial_ptr + tok * stride_p_tok
    if SINGLE_TILE:
        p_vec = tl.load(p_base + h_offs, mask=h_mask, other=h_other).to(tl.float32)
        if HAS_TAIL:
            p_t = tl.load(p_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
        p_sq = tl.sum(p_vec * p_vec, axis=0)
        p_dot = tl.sum(q_mat * p_vec[None, :], axis=1)
        if HAS_TAIL:
            p_sq += tl.sum(p_t * p_t, axis=0)
            p_dot += tl.sum(q_t * p_t[None, :], axis=1)
    else:
        p_sq = tl.full((), 0.0, dtype=tl.float32)
        p_dot = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        for start in range(0, hidden_size, BLOCK_H):
            h = start + tl.arange(0, BLOCK_H)
            m = h < hidden_size
            p_tile = tl.load(p_base + h, mask=m, other=0.0).to(tl.float32)
            p_sq += tl.sum(p_tile * p_tile, axis=0)
            q_tile = tl.load(
                queries_ptr + q_offs[:, None] * hidden_size + h[None, :],
                mask=q_mask[:, None] & m[None, :],
                other=0.0,
            ).to(tl.float32)
            p_dot += tl.sum(q_tile * p_tile[None, :], axis=1)
    p_rstd = tl.rsqrt(p_sq / hidden_size + eps)
    p_logits = p_dot * (p_rstd * scale)
    rstd_vec = tl.where(n_offs == num_blocks, p_rstd, rstd_vec)
    logit_mat = tl.where(n_offs[:, None] == num_blocks, p_logits[None, :], logit_mat)

    max_logits = tl.max(logit_mat, axis=0)
    ex = tl.where(n_mask[:, None] & q_mask[None, :], tl.exp(logit_mat - max_logits[None, :]), 0.0)
    exp_sum = tl.sum(ex, axis=0)
    w_mat = tl.where(n_mask[:, None] & q_mask[None, :], ex / tl.where(q_mask, exp_sum, 1.0)[None, :], 0.0)

    tl.store(rstd_ptr + tok * num_states + n_offs, rstd_vec, mask=n_mask)
    tl.store(
        weights_ptr + (tok * num_states + n_offs[:, None]) * NUM_QUERIES + q_offs[None, :],
        w_mat,
        mask=n_mask[:, None] & q_mask[None, :],
    )

    coeff_mat = w_mat * rstd_vec[:, None]
    p_coeff = tl.sum(tl.where(n_offs[:, None] == num_blocks, coeff_mat, 0.0), axis=0)

    if SINGLE_TILE:
        out_mat = p_coeff[:, None] * p_vec[None, :]
        if HAS_TAIL:
            out_t = p_coeff[:, None] * p_t[None, :]
        for n in range(num_blocks):
            s_base = block_ptr + tok * stride_b_tok + n * stride_b_blk
            s_vec = tl.load(s_base + h_offs, mask=h_mask, other=h_other).to(tl.float32)
            if HAS_TAIL:
                s_t = tl.load(s_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
            c_vec = tl.sum(tl.where(n_offs[:, None] == n, coeff_mat, 0.0), axis=0)
            out_mat += c_vec[:, None] * s_vec[None, :]
            if HAS_TAIL:
                out_t += c_vec[:, None] * s_t[None, :]
        out_base = out_ptr + (tok * NUM_QUERIES + q_offs[:, None]) * hidden_size
        out_mask = q_mask[:, None] if HAS_TAIL else (q_mask[:, None] & h_mask[None, :])
        tl.store(out_base + h_offs[None, :], out_mat, mask=out_mask)
        if HAS_TAIL:
            tl.store(out_base + t_offs[None, :], out_t, mask=q_mask[:, None] & t_mask[None, :])
    else:
        for start in range(0, hidden_size, BLOCK_H):
            h = start + tl.arange(0, BLOCK_H)
            m = h < hidden_size
            p_tile = tl.load(p_base + h, mask=m, other=0.0).to(tl.float32)
            out_mat = p_coeff[:, None] * p_tile[None, :]
            for n in range(num_blocks):
                s_vec = tl.load(block_ptr + tok * stride_b_tok + n * stride_b_blk + h, mask=m, other=0.0).to(
                    tl.float32
                )
                c_vec = tl.sum(tl.where(n_offs[:, None] == n, coeff_mat, 0.0), axis=0)
                out_mat += c_vec[:, None] * s_vec[None, :]
            tl.store(
                out_ptr + (tok * NUM_QUERIES + q_offs[:, None]) * hidden_size + h[None, :],
                out_mat,
                mask=q_mask[:, None] & m[None, :],
            )


@triton.jit(do_not_specialize=_BWD_NO_SPECIALIZE)
def _block_residual_bwd_q1_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    grad_out_ptr,
    rstd_ptr,
    weights_ptr,
    norm_w_ptr,
    out_rstd_ptr,
    dblock_ptr,
    dpartial_ptr,
    dz_rstd_ptr,
    stride_b_tok,
    stride_b_blk,
    stride_p_tok,
    stride_db_tok,
    stride_db_blk,
    stride_dp_tok,
    num_tokens,
    num_blocks,
    num_states,
    hidden_size,
    scale,
    WRITE_BLOCK: tl.constexpr,
    WRITE_PARTIAL: tl.constexpr,
    WRITE_DZ_RSTD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    H_TAIL: tl.constexpr,
    FUSED_NORM: tl.constexpr = False,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= num_tokens:
        return

    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < num_states
    rstd_vec = tl.load(rstd_ptr + tok * num_states + n_offs, mask=n_mask, other=0.0).to(tl.float32)
    w_vec = tl.load(weights_ptr + tok * num_states + n_offs, mask=n_mask, other=0.0).to(tl.float32)
    gs_vec = tl.zeros((BLOCK_N,), dtype=tl.float32)
    qs_vec = tl.zeros((BLOCK_N,), dtype=tl.float32)

    if SINGLE_TILE:
        h_offs = tl.arange(0, BLOCK_H)
        g_base = grad_out_ptr + tok * hidden_size
        if HAS_TAIL:
            h_mask = None
            h_other = None
            t_offs = BLOCK_H + tl.arange(0, H_TAIL)
            t_mask = t_offs < hidden_size
        else:
            h_mask = h_offs < hidden_size
            h_other = 0.0
        q_vec = tl.load(query_ptr + h_offs, mask=h_mask, other=h_other).to(tl.float32)
        if HAS_TAIL:
            q_t = tl.load(query_ptr + t_offs, mask=t_mask, other=0.0).to(tl.float32)
        if FUSED_NORM:
            coeff_vec = w_vec * rstd_vec
            y_vec = tl.zeros((BLOCK_H,), dtype=tl.float32)
            if HAS_TAIL:
                y_t = tl.zeros((H_TAIL,), dtype=tl.float32)
        else:
            g_vec = tl.load(g_base + h_offs, mask=h_mask, other=h_other).to(tl.float32)
            if HAS_TAIL:
                g_t = tl.load(g_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)

    for n in range(num_blocks):
        s_base = block_ptr + tok * stride_b_tok + n * stride_b_blk
        if SINGLE_TILE:
            s_vec = tl.load(s_base + h_offs, mask=h_mask, other=h_other).to(tl.float32)
            if HAS_TAIL:
                s_t = tl.load(s_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
            qs = tl.sum(q_vec * s_vec, axis=0)
            if FUSED_NORM:
                coeff = tl.sum(tl.where(n_offs == n, coeff_vec, 0.0), axis=0)
                y_vec += coeff * s_vec
                if HAS_TAIL:
                    y_t += coeff * s_t
                    qs += tl.sum(q_t * s_t, axis=0)
            else:
                gs = tl.sum(g_vec * s_vec, axis=0)
                if HAS_TAIL:
                    gs += tl.sum(g_t * s_t, axis=0)
                    qs += tl.sum(q_t * s_t, axis=0)
                gs_vec = tl.where(n_offs == n, gs, gs_vec)
        else:
            gs = tl.full((), 0.0, dtype=tl.float32)
            qs = tl.full((), 0.0, dtype=tl.float32)
            for start in range(0, hidden_size, BLOCK_H):
                h = start + tl.arange(0, BLOCK_H)
                m = h < hidden_size
                s_vec = tl.load(s_base + h, mask=m, other=0.0).to(tl.float32)
                q_tile = tl.load(query_ptr + h, mask=m, other=0.0).to(tl.float32)
                g_tile = tl.load(grad_out_ptr + tok * hidden_size + h, mask=m, other=0.0).to(tl.float32)
                gs += tl.sum(g_tile * s_vec, axis=0)
                qs += tl.sum(q_tile * s_vec, axis=0)
            gs_vec = tl.where(n_offs == n, gs, gs_vec)
        qs_vec = tl.where(n_offs == n, qs, qs_vec)

    p_base = partial_ptr + tok * stride_p_tok
    if SINGLE_TILE:
        p_vec = tl.load(p_base + h_offs, mask=h_mask, other=h_other).to(tl.float32)
        if HAS_TAIL:
            p_t = tl.load(p_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
        p_qs = tl.sum(q_vec * p_vec, axis=0)
        if FUSED_NORM:
            p_coeff = tl.sum(tl.where(n_offs == num_blocks, coeff_vec, 0.0), axis=0)
            y_vec += p_coeff * p_vec
            if HAS_TAIL:
                y_t += p_coeff * p_t
                p_qs += tl.sum(q_t * p_t, axis=0)
            out_rstd = tl.load(out_rstd_ptr + tok).to(tl.float32)
            gw_vec = tl.load(g_base + h_offs, mask=h_mask, other=h_other).to(tl.float32) * tl.load(
                norm_w_ptr + h_offs, mask=h_mask, other=h_other
            ).to(tl.float32)
            dot_gwy = tl.sum(gw_vec * y_vec, axis=0)
            if HAS_TAIL:
                gw_t = tl.load(g_base + t_offs, mask=t_mask, other=0.0).to(tl.float32) * tl.load(
                    norm_w_ptr + t_offs, mask=t_mask, other=0.0
                ).to(tl.float32)
                dot_gwy += tl.sum(gw_t * y_t, axis=0)
            c_norm = (out_rstd * out_rstd / hidden_size) * dot_gwy
            g_vec = out_rstd * (gw_vec - c_norm * y_vec)
            if HAS_TAIL:
                g_t = out_rstd * (gw_t - c_norm * y_t)
            for n in range(num_blocks):
                s_base = block_ptr + tok * stride_b_tok + n * stride_b_blk
                s_vec = tl.load(s_base + h_offs, mask=h_mask, other=h_other).to(tl.float32)
                gs = tl.sum(g_vec * s_vec, axis=0)
                if HAS_TAIL:
                    s_t = tl.load(s_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
                    gs += tl.sum(g_t * s_t, axis=0)
                gs_vec = tl.where(n_offs == n, gs, gs_vec)
            p_gs = tl.sum(g_vec * p_vec, axis=0)
            if HAS_TAIL:
                p_gs += tl.sum(g_t * p_t, axis=0)
            gs_vec = tl.where(n_offs == num_blocks, p_gs, gs_vec)
        else:
            p_gs = tl.sum(g_vec * p_vec, axis=0)
            if HAS_TAIL:
                p_gs += tl.sum(g_t * p_t, axis=0)
                p_qs += tl.sum(q_t * p_t, axis=0)
            gs_vec = tl.where(n_offs == num_blocks, p_gs, gs_vec)
    else:
        p_gs = tl.full((), 0.0, dtype=tl.float32)
        p_qs = tl.full((), 0.0, dtype=tl.float32)
        for start in range(0, hidden_size, BLOCK_H):
            h = start + tl.arange(0, BLOCK_H)
            m = h < hidden_size
            p_tile = tl.load(p_base + h, mask=m, other=0.0).to(tl.float32)
            q_tile = tl.load(query_ptr + h, mask=m, other=0.0).to(tl.float32)
            g_tile = tl.load(grad_out_ptr + tok * hidden_size + h, mask=m, other=0.0).to(tl.float32)
            p_gs += tl.sum(g_tile * p_tile, axis=0)
            p_qs += tl.sum(q_tile * p_tile, axis=0)
        gs_vec = tl.where(n_offs == num_blocks, p_gs, gs_vec)
    qs_vec = tl.where(n_offs == num_blocks, p_qs, qs_vec)

    dw_vec = rstd_vec * gs_vec
    w_dw_sum = tl.sum(tl.where(n_mask, w_vec * dw_vec, 0.0), axis=0)
    dz_vec = tl.where((num_states == 1) | (~n_mask), 0.0, w_vec * (dw_vec - w_dw_sum))
    alpha_dz_vec = scale * dz_vec
    if WRITE_DZ_RSTD:
        tl.store(dz_rstd_ptr + tok * num_states + n_offs, alpha_dz_vec * rstd_vec, mask=n_mask)

    inv_h = 1.0 / hidden_size
    c_vec = (rstd_vec * rstd_vec * inv_h) * (w_vec * gs_vec + alpha_dz_vec * qs_vec)

    if WRITE_BLOCK:
        for n in range(num_blocks):
            rstd = tl.sum(tl.where(n_offs == n, rstd_vec, 0.0), axis=0)
            w = tl.sum(tl.where(n_offs == n, w_vec, 0.0), axis=0)
            alpha_dz = tl.sum(tl.where(n_offs == n, alpha_dz_vec, 0.0), axis=0)
            c_n = tl.sum(tl.where(n_offs == n, c_vec, 0.0), axis=0)
            s_base = block_ptr + tok * stride_b_tok + n * stride_b_blk
            ds_base = dblock_ptr + tok * stride_db_tok + n * stride_db_blk
            if SINGLE_TILE:
                s_vec = tl.load(s_base + h_offs, mask=h_mask, other=h_other).to(tl.float32)
                tl.store(ds_base + h_offs, rstd * (w * g_vec + alpha_dz * q_vec - c_n * s_vec), mask=h_mask)
                if HAS_TAIL:
                    s_t = tl.load(s_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
                    tl.store(ds_base + t_offs, rstd * (w * g_t + alpha_dz * q_t - c_n * s_t), mask=t_mask)
            else:
                for start in range(0, hidden_size, BLOCK_H):
                    h = start + tl.arange(0, BLOCK_H)
                    m = h < hidden_size
                    s_vec = tl.load(s_base + h, mask=m, other=0.0).to(tl.float32)
                    q_tile = tl.load(query_ptr + h, mask=m, other=0.0).to(tl.float32)
                    g_tile = tl.load(grad_out_ptr + tok * hidden_size + h, mask=m, other=0.0).to(tl.float32)
                    tl.store(ds_base + h, rstd * (w * g_tile + alpha_dz * q_tile - c_n * s_vec), mask=m)

    if WRITE_PARTIAL:
        p_rstd = tl.sum(tl.where(n_offs == num_blocks, rstd_vec, 0.0), axis=0)
        p_w = tl.sum(tl.where(n_offs == num_blocks, w_vec, 0.0), axis=0)
        p_alpha_dz = tl.sum(tl.where(n_offs == num_blocks, alpha_dz_vec, 0.0), axis=0)
        p_c = tl.sum(tl.where(n_offs == num_blocks, c_vec, 0.0), axis=0)
        dp_base = dpartial_ptr + tok * stride_dp_tok
        if SINGLE_TILE:
            tl.store(dp_base + h_offs, p_rstd * (p_w * g_vec + p_alpha_dz * q_vec - p_c * p_vec), mask=h_mask)
            if HAS_TAIL:
                tl.store(dp_base + t_offs, p_rstd * (p_w * g_t + p_alpha_dz * q_t - p_c * p_t), mask=t_mask)
        else:
            for start in range(0, hidden_size, BLOCK_H):
                h = start + tl.arange(0, BLOCK_H)
                m = h < hidden_size
                p_tile = tl.load(p_base + h, mask=m, other=0.0).to(tl.float32)
                q_tile = tl.load(query_ptr + h, mask=m, other=0.0).to(tl.float32)
                g_tile = tl.load(grad_out_ptr + tok * hidden_size + h, mask=m, other=0.0).to(tl.float32)
                tl.store(dp_base + h, p_rstd * (p_w * g_tile + p_alpha_dz * q_tile - p_c * p_tile), mask=m)


@triton.jit(do_not_specialize=_BWD_NO_SPECIALIZE)
def _block_residual_bwd_multi_kernel(
    block_ptr,
    partial_ptr,
    queries_ptr,
    grad_out_ptr,
    rstd_ptr,
    weights_ptr,
    dblock_ptr,
    dpartial_ptr,
    dz_rstd_ptr,
    stride_b_tok,
    stride_b_blk,
    stride_p_tok,
    stride_db_tok,
    stride_db_blk,
    stride_dp_tok,
    num_tokens,
    num_blocks,
    num_states,
    hidden_size,
    scale,
    NUM_QUERIES: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    WRITE_BLOCK: tl.constexpr,
    WRITE_PARTIAL: tl.constexpr,
    WRITE_DZ_RSTD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    HAS_TAIL: tl.constexpr,
    H_TAIL: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    if tok >= num_tokens:
        return
    q_offs = tl.arange(0, BLOCK_Q)
    q_mask = q_offs < NUM_QUERIES
    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < num_states
    nq_mask = n_mask[:, None] & q_mask[None, :]

    rstd_vec = tl.load(rstd_ptr + tok * num_states + n_offs, mask=n_mask, other=0.0).to(tl.float32)
    w_mat = tl.load(
        weights_ptr + (tok * num_states + n_offs[:, None]) * NUM_QUERIES + q_offs[None, :],
        mask=nq_mask,
        other=0.0,
    ).to(tl.float32)
    gs_mat = tl.zeros((BLOCK_N, BLOCK_Q), dtype=tl.float32)
    qs_mat = tl.zeros((BLOCK_N, BLOCK_Q), dtype=tl.float32)

    if SINGLE_TILE:
        h_offs = tl.arange(0, BLOCK_H)
        g_row_base = grad_out_ptr + (tok * NUM_QUERIES + q_offs[:, None]) * hidden_size
        q_row_base = queries_ptr + q_offs[:, None] * hidden_size
        if HAS_TAIL:
            h_mask, h_other = None, None
            t_offs = BLOCK_H + tl.arange(0, H_TAIL)
            t_mask = t_offs < hidden_size
            q_mat = tl.load(q_row_base + h_offs[None, :], mask=q_mask[:, None], other=0.0).to(tl.float32)
            g_mat = tl.load(g_row_base + h_offs[None, :], mask=q_mask[:, None], other=0.0).to(tl.float32)
            q_t = tl.load(q_row_base + t_offs[None, :], mask=q_mask[:, None] & t_mask[None, :], other=0.0).to(
                tl.float32
            )
            g_t = tl.load(g_row_base + t_offs[None, :], mask=q_mask[:, None] & t_mask[None, :], other=0.0).to(
                tl.float32
            )
        else:
            h_mask, h_other = h_offs < hidden_size, 0.0
            qh_mask = q_mask[:, None] & h_mask[None, :]
            q_mat = tl.load(q_row_base + h_offs[None, :], mask=qh_mask, other=0.0).to(tl.float32)
            g_mat = tl.load(g_row_base + h_offs[None, :], mask=qh_mask, other=0.0).to(tl.float32)

    for n in range(num_blocks):
        s_base = block_ptr + tok * stride_b_tok + n * stride_b_blk
        if SINGLE_TILE:
            s_vec = tl.load(s_base + h_offs, mask=h_mask, other=h_other).to(tl.float32)
            if HAS_TAIL:
                s_t = tl.load(s_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
            gs = tl.sum(g_mat * s_vec[None, :], axis=1)
            qs = tl.sum(q_mat * s_vec[None, :], axis=1)
            if HAS_TAIL:
                gs += tl.sum(g_t * s_t[None, :], axis=1)
                qs += tl.sum(q_t * s_t[None, :], axis=1)
        else:
            gs = tl.zeros((BLOCK_Q,), dtype=tl.float32)
            qs = tl.zeros((BLOCK_Q,), dtype=tl.float32)
            for start in range(0, hidden_size, BLOCK_H):
                h = start + tl.arange(0, BLOCK_H)
                m = h < hidden_size
                s_vec = tl.load(s_base + h, mask=m, other=0.0).to(tl.float32)
                q_tile = tl.load(
                    queries_ptr + q_offs[:, None] * hidden_size + h[None, :],
                    mask=q_mask[:, None] & m[None, :],
                    other=0.0,
                ).to(tl.float32)
                g_tile = tl.load(
                    grad_out_ptr + (tok * NUM_QUERIES + q_offs[:, None]) * hidden_size + h[None, :],
                    mask=q_mask[:, None] & m[None, :],
                    other=0.0,
                ).to(tl.float32)
                gs += tl.sum(g_tile * s_vec[None, :], axis=1)
                qs += tl.sum(q_tile * s_vec[None, :], axis=1)
        gs_mat = tl.where(n_offs[:, None] == n, gs[None, :], gs_mat)
        qs_mat = tl.where(n_offs[:, None] == n, qs[None, :], qs_mat)

    p_base = partial_ptr + tok * stride_p_tok
    if SINGLE_TILE:
        p_vec = tl.load(p_base + h_offs, mask=h_mask, other=h_other).to(tl.float32)
        if HAS_TAIL:
            p_t = tl.load(p_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
        p_gs = tl.sum(g_mat * p_vec[None, :], axis=1)
        p_qs = tl.sum(q_mat * p_vec[None, :], axis=1)
        if HAS_TAIL:
            p_gs += tl.sum(g_t * p_t[None, :], axis=1)
            p_qs += tl.sum(q_t * p_t[None, :], axis=1)
    else:
        p_gs = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        p_qs = tl.zeros((BLOCK_Q,), dtype=tl.float32)
        for start in range(0, hidden_size, BLOCK_H):
            h = start + tl.arange(0, BLOCK_H)
            m = h < hidden_size
            p_tile = tl.load(p_base + h, mask=m, other=0.0).to(tl.float32)
            q_tile = tl.load(
                queries_ptr + q_offs[:, None] * hidden_size + h[None, :],
                mask=q_mask[:, None] & m[None, :],
                other=0.0,
            ).to(tl.float32)
            g_tile = tl.load(
                grad_out_ptr + (tok * NUM_QUERIES + q_offs[:, None]) * hidden_size + h[None, :],
                mask=q_mask[:, None] & m[None, :],
                other=0.0,
            ).to(tl.float32)
            p_gs += tl.sum(g_tile * p_tile[None, :], axis=1)
            p_qs += tl.sum(q_tile * p_tile[None, :], axis=1)
    gs_mat = tl.where(n_offs[:, None] == num_blocks, p_gs[None, :], gs_mat)
    qs_mat = tl.where(n_offs[:, None] == num_blocks, p_qs[None, :], qs_mat)

    dw_mat = rstd_vec[:, None] * gs_mat
    w_dw_sum = tl.sum(tl.where(nq_mask, w_mat * dw_mat, 0.0), axis=0)
    dz_mat = tl.where((num_states == 1) | (~nq_mask), 0.0, w_mat * (dw_mat - w_dw_sum[None, :]))
    alpha_dz_mat = scale * dz_mat
    if WRITE_DZ_RSTD:
        tl.store(
            dz_rstd_ptr + (tok * num_states + n_offs[:, None]) * NUM_QUERIES + q_offs[None, :],
            alpha_dz_mat * rstd_vec[:, None],
            mask=nq_mask,
        )

    inv_h = 1.0 / hidden_size
    c_vec = (rstd_vec * rstd_vec * inv_h) * tl.sum(
        tl.where(nq_mask, w_mat * gs_mat + alpha_dz_mat * qs_mat, 0.0), axis=1
    )

    if WRITE_BLOCK:
        for n in range(num_blocks):
            rstd = tl.sum(tl.where(n_offs == n, rstd_vec, 0.0), axis=0)
            c_n = tl.sum(tl.where(n_offs == n, c_vec, 0.0), axis=0)
            w = tl.sum(tl.where(n_offs[:, None] == n, w_mat, 0.0), axis=0)
            alpha_dz = tl.sum(tl.where(n_offs[:, None] == n, alpha_dz_mat, 0.0), axis=0)
            s_base = block_ptr + tok * stride_b_tok + n * stride_b_blk
            ds_base = dblock_ptr + tok * stride_db_tok + n * stride_db_blk
            if SINGLE_TILE:
                s_vec = tl.load(s_base + h_offs, mask=h_mask, other=h_other).to(tl.float32)
                d_s_hat = tl.sum(w[:, None] * g_mat + alpha_dz[:, None] * q_mat, axis=0)
                tl.store(ds_base + h_offs, rstd * (d_s_hat - c_n * s_vec), mask=h_mask)
                if HAS_TAIL:
                    s_t = tl.load(s_base + t_offs, mask=t_mask, other=0.0).to(tl.float32)
                    d_st = tl.sum(w[:, None] * g_t + alpha_dz[:, None] * q_t, axis=0)
                    tl.store(ds_base + t_offs, rstd * (d_st - c_n * s_t), mask=t_mask)
            else:
                for start in range(0, hidden_size, BLOCK_H):
                    h = start + tl.arange(0, BLOCK_H)
                    m = h < hidden_size
                    s_vec = tl.load(s_base + h, mask=m, other=0.0).to(tl.float32)
                    q_tile = tl.load(
                        queries_ptr + q_offs[:, None] * hidden_size + h[None, :],
                        mask=q_mask[:, None] & m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    g_tile = tl.load(
                        grad_out_ptr + (tok * NUM_QUERIES + q_offs[:, None]) * hidden_size + h[None, :],
                        mask=q_mask[:, None] & m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    d_s_hat = tl.sum(w[:, None] * g_tile + alpha_dz[:, None] * q_tile, axis=0)
                    tl.store(ds_base + h, rstd * (d_s_hat - c_n * s_vec), mask=m)

    if WRITE_PARTIAL:
        p_rstd = tl.sum(tl.where(n_offs == num_blocks, rstd_vec, 0.0), axis=0)
        p_c = tl.sum(tl.where(n_offs == num_blocks, c_vec, 0.0), axis=0)
        p_w = tl.sum(tl.where(n_offs[:, None] == num_blocks, w_mat, 0.0), axis=0)
        p_alpha_dz = tl.sum(tl.where(n_offs[:, None] == num_blocks, alpha_dz_mat, 0.0), axis=0)
        dp_base = dpartial_ptr + tok * stride_dp_tok
        if SINGLE_TILE:
            d_p_hat = tl.sum(p_w[:, None] * g_mat + p_alpha_dz[:, None] * q_mat, axis=0)
            tl.store(dp_base + h_offs, p_rstd * (d_p_hat - p_c * p_vec), mask=h_mask)
            if HAS_TAIL:
                d_pt = tl.sum(p_w[:, None] * g_t + p_alpha_dz[:, None] * q_t, axis=0)
                tl.store(dp_base + t_offs, p_rstd * (d_pt - p_c * p_t), mask=t_mask)
        else:
            for start in range(0, hidden_size, BLOCK_H):
                h = start + tl.arange(0, BLOCK_H)
                m = h < hidden_size
                p_tile = tl.load(p_base + h, mask=m, other=0.0).to(tl.float32)
                q_tile = tl.load(
                    queries_ptr + q_offs[:, None] * hidden_size + h[None, :],
                    mask=q_mask[:, None] & m[None, :],
                    other=0.0,
                ).to(tl.float32)
                g_tile = tl.load(
                    grad_out_ptr + (tok * NUM_QUERIES + q_offs[:, None]) * hidden_size + h[None, :],
                    mask=q_mask[:, None] & m[None, :],
                    other=0.0,
                ).to(tl.float32)
                d_p_hat = tl.sum(p_w[:, None] * g_tile + p_alpha_dz[:, None] * q_tile, axis=0)
                tl.store(dp_base + h, p_rstd * (d_p_hat - p_c * p_tile), mask=m)


def _flatten_states(block_states: torch.Tensor, partial: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = partial.shape[-1]
    num_blocks = block_states.shape[-2]
    num_tokens = partial.numel() // hidden if hidden else 0
    if block_states.is_contiguous():
        b_flat = block_states.view(num_tokens, num_blocks, hidden)
    elif block_states.stride(-1) == 1 and (
        block_states.ndim == 3
        or (
            block_states.ndim == 4
            and (
                block_states.shape[0] == 1 or block_states.stride(0) == block_states.shape[1] * block_states.stride(1)
            )
        )
    ):
        b_flat = torch.as_strided(
            block_states,
            (num_tokens, num_blocks, hidden),
            (block_states.stride(-3), block_states.stride(-2), 1),
        )
    else:
        b_flat = block_states.contiguous().view(num_tokens, num_blocks, hidden)
    p_flat = (
        partial.view(num_tokens, hidden) if partial.is_contiguous() else partial.contiguous().view(num_tokens, hidden)
    )
    return b_flat, p_flat


class _BlockResidualReadout(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float):
        orig_prefix = partial.shape[:-1]
        hidden = partial.shape[-1]
        num_blocks = block_states.shape[-2]
        num_states = num_blocks + 1
        q_2d = queries.float().contiguous().view(-1, hidden)
        num_queries = q_2d.shape[0]
        b_flat, p_flat = _flatten_states(block_states, partial)
        num_tokens = p_flat.shape[0]

        out = torch.empty((num_tokens, num_queries, hidden), device=partial.device, dtype=torch.float32)
        rstd = torch.empty((num_tokens, num_states), device=partial.device, dtype=torch.float32)
        weights = torch.empty((num_tokens, num_states, num_queries), device=partial.device, dtype=torch.float32)
        scale = hidden**-0.5

        if num_tokens > 0:
            block_h = _block_h(hidden, num_queries)
            block_n = _block_n(num_states)
            warps = _num_warps(block_h, num_queries)
            if num_queries == 1:
                split_dims = _split_h_dims(hidden) if block_residual_split_h_enabled(partial.device.index) else None
                if split_dims is not None:
                    block_h, h_tail = split_dims
                    single_tile, has_tail, warps = True, True, 4
                else:
                    h_tail, single_tile, has_tail = 64, hidden <= block_h, False
                _block_residual_fwd_q1_kernel[(num_tokens,)](
                    b_flat,
                    p_flat,
                    q_2d,
                    out,
                    rstd,
                    weights,
                    q_2d,
                    rstd,
                    b_flat.stride(0),
                    b_flat.stride(1),
                    p_flat.stride(0),
                    num_tokens,
                    num_blocks,
                    num_states,
                    hidden,
                    eps,
                    scale,
                    0.0,
                    BLOCK_N=block_n,
                    BLOCK_H=block_h,
                    SINGLE_TILE=single_tile,
                    HAS_TAIL=has_tail,
                    H_TAIL=h_tail,
                    FUSED_NORM=False,
                    num_warps=warps,
                )
            else:
                split_dims = (
                    _split_h_dims(hidden)
                    if num_queries <= 4 and block_residual_split_h_enabled(partial.device.index)
                    else None
                )
                if split_dims is not None:
                    block_h, h_tail = split_dims
                    single_tile, has_tail, warps = True, True, 8
                else:
                    h_tail, single_tile, has_tail = 64, False, False
                _block_residual_fwd_multi_kernel[(num_tokens,)](
                    b_flat,
                    p_flat,
                    q_2d,
                    out,
                    rstd,
                    weights,
                    b_flat.stride(0),
                    b_flat.stride(1),
                    p_flat.stride(0),
                    num_tokens,
                    num_blocks,
                    num_states,
                    hidden,
                    eps,
                    scale,
                    NUM_QUERIES=num_queries,
                    BLOCK_Q=_block_q(num_queries),
                    BLOCK_N=block_n,
                    BLOCK_H=block_h,
                    SINGLE_TILE=single_tile,
                    HAS_TAIL=has_tail,
                    H_TAIL=h_tail,
                    num_warps=warps,
                )

        ctx.save_for_backward(b_flat, p_flat, q_2d, rstd, weights)
        ctx.block_shape = block_states.shape
        ctx.partial_shape = partial.shape
        ctx.queries_shape = queries.shape
        ctx.queries_dtype = queries.dtype
        ctx.scale = scale
        return out.view(*orig_prefix, num_queries, hidden)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        b_flat, p_flat, q_2d, rstd, weights = ctx.saved_tensors
        num_tokens, num_blocks, hidden = b_flat.shape
        num_states = num_blocks + 1
        num_queries = q_2d.shape[0]
        needs_block, needs_partial, needs_queries = ctx.needs_input_grad[:3]

        dblock = (
            torch.empty((num_tokens, num_blocks, hidden), device=b_flat.device, dtype=b_flat.dtype)
            if needs_block and num_blocks > 0
            else b_flat.new_empty((num_tokens, 0, hidden))
        )
        dpartial = torch.empty_like(p_flat) if needs_partial else p_flat.new_empty(0)
        dz_rstd = (
            torch.empty((num_tokens, num_states, num_queries), device=p_flat.device, dtype=torch.float32)
            if needs_queries
            else rstd.new_empty(0)
        )

        if num_tokens > 0 and (needs_block or needs_partial or needs_queries):
            go = grad_out.contiguous().view(num_tokens, num_queries, hidden)
            block_h = _block_h(hidden, num_queries)
            block_n = _block_n(num_states)
            warps = _num_warps(block_h, num_queries)
            if num_queries == 1:
                split_dims = _split_h_dims(hidden) if block_residual_split_h_enabled(p_flat.device.index) else None
                if split_dims is not None:
                    block_h, h_tail = split_dims
                    single_tile, has_tail, warps = True, True, 4
                else:
                    h_tail, single_tile, has_tail = 64, hidden <= block_h, False
                _block_residual_bwd_q1_kernel[(num_tokens,)](
                    b_flat,
                    p_flat,
                    q_2d,
                    go,
                    rstd,
                    weights,
                    q_2d,
                    rstd,
                    dblock,
                    dpartial,
                    dz_rstd,
                    b_flat.stride(0),
                    b_flat.stride(1),
                    p_flat.stride(0),
                    dblock.stride(0),
                    dblock.stride(1),
                    dpartial.stride(0) if needs_partial else 0,
                    num_tokens,
                    num_blocks,
                    num_states,
                    hidden,
                    ctx.scale,
                    WRITE_BLOCK=needs_block and num_blocks > 0,
                    WRITE_PARTIAL=needs_partial,
                    WRITE_DZ_RSTD=needs_queries,
                    BLOCK_N=block_n,
                    BLOCK_H=block_h,
                    SINGLE_TILE=single_tile,
                    HAS_TAIL=has_tail,
                    H_TAIL=h_tail,
                    FUSED_NORM=False,
                    num_warps=warps,
                )
            else:
                split_dims = (
                    _split_h_dims(hidden)
                    if num_queries <= 4 and block_residual_split_h_enabled(p_flat.device.index)
                    else None
                )
                if split_dims is not None:
                    block_h, h_tail = split_dims
                    single_tile, has_tail, warps = True, True, 8
                else:
                    h_tail, single_tile, has_tail = 64, False, False
                _block_residual_bwd_multi_kernel[(num_tokens,)](
                    b_flat,
                    p_flat,
                    q_2d,
                    go,
                    rstd,
                    weights,
                    dblock,
                    dpartial,
                    dz_rstd,
                    b_flat.stride(0),
                    b_flat.stride(1),
                    p_flat.stride(0),
                    dblock.stride(0),
                    dblock.stride(1),
                    dpartial.stride(0) if needs_partial else 0,
                    num_tokens,
                    num_blocks,
                    num_states,
                    hidden,
                    ctx.scale,
                    NUM_QUERIES=num_queries,
                    BLOCK_Q=_block_q(num_queries),
                    WRITE_BLOCK=needs_block and num_blocks > 0,
                    WRITE_PARTIAL=needs_partial,
                    WRITE_DZ_RSTD=needs_queries,
                    BLOCK_N=block_n,
                    BLOCK_H=block_h,
                    SINGLE_TILE=single_tile,
                    HAS_TAIL=has_tail,
                    H_TAIL=h_tail,
                    num_warps=warps,
                )

        dqueries = None
        if needs_queries:
            if num_tokens == 0:
                dqueries = torch.zeros(ctx.queries_shape, device=q_2d.device, dtype=ctx.queries_dtype)
            else:
                dq = dz_rstd[:, num_blocks, :].t() @ p_flat.float()
                if num_blocks > 0:
                    dq = (
                        dq
                        + dz_rstd[:, :num_blocks, :].reshape(num_tokens * num_blocks, num_queries).t()
                        @ b_flat.reshape(num_tokens * num_blocks, hidden).float()
                    )
                dqueries = dq.view(ctx.queries_shape).to(ctx.queries_dtype)

        return (
            dblock.view(ctx.block_shape) if needs_block else None,
            dpartial.view(ctx.partial_shape) if needs_partial else None,
            dqueries,
            None,
        )


def _resolve_q1_tile(hidden: int, device_index: int | None) -> tuple[int, int, bool, bool, int]:
    split_dims = _split_h_dims(hidden) if block_residual_split_h_enabled(device_index) else None
    if split_dims is not None:
        block_h, h_tail = split_dims
        return block_h, h_tail, True, True, 4
    block_h = _block_h(hidden, 1)
    return block_h, 64, hidden <= block_h, False, _num_warps(block_h, 1)


class _BlockResidualReadoutRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial: torch.Tensor,
        query: torch.Tensor,
        norm_weight: torch.Tensor,
        br_eps: float,
        norm_eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        hidden = partial.shape[-1]
        num_blocks = block_states.shape[-2]
        num_states = num_blocks + 1
        b_flat, p_flat = _flatten_states(block_states, partial)
        q_2d = query.float().reshape(1, hidden).contiguous()
        nw = norm_weight.contiguous()
        num_tokens = p_flat.shape[0]

        out = torch.empty((num_tokens, hidden), device=partial.device, dtype=out_dtype)
        rstd = torch.empty((num_tokens, num_states), device=partial.device, dtype=torch.float32)
        weights = torch.empty((num_tokens, num_states, 1), device=partial.device, dtype=torch.float32)
        out_rstd = torch.empty((num_tokens,), device=partial.device, dtype=torch.float32)
        scale = hidden**-0.5

        if num_tokens > 0:
            block_h, h_tail, single_tile, has_tail, warps = _resolve_q1_tile(hidden, partial.device.index)
            _block_residual_fwd_q1_kernel[(num_tokens,)](
                b_flat,
                p_flat,
                q_2d,
                out,
                rstd,
                weights,
                nw,
                out_rstd,
                b_flat.stride(0),
                b_flat.stride(1),
                p_flat.stride(0),
                num_tokens,
                num_blocks,
                num_states,
                hidden,
                br_eps,
                scale,
                norm_eps,
                BLOCK_N=_block_n(num_states),
                BLOCK_H=block_h,
                SINGLE_TILE=single_tile,
                HAS_TAIL=has_tail,
                H_TAIL=h_tail,
                FUSED_NORM=True,
                num_warps=warps,
            )

        ctx.save_for_backward(b_flat, p_flat, q_2d, rstd, weights, nw, out_rstd)
        ctx.block_shape = block_states.shape
        ctx.partial_shape = partial.shape
        ctx.query_shape = query.shape
        ctx.query_dtype = query.dtype
        ctx.scale = scale
        return out.view(partial.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        needs_block, needs_partial, needs_query = ctx.needs_input_grad[:3]
        if not (needs_block or needs_partial or needs_query):
            return None, None, None, None, None, None, None

        b_flat, p_flat, q_2d, rstd, weights, nw, out_rstd = ctx.saved_tensors
        num_tokens, hidden = p_flat.shape
        num_blocks = b_flat.shape[1]
        num_states = num_blocks + 1
        go = grad_out.reshape(num_tokens, hidden).contiguous()

        dblock = (
            torch.empty((num_tokens, num_blocks, hidden), device=b_flat.device, dtype=b_flat.dtype)
            if needs_block
            else b_flat
        )
        dpartial = (
            torch.empty((num_tokens, hidden), device=p_flat.device, dtype=p_flat.dtype) if needs_partial else p_flat
        )
        dz_rstd = (
            torch.empty((num_tokens, num_states, 1), device=p_flat.device, dtype=torch.float32)
            if needs_query
            else rstd
        )

        if num_tokens > 0:
            block_h, h_tail, single_tile, has_tail, warps = _resolve_q1_tile(hidden, p_flat.device.index)
            _block_residual_bwd_q1_kernel[(num_tokens,)](
                b_flat,
                p_flat,
                q_2d,
                go,
                rstd,
                weights,
                nw,
                out_rstd,
                dblock,
                dpartial,
                dz_rstd,
                b_flat.stride(0),
                b_flat.stride(1),
                p_flat.stride(0),
                dblock.stride(0),
                dblock.stride(1),
                dpartial.stride(0) if needs_partial else 0,
                num_tokens,
                num_blocks,
                num_states,
                hidden,
                ctx.scale,
                WRITE_BLOCK=needs_block and num_blocks > 0,
                WRITE_PARTIAL=needs_partial,
                WRITE_DZ_RSTD=needs_query,
                BLOCK_N=_block_n(num_states),
                BLOCK_H=block_h,
                SINGLE_TILE=single_tile,
                HAS_TAIL=has_tail,
                H_TAIL=h_tail,
                FUSED_NORM=True,
                num_warps=warps,
            )

        dquery = None
        if needs_query:
            if num_tokens == 0:
                dquery = torch.zeros(ctx.query_shape, device=q_2d.device, dtype=ctx.query_dtype)
            else:
                dq = dz_rstd[:, num_blocks, :].t() @ p_flat.float()
                if num_blocks > 0:
                    dq = (
                        dq
                        + dz_rstd[:, :num_blocks, :].reshape(num_tokens * num_blocks, 1).t()
                        @ b_flat.reshape(num_tokens * num_blocks, hidden).float()
                    )
                dquery = dq.view(ctx.query_shape).to(ctx.query_dtype)

        return (
            dblock.view(ctx.block_shape) if needs_block else None,
            dpartial.view(ctx.partial_shape) if needs_partial else None,
            dquery,
            None,
            None,
            None,
            None,
        )


def block_residual_readout(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, *, eps: float
) -> torch.Tensor:
    """Streaming readout ``[B, S, Q, H]`` fp32 over unweighted-RMSNorm'd ``[block_states, partial]``."""
    num_queries = queries.numel() // partial_block_states.shape[-1]
    num_states = block_states.shape[-2] + 1
    if not partial_block_states.is_cuda or num_queries > _MAX_QUERIES or num_states > _MAX_STATES:
        stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
        hidden_size = normed.shape[-1]
        q = queries.float().view(-1, hidden_size)
        weights = (normed @ q.T * math.pow(hidden_size, -0.5)).softmax(dim=-2)
        return weights.transpose(-1, -2) @ normed
    return _BlockResidualReadout.apply(block_states, partial_block_states, queries, float(eps))


def block_residual_readout_rms_norm(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    query: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    br_eps: float,
    norm_eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused Q=1 BlockResidual readout + weighted RMSNorm + cast without materializing the fp32 intermediate."""
    hidden = partial_block_states.shape[-1]
    num_states = block_states.shape[-2] + 1
    if (
        block_residual_fused_norm_enabled()
        and partial_block_states.is_cuda
        and norm_weight.is_cuda
        and not norm_weight.requires_grad
        and query.numel() == hidden
        and num_states <= _MAX_STATES
        and hidden <= 4096
    ):
        return _BlockResidualReadoutRMSNorm.apply(
            block_states, partial_block_states, query, norm_weight, float(br_eps), float(norm_eps), out_dtype
        )
    y = block_residual_readout(block_states, partial_block_states, query, eps=br_eps)[..., 0, :]
    yf = y.float()
    return (yf * torch.rsqrt(yf.square().mean(-1, keepdim=True) + norm_eps) * norm_weight.float()).to(out_dtype)


def warm_block_residual_kernels(
    signatures: set[tuple[int, int]],
    *,
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
    max_states: int = 16,
) -> None:
    """Precompile forward and backward binaries for each ``(hidden_size, num_queries)`` signature at load."""
    block_n_values: list[int] = []
    n = 16
    while n <= min(_MAX_STATES, max(16, triton.next_power_of_2(max_states))):
        block_n_values.append(n)
        n *= 2
    fuse_norm = block_residual_fused_norm_enabled()
    for hidden_size, num_queries in sorted(signatures):
        for block_n in block_n_values:
            num_blocks = max(2, block_n - 1)
            for b_dtype in dtypes:
                for p_dtype in dtypes:
                    for train_q in (False, True):
                        blocks = torch.zeros(
                            (1, 2, num_blocks, hidden_size), device=device, dtype=b_dtype, requires_grad=True
                        )
                        partial = torch.zeros((1, 2, hidden_size), device=device, dtype=p_dtype, requires_grad=True)
                        queries = torch.zeros(
                            (num_queries, hidden_size), device=device, dtype=torch.float32, requires_grad=train_q
                        )
                        out = block_residual_readout(blocks, partial, queries, eps=1e-6)
                        inputs = (blocks, partial, queries) if train_q else (blocks, partial)
                        torch.autograd.grad(out.sum(), inputs)
                        if fuse_norm and num_queries == 1 and hidden_size <= 4096:
                            nw = torch.ones((hidden_size,), device=device, dtype=b_dtype)
                            out_n = block_residual_readout_rms_norm(
                                blocks, partial, queries, nw, br_eps=1e-6, norm_eps=1e-6, out_dtype=b_dtype
                            )
                            torch.autograd.grad(out_n.sum(), inputs)
