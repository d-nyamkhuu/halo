"""Fused Nemotron squared-ReLU MXFP8 Triton kernels, weight cache, and per-launch FFN with side-stream BF16 wgrad."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd import Function

from halo.kernels.grouped_mm import _materialize_grad_output, grouped_mm_grads
from halo.kernels.grouped_mm_split import _weight_gradient_stream
from halo.kernels.lowp.mxfp8_grouped_mm import (
    _WARPS_4,
    _alloc_varlen_m_out,
    _amax_nan,
    _cast_e4m3,
    _dev_idx,
    _e8m0_rceil_scale_inv,
    _min_rows_per_expert,
    _quack_mxfp8_2d3d,
    _resolve_cu_eids,
    _write_blocked_sf_u32,
    can_run_quack_mxfp8_device,
    quant_mxfp8_varlen_m,
    quant_mxfp8_weight_fwd,
)
from halo.kernels.lowp.quantization import WeightVersionCache
from halo.kernels.triton_fast_launch import launch_triton_fast

# Trainable fwd weight cache (1.03 B/param), invalidated on optimizer step (_version) or reshard/swap (data_ptr).
_mxfp8_weight_cache = WeightVersionCache()


def clear_nemotron_mxfp8_weight_cache() -> None:
    """Clear the Nemotron MXFP8 forward weight cache (intended for tests)."""
    _mxfp8_weight_cache._entries.clear()


def _get_weight_mxfp8_fwd(
    w: torch.Tensor, *, cacheable: bool, cache_dgrad: bool = False
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None]:
    """Return ``((q_fwd, sf_fwd), (q_dg, sf_dg) | None)`` keyed by ``(_version, data_ptr, shape, stride)``."""
    can_cache = cacheable and w.is_leaf and not w.is_inference()
    fingerprint = (w._version, w.data_ptr(), tuple(w.shape), tuple(w.stride()), cache_dgrad)
    if can_cache and (hit := _mxfp8_weight_cache.get(w, fingerprint)) is not None:
        return hit
    val = (
        quant_mxfp8_weight_fwd(w.detach(), emit_dgrad=True)
        if cache_dgrad
        else (quant_mxfp8_weight_fwd(w.detach()), None)
    )
    if can_cache:
        _mxfp8_weight_cache.put(w, fingerprint, val)
    return val


@triton.jit
def _quant_mxfp8_weight_dgrad_kernel(
    w_ptr, q_dg_ptr, sf_dg_u32_ptr, k_dim, n_dim, rk, rn, s_e, s_k, s_n, ROWS: tl.constexpr, COLS: tl.constexpr
):
    """In-place coalesced ``[E, K, N]`` weight cast along ``N`` (no transpose) for trainable MXFP8 dgrad."""
    e, k_tile, n_tile = tl.program_id(2).to(tl.int64), tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    k_idx, n_idx = k_tile * ROWS + tl.arange(0, ROWS), n_tile * COLS + tl.arange(0, COLS)
    kmask, nmask = k_idx < k_dim, n_idx < n_dim
    w = tl.load(
        w_ptr + e * s_e + k_idx[:, None].to(tl.int64) * s_k + n_idx[None, :].to(tl.int64) * s_n,
        mask=kmask[:, None] & nmask[None, :],
        other=0.0,
    ).to(tl.float32)
    w3 = tl.reshape(w, (ROWS, 4, 32))
    exp_u8, inv = _e8m0_rceil_scale_inv(_amax_nan(w3, 2))
    q = tl.reshape(_cast_e4m3(w3, inv[:, :, None]), (ROWS, COLS))
    tl.store(
        q_dg_ptr + e * k_dim * n_dim + k_idx[:, None].to(tl.int64) * n_dim + n_idx[None, :].to(tl.int64),
        q,
        mask=kmask[:, None] & nmask[None, :],
    )
    shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
    packed_u32 = tl.sum(exp_u8.to(tl.uint32) << shifts[None, :], axis=1)
    sf_u32_off = (((e * rk + (k_tile >> 2)) * rn + n_tile) * 32 + tl.arange(0, ROWS).to(tl.int64)) * 4 + (k_tile & 3)
    tl.store(sf_dg_u32_ptr + sf_u32_off, packed_u32, mask=kmask)


def quant_mxfp8_weight_dgrad(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[E, K, N]`` weight in-place along ``N`` into ``(q_dg [E, K, N] e4m3, sfb_dg e8m0)`` for dgrad."""
    num_experts, k_dim, n_dim = w.shape
    rk, rn = (k_dim + 127) // 128, (n_dim + 127) // 128
    q_dg = torch.empty((num_experts, k_dim, n_dim), device=w.device, dtype=torch.float8_e4m3fn)
    sf_dg_u8 = torch.zeros((num_experts, rk, rn, 32, 4, 4), device=w.device, dtype=torch.uint8)
    launch_triton_fast(
        _quant_mxfp8_weight_dgrad_kernel,
        (triton.cdiv(k_dim, 32), rn, num_experts),
        (w.dtype, k_dim, n_dim, 32, 128),
        (w, q_dg, sf_dg_u8.view(torch.uint32), k_dim, n_dim, rk, rn, *w.stride(), 32, 128),
        device_index=_dev_idx(w),
        kwargs=_WARPS_4,
    )
    return q_dg, sf_dg_u8.view(torch.float8_e8m0fnu)


@triton.jit(do_not_specialize=["n_rows"])
def _fused_squared_relu_mxfp8_fwd_kernel(
    x_ptr,
    cu_ptr,
    eids_ptr,
    q_ptr,
    sf_u32_ptr,
    bf16_out_ptr,
    n_rows,
    width,
    rk,
    EMIT_BF16: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    """Compute ``relu(x)^2`` (propagating NaN) and emit MXFP8 plus optional BF16 for BF16 wgrad."""
    pid = tl.program_id(0).to(tl.int64)
    c_tile = pid % rk
    r = (pid // rk) * ROWS + tl.arange(0, ROWS)
    c = c_tile * COLS + tl.arange(0, COLS)
    rmask, cmask = r < n_rows, c < width
    m = rmask[:, None] & cmask[None, :]
    x = tl.load(x_ptr + r[:, None] * width + c[None, :], mask=m, other=0.0).to(tl.float32)
    pos = tl.maximum(x, 0.0, propagate_nan=tl.PropagateNan.ALL)
    out = pos * pos
    if EMIT_BF16:
        tl.store(bf16_out_ptr + r[:, None] * width + c[None, :], out, mask=m)
    o3 = tl.reshape(out, (ROWS, 4, 32))
    exp_u8, inv = _e8m0_rceil_scale_inv(_amax_nan(o3, 2))
    tl.store(
        q_ptr + r[:, None] * width + c[None, :], tl.reshape(_cast_e4m3(o3, inv[:, :, None]), (ROWS, COLS)), mask=m
    )
    _write_blocked_sf_u32(sf_u32_ptr, exp_u8, r, cu_ptr, eids_ptr, c_tile, rk, rmask)


@triton.jit(do_not_specialize=["n_rows"])
def _fused_squared_relu_mxfp8_bwd_kernel(
    x_ptr,
    dout_ptr,
    cu_ptr,
    eids_ptr,
    q_dx_ptr,
    sf_u32_ptr,
    bf16_dx_ptr,
    n_rows,
    width,
    rk,
    EMIT_BF16: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    """Compute ``2 * relu(x) * dout`` (propagating NaN, +0 on non-positive x) and emit MXFP8 plus optional BF16."""
    pid = tl.program_id(0).to(tl.int64)
    c_tile = pid % rk
    r = (pid // rk) * ROWS + tl.arange(0, ROWS)
    c = c_tile * COLS + tl.arange(0, COLS)
    rmask, cmask = r < n_rows, c < width
    m = rmask[:, None] & cmask[None, :]
    x = tl.load(x_ptr + r[:, None] * width + c[None, :], mask=m, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + r[:, None] * width + c[None, :], mask=m, other=0.0).to(tl.float32)
    pos = tl.maximum(x, 0.0, propagate_nan=tl.PropagateNan.ALL)
    dx = tl.where(pos <= 0.0, 0.0, 2.0 * pos * dout)
    if EMIT_BF16:
        tl.store(bf16_dx_ptr + r[:, None] * width + c[None, :], dx, mask=m)
    dx3 = tl.reshape(dx, (ROWS, 4, 32))
    exp_u8, inv = _e8m0_rceil_scale_inv(_amax_nan(dx3, 2))
    tl.store(
        q_dx_ptr + r[:, None] * width + c[None, :], tl.reshape(_cast_e4m3(dx3, inv[:, :, None]), (ROWS, COLS)), mask=m
    )
    _write_blocked_sf_u32(sf_u32_ptr, exp_u8, r, cu_ptr, eids_ptr, c_tile, rk, rmask)


def fused_squared_relu_mxfp8_fwd(
    raw_up: torch.Tensor, cu_seqlens: torch.Tensor, sorted_expert_ids: torch.Tensor, *, emit_bf16: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused Nemotron ``relu(x)^2`` forward emitting MXFP8 ``(q, sfa, optional bf16)``."""
    n_rows, width = raw_up.shape
    q, sf_u8, rk = _alloc_varlen_m_out(raw_up.device, n_rows, width, cu_seqlens)
    bf16_out = torch.empty_like(raw_up) if emit_bf16 else None
    if n_rows > 0:
        args = (
            raw_up,
            cu_seqlens,
            sorted_expert_ids,
            q,
            sf_u8.view(torch.uint32),
            bf16_out if emit_bf16 else raw_up,
            n_rows,
            width,
            rk,
            emit_bf16,
            32,
            128,
        )
        launch_triton_fast(
            _fused_squared_relu_mxfp8_fwd_kernel,
            (rk * triton.cdiv(n_rows, 32),),
            (raw_up.dtype, sorted_expert_ids.dtype, emit_bf16, width, 32, 128),
            args,
            device_index=_dev_idx(raw_up),
            kwargs=_WARPS_4,
        )
    return q, sf_u8.view(torch.float8_e8m0fnu), bf16_out


def fused_squared_relu_mxfp8_bwd(
    raw_up: torch.Tensor,
    grad_post: torch.Tensor,
    cu_seqlens: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    *,
    emit_bf16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused Nemotron ``2 * relu(x) * dout`` backward emitting MXFP8 ``(q_dx, sfa, optional bf16)``."""
    n_rows, width = raw_up.shape
    q_dx, sf_u8, rk = _alloc_varlen_m_out(raw_up.device, n_rows, width, cu_seqlens)
    bf16_dx = torch.empty_like(raw_up) if emit_bf16 else None
    if n_rows > 0:
        args = (
            raw_up,
            grad_post,
            cu_seqlens,
            sorted_expert_ids,
            q_dx,
            sf_u8.view(torch.uint32),
            bf16_dx if emit_bf16 else raw_up,
            n_rows,
            width,
            rk,
            emit_bf16,
            32,
            128,
        )
        launch_triton_fast(
            _fused_squared_relu_mxfp8_bwd_kernel,
            (rk * triton.cdiv(n_rows, 32),),
            (raw_up.dtype, grad_post.dtype, sorted_expert_ids.dtype, emit_bf16, width, 32, 128),
            args,
            device_index=_dev_idx(raw_up),
            kwargs=_WARPS_4,
        )
    return q_dx, sf_u8.view(torch.float8_e8m0fnu), bf16_dx


def can_run_nemotron_mxfp8_launch(
    w_up: torch.Tensor, w_down: torch.Tensor, expected_m_per_expert: int, *, weight_cacheable: bool = True
) -> bool:
    """Deterministic per-launch gate for Nemotron squared-ReLU MXFP8 FFN."""
    if w_up.ndim != 3 or w_down.ndim != 3 or w_up.dtype != torch.bfloat16 or w_down.dtype != torch.bfloat16:
        return False
    if w_down.shape[1] % 32 != 0 or w_down.shape[2] % 32 != 0:
        return False
    frozen = not w_up.requires_grad and not w_down.requires_grad
    if not can_run_quack_mxfp8_device(
        w_up.device, k_dim=w_up.shape[1], n_dim=w_up.shape[2], frozen_weight=frozen, weight_cacheable=weight_cacheable
    ):
        return False
    return expected_m_per_expert >= _min_rows_per_expert(
        _dev_idx(w_up), k_dim=w_up.shape[1], n_dim=w_up.shape[2], frozen_weight=frozen
    )


def _bf16_wgrad(
    mat_a: torch.Tensor, grad_out: torch.Tensor, offs: torch.Tensor, cu: torch.Tensor, ep_size: int
) -> torch.Tensor:
    return grouped_mm_grads(mat_a, None, grad_out, offs, False, True, cu_seqlens=cu, ep_size=ep_size)[1]


class _QuackNemotronMXFP8FFN(Function):
    """Fused Nemotron FFN: MXFP8 up_proj -> fused relu^2->MXFP8 -> MXFP8 down_proj with BF16 split-stream wgrad."""

    @staticmethod
    def forward(
        ctx, x, w_up, w_down, offs, sorted_expert_ids, ep_size: int, weight_cacheable: bool, overlap_weight_grad: bool
    ):
        offs, cu, eids = _resolve_cu_eids(offs, sorted_expert_ids)
        frozen_up, frozen_dn = not w_up.requires_grad, not w_down.requires_grad
        (wup_fq, wup_fs), wup_dg = _get_weight_mxfp8_fwd(w_up, cacheable=weight_cacheable, cache_dgrad=frozen_up)
        (wdn_fq, wdn_fs), wdn_dg = _get_weight_mxfp8_fwd(w_down, cacheable=weight_cacheable, cache_dgrad=frozen_dn)

        x_q, x_sf = quant_mxfp8_varlen_m(x, cu, eids)
        raw_up = _quack_mxfp8_2d3d(x_q, x_sf, wup_fq, wup_fs, cu, frozen=frozen_up)
        del x_q, x_sf

        post_q, post_sf, post_bf16 = fused_squared_relu_mxfp8_fwd(raw_up, cu, eids, emit_bf16=ctx.needs_input_grad[2])
        out = _quack_mxfp8_2d3d(post_q, post_sf, wdn_fq, wdn_fs, cu, frozen=frozen_dn)
        del post_q, post_sf

        ctx.ep_size, ctx.overlap_weight_grad = ep_size, overlap_weight_grad
        ctx.wup_dg = wup_dg if ctx.needs_input_grad[0] else None
        ctx.wdn_dg = wdn_dg if (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) else None
        ctx.save_for_backward(
            x if ctx.needs_input_grad[1] else None,
            w_up if (ctx.needs_input_grad[0] and wup_dg is None) else None,
            w_down if ((ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) and wdn_dg is None) else None,
            raw_up if (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]) else None,
            post_bf16,
            offs,
            cu,
            eids,
        )
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, w_up, w_down, raw_up, post_bf16, offs, cu, eids = ctx.saved_tensors
        grad_out = _materialize_grad_output(grad_output)
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()

        need_dx, need_dw_up, need_dw_dn = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        need_d_raw = need_dx or need_dw_up
        use_side = ctx.overlap_weight_grad and grad_out.is_cuda and (need_dw_dn or need_dw_up) and need_d_raw
        main_stream = torch.cuda.current_stream(grad_out.device) if use_side else None
        side_stream = _weight_gradient_stream(grad_out.device) if use_side else None

        grad_w_dn = grad_x = grad_w_up = None
        if need_dw_dn and side_stream is not None:
            side_stream.wait_stream(main_stream)
            for t in (post_bf16, grad_out, offs, cu):
                t.record_stream(side_stream)
            with torch.cuda.stream(side_stream):
                grad_w_dn = _bf16_wgrad(post_bf16, grad_out, offs, cu, ctx.ep_size)

        if need_d_raw:
            wdn_dg = ctx.wdn_dg
            wdn_dq, wdn_ds = wdn_dg if wdn_dg is not None else quant_mxfp8_weight_dgrad(w_down.detach())
            g_q, g_sf = quant_mxfp8_varlen_m(grad_out, cu, eids)
            dpost = _quack_mxfp8_2d3d(g_q, g_sf, wdn_dq, wdn_ds, cu)
            del g_q, g_sf
            if wdn_dg is None:
                del wdn_dq, wdn_ds
            d_raw_q, d_raw_sf, d_raw_bf16 = fused_squared_relu_mxfp8_bwd(raw_up, dpost, cu, eids, emit_bf16=need_dw_up)
            del dpost

            if need_dw_up and side_stream is not None:
                side_stream.wait_stream(main_stream)
                x.record_stream(side_stream)
                d_raw_bf16.record_stream(side_stream)
                with torch.cuda.stream(side_stream):
                    grad_w_up = _bf16_wgrad(x, d_raw_bf16, offs, cu, ctx.ep_size)

            if need_dx:
                wup_dg = ctx.wup_dg
                wup_dq, wup_ds = wup_dg if wup_dg is not None else quant_mxfp8_weight_dgrad(w_up.detach())
                grad_x = _quack_mxfp8_2d3d(d_raw_q, d_raw_sf, wup_dq, wup_ds, cu)
                if wup_dg is None:
                    del wup_dq, wup_ds
            del d_raw_q, d_raw_sf

            if need_dw_up and side_stream is None:
                grad_w_up = _bf16_wgrad(x, d_raw_bf16, offs, cu, ctx.ep_size)

        if need_dw_dn and side_stream is None:
            grad_w_dn = _bf16_wgrad(post_bf16, grad_out, offs, cu, ctx.ep_size)

        if side_stream is not None:
            main_stream.wait_stream(side_stream)
            for t in (grad_w_dn, grad_w_up):
                if t is not None:
                    t.record_stream(main_stream)
        return grad_x, grad_w_up, grad_w_dn, None, None, None, None, None


def quack_nemotron_mxfp8_ffn(
    x: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    offs: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    *,
    ep_size: int = 1,
    weight_cacheable: bool = True,
    overlap_weight_grad: bool = False,
) -> torch.Tensor:
    """Fused MXFP8 Nemotron FFN (forward + dgrad in MXFP8, BF16 wgrad with optional side-stream overlap)."""
    return _QuackNemotronMXFP8FFN.apply(
        x, w_up, w_down, offs, sorted_expert_ids, ep_size, weight_cacheable, overlap_weight_grad
    )
