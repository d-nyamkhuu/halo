"""Fused Inkling-2 softcapped-SwiGLU MXFP8 Triton kernels, frozen-bank packing, and per-launch FFN dispatch."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd import Function
from triton.language.extra.libdevice import tanh

from halo.hardware import device_capability
from halo.kernels.fused_glu import (
    _use_fast_tanh,
    ptx_tanh_approx,
    softcap_fast_tanh_enabled,
    softcap_inv_mul_enabled,
)
from halo.kernels.grouped_mm import _materialize_grad_output
from halo.kernels.lowp.mxfp8_grouped_mm import (
    _WARPS_4,
    _WARPS_8,
    _alloc_varlen_m_out,
    _amax_nan,
    _cast_e4m3,
    _dev_idx,
    _e8m0_rceil_scale_inv,
    _quack_mxfp8_2d3d,
    _resolve_cu_eids,
    _write_blocked_sf_u32,
    can_run_quack_mxfp8_device,
    fp8_explicitly_forced,
    quant_mxfp8_varlen_m,
    quant_mxfp8_weight_fwd,
)
from halo.kernels.triton_fast_launch import launch_triton_fast

# SM100/103 handoff upper bound (measured on B300: MXFP8 beats Q17 at M/E<=512; Q17 wins above due to SFU ceiling).
INKLING_SM100_MAX_ROWS_PER_EXPERT = 512


@triton.jit(do_not_specialize=["n_rows"])
def _fused_softcapped_silu_mxfp8_fwd_kernel(
    gu_ptr,
    cu_ptr,
    eids_ptr,
    q_ptr,
    sf_u32_ptr,
    n_rows,
    inter,
    rk,
    gate_cap,
    up_cap,
    inv_gate_cap,
    inv_up_cap,
    USE_INV_MUL: tl.constexpr,
    USE_FAST_TANH: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    """Compute Inkling-2 softcapped SwiGLU from ``[T, 2I]`` and quantize ``[T, I]`` directly to MXFP8."""
    pid = tl.program_id(0).to(tl.int64)
    c_tile = pid % rk
    r = (pid // rk) * ROWS + tl.arange(0, ROWS)
    c = c_tile * COLS + tl.arange(0, COLS)
    rmask, cmask, stride_gu = r < n_rows, c < inter, 2 * inter
    m = rmask[:, None] & cmask[None, :]
    gate = tl.load(gu_ptr + r[:, None] * stride_gu + c[None, :], mask=m, other=0.0).to(tl.float32)
    up = tl.load(gu_ptr + r[:, None] * stride_gu + (inter + c[None, :]), mask=m, other=0.0).to(tl.float32)

    g_arg = gate * inv_gate_cap if USE_INV_MUL else gate / gate_cap
    u_arg = up * inv_up_cap if USE_INV_MUL else up / up_cap
    tg = ptx_tanh_approx(g_arg) if USE_FAST_TANH else tanh(g_arg)
    tu = ptx_tanh_approx(u_arg) if USE_FAST_TANH else tanh(u_arg)
    out = (tg * gate_cap) * tl.sigmoid(gate) * (tu * up_cap)
    o3 = tl.reshape(out, (ROWS, 4, 32))
    exp_u8, inv = _e8m0_rceil_scale_inv(_amax_nan(o3, 2))
    tl.store(
        q_ptr + r[:, None] * inter + c[None, :], tl.reshape(_cast_e4m3(o3, inv[:, :, None]), (ROWS, COLS)), mask=m
    )
    _write_blocked_sf_u32(sf_u32_ptr, exp_u8, r, cu_ptr, eids_ptr, c_tile, rk, rmask)


@triton.jit(do_not_specialize=["n_rows"])
def _fused_softcapped_silu_mxfp8_bwd_kernel(
    gu_ptr,
    dout_ptr,
    cu_ptr,
    eids_ptr,
    q_dgu_ptr,
    sf_u32_ptr,
    n_rows,
    inter,
    rk_half,
    rk_full,
    gate_cap,
    up_cap,
    inv_gate_cap,
    inv_up_cap,
    USE_INV_MUL: tl.constexpr,
    USE_FAST_TANH: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    """Compute softcapped SwiGLU backward and quantize ``[dgate | dup]`` directly to MXFP8 (requires ``inter % 128 == 0``)."""
    pid = tl.program_id(0).to(tl.int64)
    c_tile = pid % rk_half
    r = (pid // rk_half) * ROWS + tl.arange(0, ROWS)
    c = c_tile * COLS + tl.arange(0, COLS)
    rmask, cmask, stride_gu = r < n_rows, c < inter, 2 * inter
    m = rmask[:, None] & cmask[None, :]
    gate = tl.load(gu_ptr + r[:, None] * stride_gu + c[None, :], mask=m, other=0.0).to(tl.float32)
    up = tl.load(gu_ptr + r[:, None] * stride_gu + (inter + c[None, :]), mask=m, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + r[:, None] * inter + c[None, :], mask=m, other=0.0).to(tl.float32)

    g_arg = gate * inv_gate_cap if USE_INV_MUL else gate / gate_cap
    u_arg = up * inv_up_cap if USE_INV_MUL else up / up_cap
    tg = ptx_tanh_approx(g_arg) if USE_FAST_TANH else tanh(g_arg)
    tu = ptx_tanh_approx(u_arg) if USE_FAST_TANH else tanh(u_arg)
    s = tl.sigmoid(gate)
    cg, cu = tg * gate_cap, tu * up_cap
    dgate = dout * cu * ((1.0 - tg * tg) * s + cg * s * (1.0 - s))
    dup = dout * (cg * s) * (1.0 - tu * tu)

    dg3 = tl.reshape(dgate, (ROWS, 4, 32))
    exp_g, inv_g = _e8m0_rceil_scale_inv(_amax_nan(dg3, 2))
    tl.store(
        q_dgu_ptr + r[:, None] * stride_gu + c[None, :],
        tl.reshape(_cast_e4m3(dg3, inv_g[:, :, None]), (ROWS, COLS)),
        mask=m,
    )
    _write_blocked_sf_u32(sf_u32_ptr, exp_g, r, cu_ptr, eids_ptr, c_tile, rk_full, rmask)

    du3 = tl.reshape(dup, (ROWS, 4, 32))
    exp_u, inv_u = _e8m0_rceil_scale_inv(_amax_nan(du3, 2))
    tl.store(
        q_dgu_ptr + r[:, None] * stride_gu + (inter + c[None, :]),
        tl.reshape(_cast_e4m3(du3, inv_u[:, :, None]), (ROWS, COLS)),
        mask=m,
    )
    _write_blocked_sf_u32(sf_u32_ptr, exp_u, r, cu_ptr, eids_ptr, c_tile + rk_half, rk_full, rmask)


def fused_softcapped_silu_mxfp8_fwd(
    raw_gate_up: torch.Tensor,
    cu_seqlens: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Inkling-2 softcapped SwiGLU forward emitting MXFP8 ``(q [T, I], sfa)`` directly."""
    n_rows, two_inter = raw_gate_up.shape
    inter = two_inter // 2
    q, sf_u8, rk = _alloc_varlen_m_out(raw_gate_up.device, n_rows, inter, cu_seqlens)
    if n_rows > 0:
        dev_idx = _dev_idx(raw_gate_up)
        use_inv = softcap_inv_mul_enabled()
        use_fast = _use_fast_tanh(dev_idx, softcap_fast_tanh_enabled())
        args = (
            raw_gate_up,
            cu_seqlens,
            sorted_expert_ids,
            q,
            sf_u8.view(torch.uint32),
            n_rows,
            inter,
            rk,
            float(gate_cap),
            float(up_cap),
            1.0 / float(gate_cap),
            1.0 / float(up_cap),
            use_inv,
            use_fast,
            16,
            128,
        )
        launch_triton_fast(
            _fused_softcapped_silu_mxfp8_fwd_kernel,
            (rk * triton.cdiv(n_rows, 16),),
            (raw_gate_up.dtype, sorted_expert_ids.dtype, inter, use_inv, use_fast, 16, 128),
            args,
            device_index=dev_idx,
            kwargs=_WARPS_4,
        )
    return q, sf_u8.view(torch.float8_e8m0fnu)


def fused_softcapped_silu_mxfp8_bwd(
    raw_gate_up: torch.Tensor,
    grad_post: torch.Tensor,
    cu_seqlens: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Inkling-2 softcapped SwiGLU backward emitting MXFP8 ``(q_dgu [T, 2I], sfa)`` directly."""
    n_rows, two_inter = raw_gate_up.shape
    inter = two_inter // 2
    if inter % 128 != 0:
        raise ValueError(f"fused_softcapped_silu_mxfp8_bwd requires inter % 128 == 0, got {inter}.")
    q_dgu, sf_u8, rk_full = _alloc_varlen_m_out(raw_gate_up.device, n_rows, two_inter, cu_seqlens)
    rk_half = inter // 128
    if n_rows > 0:
        dev_idx = _dev_idx(raw_gate_up)
        use_inv = softcap_inv_mul_enabled()
        use_fast = _use_fast_tanh(dev_idx, softcap_fast_tanh_enabled())
        args = (
            raw_gate_up,
            grad_post,
            cu_seqlens,
            sorted_expert_ids,
            q_dgu,
            sf_u8.view(torch.uint32),
            n_rows,
            inter,
            rk_half,
            rk_full,
            float(gate_cap),
            float(up_cap),
            1.0 / float(gate_cap),
            1.0 / float(up_cap),
            use_inv,
            use_fast,
            16,
            128,
        )
        launch_triton_fast(
            _fused_softcapped_silu_mxfp8_bwd_kernel,
            (rk_half * triton.cdiv(n_rows, 16),),
            (raw_gate_up.dtype, grad_post.dtype, sorted_expert_ids.dtype, inter, use_inv, use_fast, 16, 128, 8),
            args,
            device_index=dev_idx,
            kwargs=_WARPS_8,
        )
    return q_dgu, sf_u8.view(torch.float8_e8m0fnu)


def pack_frozen_fp8_weight(w: torch.Tensor):
    """Quantize one frozen ``[E, K, N]`` weight into persistent ``((q_fwd, sf_fwd), (q_dg, sf_dg))`` MXFP8 banks."""
    return quant_mxfp8_weight_fwd(w.detach(), emit_dgrad=True)


def can_run_inkling_mxfp8_launch(w_gate_up: torch.Tensor, w_down: torch.Tensor, expected_m_per_expert: int) -> bool:
    """Deterministic per-launch gate for Inkling-2 frozen softcapped MXFP8 FFN."""
    if w_gate_up.requires_grad or w_down.requires_grad or w_gate_up.ndim != 3 or w_down.ndim != 3:
        return False
    if w_gate_up.dtype != torch.bfloat16 or w_down.dtype != torch.bfloat16:
        return False
    if w_down.shape[1] % 128 != 0 or w_down.shape[2] % 32 != 0 or expected_m_per_expert < 1:
        return False
    if not can_run_quack_mxfp8_device(
        w_gate_up.device, k_dim=w_gate_up.shape[1], n_dim=w_gate_up.shape[2], frozen_weight=True
    ):
        return False
    cap = device_capability(_dev_idx(w_gate_up))
    if cap in ((10, 0), (10, 3)) and not fp8_explicitly_forced():
        return expected_m_per_expert <= INKLING_SM100_MAX_ROWS_PER_EXPERT
    return True


class _FrozenSoftcappedMXFP8FFN(Function):
    """Frozen Inkling-2 FFN: MXFP8 FC1 -> fused softcapped SwiGLU->MXFP8 -> MXFP8 FC2 (zero BF16 postact/dgu)."""

    @staticmethod
    def forward(ctx, x, w_gate_up, w_down, offs, sorted_expert_ids, gate_cap: float, up_cap: float, frozen_banks):
        _, cu, eids = _resolve_cu_eids(offs, sorted_expert_ids)
        if frozen_banks is not None:
            (wgu_f_q, wgu_f_sf), wgu_dg, (wdn_f_q, wdn_f_sf), wdn_dg = frozen_banks
        else:
            # Unpacked calls (standalone warm-up or tests) cast transiently with zero persistent cache entry (fixes C1).
            (wgu_f_q, wgu_f_sf), wgu_dg = quant_mxfp8_weight_fwd(w_gate_up.detach(), emit_dgrad=True)
            (wdn_f_q, wdn_f_sf), wdn_dg = quant_mxfp8_weight_fwd(w_down.detach(), emit_dgrad=True)

        x_q, x_sf = quant_mxfp8_varlen_m(x, cu, eids)
        raw_gu = _quack_mxfp8_2d3d(x_q, x_sf, wgu_f_q, wgu_f_sf, cu, frozen=True)
        del x_q, x_sf
        post_q, post_sf = fused_softcapped_silu_mxfp8_fwd(raw_gu, cu, eids, gate_cap, up_cap)
        out = _quack_mxfp8_2d3d(post_q, post_sf, wdn_f_q, wdn_f_sf, cu, frozen=True)
        del post_q, post_sf

        ctx.gate_cap, ctx.up_cap = gate_cap, up_cap
        ctx.wgu_dg = wgu_dg if ctx.needs_input_grad[0] else None
        ctx.wdn_dg = wdn_dg if ctx.needs_input_grad[0] else None
        ctx.save_for_backward(raw_gu if ctx.needs_input_grad[0] else None, cu, eids)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None
        raw_gu, cu, eids = ctx.saved_tensors
        g = _materialize_grad_output(grad_out)
        if g.stride(-1) != 1:
            g = g.contiguous()
        g_q, g_sf = quant_mxfp8_varlen_m(g, cu, eids)
        dpost = _quack_mxfp8_2d3d(g_q, g_sf, *ctx.wdn_dg, cu, frozen=True)
        del g_q, g_sf
        dgu_q, dgu_sf = fused_softcapped_silu_mxfp8_bwd(raw_gu, dpost, cu, eids, ctx.gate_cap, ctx.up_cap)
        del dpost
        dx = _quack_mxfp8_2d3d(dgu_q, dgu_sf, *ctx.wgu_dg, cu, frozen=True)
        del dgu_q, dgu_sf
        return dx, None, None, None, None, None, None, None


def quack_frozen_softcapped_mxfp8_ffn(
    x: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    offs: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    *,
    gate_cap: float,
    up_cap: float,
    frozen_banks: tuple | None = None,
) -> torch.Tensor:
    """Fused MXFP8 frozen-expert FFN for Inkling 2 (persistent packed banks or transient unpacked cast)."""
    return _FrozenSoftcappedMXFP8FFN.apply(
        x, w_gate_up, w_down, offs, sorted_expert_ids, gate_cap, up_cap, frozen_banks
    )
