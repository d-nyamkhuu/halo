"""Fused Triton MoE router post-processing kernels (sigmoid group-limited/plain top-k and selected-logit softmax).

Replaces eager PyTorch router post-processing launches per MoE layer with one forward and one backward Triton kernel
across SM90, SM100/103, and SM120. Controlled by ``HALO_FUSED_ROUTER`` (default-on; ``0`` reverts to eager)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.log import report_backend

try:
    from halo.kernels.triton_fast_launch import launch_triton_fast
except ImportError:

    def launch_triton_fast(jit_fn, grid, _cache_key, args, *, device_index, kwargs=None):
        jit_fn[grid](*args, **(kwargs or {}))


_MAX_FUSED_EXPERTS = 256
_MAX_FUSED_TOPK = 16
_WARP_KWARGS = {2: {"num_warps": 2}, 4: {"num_warps": 4}}


def _report_router_backend(choice: str) -> None:
    report_backend("router", choice)


def fused_router_enabled() -> bool:
    """Resolved ``HALO_FUSED_ROUTER`` flag (default on)."""
    return env_flag("HALO_FUSED_ROUTER", default=True)


def can_fuse_router_shape(
    num_tokens: int,
    num_experts: int,
    top_k: int,
    device: torch.device,
    dtype: torch.dtype,
    n_group: int = 1,
) -> bool:
    if device.type != "cuda" or not fused_router_enabled():
        return False
    if num_tokens <= 0 or num_experts <= 0 or num_experts > _MAX_FUSED_EXPERTS:
        return False
    if top_k <= 0 or top_k > _MAX_FUSED_TOPK or top_k > num_experts:
        return False
    if n_group < 1 or num_experts % n_group != 0:
        return False
    if n_group > 1:
        experts_per_group = num_experts // n_group
        if (
            experts_per_group < 2
            or (n_group & (n_group - 1)) != 0
            or (experts_per_group & (experts_per_group - 1)) != 0
        ):
            return False
    return dtype in (torch.float32, torch.bfloat16, torch.float16)


def can_fuse_router(logits: torch.Tensor, top_k: int, n_group: int = 1) -> bool:
    if logits.ndim != 2:
        return False
    return can_fuse_router_shape(logits.shape[0], logits.shape[1], top_k, logits.device, logits.dtype, n_group)


@triton.jit(do_not_specialize=["n_rows", "scale", "norm_eps"])
def _fused_sigmoid_topk_fwd_kernel(
    logits_ptr,
    bias_ptr,
    indices_ptr,
    weights_ptr,
    sel_scores_ptr,
    n_rows,
    stride_l,
    scale,
    norm_eps,
    NUM_EXPERTS: tl.constexpr,
    E_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    N_GROUP: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    NORM_TOPK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    e = tl.arange(0, E_PAD)
    valid_e = e < NUM_EXPERTS
    x = tl.load(logits_ptr + row * stride_l + e, mask=valid_e, other=0.0).to(tl.float32)
    scores = tl.sigmoid(x)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + e, mask=valid_e, other=0.0).to(tl.float32)
        sel = tl.where(valid_e, scores + bias, -float("inf"))
    else:
        sel = tl.where(valid_e, scores, -float("inf"))

    if N_GROUP > 1:
        E_PER_GROUP: tl.constexpr = E_PAD // N_GROUP
        g_sel = tl.reshape(sel, (N_GROUP, E_PER_GROUP))
        m1 = tl.max(g_sel, axis=1)
        i1 = tl.argmax(g_sel, axis=1, tie_break_left=True)
        col_g = tl.arange(0, E_PER_GROUP)[None, :]
        g_sel2 = tl.where(col_g == i1[:, None], -float("inf"), g_sel)
        m2 = tl.max(g_sel2, axis=1)
        g_scores = m1 + m2
        g_idx_range = tl.arange(0, N_GROUP)
        g_keep = tl.zeros((N_GROUP,), dtype=tl.int1)
        g_work = g_scores
        for _ in tl.static_range(TOPK_GROUP):
            best_g = tl.argmax(g_work, axis=0, tie_break_left=True)
            is_best_g = g_idx_range == best_g
            g_keep = g_keep | is_best_g
            g_work = tl.where(is_best_g, -float("inf"), g_work)
        keep_flat = tl.reshape(tl.broadcast_to(g_keep[:, None], (N_GROUP, E_PER_GROUP)), (E_PAD,))
        sel = tl.where(keep_flat, sel, -float("inf"))

    k_range = tl.arange(0, K_PAD)
    sel_ids = tl.zeros((K_PAD,), dtype=tl.int64)
    sel_vals = tl.zeros((K_PAD,), dtype=tl.float32)
    work = sel
    for k in tl.static_range(TOP_K):
        best_e = tl.argmax(work, axis=0, tie_break_left=True)
        is_best = e == best_e
        val_k = tl.sum(tl.where(is_best, scores, 0.0), axis=0)
        sel_ids = tl.where(k_range == k, best_e.to(tl.int64), sel_ids)
        sel_vals = tl.where(k_range == k, val_k, sel_vals)
        work = tl.where(is_best, -float("inf"), work)

    k_mask = k_range < TOP_K
    tl.store(indices_ptr + row * TOP_K + k_range, sel_ids, mask=k_mask)
    tl.store(sel_scores_ptr + row * TOP_K + k_range, sel_vals, mask=k_mask)
    if NORM_TOPK:
        denom = tl.sum(tl.where(k_mask, sel_vals, 0.0), axis=0) + norm_eps
        out_w = tl.div_rn(sel_vals, denom) * scale
    else:
        out_w = sel_vals * scale
    tl.store(weights_ptr + row * TOP_K + k_range, out_w, mask=k_mask)


@triton.jit(do_not_specialize=["n_rows", "scale", "norm_eps"])
def _fused_sigmoid_topk_bwd_kernel(
    grad_weights_ptr,
    sel_scores_ptr,
    indices_ptr,
    grad_logits_ptr,
    n_rows,
    stride_gw,
    scale,
    norm_eps,
    NUM_EXPERTS: tl.constexpr,
    E_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    NORM_TOPK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    k_range = tl.arange(0, K_PAD)
    k_mask = k_range < TOP_K
    dy = tl.load(grad_weights_ptr + row * stride_gw + k_range, mask=k_mask, other=0.0).to(tl.float32) * scale
    p = tl.load(sel_scores_ptr + row * TOP_K + k_range, mask=k_mask, other=0.0).to(tl.float32)
    if NORM_TOPK:
        denom = tl.sum(tl.where(k_mask, p, 0.0), axis=0) + norm_eps
        dot = tl.sum(tl.where(k_mask, dy * p, 0.0), axis=0)
        dp = tl.div_rn(dy - tl.div_rn(dot, denom), denom)
    else:
        dp = dy
    dlogit_sel = tl.where(k_mask, dp * p * (1.0 - p), 0.0)
    idx_vec = tl.load(indices_ptr + row * TOP_K + k_range, mask=k_mask, other=-1).to(tl.int32)

    e = tl.arange(0, E_PAD)
    valid_e = e < NUM_EXPERTS
    grad_row = tl.zeros((E_PAD,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        is_k = k_range == k
        idx_k = tl.sum(tl.where(is_k, idx_vec, 0), axis=0)
        val_k = tl.sum(tl.where(is_k, dlogit_sel, 0.0), axis=0)
        grad_row += tl.where(e == idx_k, val_k, 0.0)
    tl.store(grad_logits_ptr + row * NUM_EXPERTS + e, grad_row, mask=valid_e)


@triton.jit(do_not_specialize=["n_rows"])
def _fused_softmax_topk_fwd_kernel(
    logits_ptr,
    indices_ptr,
    weights_ptr,
    n_rows,
    stride_l,
    NUM_EXPERTS: tl.constexpr,
    E_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    e = tl.arange(0, E_PAD)
    valid_e = e < NUM_EXPERTS
    x = tl.load(logits_ptr + row * stride_l + e, mask=valid_e, other=-float("inf")).to(tl.float32)
    work = tl.where(valid_e, x, -float("inf"))

    k_range = tl.arange(0, K_PAD)
    sel_ids = tl.zeros((K_PAD,), dtype=tl.int64)
    sel_logits = tl.full((K_PAD,), -float("inf"), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        best_e = tl.argmax(work, axis=0, tie_break_left=True)
        is_best = e == best_e
        val_k = tl.sum(tl.where(is_best, x, 0.0), axis=0)
        sel_ids = tl.where(k_range == k, best_e.to(tl.int64), sel_ids)
        sel_logits = tl.where(k_range == k, val_k, sel_logits)
        work = tl.where(is_best, -float("inf"), work)

    k_mask = k_range < TOP_K
    max_v = tl.max(sel_logits, axis=0)
    exps = tl.where(k_mask, tl.exp(sel_logits - max_v), 0.0)
    probs = tl.div_rn(exps, tl.sum(exps, axis=0))
    tl.store(indices_ptr + row * TOP_K + k_range, sel_ids, mask=k_mask)
    tl.store(weights_ptr + row * TOP_K + k_range, probs, mask=k_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _fused_softmax_topk_bwd_kernel(
    grad_weights_ptr,
    weights_ptr,
    indices_ptr,
    grad_logits_ptr,
    n_rows,
    stride_gw,
    NUM_EXPERTS: tl.constexpr,
    E_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    k_range = tl.arange(0, K_PAD)
    k_mask = k_range < TOP_K
    dy = tl.load(grad_weights_ptr + row * stride_gw + k_range, mask=k_mask, other=0.0).to(tl.float32)
    p = tl.load(weights_ptr + row * TOP_K + k_range, mask=k_mask, other=0.0).to(tl.float32)
    dot = tl.sum(tl.where(k_mask, dy * p, 0.0), axis=0)
    dlogit_sel = tl.where(k_mask, p * (dy - dot), 0.0)
    idx_vec = tl.load(indices_ptr + row * TOP_K + k_range, mask=k_mask, other=-1).to(tl.int32)

    e = tl.arange(0, E_PAD)
    valid_e = e < NUM_EXPERTS
    grad_row = tl.zeros((E_PAD,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        is_k = k_range == k
        idx_k = tl.sum(tl.where(is_k, idx_vec, 0), axis=0)
        val_k = tl.sum(tl.where(is_k, dlogit_sel, 0.0), axis=0)
        grad_row += tl.where(e == idx_k, val_k, 0.0)
    tl.store(grad_logits_ptr + row * NUM_EXPERTS + e, grad_row, mask=valid_e)


class _FusedSigmoidTopKRouter(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        n_group: int,
        topk_group: int,
        norm_topk_prob: bool,
        norm_eps: float,
        scale: float,
    ):
        logits_c = logits if logits.stride(-1) == 1 else logits.contiguous()
        n_rows, num_experts = logits_c.shape
        e_pad = triton.next_power_of_2(num_experts)
        k_pad = triton.next_power_of_2(top_k)
        indices = torch.empty((n_rows, top_k), dtype=torch.long, device=logits.device)
        weights = torch.empty((n_rows, top_k), dtype=torch.float32, device=logits.device)
        sel_scores = torch.empty((n_rows, top_k), dtype=torch.float32, device=logits.device)
        bias_c = bias.contiguous() if bias is not None else logits_c
        num_warps = 2 if e_pad <= 128 else 4
        if n_rows > 0:
            has_bias = bias is not None
            launch_triton_fast(
                _fused_sigmoid_topk_fwd_kernel,
                (n_rows,),
                (logits_c.dtype, bias_c.dtype, num_experts, top_k, n_group, topk_group, has_bias, norm_topk_prob),
                (
                    logits_c,
                    bias_c,
                    indices,
                    weights,
                    sel_scores,
                    n_rows,
                    logits_c.stride(0),
                    float(scale),
                    float(norm_eps),
                    num_experts,
                    e_pad,
                    top_k,
                    k_pad,
                    n_group,
                    topk_group,
                    has_bias,
                    norm_topk_prob,
                ),
                device_index=logits_c.device.index,
                kwargs=_WARP_KWARGS[num_warps],
            )
        ctx.save_for_backward(sel_scores, indices)
        ctx.num_experts = num_experts
        ctx.logits_dtype = logits.dtype
        ctx.top_k = top_k
        ctx.norm_topk_prob = norm_topk_prob
        ctx.norm_eps = float(norm_eps)
        ctx.scale = float(scale)
        ctx.mark_non_differentiable(indices)
        ctx.set_materialize_grads(False)
        return indices, weights

    @staticmethod
    def backward(ctx, _grad_indices, grad_weights):
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None
        sel_scores, indices = ctx.saved_tensors
        gw_c = grad_weights if grad_weights.stride(-1) == 1 else grad_weights.contiguous()
        n_rows = sel_scores.shape[0]
        num_experts = ctx.num_experts
        e_pad = triton.next_power_of_2(num_experts)
        k_pad = triton.next_power_of_2(ctx.top_k)
        grad_logits = torch.empty((n_rows, num_experts), dtype=ctx.logits_dtype, device=sel_scores.device)
        num_warps = 2 if e_pad <= 128 else 4
        if n_rows > 0:
            launch_triton_fast(
                _fused_sigmoid_topk_bwd_kernel,
                (n_rows,),
                (gw_c.dtype, ctx.logits_dtype, num_experts, ctx.top_k, ctx.norm_topk_prob),
                (
                    gw_c,
                    sel_scores,
                    indices,
                    grad_logits,
                    n_rows,
                    gw_c.stride(0),
                    ctx.scale,
                    ctx.norm_eps,
                    num_experts,
                    e_pad,
                    ctx.top_k,
                    k_pad,
                    ctx.norm_topk_prob,
                ),
                device_index=gw_c.device.index,
                kwargs=_WARP_KWARGS[num_warps],
            )
        return grad_logits, None, None, None, None, None, None, None


class _FusedSoftmaxTopKRouter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, top_k: int):
        logits_c = logits if logits.stride(-1) == 1 else logits.contiguous()
        n_rows, num_experts = logits_c.shape
        e_pad = triton.next_power_of_2(num_experts)
        k_pad = triton.next_power_of_2(top_k)
        indices = torch.empty((n_rows, top_k), dtype=torch.long, device=logits.device)
        weights = torch.empty((n_rows, top_k), dtype=torch.float32, device=logits.device)
        num_warps = 2 if e_pad <= 128 else 4
        if n_rows > 0:
            launch_triton_fast(
                _fused_softmax_topk_fwd_kernel,
                (n_rows,),
                (logits_c.dtype, num_experts, top_k),
                (logits_c, indices, weights, n_rows, logits_c.stride(0), num_experts, e_pad, top_k, k_pad),
                device_index=logits_c.device.index,
                kwargs=_WARP_KWARGS[num_warps],
            )
        ctx.save_for_backward(weights, indices)
        ctx.num_experts = num_experts
        ctx.logits_dtype = logits.dtype
        ctx.top_k = top_k
        ctx.mark_non_differentiable(indices)
        ctx.set_materialize_grads(False)
        return indices, weights

    @staticmethod
    def backward(ctx, _grad_indices, grad_weights):
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None
        weights, indices = ctx.saved_tensors
        gw_c = grad_weights if grad_weights.stride(-1) == 1 else grad_weights.contiguous()
        n_rows = weights.shape[0]
        num_experts = ctx.num_experts
        e_pad = triton.next_power_of_2(num_experts)
        k_pad = triton.next_power_of_2(ctx.top_k)
        grad_logits = torch.empty((n_rows, num_experts), dtype=ctx.logits_dtype, device=weights.device)
        num_warps = 2 if e_pad <= 128 else 4
        if n_rows > 0:
            launch_triton_fast(
                _fused_softmax_topk_bwd_kernel,
                (n_rows,),
                (gw_c.dtype, ctx.logits_dtype, num_experts, ctx.top_k),
                (gw_c, weights, indices, grad_logits, n_rows, gw_c.stride(0), num_experts, e_pad, ctx.top_k, k_pad),
                device_index=gw_c.device.index,
                kwargs=_WARP_KWARGS[num_warps],
            )
        return grad_logits, None


def fused_sigmoid_topk_router(
    logits: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    top_k: int,
    n_group: int = 1,
    topk_group: int = 1,
    norm_topk_prob: bool = True,
    norm_eps: float = 1e-20,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid + non-differentiable bias + (group-limited) top-k + unbiased renorm + scale."""
    _report_router_backend("fused_sigmoid")
    return _FusedSigmoidTopKRouter.apply(
        logits, bias, top_k, n_group, topk_group, norm_topk_prob, norm_eps, routed_scaling_factor
    )


def fused_softmax_topk_router(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused top-k on raw logits + softmax over selected logits."""
    _report_router_backend("fused_softmax")
    return _FusedSoftmaxTopKRouter.apply(logits, top_k)


_warmed_router_keys: set[tuple[int, str, torch.dtype, int, int, int, int, bool, bool]] = set()


def warm_fused_router_kernels(
    num_experts: int,
    top_k: int,
    device: torch.device,
    *,
    kind: str = "sigmoid",
    dtype: torch.dtype = torch.float32,
    n_group: int = 1,
    topk_group: int = 1,
    has_bias: bool = True,
    norm_topk_prob: bool = True,
) -> None:
    """Precompile forward and backward router kernels once per unique ``(device, kind, dtype, shape)``."""
    if device.type != "cuda" or not fused_router_enabled():
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, kind, dtype, num_experts, top_k, n_group, topk_group, has_bias, norm_topk_prob)
    if key in _warmed_router_keys:
        return
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        logits = torch.zeros((1, num_experts), dtype=dtype, device=device, requires_grad=True)
        if not can_fuse_router(logits, top_k, n_group):
            return
        if kind == "softmax":
            _, weights = fused_softmax_topk_router(logits, top_k)
        else:
            bias = torch.zeros((num_experts,), dtype=torch.float32, device=device) if has_bias else None
            _, weights = fused_sigmoid_topk_router(
                logits,
                bias=bias,
                top_k=top_k,
                n_group=n_group,
                topk_group=topk_group,
                norm_topk_prob=norm_topk_prob,
            )
        torch.autograd.grad(weights.sum(), logits)
    _warmed_router_keys.add(key)
