"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.hardware import device_capability
from halo.kernels.histogram import sync_free_bincount
from halo.kernels.triton_fast_launch import launch_triton_fast

_BLOCK_H = 1024
_UNPERMUTE_ROWS_PER_CTA = 4
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16
_SCATTER_MAX_TOP_K = 16
# Per-(major, minor) (BLOCK_H, num_warps) for 1-read token-scatter permute: 128-bit vectorized loads/stores
# (1024 BF16 elems / 128 threads = 16 B/thread) at full occupancy on SM90, SM100/103, and SM120.
_SCATTER_CONFIG_BY_CAP: dict[tuple[int, int], tuple[int, int]] = {
    (9, 0): (1024, 4),
    (10, 0): (1024, 4),
    (10, 3): (1024, 4),
    (12, 0): (1024, 4),
}
_SCATTER_PORTABLE_CONFIG = (1024, 4)


def moe_scatter_permute_enabled() -> bool:
    """Resolved ``HALO_MOE_SCATTER_PERMUTE`` flag (1-read token-scatter MoE forward permute via ``inv_map``)."""
    return env_flag("HALO_MOE_SCATTER_PERMUTE", default=True)


def _scatter_permute_config(device: torch.device) -> tuple[int, int]:
    if device.type != "cuda":
        return _SCATTER_PORTABLE_CONFIG
    return _SCATTER_CONFIG_BY_CAP.get(device_capability(device.index), _SCATTER_PORTABLE_CONFIG)


@functools.cache
def _cached_device_l2_bytes(index: int) -> int:
    return int(getattr(torch.cuda.get_device_properties(index), "L2_cache_size", 0) or 0)


def _scatter_min_bytes(device: torch.device) -> int:
    """Minimum source-token footprint (half the GPU's L2 cache) above which 1-read scatter beats L2-resident
    ``index_select``. Below this threshold ``tokens`` stays L2-resident so coalesced gathers win; above it,
    cutting DRAM reads from ``top_k`` to ``1`` dominates."""
    if device.type != "cuda":
        return 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    l2_bytes = _cached_device_l2_bytes(idx)
    return l2_bytes // 2 if l2_bytes > 0 else 0


@triton.jit(
    do_not_specialize=["n_sorted"],
    do_not_specialize_on_alignment=["src_ptr", "inv_map_ptr", "dst_ptr"],
)
def _scatter_permute_kernel(
    src_ptr,
    inv_map_ptr,
    dst_ptr,
    n_sorted,
    hidden,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
    EXACT_H: tl.constexpr,
):
    """Read each source token row once into registers and scatter to its ``<= TOP_K`` expert-sorted destinations."""
    row = tl.program_id(0).to(tl.int64)
    col_start = tl.program_id(1) * BLOCK_H
    cols = col_start + tl.max_contiguous(tl.arange(0, BLOCK_H), BLOCK_H)
    inv_base = row * TOP_K
    dst0 = tl.load(inv_map_ptr + inv_base).to(tl.int64)
    if dst0 >= n_sorted:
        return
    if EXACT_H:
        vals = tl.load(src_ptr + row * hidden + cols)
        tl.store(dst_ptr + dst0 * hidden + cols, vals)
        for k in tl.static_range(1, TOP_K):
            dst_row = tl.load(inv_map_ptr + inv_base + k).to(tl.int64)
            if dst_row < n_sorted:
                tl.store(dst_ptr + dst_row * hidden + cols, vals)
    else:
        mask = cols < hidden
        vals = tl.load(src_ptr + row * hidden + cols, mask=mask)
        tl.store(dst_ptr + dst0 * hidden + cols, vals, mask=mask)
        for k in tl.static_range(1, TOP_K):
            dst_row = tl.load(inv_map_ptr + inv_base + k).to(tl.int64)
            if dst_row < n_sorted:
                tl.store(dst_ptr + dst_row * hidden + cols, vals, mask=mask)


def _scatter_permute(tokens: torch.Tensor, inv_map: torch.Tensor, n_sorted: int) -> torch.Tensor:
    n_tokens, hidden = tokens.shape
    out = torch.empty((n_sorted, hidden), device=tokens.device, dtype=tokens.dtype)
    if n_sorted == 0 or n_tokens == 0:
        return out
    src = tokens.contiguous()
    inv_c = inv_map.contiguous()
    block_h, num_warps = _scatter_permute_config(src.device)
    top_k = inv_c.shape[1]
    exact_h = hidden % block_h == 0
    grid = (n_tokens, triton.cdiv(hidden, block_h))
    dev_idx = (torch.cuda.current_device() if src.device.index is None else src.device.index) if src.is_cuda else None
    launch_triton_fast(
        _scatter_permute_kernel,
        grid,
        (src.dtype, inv_c.dtype, hidden, top_k, block_h, exact_h, num_warps),
        (src, inv_c, out, n_sorted, hidden, top_k, block_h, exact_h),
        device_index=dev_idx,
        kwargs={"num_warps": num_warps},
    )
    return out


def fused_unpermute_bias_bwd_enabled() -> bool:
    """Resolved ``HALO_FUSED_UNPERMUTE_BIAS_BWD`` flag (controls multi-row unpermute backward and fused bias bwd)."""
    return env_flag("HALO_FUSED_UNPERMUTE_BIAS_BWD", default=True)


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


# ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
@triton.jit(do_not_specialize=["n_sorted", "grad_out_stride", "weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    n_sorted,
    hidden,
    grad_out_stride,
    weight_grad,
    EXACT_H: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # Process ROWS_PER_CTA sorted rows per CTA: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row0 = tl.program_id(0).to(tl.int64) * ROWS_PER_CTA
    lane = tl.max_contiguous(tl.arange(0, BLOCK_H), BLOCK_H)
    for r_off in tl.static_range(ROWS_PER_CTA):
        row = row0 + r_off
        if row < n_sorted:
            token = tl.load(token_idx_ptr + row).to(tl.int64)
            weight = tl.load(weight_ptr + row).to(tl.float32)
            dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for start in range(0, hidden, BLOCK_H):
                cols = start + lane
                if EXACT_H:
                    grad = tl.load(grad_out_ptr + token * grad_out_stride + cols).to(tl.float32)
                    tl.store(grad_expert_ptr + row * hidden + cols, grad * weight)
                    if weight_grad:
                        y = tl.load(expert_out_ptr + row * hidden + cols).to(tl.float32)
                        dot += grad * y
                else:
                    mask = cols < hidden
                    grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
                    tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
                    if weight_grad:
                        y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
                        dot += grad * y
            if weight_grad:
                tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (stable argsort + cumulative counts, no host round-trip)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def _gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    """``out[r] = sum_k w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``; ``w = 1`` without a weight."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src = src.contiguous()
    grid = (n_out, triton.cdiv(hidden, _BLOCK_H))
    _gather_reduce_kernel[grid](
        src,
        weight.contiguous() if weight is not None else src,
        inv_map.contiguous(),
        out,
        src.shape[0],
        hidden,
        TOP_K=top_k,
        HAS_WEIGHT=weight is not None,
        BLOCK_H=_BLOCK_H,
    )
    return out


def padded_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally weighted) through ``inv_map``."""
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight)
    return padded_gather_reduce(src, inv_map, weight)


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with L2-gated 1-read token-scatter forward and atomic-free gather-reduce backward."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        ctx.save_for_backward(inv_map)
        n_sorted = sorted_token_idx.shape[0]
        if (
            tokens.is_cuda
            and tokens.ndim == 2
            and inv_map.ndim == 2
            and n_sorted > 0
            and inv_map.shape[0] == tokens.shape[0]
            and 0 < inv_map.shape[1] <= _SCATTER_MAX_TOP_K
            and tokens.numel() * tokens.element_size() > _scatter_min_bytes(tokens.device)
            and moe_scatter_permute_enabled()
        ):
            return _scatter_permute(tokens, inv_map, n_sorted)
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        return gather_reduce_rows(grad_sorted, inv_map), None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * expert_out[j]`` for ``j = inv_map[r, k]``. Numerically the eager ``expert_out * w`` then
    padded gather-sum, without the intermediate bf16 rounding of each weighted row. ``expert_out`` is saved only when
    ``weights`` needs a gradient, the one gradient that reads it."""

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            if not ctx.weight_grad:
                return grad_expert, None, None, None
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
            grad_weights = (gathered.to(accumulate) * expert_out.to(accumulate)).sum(-1)
            return grad_expert, grad_weights.to(weights.dtype), None, None
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            rows_per_cta = _UNPERMUTE_ROWS_PER_CTA if fused_unpermute_bias_bwd_enabled() else 1
            _weighted_unpermute_bwd_kernel[(triton.cdiv(n_sorted, rows_per_cta),)](
                grad_out,
                # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
                expert_out if ctx.weight_grad else grad_expert,
                weights,
                sorted_token_idx,
                grad_expert,
                grad_weights,
                n_sorted,
                hidden,
                grad_out.stride(0),
                int(ctx.weight_grad),
                EXACT_H=(hidden % _BLOCK_H == 0),
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_H=_BLOCK_H,
            )
        return grad_expert, grad_weights.to(weights.dtype) if ctx.weight_grad else None, None, None


class MoEExpertBiasGather(torch.autograd.Function):
    """``bias[eids]`` to expert-sorted tokens. The default index_add_ backward is a bf16 atomic scatter that
    serializes, as all of an expert's tokens hit one bias row; here ``grad_bias`` is the one GEMM
    ``onehot(eids)ᵀ @ grad_out``, accumulated in fp32 (on the tensor cores for a bf16 bias)."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor):
        ctx.save_for_backward(eids)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        (eids,) = ctx.saved_tensors
        # onehot[e, t] = 1 where token t routed to expert e; ([E, N] @ [N, I]) sums grad per expert.
        onehot = (torch.arange(ctx.num_experts, device=eids.device).unsqueeze(1) == eids).to(grad_out.dtype)
        return onehot @ grad_out, None


def warm_permute_kernels(num_tokens: int, hidden: int, top_k: int, device: torch.device, dtype: torch.dtype) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    # Warm the scatter kernel explicitly even when the warm-up tensor is smaller than the L2 gate.
    if tokens.is_cuda and moe_scatter_permute_enabled() and 0 < top_k <= _SCATTER_MAX_TOP_K:
        _scatter_permute(tokens.detach(), inv_map, n_sorted)
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
