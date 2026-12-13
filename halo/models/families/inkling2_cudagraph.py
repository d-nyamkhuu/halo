"""Scoped whole-trunk CUDA graph capture for small-batch Inkling 2 / Inkling-2-Mini training.

Captures one forward and one backward graph over the text decoder trunk (including looped passes and EP1 MoE) when
``B*S <= 4096`` and gradient checkpointing is off; large-batch rows stay eager with zero graph-pool memory."""

from __future__ import annotations

import contextlib
import logging
import threading
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.log import report_backend

logger = logging.getLogger(__name__)

# Small-batch token cap: Inkling 2 Mini is CPU/launch-bound at 1024x1..4096x1 on 80-96 GiB GPUs, and at 8192x1 on
# large-HBM GPUs (>=140 GiB, e.g. B200/B300) where gc_plan turns off checkpointing with 50+ GiB headroom.
DEFAULT_CUDA_GRAPH_MAX_TOKENS = 4096
_LARGE_HBM_BYTES = 140 * 2**30
_LARGE_HBM_CUDA_GRAPH_MAX_TOKENS = 8192
# Keep >=12 GiB free before capturing <=4096 tokens on >=32 GiB GPUs (or >=25% free on smaller test GPUs), and
# >=96 GiB free+slack before capturing >4096 tokens so whole-trunk graph pool allocations never risk OOM.
_MIN_FREE_BYTES = 12 * 2**30
_LARGE_HBM_MIN_FREE_BYTES = 96 * 2**30
_SMALL_GPU_THRESHOLD_BYTES = 32 * 2**30
# Cap packed static trainable-grad buffer at 2 GiB (LoRA is ~30 MiB; full-FT 25B would exceed this and stay eager).
_MAX_TRAINABLE_GRAD_BYTES = 2 * 2**30
# Stop re-capturing if input shapes change repeatedly (unpacked variable-length batches).
_MAX_SHAPE_CHANGES = 2

_TRUNK_KWARGS = frozenset(
    {
        "input_ids",
        "attention_mask",
        "position_ids",
        "cache",
        "past_key_values",
        "inputs_embeds",
        "use_cache",
        "cache_position",
        "output_attentions",
        "output_hidden_states",
        "output_router_logits",
        "return_dict",
    }
)
# Trainer/Liger CE loss kwargs that ``lce_forward`` forwards via ``**kwargs`` and the text trunk ignores.
_IGNORED_LOSS_KWARGS = frozenset(
    {
        "num_items_in_batch",
        "return_token_accuracy",
        "use_token_scaling",
        "ignore_index",
        "lse_square_scale",
        "label_smoothing",
        "accum_dtype",
        "ce_weight",
        "return_z_loss",
        "ce_impl",
        "ce_mode",
        "reduction",
        "logits_to_keep",
        "skip_logits",
    }
)
_ALLOWED_KWARGS = _TRUNK_KWARGS | _IGNORED_LOSS_KWARGS
_POSITION_CACHE_ATTRS = (
    "_halo_inkling2_document_limits",
    "_halo_inkling2_triton_bounds",
    "_inkling2_crossing_taps",
    "_inkling2_restarts",
    "_inkling2_conv_segments",
    "_inkling2_relative_flex_block_masks",
)
_STATE_ATTR = "_halo_inkling2_cudagraph_state"
_capture_local = threading.local()


def inkling2_cuda_graphs_enabled() -> bool:
    """Resolved ``HALO_INKLING2_CUDA_GRAPHS`` flag (default on; ``0`` disables Inkling 2 CUDA graph capture)."""
    return env_flag("HALO_INKLING2_CUDA_GRAPHS", default=True)


def in_inkling2_graph_capture() -> bool:
    """True while warming up or capturing an Inkling 2 CUDA graph on the current thread."""
    return getattr(_capture_local, "depth", 0) > 0


@contextlib.contextmanager
def _capture_context():
    depth = getattr(_capture_local, "depth", 0)
    _capture_local.depth = depth + 1
    try:
        yield
    finally:
        _capture_local.depth = depth


def _is_multi_rank() -> bool:
    dist = getattr(torch, "distributed", None)
    return bool(dist is not None and dist.is_initialized() and dist.get_world_size() > 1)


def _has_global_hooks() -> bool:
    hooks = nn.modules.module
    return bool(
        hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    )


def _module_has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _has_active_dropout(module: nn.Module) -> bool:
    return isinstance(module, nn.Dropout) and module.p > 0.0 and module.training


def _clear_position_caches(position_ids: torch.Tensor | None) -> None:
    if position_ids is None:
        return
    for attr in _POSITION_CACHE_ATTRS:
        if hasattr(position_ids, attr):
            delattr(position_ids, attr)


def _pack_grads_for_graph(
    param_grads: Sequence[torch.Tensor | None],
) -> tuple[tuple[torch.Tensor, ...], tuple[tuple[int, int, int, torch.Size] | None, ...]]:
    """Pack non-None parameter grads into one contiguous buffer per dtype inside the backward CUDA graph."""
    by_dtype: dict[torch.dtype, list[tuple[int, torch.Tensor]]] = {}
    for idx, grad in enumerate(param_grads):
        if grad is not None:
            by_dtype.setdefault(grad.dtype, []).append((idx, grad))
    flat_buffers: list[torch.Tensor] = []
    specs: list[tuple[int, int, int, torch.Size] | None] = [None] * len(param_grads)
    for buf_idx, (dtype, items) in enumerate(by_dtype.items()):
        total = sum(grad.numel() for _, grad in items)
        flat = torch.empty(total, device=items[0][1].device, dtype=dtype)
        dst_views: list[torch.Tensor] = []
        src_grads: list[torch.Tensor] = []
        offset = 0
        for param_idx, grad in items:
            numel = grad.numel()
            dst_views.append(flat.narrow(0, offset, numel).view(grad.shape))
            src_grads.append(grad)
            specs[param_idx] = (buf_idx, offset, numel, grad.shape)
            offset += numel
        torch._foreach_copy_(dst_views, src_grads)
        flat_buffers.append(flat)
    return tuple(flat_buffers), tuple(specs)


@dataclass
class _CapturedTrunk:
    key: tuple[Any, ...]
    param_ptrs: tuple[int, ...]
    trainable_params: tuple[nn.Parameter, ...]
    output_cls: type
    pool: Any
    fwd_graph: torch.cuda.CUDAGraph
    bwd_graph: torch.cuda.CUDAGraph
    static_embeds: torch.Tensor
    static_pos_ids: torch.Tensor | None
    static_attn_mask: torch.Tensor | None
    static_cache_pos: torch.Tensor | None
    static_out: torch.Tensor
    static_grad_out: torch.Tensor
    static_embed_grad: torch.Tensor | None
    flat_grad_buffers: tuple[torch.Tensor, ...]
    grad_specs: tuple[tuple[int, int, int, torch.Size] | None, ...]
    awaiting_bwd: bool = False
    last_out_ref: weakref.ref[torch.Tensor] | None = None

    def clone_param_grads(self) -> tuple[torch.Tensor | None, ...]:
        clones = [buf.clone() for buf in self.flat_grad_buffers]
        return tuple(
            None if spec is None else clones[spec[0]].narrow(0, spec[1], spec[2]).view(spec[3])
            for spec in self.grad_specs
        )


@dataclass
class _ModelGraphState:
    captured: _CapturedTrunk | None = None
    capture_count: int = 0
    replay_count: int = 0
    shape_changes: int = 0
    disabled: bool = False


def _get_state(model: nn.Module) -> _ModelGraphState:
    state = getattr(model, _STATE_ATTR, None)
    if state is None:
        state = _ModelGraphState()
        setattr(model, _STATE_ATTR, state)
    return state


def clear_inkling2_cuda_graphs(model: nn.Module) -> None:
    """Release any captured CUDA graphs and reset capture state on ``model`` and its submodules."""
    for module in model.modules():
        if hasattr(module, _STATE_ATTR):
            delattr(module, _STATE_ATTR)


def get_inkling2_cuda_graph_stats(model: nn.Module) -> dict[str, int]:
    """Return aggregate ``capture_count``, ``replay_count``, and ``shape_changes`` across Inkling 2 trunks in ``model``."""
    captures = replays = changes = 0
    for module in model.modules():
        state = getattr(module, _STATE_ATTR, None)
        if state is not None:
            captures += state.capture_count
            replays += state.replay_count
            changes += state.shape_changes
    return {"capture_count": captures, "replay_count": replays, "shape_changes": changes}


class _ReplayInkling2Trunk(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        captured: _CapturedTrunk,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        cache_position: torch.Tensor | None,
        *trainable_params: torch.Tensor,
    ) -> torch.Tensor:
        del trainable_params
        captured.static_embeds.copy_(inputs_embeds)
        if captured.static_pos_ids is not None:
            captured.static_pos_ids.copy_(position_ids)
        if captured.static_attn_mask is not None:
            captured.static_attn_mask.copy_(attention_mask)
        if captured.static_cache_pos is not None:
            captured.static_cache_pos.copy_(cache_position)
        captured.fwd_graph.replay()
        out = captured.static_out.clone()
        captured.awaiting_bwd = True
        captured.last_out_ref = weakref.ref(out)
        ctx.captured = captured
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        captured: _CapturedTrunk = ctx.captured
        captured.static_grad_out.copy_(grad_out)
        captured.bwd_graph.replay()
        captured.awaiting_bwd = False
        captured.last_out_ref = None
        embed_grad = (
            captured.static_embed_grad.clone()
            if captured.static_embed_grad is not None and ctx.needs_input_grad[1]
            else None
        )
        param_grads = captured.clone_param_grads()
        return (None, embed_grad, None, None, None, *param_grads)


def _trunk_submodules_eligible(model: nn.Module) -> bool:
    """Full eligibility scan of ``model`` (excluding ``embed_tokens``, which runs outside the graph)."""
    embed = getattr(model, "embed_tokens", None)
    if _module_has_hooks(model):
        return False
    for layer in getattr(model, "layers", ()):
        if getattr(layer, "gradient_checkpointing", False):
            return False
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            if getattr(mlp, "ep_size", 1) > 1 or getattr(mlp, "has_frozen_banks", False):
                return False
            if getattr(mlp, "balancing_biases", None) is not None:
                return False
            if getattr(mlp, "_forced_topk_indices", None) is not None or getattr(mlp, "_capture_routing", False):
                return False
    for sub in model.modules():
        if sub is embed:
            continue
        if _module_has_hooks(sub) or _has_active_dropout(sub):
            return False
    return True


def _fast_replay_eligible(model: nn.Module, captured: _CapturedTrunk) -> bool:
    if _has_global_hooks() or _module_has_hooks(model):
        return False
    if captured.awaiting_bwd and captured.last_out_ref is not None and captured.last_out_ref() is not None:
        return False
    for layer in getattr(model, "layers", ()):
        if getattr(layer, "gradient_checkpointing", False) or _module_has_hooks(layer):
            return False
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and (
            getattr(mlp, "_forced_topk_indices", None) is not None or getattr(mlp, "_capture_routing", False)
        ):
            return False
    return all(
        param.requires_grad and param.data_ptr() == ptr
        for param, ptr in zip(captured.trainable_params, captured.param_ptrs, strict=True)
    )


def _resolved_max_tokens(device: torch.device, max_tokens: int | None) -> int:
    if max_tokens is not None:
        return max_tokens
    total_bytes = torch.cuda.get_device_properties(device).total_memory
    if total_bytes >= _LARGE_HBM_BYTES:
        return _LARGE_HBM_CUDA_GRAPH_MAX_TOKENS
    return DEFAULT_CUDA_GRAPH_MAX_TOKENS


def _has_memory_headroom(device: torch.device, num_tokens: int = DEFAULT_CUDA_GRAPH_MAX_TOKENS) -> bool:
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    if num_tokens > DEFAULT_CUDA_GRAPH_MAX_TOKENS:
        slack = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        return total_bytes >= _LARGE_HBM_BYTES and (free_bytes + slack) >= _LARGE_HBM_MIN_FREE_BYTES
    min_free = _MIN_FREE_BYTES if total_bytes >= _SMALL_GPU_THRESHOLD_BYTES else int(total_bytes * 0.25)
    return free_bytes >= min_free


def _trainable_params_excluding_embed(model: nn.Module) -> tuple[nn.Parameter, ...] | None:
    embed = getattr(model, "embed_tokens", None)
    embed_param_ids = {id(p) for p in embed.parameters()} if embed is not None else set()
    params = tuple(p for p in model.parameters() if p.requires_grad and id(p) not in embed_param_ids)
    grad_bytes = sum(p.numel() * p.element_size() for p in params)
    if grad_bytes > _MAX_TRAINABLE_GRAD_BYTES:
        return None
    return params


def _capture_trunk(
    model: nn.Module,
    upstream: Callable,
    *,
    key: tuple[Any, ...],
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    cache_position: torch.Tensor | None,
    autocast_on: bool,
    autocast_dtype: torch.dtype,
) -> _CapturedTrunk | None:
    if not _trunk_submodules_eligible(model):
        return None
    trainable_params = _trainable_params_excluding_embed(model)
    if trainable_params is None:
        return None
    if not trainable_params and not inputs_embeds.requires_grad:
        return None
    device = inputs_embeds.device
    num_tokens = int(inputs_embeds.shape[0]) * int(inputs_embeds.shape[1])
    if not _has_memory_headroom(device, num_tokens):
        report_backend("inkling2_cudagraph", "eager", reason="low_memory_headroom")
        return None

    static_embeds = inputs_embeds.detach().contiguous().clone().requires_grad_(inputs_embeds.requires_grad)
    static_pos_ids = None if position_ids is None else position_ids.detach().contiguous().clone()
    static_attn_mask = None if attention_mask is None else attention_mask.detach().contiguous().clone()
    static_cache_pos = None if cache_position is None else cache_position.detach().contiguous().clone()
    grad_targets: list[torch.Tensor] = ([static_embeds] if static_embeds.requires_grad else []) + list(
        trainable_params
    )

    use_mask_dict = getattr(model.config, "_attn_implementation", None) == "inkling2_relative_flex"

    def _call_upstream():
        # Passing the 3-key mask dict bypasses transformers' create_*_mask host syncs (.all()) during capture.
        mask_arg: Any = (
            {
                "full_attention": static_attn_mask,
                "sliding_attention": static_attn_mask,
                "linear_attention": static_attn_mask,
            }
            if use_mask_dict
            else static_attn_mask
        )
        call_kwargs: dict[str, Any] = {
            "input_ids": None,
            "attention_mask": mask_arg,
            "position_ids": static_pos_ids,
            "cache": None,
            "inputs_embeds": static_embeds,
            "use_cache": False,
        }
        if static_cache_pos is not None:
            call_kwargs["cache_position"] = static_cache_pos
        return upstream(model, **call_kwargs)

    capture_stream = torch.cuda.Stream(device=device)
    current_stream = torch.cuda.current_stream(device=device)
    capture_stream.wait_stream(current_stream)
    pool = torch.cuda.graph_pool_handle()
    fwd_graph = torch.cuda.CUDAGraph()
    bwd_graph = torch.cuda.CUDAGraph()

    with torch.cuda.stream(capture_stream):
        # Warm cuBLAS/Triton/QuACK workspaces and stream-local caching-allocator blocks before capture.
        for _ in range(2):
            _clear_position_caches(static_pos_ids)
            with _capture_context(), torch.amp.autocast("cuda", enabled=autocast_on, dtype=autocast_dtype):
                w_obj = _call_upstream()
            if (
                not hasattr(w_obj, "last_hidden_state")
                or getattr(w_obj, "cache", None) is not None
                or getattr(w_obj, "past_key_values", None) is not None
                or getattr(w_obj, "hidden_states", None) is not None
                or getattr(w_obj, "attentions", None) is not None
            ):
                current_stream.wait_stream(capture_stream)
                return None
            w_out = w_obj.last_hidden_state
            w_grad = torch.ones_like(w_out)
            with torch.amp.autocast("cuda", enabled=False):
                torch.autograd.grad(w_out, grad_targets, grad_outputs=w_grad, allow_unused=True)
            del w_obj, w_out, w_grad

        capture_stream.synchronize()
        torch.cuda.empty_cache()

        _clear_position_caches(static_pos_ids)
        with (
            torch.cuda.graph(fwd_graph, pool=pool, stream=capture_stream),
            _capture_context(),
            torch.amp.autocast("cuda", enabled=autocast_on, dtype=autocast_dtype),
        ):
            out_obj = _call_upstream()
            static_out_live = out_obj.last_hidden_state
        output_cls = type(out_obj)
        del out_obj

        static_grad_out = torch.empty_like(static_out_live)
        with (
            torch.cuda.graph(bwd_graph, pool=pool, stream=capture_stream),
            torch.amp.autocast("cuda", enabled=False),
        ):
            raw_grads = torch.autograd.grad(
                static_out_live, grad_targets, grad_outputs=static_grad_out, allow_unused=True
            )
            idx0 = 1 if static_embeds.requires_grad else 0
            static_embed_grad = raw_grads[0] if idx0 else None
            flat_grad_buffers, grad_specs = _pack_grads_for_graph(raw_grads[idx0:])
        static_out = static_out_live.detach()
        del static_out_live, raw_grads

    current_stream.wait_stream(capture_stream)
    return _CapturedTrunk(
        key=key,
        param_ptrs=tuple(p.data_ptr() for p in trainable_params),
        trainable_params=trainable_params,
        output_cls=output_cls,
        pool=pool,
        fwd_graph=fwd_graph,
        bwd_graph=bwd_graph,
        static_embeds=static_embeds,
        static_pos_ids=static_pos_ids,
        static_attn_mask=static_attn_mask,
        static_cache_pos=static_cache_pos,
        static_out=static_out,
        static_grad_out=static_grad_out,
        static_embed_grad=static_embed_grad,
        flat_grad_buffers=flat_grad_buffers,
        grad_specs=grad_specs,
    )


def run_graphed_inkling2_text_model(
    model: nn.Module,
    upstream: Callable,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    supports_attention: Callable[[nn.Module, torch.Tensor], bool],
    max_tokens: int | None = None,
):
    """Run ``model`` through a captured forward/backward CUDA graph when eligible, else fall back to ``upstream``."""
    if not inkling2_cuda_graphs_enabled():
        report_backend("inkling2_cudagraph", "eager", reason="env_disabled")
        return None
    if (
        not model.training
        or not torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or in_inkling2_graph_capture()
        or not torch.cuda.is_available()
        or _is_multi_rank()
        or _has_global_hooks()
    ):
        return None
    if len(args) > 1 or (len(args) == 1 and "input_ids" in kwargs):
        return None
    if any(k not in _ALLOWED_KWARGS for k in kwargs):
        return None

    input_ids = args[0] if len(args) == 1 else kwargs.get("input_ids")
    inputs_embeds = kwargs.get("inputs_embeds")
    if (input_ids is None) == (inputs_embeds is None):
        return None
    if kwargs.get("cache") is not None or kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
        return None
    if (
        kwargs.get("output_attentions")
        or kwargs.get("output_hidden_states")
        or kwargs.get("output_router_logits")
        or kwargs.get("return_dict") is False
        or getattr(model.config, "output_attentions", False)
        or getattr(model.config, "output_hidden_states", False)
        or getattr(model.config, "output_router_logits", False)
    ):
        return None

    ref_tensor = inputs_embeds if inputs_embeds is not None else input_ids
    if not isinstance(ref_tensor, torch.Tensor) or not ref_tensor.is_cuda or ref_tensor.ndim < 2:
        return None
    batch, seq_len = int(ref_tensor.shape[0]), int(ref_tensor.shape[1])
    num_tokens = batch * seq_len
    effective_max_tokens = _resolved_max_tokens(ref_tensor.device, max_tokens)
    if num_tokens <= 0 or num_tokens > effective_max_tokens:
        if num_tokens > effective_max_tokens:
            report_backend("inkling2_cudagraph", "eager", reason="tokens_above_threshold", tokens=num_tokens)
        return None
    # ``_cuda_document_limits`` avoids host-syncing ``torch.nonzero`` only on single-row (B=1) packed/unpacked inputs.
    if batch != 1:
        return None

    position_ids = kwargs.get("position_ids")
    attention_mask = kwargs.get("attention_mask")
    cache_position = kwargs.get("cache_position")
    if position_ids is not None and (
        not isinstance(position_ids, torch.Tensor)
        or not position_ids.is_cuda
        or position_ids.ndim != 2
        or position_ids.shape[0] != 1
    ):
        return None
    if attention_mask is not None and (
        not isinstance(attention_mask, torch.Tensor) or not attention_mask.is_cuda or attention_mask.ndim != 2
    ):
        return None
    if cache_position is not None and (not isinstance(cache_position, torch.Tensor) or not cache_position.is_cuda):
        return None

    state = _get_state(model)
    if state.disabled:
        return None

    # Fast check before embedding lookup: skip immediately while gradient checkpointing is active (e.g. step 1-2).
    if any(getattr(layer, "gradient_checkpointing", False) for layer in getattr(model, "layers", ())):
        return None

    if inputs_embeds is None:
        inputs_embeds = model.embed_tokens(input_ids)
    if not isinstance(inputs_embeds, torch.Tensor) or not inputs_embeds.is_cuda or inputs_embeds.ndim != 3:
        return None
    if not supports_attention(model, inputs_embeds):
        return None

    autocast_on = torch.is_autocast_enabled("cuda")
    autocast_dtype = torch.get_autocast_dtype("cuda") if autocast_on else inputs_embeds.dtype
    key = (
        tuple(inputs_embeds.shape),
        inputs_embeds.dtype,
        inputs_embeds.device.index,
        inputs_embeds.requires_grad,
        None if position_ids is None else (tuple(position_ids.shape), position_ids.dtype),
        None if attention_mask is None else (tuple(attention_mask.shape), attention_mask.dtype),
        None if cache_position is None else (tuple(cache_position.shape), cache_position.dtype),
        autocast_on,
        autocast_dtype,
    )

    captured = state.captured
    if captured is not None and captured.key == key and _fast_replay_eligible(model, captured):
        state.replay_count += 1
        out = _ReplayInkling2Trunk.apply(
            captured, inputs_embeds, position_ids, attention_mask, cache_position, *captured.trainable_params
        )
        return captured.output_cls(last_hidden_state=out)

    if captured is not None and captured.key != key:
        state.captured = None
        state.shape_changes += 1
        if state.shape_changes >= _MAX_SHAPE_CHANGES:
            state.disabled = True
            report_backend("inkling2_cudagraph", "eager", reason="dynamic_shapes")
            return None

    try:
        captured = _capture_trunk(
            model,
            upstream,
            key=key,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache_position=cache_position,
            autocast_on=autocast_on,
            autocast_dtype=autocast_dtype,
        )
    except RuntimeError as exc:
        logger.warning(
            f"Inkling 2 CUDA graph capture failed ({type(exc).__name__}: {exc}); falling back to eager. "
            "Set HALO_INKLING2_CUDA_GRAPHS=0 to silence this."
        )
        state.captured = None
        state.disabled = True
        report_backend("inkling2_cudagraph", "eager", reason="capture_failed")
        return None

    if captured is None:
        return None

    state.captured = captured
    state.capture_count += 1
    state.replay_count += 1
    report_backend(
        "inkling2_cudagraph",
        "captured",
        tokens=num_tokens,
        layers=len(getattr(model, "layers", ())),
        params=len(captured.trainable_params),
    )
    out = _ReplayInkling2Trunk.apply(
        captured, inputs_embeds, position_ids, attention_mask, cache_position, *captured.trainable_params
    )
    return captured.output_cls(last_hidden_state=out)
