"""Scoped per-layer CUDA graph capture for sync-free sub-blocks between EP dispatch/combine boundaries.

Shares one graph pool per shape and per-variant static parameter/gradient buffers so FSDP2 address churn
causes zero recaptures and peak memory overhead stays well below 1 GiB."""

from __future__ import annotations

import contextlib
import gc
import logging
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.hardware import device_capability
from halo.log import report_backend
from halo.models.gradient_checkpointing import in_backward_pass

logger = logging.getLogger(__name__)

DEFAULT_SCOPED_CUDA_GRAPH_MAX_TOKENS = 4096
_SUPPORTED_CAPS = frozenset({(9, 0), (10, 0), (10, 3)})
_MIN_FREE_BYTES, _SMALL_GPU_BYTES, _SMALL_GRAD_BYTES = 2 * 2**30, 32 * 2**30, 1 << 20
_GROUP_ATTR, _LAYER_IDX_ATTR = "_halo_scoped_graph_group", "_halo_scoped_graph_layer_idx"
_BENIGN_HOOK_MODULES = frozenset({"halo.models.moe.router_aux_gradient", "halo.callbacks.moe_metrics"})
BENIGN_DECODER_KWARGS = frozenset(
    str.split(
        "cache_position output_attentions output_hidden_states output_router_logits use_cache cu_seq_lens_q "
        "cu_seq_lens_k max_length_q max_length_k num_items_in_batch return_token_accuracy use_token_scaling "
        "ignore_index lse_square_scale label_smoothing accum_dtype ce_weight return_z_loss ce_impl ce_mode "
        "reduction logits_to_keep skip_logits labels"
    )
)


def scoped_cuda_graphs_enabled() -> bool:
    """Resolved ``HALO_SCOPED_CUDA_GRAPHS`` kill-switch (default on; ``0`` forces eager everywhere)."""
    return env_flag("HALO_SCOPED_CUDA_GRAPHS", default=True)


def device_supports_scoped_cuda_graphs(device: torch.device) -> bool:
    """True on SM90 and SM100/103 CUDA devices; false on SM120 and unlisted architectures."""
    return device.type == "cuda" and device_capability(device) in _SUPPORTED_CAPS


def _scan_submodules(submodules: Sequence[nn.Module], allowed: Sequence[nn.Module] = ()) -> bool:
    h = nn.modules.module
    if (
        h._global_forward_hooks
        or h._global_forward_pre_hooks
        or h._global_backward_hooks
        or h._global_backward_pre_hooks
    ):
        return False
    allowed_ids = {id(m) for m in allowed}
    for root in submodules:
        for sub in root.modules():
            if (
                hasattr(sub, "_get_fsdp_state")
                or (isinstance(sub, nn.Dropout) and sub.p > 0.0 and sub.training)
                or sub._forward_pre_hooks
                or sub._backward_hooks
                or sub._backward_pre_hooks
            ):
                return False
            if sub._forward_hooks and (
                id(sub) not in allowed_ids
                or any(
                    not (m := getattr(getattr(fn, "func", fn), "__module__", "") or "").startswith("transformers.")
                    and m not in _BENIGN_HOOK_MODULES
                    for fn in sub._forward_hooks.values()
                )
            ):
                return False
    return True


def _view(buf: torch.Tensor, offset: int, shape: torch.Size, stride: tuple[int, ...] | None = None) -> torch.Tensor:
    out = torch.empty(0, dtype=buf.dtype, device=buf.device)
    out.set_(buf.untyped_storage(), offset, shape) if stride is None else out.set_(
        buf.untyped_storage(), offset, shape, stride
    )
    return out


def _collect_param_slots(submodules: Sequence[nn.Module]) -> tuple[list[tuple[nn.Module, str]], list[torch.Tensor]]:
    slots, params, seen = [], [], set()
    for root in submodules:
        for mod in root.modules():
            for name, p in mod._parameters.items():
                if p is not None and id(p) not in seen:
                    seen.add(id(p))
                    slots.append((mod, name))
                    params.append(p)
    return slots, params


@contextlib.contextmanager
def _swap_params(slots: Sequence[tuple[nn.Module, str]], repls: Sequence[torch.Tensor]):
    saved = [mod._parameters[name] for mod, name in slots]
    try:
        for (mod, name), r in zip(slots, repls, strict=True):
            mod._parameters[name] = r
        yield
    finally:
        for (mod, name), orig in zip(slots, saved, strict=True):
            mod._parameters[name] = orig


def _copy_tensors(dsts: Sequence[torch.Tensor], srcs: Sequence[torch.Tensor]) -> None:
    by_dt: dict[tuple[torch.dtype, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    for d, s in zip(dsts, srcs, strict=True):
        if d.data_ptr() != s.data_ptr():
            pair = by_dt.setdefault((d.dtype, s.dtype), ([], []))
            pair[0].append(d)
            pair[1].append(s)
    with torch.no_grad():
        for d_list, s_list in by_dt.values():
            torch._foreach_copy_(d_list, s_list)


def _pack_grads_for_graph(param_grads, trainable_indices, grad_bufs):
    buckets: dict[tuple[torch.dtype, bool], list[tuple[int, torch.Tensor]]] = {}
    for slot_i, gr in enumerate(param_grads):
        if gr is not None:
            buckets.setdefault((gr.dtype, gr.nbytes <= _SMALL_GRAD_BYTES), []).append((trainable_indices[slot_i], gr))
    flats, specs, dst_by_dt, src_by_dt = [], [], {}, {}
    for buf_i, ((dtype, is_small), items) in enumerate(buckets.items()):
        flat, off = grad_bufs[(dtype, is_small)], 0
        for p_idx, gr in items:
            n = gr.numel()
            dst_by_dt.setdefault(dtype, []).append(flat.narrow(0, off, n).view(gr.shape))
            src_by_dt.setdefault(dtype, []).append(gr)
            specs.append((p_idx, buf_i, off, n, gr.shape))
            off += n
        flats.append((flat, off))
    with torch.no_grad():
        for dt, dsts in dst_by_dt.items():
            torch._foreach_copy_(dsts, src_by_dt[dt])
    return tuple(flats), tuple(specs)


def _eager_bwd_fallback(r: _RegionState, bwd_outs, bwd_gin, diff_r, tr_r, diff_idx, tr_idx, needs_grad):
    with torch.amp.autocast("cuda", enabled=False):
        raw = torch.autograd.grad(bwd_outs, (*diff_r, *tr_r), grad_outputs=bwd_gin, allow_unused=True)
    n_di = len(diff_r)
    in_g: list[torch.Tensor | None] = [None] * len(r.in_writers)
    for i, orig_i in enumerate(diff_idx):
        if raw[i] is not None and needs_grad[2 + orig_i]:
            in_g[orig_i] = raw[i]
    p_g: list[torch.Tensor | None] = [None] * len(r.param_slots)
    for i, p_idx in enumerate(tr_idx):
        p_g[p_idx] = raw[n_di + i]
    return (None, None, *in_g, *p_g)


class _RegionState:
    def __init__(
        self, group, layer_idx, vkey, component, slots, p_writers, fwd_graph, in_w, outs_live, device, cap_ctx
    ):
        self.group, self.layer_idx, self.vkey, self.component = group, layer_idx, vkey, component
        self.param_slots, self.param_writers, self.fwd_graph, self.in_writers = (
            tuple(slots),
            p_writers,
            fwd_graph,
            in_w,
        )
        self.out_readers = tuple(_view(t, t.storage_offset(), t.shape, t.stride()) for t in outs_live)
        self.out_requires_grad = tuple(bool(o.requires_grad) for o in outs_live)
        self.device, self.capture_ctx, self.bwd = device, cap_ctx, None

    def bwd_returns(self, needs_grad: tuple[bool, ...]) -> tuple[torch.Tensor | None, ...]:
        _, _, _, ig_readers, flat_bufs, grad_specs = self.bwd
        in_g = tuple(t.clone() if t is not None and needs_grad[2 + i] else None for i, t in enumerate(ig_readers))
        p_g: list[torch.Tensor | None] = [None] * len(self.param_slots)
        with torch.no_grad():
            clones = [buf.narrow(0, 0, sz).clone() for buf, sz in flat_bufs]
        for p_idx, buf_i, off, n, shape in grad_specs:
            p_g[p_idx] = clones[buf_i].narrow(0, off, n).view(shape)
        return (None, None, *in_g, *p_g)


class ScopedGraphGroup:
    """Model-wide owner of one CUDA graph pool per shape and per-variant static parameter/gradient buffers."""

    def __init__(self, layers: Sequence[nn.Module] = ()):
        self.layers = tuple(layers)
        self.shape_key = self.pool = self.capture_stream = self.disable_reason = None
        self.capture_count, self.disabled, self._reported_captured = 0, False, False
        self.regions, self.pending, self.eager_calls = {}, {}, {}
        self.staging, self.grad_bufs, self._warmed_variants = {}, {}, set()

    def reset(self) -> None:
        for d in (self.regions, self.pending, self.staging, self.grad_bufs, self._warmed_variants):
            d.clear()
        self.pool = self.shape_key = None
        self._reported_captured = False

    def disable(self, component: str, reason: str) -> None:
        self.reset()
        self.capture_stream = None
        self.disabled, self.disable_reason = True, reason
        report_backend(component, "eager", reason=reason)

    def views(self, key: Any, tensors: Sequence[torch.Tensor], req_grad: bool = False):
        if (writers := self.staging.get(key)) is None:
            writers = self.staging[key] = tuple(
                torch.empty_like(t, memory_format=torch.contiguous_format) for t in tensors
            )
        readers = tuple(
            _view(w, 0, t.shape).requires_grad_(req_grad and t.requires_grad)
            for w, t in zip(writers, tensors, strict=True)
        )
        return readers, writers

    def ensure_grad_bufs(self, vkey: Any, trainable: Sequence[torch.Tensor], device: torch.device):
        needed: dict[tuple[torch.dtype, bool], int] = {}
        for p in trainable:
            k = (p.dtype, p.nbytes <= _SMALL_GRAD_BYTES)
            needed[k] = needed.get(k, 0) + p.numel()
        store = self.grad_bufs.setdefault(vkey, {})
        for k, n in needed.items():
            if store.get(k) is None or store[k].numel() < n:
                store[k] = torch.empty(n, dtype=k[0], device=device)
        return store


def attach_scoped_graph_group(model: nn.Module, layers: Sequence[nn.Module]) -> ScopedGraphGroup:
    """Attach one shared :class:`ScopedGraphGroup` to ``model`` and each decoder layer in ``layers``."""
    group = getattr(model, _GROUP_ATTR, None)
    if isinstance(group, ScopedGraphGroup) and group.layers == tuple(layers):
        return group
    group = ScopedGraphGroup(layers)
    setattr(model, _GROUP_ATTR, group)
    for idx, layer in enumerate(layers):
        setattr(layer, _GROUP_ATTR, group)
        setattr(layer, _LAYER_IDX_ATTR, idx)
    return group


def _expose_outputs(r: _RegionState, ctx: Any) -> tuple[torch.Tensor, ...]:
    outs = tuple(_view(t, t.storage_offset(), t.shape, t.stride()) for t in r.out_readers)
    if non_diff := tuple(o for o, req in zip(outs, r.out_requires_grad, strict=True) if not req):
        ctx.mark_non_differentiable(*non_diff)
    return outs


class _ReplayScopedRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r: _RegionState, n_in: int, *args: torch.Tensor):
        _copy_tensors(r.in_writers, args[:n_in])
        _copy_tensors(r.param_writers, args[n_in:])
        r.fwd_graph.replay()
        ctx.region = r
        return _expose_outputs(r, ctx)

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        r: _RegionState = ctx.region
        bwd_graph, bwd_idx, go_w, _, _, _ = r.bwd
        active = set(bwd_idx)
        if any(g is not None and r.out_requires_grad[i] and i not in active for i, g in enumerate(grad_outs)):
            raise RuntimeError("Scoped CUDA graph backward got unexpected gradient output.")
        with torch.no_grad():
            for dst, out_i in zip(go_w, bwd_idx, strict=True):
                dst.zero_() if (g := grad_outs[out_i]) is None else dst.copy_(g)
        _copy_tensors(r.param_writers, [m._parameters[n] for m, n in r.param_slots])
        bwd_graph.replay()
        return r.bwd_returns(ctx.needs_input_grad)


class _CaptureBwdScopedRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r: _RegionState, n_in: int, *args: torch.Tensor):
        ctx.region, ctx.live_params = r, args[n_in:]
        return _expose_outputs(r, ctx)

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        r: _RegionState = ctx.region
        live_p, ctx.region, ctx.live_params = ctx.live_params, None, None
        g = r.group
        g.pending.pop(r.layer_idx, None)
        assert r.capture_ctx is not None
        in_readers, diff_idx, outs_live, p_readers, tr_idx = r.capture_ctx

        bwd_idx = tuple(i for i, go in enumerate(grad_outs) if go is not None and r.out_requires_grad[i])
        bwd_outs, bwd_gin = tuple(outs_live[i] for i in bwd_idx), tuple(grad_outs[i] for i in bwd_idx)
        diff_r, tr_r = tuple(in_readers[i] for i in diff_idx), tuple(p_readers[i] for i in tr_idx)
        _copy_tensors(r.param_writers, [m._parameters[n] for m, n in r.param_slots])

        if g.disabled or g.capture_stream is None:
            r.capture_ctx = None
            return _eager_bwd_fallback(r, bwd_outs, bwd_gin, diff_r, tr_r, diff_idx, tr_idx, ctx.needs_input_grad)

        go_r, go_w = g.views(("bwd_go", tuple((t.shape, t.dtype, t.device.index) for t in bwd_gin)), bwd_gin)
        _copy_tensors(go_w, bwd_gin)
        ig_r, ig_w = g.views(("bwd_ig", tuple((t.shape, t.dtype, t.device.index) for t in diff_r)), diff_r)
        grad_bufs = g.ensure_grad_bufs(r.vkey, tuple(live_p[i] for i in tr_idx), r.device)
        cur_s, cap_s = torch.cuda.current_stream(r.device), g.capture_stream
        cap_s.wait_stream(cur_s)
        bwd_graph, n_di, in_pres = torch.cuda.CUDAGraph(), len(diff_r), [False] * len(diff_r)

        try:
            with torch.cuda.stream(cap_s):
                bwd_graph.capture_begin(pool=g.pool, capture_error_mode="thread_local")
                try:
                    with torch.amp.autocast("cuda", enabled=False):
                        raw = torch.autograd.grad(
                            bwd_outs, (*diff_r, *tr_r), grad_outputs=go_r, allow_unused=True, retain_graph=True
                        )
                        pairs = [(ig_w[i], gr) for i, gr in enumerate(raw[:n_di]) if gr is not None]
                        for i, gr in enumerate(raw[:n_di]):
                            in_pres[i] = gr is not None
                        if pairs:
                            _copy_tensors(*zip(*pairs, strict=True))
                        flat_bufs, grad_specs = _pack_grads_for_graph(raw[n_di:], tr_idx, grad_bufs)
                finally:
                    bwd_graph.capture_end()
            cur_s.wait_stream(cap_s)
            bwd_graph.replay()
        except Exception as exc:
            logger.warning(
                f"Scoped CUDA graph bwd capture failed at layer {r.layer_idx} ({type(exc).__name__}: {exc}); eager fallback."
            )
            g.disable(r.component, reason="bwd_capture_failed")
            r.capture_ctx = None
            return _eager_bwd_fallback(r, bwd_outs, bwd_gin, diff_r, tr_r, diff_idx, tr_idx, ctx.needs_input_grad)

        r.capture_ctx = None
        del bwd_outs, raw
        ig_readers: list[torch.Tensor | None] = [None] * len(r.in_writers)
        for slot_i, orig_i in enumerate(diff_idx):
            if in_pres[slot_i]:
                ig_readers[orig_i] = ig_r[slot_i]
        r.bwd = (bwd_graph, bwd_idx, go_w, tuple(ig_readers), flat_bufs, grad_specs)
        g.regions[r.layer_idx] = r
        g.capture_count += 1
        return r.bwd_returns(ctx.needs_input_grad)


def run_scoped_graph_region(
    *,
    layer: nn.Module,
    shape_key: tuple[Any, ...],
    num_tokens: int,
    batch_size: int,
    inputs: tuple[torch.Tensor, ...],
    submodules: Sequence[nn.Module],
    region_fn: Callable[..., tuple[torch.Tensor, ...]],
    allowed_forward_hook_modules: Sequence[nn.Module] = (),
    max_tokens: int = DEFAULT_SCOPED_CUDA_GRAPH_MAX_TOKENS,
    warmup_eager_calls: int = 1,
    component: str = "scoped_cudagraph",
) -> tuple[torch.Tensor, ...] | None:
    """Capture or replay a sync-free per-layer region; returns ``None`` when eager fallback should run."""
    if (
        not (scoped_cuda_graphs_enabled() and layer.training and torch.is_grad_enabled())
        or torch.compiler.is_compiling()
        or in_backward_pass()
        or getattr(layer, "gradient_checkpointing", False)
        or not inputs
        or not device_supports_scoped_cuda_graphs(inputs[0].device)
    ):
        return None
    device = inputs[0].device
    if batch_size != 1 or num_tokens <= 0 or num_tokens > max_tokens:
        if num_tokens > max_tokens:
            report_backend(component, "eager", reason="tokens_above_threshold", tokens=num_tokens)
        return None
    group = getattr(layer, _GROUP_ATTR, None)
    if not isinstance(group, ScopedGraphGroup) or group.disabled:
        return None
    layer_idx = int(getattr(layer, _LAYER_IDX_ATTR, 0))
    if group.shape_key is not None and group.shape_key != shape_key:
        group.disable(component, reason="dynamic_shapes")
        return None
    if layer_idx in group.pending:
        group.reset()
    if (region := group.regions.get(layer_idx)) is not None:
        live_params = [m._parameters[n] for m, n in region.param_slots]
        if all(p is not None for p in live_params):
            return _ReplayScopedRegion.apply(region, len(inputs), *inputs, *live_params)
        group.reset()
    if not _scan_submodules(submodules, allowed_forward_hook_modules):
        report_backend(component, "eager", reason="submodule_ineligible")
        return None
    slots, live_params = _collect_param_slots(submodules)
    if (seen := group.eager_calls.get(layer_idx, 0)) < warmup_eager_calls:
        group.eager_calls[layer_idx] = seen + 1
        return None

    if group.pool is None:
        free_b, total_b = torch.cuda.mem_get_info(device)
        slack = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        if free_b + slack < (_MIN_FREE_BYTES if total_b >= _SMALL_GPU_BYTES else int(total_b * 0.15)):
            group.disable(component, reason="low_memory_headroom")
            return None
        gc.collect()
        torch.cuda.empty_cache()
        group.pool, group.shape_key = torch.cuda.graph_pool_handle(), shape_key
        if group.capture_stream is None or group.capture_stream.device != device:
            group.capture_stream = torch.cuda.Stream(device=device)

    ac_on = torch.is_autocast_enabled("cuda")
    ac_dt = torch.get_autocast_dtype("cuda") if ac_on else inputs[0].dtype
    vkey = (
        tuple((p.shape, p.dtype) for p in live_params),
        getattr(layer, "attention_type", getattr(layer, "layer_type", None)),
    )

    try:
        in_readers, in_writers = group.views(
            ("fwd_in", tuple((t.shape, t.dtype, t.device.index) for t in inputs)), inputs, req_grad=True
        )
        p_readers, p_writers = group.views(("param", vkey), live_params, req_grad=True)
        diff_idx = tuple(i for i, t in enumerate(inputs) if t.requires_grad)
        tr_idx = tuple(i for i, p in enumerate(live_params) if p.requires_grad)
        _copy_tensors(in_writers, inputs)
        _copy_tensors(p_writers, live_params)
        cur_s, cap_s = torch.cuda.current_stream(device), group.capture_stream
        assert cap_s is not None
        cap_s.wait_stream(cur_s)

        def _exec():
            with _swap_params(slots, p_readers), torch.amp.autocast("cuda", enabled=ac_on, dtype=ac_dt):
                return region_fn(*(t.clone() if t.requires_grad else t for t in in_readers))

        with torch.cuda.stream(cap_s):
            if vkey not in group._warmed_variants:
                w_outs = _exec()
                w_diff = tuple(o for o in w_outs if o.requires_grad)
                w_tgt = tuple(in_readers[i] for i in diff_idx) + tuple(p_readers[i] for i in tr_idx)
                if w_diff and w_tgt:
                    with torch.amp.autocast("cuda", enabled=False):
                        torch.autograd.grad(
                            w_diff, w_tgt, grad_outputs=tuple(torch.ones_like(o) for o in w_diff), allow_unused=True
                        )
                group._warmed_variants.add(vkey)
                del w_outs, w_diff, w_tgt
                cap_s.synchronize()
                torch.cuda.empty_cache()

            fwd_graph = torch.cuda.CUDAGraph()
            fwd_graph.capture_begin(pool=group.pool, capture_error_mode="thread_local")
            try:
                outs_live = _exec()
            finally:
                fwd_graph.capture_end()
        cur_s.wait_stream(cap_s)
        fwd_graph.replay()
    except Exception as exc:
        logger.warning(
            f"Scoped CUDA graph capture failed at layer {layer_idx} ({type(exc).__name__}: {exc}); eager fallback."
        )
        group.disable(component, reason="capture_failed")
        return None

    cap_ctx = (in_readers, diff_idx, outs_live, p_readers, tr_idx)
    pending = _RegionState(
        group, layer_idx, vkey, component, slots, p_writers, fwd_graph, in_writers, outs_live, device, cap_ctx
    )
    group.pending[layer_idx] = pending
    if not group._reported_captured:
        group._reported_captured = True
        report_backend(component, "captured", tokens=num_tokens, layers=len(group.layers) or 1)
    return _CaptureBwdScopedRegion.apply(pending, len(inputs), *inputs, *live_params)
