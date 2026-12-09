"""Scoped per-layer CUDA graph capture for sync-free sub-blocks between EP dispatch/combine boundaries.

Shares one graph pool per shape and single-layer parameter/gradient staging slabs so FSDP2 address churn
causes zero recaptures and peak memory overhead stays well below 1 GiB."""

from __future__ import annotations

import contextlib
import gc
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.hardware import device_capability
from halo.log import report_backend
from halo.models.gradient_checkpointing import in_backward_pass

logger = logging.getLogger(__name__)

DEFAULT_SCOPED_CUDA_GRAPH_MAX_TOKENS = 4096
# Exact compute-capability gate: SM90 (H100/H200) and SM100/SM103 (B200/B300); SM120 stays eager (GPU-bound).
_SUPPORTED_CAPS = frozenset({(9, 0), (10, 0), (10, 3)})
_MIN_FREE_BYTES, _SMALL_GPU_BYTES, _PER_LAYER_OUT_MAX_BYTES = 2 * 2**30, 32 * 2**30, 1 << 20
_MAX_SHAPE_CHANGES = 2
_GROUP_ATTR, _LAYER_IDX_ATTR = "_halo_scoped_graph_group", "_halo_scoped_graph_layer_idx"
_BENIGN_HOOK_MODULES = frozenset({"halo.models.moe.router_aux_gradient", "halo.callbacks.moe_metrics"})
BENIGN_DECODER_KWARGS = frozenset(
    [
        "cache_position",
        "output_attentions",
        "output_hidden_states",
        "output_router_logits",
        "use_cache",
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "max_length_q",
        "max_length_k",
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
    ]
)
_CopyPlan = tuple[tuple[list[torch.Tensor], tuple[int, ...]], ...]


def scoped_cuda_graphs_enabled() -> bool:
    """Resolved ``HALO_SCOPED_CUDA_GRAPHS`` kill-switch (default on; ``0`` forces eager everywhere)."""
    return env_flag("HALO_SCOPED_CUDA_GRAPHS", default=True)


def device_supports_scoped_cuda_graphs(device: torch.device) -> bool:
    """True on SM90 and SM100/103 CUDA devices; false on SM120 and unlisted architectures."""
    return device.type == "cuda" and device_capability(device) in _SUPPORTED_CAPS


def _has_global_hooks() -> bool:
    h = nn.modules.module
    return bool(
        h._global_forward_hooks
        or h._global_forward_pre_hooks
        or h._global_backward_hooks
        or h._global_backward_pre_hooks
    )


def _submodule_hooks_ok(mod: nn.Module, allow_rec: bool) -> bool:
    if mod._forward_pre_hooks or mod._backward_hooks or mod._backward_pre_hooks:
        return False
    if not mod._forward_hooks:
        return True
    if not allow_rec:
        return False
    return all(
        (
            (m := getattr(getattr(h, "func", h), "__module__", "") or "").startswith("transformers.")
            or m in _BENIGN_HOOK_MODULES
        )
        for h in mod._forward_hooks.values()
    )


def _scan_submodules(
    submodules: Sequence[nn.Module], allowed: Sequence[nn.Module] = ()
) -> tuple[tuple[tuple[nn.Module, bool], ...], tuple[nn.Dropout, ...]] | None:
    if _has_global_hooks():
        return None
    allowed_ids = {id(m) for m in allowed}
    checked, dropouts = [], []
    for root in submodules:
        for sub in root.modules():
            if hasattr(sub, "_get_fsdp_state"):
                return None
            if isinstance(sub, nn.Dropout):
                if sub.p > 0.0 and sub.training:
                    return None
                dropouts.append(sub)
            allow = id(sub) in allowed_ids
            if not _submodule_hooks_ok(sub, allow):
                return None
            checked.append((sub, allow))
    return tuple(checked), tuple(dropouts)


def submodules_graph_eligible(
    submodules: Sequence[nn.Module], *, allowed_forward_hook_modules: Sequence[nn.Module] = ()
) -> bool:
    """Verify no global hooks, disallowed module hooks, nested FSDP modules, or active dropout exist."""
    return _scan_submodules(submodules, allowed_forward_hook_modules) is not None


def _view(buf: torch.Tensor, offset: int, shape: torch.Size) -> torch.Tensor:
    out = torch.empty(0, dtype=buf.dtype, device=buf.device)
    out.set_(buf.untyped_storage(), offset, shape)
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


def _copy_plan(dsts: Sequence[torch.Tensor], srcs: Sequence[torch.Tensor]) -> _CopyPlan:
    by_dt: dict[tuple[torch.dtype, torch.dtype], tuple[list[torch.Tensor], list[int]]] = {}
    for i, (d, s) in enumerate(zip(dsts, srcs, strict=True)):
        pair = by_dt.setdefault((d.dtype, s.dtype), ([], []))
        pair[0].append(d)
        pair[1].append(i)
    return tuple((d_list, tuple(idxs)) for d_list, idxs in by_dt.values())


def _run_plan(plan: _CopyPlan, srcs: Sequence[torch.Tensor]) -> None:
    with torch.no_grad():
        for dsts, idxs in plan:
            if len(dsts) == 1:
                dsts[0].copy_(srcs[idxs[0]])
            else:
                torch._foreach_copy_(dsts, [srcs[i] for i in idxs])


def _copy_grouped(dsts: Sequence[torch.Tensor], srcs: Sequence[torch.Tensor]) -> None:
    if dsts:
        _run_plan(_copy_plan(dsts, srcs), srcs)


@dataclass
class _RegionState:
    group: ScopedGraphGroup
    layer_idx: int
    param_slots: tuple[tuple[nn.Module, str], ...]
    param_ptrs: tuple[int, ...]
    checked_submodules: tuple[tuple[nn.Module, bool], ...]
    dropout_modules: tuple[nn.Dropout, ...]
    fwd_graph: torch.cuda.CUDAGraph
    in_writers: tuple[torch.Tensor, ...]
    in_shared_const: tuple[bool, ...]
    in_diff_plan: _CopyPlan
    out_readers: tuple[torch.Tensor, ...]
    out_requires_grad: tuple[bool, ...]
    out_clone_mask: tuple[bool, ...]
    param_copy_plan: _CopyPlan
    device: torch.device
    in_readers: tuple[torch.Tensor, ...] = ()
    diff_in_indices: tuple[int, ...] = ()
    outs_live: tuple[torch.Tensor, ...] = ()
    param_readers: tuple[torch.Tensor, ...] = ()
    trainable_indices: tuple[int, ...] = ()
    bwd_graph: torch.cuda.CUDAGraph | None = None
    bwd_out_indices: tuple[int, ...] = ()
    grad_out_writers: tuple[torch.Tensor, ...] = ()
    in_grad_readers: tuple[torch.Tensor | None, ...] = ()
    grad_out_plans: _CopyPlan = ()

    def fast_eligible(self) -> bool:
        return not (_has_global_hooks() or any(d.p > 0.0 and d.training for d in self.dropout_modules)) and all(
            _submodule_hooks_ok(sub, allow) for sub, allow in self.checked_submodules
        )

    def clone_param_grads(self) -> list[torch.Tensor | None]:
        grads: list[torch.Tensor | None] = [None] * len(self.param_slots)
        with torch.no_grad():
            for src_views, p_idxs in self.grad_out_plans:
                fresh = [torch.empty_like(v) for v in src_views]
                fresh[0].copy_(src_views[0]) if len(fresh) == 1 else torch._foreach_copy_(fresh, src_views)
                for p_idx, g in zip(p_idxs, fresh, strict=True):
                    grads[p_idx] = g
        return grads


class ScopedGraphGroup:
    """Model-wide owner of one CUDA graph pool per shape and shared single-layer staging buffers."""

    def __init__(self, layers: Sequence[nn.Module] = ()):
        self.layers = tuple(layers)
        self.shape_key: tuple[Any, ...] | None = None
        self.shape_changes = self.capture_count = self.replay_count = self.recapture_count = self.data_ptr_changes = 0
        self.disabled = self._reported_captured = False
        self.pool: Any = None
        self.capture_stream: torch.cuda.Stream | None = None
        self.regions: dict[int, _RegionState] = {}
        self.pending: dict[int, _RegionState] = {}
        self.eager_calls: dict[int, int] = {}
        self.param_staging: dict[torch.dtype, torch.Tensor] = {}
        self.grad_staging: dict[torch.dtype, torch.Tensor] = {}
        self.io_staging: dict[tuple[Any, ...], tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]] = {}
        self.const_in_ptrs: dict[tuple[int, tuple[int, ...]], int] = {}
        self.last_const_tokens: dict[tuple[int, tuple[int, ...]], tuple[int, int]] = {}
        self._warmed_variants: dict[Any, tuple[tuple[Any, ...], ...]] = {}

    def reset(self) -> None:
        for d in (
            self.regions,
            self.pending,
            self.param_staging,
            self.grad_staging,
            self.io_staging,
            self.const_in_ptrs,
            self.last_const_tokens,
            self._warmed_variants,
        ):
            d.clear()
        self.pool = self.shape_key = None
        self._reported_captured = False

    def _ensure_slabs(
        self,
        device: torch.device,
        live_params: Sequence[torch.Tensor],
        probe: Callable[[nn.Module], Sequence[torch.Tensor]] | None,
    ) -> None:
        needed: dict[torch.dtype, int] = {}
        for params in ([probe(layer) for layer in self.layers] if self.layers and probe else []) + [live_params]:
            per_dt: dict[torch.dtype, int] = {}
            for p in params:
                per_dt[p.dtype] = per_dt.get(p.dtype, 0) + p.numel()
            for dt, n in per_dt.items():
                needed[dt] = max(needed.get(dt, 0), n)
        for dt, numel in needed.items():
            for store in (self.param_staging, self.grad_staging):
                if store.get(dt) is None or store[dt].numel() < numel:
                    store[dt] = torch.empty(numel, dtype=dt, device=device)

    def slab_views(
        self,
        store: dict[torch.dtype, torch.Tensor],
        tensors: Sequence[torch.Tensor],
        device: torch.device,
        req_grad: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        offs: dict[torch.dtype, int] = {}
        readers, writers = [], []
        for t in tensors:
            dt, n = t.dtype, t.numel()
            off, slab = offs.get(dt, 0), store.get(dt)
            if slab is None or off + n > slab.numel():
                slab, off = torch.empty(n, dtype=dt, device=device), 0
            else:
                offs[dt] = off + n
            readers.append(_view(slab, off, t.shape).requires_grad_(req_grad and t.requires_grad))
            writers.append(_view(slab, off, t.shape))
        return tuple(readers), tuple(writers)

    def io_views(
        self, role: str, tensors: Sequence[torch.Tensor], req_grad: bool = False
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        sig = (role, tuple((tuple(t.shape), t.dtype, t.device.index) for t in tensors))
        cached = self.io_staging.get(sig)
        if cached is not None:
            r, w = cached
            if req_grad:
                r = tuple(
                    _view(x, 0, t.shape).requires_grad_(t.requires_grad) for x, t in zip(w, tensors, strict=True)
                )
            return r, w
        w = tuple(torch.empty_like(t, memory_format=torch.contiguous_format) for t in tensors)
        r = tuple(
            _view(x, 0, t.shape).requires_grad_(req_grad and t.requires_grad) for x, t in zip(w, tensors, strict=True)
        )
        self.io_staging[sig] = (r, w)
        return r, w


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


def _layer_group(layer: nn.Module) -> tuple[ScopedGraphGroup, int]:
    g = getattr(layer, _GROUP_ATTR, None)
    if isinstance(g, ScopedGraphGroup):
        return g, int(getattr(layer, _LAYER_IDX_ATTR, 0))
    g = ScopedGraphGroup((layer,))
    setattr(layer, _GROUP_ATTR, g)
    setattr(layer, _LAYER_IDX_ATTR, 0)
    return g, 0


def scoped_graph_stats(model: nn.Module) -> dict[str, int]:
    """Return capture/replay/recapture counters for ``model`` (0s if never attached)."""
    g = getattr(model, _GROUP_ATTR, None)
    if not isinstance(g, ScopedGraphGroup):
        g = next(
            (
                getattr(s, _GROUP_ATTR, None)
                for s in model.modules()
                if isinstance(getattr(s, _GROUP_ATTR, None), ScopedGraphGroup)
            ),
            None,
        )
    if not isinstance(g, ScopedGraphGroup):
        return dict.fromkeys(
            (
                "capture_count",
                "replay_count",
                "recapture_count",
                "data_ptr_changes",
                "shape_changes",
                "regions",
                "disabled",
            ),
            0,
        )
    return {
        "capture_count": g.capture_count,
        "replay_count": g.replay_count,
        "recapture_count": g.recapture_count,
        "data_ptr_changes": g.data_ptr_changes,
        "shape_changes": g.shape_changes,
        "regions": len(g.regions),
        "disabled": int(g.disabled),
    }


def reset_scoped_graphs(model: nn.Module) -> None:
    """Release all captured scoped CUDA graphs and staging buffers attached to ``model``."""
    g = getattr(model, _GROUP_ATTR, None)
    if isinstance(g, ScopedGraphGroup):
        g.reset()
        g.eager_calls.clear()
        g.disabled = False
        g.shape_changes = g.capture_count = g.replay_count = g.recapture_count = g.data_ptr_changes = 0


def _expose_outputs(r: _RegionState, ctx: Any) -> tuple[torch.Tensor, ...]:
    outs = tuple(
        t.clone() if c else _view(t, t.storage_offset(), t.shape)
        for t, c in zip(r.out_readers, r.out_clone_mask, strict=True)
    )
    non_diff = tuple(o for o, req in zip(outs, r.out_requires_grad, strict=True) if not req)
    if non_diff:
        ctx.mark_non_differentiable(*non_diff)
    return outs


class _ReplayScopedRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r: _RegionState, n_in: int, *args: torch.Tensor):
        live_in, live_p = args[:n_in], args[n_in:]
        _run_plan(r.in_diff_plan, live_in)
        last = r.group.last_const_tokens
        with torch.no_grad():
            for i, shared in enumerate(r.in_shared_const):
                if shared:
                    t = live_in[i]
                    ckey, tok = (i, tuple(t.shape)), (t.data_ptr(), t._version)
                    if last.get(ckey) != tok:
                        r.in_writers[i].copy_(t)
                        last[ckey] = tok
        _run_plan(r.param_copy_plan, live_p)
        r.fwd_graph.replay()
        ctx.region = r
        return _expose_outputs(r, ctx)

    @staticmethod
    def backward(ctx, *grad_outs: torch.Tensor | None):
        r: _RegionState = ctx.region
        active = set(r.bwd_out_indices)
        for i, g in enumerate(grad_outs):
            if g is not None and r.out_requires_grad[i] and i not in active:
                raise RuntimeError(f"Scoped CUDA graph backward got unexpected grad for output {i}.")
        with torch.no_grad():
            for dst, out_i in zip(r.grad_out_writers, r.bwd_out_indices, strict=True):
                g = grad_outs[out_i]
                dst.zero_() if g is None else dst.copy_(g)
        _run_plan(r.param_copy_plan, [m._parameters[n] for m, n in r.param_slots])
        assert r.bwd_graph is not None
        r.bwd_graph.replay()
        in_grads = tuple(
            t.clone() if t is not None and ctx.needs_input_grad[2 + i] else None
            for i, t in enumerate(r.in_grad_readers)
        )
        return (None, None, *in_grads, *r.clone_param_grads())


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

        bwd_idx = tuple(i for i, go in enumerate(grad_outs) if go is not None and r.out_requires_grad[i])
        bwd_outs = tuple(r.outs_live[i] for i in bwd_idx)
        bwd_gin = tuple(grad_outs[i] for i in bwd_idx)
        go_r, go_w = g.io_views("bwd_grad_out", bwd_gin)
        _copy_grouped(go_w, bwd_gin)
        _run_plan(r.param_copy_plan, [m._parameters[n] for m, n in r.param_slots])

        diff_r = tuple(r.in_readers[i] for i in r.diff_in_indices)
        tr_r = tuple(r.param_readers[i] for i in r.trainable_indices)
        _, grad_dsts = g.slab_views(g.grad_staging, tuple(live_p[i] for i in r.trainable_indices), r.device)
        ig_r, ig_w = g.io_views("bwd_in_grad", diff_r)

        cur_s, cap_s = torch.cuda.current_stream(r.device), g.capture_stream
        assert cap_s is not None
        cap_s.wait_stream(cur_s)
        bwd_graph = torch.cuda.CUDAGraph()
        n_di, in_pres = len(diff_r), [False] * len(diff_r)
        pres_grads: dict[torch.dtype, tuple[list[torch.Tensor], list[int]]] = {}

        with torch.cuda.stream(cap_s):
            bwd_graph.capture_begin(pool=g.pool, capture_error_mode="thread_local")
            try:
                with torch.amp.autocast("cuda", enabled=False):
                    raw = torch.autograd.grad(bwd_outs, (*diff_r, *tr_r), grad_outputs=go_r, allow_unused=True)
                    in_d, in_s, p_d, p_s = [], [], [], []
                    for i, gr in enumerate(raw[:n_di]):
                        if gr is not None:
                            in_pres[i] = True
                            in_d.append(ig_w[i])
                            in_s.append(gr)
                    for i, gr in enumerate(raw[n_di:]):
                        if gr is not None:
                            dst = grad_dsts[i]
                            p_d.append(dst)
                            p_s.append(gr)
                            pair = pres_grads.setdefault(dst.dtype, ([], []))
                            pair[0].append(_view(dst, dst.storage_offset(), dst.shape))
                            pair[1].append(r.trainable_indices[i])
                    _copy_grouped(in_d, in_s)
                    _copy_grouped(p_d, p_s)
            finally:
                bwd_graph.capture_end()

        r.outs_live = r.in_readers = r.param_readers = ()
        del bwd_outs, raw
        cur_s.wait_stream(cap_s)
        bwd_graph.replay()

        ig_readers: list[torch.Tensor | None] = [None] * len(r.in_writers)
        for slot_i, orig_i in enumerate(r.diff_in_indices):
            if in_pres[slot_i]:
                ig_readers[orig_i] = ig_r[slot_i]
        r.bwd_graph, r.bwd_out_indices, r.grad_out_writers = bwd_graph, bwd_idx, go_w
        r.in_grad_readers = tuple(ig_readers)
        r.grad_out_plans = tuple((views, tuple(idxs)) for views, idxs in pres_grads.values())
        g.regions[r.layer_idx] = r
        g.capture_count += 1
        g.replay_count += 1
        in_grads = tuple(
            t.clone() if t is not None and ctx.needs_input_grad[2 + i] else None
            for i, t in enumerate(r.in_grad_readers)
        )
        return (None, None, *in_grads, *r.clone_param_grads())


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
    ephemeral_out_indices: tuple[int, ...] = (),
    layer_param_probe: Callable[[nn.Module], Sequence[torch.Tensor]] | None = None,
    max_tokens: int = DEFAULT_SCOPED_CUDA_GRAPH_MAX_TOKENS,
    warmup_eager_calls: int = 1,
    component: str = "scoped_cudagraph",
) -> tuple[torch.Tensor, ...] | None:
    """Capture or replay a sync-free per-layer region; returns ``None`` when eager fallback should run."""
    if not (scoped_cuda_graphs_enabled() and layer.training and torch.is_grad_enabled()):
        return None
    if torch.compiler.is_compiling() or in_backward_pass() or getattr(layer, "gradient_checkpointing", False):
        return None
    if not inputs or not inputs[0].is_cuda or not device_supports_scoped_cuda_graphs(inputs[0].device):
        return None
    device = inputs[0].device
    if batch_size != 1 or num_tokens <= 0 or num_tokens > max_tokens:
        if num_tokens > max_tokens:
            report_backend(component, "eager", reason="tokens_above_threshold", tokens=num_tokens)
        return None

    group, layer_idx = _layer_group(layer)
    if group.disabled:
        return None
    if group.shape_key is not None and group.shape_key != shape_key:
        group.reset()
        group.shape_changes += 1
        if group.shape_changes >= _MAX_SHAPE_CHANGES:
            group.disabled = True
            report_backend(component, "eager", reason="dynamic_shapes")
            return None
    if layer_idx in group.pending:
        group.reset()

    region = group.regions.get(layer_idx)
    if region is not None:
        if not region.fast_eligible():
            report_backend(component, "eager", reason="submodule_ineligible")
            return None
        live_params = [m._parameters[n] for m, n in region.param_slots]
        if all(p is not None for p in live_params):
            ptrs = tuple(p.data_ptr() for p in live_params)
            if ptrs != region.param_ptrs:
                group.data_ptr_changes += 1
                region.param_ptrs = ptrs
            group.replay_count += 1
            return _ReplayScopedRegion.apply(region, len(inputs), *inputs, *live_params)
        group.reset()
        group.recapture_count += 1

    scanned = _scan_submodules(submodules, allowed_forward_hook_modules)
    if scanned is None:
        report_backend(component, "eager", reason="submodule_ineligible")
        return None
    checked_submodules, dropout_modules = scanned
    slots, live_params = _collect_param_slots(submodules)

    if (seen := group.eager_calls.get(layer_idx, 0)) < warmup_eager_calls:
        group.eager_calls[layer_idx] = seen + 1
        return None

    if group.pool is None:
        free_b, total_b = torch.cuda.mem_get_info(device)
        slack = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        if free_b + slack < (_MIN_FREE_BYTES if total_b >= _SMALL_GPU_BYTES else int(total_b * 0.15)):
            report_backend(component, "eager", reason="low_memory_headroom")
            return None
        gc.collect()
        torch.cuda.empty_cache()
        group.pool, group.shape_key = torch.cuda.graph_pool_handle(), shape_key
        if group.capture_stream is None or group.capture_stream.device != device:
            group.capture_stream = torch.cuda.Stream(device=device)
        group._ensure_slabs(device, live_params, layer_param_probe)

    ac_on = torch.is_autocast_enabled("cuda")
    ac_dt = torch.get_autocast_dtype("cuda") if ac_on else inputs[0].dtype

    try:
        in_r, in_w = (list(x) for x in group.io_views("fwd_in", inputs, req_grad=True))
        in_shared, diff_d, diff_i = [], [], []
        for idx, t in enumerate(inputs):
            ckey = (idx, tuple(t.shape))
            if t.requires_grad:
                in_shared.append(False)
                diff_d.append(in_w[idx])
                diff_i.append(idx)
            elif group.const_in_ptrs.setdefault(ckey, t.data_ptr()) == t.data_ptr():
                in_shared.append(True)
                group.last_const_tokens.pop(ckey, None)
            else:
                w = torch.empty_like(t, memory_format=torch.contiguous_format)
                in_w[idx], in_r[idx] = w, _view(w, 0, t.shape)
                in_shared.append(False)
                diff_d.append(w)
                diff_i.append(idx)
        in_readers, in_writers = tuple(in_r), tuple(in_w)
        in_diff_plan = tuple(
            (dl, tuple(diff_i[i] for i in sub)) for dl, sub in _copy_plan(diff_d, [inputs[i] for i in diff_i])
        )

        p_readers, p_writers = group.slab_views(group.param_staging, live_params, device, req_grad=True)
        p_plan = _copy_plan(p_writers, live_params)
        diff_in_idx = tuple(i for i, t in enumerate(inputs) if t.requires_grad)
        tr_idx = tuple(i for i, p in enumerate(live_params) if p.requires_grad)
        _copy_grouped(in_writers, inputs)
        _run_plan(p_plan, live_params)

        cur_s, cap_s = torch.cuda.current_stream(device), group.capture_stream
        assert cap_s is not None
        cap_s.wait_stream(cur_s)
        vkey = (
            tuple((p.shape, p.dtype) for p in live_params),
            getattr(layer, "attention_type", getattr(layer, "layer_type", None)),
        )

        with torch.cuda.stream(cap_s):
            if (out_specs := group._warmed_variants.get(vkey)) is None:
                with _swap_params(slots, p_readers), torch.amp.autocast("cuda", enabled=ac_on, dtype=ac_dt):
                    w_outs = region_fn(*(t.clone() if t.requires_grad else t for t in in_readers))
                w_diff = tuple(o for o in w_outs if o.requires_grad)
                w_tgt = tuple(in_readers[i] for i in diff_in_idx) + tuple(p_readers[i] for i in tr_idx)
                if w_diff and w_tgt:
                    with torch.amp.autocast("cuda", enabled=False):
                        torch.autograd.grad(
                            w_diff, w_tgt, grad_outputs=tuple(torch.ones_like(o) for o in w_diff), allow_unused=True
                        )
                out_specs = tuple((o.shape, o.dtype, o.device, bool(o.requires_grad), o.nbytes) for o in w_outs)
                group._warmed_variants[vkey] = out_specs
                del w_outs, w_diff, w_tgt
                cap_s.synchronize()
                torch.cuda.empty_cache()

            sh_r, sh_w = group.io_views(
                "fwd_out", tuple(torch.empty(1, dtype=s[1], device=s[2]).expand(s[0]) for s in out_specs)
            )
            ephem = set(ephemeral_out_indices)
            out_r, out_w, out_c = [], [], []
            for idx, (s, sr, sw) in enumerate(zip(out_specs, sh_r, sh_w, strict=True)):
                if idx in ephem:
                    out_r.append(sr)
                    out_w.append(sw)
                    out_c.append(False)
                elif s[4] <= _PER_LAYER_OUT_MAX_BYTES:
                    w = torch.empty(s[0], dtype=s[1], device=s[2])
                    out_w.append(w)
                    out_r.append(_view(w, 0, s[0]))
                    out_c.append(False)
                else:
                    out_r.append(sr)
                    out_w.append(sw)
                    out_c.append(True)

            fwd_graph = torch.cuda.CUDAGraph()
            fwd_graph.capture_begin(pool=group.pool, capture_error_mode="thread_local")
            try:
                with _swap_params(slots, p_readers), torch.amp.autocast("cuda", enabled=ac_on, dtype=ac_dt):
                    outs_live = region_fn(*(t.clone() if t.requires_grad else t for t in in_readers))
                    _copy_grouped(out_w, outs_live)
            finally:
                fwd_graph.capture_end()

        cur_s.wait_stream(cap_s)
        fwd_graph.replay()
    except RuntimeError as exc:
        logger.warning(
            f"Scoped CUDA graph capture failed at layer {layer_idx} ({type(exc).__name__}: {exc}); falling back to eager."
        )
        group.reset()
        group.disabled = True
        report_backend(component, "eager", reason="capture_failed")
        return None

    pending = _RegionState(
        group,
        layer_idx,
        tuple(slots),
        tuple(p.data_ptr() for p in live_params),
        checked_submodules,
        dropout_modules,
        fwd_graph,
        in_writers,
        tuple(in_shared),
        in_diff_plan,
        tuple(out_r),
        tuple(s[3] for s in out_specs),
        tuple(out_c),
        p_plan,
        device,
        in_readers,
        diff_in_idx,
        outs_live,
        p_readers,
        tr_idx,
    )
    group.pending[layer_idx] = pending
    if not group._reported_captured:
        group._reported_captured = True
        report_backend(component, "captured", tokens=num_tokens, layers=len(group.layers) or 1)
    return _CaptureBwdScopedRegion.apply(pending, len(inputs), *inputs, *live_params)
