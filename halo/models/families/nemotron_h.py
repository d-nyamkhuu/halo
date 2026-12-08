"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn
from transformers.activations import ReLUSquaredActivation

from halo.kernels.gated_rms_norm import gated_rms_norm, warm_gated_rms_norm_kernels
from halo.kernels.mamba2_chunk_scan import diag_tile_bytes, mamba2_chunk_scan, warm_chunk_scan_kernels
from halo.kernels.mamba_inputs import mamba_conv_scan_inputs, mamba_time_step
from halo.kernels.nemotron_rms_norm import (
    nemotron_norm_fusion_enabled,
    nemotron_rms_norm,
    residual_add_bridge,
    rms_norm_min_bytes,
    warm_nemotron_rms_norm_kernels,
)
from halo.kernels.squared_relu import squared_relu
from halo.log import report_backend
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.row_documents import row_documents
from halo.models.segment_markers import document_starts
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25
# The upstream originals, read here before apply_nemotron_h_patches replaces them.
UPSTREAM_MAMBA2_CHUNK_SCAN = nemotron_modeling.mamba2_chunk_scan
UPSTREAM_MAMBA2_SPLIT_CONV1D_SCAN_COMBINED = nemotron_modeling.mamba2_split_conv1d_scan_combined
UPSTREAM_MAMBA2_MIXER_INIT = nemotron_modeling.NemotronHMamba2Mixer.__init__
UPSTREAM_MAMBA2_MIXER_FORWARD = nemotron_modeling.NemotronHMamba2Mixer.forward
UPSTREAM_BLOCK_FORWARD = nemotron_modeling.NemotronHBlock.forward
UPSTREAM_RMSNORM_GATED_FORWARD = nemotron_modeling.NemotronHRMSNormGated.forward
UPSTREAM_NEMOTRON_MLP_FORWARD = nemotron_modeling.NemotronHMLP.forward
UPSTREAM_RADIO_LAYER_SCALE_INIT = radio_modeling.RadioLayerScale.__init__

_FUSED_RESIDUAL_MIXERS = frozenset(
    {"NemotronHMamba2Mixer", "NemotronHAttention", "NemotronHMoE", "EPNemotronHMoELayer", "NemotronHMLP"}
)
_MAX_FUSED_NORM_WIDTH = 16384
# None on a PEFT release without it, which apply_nemotron_h_patches refuses.
UPSTREAM_PEFT_MAMBA_TARGET_CHECK = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)
_row_starts = TensorMemo(lambda ids: document_starts(ids, *ids.shape, ids.device))


def _pass_chunk_states(states, log_decay, initial_states):
    """The state entering each chunk and the state past the last, by upstream's chunk-by-chunk decay matrix."""
    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(log_decay, (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    return new_states[:, :-1], new_states[:, -1]


def _chunk_scan_by_einsum(hidden_states, dt, A, B, C, chunk_size, D, initial_states):
    """Upstream's chunk scan on activated time steps, with the state contractions per group, as a group's heads share
    B and C and upstream copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head,
    p head_dim, n state; g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    states, final_state = _pass_chunk_states(states, A_cumsum[:, :, :, -1], initial_states)

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _grouped_chunk_scan(
    hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit, seq_idx=None
):
    """The scan from upstream's raw time steps: on CUDA the fused fp32 kernels, which hold no ``[chunk, chunk]`` plane
    per head and keep ``seq_idx``'s documents apart, off it upstream's chunk scan per group, which takes no ``seq_idx``.
    Returns the output and the state past the last chunk."""
    if dt.is_cuda and dt_softplus and dt.dtype != torch.float32:
        dt = mamba_time_step(dt, dt_bias, dt_limit)
    else:
        dt = dt + dt_bias.to(dt.dtype)
        if dt_softplus:
            dt = F.softplus(dt)
        dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()
    if hidden_states.is_cuda:
        starts = None if seq_idx is None else _row_starts(seq_idx)
        return mamba2_chunk_scan(hidden_states, dt, A, B, C, D, chunk_size, initial_states, starts)
    if seq_idx is not None:
        raise ValueError("The torch chunk scan keeps no documents apart; _scan_documents splits a packed row for it.")
    return _chunk_scan_by_einsum(hidden_states, dt, A, B, C, chunk_size, D, initial_states)


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16."""
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        if seq_idx is not None and seq_idx.shape != hidden_states.shape[:2]:
            raise ValueError("seq_idx must match the scan batch and sequence dimensions")
        # A CUDA training row goes to the kernels whole, with no host read of its boundaries.
        if seq_idx is not None and (not hidden_states.is_cuda or initial_states is not None or return_final_states):
            layout = _row_layout(seq_idx)
            if sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
                if initial_states is not None or return_final_states:
                    raise ValueError(
                        "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                        "training rows, which take none."
                    )
                return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
            seq_idx = None
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, seq_idx=seq_idx, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


def _has_module_hooks(module: nn.Module) -> bool:
    hooks = nn.modules.module
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    )


def _uses_conv_scan(mixer):
    conv = mixer.conv1d
    return (
        type(conv) is nn.Conv1d
        and conv.weight.is_contiguous()
        and conv.kernel_size == (4,)
        and (conv.bias is None or conv.bias.is_contiguous())
        and mixer.activation in ("silu", "swish")
        and not hasattr(conv, "_hf_hook")
        and not _has_module_hooks(conv)
    )


def _supports_conv_scan_inputs(mixer, hidden, mask):
    return (
        hidden.is_cuda
        and hidden.numel() > 0
        and hidden.dtype == mixer.conv1d.weight.dtype == torch.bfloat16
        and (mixer.conv1d.bias is None or mixer.conv1d.bias.dtype == torch.bfloat16)
        and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == torch.bfloat16)
        and _uses_conv_scan(mixer)
        and (mask is None or (mask.shape == hidden.shape[:2] and mask.dtype in (torch.bool, torch.int32, torch.int64)))
    )


def _conv_scan_fallback_reason(mixer, hidden, mask) -> str:
    conv = mixer.conv1d
    if not hidden.is_cuda:
        return "not_cuda"
    if hidden.numel() == 0:
        return "empty_input"
    if hidden.dtype != torch.bfloat16 or conv.weight.dtype != torch.bfloat16:
        return "dtype"
    if conv.bias is not None and conv.bias.dtype != torch.bfloat16:
        return "bias_dtype"
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return "autocast_dtype"
    if type(conv) is not nn.Conv1d or not conv.weight.is_contiguous() or conv.kernel_size != (4,):
        return "conv1d_layout"
    if conv.bias is not None and not conv.bias.is_contiguous():
        return "conv1d_bias_layout"
    if mixer.activation not in ("silu", "swish"):
        return "activation"
    if hasattr(conv, "_hf_hook") or _has_module_hooks(conv):
        return "conv1d_hooks"
    if mask is not None and (
        mask.shape != hidden.shape[:2] or mask.dtype not in (torch.bool, torch.int32, torch.int64)
    ):
        return "mask"
    return "unsupported"


def _conv_scan_training(mixer, hidden, mask, seq_idx):
    if seq_idx is not None and seq_idx.shape != hidden.shape[:2]:
        raise ValueError("seq_idx must match the scan batch and sequence dimensions")
    report_backend("mamba", "conv_scan_training", diag_tile=f"{diag_tile_bytes(hidden) // (1024 * 1024)}MiB")
    starts = None if seq_idx is None else _row_starts(seq_idx)
    projected = mixer.in_proj(nemotron_modeling.apply_mask_to_padding_states(hidden, mask))
    gate, y, steps = mamba_conv_scan_inputs(
        projected,
        mixer.intermediate_size,
        mixer.conv_dim,
        mixer.conv1d.weight.squeeze(1),
        mixer.conv1d.bias,
        mixer.dt_bias,
        mixer.time_step_limit,
        starts,
        mask,
    )
    groups = mixer.n_groups * mixer.ssm_state_size
    x, b, c = y.split((mixer.intermediate_size, groups, groups), -1)
    with torch.autocast(hidden.device.type, enabled=False):
        out, _ = mamba2_chunk_scan(
            x.unflatten(-1, (mixer.num_heads, mixer.head_dim)),
            steps,
            -mixer.A_log.float().exp(),
            b.unflatten(-1, (mixer.n_groups, mixer.ssm_state_size)),
            c.unflatten(-1, (mixer.n_groups, mixer.ssm_state_size)),
            mixer.D,
            mixer.chunk_size,
            document_starts=starts,
        )
    if (
        nemotron_norm_fusion_enabled()
        and hidden.is_cuda
        and isinstance(mixer.norm, nemotron_modeling.NemotronHRMSNormGated)
        and not _module_has_hooks(mixer.norm)
    ):
        normed = gated_rms_norm(
            out.flatten(-2),
            gate,
            mixer.norm.weight,
            mixer.norm.variance_epsilon,
            mixer.norm.group_size,
            out_dtype=hidden.dtype,
        )
    else:
        normed = mixer.norm(out.flatten(-2), gate).to(hidden.dtype)
    return mixer.out_proj(normed)


def _module_has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _can_fuse_block_norm(block: nn.Module, hidden_states: torch.Tensor) -> bool:
    norm = block.norm
    return (
        hidden_states.is_cuda
        and nemotron_norm_fusion_enabled()
        and isinstance(norm, nemotron_modeling.NemotronHRMSNorm)
        and not _module_has_hooks(norm)
        and norm.weight is not None
        and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and hidden_states.dtype == norm.weight.dtype
        and 0 < hidden_states.shape[-1] <= _MAX_FUSED_NORM_WIDTH
        and hidden_states.numel() * hidden_states.element_size() > rms_norm_min_bytes(hidden_states.device)
    )


def _patch_block() -> None:
    """On CUDA, fuse ``NemotronHBlock``'s pre-norm with its backward residual-gradient add in one Triton kernel."""
    block_cls = nemotron_modeling.NemotronHBlock
    original_forward = block_cls.forward

    @functools.wraps(original_forward)
    def forward(
        self,
        hidden_states,
        cache=None,
        attention_mask=None,
        position_ids=None,
        use_cache=False,
        **kwargs,
    ):
        if cache is not None or "past_key_values" in kwargs or not _can_fuse_block_norm(self, hidden_states):
            return original_forward(
                self,
                hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )
        residual = hidden_states
        fuse_res = (
            torch.is_grad_enabled() and residual.requires_grad and type(self.mixer).__name__ in _FUSED_RESIDUAL_MIXERS
        )
        grad_box: list[torch.Tensor | None] | None = [None] if fuse_res else None
        normed = nemotron_rms_norm(hidden_states, self.norm.weight, self.norm.variance_epsilon, grad_box=grad_box)
        if self.block_type == "linear_attention":
            mixer_out = self.mixer(normed, cache=cache, attention_mask=attention_mask, **kwargs)
        elif self.block_type == "full_attention":
            mixer_out, _ = self.mixer(
                hidden_states=normed,
                cache=cache,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=use_cache,
                **kwargs,
            )
        else:
            mixer_out = self.mixer(normed)
        if grad_box is not None and normed.requires_grad and mixer_out.requires_grad:
            return residual_add_bridge(mixer_out, residual, grad_box)
        return residual + mixer_out

    patch_layer_forward(block_cls, forward)


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(map(float, config.time_step_limit))

    @functools.wraps(original_forward)
    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        if self.training and cache is None and "cache_params" not in kwargs:
            if _supports_conv_scan_inputs(self, hidden_states, attention_mask):
                return _conv_scan_training(self, hidden_states, attention_mask, kwargs.get("seq_idx"))
            report_backend("mamba", "upstream", reason=_conv_scan_fallback_reason(self, hidden_states, attention_mask))
        if cache is not None:
            kwargs["cache"] = cache
        return original_forward(self, hidden_states, attention_mask=attention_mask, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _patch_gated_norm() -> None:
    """On CUDA the mixer's gated norm runs one kernel each way, at upstream's roundings."""
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        if gate is None or not hidden_states.is_cuda or hidden_states.dtype != torch.float32:
            return original_forward(self, hidden_states, gate)
        return gated_rms_norm(hidden_states, gate, self.weight, self.variance_epsilon, self.group_size)

    patch_layer_forward(norm_cls, forward)


def _patch_shared_mlp() -> None:
    """On CUDA, fuse ``NemotronHMLP``'s ``ReLUSquaredActivation`` (shared experts & dense MLPs) with ``squared_relu``."""
    mlp_cls = nemotron_modeling.NemotronHMLP
    original_forward = mlp_cls.forward

    @functools.wraps(original_forward)
    def forward(self, x):
        if type(self.act_fn) is ReLUSquaredActivation and x.is_cuda:
            up = self.up_proj(x)
            if up.dtype in (torch.float32, torch.bfloat16, torch.float16):
                return self.down_proj(squared_relu(up))
            return self.down_proj(self.act_fn(up))
        return original_forward(self, x)

    patch_layer_forward(mlp_cls, forward)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def warm_mamba_scan_kernels(model: nn.Module) -> None:
    """Compile the scan's and the gated norm's kernels for each CUDA Mamba layout of ``model``, so no step compiles
    one. Rank-local."""
    layouts = {
        (
            module.num_heads,
            module.head_dim,
            module.n_groups,
            module.ssm_state_size,
            module.chunk_size,
            module.conv1d.weight.dtype,
            module.conv1d.weight.device,
        )
        for module in model.modules()
        if isinstance(module, nemotron_modeling.NemotronHMamba2Mixer)
    }
    for *layout, device in sorted(layouts, key=str):
        if device.type == "cuda":
            warm_chunk_scan_kernels(*layout, device)
    steps = {
        (m.dt_bias.device, m.num_heads, m.in_proj.weight.dtype, m.dt_bias.dtype)
        for m in model.modules()
        if isinstance(m, nemotron_modeling.NemotronHMamba2Mixer) and m.dt_bias.is_cuda
    }
    for device, heads, dtype, bias_dtype in steps:
        for projection_dtype in {dtype, torch.bfloat16, torch.float16}:
            dt = torch.zeros(1, 2, heads, device=device, dtype=projection_dtype)
            bias = torch.zeros(heads, device=device, dtype=bias_dtype)
            mamba_time_step(dt, bias, (0.0, float("inf")))
    conv_layouts = {
        (m.dt_bias.device, m.intermediate_size, m.conv_dim, m.num_heads, m.dt_bias.dtype, m.conv1d.bias is not None)
        for m in model.modules()
        if isinstance(m, nemotron_modeling.NemotronHMamba2Mixer) and m.dt_bias.is_cuda and _uses_conv_scan(m)
    }
    with torch.enable_grad():
        for device, inner, channels, heads, dtype, biased in conv_layouts:
            projected = torch.zeros(
                (1, 2, inner + channels + heads), device=device, dtype=torch.bfloat16, requires_grad=True
            )
            weight = projected.new_zeros((channels, 4), requires_grad=True)
            bias = projected.new_zeros(channels, requires_grad=True) if biased else None
            dt_bias = torch.zeros(heads, device=device, dtype=dtype, requires_grad=True)
            wrt = [projected, weight, dt_bias] + ([bias] if bias is not None else [])
            for starts in (None, torch.zeros((1, 2), device=device, dtype=torch.long)):
                for mask_dtype in (None, torch.bool, torch.int32, torch.int64):
                    mask = None if mask_dtype is None else torch.ones((1, 2), device=device, dtype=mask_dtype)
                    _, y, steps = mamba_conv_scan_inputs(
                        projected, inner, channels, weight, bias, dt_bias, (0.0, float("inf")), starts, mask
                    )
                    torch.autograd.grad(y.float().sum() + steps.sum(), wrt)
    norms = {
        (
            module.norm.weight.shape[0],
            module.norm.group_size,
            module.norm.variance_epsilon,
            module.in_proj.weight.dtype,
            module.norm.weight.dtype,
            module.in_proj.out_features,
            module.norm.weight.device,
        )
        for module in model.modules()
        if isinstance(module, nemotron_modeling.NemotronHMamba2Mixer)
    }
    for width, group_size, eps, gate_dtype, weight_dtype, gate_row_stride, device in sorted(norms, key=str):
        if device.type == "cuda":
            # The scan hands the norm its fp32 output; the gate is a slice of the input projection.
            warm_gated_rms_norm_kernels(
                width, group_size, eps, torch.float32, gate_dtype, weight_dtype, gate_row_stride, device
            )
            if nemotron_norm_fusion_enabled():
                warm_gated_rms_norm_kernels(
                    width,
                    group_size,
                    eps,
                    torch.float32,
                    gate_dtype,
                    weight_dtype,
                    gate_row_stride,
                    device,
                    out_dtype=gate_dtype,
                )
    if nemotron_norm_fusion_enabled():
        block_norms = {
            (
                block.norm.weight.shape[0],
                block.norm.variance_epsilon,
                block.norm.weight.dtype,
                block.norm.weight.device,
            )
            for block in model.modules()
            if isinstance(block, nemotron_modeling.NemotronHBlock)
            and isinstance(block.norm, nemotron_modeling.NemotronHRMSNorm)
            and block.norm.weight is not None
            and block.norm.weight.is_cuda
            and block.norm.weight.shape[0] <= _MAX_FUSED_NORM_WIDTH
        }
        with torch.enable_grad():
            for width, eps, weight_dtype, device in sorted(block_norms, key=str):
                warm_nemotron_rms_norm_kernels(width, eps, weight_dtype, weight_dtype, device)
    mlp_targets = {
        (module.up_proj.weight.device, module.up_proj.weight.dtype)
        for module in model.modules()
        if isinstance(module, nemotron_modeling.NemotronHMLP)
        and type(module.act_fn) is ReLUSquaredActivation
        and module.up_proj.weight.is_cuda
    }
    with torch.enable_grad():
        for device, weight_dtype in sorted(mlp_targets, key=str):
            for dtype in {weight_dtype, torch.bfloat16, torch.float32}:
                probe = torch.zeros((1, 4), device=device, dtype=dtype, requires_grad=True)
                torch.autograd.grad(squared_relu(probe).sum(), (probe,))


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHBlock.forward,
        ("self", "hidden_states", "cache", "attention_mask", "position_ids", "use_cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(nemotron_modeling.NemotronHMLP.forward, ("self", "x"), patch)
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_block()
    _patch_mamba_mixer()
    _patch_gated_norm()
    _patch_shared_mlp()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    register_kernel_warmup(warm_mamba_scan_kernels)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan per group and document, its gated norm, its time-step limit, Radio's "
            "lambda1, and PEFT's Mamba target check to admit out_proj"
        )
