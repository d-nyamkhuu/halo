"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.kernels.aligned_head_loss import aligned_fused_linear_cross_entropy
from halo.kernels.logprobs import (
    LABEL_IGNORE_INDEX,
    chunked_token_sum,
    cross_entropy_sum,
    logit_chunk_rows,
    supervised_rows,
)
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy
_UPSTREAM_LIGER_CAUSAL_LM_LOSS = LigerForCausalLMLoss


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN


def _plain_linear_head(model: nn.Module) -> bool:
    """Whether the output embedding computes ``hidden @ weight.T`` alone, the contraction the fused loss runs: not an
    adapter wrapper (a PEFT tuner, ``modules_to_save``) whose own forward adds or swaps weights."""
    head = model.lm_head
    return isinstance(head, nn.Linear) and type(head).forward is nn.Linear.forward


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a labelled training forward on a plain head does), and
    the family's head transform, whose vocabulary cut, scales and softcap the fused loss applies; checked before the
    backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits and not _plain_linear_head(model):
        raise ValueError(
            f"Liger fused_linear_cross_entropy contracts with lm_head.weight, but {type(model).__name__}'s output "
            f"embedding is a {type(model.lm_head).__name__}, whose own forward the fused loss would skip. Leave "
            f"skip_logits unset, or remove lm_head from the adapter's targets."
        )
    if skip_logits is None:
        skip_logits = model.training and has_labels and _plain_linear_head(model)
    return skip_logits, resolve_head_transform_spec(type(model)).transform(model.config)


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


_UNSUPPORTED_ALIGNED_LOSS_KWARGS = frozenset(
    {"ce_weight", "use_token_scaling", "return_z_loss", "ce_impl", "ce_mode", "reduction"}
)


def _uses_aligned_cuda_loss(hidden: torch.Tensor, kwargs: dict) -> bool:
    """Use the aligned bounded-chunk path on CUDA when Liger is unmocked and no exotic CE option is requested."""
    if not hidden.is_cuda or LigerForCausalLMLoss is not _UPSTREAM_LIGER_CAUSAL_LM_LOSS:
        return False
    return not any(
        kwargs.get(key) is not None and kwargs.get(key) is not False for key in _UNSUPPORTED_ALIGNED_LOSS_KWARGS
    )


def _fused_causal_lm_loss(
    model: nn.Module,
    transform,
    hidden_states: torch.Tensor,
    labels,
    shift_labels,
    kwargs: dict,
    selected_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them."""
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    # LigerForCausalLMLoss applies the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean would
    # normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under use_liger_kernel.
    # Only the supervised rows reach it: the kernel runs the head GEMM on every row it is given, ignored ones included.
    # The head transform in the order HeadTransform.project applies it: the vocabulary cut as the weight's kept rows,
    # the logit scale folded onto the hidden states, the softcap inside the kernel, in fp32.
    hidden_size = model.lm_head.weight.shape[-1]  # off the head: a composite wrapper's config.hidden_size is its own
    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:]
    shift_labels = shift_labels.to(hidden_states.device)
    if selected_rows is not None and selected_rows.numel() > 0:
        rows = selected_rows.to(hidden_states.device, non_blocking=True)
        all_supervised = True
    else:
        rows = supervised_rows(shift_labels)
        all_supervised = False
    fused_hidden_states = transform.scale_hidden(hidden_states.reshape(-1, hidden_size).index_select(0, rows))
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    selected_targets = shift_labels.reshape(-1).index_select(0, rows)
    if _uses_aligned_cuda_loss(fused_hidden_states, kwargs):
        num_items_in_batch = kwargs.get("num_items_in_batch")
        loss, token_accuracy, _ = aligned_fused_linear_cross_entropy(
            fused_hidden_states,
            model.lm_head.weight,
            selected_targets,
            valid_vocab=transform.vocab_size,
            ignore_index=kwargs.get("ignore_index", LABEL_IGNORE_INDEX),
            lse_square_scale=kwargs.get("lse_square_scale", 0.0),
            label_smoothing=kwargs.get("label_smoothing", 0.0),
            reduction="sum" if num_items_in_batch is not None else "mean",
            softcap=transform.softcap,
            accum_dtype=kwargs.get("accum_dtype"),
            return_token_accuracy=bool(kwargs.get("return_token_accuracy", False)),
            loss_divisor=num_items_in_batch,
            all_supervised=all_supervised,
        )
        return loss, token_accuracy
    weight, _ = transform.kept_rows(model.lm_head.weight, None)
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=weight,
        labels=None,
        shift_labels=selected_targets,
        hidden_size=hidden_size,
        final_logit_softcapping=transform.softcap,
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(
    router_aux_loss_in_head: bool = False,
    fp32_logits: bool = False,
    load_balancing_loss_fn: Callable | None = None,
) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a vocabulary cut keeps the weight's first
    rows and a softcap runs in the kernel. An output embedding that is not a plain linear (an adapted head) projects.
    ``router_aux_loss_in_head`` refuses ``output_router_logits`` unless ``load_balancing_loss_fn`` computes and adds the
    aux loss inside this forward. ``fp32_logits`` casts the logits of a forward that returns them before the scale and
    softcap, as the family's own head does. The backbone takes and returns the cache under the name its forward
    declares, since remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        selected_rows = kwargs.pop("supervised_rows", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        has_labels = labels is not None or shift_labels is not None
        skip_logits, transform = _resolve_fused_scoring(self, skip_logits, has_labels)
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = aux_loss = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs, selected_rows=selected_rows
            )
        else:
            logits = transform.project(self.lm_head, kept_hidden_states, fp32=fp32_logits)
            if has_labels:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        if load_balancing_loss_fn is not None and bool(router_logits_flag):
            aux_loss = load_balancing_loss_fn(
                outputs.router_logits,
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask,
            )
            if has_labels and loss is not None:
                loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    if load_balancing_loss_fn is not None:
        # Expose output_router_logits in the signature so honors_router_logits_flag recognizes that this forward
        # computes and adds the router aux loss (unlike router_aux_loss_in_head families that refuse it).
        sig = inspect.signature(lce_forward)
        params = list(sig.parameters.values())
        params.insert(
            -1,
            inspect.Parameter(
                "output_router_logits",
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=None,
                annotation="bool | None",
            ),
        )
        lce_forward.__signature__ = sig.replace(parameters=params)

    lce_forward._halo_accepts_supervised_rows = True
    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
