#!/usr/bin/env python
"""Inkling 2's text and composite heads under the generic fused loss: the vocabulary-trimmed head, its fp32 softcap and
the loss and gradients its own forward gives, and an adapted head that projects instead. Liger's kernel is Triton-only,
so a torch stand-in computes its contraction here."""

import pytest
import torch
from torch import nn
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2ForCausalLM, Inkling2ForConditionalGeneration
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.dispatch import _layered_liger_config
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_TEXT, tiny_inkling2_config, tiny_inkling2_loop_config

# Tight enough that the tiny model's logits saturate it on some positions, so a dropped cap moves the loss.
_SOFTCAP = 0.75


def _stand_in(
    hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, final_logit_softcapping=None, **kw
):
    """``LigerForCausalLMLoss`` in torch: the contraction, then the softcap in fp32, as the kernel computes it."""
    logits = (hidden_states.reshape(-1, hidden_size) @ lm_head_weight.T).view(*hidden_states.shape[:-1], -1).float()
    if final_logit_softcapping is not None:
        logits = final_logit_softcapping * torch.tanh(logits / final_logit_softcapping)
    return ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kw)


def _text_model():
    return Inkling2ForCausalLM(Inkling2TextConfig(**TINY_INKLING2_TEXT, final_logit_softcapping=_SOFTCAP))


def _composite_model():
    config = tiny_inkling2_config()
    config.text_config.final_logit_softcapping = _SOFTCAP
    return Inkling2ForConditionalGeneration(config)


def _loop_model():
    config = tiny_inkling2_loop_config()
    config.text_config.final_logit_softcapping = _SOFTCAP
    return Inkling2LoopForConditionalGeneration(config)


MODELS = {"text": _text_model, "composite": _composite_model, "loop": _loop_model}


def _fused(build, monkeypatch, dtype=torch.float32):
    # As the run does: the patched router takes the run dtype's weight, where the stock one keeps an fp32 pin.
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = build().to(dtype).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if model.config.model_type in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _stand_in)
    return model


def _batch(model) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(3, TINY_INKLING2_TEXT["unpadded_vocab_size"], (2, 10), generator=generator)
    labels = input_ids.clone()
    labels[:, :4] = LABEL_IGNORE_INDEX
    return input_ids, labels


def _loss_and_grads(model, forward, **batch):
    model.zero_grad()
    output = forward(**batch)
    output.loss.backward()
    return output, {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("name", MODELS)
def test_the_fused_loss_is_the_heads_loss_with_its_softcap_and_gradients(name, monkeypatch):
    model = _fused(MODELS[name], monkeypatch)
    input_ids, labels = _batch(model)
    native, native_grads = _loss_and_grads(
        model, lambda **b: type(model).forward(model, **b), input_ids=input_ids, labels=labels
    )
    fused, fused_grads = _loss_and_grads(model, model, input_ids=input_ids, labels=labels)

    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    assert fused_grads.keys() == native_grads.keys()
    for param, grad in fused_grads.items():
        torch.testing.assert_close(grad, native_grads[param], msg=param)


@pytest.mark.parametrize("name", MODELS)
def test_a_logits_forward_softcaps_fp32_logits_as_the_family_head_does(name, monkeypatch):
    """bf16 weights: the cast must come before the softcap, or the cap runs on bf16 logits."""
    model = _fused(MODELS[name], monkeypatch, dtype=torch.bfloat16).eval()
    input_ids, _ = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids).logits
        patched = model(input_ids=input_ids).logits
    assert patched.dtype == native.dtype == torch.float32
    assert torch.equal(patched, native)


class _AdaptedHead(nn.Linear):
    """An output embedding whose forward adds to the plain contraction, as an adapter's does."""

    def forward(self, hidden):
        return super().forward(hidden) + 0.5


def test_an_adapted_head_projects_through_its_own_forward(monkeypatch):
    model = _fused(_text_model, monkeypatch)
    adapted = _AdaptedHead(model.lm_head.in_features, model.lm_head.out_features, bias=False)
    adapted.weight = model.lm_head.weight
    model.lm_head = adapted
    input_ids, labels = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        patched = model(input_ids=input_ids, labels=labels)
    assert patched.logits is not None, "an adapted head must not take the fused path"
    torch.testing.assert_close(patched.loss, native.loss)
    with pytest.raises(ValueError, match="whose own forward the fused loss would skip"):
        model(input_ids=input_ids, labels=labels, skip_logits=True)


@pytest.mark.parametrize("model_type", ["inkling2", "inkling2_text", "inkling2_loop", "inkling2_loop_text"])
def test_inkling2_resolves_the_fused_loss_on_by_default(model_type):
    """A run that leaves liger_kernel_config alone, as the Inkling reference rows do, trains through the fused loss."""
    config = _layered_liger_config(model_type, {})
    assert config["fused_linear_cross_entropy"] and not config["cross_entropy"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
