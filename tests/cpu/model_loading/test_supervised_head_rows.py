#!/usr/bin/env python
"""The fused head losses hand Liger's kernel the supervised rows alone, since it runs the head GEMM on every row it is
given: the same loss, gradients and accuracy, and a plane with no supervised row still carries the head's gradient.
The kernel is Triton-only, so torch stand-ins compute its contraction here."""

import pytest
import torch
import torch.nn.functional as F
from transformers import Cohere2Config, Cohere2ForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, supervised_rows
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from tests.common.models import TINY_ALTERNATING_SLIDING_CONFIG

# Not the class default, so the scale folds onto the gathered rows, not skipped.
_LOGIT_SCALE = 0.25
_PROMPT = 5


def _recording_fused_loss(rows_seen: list[int]):
    """``LigerForCausalLMLoss``'s contraction on any device, recording the rows it projects."""

    def fused_loss(hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, **kwargs):
        flat = hidden_states.reshape(-1, hidden_size)
        rows_seen.append(flat.size(0))
        logits = (flat @ lm_head_weight.T).view(*hidden_states.shape[:-1], -1)
        return ForCausalLMLoss(logits, labels, vocab_size=logits.shape[-1], shift_labels=shift_labels, **kwargs)

    return fused_loss


@pytest.fixture
def fused_model(monkeypatch):
    torch.manual_seed(0)
    model = Cohere2ForCausalLM(Cohere2Config(**TINY_ALTERNATING_SLIDING_CONFIG, logit_scale=_LOGIT_SCALE)).train()
    spec = next(spec for spec in LIGER_FAMILY_SPECS if "cohere2" in spec.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    rows_seen = []
    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", _recording_fused_loss(rows_seen))
    return model, rows_seen


def _completion_batch(model) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, model.config.vocab_size, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :_PROMPT] = LABEL_IGNORE_INDEX
    return input_ids, labels


def _loss_and_grads(model, **forward) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad()
    output = model(**forward)
    output.loss.backward()
    grads = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    return output, grads


def test_the_fused_sft_loss_projects_only_supervised_rows(fused_model):
    model, rows_seen = fused_model
    input_ids, labels = _completion_batch(model)
    num_items = int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum())

    fused, fused_grads = _loss_and_grads(model, input_ids=input_ids, labels=labels, num_items_in_batch=num_items)
    unfused, unfused_grads = _loss_and_grads(
        model, input_ids=input_ids, labels=labels, num_items_in_batch=num_items, skip_logits=False
    )

    assert fused.logits is None, "the forward did not take the fused path"
    assert rows_seen == [num_items] < [input_ids.numel()]
    torch.testing.assert_close(fused.loss, unfused.loss)
    assert fused_grads.keys() == unfused_grads.keys()
    for name, grad in fused_grads.items():
        torch.testing.assert_close(grad, unfused_grads[name], msg=name)


def test_given_shift_labels_select_the_same_rows(fused_model):
    """The CP and packed paths pass pre-shifted labels; the gathered rows are those targets' positions."""
    model, rows_seen = fused_model
    input_ids, labels = _completion_batch(model)
    shift_labels = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:]
    num_items = int((shift_labels != LABEL_IGNORE_INDEX).sum())

    by_labels, _ = _loss_and_grads(model, input_ids=input_ids, labels=labels, num_items_in_batch=num_items)
    by_shift, _ = _loss_and_grads(model, input_ids=input_ids, shift_labels=shift_labels, num_items_in_batch=num_items)

    assert rows_seen == [num_items, num_items]
    torch.testing.assert_close(by_shift.loss, by_labels.loss)


def test_a_batch_with_no_supervised_row_still_carries_the_head_gradient(fused_model):
    """A rank whose rows are all prompt takes a zero loss and a zero head gradient, so it joins the reduction."""
    model, rows_seen = fused_model
    input_ids, labels = _completion_batch(model)
    labels[:] = LABEL_IGNORE_INDEX

    output, grads = _loss_and_grads(model, input_ids=input_ids, labels=labels, num_items_in_batch=7)

    assert rows_seen == [1]
    assert output.loss.item() == 0
    assert torch.count_nonzero(grads["lm_head.weight"]) == 0
    assert "model.embed_tokens.weight" in grads


def test_supervised_rows_keeps_one_row_of_an_unsupervised_plane_and_none_of_an_empty_one():
    assert supervised_rows(torch.tensor([[-100, 4], [7, -100]])).tolist() == [1, 2]
    assert supervised_rows(torch.full((3,), LABEL_IGNORE_INDEX)).tolist() == [0]
    assert supervised_rows(torch.empty(0, dtype=torch.long)).tolist() == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
