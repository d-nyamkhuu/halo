"""The TRL ``logprob_entropy`` warm-up covers every Triton specialization class offline GRPO full-logits scoring reaches."""

from types import SimpleNamespace

import pytest
import torch
import trl.trainer.utils as trl_utils

import halo.trainers.grpo.offline.trainer as trainer_mod
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, HeadTransform
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer

VOCAB = 64


def _int_class(value: int) -> str:
    return "eq1" if value == 1 else "div16" if value % 16 == 0 else "other"


def _keys(logits: torch.Tensor, index: torch.Tensor) -> tuple:
    """The values Triton keys a ``logprob_entropy`` compile on: dtypes, 16-byte alignment, int classes, constexprs."""
    rows, vocab = logits.shape[1], logits.shape[-1]
    aligned = (logits.data_ptr() % 16 == 0, index.data_ptr() % 16 == 0)
    strides = tuple(_int_class(s) for s in (logits.stride(0), logits.stride(1), index.stride(0), index.stride(1)))
    return (logits.dtype, index.dtype, aligned, strides, vocab, _int_class(rows), _int_class(rows * vocab))


class _Head(torch.nn.Module):
    def __init__(self, vocab: int, dtype: torch.dtype):
        super().__init__()
        self.lm_head = torch.nn.Linear(4, vocab, bias=False, dtype=dtype)

    def get_output_embeddings(self):
        return self.lm_head


def _stub(*, chunked=False, pp=False, device="cuda", bf16=True, vocab=VOCAB, transform=IDENTITY_HEAD_TRANSFORM):
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer._use_chunked_grpo_logprobs = chunked
    trainer._pp_runner = object() if pp else None
    trainer.model = _Head(vocab, torch.float32)
    trainer.args = SimpleNamespace(bf16=bf16, fp16=False)
    trainer.accelerator = SimpleNamespace(device=torch.device(device), unwrap_model=lambda m, **kw: m)
    trainer._head_transform = lambda _model: transform
    return trainer


@pytest.fixture
def spy(monkeypatch):
    """Records each ``selective_log_softmax`` call's keys; tensors the warm-up asks for on CUDA are made on CPU."""
    real_zeros, real_select, seen = torch.zeros, trl_utils.selective_log_softmax, []
    monkeypatch.setattr(torch, "zeros", lambda *size, device=None, **kw: real_zeros(*size, **kw))

    def select(logits, index, *args, **kwargs):
        seen.append(_keys(logits, index))
        return real_select(logits.float(), index, *args, **kwargs)

    monkeypatch.setattr(trainer_mod, "selective_log_softmax", select)
    return seen


def _score(trainer, batch: int, prompt: int, completion: int) -> None:
    def model(**kw):
        return SimpleNamespace(logits=torch.randn(batch, kw["logits_to_keep"], VOCAB, dtype=torch.bfloat16))

    ids = torch.randint(0, VOCAB, (batch, prompt + completion))
    trainer._get_per_token_logps(model, ids, torch.ones_like(ids), completion)


def test_warm_covers_every_unpacked_and_packed_class(spy):
    _stub()._warm_trl_logprob_kernels()
    warmed = set(spy)
    assert len(spy) == len(warmed) == 3
    spy.clear()
    for batch in (1, 4):
        for prompt in (0, 29, 34, 37, 239):
            for completion in (1, 2, 15, 16, 17, 134, 141, 156, 168, 192):
                _score(_stub(), batch, prompt, completion)
    for tokens in (1, 2, 15, 16, 17, 5000):  # packed rows: (1, N, V) logits and contiguous (1, N) targets
        logits = torch.zeros(1, tokens, VOCAB, dtype=torch.bfloat16)
        spy.append(_keys(logits, torch.zeros(1, tokens, dtype=torch.long)))
    assert set(spy) <= warmed


def test_warm_uses_run_dtype_and_head_vocab(spy):
    _stub(transform=HeadTransform(vocab_size=48), vocab=80)._warm_trl_logprob_kernels()
    assert {(key[0], key[4]) for key in spy} == {(torch.bfloat16, 48)}


@pytest.mark.parametrize("kwargs", [{"chunked": True}, {"pp": True}, {"device": "cpu"}])
def test_warm_skips_off_the_trl_kernel_path(spy, kwargs):
    _stub(**kwargs)._warm_trl_logprob_kernels()
    assert spy == []


def test_kill_switch_restores_sliced_targets_and_skips_warm(spy, monkeypatch):
    targets = []
    monkeypatch.setattr(
        trainer_mod, "selective_log_softmax", lambda logits, index: targets.append(index) or logits[..., 0]
    )
    _score(_stub(), 1, 13, 7)
    assert targets[-1].storage_offset() == 0 and targets[-1].stride() == (7, 1)
    monkeypatch.setenv("HALO_TRL_LOGPROB_WARM", "0")
    _score(_stub(), 1, 13, 7)
    assert targets[-1].storage_offset() == 13 and targets[-1].stride() == (20, 1)
    _stub()._warm_trl_logprob_kernels()
    assert len(targets) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
