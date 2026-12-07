#!/usr/bin/env python3
"""Parity, edge-case, kill-switch, and fingerprint tests for pure-Python Arrow-direct raw-text preparation."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, DatasetDict
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import fast_text_prep
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.loading import load_dataset_from_source
from scripts.benchmarks.reference.preparation import digest_rows
from tests.common.tokenizers import try_cached_tokenizer

VARIED_ROWS = [
    "",
    None,
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n   trailing   spaces   ",
    "ſ ſample long-s U+017F: \U00020000 \uf900 e\u0301 vs \u00e9",
    "huge row " * 200,
    "second huge document with numbers 0123456789 " * 150,
    "short",
    "",
]

REAL_MODELS = (
    ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"),
    ("google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"),
)


def _train_bpe_tokenizer(*, metaspace: bool) -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Metaspace() if metaspace else pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.Metaspace() if metaspace else decoders.ByteLevel()
    corpus = [
        "The quick brown fox jumps over the lazy dog 0123456789",
        "huge row second huge document with numbers short comment trailing spaces",
        "def f(x): return x * 2",
        "Ünïcodé em-dashes quotes emoji 🚀🔥 ſ \U00020000 \uf900 e\u0301 \u00e9",
    ]
    trainer = trainers.BpeTrainer(vocab_size=256, special_tokens=["<unk>", "<eos>"])
    tok.train_from_iterator(corpus, trainer=trainer)
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>", unk_token="<unk>")


@pytest.fixture(scope="module")
def synthetic_tokenizers() -> tuple[PreTrainedTokenizerFast, PreTrainedTokenizerFast]:
    return _train_bpe_tokenizer(metaspace=False), _train_bpe_tokenizer(metaspace=True)


def _compare_unpacked(dataset: Dataset, tokenizer, config: PreprocessingConfig, monkeypatch) -> None:
    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "0")
    base = tokenize_dataset(dataset, tokenizer, config)
    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "1")
    fast = tokenize_dataset(dataset, tokenizer, config)

    assert fast["input_ids"] == base["input_ids"]
    assert fast["attention_mask"] == base["attention_mask"]
    assert digest_rows(fast, ("input_ids",)) == digest_rows(base, ("input_ids",))


def _compare_packed(dataset: Dataset, tokenizer, config: PreprocessingConfig, monkeypatch) -> None:
    ds_dict = DatasetDict({"train": dataset})
    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "0")
    base = preprocess_dataset(ds_dict, tokenizer, config)["train"]
    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "1")
    fast = preprocess_dataset(ds_dict, tokenizer, config)["train"]

    assert fast["input_ids"] == base["input_ids"]
    assert fast["seq_lengths"] == base["seq_lengths"]
    assert digest_rows(fast, ("input_ids", "seq_lengths")) == digest_rows(base, ("input_ids", "seq_lengths"))


@pytest.mark.parametrize("tok_idx", [0, 1])
@pytest.mark.parametrize("append_eos", [True, False])
def test_unpacked_parity_varied_empty_and_huge_rows(synthetic_tokenizers, tok_idx, append_eos, monkeypatch):
    pytest.importorskip("gigatoken")
    tokenizer = synthetic_tokenizers[tok_idx]
    dataset = Dataset.from_dict({"text": VARIED_ROWS})
    config = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        max_length=64,
        append_eos=append_eos,
        pack_sequences=False,
        num_proc=1,
    )
    _compare_unpacked(dataset, tokenizer, config, monkeypatch)


@pytest.mark.parametrize("tok_idx", [0, 1])
@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("append_eos", [True, False])
def test_packed_parity_all_strategies(synthetic_tokenizers, tok_idx, strategy, append_eos, monkeypatch):
    pytest.importorskip("gigatoken")
    tokenizer = synthetic_tokenizers[tok_idx]
    dataset = Dataset.from_dict({"text": VARIED_ROWS})
    config = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        max_length=64,
        append_eos=append_eos,
        pack_sequences=True,
        packing_strategy=strategy,
        num_proc=1,
    )
    _compare_packed(dataset, tokenizer, config, monkeypatch)


def test_sliced_dataset_non_zero_arrow_offset(synthetic_tokenizers, monkeypatch):
    pytest.importorskip("gigatoken")
    tokenizer = synthetic_tokenizers[0]
    dataset = Dataset.from_dict({"text": VARIED_ROWS}).select(range(2, len(VARIED_ROWS)))
    config = PreprocessingConfig(
        model_name_or_path="synthetic", mode="text", max_length=64, pack_sequences=True, num_proc=1
    )
    _compare_packed(dataset, tokenizer, config, monkeypatch)


def test_indices_mapped_dataset_after_shuffle_and_select(synthetic_tokenizers, monkeypatch):
    pytest.importorskip("gigatoken")
    tokenizer = synthetic_tokenizers[0]
    rows = [r for r in VARIED_ROWS if r] * 3
    dataset = Dataset.from_dict({"text": rows}).shuffle(seed=7).select([5, 1, 9, 2, 14])
    assert dataset._indices is not None
    config = PreprocessingConfig(model_name_or_path="synthetic", mode="text", max_length=64, num_proc=1)
    _compare_unpacked(dataset, tokenizer, config, monkeypatch)


def test_all_empty_rows_raises(synthetic_tokenizers, monkeypatch):
    pytest.importorskip("gigatoken")
    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "1")
    dataset = Dataset.from_dict({"text": ["", None, ""]})
    config = PreprocessingConfig(model_name_or_path="synthetic", mode="text", max_length=64, num_proc=1)
    with pytest.raises(ValueError, match="Every example"):
        tokenize_dataset(dataset, synthetic_tokenizers[0], config)


def test_fingerprint_includes_tokenizer_and_append_eos(synthetic_tokenizers, monkeypatch):
    """Astra #8 regression guard: distinct tokenizers and append_eos settings must never share a fingerprint."""
    pytest.importorskip("gigatoken")
    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "1")
    tok_a, tok_b = synthetic_tokenizers
    dataset = Dataset.from_dict({"text": ["hello world", "another document"]})

    for pack in (False, True):
        cfg_eos = PreprocessingConfig(
            model_name_or_path="same-name",
            mode="text",
            max_length=64,
            append_eos=True,
            pack_sequences=pack,
            num_proc=1,
        )
        cfg_no_eos = PreprocessingConfig(
            model_name_or_path="same-name",
            mode="text",
            max_length=64,
            append_eos=False,
            pack_sequences=pack,
            num_proc=1,
        )
        run = (
            (lambda tok, cfg: preprocess_dataset(DatasetDict({"train": dataset}), tok, cfg)["train"])
            if pack
            else (lambda tok, cfg: tokenize_dataset(dataset, tok, cfg))
        )
        ds_a_eos = run(tok_a, cfg_eos)
        ds_b_eos = run(tok_b, cfg_eos)
        ds_a_no_eos = run(tok_a, cfg_no_eos)
        assert ds_a_eos._fingerprint != ds_b_eos._fingerprint, "two tokenizers collided on one fingerprint"
        assert ds_a_eos._fingerprint != ds_a_no_eos._fingerprint, "append_eos=True/False collided on one fingerprint"


def test_local_parquet_in_memory_read_and_kill_switch(tmp_path: Path, monkeypatch):
    parquet_file = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"id": ["a", "b"], "text": ["first doc", "second doc"]}), parquet_file)

    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "1")
    fast_ds = load_dataset_from_source(str(parquet_file), in_memory_parquet=True)["train"]
    monkeypatch.setenv("HALO_FAST_TEXT_PREP", "0")
    base_ds = load_dataset_from_source(str(parquet_file), in_memory_parquet=True)["train"]

    assert fast_ds["text"] == base_ds["text"] == ["first doc", "second doc"]
    assert fast_ds["id"] == base_ds["id"] == ["a", "b"]


def test_fallback_when_gigatoken_missing_and_public_api_intact(synthetic_tokenizers, monkeypatch):
    tokenizer = synthetic_tokenizers[0]
    row_fn = build_text_row_processor(tokenizer, max_length=32, append_eos=True, truncate=True)
    assert row_fn({"text": "hello world"})["input_ids"][-1] == tokenizer.eos_token_id

    monkeypatch.setattr(fast_text_prep, "gigatoken", None)
    dataset = Dataset.from_dict({"text": ["hello world", "second row"]})
    config = PreprocessingConfig(model_name_or_path="synthetic", mode="text", max_length=32, num_proc=1)
    assert fast_text_prep.fast_prepare_text(dataset, tokenizer, config, "train") is None
    out = tokenize_dataset(dataset, tokenizer, config)
    assert len(out) == 2


@pytest.mark.parametrize(("model_name", "revision"), REAL_MODELS)
def test_real_cached_tokenizer_parity(model_name, revision, monkeypatch):
    pytest.importorskip("gigatoken")
    tokenizer = try_cached_tokenizer(model_name, revision=revision)
    if tokenizer is None:
        pytest.skip(f"{model_name}@{revision} not cached locally")
    dataset = Dataset.from_dict({"text": VARIED_ROWS})
    for pack in (False, True):
        config = PreprocessingConfig(
            model_name_or_path=model_name,
            mode="text",
            max_length=128,
            append_eos=True,
            pack_sequences=pack,
            packing_strategy="bfd",
            num_proc=1,
        )
        if pack:
            _compare_packed(dataset, tokenizer, config, monkeypatch)
        else:
            _compare_unpacked(dataset, tokenizer, config, monkeypatch)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
