"""Pure-Python Arrow-direct raw-text tokenization and in-process TRL packing via verified gigatoken."""

import concurrent.futures
import hashlib
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.table import InMemoryTable

from halo.data.pipeline.coordinated_map import _PACK_BATCH_ROWS, _TRL_PACKERS, resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.env import env_flag
from halo.log import info_logger
from halo.model_loading import tokenizer_backend as tb
from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort

try:
    import awkward as ak
    import gigatoken
except ImportError:
    ak = gigatoken = None

logger = info_logger(__name__)


def use_fast_text_prep(config: PreprocessingConfig) -> bool:
    """Gate for the Arrow-direct raw-text path; ``HALO_FAST_TEXT_PREP=0`` restores ``datasets.map``."""
    return (
        env_flag("HALO_FAST_TEXT_PREP", True)
        and config.mode == "text"
        and not config.is_vlm
        and not config.train_on_completions_only
    )


def _list_array(offs: np.ndarray, vals: np.ndarray) -> pa.Array:
    cls, dt = (pa.ListArray, np.int32) if int(offs[-1]) < (1 << 31) else (pa.LargeListArray, np.int64)
    return cls.from_arrays(pa.array(offs.astype(dt, copy=False)), pa.array(vals))


def _resolve_verified_gigatoken(tokenizer: Any) -> tuple[Any, str] | None:
    is_proxy = type(tokenizer) is tb.GigatokenTokenizerProxy
    base = tokenizer._wrapped if is_proxy else tokenizer
    bt = getattr(base, "backend_tokenizer", None)
    if gigatoken is None or ak is None or bt is None or not getattr(base, "is_fast", False):
        return None
    try:
        raw = bt.to_str()
        gt = gigatoken.Tokenizer.from_json(raw)
        if not is_proxy:
            probes = [*tb._equivalence_probes(base), "ſ \U00020000 \uf900 e\u0301"]
            expected = [base(p, add_special_tokens=False, truncation=False)["input_ids"] for p in probes]
            if gt.encode_batch(probes, parallel=False).to_list() != expected:
                return None
        return gt, raw
    except Exception:
        return None


def fast_prepare_text(
    dataset: Dataset, tokenizer: Any, config: PreprocessingConfig, split_name: str, *, pack: bool = False
) -> Dataset | None:
    """Arrow-direct raw-text tokenization and optional in-process TRL packing; returns ``None`` to fall back."""
    if not len(dataset) or config.text_field not in dataset.column_names:
        return None
    if pack and config.packing_strategy not in _TRL_PACKERS:
        return None
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    tokenizer = tb.resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    # ``data`` is the backing table: a split, shuffle or select keeps its rows in ``_indices``.
    if dataset._indices is not None:
        dataset = dataset.flatten_indices()
    col = dataset.data.column(config.text_field).combine_chunks()
    if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
        return None
    if (res := _resolve_verified_gigatoken(tokenizer)) is None:
        return None
    gt, raw = res
    orig_len = len(col)
    valid = pc.binary_length(col).to_numpy(zero_copy_only=False) > 0
    if col.null_count:
        valid &= ~col.is_null().to_numpy(zero_copy_only=False)
    if not valid.any():
        raise ValueError(f"Every example in '{split_name}' was dropped during tokenization ({orig_len} → 0).")
    if not valid.all():
        col = col.filter(pa.array(valid))
    logger.info(f"[fast tokenizing {split_name}] Main (rank 0)...")
    bufs = col.buffers()
    dt = np.int32 if pa.types.is_string(col.type) else np.int64
    so = np.frombuffer(bufs[1], dtype=dt)[col.offset : col.offset + len(col) + 1].astype(np.int64, copy=False)
    sb = np.frombuffer(bufs[2], dtype=np.uint8)
    if so[0]:
        sb, so = sb[int(so[0]) : int(so[-1])], so - so[0]
    chars = ak.contents.NumpyArray(sb, parameters={"__array__": "char"})
    strings = ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(so), chars, parameters={"__array__": "string"}))
    enc = gt.encode_batch(strings, parallel=True)
    flat = np.asarray(enc.layout.content.data, dtype=np.int32)
    offs = np.asarray(enc.layout.offsets.data, dtype=np.int64)
    eos_id = tokenizer.eos_token_id
    add_eos = config.append_eos and eos_id is not None
    lens = np.diff(offs)
    cap = (config.max_length - 1 if add_eos else config.max_length) if not config.pack_sequences else None
    if cap is not None and (lens > cap).any():
        kept = np.minimum(lens, cap)
        keep = np.flatnonzero(kept + int(add_eos) > 0)
        chunks = [flat[int(offs[i]) : int(offs[i]) + int(kept[i])] for i in keep.tolist()]
        if add_eos:
            eos_arr = np.array([eos_id], dtype=np.int32)
            chunks = [c for x in chunks for c in (x, eos_arr)]
        flat = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int32)
        offs = np.concatenate(([0], np.cumsum(kept[keep] + int(add_eos), dtype=np.int64)))
    elif add_eos:
        new_offs = np.concatenate(([0], np.cumsum(lens + 1, dtype=np.int64)))
        out, ep = np.empty(int(new_offs[-1]), dtype=np.int32), new_offs[1:] - 1
        mask = np.ones(len(out), dtype=bool)
        mask[ep] = False
        out[mask], out[ep] = flat, eos_id
        flat, offs = out, new_offs
    elif (lens == 0).any():
        offs = np.concatenate(([0], np.cumsum(lens[lens > 0], dtype=np.int64)))
    logger.info(f"[fast tokenizing {split_name}] Main (rank 0) completed")
    if len(offs) == 1:
        raise ValueError(f"Every example in '{split_name}' was dropped during tokenization ({orig_len} → 0).")
    report_rejected_rows(orig_len, len(offs) - 1, f"tokenization of '{split_name}' (max_length={config.max_length})")
    ids = _list_array(offs, flat)
    if pack:
        table, packer = pa.table({"input_ids": ids}), _TRL_PACKERS[config.packing_strategy]
        logger.info(f"[fast packing the {split_name} split] Main (rank 0)...")
        workers = max(1, resolve_map_num_proc(config.num_proc))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            slices = (table.slice(i, _PACK_BATCH_ROWS) for i in range(0, len(table), _PACK_BATCH_ROWS))
            table = pa.concat_tables(list(pool.map(lambda s: packer(s, config.max_length), slices)))
        logger.info(f"[fast packing the {split_name} split] Main (rank 0) completed")
    else:
        table = pa.table({"input_ids": ids, "attention_mask": _list_array(offs, np.ones(len(flat), dtype=np.int8))})
    tok_sig = hashlib.md5(raw.encode()).hexdigest()[:16]
    strat = config.packing_strategy if pack else ""
    parts = (
        dataset._fingerprint,
        tok_sig,
        eos_id,
        config.text_field,
        config.max_length,
        config.append_eos,
        pack,
        strat,
    )
    fp = hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:16]
    return Dataset(InMemoryTable(table), fingerprint=fp)
