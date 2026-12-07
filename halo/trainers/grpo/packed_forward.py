"""The flattened varlen input of a packed GRPO micro-batch: its rows concatenated into one ``[1, N]`` sequence whose
positions restart per row, the document markers the family's mixers read, and the hidden positions each row scores."""

from typing import NamedTuple

import torch

from halo.models.segment_markers import SegmentMarkers, packed_row_segment_kwargs


class PackedRows(NamedTuple):
    """``input_ids`` and ``position_ids`` are ``[1, N]``; ``kwargs`` the markers to forward beside them (empty for one
    document, which runs as the per-row path does); ``hidden_index`` the flat positions whose hidden states predict each
    row's real completion tokens, row after row."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    kwargs: dict
    hidden_index: torch.Tensor


def build_packed_rows(
    input_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    widths: list[int],
    markers: SegmentMarkers,
    *,
    emit_varlen: bool = False,
) -> PackedRows:
    """Rows ``input_ids[i, lo:hi]`` for ``(lo, hi)`` in ``spans``, flattened. ``widths[i]`` is how many trailing
    positions row ``i`` scores (the per-row path's ``hidden[:, :-1][:, -width:]``), so its hidden positions are the
    ``width`` before its last token. ``emit_varlen`` also includes ``cu_seq_lens`` for multi-document flash forwards so
    each attention layer skips deriving them from ``position_ids``."""
    row_width = input_ids.size(1)
    lengths = [hi - lo for lo, hi in spans]
    ends = torch.tensor(lengths).cumsum(0).tolist()
    source = torch.cat([torch.arange(i * row_width + lo, i * row_width + hi) for i, (lo, hi) in enumerate(spans)])
    positions = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
    hidden_index = torch.cat([torch.arange(end - 1 - width, end - 1) for end, width in zip(ends, widths, strict=True)])
    device = input_ids.device
    effective_markers = (
        SegmentMarkers(seq_idx=markers.seq_idx, cu_seq_lens=True)
        if emit_varlen and not markers.cu_seq_lens
        else markers
    )
    kwargs = packed_row_segment_kwargs(positions, effective_markers)
    if device.type == "cuda":
        n_src, n_pos = source.numel(), positions.numel()
        packed_i64 = torch.cat([source, positions.view(-1), hidden_index]).pin_memory().to(device, non_blocking=True)
        dev_source = packed_i64[:n_src]
        dev_positions = packed_i64[n_src : n_src + n_pos].unsqueeze(0)
        dev_hidden = packed_i64[n_src + n_pos :]
        moved = {
            id(value): value.pin_memory().to(device, non_blocking=True)
            for value in kwargs.values()
            if torch.is_tensor(value)
        }
    else:
        dev_source = source.to(device, non_blocking=True)
        dev_positions = positions.to(device, non_blocking=True)
        dev_hidden = hidden_index.to(device, non_blocking=True)
        moved = {id(value): value.to(device, non_blocking=True) for value in kwargs.values() if torch.is_tensor(value)}
    return PackedRows(
        input_ids.reshape(-1)[dev_source].unsqueeze(0),
        dev_positions,
        {key: moved.get(id(value), value) for key, value in kwargs.items()},
        dev_hidden,
    )
