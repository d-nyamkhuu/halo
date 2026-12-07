"""Copy strided EP token rows and zero their transport padding in one device pass."""

import torch
import triton
import triton.language as tl

from halo.log import report_backend

_CONTIG_TILE = 1024
_CONTIG_ROWS_PER_CTA = 4


def _report_wire_pad(hidden: int, wire_width: int) -> None:
    report_backend("wire_pad", "fused", dims=f"{hidden}->{wire_width}")


@triton.jit(do_not_specialize=["row_stride", "column_stride"], do_not_specialize_on_alignment=["src"])
def _wire_copy(src, dst, row_stride, column_stride, HIDDEN: tl.constexpr, WIRE: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    values = tl.load(src + row * row_stride + cols * column_stride, mask=cols < HIDDEN, other=0)
    tl.store(dst + row * WIRE + cols, values, mask=cols < WIRE)


@triton.jit(do_not_specialize=["n_rows", "row_stride"])
def _wire_copy_contig(
    src,
    dst,
    n_rows,
    row_stride,
    HIDDEN: tl.constexpr,
    WIRE: tl.constexpr,
    TILE: tl.constexpr,
    ROWS_PER_CTA: tl.constexpr,
):
    """Vectorized 128-bit copy+zero-pad for contiguous-row (``stride(1) == 1``) 16-byte-aligned tensors."""
    row_stride = tl.multiple_of(row_stride, 8)
    row_base = tl.program_id(0).to(tl.int64) * ROWS_PER_CTA
    col_base = tl.program_id(1) * TILE
    cols = tl.max_contiguous(tl.multiple_of(col_base + tl.arange(0, TILE), 8), TILE)
    in_hidden = cols < HIDDEN
    in_wire = cols < WIRE
    for r in tl.static_range(ROWS_PER_CTA):
        row = row_base + r
        if row < n_rows:
            values = tl.load(src + row * row_stride + cols, mask=in_hidden, other=0)
            tl.store(dst + row * WIRE + cols, values, mask=in_wire)


def fuse_wire_padding(device: torch.device, dtype: torch.dtype) -> bool:
    return device.type == "cuda" and dtype == torch.bfloat16


def wire_padded_rows(tokens: torch.Tensor, wire_width: int) -> torch.Tensor:
    rows, hidden = tokens.shape
    result = tokens.new_empty((rows, wire_width))
    if not rows:
        return result
    _report_wire_pad(hidden, wire_width)
    row_stride, col_stride = tokens.stride()
    if (
        col_stride == 1
        and (hidden & 7) == 0
        and (row_stride & 7) == 0
        and (wire_width & 7) == 0
        and (tokens.data_ptr() & 15) == 0
    ):
        grid = (triton.cdiv(rows, _CONTIG_ROWS_PER_CTA), triton.cdiv(wire_width, _CONTIG_TILE))
        _wire_copy_contig[grid](
            tokens,
            result,
            rows,
            row_stride,
            hidden,
            wire_width,
            _CONTIG_TILE,
            _CONTIG_ROWS_PER_CTA,
            num_warps=8,
        )
        return result
    _wire_copy[(rows, triton.cdiv(wire_width, 256))](tokens, result, row_stride, col_stride, hidden, wire_width, 256)
    return result
