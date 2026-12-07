"""Pack weights into ~1GB buffers and broadcast each as one NCCL op, alternating CUDA streams (the wire format is
vendored from vLLM v0.18.0, Apache-2.0), and the send-buffer bookkeeping the staging shares: the caching allocator
reuses a block only for the stream that allocated it and knows another stream's reads only once recorded."""

from collections.abc import Sequence

import torch

from halo.env import env_flag, env_non_negative_int
from halo.weight_sync.transport.bounded_waits import CHUNK_SYNC_TIMEOUT_S, bounded_stream_sync
from halo.weight_sync.transport.pynccl import PyNcclCommunicator

PACKED_BUFFER_BYTES = 1024 * 1024 * 1024
PACKED_NUM_BUFFERS = 2
_SMALL_GPU_PACKED_THRESHOLD_BYTES = 75 * 1024**3
_TINY_GPU_PACKED_THRESHOLD_BYTES = 24 * 1024**3


def _scaled_default_packed_bytes(base_bytes: int) -> int:
    if not torch.cuda.is_available():
        return base_bytes
    total_mem = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    if total_mem <= _TINY_GPU_PACKED_THRESHOLD_BYTES:
        return min(base_bytes, 256 << 20)
    if total_mem < _SMALL_GPU_PACKED_THRESHOLD_BYTES:
        return min(base_bytes, 512 << 20)
    return base_bytes


def resolve_packed_buffer_bytes(default_bytes: int | None = None) -> int:
    """Packed broadcast buffer threshold in bytes: ``HALO_WEIGHT_SYNC_PACKED_BUFFER_MB`` when set, else
    ``default_bytes`` (defaulting to :data:`PACKED_BUFFER_BYTES`, scaled down on <75 GiB CUDA GPUs)."""
    mb = env_non_negative_int("HALO_WEIGHT_SYNC_PACKED_BUFFER_MB", 0)
    if mb > 0:
        return mb << 20
    base = PACKED_BUFFER_BYTES if default_bytes is None else default_bytes
    if base == PACKED_BUFFER_BYTES:
        return _scaled_default_packed_bytes(base)
    return base


def weight_sync_stream_enabled() -> bool:
    """``HALO_WEIGHT_SYNC_STREAM`` (default on): once a chunked sync has recorded the model's parameter schema, later
    syncs to a vLLM server go out as one declared ``/update_weights`` stream of packed buffers."""
    return env_flag("HALO_WEIGHT_SYNC_STREAM", default=True)


def resolve_packed_num_buffers(default_num: int | None = None) -> int:
    """Packed broadcast alternating-stream count: ``HALO_WEIGHT_SYNC_PACKED_NUM_BUFFERS`` when set, else
    ``default_num`` (defaulting to :data:`PACKED_NUM_BUFFERS`)."""
    num = env_non_negative_int("HALO_WEIGHT_SYNC_PACKED_NUM_BUFFERS", 0)
    if num > 0:
        return num
    return PACKED_NUM_BUFFERS if default_num is None else default_num


def allocate_send_buffer(
    nbytes: int,
    device: torch.device | None,
    *,
    pool_stream: torch.cuda.Stream,
    send_stream: torch.cuda.Stream,
) -> torch.Tensor:
    """A ``uint8`` send buffer drawn from ``pool_stream``'s pool and held for ``send_stream``, which must already wait
    on ``pool_stream``. Drawn from the caller's stream, it returns to the pool the next client and the training step
    use instead of stranding one per reconnect."""
    with torch.cuda.stream(pool_stream):
        buffer = torch.empty(nbytes, dtype=torch.uint8, device=device)
    buffer.record_stream(send_stream)
    return buffer


def hold_for_stream(tensor: torch.Tensor, stream: torch.cuda.Stream) -> None:
    """Keep a CUDA ``tensor`` from reuse until ``stream``'s queued reads retire, as the caller drops a chunk's
    snapshots on the engine's reply, possibly before the send stream read them."""
    if tensor.is_cuda:
        tensor.record_stream(stream)


def pack_tensors(tensors: Sequence[torch.Tensor], buffer_size_bytes: int | None = None) -> list[torch.Tensor]:
    """``tensors`` concatenated as bytes on the current stream, into buffers that each close once past
    ``buffer_size_bytes``. ``buffer_size_bytes`` and :data:`PACKED_NUM_BUFFERS` are wire parameters the consumer
    unpacks with."""
    if buffer_size_bytes is None:
        buffer_size_bytes = resolve_packed_buffer_bytes()
    groups: list[list[torch.Tensor]] = [[]]
    size = 0
    for tensor in tensors:
        flat = tensor.contiguous().view(torch.uint8).view(-1)
        groups[-1].append(flat)
        size += flat.numel()
        if size > buffer_size_bytes:
            groups.append([])
            size = 0
    return [torch.cat(group, dim=0) for group in groups if group]


def broadcast_packed(
    buffers: Sequence[torch.Tensor],
    group: PyNcclCommunicator,
    streams: list[torch.cuda.Stream],
    *,
    ready: torch.cuda.Event | None,
) -> None:
    """Broadcast each of ``buffers`` as one NCCL op, on one of ``streams`` per buffer in turn, once ``ready`` (recorded
    by the packing) has passed. The buffers are only read, so any number of communicators may send the same ones."""
    expected = resolve_packed_num_buffers()
    if len(streams) != expected:
        raise ValueError(f"streams must match packed_num_buffers ({expected}), got {len(streams)}")
    for index, buffer in enumerate(buffers):
        stream = streams[index % expected]
        # A server death mid-sync raises here instead of hanging the broadcast.
        bounded_stream_sync(stream, timeout_s=CHUNK_SYNC_TIMEOUT_S, what="packed weight broadcast", abort=group.abort)
        with torch.cuda.stream(stream):
            if ready is not None:
                stream.wait_event(ready)
            hold_for_stream(buffer, stream)
            group.broadcast(buffer)


class PackedBroadcastStream:
    """Packs tensors incrementally into buffers matching vLLM's ``packed_nccl_broadcast_consumer`` and broadcasts each
    buffer on alternating CUDA streams the moment pending bytes exceed ``buffer_size_bytes``, overlapping trainer
    gather/pack with NCCL broadcast and engine ``load_weights`` inside a single ``/update_weights`` RPC."""

    def __init__(
        self,
        group: PyNcclCommunicator,
        streams: list[torch.cuda.Stream],
        *,
        buffer_size_bytes: int | None = None,
    ) -> None:
        expected = resolve_packed_num_buffers()
        if streams and len(streams) != expected:
            raise ValueError(f"streams must match packed_num_buffers ({expected}), got {len(streams)}")
        self._group = group
        self._streams = streams
        self._num_buffers = len(streams) if streams else expected
        self._buffer_size_bytes = resolve_packed_buffer_bytes() if buffer_size_bytes is None else buffer_size_bytes
        self._pending: list[tuple[torch.Tensor, bool]] = []
        self._pending_bytes = 0
        self._buffer_idx = 0
        self._buffers_sent = 0

    @property
    def buffers_sent(self) -> int:
        return self._buffers_sent

    def add(self, tensor: torch.Tensor, *, owned: bool = True) -> bool:
        """Append ``tensor`` to the current packed buffer; broadcasts immediately once pending bytes pass
        ``buffer_size_bytes`` (strict ``>``, matching vLLM's consumer). Returns whether a buffer was broadcast."""
        flat = tensor.contiguous().view(torch.uint8).view(-1)
        sole_storage = flat.untyped_storage().nbytes() == flat.numel()
        is_owned = sole_storage and (owned or flat.untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr())
        self._pending.append((flat, is_owned))
        self._pending_bytes += flat.numel()
        if self._pending_bytes > self._buffer_size_bytes:
            self._flush_buffer()
            return True
        return False

    def finish(self) -> int:
        """Broadcast any remaining tail buffer and return total buffers sent."""
        if self._pending:
            self._flush_buffer()
        return self._buffers_sent

    def drain(self) -> None:
        """Wait for every stream slot used during this sync to retire its queued broadcasts."""
        for index in range(min(self._buffers_sent, len(self._streams))):
            bounded_stream_sync(
                self._streams[index],
                timeout_s=CHUNK_SYNC_TIMEOUT_S,
                what="packed weight broadcast",
                abort=self._group.abort,
            )

    def discard(self) -> None:
        self._pending.clear()
        self._pending_bytes = 0

    def _flush_buffer(self) -> None:
        pending = self._pending
        self._pending = []
        self._pending_bytes = 0
        if len(pending) == 1:
            lone, lone_owned = pending[0]
            packed = lone if lone_owned else lone.clone()
        else:
            packed = torch.cat([tensor for tensor, _ in pending], dim=0)
        if not self._streams:
            self._group.broadcast(packed)
            self._buffers_sent += 1
            return
        ready = None
        if packed.is_cuda:
            caller = torch.cuda.current_stream(packed.device)
            ready = torch.cuda.Event()
            ready.record(caller)
        stream = self._streams[self._buffer_idx]
        # Slots 0.._num_buffers-1 start idle because the previous sync drained them; sync before reusing a slot.
        if self._buffers_sent >= self._num_buffers:
            bounded_stream_sync(
                stream,
                timeout_s=CHUNK_SYNC_TIMEOUT_S,
                what="packed weight broadcast",
                abort=self._group.abort,
            )
        with torch.cuda.stream(stream):
            if ready is not None:
                stream.wait_event(ready)
            hold_for_stream(packed, stream)
            self._group.broadcast(packed)
        self._buffer_idx = (self._buffer_idx + 1) % self._num_buffers
        self._buffers_sent += 1
