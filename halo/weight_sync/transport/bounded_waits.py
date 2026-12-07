"""Deadline-bounded host waits on the CUDA work a weight-sync broadcast queued, which no torch watchdog covers."""

import math
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch

from halo.env import env_positive_float, env_str

# Covers the update RPC that declares a chunk and the drain of its broadcasts. Read once at import so a malformed
# value cannot raise mid-RL-step.
CHUNK_SYNC_TIMEOUT_S = env_positive_float("HALO_NCCL_SYNC_TIMEOUT_SECONDS", 600.0)


def expected_packed_buffers(update_info: dict[str, list], buffer_size_bytes: int) -> int:
    """Estimate packed buffer count from a single-RPC ``update_info`` schema."""
    dtype_names = update_info.get("dtype_names", ())
    shapes = update_info.get("shapes", ())
    total_bytes = 0
    for dtype_name, shape in zip(dtype_names, shapes, strict=False):
        dt = getattr(torch, dtype_name, None)
        itemsize = dt.itemsize if isinstance(dt, torch.dtype) else 2
        total_bytes += math.prod(shape) * itemsize
    return max(1, math.ceil(total_bytes / max(1, buffer_size_bytes)))


def stream_sync_timeout_s(expected_buffers: int = 1, *, base_timeout_s: float | None = None) -> float:
    """Deadline for a single-RPC full-model ``/update_weights`` stream.

    Honors an explicit ``HALO_WEIGHT_SYNC_STREAM_TIMEOUT_SECONDS`` override; otherwise scales the per-chunk
    ``CHUNK_SYNC_TIMEOUT_S`` by ``expected_buffers`` so multi-server / multi-node / large-MoE pushes do not time
    out under a single-chunk deadline."""
    raw = env_str("HALO_WEIGHT_SYNC_STREAM_TIMEOUT_SECONDS")
    if raw is not None and raw.strip() != "":
        return env_positive_float("HALO_WEIGHT_SYNC_STREAM_TIMEOUT_SECONDS", CHUNK_SYNC_TIMEOUT_S)
    base = CHUNK_SYNC_TIMEOUT_S if base_timeout_s is None else base_timeout_s
    return base * max(1, int(expected_buffers))


@contextmanager
def _aborting_on_failure(abort: Callable[[], None]) -> Iterator[None]:
    try:
        yield
    except RuntimeError:
        abort()
        raise


# Short spin before sleeping 1 ms so fast NVLink/intra-node events finish without paying a 1 ms timer wakeup.
_SPIN_BEFORE_SLEEP_S = 0.0002


def bounded_event_sync(event: torch.cuda.Event, timeout_s: float, what: str, *, abort: Callable[[], None]) -> None:
    """Wait for a recorded ``event``; when ``timeout_s`` passes or the wait fails, ``abort`` the transport (a
    kernel spinning on a dead peer hangs every later device sync) and raise."""
    started = time.monotonic()
    deadline = started + timeout_s
    spin_until = min(deadline, started + _SPIN_BEFORE_SLEEP_S)
    with _aborting_on_failure(abort):
        while not event.query():
            now = time.monotonic()
            if now > deadline:
                raise RuntimeError(
                    f"NCCL weight-sync {what} did not complete within {timeout_s:.0f}s — the peer "
                    f"never joined the collective. Causes: a dead or wedged rollout server; a group "
                    f"address the peer cannot reach (VLLM_GROUP_HOST / SGLANG_GROUP_HOST — same-host "
                    f"setups need loopback, multi-homed nodes the NIC the server can route to); the two "
                    f"containers on different NCCL transports (NCCL_NET / NCCL_NET_PLUGIN must match) or "
                    f"on different aws-ofi-nccl builds; or cuMem disabled on one side only "
                    f"(NCCL_CUMEM_ENABLE). scripts/profiling/weight_sync_transport.py reports the "
                    f"transport the group actually formed on."
                )
            if now < spin_until:
                continue
            # 1 ms, as the poll is on the per-chunk critical path and still yields the GIL.
            time.sleep(0.001)


def bounded_stream_sync(stream: torch.cuda.Stream, timeout_s: float, what: str, *, abort: Callable[[], None]) -> None:
    """Drain everything queued on ``stream`` so far, under :func:`bounded_event_sync`'s deadline and abort."""
    event = torch.cuda.Event()
    with _aborting_on_failure(abort):
        event.record(stream)
    bounded_event_sync(event, timeout_s, what, abort=abort)
