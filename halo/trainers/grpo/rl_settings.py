"""Kill switches of the GRPO speed paths, and the COLLECTIVE check that every rank resolved them alike."""

from halo.env import env_flag
from halo.runtime.consensus import reject_divergent_settings
from halo.weight_sync.transport.packed_broadcast import weight_sync_stream_enabled


def rollout_prefetch_enabled() -> bool:
    """``HALO_GRPO_ROLLOUT_PREFETCH`` (default on): overlap step ``t + 1``'s server rollout with step ``t``'s update."""
    return env_flag("HALO_GRPO_ROLLOUT_PREFETCH", default=True)


def auto_loss_forward_enabled() -> bool:
    """``HALO_GRPO_AUTO_LOSS_FORWARD`` (default on): take the old-policy log-probs from the loss forward whenever
    nothing blocks it, instead of a separate no-grad pass."""
    return env_flag("HALO_GRPO_AUTO_LOSS_FORWARD", default=True)


def async_completion_log_enabled() -> bool:
    """``HALO_GRPO_ASYNC_COMPLETION_LOG`` (default on): write completion tables on a background thread in ``train()``."""
    return env_flag("HALO_GRPO_ASYNC_COMPLETION_LOG", default=True)


def offline_grpo_pack_enabled() -> bool:
    """``HALO_OFFLINE_GRPO_PACK`` (default on): score a multi-row offline GRPO micro-batch as one ``[1, N]`` varlen
    forward where the attention keeps the packed rows apart."""
    return env_flag("HALO_OFFLINE_GRPO_PACK", default=True)


def rl_uniform_settings() -> dict[str, object]:
    """The switches that change a rank's collectives, as resolved values."""
    return {
        "HALO_GRPO_ROLLOUT_PREFETCH": rollout_prefetch_enabled(),
        "HALO_GRPO_AUTO_LOSS_FORWARD": auto_loss_forward_enabled(),
        "HALO_WEIGHT_SYNC_STREAM": weight_sync_stream_enabled(),
        "HALO_OFFLINE_GRPO_PACK": offline_grpo_pack_enabled(),
    }


def reject_divergent_rl_settings() -> None:
    """COLLECTIVE: raise on every rank when the ranks resolved a GRPO speed-path switch differently."""
    reject_divergent_settings(
        rl_uniform_settings(), "A GRPO speed-path switch", "Ranks would issue different collectives."
    )
