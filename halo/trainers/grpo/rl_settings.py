"""Kill switches of the GRPO speed paths, and the COLLECTIVE check that every rank resolved them alike."""

from halo.env import env_flag
from halo.runtime.consensus import reject_divergent_settings


def offline_grpo_pack_enabled() -> bool:
    """``HALO_OFFLINE_GRPO_PACK`` (default on): score a multi-row offline GRPO micro-batch as one ``[1, N]`` varlen
    forward where the attention keeps the packed rows apart."""
    return env_flag("HALO_OFFLINE_GRPO_PACK", default=True)


def rl_uniform_settings() -> dict[str, object]:
    """The switches that change a rank's collectives, as resolved values."""
    return {
        "HALO_OFFLINE_GRPO_PACK": offline_grpo_pack_enabled(),
    }


def reject_divergent_rl_settings() -> None:
    """COLLECTIVE: raise on every rank when the ranks resolved a GRPO speed-path switch differently."""
    reject_divergent_settings(
        rl_uniform_settings(), "A GRPO speed-path switch", "Ranks would issue different collectives."
    )
