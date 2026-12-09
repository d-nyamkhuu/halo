"""Job-wide settings every rank must agree on, and the COLLECTIVE check that refuses a divergence."""

import os
from datetime import timedelta

from halo.checkpoint.writing import (
    resolve_checkpoint_write_threads,
    resolve_checkpoint_writers_per_node,
    validate_checkpoint_write_threads,
    validate_checkpoint_writers_per_node,
)
from halo.distributed.expert_parallel.deepep.capacity import GIN_MAX_TOKENS_PER_RANK
from halo.distributed.expert_parallel.deepep.settings import (
    DEEPEP_GPU_TIMEOUT_S,
    DEEPEP_NUM_QPS,
    DEEPEP_NUM_SMS,
    EP_CAPACITY_DEDUP,
)
from halo.distributed.expert_parallel.families.gpt_oss import gptoss_packed_gate_up_enabled
from halo.distributed.expert_parallel.moe_layer.layer import ep_wgrad_overlap_enabled
from halo.distributed.fsdp import fsdp_early_head_reduce_enabled
from halo.distributed.grad_reduce import GRAD_BUCKET_MB, async_grad_reduce_enabled
from halo.env import env_flag, fs_probe_timeout, nccl_timeout, store_timeout, weight_sync_gather_ahead
from halo.kernels import fp32_matmul, moe_permute, quack_grouped_mm
from halo.kernels.fused_router import fused_router_enabled
from halo.kernels.gradient_norm import fused_grad_norm_enabled
from halo.kernels.residual_rms_norm import residual_rms_norm_enabled
from halo.model_loading.dtype import resolved_float32_matmul_precision
from halo.models.attention.sdpa_flex_sliding import flex_sliding_enabled
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV, flash_attention_deterministic
from halo.models.gradient_checkpointing_plan import (
    auto_gc_fractional_setting,
    auto_gc_per_layer_enabled,
    auto_gc_plan_enabled,
)
from halo.models.scoped_cudagraph import scoped_cuda_graphs_enabled
from halo.optimizers import adamw_bf16
from halo.runtime.consensus import reject_divergent_settings
from halo.runtime.cuda_connections import auto_cuda_max_connections_enabled
from halo.runtime.manual_gc import manual_gc_enabled, manual_gc_interval
from halo.runtime.ranks import has_process_group
from halo.weight_sync.parity_probe import resolve_parity_probe_mode


def _resolve_owner_flag(module: object, resolver_name: str, env_name: str, default: bool) -> bool:
    resolver = getattr(module, resolver_name, None)
    return bool(resolver()) if callable(resolver) else env_flag(env_name, default=default)


# Fixed by the launch or written identically on every rank (``full_determinism``), so one join per process is enough.
_env_uniformity_verified = False


def rank_uniform_settings() -> dict[str, object]:
    """Settings every rank of a collective path must agree on, as resolved values, so a launcher exporting a default on
    the head node only still passes. ``EP_DISABLE_GIN`` is DeepEP's raw string; unset or blank, the elastic backend
    derives it from topology identically on every rank of a group."""
    return {
        "HALO_QUACK_GROUPED_MM": _resolve_owner_flag(
            quack_grouped_mm, "quack_grouped_mm_enabled", "HALO_QUACK_GROUPED_MM", True
        ),
        "HALO_QUACK_SM90_DYNAMIC": quack_grouped_mm.quack_sm90_dynamic_mode(),
        "HALO_QUACK_CLC_SCHEDULER": _resolve_owner_flag(
            quack_grouped_mm, "quack_clc_scheduler_enabled", "HALO_QUACK_CLC_SCHEDULER", True
        ),
        "HALO_FUSED_ROUTER": fused_router_enabled(),
        "HALO_FUSED_UNPERMUTE_BIAS_BWD": _resolve_owner_flag(
            moe_permute, "fused_unpermute_bias_bwd_enabled", "HALO_FUSED_UNPERMUTE_BIAS_BWD", True
        ),
        "HALO_FP32_LINEAR_TC_SPLIT": _resolve_owner_flag(
            fp32_matmul, "fp32_linear_tc_split_enabled", "HALO_FP32_LINEAR_TC_SPLIT", True
        ),
        "HALO_FUSED_GRAD_NORM": fused_grad_norm_enabled(),
        "HALO_ADAMW_UNMASKED_INTERIOR": _resolve_owner_flag(
            adamw_bf16, "adamw_unmasked_interior_enabled", "HALO_ADAMW_UNMASKED_INTERIOR", True
        ),
        "HALO_ADAMW_HYBRID_BATCH": _resolve_owner_flag(
            adamw_bf16, "adamw_hybrid_batch_enabled", "HALO_ADAMW_HYBRID_BATCH", True
        ),
        "HALO_ADAMW_MAX_REGISTERS": adamw_bf16.adamw_max_registers_override(),
        "HALO_ADAMW_CACHE_TABLES": _resolve_owner_flag(
            adamw_bf16, "adamw_cache_tables_enabled", "HALO_ADAMW_CACHE_TABLES", True
        ),
        "HALO_AUTO_GC_PLAN": auto_gc_plan_enabled(),
        "HALO_AUTO_GC_PER_LAYER": auto_gc_per_layer_enabled(),
        "HALO_AUTO_GC_FRACTIONAL": auto_gc_fractional_setting(),
        "HALO_MANUAL_GC": manual_gc_enabled(),
        "HALO_MANUAL_GC_INTERVAL": manual_gc_interval(),
        "HALO_EP_WGRAD_OVERLAP": ep_wgrad_overlap_enabled(),
        "HALO_ASYNC_GRAD_REDUCE": async_grad_reduce_enabled(),
        "HALO_FSDP_EARLY_HEAD_REDUCE": fsdp_early_head_reduce_enabled(),
        "HALO_AUTO_CUDA_MAX_CONNECTIONS": auto_cuda_max_connections_enabled(),
        "HALO_GPTOSS_PACKED_GATE_UP": gptoss_packed_gate_up_enabled(),
        "HALO_RESIDUAL_RMS_NORM": residual_rms_norm_enabled(),
        "HALO_SCOPED_CUDA_GRAPHS": scoped_cuda_graphs_enabled(),
        "HALO_EP_CAPACITY_DEDUP": EP_CAPACITY_DEDUP,
        "HALO_DEEPEP_GPU_TIMEOUT_SECONDS": DEEPEP_GPU_TIMEOUT_S,
        "HALO_DEEPEP_NUM_SMS": DEEPEP_NUM_SMS,
        "HALO_DEEPEP_NUM_QPS": DEEPEP_NUM_QPS,
        "HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK": GIN_MAX_TOKENS_PER_RANK,
        # In the operator's unit, so a divergence message names a value they can grep for.
        "HALO_GRAD_BUCKET_MB": GRAD_BUCKET_MB,
        "HALO_CHECKPOINT_WRITE_THREADS": resolve_checkpoint_write_threads(),
        "HALO_CHECKPOINT_WRITERS_PER_NODE": resolve_checkpoint_writers_per_node(),
        "DIST_NCCL_TIMEOUT_MINUTES": nccl_timeout() // timedelta(minutes=1),
        "DIST_STORE_TIMEOUT_HOURS": store_timeout() // timedelta(hours=1),
        "DIST_FS_PROBE_TIMEOUT_SECONDS": fs_probe_timeout() // timedelta(seconds=1),
        "EP_DISABLE_GIN": os.environ.get("EP_DISABLE_GIN", "").strip() or None,
        FLASH_ATTENTION_DETERMINISTIC_ENV: flash_attention_deterministic(),
        "HALO_FLEX_SLIDING": flex_sliding_enabled(),
        "HALO_FP32_MATMUL_PRECISION": resolved_float32_matmul_precision(),
        "HALO_WEIGHT_SYNC_GATHER_AHEAD": weight_sync_gather_ahead(),
        "HALO_WEIGHT_SYNC_PARITY_PROBE": resolve_parity_probe_mode(),
    }


def agree_rank_uniform_env() -> None:
    """COLLECTIVE over the world, once per process: raise when ranks disagree on a setting, since a divergence hangs
    (with ``HALO_EP_CAPACITY_DEDUP`` off a rank runs the capacity all-reduce on every MoE layer, its peers once).
    Latches only once a process group exists. Also refuses a negative ``HALO_CHECKPOINT_WRITE_THREADS`` and a
    negative ``HALO_CHECKPOINT_WRITERS_PER_NODE``."""
    global _env_uniformity_verified
    if _env_uniformity_verified:
        return
    reject_divergent_settings(
        rank_uniform_settings(),
        "Rank-uniform toolkit environment",
        "Every rank of the job must agree on these — the check is world-wide, because "
        "HALO_EP_CAPACITY_DEDUP changes how many collectives a rank runs, HALO_GRAD_BUCKET_MB sets "
        "the chunk boundaries of the bucketed gradient reductions (EP, TP and QLoRA sweeps alike), "
        "HALO_CHECKPOINT_WRITE_THREADS whether a rank refuses a save its peers have entered, "
        "HALO_CHECKPOINT_WRITERS_PER_NODE which ranks retain which chunks of a gathered save, "
        "DIST_NCCL_TIMEOUT_MINUTES / DIST_STORE_TIMEOUT_HOURS decide which rank gives up on a join "
        "first, DIST_FS_PROBE_TIMEOUT_SECONDS how long every rank looks for the filesystem probe's file, "
        "FLASH_ATTENTION_DETERMINISTIC which attention backend a head_dim-256 model loads (FA4 or its "
        "fallback), HALO_FLEX_SLIDING which one an SDPA run of a sliding-window model loads, "
        "HALO_FP32_MATMUL_PRECISION whether a rank's fp32 matmuls round through TF32, "
        "HALO_WEIGHT_SYNC_GATHER_AHEAD the order in which the RL weight sync issues its expert gathers, "
        "HALO_WEIGHT_SYNC_PARITY_PROBE whether a rank runs the first push's probe forward, and the rest are wire "
        "parameters shared by both ends of the all-to-all.",
    )
    # Agreed by now, so a refused count raises on every rank before a save's first gather.
    validate_checkpoint_write_threads(resolve_checkpoint_write_threads())
    validate_checkpoint_writers_per_node(resolve_checkpoint_writers_per_node())
    _env_uniformity_verified = has_process_group()
