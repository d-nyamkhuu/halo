"""Raise ``CUDA_DEVICE_MAX_CONNECTIONS`` from the image default ``1`` to ``8`` before ``cuInit`` on multi-GPU
EP+FSDP2 runs so overlapped comm streams do not serialize onto one hardware queue."""

import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

from halo.env import env_flag

logger = logging.getLogger(__name__)

_PARALLEL_CLI_KEYS = (
    "expert_parallel_size",
    "tensor_parallel_size",
    "expert_tensor_parallel_size",
    "pipeline_parallel_size",
)
_auto_cuda_max_connections_applied = False


def auto_cuda_max_connections_enabled() -> bool:
    """Whether Halo raises ``CUDA_DEVICE_MAX_CONNECTIONS`` from ``1`` to ``8`` on eligible multi-GPU EP+FSDP2 runs."""
    return env_flag("HALO_AUTO_CUDA_MAX_CONNECTIONS", default=True)


def auto_cuda_max_connections_applied() -> bool:
    """Whether :func:`raise_cuda_max_connections` raised ``CUDA_DEVICE_MAX_CONNECTIONS`` to ``8``."""
    return _auto_cuda_max_connections_applied


def _launcher_world_size_from_env() -> int:
    for var in ("WORLD_SIZE", "SLURM_STEP_NUM_TASKS", "SLURM_NTASKS"):
        raw = os.environ.get(var)
        if raw is not None and raw.strip():
            try:
                return int(raw)
            except ValueError:
                pass
    return 1


def _cuda_already_initialized() -> bool:
    """True when ``torch`` is loaded and CUDA is initialized (mutating ``CUDA_DEVICE_MAX_CONNECTIONS`` is too late)."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    cuda_mod = getattr(torch_mod, "cuda", None)
    is_init = getattr(cuda_mod, "is_initialized", None)
    return bool(is_init()) if callable(is_init) else False


def _parse_int_or_one(raw: object) -> int:
    if isinstance(raw, bool):
        return 1
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        try:
            return int(raw.strip("\"'"))
        except ValueError:
            return 1
    return 1


def _load_yaml_axes(path: Path, axes: dict[str, int]) -> None:
    if not path.is_file():
        return
    try:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return
    if not isinstance(parsed, dict):
        return
    for key in _PARALLEL_CLI_KEYS:
        if key in parsed and parsed[key] is not None:
            axes[key] = _parse_int_or_one(parsed[key])


def raise_cuda_max_connections(argv: Sequence[str] | None = None) -> bool:
    """Before ``cuInit``: raise ``CUDA_DEVICE_MAX_CONNECTIONS`` from image default ``1`` to ``8`` on multi-GPU
    EP+FSDP2 runs (``expert_parallel_size > 1`` without TP, expert-TP, or PP). Explicit values other than ``1`` are
    honored, ``HALO_AUTO_CUDA_MAX_CONNECTIONS=0`` disables the bump, and an already-initialized CUDA context logs a
    warning without mutating the environment."""
    global _auto_cuda_max_connections_applied
    if not auto_cuda_max_connections_enabled():
        return False
    if _launcher_world_size_from_env() <= 1:
        return False
    if os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "") not in ("", "1"):
        return False

    args = list(sys.argv[1:] if argv is None else argv)
    axes = dict.fromkeys(_PARALLEL_CLI_KEYS, 1)

    for token in args:
        if not token.startswith("-") and token.endswith((".yaml", ".yml")):
            _load_yaml_axes(Path(token), axes)
        elif token.startswith("--config=") and token.endswith((".yaml", ".yml")):
            _load_yaml_axes(Path(token.split("=", 1)[1]), axes)

    idx = 0
    while idx < len(args):
        token = args[idx]
        if token.startswith("--"):
            body = token[2:]
            if "=" in body:
                key, val = body.split("=", 1)
                norm = key.replace("-", "_")
                if norm in axes:
                    axes[norm] = _parse_int_or_one(val)
            else:
                norm = body.replace("-", "_")
                if norm in axes and idx + 1 < len(args):
                    axes[norm] = _parse_int_or_one(args[idx + 1])
                    idx += 1
        idx += 1

    if (
        axes["expert_parallel_size"] <= 1
        or axes["tensor_parallel_size"] > 1
        or axes["expert_tensor_parallel_size"] > 1
        or axes["pipeline_parallel_size"] > 1
    ):
        return False
    if _cuda_already_initialized():
        logger.warning(
            "CUDA is already initialized; cannot raise CUDA_DEVICE_MAX_CONNECTIONS=8 before cuInit for EP+FSDP2."
        )
        return False
    os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "8"
    _auto_cuda_max_connections_applied = True
    return True
