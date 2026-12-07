"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased; fp32 params (``fp32_router`` / ``fp32_experts``) take the same fused
launch without rounding. The fused step advances ``_version`` itself, as its Triton stores are invisible to ATen and
every reader of the counter, autograd's check on saved tensors among them, must see each write."""

import functools
import logging
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.distributed.tensor import DTensor

from halo.env import env_flag, env_int
from halo.log import report_backend
from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    SR_BLOCK_SIZE,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_pair,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
# The master dtypes the fused launch steps: bf16 with stochastic rounding, fp32 without.
_FUSED_DTYPES = frozenset({torch.bfloat16, torch.float32})
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
# Small-tensor hybrid batching threshold & table size on architectures whose default launch steps one tensor (SM90/SM120):
# tensors under 262,144 elements (<512 KiB bf16) batch together into TABLE_SIZE=128 while large tensors keep TABLE_SIZE=1.
_SMALL_TENSOR_BATCH_THRESHOLD = 262_144
_SMALL_TENSOR_TABLE_SIZE = 128
# B200 and B300, where the multi-tensor launch is measured. Elsewhere each launch steps one tensor at TABLE_SIZE 1,
# which compiles to a lone tensor's per-element code.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(10, 0), (10, 3)})
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
# Per-architecture register cap for _adam_bf16_sr_kernel (8 warps = 256 threads/CTA). The legacy 32-register cap
# spilled to local memory across SM90 (32 B stack on TABLE_SIZE=128), SM100/103 (8-32 B stack), and SM120 (16 B
# stack). On 64-warp/SM architectures (SM90, SM100/103), 48 eliminates aligned spills while keeping 62.5% occupancy
# (5 CTAs/SM vs 50% at 64) and won paired ABBA on SM90; on 48-warp/SM SM120, 64 retains 66.7% occupancy (4 CTAs/SM)
# while eliminating unaligned spills and won paired ABBA on RTX PRO 6000.
_ADAM_MAX_REGISTERS = 48
_ADAM_MAX_REGISTERS_BY_CAPABILITY: dict[tuple[int, int], int] = {
    (9, 0): 48,
    (10, 0): 48,
    (10, 3): 48,
    (12, 0): 64,
}
_CACHE_RING_SLOTS = 3
_SR_SEED_MASK_U64 = np.uint64((1 << 30) - 1)
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit
def _adamw_step_block(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    tensor,
    n_elements,
    seed,
    p_off,
    grad_off,
    ea_off,
    easq_off,
    beta1,
    beta2,
    step_size,
    bc2_sqrt,
    eps,
    wd_factor,
    block,
    HAS_GRAD_SCALE: tl.constexpr,
    BF16_MASTER: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    QUARTER: tl.constexpr,
    MASKED: tl.constexpr,
):
    lane = tl.arange(0, QUARTER)
    offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
    if MASKED:
        mask = offsets < n_elements
        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)
    else:
        p = tl.load(p_base + p_off + offsets).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets)
        ea = tl.load(ea_base + ea_off + offsets).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets).to(tl.float32)

    grad = grad_raw.to(tl.float32)
    if HAS_GRAD_SCALE:
        scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
        grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)

    # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
    one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
    one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
    ea = tl.fma(one_minus_beta1, grad, beta1 * ea)

    if BF16_MASTER:
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)
        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        if MASKED:
            tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)
        else:
            tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16))

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        easq_out = sr_round_to_bf16(easq, easq_noise)
        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        p_out = sr_round_to_bf16(p, rand_noise)
        if MASKED:
            tl.store(easq_base + easq_off + offsets, easq_out, mask=mask)
            tl.store(p_base + p_off + offsets, p_out, mask=mask)
        else:
            tl.store(easq_base + easq_off + offsets, easq_out)
            tl.store(p_base + p_off + offsets, p_out)
    else:
        # ATen's addcmul_(grad, grad, value=1-beta2) multiplies grad*grad before scaling by (1-beta2).
        easq = tl.fma(one_minus_beta2, grad * grad, beta2 * easq)
        # ATen divides by a host scalar as a multiply by its host-computed fp64 reciprocal (passed in bc2_sqrt).
        denom = tl.sqrt_rn(easq) * bc2_sqrt + eps
        p = tl.fma(-step_size, tl.div_rn(ea, denom), p * wd_factor)
        if MASKED:
            tl.store(ea_base + ea_off + offsets, ea, mask=mask)
            tl.store(easq_base + easq_off + offsets, easq, mask=mask)
            tl.store(p_base + p_off + offsets, p, mask=mask)
        else:
            tl.store(ea_base + ea_off + offsets, ea)
            tl.store(easq_base + easq_off + offsets, easq)
            tl.store(p_base + p_off + offsets, p)


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    BF16_MASTER: tl.constexpr,
    UNMASKED_INTERIOR: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused Adam step for a group of bf16 params (``BF16_MASTER``): reads bf16, computes fp32, stochastically rounds
    the writes. Otherwise a group of fp32 params, rounded op by op as the eager fp32 step rounds on CUDA, which
    :func:`_launch_fused` keeps by compiling it without fp contraction.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    full_end = tl.minimum(end_block, n_elements // BLOCK_SIZE) if UNMASKED_INTERIOR else first_block
    for masked in tl.static_range(2):
        if masked == 1 or UNMASKED_INTERIOR:
            lo = tl.maximum(first_block, full_end) if masked == 1 else first_block
            hi = end_block if masked == 1 else full_end
            for block in range(lo, hi):
                _adamw_step_block(
                    p_base,
                    grad_base,
                    ea_base,
                    easq_base,
                    hparam_table,
                    num_tensors,
                    grad_scale_ptr,
                    tensor,
                    n_elements,
                    seed,
                    p_off,
                    grad_off,
                    ea_off,
                    easq_off,
                    beta1,
                    beta2,
                    step_size,
                    bc2_sqrt,
                    eps,
                    wd_factor,
                    block,
                    HAS_GRAD_SCALE,
                    BF16_MASTER,
                    BLOCK_SIZE,
                    QUARTER,
                    masked == 1,
                )


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*((tensor.device, tensor.dtype) for tensor in self.tensors), self.divisible)


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _fused_update(
    p: Tensor, name: str, state: dict, group: dict, hparams: tuple[float, ...] | None = None
) -> _FusedUpdate:
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    # The kernel derives both noise streams from the first seed.
    seed = sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0]
    if hparams is None:
        beta1, beta2 = group["betas"]
        hparams = (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


def _can_fuse_fp32(p: Tensor, state: dict, group: dict) -> bool:
    """Whether an FP32 update satisfies the flat, scalar-hyperparameter kernel contract.

    The eager path accepts tensor learning rates and strided local shards. The multi-tensor Triton table does not:
    it addresses each role as a flat range and stores its scalar hyperparameters in an FP32 table. Keep those cases
    on the eager update, along with a 32-bit-safe element bound.
    """
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    n = tensors[0].numel()
    step_size = _step_hparams(group, state["step"])[2]
    return (
        n < 2**31
        and isinstance(step_size, (float, int))
        and tensors[1].dtype in (torch.float32, torch.bfloat16)
        and tensors[2].dtype == torch.float32
        and tensors[3].dtype == torch.float32
        and all(t.numel() == n and t.is_contiguous() for t in tensors)
    )


def _table_hparams(update: _FusedUpdate) -> tuple[float, ...]:
    """For fp32 masters, replace ``bc2_sqrt`` with its float64 reciprocal (matching ATen's ``div_scalar``)."""
    hp = update.hparams
    if update.tensors[0].dtype == torch.bfloat16:
        return hp
    return (*hp[: _ROW_BC2_SQRT.value], 1.0 / hp[_ROW_BC2_SQRT.value], *hp[_ROW_BC2_SQRT.value + 1 :])


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    first_programs, numels, seeds = rows[_ROW_FIRST_PROGRAM], rows[_ROW_NUMEL], rows[_ROW_SEED]
    offsets = [rows[row] for row in _ROLE_ROWS]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)
        for column, tensor, base, size in zip(offsets, update.tensors, bases, sizes, strict=True):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            column.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    index = torch.tensor(rows, dtype=torch.int64)
    hparams = torch.tensor(
        list(zip(*(_table_hparams(update) for update in updates), strict=True)), dtype=torch.float32
    )
    return index, hparams, num_programs


def adamw_unmasked_interior_enabled() -> bool:
    """Resolved ``HALO_ADAMW_UNMASKED_INTERIOR`` flag (default on)."""
    return env_flag("HALO_ADAMW_UNMASKED_INTERIOR", default=True)


def adamw_hybrid_batch_enabled() -> bool:
    """Resolved ``HALO_ADAMW_HYBRID_BATCH`` flag (default on)."""
    return env_flag("HALO_ADAMW_HYBRID_BATCH", default=True)


def adamw_cache_tables_enabled() -> bool:
    """Resolved ``HALO_ADAMW_CACHE_TABLES`` flag (default on)."""
    return env_flag("HALO_ADAMW_CACHE_TABLES", default=True)


def adamw_max_registers_override() -> int | None:
    """Resolved ``HALO_ADAMW_MAX_REGISTERS`` override (``None`` = per-arch default, ``0`` = uncapped, ``>0`` = cap)."""
    value = env_int("HALO_ADAMW_MAX_REGISTERS", None)
    if value is None:
        return None
    if value < 0:
        logger.warning(f"Ignoring HALO_ADAMW_MAX_REGISTERS={value!r} (expected >= 0); using per-arch default.")
        return None
    return value


def _adam_max_registers(device: torch.device) -> int | None:
    override = adamw_max_registers_override()
    if override is not None:
        return None if override == 0 else override
    try:
        capability = torch.cuda.get_device_capability(device)
    except (AssertionError, RuntimeError):
        return _ADAM_MAX_REGISTERS
    return _ADAM_MAX_REGISTERS_BY_CAPABILITY.get(capability, _ADAM_MAX_REGISTERS)


def _splitmix64_u64(x: np.uint64 | np.ndarray) -> np.uint64 | np.ndarray:
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def _report_adamw_backend(cap: int, maxnreg: int | None = None) -> None:
    if cap > 1:
        choice = "multi_tensor"
    elif adamw_hybrid_batch_enabled():
        choice = "hybrid_batch"
    else:
        choice = "single_tensor"
    report_backend("adamw", choice, cap=cap, maxnreg=maxnreg)


def _launch_fused_kernel(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    num_tensors: int,
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
    spec_kwargs: dict[str, bool],
    *,
    unmasked_interior: bool,
    maxnreg: int | None,
) -> None:
    if num_tensors > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {num_tensors} tensors"
        )
    bf16_master = p.dtype == torch.bfloat16
    _adam_bf16_sr_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        num_tensors,
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        BF16_MASTER=bf16_master,
        UNMASKED_INTERIOR=unmasked_interior,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=maxnreg,
        # Contracted, a multiply and an add the eager fp32 step rounds apart would round once.
        enable_fp_fusion=bf16_master,
        **spec_kwargs,
    )


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    _launch_fused_kernel(
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        len(updates),
        index,
        hparams,
        num_programs,
        grad_scale,
        skip,
        table_size,
        _specialization(update.divisible for update in updates),
        unmasked_interior=adamw_unmasked_interior_enabled(),
        maxnreg=_adam_max_registers(p.device),
    )


_default_launch_fused = _launch_fused


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    capability = torch.cuda.get_device_capability(device)
    if capability in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


def _dispatch_single_tensor_launches(
    device: torch.device,
    launches: Sequence[list[_FusedUpdate]],
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    """Fast path for ``table_size == 1`` (SM90): pack every launch's 7-int64 index and 8-fp32 hparam table directly
    into one flat host list per slab without per-parameter tensor allocations or slice copies."""
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    idx_vals: list[int] = []
    hp_vals: list[float] = []
    program_counts: list[int] = []
    idx_stride = (_INDEX_ROWS + 1) & ~1  # 8 int64s = 64 B (16-byte aligned)
    hp_stride = 8  # 8 fp32s = 32 B (16-byte aligned)
    for launch in launches:
        update = launch[0]
        tensors = update.tensors
        n = tensors[0].numel()
        for tensor in tensors:
            if tensor.numel() != n or not tensor.is_contiguous():
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset 0 beside a {n}-element parameter"
                )
        idx_vals.extend((0, n, update.seed, 0, 0, 0, 0, 0))
        hp_vals.extend(_table_hparams(update))
        program_counts.append((n + per_program - 1) // per_program)
    idx_dev = torch.tensor(idx_vals, dtype=torch.int64).pin_memory().to(device, non_blocking=True)
    hp_dev = torch.tensor(hp_vals, dtype=torch.float32).pin_memory().to(device, non_blocking=True)
    for i, (launch, num_programs) in enumerate(zip(launches, program_counts, strict=True)):
        ioff = i * idx_stride
        hoff = i * hp_stride
        _launch_fused(
            launch,
            idx_dev[ioff : ioff + _INDEX_ROWS].view(_INDEX_ROWS, 1),
            hp_dev[hoff : hoff + hp_stride].view(hp_stride, 1),
            num_programs,
            grad_scale,
            skip,
            table_size,
        )


def _dispatch_fused_launches(
    launches: Sequence[list[_FusedUpdate]], grad_scale: Tensor | None, skip: Tensor | None
) -> None:
    """Pack every fused launch's tables into one pinned H2D slab per device (2 copies total instead of 2 per launch),
    preserving 16-byte slice alignment so Triton's pointer divisibility matches lone launches."""
    if not launches:
        return
    launches_by_device: dict[torch.device, list[list[_FusedUpdate]]] = defaultdict(list)
    for launch in launches:
        launches_by_device[launch[0].tensors[0].device].append(launch)
    for device, dev_launches in launches_by_device.items():
        table_size = _tensors_per_launch(device)
        _report_adamw_backend(table_size, _adam_max_registers(device))
        if len(dev_launches) > 1 and all(len(launch) == 1 for launch in dev_launches):
            _dispatch_single_tensor_launches(device, dev_launches, grad_scale, skip, table_size)
            continue
        entries = [(launch, *_launch_tables(launch)) for launch in dev_launches]
        if len(entries) == 1:
            launch, index, hparams, num_programs = entries[0]
            eff_table = _SMALL_TENSOR_TABLE_SIZE if (table_size == 1 and len(launch) > 1) else table_size
            _launch_fused(
                launch,
                index.pin_memory().to(device, non_blocking=True),
                hparams.pin_memory().to(device, non_blocking=True),
                num_programs,
                grad_scale,
                skip,
                eff_table,
            )
            continue
        # 16-byte alignment: 2 int64s (16 B) and 4 float32s (16 B).
        idx_spans: list[tuple[int, int]] = []
        hp_spans: list[tuple[int, int]] = []
        idx_total = 0
        hp_total = 0
        for _, index, hparams, _ in entries:
            n_idx = index.numel()
            n_hp = hparams.numel()
            idx_spans.append((idx_total, n_idx))
            hp_spans.append((hp_total, n_hp))
            idx_total += (n_idx + 1) & ~1
            hp_total += (n_hp + 3) & ~3
        idx_host = torch.empty(idx_total, dtype=torch.int64)
        hp_host = torch.empty(hp_total, dtype=torch.float32)
        for (_, index, hparams, _), (ioff, inum), (hoff, hnum) in zip(entries, idx_spans, hp_spans, strict=True):
            idx_host[ioff : ioff + inum].copy_(index.reshape(-1))
            hp_host[hoff : hoff + hnum].copy_(hparams.reshape(-1))
        idx_dev = idx_host.pin_memory().to(device, non_blocking=True)
        hp_dev = hp_host.pin_memory().to(device, non_blocking=True)
        for (launch, index, hparams, num_programs), (ioff, inum), (hoff, hnum) in zip(
            entries, idx_spans, hp_spans, strict=True
        ):
            eff_table = _SMALL_TENSOR_TABLE_SIZE if (table_size == 1 and len(launch) > 1) else table_size
            _launch_fused(
                launch,
                idx_dev[ioff : ioff + inum].view(index.shape),
                hp_dev[hoff : hoff + hnum].view(hparams.shape),
                num_programs,
                grad_scale,
                skip,
                eff_table,
            )


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


def _eager_adam_fp32_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    decays: bool,
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
    flagged_operands: tuple[Tensor, ...] | None = None,
) -> None:
    """Eager AdamW step for one fp32 parameter; a ``skip`` rides its :func:`_flagged_fp32_operands`."""
    # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding, so the
    # pointwise update on local shards writes through.
    p_data = to_local(p).detach()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
    if skip is not None:
        if flagged_operands is None:
            flagged_operands = _flagged_fp32_operands(skip, p_data.dtype, beta1, beta2, wd_factor, eps)
        skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands
        # A select, as a non-finite gradient survives multiplication by zero.
        grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
    exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
    exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
    if decays:
        p_data.mul_(p_decay)
    denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
    p_data.addcdiv_(exp_avg, denom, value=-step_size)


@dataclass
class _CachedLaunch:
    items: list[tuple[Tensor, int, int, int, int]]  # (param, p_ptr, ea_ptr, easq_ptr, numel)
    param_indices: np.ndarray
    group_indices: np.ndarray
    single_group: int | None
    dtypes: tuple[torch.dtype, torch.dtype, torch.dtype, torch.dtype]
    g_elem_size: int
    g_aligned: bool
    bf16_master: bool
    divisible: tuple[bool, bool, bool, bool, bool]
    spec_kwargs: dict[str, bool]
    table_size: int
    num_programs: int
    grad_ptrs: np.ndarray
    steps_scratch: np.ndarray


class _CachedDevicePlan:
    def __init__(
        self, device: torch.device, cap: int, maxnreg: int | None, entries: Sequence[tuple[_CachedLaunch, Tensor]]
    ) -> None:
        self.device, self.is_cuda, self.cap, self.maxnreg = device, device.type == "cuda", cap, maxnreg
        self.launches = [cl for cl, _ in entries]
        self.spans: list[tuple[int, int, int, int]] = []
        idx_total = hp_total = 0
        for cl, index in entries:
            n_idx, n_hp = index.numel(), 8 * len(cl.items)
            self.spans.append((idx_total, n_idx, hp_total, n_hp))
            idx_total += (n_idx + 1) & ~1
            hp_total += (n_hp + 3) & ~3
        self.idx_template = np.zeros(idx_total, dtype=np.int64)
        for (_, index), (ioff, inum, _, _) in zip(entries, self.spans, strict=True):
            self.idx_template[ioff : ioff + inum] = index.reshape(-1).numpy()
        slots = _CACHE_RING_SLOTS if self.is_cuda else 1
        self.ring = [
            [
                idx_h := torch.empty(idx_total, dtype=torch.int64, pin_memory=self.is_cuda),
                hp_h := torch.empty(hp_total, dtype=torch.float32, pin_memory=self.is_cuda),
                idx_h.numpy(),
                hp_h.numpy(),
                torch.cuda.Event() if self.is_cuda else None,
                False,
            ]
            for _ in range(slots)
        ]
        self.ring_pos = 0
        self.idx_dev = torch.empty(idx_total, dtype=torch.int64, device=device) if self.is_cuda else None
        self.hp_dev = torch.empty(hp_total, dtype=torch.float32, device=device) if self.is_cuda else None
        self.dev_views = (
            [
                (
                    self.idx_dev[ioff : ioff + inum].view(_INDEX_ROWS, len(cl.items)),
                    self.hp_dev[hoff : hoff + hnum].view(8, len(cl.items)),
                )
                for cl, (ioff, inum, hoff, hnum) in zip(self.launches, self.spans, strict=True)
            ]
            if self.is_cuda
            else []
        )


@dataclass
class _CachedStepPlan:
    group_param_ids: tuple[tuple[int, ...], ...]
    group_param_names: tuple[tuple[str, ...], ...]
    devices: list[_CachedDevicePlan]
    no_grad_params: list[Tensor]
    empty_fused_params: list[tuple[Tensor, tuple[torch.dtype, ...], torch.device]]
    fused_params: list[Tensor]
    hybrid_batch: bool
    has_fp32: bool


def _build_cached_step_plan(
    param_groups: Sequence[dict],
    ready_launches: Sequence[list[_FusedUpdate]],
    param_meta: dict[int, tuple[int, str]],
    no_grad_params: list[Tensor],
    empty_fused_params: list[tuple[Tensor, tuple[torch.dtype, ...], torch.device]],
    fused_params: list[Tensor],
    hybrid_batch: bool,
) -> _CachedStepPlan:
    launches_by_device: dict[torch.device, list[list[_FusedUpdate]]] = defaultdict(list)
    has_fp32 = any(item[1][0] == torch.float32 for item in empty_fused_params)
    for launch in ready_launches:
        launches_by_device[launch[0].tensors[0].device].append(launch)
        has_fp32 = has_fp32 or launch[0].tensors[0].dtype == torch.float32
    devices: list[_CachedDevicePlan] = []
    for device, dev_launches in launches_by_device.items():
        cap, maxnreg = _tensors_per_launch(device), _adam_max_registers(device)
        entries: list[tuple[_CachedLaunch, Tensor]] = []
        for launch in dev_launches:
            index, _, num_programs = _launch_tables(launch)
            eff_table = _SMALL_TENSOR_TABLE_SIZE if (cap == 1 and len(launch) > 1) else cap
            first = launch[0]
            p0, g0, ea0, easq0 = first.tensors
            g_idx = [param_meta[id(u.param)][0] for u in launch]
            m = len(launch)
            cl = _CachedLaunch(
                items=[
                    (
                        u.param,
                        u.tensors[0].data_ptr(),
                        u.tensors[2].data_ptr(),
                        u.tensors[3].data_ptr(),
                        u.tensors[0].numel(),
                    )
                    for u in launch
                ],
                param_indices=np.array([sr_param_index(param_meta[id(u.param)][1]) for u in launch], dtype=np.uint64),
                group_indices=np.array(g_idx, dtype=np.int64),
                single_group=g_idx[0] if len(set(g_idx)) == 1 else None,
                dtypes=(p0.dtype, g0.dtype, ea0.dtype, easq0.dtype),
                g_elem_size=g0.element_size(),
                g_aligned=first.divisible[2],
                bf16_master=p0.dtype == torch.bfloat16,
                divisible=first.divisible,
                spec_kwargs=_specialization([first.divisible]),
                table_size=eff_table,
                num_programs=num_programs,
                grad_ptrs=np.empty(m, dtype=np.int64),
                steps_scratch=np.empty(m, dtype=np.uint64),
            )
            entries.append((cl, index))
        devices.append(_CachedDevicePlan(device, cap, maxnreg, entries))
    return _CachedStepPlan(
        group_param_ids=tuple(tuple(map(id, g["params"])) for g in param_groups),
        group_param_names=tuple(tuple(g["param_names"]) for g in param_groups),
        devices=devices,
        no_grad_params=no_grad_params,
        empty_fused_params=empty_fused_params,
        fused_params=fused_params,
        hybrid_batch=hybrid_batch,
        has_fp32=has_fp32,
    )


def _group_hparam_col(group: dict, step: int, bf16_master: bool) -> np.ndarray:
    beta1, beta2 = group["betas"]
    hp = (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)
    if not bf16_master:
        hp = (*hp[: _ROW_BC2_SQRT.value], 1.0 / hp[_ROW_BC2_SQRT.value], *hp[_ROW_BC2_SQRT.value + 1 :])
    return np.array(hp, dtype=np.float32)


def _local_quad(p: Tensor, st: dict) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    g, ea, easq = p.grad, st["exp_avg"], st["exp_avg_sq"]
    return (
        p._local_tensor if isinstance(p, DTensor) else p,
        g._local_tensor if isinstance(g, DTensor) else g,
        ea._local_tensor if isinstance(ea, DTensor) else ea,
        easq._local_tensor if isinstance(easq, DTensor) else easq,
    )


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 and fp32 params take the fused Triton step (eager with ``use_triton=False`` or off CUDA), many per launch
    on sm_100/103 and one elsewhere; fp32 params (``fp32_router`` / ``fp32_experts``) take plain AdamW, unrounded."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._grad_scale: Tensor | None = None
        self._launch_cache: _CachedStepPlan | None = None
        self._step_skip_decrement_only: bool = False

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        self._launch_cache = None
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._launch_cache = None
        super().load_state_dict(state_dict)

    def settle_step(self, skipped: bool) -> None:
        if self._step_skip_decrement_only:
            self._step_skip_decrement_only = False
            if skipped:
                for group in self.param_groups:
                    for p in group["params"]:
                        self.state[p]["step"] -= 1
            return
        if skipped:
            self._launch_cache = None
        super().settle_step(skipped)

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        super().zero_grad(set_to_none=set_to_none)

    def _try_cached_step(self, grad_scale: Tensor | None) -> bool:
        cache = self._launch_cache
        groups = self.param_groups
        if (
            cache is None
            or not self._use_triton
            or not adamw_cache_tables_enabled()
            or adamw_hybrid_batch_enabled() != cache.hybrid_batch
            or len(groups) != len(cache.group_param_ids)
        ):
            return False
        for g, expected_ids, expected_names in zip(
            groups, cache.group_param_ids, cache.group_param_names, strict=True
        ):
            if tuple(map(id, g["params"])) != expected_ids or tuple(g["param_names"]) != expected_names:
                return False
            if cache.has_fp32 and not isinstance(g["lr"], (float, int)):
                return False
        for dev_plan in cache.devices:
            if (
                _tensors_per_launch(dev_plan.device) != dev_plan.cap
                or _adam_max_registers(dev_plan.device) != dev_plan.maxnreg
            ):
                return False

        state_dict = self.state
        states_to_inc: list[dict] = []
        for p in cache.no_grad_params:
            st = state_dict.get(p)
            if p.grad is not None or st is None or "step" not in st:
                return False
            states_to_inc.append(st)
        for p, dtypes, dev in cache.empty_fused_params:
            st = state_dict.get(p)
            if p.grad is None or not p.is_cuda or st is None or "step" not in st:
                return False
            quad = _local_quad(p, st)
            if any(
                t.numel() != 0 or t.dtype != dt or t.device != dev or not t.is_contiguous()
                for t, dt in zip(quad, dtypes, strict=True)
            ):
                return False
            states_to_inc.append(st)

        spy_mode = _launch_fused is not _default_launch_fused
        first_step, uniform_step = -1, True
        launch_bases: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
        for dev_plan in cache.devices:
            dev = dev_plan.device
            for cl in dev_plan.launches:
                p_dt, g_dt, ea_dt, easq_dt = cl.dtypes
                g_al, g_elem, g_ptrs, steps_arr = cl.g_aligned, cl.g_elem_size, cl.grad_ptrs, cl.steps_scratch
                base_g_ptr, bases = 0, None
                for i, (p, p_ptr, ea_ptr, easq_ptr, numel) in enumerate(cl.items):
                    st = state_dict.get(p)
                    if p.grad is None or not p.is_cuda or st is None or "step" not in st:
                        return False
                    p_l, g_l, ea_l, easq_l = _local_quad(p, st)
                    gp = g_l.data_ptr()
                    if (
                        p_l.data_ptr() != p_ptr
                        or ea_l.data_ptr() != ea_ptr
                        or easq_l.data_ptr() != easq_ptr
                        or p_l.numel() != numel
                        or g_l.numel() != numel
                        or ea_l.numel() != numel
                        or easq_l.numel() != numel
                        or p_l.dtype != p_dt
                        or g_l.dtype != g_dt
                        or ea_l.dtype != ea_dt
                        or easq_l.dtype != easq_dt
                        or p_l.device != dev
                        or g_l.device != dev
                        or ea_l.device != dev
                        or easq_l.device != dev
                        or ((gp & 15) == 0) != g_al
                        or not (
                            p_l.is_contiguous()
                            and g_l.is_contiguous()
                            and ea_l.is_contiguous()
                            and easq_l.is_contiguous()
                        )
                    ):
                        return False
                    if i == 0:
                        base_g_ptr, bases = gp, (p_l, g_l, ea_l, easq_l)
                    elif (gp - base_g_ptr) % g_elem:
                        return False
                    g_ptrs[i] = gp
                    s = st["step"]
                    if first_step < 0:
                        first_step = s
                    elif s != first_step:
                        uniform_step = False
                    steps_arr[i] = s + 1
                    states_to_inc.append(st)
                assert bases is not None
                launch_bases.append(bases)

        skip, self._armed_skip = self._armed_skip, None
        self._state_before_step = None
        self._step_skip_decrement_only = skip is not None
        for st in states_to_inc:
            st["step"] += 1

        unmasked_interior = adamw_unmasked_interior_enabled()
        if uniform_step:
            new_step = first_step + 1
            step_mix = _splitmix64_u64(np.uint64(_SR_KEY ^ new_step))
            group_hp_bf16 = np.column_stack([_group_hparam_col(g, new_step, True) for g in groups])
            group_hp_fp32 = (
                np.column_stack([_group_hparam_col(g, new_step, False) for g in groups]) if cache.has_fp32 else None
            )
            hp_cache: dict[tuple[int, int, bool], np.ndarray] = {}
        else:
            step_mix, group_hp_bf16, group_hp_fp32, hp_cache = np.uint64(0), None, None, {}

        base_idx = 0
        for dev_plan in cache.devices:
            _report_adamw_backend(dev_plan.cap, dev_plan.maxnreg)
            slot = dev_plan.ring[dev_plan.ring_pos]
            dev_plan.ring_pos = (dev_plan.ring_pos + 1) % len(dev_plan.ring)
            idx_h, hp_h, idx_np, hp_np, ev, armed = slot
            if armed and ev is not None:
                ev.synchronize()
                slot[5] = False
            np.copyto(idx_np, dev_plan.idx_template)
            for cl, (ioff, inum, hoff, hnum) in zip(dev_plan.launches, dev_plan.spans, strict=True):
                m = len(cl.items)
                idx_v = idx_np[ioff : ioff + inum].reshape(_INDEX_ROWS, m)
                hp_v = hp_np[hoff : hoff + hnum].reshape(8, m)
                if uniform_step:
                    seeds = (_splitmix64_u64(step_mix ^ cl.param_indices) & _SR_SEED_MASK_U64).astype(np.int64)
                    ghp = group_hp_bf16 if cl.bf16_master else group_hp_fp32
                    assert ghp is not None
                    hp_v[:, :] = (
                        ghp[:, cl.single_group : cl.single_group + 1]
                        if cl.single_group is not None
                        else ghp[:, cl.group_indices]
                    )
                else:
                    step_mix_v = _splitmix64_u64(np.uint64(_SR_KEY) ^ cl.steps_scratch)
                    seeds = (_splitmix64_u64(step_mix_v ^ cl.param_indices) & _SR_SEED_MASK_U64).astype(np.int64)
                    for col in range(m):
                        key = (int(cl.group_indices[col]), int(cl.steps_scratch[col]), cl.bf16_master)
                        if key not in hp_cache:
                            hp_cache[key] = _group_hparam_col(groups[key[0]], key[1], key[2])
                        hp_v[:, col] = hp_cache[key]
                idx_v[_ROW_SEED.value, :] = seeds
                if m > 1:
                    idx_v[_ROW_GRAD.value, :] = (cl.grad_ptrs - cl.grad_ptrs[0]) // cl.g_elem_size

            if dev_plan.is_cuda:
                assert dev_plan.idx_dev is not None and dev_plan.hp_dev is not None
                dev_plan.idx_dev.copy_(idx_h, non_blocking=True)
                dev_plan.hp_dev.copy_(hp_h, non_blocking=True)
                if ev is not None:
                    ev.record()
                    slot[5] = True
                views = dev_plan.dev_views
            else:
                idx_c, hp_c = idx_h.clone(), hp_h.clone()
                views = [
                    (
                        idx_c[ioff : ioff + inum].view(_INDEX_ROWS, len(cl.items)),
                        hp_c[hoff : hoff + hnum].view(8, len(cl.items)),
                    )
                    for cl, (ioff, inum, hoff, hnum) in zip(dev_plan.launches, dev_plan.spans, strict=True)
                ]

            for cl, (idx_t, hp_t) in zip(dev_plan.launches, views, strict=True):
                if not spy_mode:
                    _launch_fused_kernel(
                        *launch_bases[base_idx],
                        len(cl.items),
                        idx_t,
                        hp_t,
                        cl.num_programs,
                        grad_scale,
                        skip,
                        cl.table_size,
                        cl.spec_kwargs,
                        unmasked_interior=unmasked_interior,
                        maxnreg=dev_plan.maxnreg,
                    )
                else:
                    seeds_col = idx_t[_ROW_SEED.value].tolist()
                    spy_updates = [
                        _FusedUpdate(
                            item[0],
                            _local_quad(item[0], state_dict[item[0]]),
                            tuple(hp_t[:, j].tolist()),
                            int(seeds_col[j]),
                            cl.divisible,
                        )
                        for j, item in enumerate(cl.items)
                    ]
                    _launch_fused(spy_updates, idx_t, hp_t, cl.num_programs, grad_scale, skip, cl.table_size)
                base_idx += 1

        if cache.fused_params:
            torch.autograd.graph.increment_version(cache.fused_params)
        return True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        self._step_skip_decrement_only = False
        if self._try_cached_step(grad_scale):
            return loss
        self._launch_cache = None

        skip = self._take_step_skip(self.param_groups)
        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        small_pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        hybrid_batch = adamw_hybrid_batch_enabled()
        ready_launches: list[list[_FusedUpdate]] = []
        fused_params: list[Tensor] = []
        no_grad_params: list[Tensor] = []
        empty_fused_params: list[tuple[Tensor, tuple[torch.dtype, ...], torch.device]] = []
        param_meta: dict[int, tuple[int, str]] = {}
        had_eager = False
        for g_idx, group in enumerate(self.param_groups):
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            beta1, beta2 = group["betas"]
            one_minus_beta1, one_minus_beta2 = 1.0 - beta1, 1.0 - beta2
            hparams_by_step: dict[int, tuple[float, ...]] = {}
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                if p.grad is None:
                    no_grad_params.append(p)
                    continue

                if (
                    self._use_triton
                    and p.is_cuda
                    and (p.dtype == torch.bfloat16 or (p.dtype == torch.float32 and _can_fuse_fp32(p, state, group)))
                ):
                    fused_params.append(p)
                    param_meta[id(p)] = (g_idx, name)
                    step = state["step"]
                    hparams = hparams_by_step.get(step)
                    if hparams is None:
                        hparams = (*_step_hparams(group, step), one_minus_beta1, one_minus_beta2)
                        hparams_by_step[step] = hparams
                    update = _fused_update(p, name, state, group, hparams=hparams)
                    numel = update.tensors[0].numel()
                    if not numel:
                        p_l, g_l, ea_l, easq_l = update.tensors
                        empty_fused_params.append((p, (p_l.dtype, g_l.dtype, ea_l.dtype, easq_l.dtype), p_l.device))
                        continue
                    cap = _tensors_per_launch(update.tensors[0].device)
                    if cap == 1 and hybrid_batch and numel < _SMALL_TENSOR_BATCH_THRESHOLD:
                        launch = small_pending[update.group_key]
                        launch.append(update)
                        if len(launch) == _SMALL_TENSOR_TABLE_SIZE:
                            ready_launches.append(launch)
                            small_pending[update.group_key] = []
                        continue
                    launch = pending[update.group_key]
                    launch.append(update)
                    if len(launch) == cap:
                        ready_launches.append(launch)
                        pending[update.group_key] = []
                    continue
                had_eager = True
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
                if p.dtype == torch.bfloat16:
                    _eager_adam_bf16_step(
                        p,
                        p.grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        sr_seed_pair(_SR_KEY, state["step"], sr_param_index(name)),
                        grad_scale,
                        skip,
                    )
                    continue

                if skip is not None and p.dtype not in flagged_operands:
                    flagged_operands[p.dtype] = _flagged_fp32_operands(skip, p.dtype, beta1, beta2, wd_factor, eps)
                _eager_adam_fp32_step(
                    p,
                    p.grad,
                    state["exp_avg"],
                    state["exp_avg_sq"],
                    step_size,
                    bc2_sqrt,
                    eps,
                    wd_factor,
                    beta1,
                    beta2,
                    group["weight_decay"] != 0.0,
                    grad_scale,
                    skip,
                    flagged_operands.get(p.dtype),
                )

        for launch in pending.values():
            if launch:
                ready_launches.append(launch)
        for launch in small_pending.values():
            if launch:
                ready_launches.append(launch)
        if ready_launches:
            _dispatch_fused_launches(ready_launches, grad_scale, skip)
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        if adamw_cache_tables_enabled() and self._use_triton and not had_eager and ready_launches:
            self._launch_cache = _build_cached_step_plan(
                self.param_groups,
                ready_launches,
                param_meta,
                no_grad_params,
                empty_fused_params,
                fused_params,
                hybrid_batch,
            )
        return loss


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    if is_global_main_process():
        params = [p for g in grouped for p in g["params"]]
        counts = {dtype: sum(p.numel() for p in params if p.dtype == dtype) for dtype in _FUSED_DTYPES}
        launch_device = next((p.device for p in params if p.dtype in _FUSED_DTYPES and p.is_cuda), None)
        step = (
            "eager step"
            if launch_device is None
            else f"fused Triton step, up to {_tensors_per_launch(launch_device)} per launch"
        )
        logger.info(
            f"✓ AdamWBF16 optimizer ({step}): {counts[torch.bfloat16] / 1e6:.1f}M bf16 params (SR), "
            f"{counts[torch.float32] / 1e6:.1f}M fp32 params (unrounded)"
        )
    return optimizer
