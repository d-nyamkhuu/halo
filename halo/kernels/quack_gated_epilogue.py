"""QuACK CuTe-DSL gated-activation epilogue fusion for frozen BF16 Inkling 2 MoE experts.

Fuses Inkling 2's softcapped SwiGLU (``gate_cap * tanh(g / gate_cap) * sigmoid(g) * up_cap * tanh(u / up_cap)``)
into the FC1 grouped GEMM epilogue (with ``store_d=False`` under ``no_grad`` checkpointing so ``preact`` is never
written to HBM) and fuses its backward derivative into the FC2 dgrad epilogue (with ``outputs=()`` since frozen
experts need no recomputed ``postact`` for ``wgrad``).

Gated on exact ``(major, minor)`` capabilities ``(9, 0)``, ``(10, 0)``, ``(10, 3)``, and ``(12, 0)``, behind the
``HALO_QUACK_GATED_EPILOGUE`` kill-switch, with a portable fallback to separate grouped GEMM + Triton ``fused_glu``.
"""

from __future__ import annotations

import functools
import logging
from typing import Any

import torch

from halo.env import env_flag
from halo.kernels.device_properties import device_capability
from halo.kernels.quack_grouped_mm import (
    PATCH_STATE_UNUSABLE,
    _acquire_zeroed_tile_semaphore,
    _aligned_16,
    _ensure_quack_064_ragged_tma_patch,
    _resolve_schedule_for_cap,
    quack_grouped_mm_2d3d,
    resolve_cu_seqlens,
    use_quack_grouped_mm,
)
from halo.log import report_backend

logger = logging.getLogger(__name__)

_DEFAULT_ON_CAPS = frozenset({(9, 0), (10, 0), (10, 3), (12, 0)})
_SUPPORTED_CAPS = frozenset({(9, 0), (10, 0), (10, 3), (12, 0), (12, 1)})

# Shape-invariant cached GemmEpiPlan table:
# (kind, gate_cap, up_cap, dev_idx, dtype, b_row_major, sched) -> (plan, run_gemm_epi_plan, uses_semaphore)
_epi_plan_cache: dict[tuple, tuple[Any, Any, bool]] = {}


def clear_quack_gated_epilogue_cache() -> None:
    """Clear the shape-invariant QuACK gated-epilogue plan cache (for tests)."""
    _epi_plan_cache.clear()


@functools.cache
def _import_quack_epilogue_api():
    """Return QuACK CuTe-DSL epilogue primitives, or ``None`` if unavailable."""
    try:
        import cutlass.cute as cute  # noqa: PLC0415
        from cutlass import const_expr  # noqa: PLC0415
        from cutlass.cutlass_dsl import dsl_user_op  # noqa: PLC0415
        from quack.activation import sigmoid as q_sigmoid  # noqa: PLC0415
        from quack.activation import tanh as q_tanh  # noqa: PLC0415
        from quack.epilogue.frontend import gemm_epilogue  # noqa: PLC0415
        from quack.epilogue.math import pack, unpack  # noqa: PLC0415
        from quack.gemm_runtime.host import run_gemm_epi_plan  # noqa: PLC0415
    except ImportError:
        return None
    return cute, const_expr, dsl_user_op, q_tanh, q_sigmoid, gemm_epilogue, pack, unpack, run_gemm_epi_plan


def quack_gated_epilogue_available() -> bool:
    """Whether QuACK's CuTe-DSL ``@gemm_epilogue`` API is importable."""
    return _import_quack_epilogue_api() is not None


def quack_gated_epilogue_enabled(device_index: int | None = None) -> bool:
    """Resolved ``HALO_QUACK_GATED_EPILOGUE`` flag (default on for SM90, SM100/103, SM120)."""
    default = device_capability(device_index) in _DEFAULT_ON_CAPS if torch.cuda.is_available() else True
    return env_flag("HALO_QUACK_GATED_EPILOGUE", default=default)


def can_run_quack_softcapped_ffn(
    x: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    offs: torch.Tensor | None,
    *,
    ep_size: int = 1,
) -> bool:
    """True when the fused QuACK softcapped-SwiGLU frozen FFN can run on this device and shapes."""
    if offs is None or not x.is_cuda or not w_gate_up.is_cuda or not w_down.is_cuda or not offs.is_cuda:
        return False
    dev_idx = x.device.index
    cap = device_capability(dev_idx)
    if cap not in _SUPPORTED_CAPS:
        return False
    if not quack_gated_epilogue_enabled(dev_idx) or not use_quack_grouped_mm(dev_idx, ep_size=ep_size):
        return False
    if not quack_gated_epilogue_available():
        return False
    if x.dtype != torch.bfloat16 or w_gate_up.dtype != torch.bfloat16 or w_down.dtype != torch.bfloat16:
        return False
    if x.ndim != 2 or w_gate_up.ndim != 3 or w_down.ndim != 3:
        return False
    _, hidden = x.shape
    num_experts, w_in, two_inter = w_gate_up.shape
    if w_in != hidden or two_inter % 2 != 0:
        return False
    inter = two_inter // 2
    if w_down.shape != (num_experts, inter, hidden):
        return False
    # 16-byte BF16 alignment (8 elements) and even pair count for acc_pair / packed_cd_b16x2.
    if hidden == 0 or inter == 0 or hidden % 8 != 0 or inter % 8 != 0:
        return False
    return _aligned_16(x) and _aligned_16(w_gate_up) and _aligned_16(w_down)


def _tag_float(value: float) -> str:
    return repr(float(value)).replace(".", "p").replace("-", "m").replace("+", "")


@functools.lru_cache(maxsize=16)
def _build_softcapped_silu_mods(gate_cap: float, up_cap: float):
    """Build and cache QuACK ``@gemm_epilogue`` mods with ``(gate_cap, up_cap)`` baked into source."""
    api = _import_quack_epilogue_api()
    if api is None:
        raise ImportError("quack.epilogue.frontend.gemm_epilogue is not available.")
    cute, const_expr, dsl_user_op, q_tanh, q_sigmoid, gemm_epilogue, pack, unpack, _ = api

    gc = float(gate_cap)
    uc = float(up_cap)
    inv_g = 1.0 / gc
    inv_u = 1.0 / uc
    cap_prod = gc * uc
    tag = f"g{_tag_float(gc)}_u{_tag_float(uc)}"

    # Generate distinct source code per (gate_cap, up_cap) so QuACK's bytecode/source JIT fingerprint
    # never aliases two distinct softcap pairs.
    src = f"""
@dsl_user_op
def _softcapped_silu_fwd_{tag}(g, u, *, loc=None, ip=None):
    if const_expr(not isinstance(g, tuple)):
        tg = q_tanh(g * {inv_g!r}, loc=loc, ip=ip)
        tu = q_tanh(u * {inv_u!r}, loc=loc, ip=ip)
        s = q_sigmoid(g, loc=loc, ip=ip)
        return (tg * s) * (tu * {cap_prod!r})
    else:
        tg = q_tanh(cute.arch.mul_packed_f32x2(g, ({inv_g!r}, {inv_g!r})), loc=loc, ip=ip)
        tu = q_tanh(cute.arch.mul_packed_f32x2(u, ({inv_u!r}, {inv_u!r})), loc=loc, ip=ip)
        s = q_sigmoid(g, loc=loc, ip=ip)
        tgs = cute.arch.mul_packed_f32x2(tg, s)
        tuc = cute.arch.mul_packed_f32x2(tu, ({cap_prod!r}, {cap_prod!r}))
        return cute.arch.mul_packed_f32x2(tgs, tuc)

@dsl_user_op
def _softcapped_silu_bwd_{tag}(g, u, dout, *, loc=None, ip=None):
    if const_expr(not isinstance(g, tuple)):
        tg = q_tanh(g * {inv_g!r}, loc=loc, ip=ip)
        tu = q_tanh(u * {inv_u!r}, loc=loc, ip=ip)
        s = q_sigmoid(g, loc=loc, ip=ip)
        cg = tg * {gc!r}
        cu = tu * {uc!r}
        d_cg = 1.0 - tg * tg
        d_cu = 1.0 - tu * tu
        ds_g = s * (1.0 - s)
        dgate = dout * cu * (d_cg * s + cg * ds_g)
        dup = dout * (cg * s) * d_cu
        return dgate, dup
    else:
        tg = q_tanh(cute.arch.mul_packed_f32x2(g, ({inv_g!r}, {inv_g!r})), loc=loc, ip=ip)
        tu = q_tanh(cute.arch.mul_packed_f32x2(u, ({inv_u!r}, {inv_u!r})), loc=loc, ip=ip)
        s = q_sigmoid(g, loc=loc, ip=ip)
        cg = cute.arch.mul_packed_f32x2(tg, ({gc!r}, {gc!r}))
        cu = cute.arch.mul_packed_f32x2(tu, ({uc!r}, {uc!r}))
        d_cg = cute.arch.fma_packed_f32x2(tg, (-tg[0], -tg[1]), (1.0, 1.0))
        d_cu = cute.arch.fma_packed_f32x2(tu, (-tu[0], -tu[1]), (1.0, 1.0))
        one_minus_s = cute.arch.sub_packed_f32x2((1.0, 1.0), s)
        ds_g = cute.arch.mul_packed_f32x2(s, one_minus_s)
        cg_s = cute.arch.mul_packed_f32x2(cg, s)
        term = cute.arch.fma_packed_f32x2(d_cg, s, cute.arch.mul_packed_f32x2(cg, ds_g))
        dout_cu = cute.arch.mul_packed_f32x2(dout, cu)
        dgate = cute.arch.mul_packed_f32x2(dout_cu, term)
        dout_cgs = cute.arch.mul_packed_f32x2(dout, cg_s)
        dup = cute.arch.mul_packed_f32x2(dout_cgs, d_cu)
        return dgate, dup

@gemm_epilogue(outputs=("mAuxOut",), mode="acc_pair")
def fwd_store_preact(acc):
    g, u = unpack(acc)
    return {{"D": pack(g, u), "mAuxOut": _softcapped_silu_fwd_{tag}(g, u)}}

@gemm_epilogue(outputs=("mAuxOut",), mode="acc_pair")
def fwd_no_preact(acc):
    g, u = unpack(acc)
    return {{"mAuxOut": _softcapped_silu_fwd_{tag}(g, u)}}

@gemm_epilogue(outputs=(), mode="packed_cd_b16x2")
def dgated_frozen(acc, c):
    g, u = unpack(c)
    dg, du = _softcapped_silu_bwd_{tag}(g, u, acc)
    return {{"D": pack(dg, du)}}
"""
    ns: dict[str, Any] = {
        "cute": cute,
        "const_expr": const_expr,
        "dsl_user_op": dsl_user_op,
        "q_tanh": q_tanh,
        "q_sigmoid": q_sigmoid,
        "gemm_epilogue": gemm_epilogue,
        "pack": pack,
        "unpack": unpack,
        "__name__": f"halo.kernels._quack_softcapped_{tag}",
    }
    exec(compile(src, f"<halo-quack-softcapped:{tag}>", "exec"), ns)  # noqa: S102
    return ns["fwd_store_preact"], ns["fwd_no_preact"], ns["dgated_frozen"]


def _launch_epi_fast(
    mod: Any,
    kind: str,
    gate_cap: float,
    up_cap: float,
    mat_a: torch.Tensor,
    mat_b_kern: torch.Tensor,
    mat_d: torch.Tensor | None,
    mat_c: torch.Tensor | None,
    epi_args: dict[str, torch.Tensor],
    cu_seqlens_m: torch.Tensor,
    *,
    b_row_major: bool,
    total_rows: int,
    num_experts: int,
) -> None:
    """Launch a QuACK ``EpiMod`` via its shape-invariant cached ``GemmEpiPlan``."""
    dev_idx = mat_a.device.index
    cap = device_capability(dev_idx)
    patch_state = _ensure_quack_064_ragged_tma_patch(dev_idx)
    if patch_state == PATCH_STATE_UNUSABLE:
        raise RuntimeError("QuACK ragged-TMA patch state is UNUSABLE; set HALO_QUACK_GATED_EPILOGUE=0 to fall back.")
    sched = _resolve_schedule_for_cap(cap, total_rows=total_rows, num_experts=num_experts)
    fast_key = (kind, gate_cap, up_cap, dev_idx, mat_a.dtype, b_row_major, sched)
    cached = _epi_plan_cache.get(fast_key)
    if cached is not None:
        plan, run_plan, uses_semaphore = cached
        sem = _acquire_zeroed_tile_semaphore(mat_a.device) if uses_semaphore else None
        run_plan(
            plan,
            mat_a,
            mat_b_kern,
            mat_d,
            mat_c,
            epi_args,
            tile_count_semaphore=sem,
            cu_seqlens_m=cu_seqlens_m,
        )
        return

    api = _import_quack_epilogue_api()
    run_plan = api[-1]
    uses_semaphore = sched.dynamic_scheduler and cap[0] <= 9
    sem = _acquire_zeroed_tile_semaphore(mat_a.device) if uses_semaphore else None
    report_backend(
        "moe_gated_epilogue",
        "quack_softcapped_silu",
        cap=f"{cap[0]}.{cap[1]}",
        patch=patch_state,
    )
    plan = mod.gemm(
        mat_a,
        mat_b_kern,
        mat_d,
        mat_c,
        epi_args=epi_args,
        tile_M=sched.tile_m,
        tile_N=sched.tile_n,
        cluster_M=sched.cluster_m,
        cluster_N=sched.cluster_n,
        pingpong=sched.pingpong,
        persistent=sched.persistent,
        is_dynamic_persistent=sched.dynamic_scheduler,
        max_swizzle_size=sched.max_swizzle_size,
        tile_count_semaphore=sem,
        cu_seqlens_m=cu_seqlens_m,
    )
    _epi_plan_cache[fast_key] = (plan, run_plan, uses_semaphore)


class _QuackFrozenSoftcappedFFN(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_gu_inter: torch.Tensor,
        w_down: torch.Tensor,
        offs: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        gate_cap: float,
        up_cap: float,
        ep_size: int,
        ensure_interleaved: Any = None,
    ) -> torch.Tensor:
        total_m = x.shape[0]
        num_experts, _, two_inter = w_gu_inter.shape
        inter = two_inter // 2
        if total_m == 0:
            ctx.empty = True
            ctx.save_for_backward()
            return torch.empty((0, w_down.shape[2]), device=x.device, dtype=x.dtype)

        ctx.empty = False
        cu_m = resolve_cu_seqlens(offs, cu_seqlens)
        mod_pre, mod_nopre, _ = _build_softcapped_silu_mods(gate_cap, up_cap)
        # Inside autograd.Function.forward, torch.is_grad_enabled() is always False;
        # ctx.needs_input_grad[0] reflects whether the caller enabled grad AND x requires grad.
        need_preact = bool(ctx.needs_input_grad[0])
        postact = torch.empty((total_m, inter), device=x.device, dtype=x.dtype)
        b_row_major = w_gu_inter.stride(2) == 1
        if need_preact:
            preact = torch.empty((total_m, two_inter), device=x.device, dtype=x.dtype)
            _launch_epi_fast(
                mod_pre,
                "fwd_preact",
                gate_cap,
                up_cap,
                x,
                w_gu_inter.mT,
                preact,
                None,
                {"mAuxOut": postact},
                cu_m,
                b_row_major=b_row_major,
                total_rows=total_m,
                num_experts=num_experts,
            )
            ctx.save_for_backward(preact, w_gu_inter, w_down, offs, cu_m)
            ctx.gate_cap = gate_cap
            ctx.up_cap = up_cap
            ctx.ep_size = ep_size
            ctx.ensure_interleaved = ensure_interleaved
        else:
            _launch_epi_fast(
                mod_nopre,
                "fwd_nopreact",
                gate_cap,
                up_cap,
                x,
                w_gu_inter.mT,
                None,
                None,
                {"mAuxOut": postact},
                cu_m,
                b_row_major=b_row_major,
                total_rows=total_m,
                num_experts=num_experts,
            )
        return quack_grouped_mm_2d3d(postact, w_down, offs, cu_seqlens=cu_m, ep_size=ep_size)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.empty:
            return (
                torch.empty((0, grad_out.shape[1]), device=grad_out.device, dtype=grad_out.dtype),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        if ctx.ensure_interleaved is not None:
            ctx.ensure_interleaved()
        preact, w_gu_inter, w_down, offs, cu_m = ctx.saved_tensors
        dout = grad_out.contiguous()
        total_m = dout.shape[0]
        num_experts = w_down.shape[0]
        _, _, mod_dgated = _build_softcapped_silu_mods(ctx.gate_cap, ctx.up_cap)
        dpreact = torch.empty_like(preact)
        # w_down is [E, I, H] = (w_down.transpose(1, 2)).mT, matching mod.gemm's (E, N, K) orientation.
        _launch_epi_fast(
            mod_dgated,
            "dgated_frozen",
            ctx.gate_cap,
            ctx.up_cap,
            dout,
            w_down,
            dpreact,
            preact,
            {},
            cu_m,
            b_row_major=w_down.stride(2) == 1,
            total_rows=total_m,
            num_experts=num_experts,
        )
        dx = quack_grouped_mm_2d3d(dpreact, w_gu_inter.transpose(1, 2), offs, cu_seqlens=cu_m, ep_size=ctx.ep_size)
        return dx, None, None, None, None, None, None, None, None


def interleave_gate_up_inplace(weight: torch.Tensor, chunk_experts: int = 8) -> None:
    """Permute ``[E, H, 2I]`` from ``[gate | up]`` to interleaved ``[g0, u0, ...]`` in place."""
    num_experts, hidden, two_inter = weight.shape
    inter = two_inter // 2
    chunk = max(1, min(chunk_experts, num_experts))
    buf = torch.empty((chunk, hidden, two_inter), device=weight.device, dtype=weight.dtype)
    for start in range(0, num_experts, chunk):
        end = min(start + chunk, num_experts)
        sl = buf[: end - start]
        src = weight[start:end]
        sl[:, :, 0::2].copy_(src[:, :, :inter])
        sl[:, :, 1::2].copy_(src[:, :, inter:])
        src.copy_(sl)


def deinterleave_gate_up_inplace(weight: torch.Tensor, chunk_experts: int = 8) -> None:
    """Inverse of :func:`interleave_gate_up_inplace`: ``[g0, u0, ...]`` -> ``[gate | up]`` in place."""
    num_experts, hidden, two_inter = weight.shape
    inter = two_inter // 2
    chunk = max(1, min(chunk_experts, num_experts))
    buf = torch.empty((chunk, hidden, two_inter), device=weight.device, dtype=weight.dtype)
    for start in range(0, num_experts, chunk):
        end = min(start + chunk, num_experts)
        sl = buf[: end - start]
        src = weight[start:end]
        sl[:, :, :inter].copy_(src[:, :, 0::2])
        sl[:, :, inter:].copy_(src[:, :, 1::2])
        src.copy_(sl)


def quack_frozen_softcapped_ffn(
    x: torch.Tensor,
    w_gu_inter: torch.Tensor,
    w_down: torch.Tensor,
    offs: torch.Tensor,
    *,
    gate_cap: float,
    up_cap: float,
    cu_seqlens: torch.Tensor | None = None,
    ep_size: int = 1,
    ensure_interleaved: Any = None,
) -> torch.Tensor:
    """Run fused QuACK softcapped-SwiGLU MoE FFN on pre-interleaved frozen BF16 weights."""
    return _QuackFrozenSoftcappedFFN.apply(
        x, w_gu_inter, w_down, offs, cu_seqlens, float(gate_cap), float(up_cap), ep_size, ensure_interleaved
    )
