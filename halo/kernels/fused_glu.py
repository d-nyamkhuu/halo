"""Fused GLU combines for MoE expert compute: one row-strided Triton kernel pair serves SiLU, tanh-GELU, the clamped
SwiGLU family and Inkling 2's softcapped SwiGLU. :meth:`GluCombine.packed` reads a fused ``[gate | up]`` projection in
place and returns its gradient as one buffer, so the expert path copies on neither side of the activation."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag
from halo.hardware import device_capability
from halo.kernels.triton_fast_launch import launch_triton_fast

logger = logging.getLogger(__name__)

# ``HALO_FUSED_GLU=0`` runs every combine eagerly on CUDA too, for a GPU where a GLU kernel fails to build.
_FUSED_GLU_ENABLED = env_flag("HALO_FUSED_GLU", True)


def softcap_inv_mul_enabled() -> bool:
    """Multiply by ``1 / softcap`` instead of FP32 ``/ softcap`` in Inkling-2 softcapped-SwiGLU Triton kernels."""
    return env_flag("HALO_SOFTCAP_INV_MUL", default=True)


def softcap_fast_tanh_enabled() -> bool:
    """Use PTX ``tanh.approx.f32`` in softcapped-SwiGLU kernels (default OFF; opt-in for user-approved numerics)."""
    return env_flag("HALO_SOFTCAP_FAST_TANH", default=False)


def _use_fast_tanh(device_index: int, enabled: bool) -> bool:
    return (
        enabled
        and os.environ.get("TRITON_INTERPRET") != "1"
        and torch.cuda.is_available()
        and device_capability(device_index) >= (7, 5)
    )


@triton.jit
def ptx_tanh_approx(x):
    """Hardware SFU ``tanh.approx.f32`` (SM75+). Caller gates on capability and ``TRITON_INTERPRET != 1``."""
    return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


_SILU = 0
_GELU_TANH = 1
_CLAMPED_SILU = 2  # alpha-scaled SiLU with the clamps of the GptOss/DeepSeek-V4/Step-3.7 family
_SOFTCAPPED_SILU = 3  # Inkling 2's: the gate's linear factor and the up half softcapped, the sigmoid on the raw gate

# torch's tanh-GELU, 0.5*x*(1 + tanh(sqrt(2/pi)*(x + k*x^3))); ``tl.constexpr`` because a ``@triton.jit``
# body reads only constexpr module globals.
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)

# Both saturating tails, both signs, zero and near-zero; it separates every registered ``ACT2FN`` activation.
_ACTIVATION_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def _computes_exactly(act_fn: object, reference_fn: Callable[[torch.Tensor], torch.Tensor], name: str) -> bool:
    """Bit for bit over the probe vector; behavioural, as ``ACT2FN["silu"]`` is neither ``nn.SiLU`` nor ``F.silu``.
    Callers latch the result at construction, so an activation whose parameters train away keeps the kernel."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = reference_fn(probe)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against {name}; treating it as non-{name}.")
        return False


def is_silu_activation(act_fn: object) -> bool:
    return _computes_exactly(act_fn, torch.nn.functional.silu, "F.silu")


def is_gelu_tanh_activation(act_fn: object) -> bool:
    """Exact (erf) GELU is a different function from the tanh-GELU the kernel hardcodes."""
    return _computes_exactly(act_fn, lambda x: torch.nn.functional.gelu(x, approximate="tanh"), "tanh-GELU")


def silu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def gelu_tanh_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def gptoss_glu_eager(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


def clamped_silu_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """DeepSeek-V4 and GLM-5 Next."""
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


def silu_then_clamp_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Step-3.7. Saturates at ``limit`` rather than ``silu(limit)``, and its gate gradient vanishes elsewhere."""
    return torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


def softcapped_silu_mul_eager(
    gate: torch.Tensor, up: torch.Tensor, gate_softcap: float, up_softcap: float
) -> torch.Tensor:
    """Inkling 2's ``cap * tanh(x / cap)`` on the gate factor and the up half, in fp32 and cast back."""
    dtype = gate.dtype
    gate, up = gate.float(), up.float()
    capped_gate = torch.tanh(gate / gate_softcap) * gate_softcap
    capped_up = torch.tanh(up / up_softcap) * up_softcap
    return (capped_gate * torch.sigmoid(gate) * capped_up).to(dtype)


def _glu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """Keyed on the width alone, so the EP layer's small-token warmup compiles the binary a full dispatch runs. Tuned
    on the Gemma 4 and Qwen/GLM expert widths."""
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit
def _gelu_tanh_terms(gate):
    """tanh-GELU of ``gate``, and the tanh its derivative reuses."""
    tanh_inner = tanh(_GELU_SQRT_2_OVER_PI * (gate + _GELU_TANH_COEFF * gate * gate * gate))
    return 0.5 * gate * (1.0 + tanh_inner), tanh_inner


@triton.jit
def _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED: tl.constexpr, UP_PLUS_ONE: tl.constexpr):
    up_g = tl.minimum(tl.maximum(up, -limit), limit)
    if UP_PLUS_ONE:
        up_g = up_g + 1.0
    gate_a = gate if CLAMP_ACTIVATED else tl.minimum(gate, limit)
    s = tl.sigmoid(gate_a * alpha)
    glu = gate_a * s
    activated = tl.minimum(glu, limit) if CLAMP_ACTIVATED else glu
    return activated, up_g, gate_a, s, glu


@triton.jit
def _softcapped_glu_terms(
    gate,
    up,
    gate_softcap,
    up_softcap,
    inv_gate_softcap,
    inv_up_softcap,
    USE_INV_MUL: tl.constexpr,
    USE_FAST_TANH: tl.constexpr,
):
    """The tanh of each softcap and the gate's sigmoid, which the derivative reuses."""
    g_arg = gate * inv_gate_softcap if USE_INV_MUL else gate / gate_softcap
    u_arg = up * inv_up_softcap if USE_INV_MUL else up / up_softcap
    tanh_gate = ptx_tanh_approx(g_arg) if USE_FAST_TANH else tanh(g_arg)
    tanh_up = ptx_tanh_approx(u_arg) if USE_FAST_TANH else tanh(u_arg)
    return tanh_gate, tanh_up, tl.sigmoid(gate)


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile
# its own binary, an unseen one between an EP dispatch and its combine.
@triton.jit(do_not_specialize=["n_rows"])
def _glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    inv_alpha,
    inv_limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    USE_INV_MUL: tl.constexpr,
    USE_FAST_TANH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        if ACTIVATION == 0:
            out = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 1:
            activated, _ = _gelu_tanh_terms(gate)
            out = activated * up
        elif ACTIVATION == 2:
            activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            out = activated * up_g
        else:
            tanh_gate, tanh_up, s = _softcapped_glu_terms(
                gate, up, alpha, limit, inv_alpha, inv_limit, USE_INV_MUL, USE_FAST_TANH
            )
            out = tanh_gate * alpha * s * (tanh_up * limit)
        tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    alpha,
    limit,
    inv_alpha,
    inv_limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    USE_INV_MUL: tl.constexpr,
    USE_FAST_TANH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout * activated
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout * up * activation_grad
            dup = dout * activated
        elif ACTIVATION == 2:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            dglu = s + gate_a * alpha * s * (1.0 - s)
            # As in torch, the bound itself is inside the clamp's pass-through interval.
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
            dgate = dout * up_g * dglu * gate_in
            dup = dout * activated * up_in
        else:
            tanh_gate, tanh_up, s = _softcapped_glu_terms(
                gate, up, alpha, limit, inv_alpha, inv_limit, USE_INV_MUL, USE_FAST_TANH
            )
            capped_gate, capped_up = tanh_gate * alpha, tanh_up * limit
            # d(cap * tanh(x / cap)) / dx = 1 - tanh², saturating to 0 as torch's tanh backward does.
            dgate = dout * capped_up * ((1.0 - tanh_gate * tanh_gate) * s + capped_gate * s * (1.0 - s))
            dup = dout * capped_gate * s * (1.0 - tanh_up * tanh_up)
        tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
        tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _softcap_dispatch_args(combine: GluCombine, dev_idx: int) -> tuple[float, float, bool, bool]:
    if combine.activation != _SOFTCAPPED_SILU:
        return 0.0, 0.0, False, False
    use_inv = softcap_inv_mul_enabled()
    use_fast = _use_fast_tanh(dev_idx, softcap_fast_tanh_enabled())
    return (
        (1.0 / combine.alpha if combine.alpha else 0.0),
        (1.0 / combine.limit if combine.limit else 0.0),
        use_inv,
        use_fast,
    )


def _glu_forward(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    if n_rows == 0:
        return out
    grid, tile = _glu_launch(n_rows, width)
    block_m, rows = tile["BLOCK_M"], tile["ROWS"]
    sg, su = gate.stride(0), up.stride(0)
    dev_idx = gate.device.index if gate.device.index is not None else torch.cuda.current_device()
    inv_alpha, inv_limit, use_inv, use_fast = _softcap_dispatch_args(combine, dev_idx)
    launch_triton_fast(
        _glu_fwd_kernel,
        grid,
        (
            gate.dtype,
            width,
            (sg & 15) == 0,
            (su & 15) == 0,
            combine.activation,
            combine.clamp_activated,
            combine.up_plus_one,
            use_inv,
            use_fast,
            block_m,
            rows,
        ),
        (
            gate,
            up,
            out,
            n_rows,
            width,
            sg,
            su,
            combine.alpha,
            combine.limit,
            inv_alpha,
            inv_limit,
            combine.activation,
            combine.clamp_activated,
            combine.up_plus_one,
            use_inv,
            use_fast,
            block_m,
            rows,
        ),
        device_index=dev_idx,
    )
    return out


def _glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
) -> None:
    n_rows, width = gate.shape
    if n_rows == 0:
        return
    grid, tile = _glu_launch(n_rows, width)
    block_m, rows = tile["BLOCK_M"], tile["ROWS"]
    sg, su, sdg, sdu = gate.stride(0), up.stride(0), dgate.stride(0), dup.stride(0)
    dout = grad_out.contiguous().view(n_rows, width)
    dev_idx = gate.device.index if gate.device.index is not None else torch.cuda.current_device()
    inv_alpha, inv_limit, use_inv, use_fast = _softcap_dispatch_args(combine, dev_idx)
    launch_triton_fast(
        _glu_bwd_kernel,
        grid,
        (
            gate.dtype,
            width,
            (sg & 15) == 0,
            (su & 15) == 0,
            (sdg & 15) == 0,
            (sdu & 15) == 0,
            combine.activation,
            combine.clamp_activated,
            combine.up_plus_one,
            use_inv,
            use_fast,
            block_m,
            rows,
        ),
        (
            gate,
            up,
            dout,
            dgate,
            dup,
            n_rows,
            width,
            sg,
            su,
            sdg,
            sdu,
            combine.alpha,
            combine.limit,
            inv_alpha,
            inv_limit,
            combine.activation,
            combine.clamp_activated,
            combine.up_plus_one,
            use_inv,
            use_fast,
            block_m,
            rows,
        ),
        device_index=dev_idx,
    )


class _FusedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d)
        ctx.combine, ctx.shape = combine, shape
        return _glu_forward(gate2d, up2d, combine).view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        dgate, dup = (
            torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format),
        )
        _glu_backward(gate, up, grad_out, dgate, dup, ctx.combine)
        return dgate.view(ctx.shape), dup.view(ctx.shape), None


class _FusedPackedGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` ``[gate | up]`` output, read in place with the gradient written as one buffer, so no
    ``.contiguous()`` copies of the halves and no ``cat`` behind ``chunk``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out = _glu_forward(rows2d[:, :width], rows2d[:, width:], combine)
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows2d,) = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:], ctx.combine)
        return grad.view(ctx.shape), None


def fused_glu_enabled() -> bool:
    return _FUSED_GLU_ENABLED


@dataclass(frozen=True)
class GluCombine:
    """``alpha`` and ``limit`` are runtime kernel arguments and the rest ``tl.constexpr``, so every layer with one
    combine shares one compilation. The softcapped combine carries the gate's softcap in ``alpha`` and the up half's in
    ``limit``."""

    activation: int
    alpha: float = 1.0
    limit: float = 0.0
    clamp_activated: bool = False
    up_plus_one: bool = False

    @classmethod
    def silu(cls) -> GluCombine:
        return cls(_SILU)

    @classmethod
    def gelu_tanh(cls) -> GluCombine:
        return cls(_GELU_TANH)

    @classmethod
    def clamped_silu(cls, limit: float, *, clamp_activated: bool = False) -> GluCombine:
        """The gate clamped before SiLU (DeepSeek-V4, GLM-5 Next) or, with ``clamp_activated``, after (Step-3.7)."""
        return cls(_CLAMPED_SILU, limit=float(limit), clamp_activated=clamp_activated)

    @classmethod
    def gptoss(cls, alpha: float, limit: float) -> GluCombine:
        return cls(_CLAMPED_SILU, alpha=float(alpha), limit=float(limit), up_plus_one=True)

    @classmethod
    def softcapped_silu(cls, gate_softcap: float, up_softcap: float) -> GluCombine:
        """Inkling 2's ``softcap(gate) * sigmoid(gate) * softcap(up)``: the sigmoid reads the raw gate."""
        return cls(_SOFTCAPPED_SILU, alpha=float(gate_softcap), limit=float(up_softcap))

    @property
    def name(self) -> str:
        if self.activation == _SOFTCAPPED_SILU:
            return "softcapped_silu"
        if self.activation != _CLAMPED_SILU:
            return "silu" if self.activation == _SILU else "gelu_tanh"
        if self.up_plus_one:
            return "gptoss"
        return "silu_then_clamp" if self.clamp_activated else "clamped_silu"

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda and fused_glu_enabled():
            return _FusedGLU.apply(gate, up, self)
        return self._eager(gate, up)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if gate_up.is_cuda and fused_glu_enabled():
            return _FusedPackedGLU.apply(gate_up, self)
        return self._eager(*gate_up.chunk(2, dim=-1))

    def _eager(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.activation == _SILU:
            return silu_mul_eager(gate, up)
        if self.activation == _GELU_TANH:
            return gelu_tanh_mul_eager(gate, up)
        if self.activation == _SOFTCAPPED_SILU:
            return softcapped_silu_mul_eager(gate, up, self.alpha, self.limit)
        if self.up_plus_one:
            return gptoss_glu_eager(gate, up, self.alpha, self.limit)
        if self.clamp_activated:
            return silu_then_clamp_mul_eager(gate, up, self.limit)
        return clamped_silu_mul_eager(gate, up, self.limit)


def verify_glu_combine(act_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], combine: GluCombine) -> None:
    """Raise unless ``combine`` computes the two-argument combine ``act_fn(gate, up)`` bit for bit over the probe grid,
    every pair of probe values, in fp32."""
    probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
    gate, up = probe.repeat_interleave(probe.numel()), probe.repeat(probe.numel())
    with torch.no_grad():
        expected, got = act_fn(gate, up), combine._eager(gate, up)
    if not torch.equal(got, expected):
        mismatched = int((got != expected).sum())
        raise ValueError(
            f"The {combine.name} GLU combine differs from {type(act_fn).__name__} on {mismatched} of {gate.numel()} "
            f"probe pairs: the expert activation is not the function the fused kernel computes. Fix the combine the "
            f"layer latches; HALO_FUSED_GLU=0 does not change it."
        )


def resolve_fused_glu_mul(act_fn: object) -> GluCombine | None:
    """The fused combine computing ``act_fn(gate) * up``, or None for the eager ``act_fn`` combine."""
    if is_silu_activation(act_fn):
        return GluCombine.silu()
    if is_gelu_tanh_activation(act_fn):
        return GluCombine.gelu_tanh()
    return None


def resolve_clamped_glu_mul(
    act_fn: object, limit: float, *, clamp_activated: bool
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused for a SiLU gate; any other activation runs the same clamps eagerly."""
    if is_silu_activation(act_fn):
        return GluCombine.clamped_silu(limit, clamp_activated=clamp_activated)

    def clamped_glu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        activated = act_fn(gate).clamp(max=limit) if clamp_activated else act_fn(gate.clamp(max=limit))
        return activated * up.clamp(min=-limit, max=limit)

    return clamped_glu_mul_eager
