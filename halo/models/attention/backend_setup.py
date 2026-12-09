"""Process-wide attention backend fixes (flash varlen seqlens and unpad memo, FA4's varlen softcap refusal,
wide-head SDPA, Hopper's cuDNN SDPA backward, flex compile) and the FA4 warm-up."""

from __future__ import annotations

import functools
import inspect
import logging
import os

import torch
from transformers import PreTrainedModel, masking_utils
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.integrations import sdpa_attention as _sdpa_mod
from transformers.integrations.flex_attention import WrappedFlexAttention, flex_attention

from halo.env import env_flag, env_pinned
from halo.hardware import is_datacenter_blackwell_gpu, is_hopper_gpu
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env
from halo.log import report_backend
from halo.models.attention.fa4_entry_points import install_fa4_entry_point_wrapper
from halo.models.attention.fa4_fast_dispatch import install_fa4_fast_dispatch
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import attention_calls, non_causal_attention_calls
from halo.models.attention.selection import (
    FLASH_MAX_HEAD_DIM,
    effective_attn_implementation,
    flash_attention_deterministic,
    flash_kernel,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Warm-up row lengths: the floor keeps a kernel on a realistic tile count, the margin pushes the row past a
# sliding window so the windowed variant is the one that compiles, and a row of one FA4 query tile keys its single-block
# backward, which a batch whose longest row is that short dispatches.
WARMUP_MIN_SEQ_LEN = 512
_WARMUP_WINDOW_MARGIN = 8
_FA4_QUERY_TILE_ROWS = 128

# FA4's switch for its SM100 backward's query-head packing, read at each backward: "0" or "1" pins it, unset or "auto"
# leaves it to a heuristic over the call's batch, heads, lengths and SM count.
FA4_BWD_PACK_GQA_ENV = "FLASH_ATTENTION_BWD_PACK_GQA"
FA4_SM100_SLIDING_OPT_ENV = "HALO_SM100_FA4_SLIDING_OPT"
_FA4_CLC_ENV = "FA_CLC"

_FA4_VARLEN_SOFTCAP_ATTR = "_halo_fa4_varlen_softcap_refusal"
# On the padding mask, as ``(version, set)``.
_UNPAD_MEMO_ATTR = "_halo_unpad_data"
# On ``position_ids``, as ``(version, batch_size, bool)``.
_PACKED_MEMO_ATTR = "_halo_is_packed_memo"
_orig_is_packed_sequence = None
CUDNN_SDPA_HOPPER_ISSUE = "pytorch/pytorch#196678"
# The cuDNN whose SM90 SDPA backward is fixed, as ``torch.backends.cudnn.version()`` spells 9.26.0.
CUDNN_SDPA_HOPPER_FIXED_VERSION = 92600


def patch_transformers_flash_varlen_int_seqlen() -> None:
    """Pass varlen ``max_seqlen_{q,k}`` as python ints. FA4 compiles its head_dim-256 varlen kernels one way for a
    host-int bound and another for a tensor one; the warm-up warms the int variant, at one ``.item()`` per call."""
    install_fa4_fast_dispatch()
    fn = flash_utils._process_flash_attention_kwargs
    if getattr(fn, "_halo_int_seqlen", False):
        return

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        flash_kwargs = fn(*args, **kwargs)
        mq = flash_kwargs.get("max_seqlen_q")
        mk = flash_kwargs.get("max_seqlen_k")
        if torch.is_tensor(mq):
            flash_kwargs["max_seqlen_q"] = int(mq)
            # transformers aliases max_seqlen_k to the same tensor to save a sync; keep the alias.
            if mk is mq:
                flash_kwargs["max_seqlen_k"] = flash_kwargs["max_seqlen_q"]
                return flash_kwargs
        if torch.is_tensor(mk):
            flash_kwargs["max_seqlen_k"] = int(mk)
        return flash_kwargs

    wrapped._halo_int_seqlen = True
    flash_utils._process_flash_attention_kwargs = wrapped


def patch_transformers_flash_unpad_memo() -> None:
    """Derive a padding mask's unpad set once per mask instead of once per layer, each derivation being a ``nonzero``
    and a host read. Kept on the mask tensor, keyed on its version counter; a single-entry ``TensorMemo`` would derive
    again in every layer of a model that alternates sliding and full layers."""
    fn = flash_utils._get_unpad_data
    if getattr(fn, "_halo_unpad_memo", False):
        return
    if "_get_unpad_data" not in flash_utils._upad_input.__code__.co_names:
        raise RuntimeError(
            "transformers' _upad_input no longer derives its unpad set through the module-level _get_unpad_data, "
            "so patch_transformers_flash_unpad_memo cannot reach it; move the memo to the function _upad_input calls."
        )

    @torch.compiler.disable
    @functools.wraps(fn)
    def memoized(attention_mask):
        if attention_mask.is_inference():
            return fn(attention_mask)
        memo = getattr(attention_mask, _UNPAD_MEMO_ATTR, None)
        if memo is None or memo[0] != attention_mask._version:
            memo = (attention_mask._version, fn(attention_mask))
            setattr(attention_mask, _UNPAD_MEMO_ATTR, memo)
        return memo[1]

    memoized._halo_unpad_memo = True
    flash_utils._get_unpad_data = memoized


def _is_position_ids_packed(position_ids: torch.Tensor | None, batch_size: int, orig) -> bool:
    if position_ids is None or batch_size != 1 or position_ids.shape[-1] == 1:
        return False
    if position_ids.is_inference():
        return bool(orig(position_ids, batch_size))
    key = (position_ids._version, batch_size)
    memo = getattr(position_ids, _PACKED_MEMO_ATTR, None)
    if memo is None or memo[0] != key:
        memo = (key, bool(orig(position_ids, batch_size)))
        setattr(position_ids, _PACKED_MEMO_ATTR, memo)
    return memo[1]


def is_position_ids_packed(position_ids: torch.Tensor | None, batch_size: int) -> bool:
    """Memoized packed-sequence check on ``position_ids`` (one host sync per tensor version, not per layer)."""
    orig = _orig_is_packed_sequence if _orig_is_packed_sequence is not None else flash_utils._is_packed_sequence
    return _is_position_ids_packed(position_ids, batch_size, orig)


def patch_transformers_flash_packed_memo() -> None:
    """Memoize ``_is_packed_sequence`` on ``position_ids`` so FlashAttention syncs once per forward, not per layer."""
    global _orig_is_packed_sequence
    fn = flash_utils._is_packed_sequence
    if getattr(fn, "_halo_packed_memo", False):
        return
    _orig_is_packed_sequence = fn

    @torch.compiler.disable
    @functools.wraps(fn)
    def memoized(position_ids, batch_size):
        return _is_position_ids_packed(position_ids, batch_size, fn)

    memoized._halo_packed_memo = True
    flash_utils._is_packed_sequence = memoized


def _with_varlen_softcap_refusal(fn, varlen: bool):
    """The dense entry point, which trains a softcap, is returned as is."""
    if not varlen:
        return fn

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        if kwargs.get("softcap"):
            raise RuntimeError(
                "A softcapped attention call reached FlashAttention-4's varlen kernels, which are not validated with "
                "attention logit softcapping. A packed, padding-free or padded batch, training or evaluation, reaches "
                "them. Leave attn_implementation unset or set flash_attention_2; FA4 trains a softcapped model only "
                "on one unpadded row per batch."
            )
        return fn(*args, **kwargs)

    return wrapped


def install_fa4_varlen_softcap_refusal() -> bool:
    return install_fa4_entry_point_wrapper(
        _FA4_VARLEN_SOFTCAP_ATTR, _with_varlen_softcap_refusal, "the softcap refusal on the varlen kernel"
    )


def sm100_fa4_sliding_opt_enabled() -> bool:
    return is_datacenter_blackwell_gpu() and env_flag(FA4_SM100_SLIDING_OPT_ENV, True)


def install_fa4_sm100_sliding_optimizations() -> bool:
    """Enable SM100/SM103 FA4 sliding-window backward GQA packing and forward CLC scheduling.

    Targets ``flash-attn-4==4.0.0b37``:
    - ``_bwd_pack_gqa_heuristic`` divides its packing gain by full ``seqlen_q`` even for ``local=True`` sliding
      windows, disabling backward packing on 4k/16k batch-1 sliding layers while full-causal calls already pick the
      right mode; returning ``True`` for ``local=True`` recovers sliding backward packing without regressing full
      causal.
    - ``utils._get_use_clc_scheduler_default`` defaults to ``False`` in ``4.0.0b37`` (enabled upstream in FA#3062)
      and FA4 already guards ``use_clc_scheduler`` away from varlen MHA, dense non-causal, and hd256 2CTA.

    Both hooks are attribute/signature checked, idempotent, gated on datacenter Blackwell (SM100/SM103/SM110), and
    respect ``HALO_SM100_FA4_SLIDING_OPT=0`` and explicit ``FA_CLC``/``FLASH_ATTENTION_BWD_PACK_GQA`` overrides."""
    if not sm100_fa4_sliding_opt_enabled():
        return False
    ensure_fa4_kernel_cache_env()
    try:
        import flash_attn.cute.interface as cute_interface  # noqa: PLC0415
        import flash_attn.cute.utils as cute_utils  # noqa: PLC0415
    except ImportError:
        return False

    patched_heuristic = False
    orig_heuristic = getattr(cute_interface, "_bwd_pack_gqa_heuristic", None)
    if callable(orig_heuristic):
        if getattr(orig_heuristic, "_halo_local_bwd_pack_gqa", False):
            patched_heuristic = True
        else:
            params = list(inspect.signature(orig_heuristic).parameters)
            if "local" in params:
                local_idx = params.index("local")
                causal_idx = params.index("causal") if "causal" in params else None
                nh_idx = params.index("num_head") if "num_head" in params else None
                nkv_idx = params.index("num_head_kv") if "num_head_kv" in params else None

                def _arg(name: str, idx: int | None, args: tuple, kwargs: dict, default):
                    if name in kwargs:
                        return kwargs[name]
                    if idx is not None and len(args) > idx:
                        return args[idx]
                    return default

                def _window_aware_bwd_pack_gqa_heuristic(*args, **kwargs) -> bool:
                    if sm100_fa4_sliding_opt_enabled():
                        if _arg("local", local_idx, args, kwargs, False):
                            return True
                        # High-ratio full-causal GQA (>=8:1, e.g. GPT-OSS 64/8) serializes the causal tail
                        # when packed (+0.50 ms/layer on 4096x12 B300); keep full-causal high-ratio GQA unpacked.
                        is_causal = _arg("causal", causal_idx, args, kwargs, False)
                        num_head = _arg("num_head", nh_idx, args, kwargs, 0)
                        num_head_kv = _arg("num_head_kv", nkv_idx, args, kwargs, 0)
                        if is_causal and num_head_kv > 0 and (num_head // num_head_kv) >= 8:
                            return False
                    return orig_heuristic(*args, **kwargs)

                _window_aware_bwd_pack_gqa_heuristic._halo_local_bwd_pack_gqa = True
                cute_interface._bwd_pack_gqa_heuristic = _window_aware_bwd_pack_gqa_heuristic
                patched_heuristic = True

    patched_clc = False
    orig_clc_getter = getattr(cute_utils, "_get_use_clc_scheduler_default", None)
    if callable(orig_clc_getter):
        if getattr(orig_clc_getter, "_halo_sm100_clc", False):
            patched_clc = True
        else:

            def _clc_scheduler_default() -> bool:
                raw = os.environ.get(_FA4_CLC_ENV)
                if raw is not None and raw != "":
                    return raw == "1"
                if sm100_fa4_sliding_opt_enabled():
                    return True
                return bool(orig_clc_getter())

            _clc_scheduler_default._halo_sm100_clc = True
            cute_utils._get_use_clc_scheduler_default = _clc_scheduler_default
            patched_clc = True

    if patched_heuristic or patched_clc:
        report_backend(
            "attention.fa4_sm100",
            "sliding_opt",
            local_bwd_pack=patched_heuristic,
            clc=patched_clc,
        )
    return patched_heuristic or patched_clc


def patch_sdpa_for_wide_heads() -> None:
    """FA2 and cuDNN SDPA reject a head past :data:`FLASH_MAX_HEAD_DIM` and the math kernel OOMs on the full score
    matrix. GQA takes the manual KV repeat, the measured path, as native ``enable_gqa`` under mem-efficient-only is
    unverified on the narrower sliding heads. Process-wide and idempotent."""
    if is_global_main_process():
        logger.warning(
            "Wide-head SDPA patch: forcing mem-efficient SDPA and use_gqa_in_sdpa=False PROCESS-GLOBALLY — "
            "every other sdpa model in this process (e.g. a frozen teacher beside a narrower-headed policy) "
            "takes the manual-KV-repeat path too (numerics identical; perf/memory only)."
        )
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)

    if not getattr(_sdpa_mod.use_gqa_in_sdpa, "_wide_head_patched", False):

        def _no_gqa_in_sdpa(attention_mask, key, value):
            return False

        _no_gqa_in_sdpa._wide_head_patched = True
        _sdpa_mod.use_gqa_in_sdpa = _no_gqa_in_sdpa
    if is_global_main_process():
        logger.info(
            f"Forced mem-efficient SDPA + manual KV repeat for heads wider than {FLASH_MAX_HEAD_DIM} "
            "(unlocks seq>20k by avoiding the math kernel's score matrix)"
        )


def _cudnn_version_label(version: int) -> str:
    return f"{version // 10000}.{version % 10000 // 100}.{version % 100}"


def ensure_cudnn_sdpa_off_on_affected_hopper() -> bool:
    """Turn off cuDNN SDPA alone (flash and mem-efficient stay on) on Hopper under a cuDNN before 9.26, whose SM90
    backward returns NaN in dQ for a call with an explicit mask at a key length 64 mod 128 once a query row's logsumexp
    is below -ln(FLT_MAX) (:data:`CUDNN_SDPA_HOPPER_ISSUE`). PyTorch's guard (pytorch/pytorch#196861) refuses cuDNN per
    such call; this one flag takes it off every SDPA call, under any attention label, on the same device and cuDNN
    bound. Blackwell keeps cuDNN. Idempotent; returns whether this call turned it off, which global rank 0 logs."""
    if not is_hopper_gpu():
        return False
    version = torch.backends.cudnn.version()
    if version is None or version >= CUDNN_SDPA_HOPPER_FIXED_VERSION or not torch.backends.cuda.cudnn_sdp_enabled():
        return False
    torch.backends.cuda.enable_cudnn_sdp(False)
    if is_global_main_process():
        logger.warning(
            f"cuDNN SDPA is off on this SM 9.0 GPU: cuDNN {_cudnn_version_label(version)} returns NaN in the query "
            f"gradient of a masked call at a key length 64 mod 128 ({CUDNN_SDPA_HOPPER_ISSUE}), which a padded batch "
            f"hits as a skipped optimizer step. Masked SDPA calls run the mem-efficient kernel instead. cuDNN "
            f"{_cudnn_version_label(CUDNN_SDPA_HOPPER_FIXED_VERSION)} lifts this."
        )
    return True


def patch_transformers_packed_sequence_probe() -> None:
    """Skip the packed-sequence probe for a ``flash_attention_mask`` model, as it reads a device flag back at the start
    of each forward and the flash path finds the documents in ``position_ids`` itself. Other backends keep it."""
    fn = masking_utils._preprocess_mask_arguments
    if getattr(fn, "_halo_packed_probe_skip", False):
        return

    @functools.wraps(fn)
    def preprocess(config, inputs_embeds, attention_mask, cache, position_ids, layer_idx, encoder_hidden_states=None):
        interfaces = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS
        impl = config._attn_implementation
        # An implementation outside the global table exits before the probe, and indexing it would raise.
        if impl in interfaces._global_mapping and interfaces[impl] is masking_utils.flash_attention_mask:
            position_ids = None
        return fn(config, inputs_embeds, attention_mask, cache, position_ids, layer_idx, encoder_hidden_states)

    expected, found = inspect.signature(preprocess).parameters, inspect.signature(fn).parameters
    if list(found) != list(expected) or found["encoder_hidden_states"].default is not None:
        raise RuntimeError(
            f"transformers' _preprocess_mask_arguments takes ({', '.join(found)}), not the "
            f"({', '.join(expected)}) patch_transformers_packed_sequence_probe forwards; update its replacement."
        )
    preprocess._halo_packed_probe_skip = True
    masking_utils._preprocess_mask_arguments = preprocess


def patch_flex_attention_compile(reason: str):
    """Call before the first flex forward. The compiled wrapper's seq-length recompiles deadlock EP's all-to-all, and
    its backward NaNs under FSDP2 with GptOss sinks."""
    WrappedFlexAttention._is_flex_compiled = False
    WrappedFlexAttention._compiled_flex_attention = None

    @torch.compiler.disable(recursive=False)
    def _safe_init(self, training):
        if not self._is_flex_compiled or training != self.training:
            self.training = training
            self._compiled_flex_attention = flex_attention
            self._is_flex_compiled = True

    WrappedFlexAttention.__init__ = _safe_init
    if is_global_main_process():
        logger.info(f"Patched FlexAttention: disabled torch.compile wrapper ({reason})")


def _fa4_bwd_pack_gqa_choices() -> tuple[str, ...]:
    """Both of FA4's backward packing choices, unless the run pins one."""
    pinned = os.environ.get(FA4_BWD_PACK_GQA_ENV)
    return (pinned,) if pinned in ("0", "1") else ("0", "1")


def warm_fa4_kernels(model: PreTrainedModel, *, dtype: torch.dtype, device: torch.device | None = None) -> None:
    """Rank-local and best-effort. A first-use JIT compile on one rank lets its peers race into the next collective, so
    the caller fences every rank around it and nothing here may gate a collective. A softcapped layer warms its dense
    call only, as a softcap stays off FA4's varlen kernels."""
    try:
        config = getattr(model, "config", None)
        if config is None:
            return
        if effective_attn_implementation(config) != "flash_attention_4":
            return
        install_fa4_sm100_sliding_optimizations()

        # With and without the window, as a row no longer than it dispatches the windowless kernel. transformers' flash
        # path pads the value up to the query/key width, so the value width keys no kernel of its own.
        windows: dict[tuple[int, int, int, float | None], set[int | None]] = {}
        for call in attention_calls(model):
            windows.setdefault((call.heads, call.kv_heads, call.head_dim, call.softcap), {None}).add(call.window)
        if not windows:
            raise ValueError(f"{type(model).__name__} holds no attention module to read the kernel geometry from")
        if device is None:
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        longest_window = max((w for ws in windows.values() for w in ws if w), default=0)
        seq_len = max(WARMUP_MIN_SEQ_LEN, longest_window + _WARMUP_WINDOW_MARGIN)
        sinks = uses_gpt_oss_sinks(config)
        deterministic = flash_attention_deterministic()
        pack_choices = _fa4_bwd_pack_gqa_choices()

        def _warm(flash_fn, q_shape, kv_shape, *, causal=True, **kw) -> None:
            q, k, v = (torch.randn(*shape, device=device, dtype=dtype) for shape in (q_shape, kv_shape, kv_shape))
            call = functools.partial(
                flash_fn, softmax_scale=q_shape[-1] ** -0.5, causal=causal, deterministic=deterministic, **kw
            )
            # Inputs needing no gradient (no_grad, frozen layers, a reentrant checkpoint's first pass) key a forward
            # that writes no log-sum-exp.
            with torch.no_grad():
                call(q, k, v)
            q, k, v = (t.requires_grad_() for t in (q, k, v))
            for choice in pack_choices:
                with env_pinned(FA4_BWD_PACK_GQA_ENV, choice):
                    out = call(q, k, v)
                    (out[0] if isinstance(out, tuple) else out).sum().backward()

        dense_fn, varlen_fn = flash_kernel("flash_attention_4", varlen=False), flash_kernel("flash_attention_4")

        def _warm_rows(heads, kv_heads, head_dim, *, varlen=True, **kw) -> int:
            """A dense row and two varlen documents (a real ``cu_seqlens``) at each warm-up length; returns how many."""
            calls = 0
            for length in (seq_len, _FA4_QUERY_TILE_ROWS):
                _warm(dense_fn, (1, length, heads, head_dim), (1, length, kv_heads, head_dim), **kw)
                calls += 1
                if varlen:
                    cu_seqlens = torch.arange(0, 3 * length, length, device=device, dtype=torch.int32)
                    bounds = {"cu_seqlens_q": cu_seqlens, "cu_seqlens_k": cu_seqlens}
                    bounds |= {"max_seqlen_q": length, "max_seqlen_k": length}
                    _warm(varlen_fn, (2 * length, heads, head_dim), (2 * length, kv_heads, head_dim), **bounds, **kw)
                    calls += 1
            return calls

        # Geometry x sink x full/sliding x length x dense/varlen; a missed variant compiles mid-run. A sinks model calls
        # FA4 with its frozen sink, sink-less under a trained sink's rescale (whose backward takes the LSE's gradient),
        # and sink-less under Ulysses: no sink, a frozen one and a trained one.
        sink_grads = (None, False, True) if sinks else (None,)
        variants = 0
        for (heads, kv_heads, head_dim, softcap), layer_windows in sorted(windows.items(), key=str):
            for sink_grad in sink_grads:
                layer_kwargs = {"softcap": softcap} if softcap else {}
                if sink_grad is not None:
                    layer_kwargs["learnable_sink"] = torch.randn(
                        heads, device=device, dtype=dtype, requires_grad=sink_grad
                    )
                for window in sorted(layer_windows, key=lambda w: w or 0):
                    kwargs = {**layer_kwargs, **({"window_size": (window - 1, window - 1)} if window else {})}
                    variants += _warm_rows(heads, kv_heads, head_dim, varlen=not softcap, **kwargs)
        # One image reaches the dense call and several the varlen one, each image alone.
        for heads, head_dim in sorted(non_causal_attention_calls(model, "flash_attention_4")):
            variants += _warm_rows(heads, heads, head_dim, causal=False)
        torch.cuda.synchronize()
        if is_global_main_process():
            logger.info(
                f"FA4 kernel warmup done ((heads, kv_heads, head_dim, softcap)={sorted(windows, key=str)}, dtype={dtype}, "
                f"sliding_window={longest_window or None}, sinks={sinks}, deterministic={deterministic}, "
                f"bwd_pack_gqa={pack_choices}, variants={variants})"
            )
    except Exception as e:
        # On every rank, as the skip is rank-local and a rank without the warm-up desyncs later.
        logger.warning(f"FA4 kernel warmup skipped (non-fatal): {type(e).__name__}: {e}")
