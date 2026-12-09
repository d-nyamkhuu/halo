#!/usr/bin/env python
"""2-GPU EP2 + FSDP2 correctness and lifecycle tests for scoped per-layer CUDA graphs (GPT-OSS).

Covers 5-step loss/grad parity at 1024x1 and 4096x1, 2-microbatch grad accumulation with
``zero_grad(set_to_none=False)``, 8192x1 gate-off (0 captures, 0 GiB pool), 0 recaptures,
rank-identical capture counts, 0 captures in steps >= 6, GC transition, and <= +1 GiB memory delta.

    torchrun --nproc_per_node=2 tests/gpu/models/test_scoped_cudagraph_ep2.py
"""

from __future__ import annotations

import copy
import gc
import os
from contextlib import contextmanager

import torch
import torch.distributed as dist
from transformers import GptOssConfig, GptOssForCausalLM
from transformers.utils.output_capturing import _CAN_RECORD_REGISTRY

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.fsdp import apply_fsdp2_for_dp
from halo.log import configure_training_logging, reset_backend_reports
from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.attention.gpt_oss_sinks import SinksPolicy, apply_sinks_policy
from halo.models.attention.selection import preferred_flash_impl, select_supported_attn_implementation
from halo.models.gradient_checkpointing import install_recompute_scopes
from halo.models.kernel_warmups import warm_registered_kernels
from halo.models.scoped_cudagraph import _GROUP_ATTR, ScopedGraphGroup, device_supports_scoped_cuda_graphs
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DTYPE = torch.bfloat16


def _graph_group(model: torch.nn.Module) -> ScopedGraphGroup | None:
    g = getattr(model, _GROUP_ATTR, None)
    return g if isinstance(g, ScopedGraphGroup) else None


def _group_stats(model: torch.nn.Module) -> dict[str, int]:
    g = _graph_group(model)
    if g is None:
        return {"capture_count": 0, "regions": 0, "disabled": 0}
    return {"capture_count": g.capture_count, "regions": len(g.regions), "disabled": int(g.disabled)}


def _reset_group(model: torch.nn.Module) -> None:
    g = _graph_group(model)
    if g is not None:
        g.reset()
        g.eager_calls.clear()
        g.disabled = False
        g.disable_reason = None
        g.capture_count = 0


@contextmanager
def _env_graphs(enabled: bool):
    prev = os.environ.get("HALO_SCOPED_CUDA_GRAPHS")
    os.environ["HALO_SCOPED_CUDA_GRAPHS"] = "1" if enabled else "0"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("HALO_SCOPED_CUDA_GRAPHS", None)
        else:
            os.environ["HALO_SCOPED_CUDA_GRAPHS"] = prev


def _unregister_output_capturing(model: torch.nn.Module) -> None:
    for sub in model.modules():
        _CAN_RECORD_REGISTRY.pop(sub, None)


def _register_output_capturing(model: torch.nn.Module) -> None:
    for sub in model.modules():
        if str(sub.__class__) not in _CAN_RECORD_REGISTRY:
            rec = getattr(sub, "_can_record_outputs", None)
            if rec:
                _CAN_RECORD_REGISTRY[sub] = rec


def _build_gpt_oss_ep2_pair(ctx, *, num_layers: int = 4, real_width: bool = True, count: int = 2):
    cfg = GptOssConfig(
        vocab_size=4096,
        hidden_size=2880 if real_width else 256,
        intermediate_size=2880 if real_width else 256,
        num_hidden_layers=num_layers,
        num_local_experts=16 if real_width else 8,
        num_experts_per_tok=4 if real_width else 2,
        num_attention_heads=64 if real_width else 4,
        num_key_value_heads=8 if real_width else 2,
        head_dim=64,
        sliding_window=128 if real_width else 64,
        output_router_logits=True,
        router_aux_loss_coef=0.001,
        tie_word_embeddings=False,
        use_cache=False,
        layer_types=(["sliding_attention", "full_attention"] * num_layers)[:num_layers],
    )
    attn_impl = select_supported_attn_implementation(
        cfg, preferred_flash_impl(), sinks_policy=SinksPolicy.NEUTRALIZED, dtype=DTYPE
    )
    resolved = apply_family_patches(cfg, attn_impl)
    cfg._attn_implementation = resolved or attn_impl
    apply_liger_kernel(cfg, None, needs_ep_layers=True)

    torch.manual_seed(42)
    base_cpu = GptOssForCausalLM(cfg).to(dtype=DTYPE)
    spec = next((s for s in LIGER_FAMILY_SPECS if "gpt_oss" in s.model_types), None)
    if spec is not None:
        apply_fused_modules_to_model(base_cpu, spec, {"rms_norm": True})

    def _materialize(src=base_cpu):
        m = copy.deepcopy(src).to(device=ctx.device)
        apply_sinks_policy(m, cfg, policy=SinksPolicy.NEUTRALIZED, attn_implementation=cfg._attn_implementation)
        ep = EPConfig(
            ep_size=ctx.world_size,
            stage_world_size=ctx.world_size,
            nvlink_domain_size=ctx.world_size,
            use_grouped_gemm=True,
            experts_fsdp_managed=False,
        )
        apply_ep_layers(m, ep)
        ignored = [p for _, layer in named_ep_layers(m) for p in layer.parameters()]
        apply_fsdp2_for_dp(m, ctx.world_size, compute_dtype=DTYPE, fp32_reduce=True, ignored_params=ignored)
        _register_output_capturing(m)
        warm_registered_kernels(m)
        m.train()
        return m

    if count == 1:
        return _materialize, cfg
    models = [_materialize() for _ in range(count)]
    del base_cpu
    return models[0], models[1], cfg


def _step_params(model: torch.nn.Module, lr: float = 1e-4) -> None:
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-lr)


def _local_grad_tensor(p: torch.Tensor) -> torch.Tensor:
    g = p.grad
    return g.to_local() if hasattr(g, "to_local") else g


def _is_expert_param(name: str) -> bool:
    return ".mlp." in name and ".mlp.router." not in name


def _compare_grads(m_g: torch.nn.Module, m_e: torch.nn.Module) -> tuple[float, float, float]:
    """Return ``(max_abs_graphed, rel_l2_graphed, rel_l2_all)`` separating graphed/FSDP2 params from eager experts."""
    max_abs = 0.0
    g_num = g_den = a_num = a_den = 0.0
    for (name, pg), (_, pe) in zip(m_g.named_parameters(), m_e.named_parameters(), strict=True):
        if pg.grad is None and pe.grad is None:
            continue
        assert pg.grad is not None and pe.grad is not None, f"grad presence mismatch on {name}"
        lg = _local_grad_tensor(pg).float()
        le = _local_grad_tensor(pe).float()
        diff = (lg - le).abs()
        sq = float((diff * diff).sum())
        en = float((le * le).sum())
        a_num += sq
        a_den += en
        if not _is_expert_param(name):
            max_abs = max(max_abs, float(diff.max()))
            g_num += sq
            g_den += en
    return max_abs, (g_num**0.5) / max(g_den**0.5, 1e-12), (a_num**0.5) / max(a_den**0.5, 1e-12)


def _make_batch(ctx, seq_len: int, vocab_size: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed * 100 + ctx.rank)
    ids = torch.randint(0, vocab_size, (1, seq_len), generator=gen).to(ctx.device)
    return ids, ids.clone()


def _assert_rank_uniform_stats(ctx, model: torch.nn.Module) -> dict[str, int]:
    st = _group_stats(model)
    gathered = [None] * ctx.world_size
    dist.all_gather_object(gathered, st)
    assert gathered[0] == gathered[1], f"rank graph stats diverged: {gathered}"
    return st


@gpu_test_main(exact_world_size=2, prefix="scoped_cudagraph_ep2")
def run(ctx) -> dict:
    checks: dict[str, str] = {}
    metrics: dict[str, float | int] = {}
    configure_training_logging()
    reset_backend_reports()

    if not device_supports_scoped_cuda_graphs(ctx.device):
        log(f"Skipping scoped CUDA graph capture assertions on unsupported arch {torch.cuda.get_device_capability()}")
        return {"checks": {"unsupported_arch_skip": "PASS"}, "metrics": {}}

    # Pin deterministic attention backward so eager vs graphed compares numerics without FA3 atomicAdd noise.
    os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"

    def parity_and_lifecycle_1024():
        m_g, m_e, cfg = _build_gpt_oss_ep2_pair(ctx, num_layers=4, real_width=True)
        max_loss_rel = 0.0
        max_grad_rel = 0.0
        cap_at_5 = None
        for step in range(7):
            ids, labels = _make_batch(ctx, 1024, cfg.vocab_size, seed=10 + step)
            with _env_graphs(True):
                out_g = m_g(input_ids=ids, labels=labels, output_router_logits=True)
                out_g.loss.backward()
            with _env_graphs(False):
                out_e = m_e(input_ids=ids, labels=labels, output_router_logits=True)
                out_e.loss.backward()

            lg, le = float(out_g.loss.item()), float(out_e.loss.item())
            loss_rel = abs(lg - le) / max(abs(le), 1e-12)
            grad_abs, grad_rel, all_rel = _compare_grads(m_g, m_e)
            max_loss_rel = max(max_loss_rel, loss_rel)
            max_grad_rel = max(max_grad_rel, grad_rel)
            st = _assert_rank_uniform_stats(ctx, m_g)
            if step == 4:
                cap_at_5 = st["capture_count"]
            if step < 5:
                assert loss_rel <= 1e-6, f"1024x1 step {step} loss rel diff {loss_rel:.3e} > 1e-6 ({lg} vs {le})"
                assert grad_rel <= 1e-6, (
                    f"1024x1 step {step} graphed grad rel diff {grad_rel:.3e} > 1e-6 (abs={grad_abs:.3e})"
                )
                assert all_rel <= 1e-4, f"1024x1 step {step} all-param grad rel diff {all_rel:.3e} > 1e-4"
            _step_params(m_g)
            _step_params(m_e)
            m_g.zero_grad(set_to_none=True)
            m_e.zero_grad(set_to_none=True)

        st_end = _assert_rank_uniform_stats(ctx, m_g)
        assert st_end["capture_count"] == 4, f"expected 4 captures, got {st_end}"
        assert st_end["capture_count"] == cap_at_5, f"capture occurred in steps >= 6: {cap_at_5} -> {st_end}"
        assert st_end["regions"] == 4, f"expected 4 active regions, got {st_end}"
        assert _group_stats(m_e)["capture_count"] == 0
        metrics["p1024_max_loss_rel"] = max_loss_rel
        metrics["p1024_max_grad_rel"] = max_grad_rel
        metrics["p1024_captures"] = st_end["capture_count"]
        log(
            f"  1024x1 7-step EP2 parity PASS: loss_rel={max_loss_rel:.3e}, grad_rel={max_grad_rel:.3e}, stats={st_end}"
        )
        _reset_group(m_g)
        _unregister_output_capturing(m_g)
        _unregister_output_capturing(m_e)
        del m_g, m_e
        gc.collect()
        torch.cuda.empty_cache()

    def parity_and_memory_4096():
        materialize, cfg = _build_gpt_oss_ep2_pair(ctx, num_layers=4, real_width=True, count=1)
        m_e = materialize()
        gc.collect()
        torch.cuda.empty_cache()
        base_alloc_e = torch.cuda.memory_allocated(ctx.device) / (2**30)
        base_res_e = torch.cuda.memory_reserved(ctx.device) / (2**30)
        e_losses = []
        for step in range(5):
            if step == 2:
                torch.cuda.reset_peak_memory_stats(ctx.device)
            ids, labels = _make_batch(ctx, 4096, cfg.vocab_size, seed=100 + step)
            with _env_graphs(False):
                out_e = m_e(input_ids=ids, labels=labels, output_router_logits=True)
                out_e.loss.backward()
            e_losses.append(float(out_e.loss.item()))
            if step == 4:
                e_grads = {
                    n: _local_grad_tensor(p).float().detach().cpu()
                    for n, p in m_e.named_parameters()
                    if p.grad is not None
                }
            _step_params(m_e)
            m_e.zero_grad(set_to_none=True)
        eager_alloc_gib = torch.cuda.max_memory_allocated(ctx.device) / (2**30) - base_alloc_e
        eager_res_gib = torch.cuda.max_memory_reserved(ctx.device) / (2**30) - base_res_e
        _unregister_output_capturing(m_e)
        del m_e
        gc.collect()
        torch.cuda.empty_cache()

        m_g = materialize()
        gc.collect()
        torch.cuda.empty_cache()
        base_alloc_g = torch.cuda.memory_allocated(ctx.device) / (2**30)
        base_res_g = torch.cuda.memory_reserved(ctx.device) / (2**30)
        max_loss_rel = 0.0
        for step in range(5):
            if step == 2:
                torch.cuda.reset_peak_memory_stats(ctx.device)
            ids, labels = _make_batch(ctx, 4096, cfg.vocab_size, seed=100 + step)
            with _env_graphs(True):
                out_g = m_g(input_ids=ids, labels=labels, output_router_logits=True)
                out_g.loss.backward()
            lg = float(out_g.loss.item())
            le = e_losses[step]
            loss_rel = abs(lg - le) / max(abs(le), 1e-12)
            max_loss_rel = max(max_loss_rel, loss_rel)
            assert loss_rel <= 1e-6, f"4096x1 step {step} loss rel diff {loss_rel:.3e} > 1e-6"
            if step == 4:
                g_num = g_den = a_num = a_den = 0.0
                for n, p in m_g.named_parameters():
                    if p.grad is None:
                        continue
                    diff = _local_grad_tensor(p).float().detach().cpu() - e_grads[n]
                    sq = float((diff * diff).sum())
                    en = float((e_grads[n] * e_grads[n]).sum())
                    a_num += sq
                    a_den += en
                    if not _is_expert_param(n):
                        g_num += sq
                        g_den += en
                grad_rel = (g_num**0.5) / max(g_den**0.5, 1e-12)
                all_rel = (a_num**0.5) / max(a_den**0.5, 1e-12)
                assert grad_rel <= 1e-6, f"4096x1 step 4 graphed grad rel diff {grad_rel:.3e} > 1e-6"
                assert all_rel <= 1e-4, f"4096x1 step 4 all-param grad rel diff {all_rel:.3e} > 1e-4"
            _step_params(m_g)
            m_g.zero_grad(set_to_none=True)
        graph_alloc_gib = torch.cuda.max_memory_allocated(ctx.device) / (2**30) - base_alloc_g
        graph_res_gib = torch.cuda.max_memory_reserved(ctx.device) / (2**30) - base_res_g
        delta_alloc = graph_alloc_gib - eager_alloc_gib
        delta_res = graph_res_gib - eager_res_gib
        st = _assert_rank_uniform_stats(ctx, m_g)
        assert st["capture_count"] == 4 and st["regions"] == 4, f"unexpected 4096x1 stats: {st}"
        assert delta_alloc <= 1.0, f"4096x1 peak alloc delta {delta_alloc:+.3f} GiB exceeds +1.0 GiB"
        assert delta_res <= 1.0, f"4096x1 peak reserved delta {delta_res:+.3f} GiB exceeds +1.0 GiB"
        metrics["p4096_max_loss_rel"] = max_loss_rel
        metrics["p4096_grad_rel"] = grad_rel
        metrics["p4096_alloc_delta_gib"] = delta_alloc
        metrics["p4096_res_delta_gib"] = delta_res
        log(
            f"  4096x1 5-step EP2 parity+mem PASS: loss_rel={max_loss_rel:.3e}, grad_rel={grad_rel:.3e}, "
            f"alloc {eager_alloc_gib:.3f} -> {graph_alloc_gib:.3f} ({delta_alloc:+.3f} GiB), "
            f"res {eager_res_gib:.3f} -> {graph_res_gib:.3f} ({delta_res:+.3f} GiB)"
        )
        _reset_group(m_g)
        _unregister_output_capturing(m_g)
        del m_g, e_grads, materialize
        gc.collect()
        torch.cuda.empty_cache()

    def grad_accum_and_gate_off_and_gc():
        m_g, m_e, cfg = _build_gpt_oss_ep2_pair(ctx, num_layers=2, real_width=False)
        # 1) 2-microbatch grad accumulation + zero_grad(set_to_none=False)
        for step in range(3):
            for mb in range(2):
                ids, labels = _make_batch(ctx, 256, cfg.vocab_size, seed=300 + step * 10 + mb)
                with _env_graphs(True):
                    out_g = m_g(input_ids=ids, labels=labels, output_router_logits=True)
                    (out_g.loss * 0.5).backward()
                with _env_graphs(False):
                    out_e = m_e(input_ids=ids, labels=labels, output_router_logits=True)
                    (out_e.loss * 0.5).backward()
                loss_rel = abs(float(out_g.loss.item()) - float(out_e.loss.item())) / max(
                    abs(float(out_e.loss.item())), 1e-12
                )
                assert loss_rel <= 1e-6, f"grad_accum step {step} mb {mb} loss_rel={loss_rel:.3e}"
            _, grad_rel, all_rel = _compare_grads(m_g, m_e)
            assert grad_rel <= 1e-6, f"grad_accum step {step} graphed grad_rel={grad_rel:.3e}"
            assert all_rel <= 1e-4, f"grad_accum step {step} all_rel={all_rel:.3e}"
            _step_params(m_g)
            _step_params(m_e)
            m_g.zero_grad(set_to_none=False)
            m_e.zero_grad(set_to_none=False)
        st_acc = _assert_rank_uniform_stats(ctx, m_g)
        assert st_acc["capture_count"] == 2 and st_acc["regions"] == 2, f"grad_accum stats={st_acc}"

        # 2) 8192x1 gate-off: 0 captures and 0 GiB pool delta
        _reset_group(m_g)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(ctx.device)
        ids_8k, labels_8k = _make_batch(ctx, 8192, cfg.vocab_size, seed=500)
        with _env_graphs(False):
            m_e(input_ids=ids_8k, labels=labels_8k, output_router_logits=True).loss.backward()
        m_e.zero_grad(set_to_none=True)
        res_8k_e = torch.cuda.max_memory_reserved(ctx.device) / (2**30)

        torch.cuda.reset_peak_memory_stats(ctx.device)
        with _env_graphs(True):
            m_g(input_ids=ids_8k, labels=labels_8k, output_router_logits=True).loss.backward()
            m_g(input_ids=ids_8k, labels=labels_8k, output_router_logits=True).loss.backward()
        m_g.zero_grad(set_to_none=True)
        res_8k_g = torch.cuda.max_memory_reserved(ctx.device) / (2**30)
        st_8k = _assert_rank_uniform_stats(ctx, m_g)
        assert st_8k["capture_count"] == 0 and st_8k["regions"] == 0, f"8192x1 must not capture: {st_8k}"
        assert abs(res_8k_g - res_8k_e) <= 0.1, f"8192x1 unexpected reserved delta: {res_8k_e:.3f} vs {res_8k_g:.3f}"

        # 3) GC transition: layers with gradient_checkpointing=True stay eager, then capture once GC turns off.
        _reset_group(m_g)
        m_g.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        install_recompute_scopes(m_g)
        ids_s, labels_s = _make_batch(ctx, 256, cfg.vocab_size, seed=600)
        with _env_graphs(True):
            m_g(input_ids=ids_s, labels=labels_s, output_router_logits=True).loss.backward()
            m_g(input_ids=ids_s, labels=labels_s, output_router_logits=True).loss.backward()
        m_g.zero_grad(set_to_none=True)
        assert _assert_rank_uniform_stats(ctx, m_g)["capture_count"] == 0

        m_g.gradient_checkpointing_disable()
        with _env_graphs(True):
            m_g(input_ids=ids_s, labels=labels_s, output_router_logits=True).loss.backward()
            m_g(input_ids=ids_s, labels=labels_s, output_router_logits=True).loss.backward()
        m_g.zero_grad(set_to_none=True)
        st_gc = _assert_rank_uniform_stats(ctx, m_g)
        assert st_gc["capture_count"] == 2, f"expected capture after GC off, got {st_gc}"
        log(f"  grad_accum + 8192x1 gate-off + GC transition PASS (8k delta={res_8k_g - res_8k_e:+.3f} GiB)")
        _reset_group(m_g)
        _unregister_output_capturing(m_g)
        _unregister_output_capturing(m_e)
        del m_g, m_e
        gc.collect()
        torch.cuda.empty_cache()

    def bwd_capture_failure_fallback():
        """C1: inject a host-sync (.item()) inside backward capture on layer 1 (rank 0 only, asymmetric!);
        assert eager fallback produces reference grads, group disables, no crash and no peer hang."""
        m_g, m_e, cfg = _build_gpt_oss_ep2_pair(ctx, num_layers=2, real_width=False)

        class _SyncInBwdCapture(torch.autograd.Function):
            @staticmethod
            def forward(ctx_fn, x):
                return x

            @staticmethod
            def backward(ctx_fn, grad_out):
                if ctx.rank == 0 and torch.cuda.is_current_stream_capturing():
                    _ = grad_out.flatten()[0].item()
                return grad_out

        norm = m_g.model.layers[1].input_layernorm
        orig_fwd = norm.forward

        def _wrapped_fwd(x):
            return _SyncInBwdCapture.apply(orig_fwd(x))

        norm.forward = _wrapped_fwd
        try:
            for step in range(3):
                ids, labels = _make_batch(ctx, 256, cfg.vocab_size, seed=700 + step)
                with _env_graphs(True):
                    out_g = m_g(input_ids=ids, labels=labels, output_router_logits=True)
                    out_g.loss.backward()
                with _env_graphs(False):
                    out_e = m_e(input_ids=ids, labels=labels, output_router_logits=True)
                    out_e.loss.backward()
                loss_rel = abs(float(out_g.loss.item()) - float(out_e.loss.item())) / max(
                    abs(float(out_e.loss.item())), 1e-12
                )
                _, grad_rel, all_rel = _compare_grads(m_g, m_e)
                assert loss_rel <= 1e-6, f"bwd_fallback step {step} loss_rel={loss_rel:.3e}"
                assert grad_rel <= 1e-6, f"bwd_fallback step {step} graphed grad_rel={grad_rel:.3e}"
                assert all_rel <= 1e-4, f"bwd_fallback step {step} all_rel={all_rel:.3e}"
                _step_params(m_g)
                _step_params(m_e)
                m_g.zero_grad(set_to_none=True)
                m_e.zero_grad(set_to_none=True)
        finally:
            norm.forward = orig_fwd

        g = _graph_group(m_g)
        assert g is not None
        if ctx.rank == 0:
            assert g.disabled is True and g.disable_reason == "bwd_capture_failed" and len(g.regions) == 0
        else:
            assert g.disabled is False and len(g.regions) == 2
        dist.barrier()
        log("  C1 bwd capture failure fallback (asymmetric rank-0 .item() in bwd) PASS: exact grads, no hang")
        _reset_group(m_g)
        _unregister_output_capturing(m_g)
        _unregister_output_capturing(m_e)
        del m_g, m_e
        gc.collect()
        torch.cuda.empty_cache()

    record_check(checks, "parity_and_lifecycle_1024", parity_and_lifecycle_1024)
    record_check(checks, "parity_and_memory_4096", parity_and_memory_4096)
    record_check(checks, "grad_accum_and_gate_off_and_gc", grad_accum_and_gate_off_and_gc)
    record_check(checks, "bwd_capture_failure_fallback", bwd_capture_failure_fallback)
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
