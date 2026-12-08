#!/usr/bin/env python
"""Inkling-2-Mini (``inkling2_loop``): Inkling 2's family with a span of layers looped. Its classes are transformers'
copies of Inkling 2's, so the family's patches are checked to reach them; a looped layer runs once per pass, so the
expert calls, the expert-load counts, the FLOPs and the attention layout are checked to count every pass; and the
axes Inkling 2 refuses are refused for it by name."""

from __future__ import annotations

import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model
from transformers.core_model_loading import Inkling2LoopMergeMessageQueries

from halo.callbacks.balancing import BalancingBiasCallback
from halo.callbacks.model_flops import _linear_flops_per_token, estimate_rank_flops
from halo.callbacks.moe_metrics import MoEMetricsCallback
from halo.distributed.context_parallel.config import CPConfigError
from halo.distributed.context_parallel.model_rules import reject_unsupported_ulysses_model
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.expert_parallel.families.roster import MOE_LAYER_MAP, frozen_bank_families
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.pipeline_parallel.model_rules import reject_unsupported_pp_structure
from halo.distributed.tensor_parallel.parallelize_attention import reject_unshardable_tp_model
from halo.model_loading.lazy_safetensors.conversion import MergeMessageQueries
from halo.models.attention.layout import attention_layout, attention_layout_from_config
from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import (
    UPSTREAM_LOOP_GET_RELATIVE_DISTANCE,
    UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    _message_attention_residual_forward,
    _router_forward,
    apply_inkling2_patches,
)
from halo.models.introspection.loops import layer_passes, parameter_calls
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP, find_moe_family_spec
from halo.models.mtp.spec import require_mtp_head_spec
from tests.common.ep_reference import ep_layers
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.parallelism import make_parallelism_config, single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

START = TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
END = TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"]
PASSES = TINY_INKLING2_LOOP_TEXT["loop_num_passes"]
DEPTH = TINY_INKLING2_LOOP_TEXT["num_hidden_layers"]
TOP_K = TINY_INKLING2_LOOP_TEXT["num_experts_per_tok"]
EXPECTED_PASSES = tuple(PASSES if START <= index < END else 1 for index in range(DEPTH))
BATCH, SEQ = 1, 24


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def _tiny(passes: int = PASSES, *, composite: bool = False):
    torch.manual_seed(0)
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    model = tiny_family_model(family, overrides={"loop_num_passes": passes})
    excite_messages(model)
    return model.train()


def _input_ids() -> torch.Tensor:
    vocab = TINY_INKLING2_LOOP_TEXT["vocab_size"]
    return torch.randint(0, vocab, (BATCH, SEQ), generator=torch.Generator().manual_seed(1))


def test_the_family_claims_minis_spellings_and_block():
    assert find_moe_family_spec("inkling2_loop") is INKLING2_LOOP
    assert find_moe_family_spec("inkling2_loop_text") is INKLING2_LOOP
    assert MOE_LAYER_MAP["Inkling2LoopSparseMoeBlock"] is EPInkling2LoopMoELayer
    assert INKLING2_LOOP in frozen_bank_families()
    assert INKLING2_LOOP.frozen_expert_slots == INKLING2.frozen_expert_slots
    # No engine run serves Mini's adapters, and a replayed selection would need one per pass.
    assert INKLING2_LOOP.adapter_sync_backends == ()
    assert not INKLING2_LOOP.supports_routing_replay


def test_the_patches_reach_minis_copies():
    assert loop_modeling.Inkling2LoopTopKRouter.forward is _router_forward
    assert loop_modeling.Inkling2LoopBlockAttentionResidual.forward is _block_attention_residual_forward
    assert loop_modeling.Inkling2LoopMessageAttentionResidual.forward is _message_attention_residual_forward
    assert loop_modeling.get_relative_distance is not UPSTREAM_LOOP_GET_RELATIVE_DISTANCE


def test_the_message_residual_matches_upstreams_attention():
    """The matmul form against upstream's eager attention over the same block states, every looped layer's queries.
    Both run in fp32 whatever the input, so they agree to fp32 rounding."""
    config = loop_modeling.Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    config._attn_implementation = "eager"
    module = loop_modeling.Inkling2LoopMessageAttentionResidual(config).double()
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        module.query.copy_(torch.randn(module.query.shape, generator=generator, dtype=torch.float64))
    hidden = config.hidden_size
    block_states = torch.randn(2, 5, 3, hidden, generator=generator, dtype=torch.float64)
    partial = torch.randn(2, 5, hidden, generator=generator, dtype=torch.float64)
    for loop_layer in range(END - START):
        upstream = UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD(module, block_states, partial, loop_layer)
        patched = _message_attention_residual_forward(module, block_states, partial, loop_layer)
        assert patched.shape == (2, 5, 4, hidden)
        torch.testing.assert_close(patched, upstream, rtol=1e-6, atol=1e-6)


def _rebuilt_per_layer(module, block_states, partial_block_states):
    """The message states built afresh for every looped layer, as upstream does."""
    return module.norm(torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float())


def _saved_bytes(run) -> int:
    """The bytes of the distinct storages autograd saves while ``run`` runs."""
    storages = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        out = run()
    return out, sum(storages.values())


@pytest.mark.parametrize("reentrant", [None, True, False])
def test_each_later_pass_builds_the_message_states_once_and_trains_as_a_build_per_layer(reentrant, monkeypatch):
    """Every looped layer of a pass reads the previous pass's block states with its own queries, so their fp32 stack
    and norm are built and saved for the backward once per pass: the logits are bit for bit those of a build per
    layer, the gradients agree to fp32 summation order, and the forward saves at least the stacks it no longer
    builds less."""
    input_ids = _input_ids()
    runs = {}
    for name in ("per_pass", "per_layer"):
        model = _tiny()
        if reentrant is not None:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
        builds = []
        model.model.message_input.norm.register_forward_hook(lambda *_: builds.append(1))
        with monkeypatch.context() as patch:
            if name == "per_layer":
                patch.setattr(inkling2_family, "_message_states", _rebuilt_per_layer)
            logits, saved = _saved_bytes(lambda: model(input_ids=input_ids).logits)
            logits.square().mean().backward()
        grads = {key: param.grad for key, param in model.named_parameters() if param.grad is not None}
        runs[name] = (logits.detach(), grads, saved, len(builds))
    (logits, grads, saved, builds), (reference_logits, reference_grads, reference_saved, reference_builds) = (
        runs["per_pass"],
        runs["per_layer"],
    )
    assert (builds, reference_builds) == (PASSES - 1, (PASSES - 1) * (END - START))
    assert torch.equal(logits, reference_logits)
    assert grads.keys() == reference_grads.keys()
    assert grads["model.message_input.query"].abs().max() > 0
    for key, grad in grads.items():
        torch.testing.assert_close(grad, reference_grads[key], rtol=1e-4, atol=1e-6, msg=key)
    hidden = TINY_INKLING2_LOOP_TEXT["hidden_size"]
    # Each build saves at least its fp32 stack: one finished block of the previous pass and its partial one.
    stack_bytes = BATCH * SEQ * 2 * hidden * 4
    assert reference_saved - saved >= (reference_builds - builds) * stack_bytes


def test_the_message_states_are_rebuilt_for_other_block_states_or_a_grad_mode_turned_on():
    """Kept on the partial block states, keyed on the module, the finished blocks and the grad mode: a cached build
    under no_grad would leave a later read without a gradient, and one over other blocks would read stale states."""
    config = loop_modeling.Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    module = loop_modeling.Inkling2LoopMessageAttentionResidual(config)
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        module.query.copy_(torch.randn(module.query.shape, generator=generator))
    hidden = config.hidden_size
    partial = torch.randn(1, 5, hidden, generator=generator)
    blocks, other_blocks = (torch.randn(1, 5, 1, hidden, generator=generator) for _ in range(2))
    with torch.no_grad():
        _message_attention_residual_forward(module, blocks, partial, 0)
    assert torch.equal(
        _message_attention_residual_forward(module, other_blocks, partial, 0),
        _message_attention_residual_forward(module, other_blocks, partial.clone(), 0),
    )
    blocks, partial = blocks.requires_grad_(), partial.clone().requires_grad_()
    with torch.no_grad():
        _message_attention_residual_forward(module, blocks, partial, 1)
    _message_attention_residual_forward(module, blocks, partial, 1).square().sum().backward()
    assert all(t.grad is not None and t.grad.abs().max() > 0 for t in (blocks, partial))


def test_a_new_forward_builds_its_own_message_states():
    """The states are keyed on the pass's tensors, so a second forward on other tokens reads none of the first's."""
    model = _tiny()
    other_ids = (_input_ids() + 1) % TINY_INKLING2_LOOP_TEXT["vocab_size"]
    with torch.no_grad():
        model(input_ids=_input_ids())
        second = model(input_ids=other_ids).logits
        fresh = _tiny()(input_ids=other_ids).logits
    assert torch.equal(second, fresh)


def _count_block_calls(model) -> dict[int, int]:
    calls = dict.fromkeys(range(DEPTH), 0)
    for index, layer in enumerate(model.model.layers):
        layer.mlp.register_forward_hook(lambda *_, index=index: calls.__setitem__(index, calls[index] + 1))
    return calls


@pytest.mark.parametrize("passes", [PASSES, 1])
def test_a_forward_calls_each_looped_block_once_per_pass(passes):
    model = _tiny(passes)
    calls = _count_block_calls(model)
    with torch.no_grad():
        model(input_ids=_input_ids())
    assert tuple(calls.values()) == tuple(passes if START <= i < END else 1 for i in range(DEPTH))


@pytest.mark.parametrize("reentrant", [True, False])
def test_a_checkpointed_backward_recomputes_each_pass_once(reentrant):
    """Each call is its own checkpoint frame, so the backward replays the three calls of a looped layer, once each."""
    model = _tiny()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    calls = _count_block_calls(model)
    model(input_ids=_input_ids(), labels=_input_ids()).loss.backward()
    assert tuple(calls.values()) == tuple(2 * count for count in EXPECTED_PASSES)
    gates = [
        param.grad for name, param in model.named_parameters() if "_message_gate." in name or "message_input." in name
    ]
    assert gates and all(grad is not None and grad.abs().sum() > 0 for grad in gates), "a later pass took no gradient"


def test_layer_passes_and_parameter_calls():
    model = _tiny(composite=True)
    assert layer_passes(model.config) == EXPECTED_PASSES
    calls = parameter_calls(model)
    named = {name: calls.get(id(param), 1) for name, param in model.named_parameters()}
    text = "model.language_model"
    assert named[f"{text}.layers.{START}.self_attn.q_proj.linear.weight"] == PASSES
    assert named[f"{text}.layers.{START}.mlp.experts.gate_up_proj"] == PASSES
    # The message gates and the message read run in the passes after the first.
    assert named[f"{text}.layers.{START}.q_message_gate.down_proj.weight"] == PASSES - 1
    assert named[f"{text}.message_input.query"] == PASSES - 1
    assert named[f"{text}.layers.0.self_attn.q_proj.linear.weight"] == 1
    assert all(count == 1 for name, count in named.items() if "vision_tower" in name)


def test_the_attention_layout_counts_every_pass():
    model = _tiny()
    looped = attention_layout(model)
    assert len(looped.layers) == sum(EXPECTED_PASSES)
    assert len(attention_layout_from_config(model.config).layers) == sum(EXPECTED_PASSES)
    once = attention_layout(_tiny(1))
    assert len(once.layers) == DEPTH
    assert looped.flops_per_token(SEQ) > once.flops_per_token(SEQ)


def _calls_by_name(name: str) -> int:
    """A parameter's calls per forward, read off its name and the tiny config alone: a looped layer's run once per
    pass, its message gates and the backbone's message read once per later pass."""
    if "message_input." in name:
        return PASSES - 1
    match = re.search(r"\.layers\.(\d+)\.", name)
    if match is None or not START <= int(match.group(1)) < END:
        return 1
    return PASSES - 1 if "_message_gate." in name else PASSES


# The attention projections everywhere and the message gates' projections in the looped layers.
_LORA_TARGETS = r".*(self_attn\.(q_proj|o_proj)\.linear|_message_gate\.(forget_gate_proj|message_gate_proj))"


def _is_expert_by_name(name: str) -> bool:
    """A routed expert's weight, read off its name alone: the sparsity factor scales these."""
    return ".mlp.experts." in name and "shared" not in name


@pytest.mark.parametrize("lora", [False, True], ids=["full", "lora"])
def test_the_flops_count_a_parameter_once_per_call(lora):
    """The 6N term over the trainable parameters and the 4N term over the frozen ones, each as many times as it runs:
    the looped layers' three times, their message gates twice, a looped adapter as often as its base."""
    model = _tiny()
    if lora:
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=_LORA_TARGETS))
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    flops = estimate_rank_flops(model, seq_len=SEQ, parallelism_config=parallelism, full_model_params=None)
    named = dict(model.named_parameters())
    expected = sum(
        param.numel() * _calls_by_name(name) * (6.0 if param.requires_grad else 4.0) for name, param in named.items()
    )
    if lora:
        looped_adapters = [name for name in named if "lora_" in name and _calls_by_name(name) > 1]
        assert any("_message_gate." in name for name in looped_adapters), "premise: an adapter runs twice"
        assert any("self_attn." in name for name in looped_adapters), "premise: an adapter runs three times"
    assert flops.model_flops_per_token - flops.attention_flops_per_token == pytest.approx(expected, rel=1e-12)
    # The parameter counts stay counts: each parameter once.
    assert flops.local_params == sum(param.numel() for param in named.values())


def test_the_active_flops_thin_every_call_of_an_expert_weight():
    """Each call of a routed expert's weight runs only ``top_k`` of the experts, the looped layers' later passes as
    much as their first."""
    model = _tiny()
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    flops = estimate_rank_flops(model, seq_len=SEQ, parallelism_config=parallelism, full_model_params=None)
    duty = TOP_K / TINY_INKLING2_LOOP_TEXT["n_routed_experts"]
    named = dict(model.named_parameters())
    assert any(_is_expert_by_name(name) and _calls_by_name(name) > 1 for name in named), "premise: a looped expert"
    expected = sum(
        6.0 * param.numel() * _calls_by_name(name) * (duty if _is_expert_by_name(name) else 1.0)
        for name, param in named.items()
    )
    assert flops.active_model_flops_per_token - flops.attention_flops_per_token == pytest.approx(expected, rel=1e-12)


# Stands in for the weights of one EP layer's frozen quantized banks (Mini at EP >= 2), which no parameter holds.
_BANK_WEIGHTS = 1_000_003


def test_a_frozen_bank_counts_once_per_call(monkeypatch):
    """A frozen bank's weights are buffers, so no parameter count carries their repeats: the 4N term takes each
    layer's bank once per call of that layer."""
    model = _tiny()
    apply_ep_layers(model, single_process_ep_config())
    monkeypatch.setattr(EPInkling2LoopMoELayer, "frozen_bank_weight_count", lambda self: _BANK_WEIGHTS)
    parallelism = make_parallelism_config(world_size=1, gpus_per_node=1)
    flops = estimate_rank_flops(model, seq_len=SEQ, parallelism_config=parallelism, full_model_params=None)
    layers = [name for name, module in model.named_modules() if isinstance(module, EPInkling2LoopMoELayer)]
    assert any(_calls_by_name(f"{name}.") > 1 for name in layers), "premise: a looped layer holds a bank"
    expected = sum(6.0 * param.numel() * _calls_by_name(name) for name, param in model.named_parameters())
    expected += sum(4.0 * _BANK_WEIGHTS * _calls_by_name(f"{name}.") for name in layers)
    assert flops.model_flops_per_token - flops.attention_flops_per_token == pytest.approx(expected, rel=1e-12)


def test_a_model_without_parameters_counts_each_call_of_a_layer():
    """The 12·d²·L stand-in a meta model takes counts L as the layer calls, a looped layer once per pass."""
    shell = torch.nn.Module()
    shell.config = _tiny().config
    hidden = TINY_INKLING2_LOOP_TEXT["hidden_size"]
    assert _linear_flops_per_token(shell, 0.0, 0.0) == 6.0 * 12 * hidden * hidden * sum(EXPECTED_PASSES)


def test_an_adapter_on_each_message_gate_projection_takes_a_gradient():
    """The message gate's three projections run through each module's own call, which a PEFT adapter wraps: an adapter
    on any of them trains, where a forward reading the projection's weight directly would skip it. A target list naming
    ``down_proj`` matches the gate's own ``down_proj`` too."""
    projections = {"down_proj", "forget_gate_proj", "message_gate_proj"}
    targets = rf".*_message_gate\.({'|'.join(sorted(projections))})"
    model = get_peft_model(_tiny(), LoraConfig(r=4, lora_alpha=8, target_modules=targets))
    model(input_ids=_input_ids(), labels=_input_ids()).loss.backward()
    adapters = {name: param.grad for name, param in model.named_parameters() if "lora_B" in name}
    adapted = {name.split("_message_gate.")[1].split(".")[0] for name in adapters}
    assert adapted == projections, f"premise: adapters on every gate projection, got {sorted(adapted)}"
    untrained = sorted(name for name, grad in adapters.items() if grad is None or not grad.abs().sum() > 0)
    assert not untrained, untrained


def test_the_balancer_records_each_layers_passes():
    """``BalancingBiasCallback`` reads the passes off the EP layers it balances, so its counts record names them as
    the metrics callback's does."""
    model = apply_ep_layers(_tiny(), single_process_ep_config())
    for layer in ep_layers(model):
        assert layer.enable_bias_balancing()
    callback = BalancingBiasCallback()
    callback.on_train_begin(args=None, state=None, control=None, model=model)
    assert callback._layer_passes == list(EXPECTED_PASSES)


@pytest.mark.parametrize("reentrant", [None, True])
def test_the_counts_record_names_each_layers_passes(reentrant):
    """A looped layer's row holds tokens x top_k x its passes, and the record says how many passes; a checkpoint
    recompute adds nothing."""
    model = _tiny()
    if reentrant is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    callback = MoEMetricsCallback(topk=TOP_K, enable_router_logits=True)
    callback.on_train_begin(args=None, state=None, control=None, model=model)
    model(input_ids=_input_ids()).logits.sum().backward()
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=1), control=None)
    record = callback.run_counts_record(1, token_replicas=1)
    callback.on_train_end(args=None, state=None, control=None)
    assert record["passes_per_layer"] == list(EXPECTED_PASSES)
    assert [sum(layer) for layer in record["counts"]] == [BATCH * SEQ * TOP_K * count for count in EXPECTED_PASSES]


def test_a_model_that_loops_nothing_records_no_passes():
    model = _tiny(1)
    callback = MoEMetricsCallback(topk=TOP_K, enable_router_logits=True)
    callback.on_train_begin(args=None, state=None, control=None, model=model)
    model(input_ids=_input_ids()).logits.sum().backward()
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=1), control=None)
    record = callback.run_counts_record(1, token_replicas=1)
    callback.on_train_end(args=None, state=None, control=None)
    assert "passes_per_layer" not in record


def test_pp_refuses_mini_by_name():
    with torch.device("meta"):
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    with pytest.raises(ValueError, match="Inkling2LoopTextModel is refused for pipeline parallelism"):
        reject_unsupported_pp_structure(model)


def test_cp_refuses_minis_convolutions_by_name():
    with torch.device("meta"):
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    with pytest.raises(CPConfigError, match="Inkling2Loop(Dynamic)?ShortConvolution"):
        reject_unsupported_ulysses_model(model, 2)


def test_tp_refuses_minis_attention():
    with torch.device("meta"):
        model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    with pytest.raises(ValueError, match="Inkling2Loop(Sliding|Full)Attention"):
        reject_unshardable_tp_model(model, 2)


@pytest.mark.parametrize("composite", [False, True])
def test_mtp_refuses_mini_by_name(composite):
    family = TINY_MOE_VLM_FAMILIES["inkling2_loop"] if composite else TINY_MOE_FAMILIES["inkling2_loop_text"]
    with torch.device("meta"):
        model = tiny_family_model(family)
    with pytest.raises(ValueError, match="mtp_loss_weight cannot train 'inkling2_loop.*three-layer draft head"):
        require_mtp_head_spec(model.config)


def test_the_message_query_fan_in_matches_transformers():
    generator = torch.Generator().manual_seed(3)
    loop_layers, hidden = END - START, TINY_INKLING2_LOOP_TEXT["hidden_size"]
    queries = torch.randn(2 * loop_layers, hidden, generator=generator)
    key_value = torch.randn(2 * loop_layers, hidden, generator=generator)
    sources = ["middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"]
    expected = Inkling2LoopMergeMessageQueries().convert(
        {sources[0]: queries, sources[1]: key_value}, sources, ["message_input.query"]
    )["message_input.query"]
    merged = MergeMessageQueries(siblings=(sources[1],)).combine(queries, [key_value])
    assert merged.shape == (loop_layers, 4, hidden)
    assert torch.equal(merged, expected)


def test_packed_frozen_gates_follow_weight_updates_and_keep_checkpoint_keys():
    gate = loop_modeling.Inkling2LoopMessageGate(loop_modeling.Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT))
    gate.requires_grad_(False)
    hidden, message = (torch.randn(1, 5, 128, requires_grad=True) for _ in range(2))
    keys = tuple(gate.state_dict())
    with torch.inference_mode():
        gate(hidden, message)
    cached = gate._packed_gate_weight
    actual = gate(hidden, message)
    assert gate._packed_gate_weight is cached
    with gate.message_gate_proj.register_forward_hook(lambda *_: None):
        expected = gate(hidden, message)
    torch.testing.assert_close(actual, expected)
    for got, want in zip(
        torch.autograd.grad(actual.sum(), (hidden, message)),
        torch.autograd.grad(expected.sum(), (hidden, message)),
        strict=True,
    ):
        torch.testing.assert_close(got, want)
    with torch.no_grad():
        gate.message_gate_proj.weight.add_(0.25)
    updated = gate(hidden, message)
    with gate.message_gate_proj.register_forward_hook(lambda *_: None):
        torch.testing.assert_close(updated, gate(hidden, message))
    assert not torch.allclose(actual, updated)
    assert tuple(gate.state_dict()) == keys


def test_message_gate_respects_distinct_lora_masks_and_hooks():
    """Adapting only one of the twin projections (or attaching a forward hook) bypasses weight packing so distinct
    LoRA masks and hooks always run."""
    model = get_peft_model(_tiny(), LoraConfig(r=4, lora_alpha=8, target_modules=r".*_message_gate\.forget_gate_proj"))
    model(input_ids=_input_ids(), labels=_input_ids()).loss.backward()
    grads = [p.grad for n, p in model.named_parameters() if "lora_B" in n]
    assert grads and all(g is not None and g.abs().sum() > 0 for g in grads)

    gate = loop_modeling.Inkling2LoopMessageGate(_tiny().config)
    hits: list[str] = []
    gate.down_proj.register_forward_hook(lambda *_args: hits.append("down"))
    gate.forget_gate_proj.register_forward_hook(lambda *_args: hits.append("forget"))
    h = torch.randn(1, 4, gate.down_proj.in_features // 2)
    gate(h, h)
    assert hits == ["down", "forget"]


def test_static_packed_convolution_passes_sequence_ids_and_preserves_gradients():
    module = loop_modeling.Inkling2LoopShortConvolution(16, 4, layer_idx=0, conv_idx=2)
    lengths = (2, 1, 6, 3)
    module.document_positions = torch.cat([torch.arange(n) for n in lengths])[None]
    hidden = torch.randn(1, sum(lengths), 16, generator=torch.Generator().manual_seed(3)).requires_grad_()
    with patch.object(inkling2_modeling, "causal_conv1d_fn", wraps=inkling2_modeling.causal_conv1d_fn) as conv:
        actual = module(hidden)
    seq_idx = conv.call_args.kwargs["seq_idx"]
    torch.testing.assert_close(
        seq_idx, torch.arange(4, dtype=torch.int32).repeat_interleave(torch.tensor(lengths))[None]
    )
    module.document_positions = None
    expected = torch.cat([module(x) for x in hidden.split(lengths, dim=1)], dim=1)
    torch.testing.assert_close(actual, expected)
    inputs = (hidden, *module.parameters())
    for got, want in zip(
        torch.autograd.grad(actual.square().sum(), inputs),
        torch.autograd.grad(expected.square().sum(), inputs),
        strict=True,
    ):
        torch.testing.assert_close(got, want)


def test_fused_layer_env_flag_defaults_on_and_disables(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_FUSED_LAYER", raising=False)
    assert inkling2_family.inkling2_fused_layer_enabled() is True
    monkeypatch.setenv("HALO_INKLING2_FUSED_LAYER", "0")
    assert inkling2_family.inkling2_fused_layer_enabled() is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
