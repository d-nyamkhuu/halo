"""The fused conv and scan through live input/output adapters, against independent document forwards."""

from unittest.mock import patch

import pytest
import torch
import triton
from peft import LoraConfig, get_peft_model
from transformers import NemotronHConfig, NemotronHForCausalLM
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMamba2Mixer
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import mamba_inputs
from halo.models.families import nemotron_h
from tests.common.models import TINY_NEMOTRON_H_CONFIG
from tests.common.repo import probe_findings


def compare_adapter_gradients():
    torch.manual_seed(130)
    nemotron_h.apply_nemotron_h_patches()
    model = NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG))
    model = get_peft_model(model, LoraConfig(r=2, target_modules=["in_proj", "out_proj"]))
    mixer = next(module for module in model.modules() if isinstance(module, NemotronHMamba2Mixer))
    with torch.no_grad():
        for name, p in mixer.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.15)
    mixer.conv1d.weight.requires_grad_()
    variables = [p for p in mixer.parameters() if p.requires_grad]
    for length, splits in ((12, (1, 8, 3)), (2, (2,))):
        x = torch.randn(1, length, mixer.hidden_size).requires_grad_()
        mask = torch.ones(1, length, dtype=torch.int64)
        mask[:, -1] = 0
        labels = torch.cat([torch.full((n,), i) for i, n in enumerate(splits)])[None, :]
        stock = torch.cat(
            [mixer(t, attention_mask=m) for t, m in zip(x.split(splits, 1), mask.split(splits, 1), strict=True)], 1
        )

        def norm(values, gate):
            return nemotron_h.gated_rms_norm(
                values, gate, mixer.norm.weight, mixer.norm.variance_epsilon, mixer.norm.group_size
            )

        # Drive the production readout and group norm under Triton's interpreter on this CPU tensor, forcing multiple
        # time blocks on length > 4 to cover cross-block halos and partial weight/bias reductions.
        with (
            patch.object(nemotron_h, "_supports_conv_scan_inputs", return_value=True),
            patch.object(mamba_inputs, "_CONV_BWD_BLOCK_T", 4),
            patch.object(mixer.norm, "forward", norm),
        ):
            out = mixer(x, attention_mask=mask, seq_idx=labels)
        grad = torch.randn_like(stock)
        torch.testing.assert_close(out, stock, atol=4e-6, rtol=2e-5)
        for got, wanted in zip(
            torch.autograd.grad(out, [x, *variables], grad),
            torch.autograd.grad(stock, [x, *variables], grad),
            strict=True,
        ):
            torch.testing.assert_close(got, wanted, atol=1e-5, rtol=3e-5)


def test_conv_scan_and_adapters_match_separate_documents():
    assert (
        probe_findings(
            'import os\nos.environ["TRITON_INTERPRET"] = "1"\n'
            "from tests.cpu.kernels.test_mamba_convolution import compare_adapter_gradients\n"
            'compare_adapter_gradients()\nprint("CONV:")',
            "CONV:",
        )
        == []
    )


@pytest.mark.parametrize("arch", [90, 100, 103, 120])
def test_lightning_conv_builds_for_the_reference_images(arch):
    kernel = mamba_inputs._conv_step_kernel
    constants = {
        "CHANNELS": 6144,
        "HEADS": 64,
        "BIASED": True,
        "PACKED": True,
        "MASKED": True,
        "TILE": 128,
        "HEAD_TILE": 64,
    }
    types = {
        "raw": "*bf16",
        "weight": "*bf16",
        "bias": "*bf16",
        "dt": "*bf16",
        "dt_bias": "*bf16",
        "starts": "*i64",
        "valid": "*i64",
        "convolved": "*bf16",
        "length": "i32",
        "stride": "i32",
        "lo": "fp32",
        "hi": "fp32",
    }
    signature = {n: "constexpr" if n in constants else types.get(n, "*fp32") for n in kernel.arg_names}
    assert triton.compile(ASTSource(kernel, signature, constants), target=GPUTarget("cuda", arch, 32)).asm["cubin"]

    bwd_kernel = mamba_inputs._conv_step_bwd_kernel
    bwd_constants = {
        "CHANNELS": 6144,
        "BIASED": True,
        "PACKED": True,
        "MASKED": True,
        "BLOCK_T": mamba_inputs._CONV_BWD_BLOCK_T,
        "TILE": mamba_inputs._CONV_BWD_TILE,
    }
    bwd_types = {
        "raw": "*bf16",
        "dy": "*bf16",
        "weight": "*bf16",
        "bias": "*bf16",
        "starts": "*i32",
        "valid": "*fp32",
        "draw": "*bf16",
        "dw_part": "*fp32",
        "dbias_part": "*fp32",
        "length": "i32",
        "stride_b": "i64",
        "stride_t": "i64",
        "t_blocks": "i32",
    }
    bwd_sig = {n: "constexpr" if n in bwd_constants else bwd_types[n] for n in bwd_kernel.arg_names}
    assert triton.compile(ASTSource(bwd_kernel, bwd_sig, bwd_constants), target=GPUTarget("cuda", arch, 32)).asm[
        "cubin"
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
