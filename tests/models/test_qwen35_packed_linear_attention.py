# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

from unittest import mock

import torch
import transformers.models.qwen3_5.modeling_qwen3_5 as hf_qwen35
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

import verl.models.transformers.qwen3_5 as verl_qwen35
from verl.models.transformers.monkey_patch import patch_flash_attention_none_s_aux
from verl.models.transformers.qwen3_5 import (
    build_packed_linear_metadata,
    qwen3_5_base_forward,
    qwen3_5_decoder_layer_forward,
    qwen3_5_gated_delta_net_forward,
    validate_packed_linear_metadata,
)


def _tiny_config(dtype=torch.float32, layer_types=None):
    layer_types = layer_types or ["linear_attention"]
    return Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=len(layer_types),
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        layer_types=layer_types,
        dtype=dtype,
        use_cache=False,
    )


def _metadata(lengths, device="cpu"):
    text = torch.cat([torch.arange(length, device=device) for length in lengths]).view(1, -1)
    return text, build_packed_linear_metadata(text, 1, text.shape[1])


def test_boundary_metadata_and_mrope_text_channel():
    for lengths in ([3, 2], [1, 2], [1, 1, 1], [1, 2, 3, 4, 63, 64, 65]):
        text, (seq_idx, cu_seqlens, cu_seqlens_cpu) = _metadata(lengths)
        assert cu_seqlens.tolist() == [0, *torch.tensor(lengths).cumsum(0).tolist()]
        assert seq_idx.dtype == torch.int32 and seq_idx.is_contiguous()
        validate_packed_linear_metadata(
            text, torch.zeros_like(text), seq_idx, cu_seqlens, cu_seqlens_cpu
        )

    text, _ = _metadata([4, 2])
    mrope = torch.stack(
        (
            text,
            torch.zeros_like(text),
            torch.tensor([[0, 1, 0, 1, 0, 1]]),
            torch.tensor([[0, 0, 1, 1, 0, 0]]),
        )
    )
    _, cu_seqlens, _ = build_packed_linear_metadata(mrope, 1, 6)
    assert cu_seqlens.tolist() == [0, 4, 6]


def test_malformed_position_ids_fail_closed():
    malformed = torch.tensor([[0, 1, 3, 0, 1]])
    try:
        build_packed_linear_metadata(malformed, 1, malformed.shape[1])
    except RuntimeError as error:
        assert "exact arange" in str(error)
    else:
        raise AssertionError("malformed packed position ids were accepted")


def test_base_forward_materializes_cpu_boundaries_after_fsdp_boundary():
    text, (seq_idx, cu_seqlens, _) = _metadata([3, 2])
    input_ids = torch.zeros_like(text)

    class DummyModel:
        def language_model(self, **kwargs):
            return kwargs

    with (
        mock.patch.object(
            verl_qwen35,
            "_get_input_embeds",
            return_value={"inputs_embeds": torch.zeros(1, 5, 4), "attention_mask": None},
        ),
        mock.patch.object(verl_qwen35, "audit_packed_linear_attention") as audit,
    ):
        output = qwen3_5_base_forward(
            DummyModel(),
            input_ids,
            position_ids=text,
            linear_seq_idx=seq_idx,
            linear_cu_seqlens=cu_seqlens,
        )

    cpu_boundaries = audit.call_args.args[4]
    assert cpu_boundaries.device.type == "cpu"
    assert cpu_boundaries.dtype == torch.long
    assert cpu_boundaries.is_contiguous()
    assert cpu_boundaries.tolist() == [0, 3, 5]
    assert output["linear_cu_seqlens_cpu"] is cpu_boundaries


def test_torch_fallback_packed_matches_independent_and_isolates_gradients():
    torch.manual_seed(7)
    with mock.patch.object(hf_qwen35, "FusedRMSNormGated", None):
        module = hf_qwen35.Qwen3_5GatedDeltaNet(_tiny_config(), 0)
    module.causal_conv1d_fn = None
    module.chunk_gated_delta_rule = hf_qwen35.torch_chunk_gated_delta_rule

    x1 = torch.randn(1, 5, 32, requires_grad=True)
    x2 = torch.randn(1, 7, 32, requires_grad=True)
    _, (seq_idx, cu_seqlens, cu_seqlens_cpu) = _metadata([5, 7])
    packed = qwen3_5_gated_delta_net_forward(
        module,
        torch.cat((x1, x2), dim=1),
        linear_seq_idx=seq_idx,
        linear_cu_seqlens=cu_seqlens,
        linear_cu_seqlens_cpu=cu_seqlens_cpu,
    )
    independent = torch.cat(
        (qwen3_5_gated_delta_net_forward(module, x1), qwen3_5_gated_delta_net_forward(module, x2)), dim=1
    )
    torch.testing.assert_close(packed, independent, rtol=2e-6, atol=1e-7)

    cross_grad = torch.autograd.grad(packed[:, 5:].square().sum(), x1, retain_graph=True, allow_unused=True)[0]
    assert cross_grad is None or torch.count_nonzero(cross_grad) == 0

    changed = qwen3_5_gated_delta_net_forward(
        module,
        torch.cat((x1.detach() + 10, x2), dim=1),
        linear_seq_idx=seq_idx,
        linear_cu_seqlens=cu_seqlens,
        linear_cu_seqlens_cpu=cu_seqlens_cpu,
    )
    torch.testing.assert_close(packed[:, 5:], changed[:, 5:], rtol=0, atol=0)


def test_single_sample_preserves_forward_and_state_dict_keys():
    torch.manual_seed(13)
    with mock.patch.object(hf_qwen35, "FusedRMSNormGated", None):
        module = hf_qwen35.Qwen3_5GatedDeltaNet(_tiny_config(), 0)
    module.causal_conv1d_fn = None
    module.chunk_gated_delta_rule = hf_qwen35.torch_chunk_gated_delta_rule
    hidden = torch.randn(1, 8, 32)
    keys_before = tuple(module.state_dict())
    original = hf_qwen35.Qwen3_5GatedDeltaNet.forward(module, hidden)
    patched = qwen3_5_gated_delta_net_forward(module, hidden)
    torch.testing.assert_close(original, patched, rtol=0, atol=0)
    hf_qwen35.Qwen3_5GatedDeltaNet.forward = qwen3_5_gated_delta_net_forward
    assert keys_before == tuple(module.state_dict())


def test_cuda_fast_varlen_and_fa2_coexist():
    if not torch.cuda.is_available():
        return

    torch.manual_seed(19)
    torch.cuda.manual_seed_all(19)
    patch_flash_attention_none_s_aux()
    hf_qwen35.Qwen3_5DecoderLayer.forward = qwen3_5_decoder_layer_forward
    hf_qwen35.Qwen3_5GatedDeltaNet.forward = qwen3_5_gated_delta_net_forward

    config = _tiny_config(
        dtype=torch.bfloat16, layer_types=["linear_attention", "full_attention"]
    )
    config._attn_implementation = "flash_attention_2"
    model = hf_qwen35.Qwen3_5TextModel(config).cuda().to(torch.bfloat16).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    input_ids = torch.randint(0, config.vocab_size, (1, 128), device="cuda")
    text, (seq_idx, cu_seqlens, cu_seqlens_cpu) = _metadata([65, 63], device="cuda")
    position_ids = text.unsqueeze(0).expand(4, -1, -1).contiguous()
    output = model(
        input_ids=input_ids,
        position_ids=position_ids,
        use_cache=False,
        linear_seq_idx=seq_idx,
        linear_cu_seqlens=cu_seqlens,
        linear_cu_seqlens_cpu=cu_seqlens_cpu,
    ).last_hidden_state
    loss = output.float().square().mean()
    loss.backward()
    assert torch.isfinite(output).all() and torch.isfinite(loss)
    assert any(parameter.grad is not None for parameter in model.layers[0].parameters())
    assert any(parameter.grad is not None for parameter in model.layers[1].parameters())
