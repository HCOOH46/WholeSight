# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import inspect
import logging
import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5CausalLMOutputWithPast,
    Qwen3_5ForConditionalGeneration,
    apply_mask_to_padding_states,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_PACKED_LINEAR_AUDIT_LOGGED = False


def _get_text_position_ids(position_ids):
    if position_ids is None:
        return None
    if position_ids.ndim == 3 and position_ids.shape[0] == 4:
        return position_ids[0]
    if position_ids.ndim == 2:
        return position_ids
    if position_ids.ndim == 1:
        return position_ids.unsqueeze(0)
    raise RuntimeError(f"Unsupported Qwen3.5 position_ids shape: {tuple(position_ids.shape)}")


def build_packed_linear_metadata(position_ids, batch_size: int, sequence_length: int):
    """Infer packed trajectory boundaries from the Qwen3.5 text position channel."""

    text_position_ids = _get_text_position_ids(position_ids)
    if text_position_ids is None or batch_size != 1:
        return None, None, None
    if text_position_ids.shape != (batch_size, sequence_length):
        raise RuntimeError(
            "Qwen3.5 text position_ids do not match hidden states: "
            f"positions={tuple(text_position_ids.shape)}, hidden={(batch_size, sequence_length)}"
        )

    starts = torch.nonzero(text_position_ids[0] == 0, as_tuple=False).flatten().to(torch.long)
    if starts.numel() == 0 or starts[0].item() != 0:
        raise RuntimeError("Qwen3.5 packed text position_ids must start at zero")

    cu_seqlens = torch.cat((starts, starts.new_tensor([sequence_length]))).contiguous()
    if torch.any(cu_seqlens[1:] <= cu_seqlens[:-1]):
        raise RuntimeError("Qwen3.5 packed trajectory boundaries must be strictly increasing")

    for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=True):
        expected = torch.arange(end - start, dtype=text_position_ids.dtype, device=text_position_ids.device)
        if not torch.equal(text_position_ids[0, start:end], expected):
            raise RuntimeError(
                "Malformed Qwen3.5 packed text position_ids: every trajectory must be an exact arange from zero"
            )

    lengths = cu_seqlens.diff()
    seq_idx = torch.repeat_interleave(
        torch.arange(lengths.numel(), dtype=torch.int32, device=text_position_ids.device), lengths
    ).unsqueeze(0)
    return seq_idx.contiguous(), cu_seqlens.to(torch.long).contiguous(), cu_seqlens.cpu().to(torch.long).contiguous()


def validate_packed_linear_metadata(position_ids, input_ids, seq_idx, cu_seqlens, cu_seqlens_cpu):
    """Cross-check authoritative nested offsets against position-id resets."""

    if any(item is None for item in (seq_idx, cu_seqlens, cu_seqlens_cpu)):
        if not all(item is None for item in (seq_idx, cu_seqlens, cu_seqlens_cpu)):
            raise RuntimeError("Packed linear-attention metadata must be provided as a complete set")
        return 1

    if input_ids.shape[0] != 1:
        raise RuntimeError("Packed Qwen3.5 linear attention requires flattened batch_size=1")
    if seq_idx.shape != input_ids.shape or seq_idx.dtype != torch.int32 or not seq_idx.is_contiguous():
        raise RuntimeError("linear_seq_idx must be contiguous int32 with shape [1, total_tokens]")
    if cu_seqlens.ndim != 1 or cu_seqlens.dtype != torch.long or not cu_seqlens.is_contiguous():
        raise RuntimeError("linear_cu_seqlens must be contiguous CUDA/accelerator int64 [num_trajectories+1]")
    if cu_seqlens_cpu.device.type != "cpu" or cu_seqlens_cpu.dtype != torch.long:
        raise RuntimeError("linear_cu_seqlens_cpu must be a CPU int64 tensor")
    if cu_seqlens[0].item() != 0 or cu_seqlens[-1].item() != input_ids.shape[1]:
        raise RuntimeError("linear_cu_seqlens must start at 0 and end at total_tokens")
    if torch.any(cu_seqlens[1:] <= cu_seqlens[:-1]):
        raise RuntimeError("linear_cu_seqlens must be strictly increasing")
    if not torch.equal(cu_seqlens.cpu(), cu_seqlens_cpu):
        raise RuntimeError("CPU and accelerator linear_cu_seqlens disagree")

    expected_seq_idx = torch.repeat_interleave(
        torch.arange(cu_seqlens.numel() - 1, dtype=torch.int32, device=cu_seqlens.device), cu_seqlens.diff()
    ).unsqueeze(0)
    if not torch.equal(seq_idx, expected_seq_idx):
        raise RuntimeError("linear_seq_idx disagrees with linear_cu_seqlens")

    text_position_ids = _get_text_position_ids(position_ids)
    if text_position_ids is None or text_position_ids.shape != input_ids.shape:
        raise RuntimeError("Packed Qwen3.5 training requires text position ids matching flattened input_ids")
    for start, end in zip(cu_seqlens_cpu[:-1].tolist(), cu_seqlens_cpu[1:].tolist(), strict=True):
        expected = torch.arange(end - start, dtype=text_position_ids.dtype, device=text_position_ids.device)
        if not torch.equal(text_position_ids[0, start:end], expected):
            raise RuntimeError("Nested offsets disagree with Qwen3.5 text position-id trajectory resets")
    return cu_seqlens.numel() - 1


def audit_packed_linear_attention(position_ids, input_ids, seq_idx, cu_seqlens, cu_seqlens_cpu):
    global _PACKED_LINEAR_AUDIT_LOGGED
    trajectory_count = validate_packed_linear_metadata(
        position_ids, input_ids, seq_idx, cu_seqlens, cu_seqlens_cpu
    )

    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5GatedDeltaNet

    reset_enabled = getattr(Qwen3_5DecoderLayer, "_verl_packed_linear_reset_enabled", False) and getattr(
        Qwen3_5GatedDeltaNet, "_verl_packed_linear_reset_enabled", False
    )
    if trajectory_count > 1 and not reset_enabled:
        raise RuntimeError(
            "Packed Qwen3.5 microbatch contains multiple trajectories but linear-attention state reset is disabled"
        )
    if not _PACKED_LINEAR_AUDIT_LOGGED:
        print(
            "[Qwen3.5 packed-linear audit] "
            f"trajectories={trajectory_count} tokens={input_ids.shape[1]} reset_enabled={reset_enabled}"
        )
        _PACKED_LINEAR_AUDIT_LOGGED = True


def _run_segmented_causal_conv(module, mixed_qkv, cu_seqlens_cpu):
    outputs = []
    for start, end in zip(cu_seqlens_cpu[:-1].tolist(), cu_seqlens_cpu[1:].tolist(), strict=True):
        segment = mixed_qkv[:, :, start:end]
        outputs.append(F.silu(module.conv1d(segment)[:, :, : end - start]))
    return torch.cat(outputs, dim=-1)


def _run_segmented_gated_delta(module, query, key, value, g, beta, cu_seqlens_cpu):
    outputs = []
    for start, end in zip(cu_seqlens_cpu[:-1].tolist(), cu_seqlens_cpu[1:].tolist(), strict=True):
        output, _ = module.chunk_gated_delta_rule(
            query[:, start:end],
            key[:, start:end],
            value[:, start:end],
            g=g[:, start:end],
            beta=beta[:, start:end],
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
        )
        outputs.append(output)
    return torch.cat(outputs, dim=1), None


def qwen3_5_decoder_layer_forward(
    self,
    hidden_states,
    position_embeddings,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    linear_seq_idx=None,
    linear_cu_seqlens=None,
    linear_cu_seqlens_cpu=None,
    **kwargs,
):
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    block_type = getattr(self, "block_type", getattr(self, "layer_type", None))
    if block_type not in {"linear_attention", "full_attention"}:
        raise RuntimeError(
            "Qwen3.5 decoder layer exposes neither a supported block_type nor layer_type"
        )

    if block_type == "linear_attention":
        hidden_states = self.linear_attn(
            hidden_states=hidden_states,
            cache_params=past_key_values,
            attention_mask=attention_mask,
            linear_seq_idx=linear_seq_idx,
            linear_cu_seqlens=linear_cu_seqlens,
            linear_cu_seqlens_cpu=linear_cu_seqlens_cpu,
        )
    elif block_type == "full_attention":
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            position_embeddings=position_embeddings,
            **kwargs,
        )

    hidden_states = residual + hidden_states
    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    return residual + hidden_states


def qwen3_5_gated_delta_net_forward(
    self,
    hidden_states,
    cache_params=None,
    attention_mask=None,
    linear_seq_idx=None,
    linear_cu_seqlens=None,
    linear_cu_seqlens_cpu=None,
):
    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
    batch_size, seq_len, _ = hidden_states.shape
    packed = linear_cu_seqlens is not None and linear_cu_seqlens.numel() > 2

    if packed and cache_params is not None:
        raise RuntimeError("Packed Qwen3.5 linear attention is incompatible with recurrent generation cache")
    if packed and batch_size != 1:
        raise RuntimeError("Packed Qwen3.5 linear attention requires flattened batch_size=1")

    use_precomputed_states = (
        cache_params is not None and cache_params.has_previous_state(self.layer_idx) and seq_len == 1
    )
    if use_precomputed_states:
        conv_state = cache_params.layers[self.layer_idx].conv_states
        recurrent_state = cache_params.layers[self.layer_idx].recurrent_states

    mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
    z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
    b = self.in_proj_b(hidden_states)
    a = self.in_proj_a(hidden_states)

    if use_precomputed_states:
        mixed_qkv = self.causal_conv1d_update(
            mixed_qkv,
            conv_state,
            self.conv1d.weight.squeeze(1),
            self.conv1d.bias,
            self.activation,
        )
    else:
        if cache_params is not None:
            conv_state = F.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))
            conv_state = cache_params.update_conv_state(conv_state, self.layer_idx)
        if self.causal_conv1d_fn is not None:
            mixed_qkv = self.causal_conv1d_fn(
                x=mixed_qkv,
                weight=self.conv1d.weight.squeeze(1),
                bias=self.conv1d.bias,
                activation=self.activation,
                seq_idx=linear_seq_idx if packed else None,
            )
        elif packed:
            mixed_qkv = _run_segmented_causal_conv(self, mixed_qkv, linear_cu_seqlens_cpu)
        else:
            mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)
    beta = b.sigmoid()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

    if self.num_v_heads // self.num_k_heads > 1:
        query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

    if not use_precomputed_states:
        supports_varlen = "cu_seqlens" in inspect.signature(self.chunk_gated_delta_rule).parameters
        if packed and supports_varlen:
            core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=linear_cu_seqlens,
                cu_seqlens_cpu=linear_cu_seqlens_cpu,
            )
        elif packed:
            core_attn_out, last_recurrent_state = _run_segmented_gated_delta(
                self, query, key, value, g, beta, linear_cu_seqlens_cpu
            )
        else:
            core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
            )
    else:
        core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            output_final_state=cache_params is not None,
            use_qk_l2norm_in_kernel=True,
        )

    if cache_params is not None:
        cache_params.update_recurrent_state(last_recurrent_state, self.layer_idx)

    core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
    z = z.reshape(-1, self.head_v_dim)
    core_attn_out = self.norm(core_attn_out, z).reshape(batch_size, seq_len, -1)
    return self.out_proj(core_attn_out)


def fast_pos_embed_interpolate(self, grid_thw):
    grid_thw_list = grid_thw.tolist()
    grid_ts = [row[0] for row in grid_thw_list]
    grid_hs = [row[1] for row in grid_thw_list]
    grid_ws = [row[2] for row in grid_thw_list]
    # Modification: # Get device from grid_thw to avoid self.pos_embed being on CPU when FSDP2 enables cpu_offload
    device = grid_thw.device

    idx_list = [[] for _ in range(4)]
    weight_list = [[] for _ in range(4)]

    for t, h, w in grid_thw_list:
        h_idxs = torch.linspace(0, self.num_grid_per_side - 1, h)
        w_idxs = torch.linspace(0, self.num_grid_per_side - 1, w)

        h_idxs_floor = h_idxs.int()
        w_idxs_floor = w_idxs.int()
        h_idxs_ceil = (h_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)
        w_idxs_ceil = (w_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)

        dh = h_idxs - h_idxs_floor
        dw = w_idxs - w_idxs_floor

        base_h = h_idxs_floor * self.num_grid_per_side
        base_h_ceil = h_idxs_ceil * self.num_grid_per_side

        indices = [
            (base_h[None].T + w_idxs_floor[None]).flatten(),
            (base_h[None].T + w_idxs_ceil[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
        ]

        weights = [
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]

        for i in range(4):
            idx_list[i].extend(indices[i].tolist())
            weight_list[i].extend(weights[i].tolist())

    idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=device)
    weight_tensor = torch.tensor(weight_list, dtype=self.pos_embed.weight.dtype, device=device)
    pos_embeds = self.pos_embed(idx_tensor).to(device) * weight_tensor[:, :, None]
    patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

    patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws, strict=False)])

    patch_pos_embeds_permute = []
    merge_size = self.config.spatial_merge_size
    for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws, strict=False):
        pos_embed = pos_embed.repeat(t, 1)
        pos_embed = (
            pos_embed.view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
            .permute(0, 1, 3, 2, 4, 5)
            .flatten(0, 4)
        )
        patch_pos_embeds_permute.append(pos_embed)
    patch_pos_embeds = torch.cat(patch_pos_embeds_permute)
    return patch_pos_embeds


def _get_input_embeds(
    model: "Qwen3_5CausalLMOutputWithPast",
    input_ids: torch.LongTensor,
    attention_mask: Optional[torch.Tensor] = None,
    pixel_values: Optional[torch.FloatTensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
):
    inputs_embeds = model.get_input_embeddings()(input_ids)
    if pixel_values is not None:
        pixel_values = pixel_values.type(model.visual.dtype)
        image_embeds = model.visual(pixel_values, grid_thw=image_grid_thw).pooler_output
        n_image_tokens = (input_ids == model.config.image_token_id).sum().item()
        n_image_features = image_embeds.shape[0]
        if n_image_tokens != n_image_features:
            raise ValueError(
                f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
            )

        mask = input_ids == model.config.image_token_id
        mask_unsqueezed = mask.unsqueeze(-1)
        mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
        image_mask = mask_expanded.to(inputs_embeds.device)

        image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

    if pixel_values_videos is not None:
        pixel_values_videos = pixel_values_videos.type(model.visual.dtype)
        video_embeds = model.visual(pixel_values_videos, grid_thw=video_grid_thw).pooler_output
        n_video_tokens = (input_ids == model.config.video_token_id).sum().item()
        n_video_features = video_embeds.shape[0]
        if n_video_tokens != n_video_features:
            raise ValueError(
                f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
            )

        mask = input_ids == model.config.video_token_id
        mask_unsqueezed = mask.unsqueeze(-1)
        mask_expanded = mask_unsqueezed.expand_as(inputs_embeds)
        video_mask = mask_expanded.to(inputs_embeds.device)

        video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

    if pixel_values is None and pixel_values_videos is None:
        config = model.config.vision_config
        patch_dim = config.in_channels * config.temporal_patch_size * config.patch_size**2
        pixel_values = torch.zeros((16, patch_dim), dtype=inputs_embeds.dtype, device=inputs_embeds.device)
        image_grid_thw = torch.tensor([[1, 4, 4]], dtype=torch.long, device=inputs_embeds.device)
        image_embeds = model.visual(pixel_values, grid_thw=image_grid_thw).pooler_output
        inputs_embeds = inputs_embeds + 0.0 * image_embeds.mean()

    if attention_mask is not None:
        attention_mask = attention_mask.to(inputs_embeds.device)

    return {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}


def qwen3_5_base_forward(
    self: "Qwen3_5ForConditionalGeneration",
    input_ids: torch.LongTensor,
    attention_mask: Optional[torch.Tensor] = None,
    pixel_values: Optional[torch.FloatTensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    **kwargs,
):
    linear_seq_idx = kwargs.pop("linear_seq_idx", None)
    linear_cu_seqlens = kwargs.pop("linear_cu_seqlens", None)
    linear_cu_seqlens_cpu = kwargs.pop("linear_cu_seqlens_cpu", None)
    if (
        linear_cu_seqlens_cpu is None
        and linear_seq_idx is not None
        and linear_cu_seqlens is not None
    ):
        # FSDP moves every tensor argument to its compute device in pre-forward.
        # Materialize the CPU copy only after crossing the FSDP boundary.
        linear_cu_seqlens_cpu = linear_cu_seqlens.to(device="cpu", dtype=torch.long).contiguous()
    if all(item is None for item in (linear_seq_idx, linear_cu_seqlens, linear_cu_seqlens_cpu)):
        linear_seq_idx, linear_cu_seqlens, linear_cu_seqlens_cpu = build_packed_linear_metadata(
            kwargs.get("position_ids"), input_ids.shape[0], input_ids.shape[1]
        )

    audit_packed_linear_attention(
        kwargs.get("position_ids"),
        input_ids,
        linear_seq_idx,
        linear_cu_seqlens,
        linear_cu_seqlens_cpu,
    )
    kwargs.update(
        linear_seq_idx=linear_seq_idx,
        linear_cu_seqlens=linear_cu_seqlens,
        linear_cu_seqlens_cpu=linear_cu_seqlens_cpu,
    )

    input_kwargs = _get_input_embeds(
        self, input_ids, attention_mask, pixel_values, pixel_values_videos, image_grid_thw, video_grid_thw
    )  # avoid lora module having multiple keyword arguments
    kwargs.update(input_kwargs)
    return self.language_model(
        input_ids=None,
        **kwargs,
    )


@dataclass
class Qwen3_5CausalLMOutputForPPO(Qwen3_5CausalLMOutputWithPast):
    log_probs: Optional[torch.FloatTensor] = None
    entropy: Optional[torch.FloatTensor] = None


def forward_with_normal_backend(
    self: "Qwen3_5ForConditionalGeneration",
    input_ids: torch.LongTensor = None,
    labels: Optional[torch.LongTensor] = None,
    temperature: float = 1.0,
    **kwargs,
) -> "Qwen3_5CausalLMOutputForPPO":
    outputs = self.model(input_ids, **kwargs)
    hidden_states = outputs[0]
    logits = self.lm_head(hidden_states)
    return Qwen3_5CausalLMOutputForPPO(
        logits=logits,
        hidden_states=outputs.hidden_states,
    )


def forward_with_torch_backend(
    self: "Qwen3_5ForConditionalGeneration",
    input_ids: torch.LongTensor = None,
    labels: Optional[torch.LongTensor] = None,
    temperature: float = 1.0,
    shift_labels: Optional[torch.LongTensor] = None,
    **kwargs,
) -> "Qwen3_5CausalLMOutputForPPO":
    from verl.utils.experimental.torch_functional import FusedLinearForPPO

    outputs = self.model(input_ids, **kwargs)
    hidden_states = outputs[0]

    # See `dense_common.forward_with_torch_backend` for the `shift_labels`
    # rationale (issue #6068).
    if shift_labels is not None:
        rolled_labels = shift_labels
    elif labels is not None:
        rolled_labels = torch.roll(labels, shifts=-1, dims=-1)
    elif input_ids is not None:
        rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)
    else:
        raise RuntimeError("To use forward_with_torch_backend, either labels or input_ids must be provided.")

    fused_linear_for_ppo = FusedLinearForPPO()
    log_probs, entropy = fused_linear_for_ppo.forward(
        hidden_states=hidden_states,
        vocab_weights=self.lm_head.weight,
        input_ids=rolled_labels,
        temperature=temperature,
    )
    return Qwen3_5CausalLMOutputForPPO(
        log_probs=log_probs,
        entropy=entropy,
        hidden_states=outputs.hidden_states,
    )


def forward_with_triton_backend(
    self: "Qwen3_5ForConditionalGeneration",
    input_ids: torch.LongTensor = None,
    labels: Optional[torch.LongTensor] = None,
    temperature: float = 1.0,
    shift_labels: Optional[torch.LongTensor] = None,
    **kwargs,
) -> "Qwen3_5CausalLMOutputForPPO":
    from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy

    outputs = self.model(input_ids, **kwargs)
    hidden_states = outputs[0]

    # See `dense_common.forward_with_torch_backend` for the `shift_labels`
    # rationale (issue #6068).
    if shift_labels is not None:
        rolled_labels = shift_labels
    elif labels is not None:
        rolled_labels = torch.roll(labels, shifts=-1, dims=-1)
    elif input_ids is not None:
        rolled_labels = torch.roll(input_ids, shifts=-1, dims=-1)
    else:
        raise RuntimeError("To use forward_with_triton_backend, either labels or input_ids must be provided.")

    log_probs, entropy = linear_cross_entropy(
        hidden_states,
        self.lm_head.weight,
        rolled_labels,
        temperature,
        "none",
    )
    return Qwen3_5CausalLMOutputForPPO(
        log_probs=log_probs,
        entropy=entropy,
        hidden_states=outputs.hidden_states,
    )
