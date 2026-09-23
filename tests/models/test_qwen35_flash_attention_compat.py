# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

from types import SimpleNamespace
from unittest import mock

import torch
from transformers.integrations import flash_attention
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from verl.models.transformers import monkey_patch


def test_flash_attention_accepts_missing_attention_sink():
    previous = ALL_ATTENTION_FUNCTIONS.get_interface("flash_attention_2", None)
    previous_patched = monkey_patch._FLASH_ATTENTION_NONE_S_AUX_PATCHED
    monkey_patch._FLASH_ATTENTION_NONE_S_AUX_PATCHED = False

    query = torch.zeros(1, 4, 3, 8, dtype=torch.bfloat16)
    module = SimpleNamespace(
        is_causal=True,
        config=SimpleNamespace(_attn_implementation="flash_attention_2"),
        layer_idx=0,
    )

    def fake_low_level(query, key, value, attention_mask, **kwargs):
        assert kwargs["s_aux"] is None
        return torch.zeros_like(query)

    try:
        with mock.patch.object(flash_attention, "_flash_attention_forward", side_effect=fake_low_level):
            monkey_patch.patch_flash_attention_none_s_aux()
            interface = ALL_ATTENTION_FUNCTIONS.get_interface("flash_attention_2", None)
            output, weights = interface(
                module,
                query,
                query,
                query,
                attention_mask=None,
                position_ids=torch.arange(3).unsqueeze(0),
            )

        assert output.shape == (1, 3, 4, 8)
        assert weights is None
    finally:
        ALL_ATTENTION_FUNCTIONS["flash_attention_2"] = previous
        monkey_patch._FLASH_ATTENTION_NONE_S_AUX_PATCHED = previous_patched
