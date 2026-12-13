# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2025 ModelBest Inc. and/or its affiliates

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Multi-turn SFT dataset that supports training on conversation data with multiple turns
"""

import ast
import json
import logging
import os
import re
from functools import wraps
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, ListConfig
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

from verl.models.transformers.qwen2_vl import get_rope_index
from verl.utils import hf_tokenizer
from verl.utils.chat_template import apply_chat_template, extract_system_prompt_and_generation
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.dataset.vision_utils import process_image, process_video
from verl.utils.dataset.wsi_fulltrace_contract import fulltrace_chat_template
from verl.utils.fs import copy_local_path_from_hdfs
from verl.utils.py_functional import convert_nested_value_to_list_recursive

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def once(func):
    """Decorator to ensure a function runs only once. Subsequent calls do nothing."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        if not hasattr(wrapper, "called"):
            wrapper.called = True
            return func(*args, **kwargs)

    return wrapper


@once
def print_assembled_message(tokenizer, message_list, input_ids, loss_mask, attn_mask, tools):
    """
    Print the message after applying the chat template
    """

    tokenized = tokenizer.apply_chat_template(message_list, add_generation_prompt=False, tokenize=False, tools=tools)
    sep = "\n\n"
    str = f"tokenized entire message:\n{tokenized}"
    str += sep
    decoded_ids = input_ids.tolist() if hasattr(input_ids, "tolist") else input_ids
    str += f"tokenized seperately    :\n{tokenizer.decode(decoded_ids)}"

    logger.debug(str)


def _resolve_supervised_local_path(path: str) -> str:
    """Optionally remap one externally configured path prefix."""
    if not isinstance(path, str):
        return path
    src = os.environ.get("SFT_PATH_PREFIX_FROM", "")
    dst = os.environ.get("SFT_PATH_PREFIX_TO", "")
    if src and dst and path.startswith(src) and not os.path.exists(path):
        mapped = dst + path[len(src) :]
        if os.path.exists(mapped):
            return mapped
    return path


def _parse_parquet_list(value: Any) -> Any:
    """Structured and JSON-encoded trajectory columns are both used in Parquet."""
    if isinstance(value, str):
        value = json.loads(value)
    return convert_nested_value_to_list_recursive(value)


def _maybe_parse_content_blocks(content: Any) -> Any:
    """Recover HF content blocks if pyarrow returned them as a string repr."""
    if not isinstance(content, str):
        return content
    stripped = content.strip()
    if not (stripped.startswith("[") and ("'type'" in stripped or '"type"' in stripped)):
        return content
    try:
        parsed = json.loads(stripped)
    except Exception:
        try:
            parsed = ast.literal_eval(stripped)
        except Exception:
            return content
    return parsed if isinstance(parsed, list) else content

def _normalize_qwen_tool_calls(message: dict[str, Any]) -> None:
    """Parse parquet-friendly tool_calls strings before Qwen chat templating."""
    tool_calls = message.get("tool_calls")
    if tool_calls is None:
        return
    if isinstance(tool_calls, np.ndarray):
        tool_calls = tool_calls.tolist()
    if isinstance(tool_calls, str):
        text = tool_calls.strip()
        if not text:
            message.pop("tool_calls", None)
            return
        try:
            tool_calls = json.loads(text)
        except Exception:
            try:
                tool_calls = ast.literal_eval(text)
            except Exception as exc:
                raise ValueError(f"invalid assistant tool_calls string: {text[:200]}") from exc
    if isinstance(tool_calls, dict):
        tool_calls = [tool_calls]
    if not isinstance(tool_calls, list):
        raise ValueError(f"assistant tool_calls must be a list/dict/string, got {type(tool_calls).__name__}")
    normalized = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        call = convert_nested_value_to_list_recursive(call)
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                fn["arguments"] = json.loads(args)
            except Exception:
                try:
                    fn["arguments"] = ast.literal_eval(args)
                except Exception:
                    fn["arguments"] = {"raw_arguments": args}
        normalized.append({"type": call.get("type", "function"), "function": fn})
    if normalized:
        message["tool_calls"] = normalized
    else:
        message.pop("tool_calls", None)

def _clean_hf_content_block(block: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in block.items() if v is not None}


def _normalize_chat_template_ids(value) -> list[int]:
    if isinstance(value, dict):
        value = value["input_ids"]
    if isinstance(value, torch.Tensor):
        value = value.squeeze(0).tolist()
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    return list(value)


_SUPERVISED_TOOL_NAMES = {
    "supervised_run",
    "supervised_status",
    "supervised_global_map",
    "supervised_roi_candidates",
    "supervised_inspect_roi",
    "supervised_evidence_pack",
}


def _supervised_tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def _supervised_runtime_tools_schema() -> list[dict[str, Any]]:
    """Return the narrow tool schema used by SUPERVISED WSI SFT/runtime.

    PyArrow stores a list of heterogeneous tool schemas as one unioned struct, so
    absent properties can reappear as null fields after reading parquet. Qwen chat
    templates then see a noisy schema. The training dataset normalizes known
    SUPERVISED rows here before tokenization.
    """
    return [
        _supervised_tool(
            "supervised_run",
            "Run SUPERVISED preprocessing for one WSI case.",
            {
                "slide_id": {"type": "string"},
                "task": {"type": "string", "enum": ["seg", "coords", "patch_feat", "slide_feat", "all"]},
            },
            ["slide_id", "task"],
        ),
        _supervised_tool(
            "supervised_status",
            "Inspect SUPERVISED run state and stage errors.",
            {"slide_id": {"type": "string"}},
            ["slide_id"],
        ),
        _supervised_tool(
            "supervised_global_map",
            "Return whole-slide thumbnail and tissue-grid context.",
            {
                "slide_id": {"type": "string"},
                "grid_size": {"type": "integer"},
                "thumbnail_size": {"type": "integer"},
            },
            ["slide_id"],
        ),
        _supervised_tool(
            "supervised_roi_candidates",
            "Return task-aware ROI candidates after global map review.",
            {
                "slide_id": {"type": "string"},
                "query_text": {"type": "string"},
                "max_rois": {"type": "integer"},
                "candidate_pool": {"type": "integer"},
                "exclude_visited": {"type": "boolean"},
                "groups": {"type": "array", "items": {"type": "string"}},
                "max_images_per_group": {"type": "integer"},
            },
            ["slide_id"],
        ),
        _supervised_tool(
            "supervised_inspect_roi",
            "Inspect one concrete ROI by roi_id or level-0 bbox.",
            {
                "slide_id": {"type": "string"},
                "roi_id": {"type": "string"},
                "bbox": {"type": "string"},
                "size": {"type": "integer"},
            },
            ["slide_id"],
        ),
        _supervised_tool(
            "supervised_evidence_pack",
            "Export a compact evidence pack for audit.",
            {"slide_id": {"type": "string"}, "max_rois": {"type": "integer"}},
            ["slide_id"],
        ),
    ]


def _tool_function_name(tool: Any) -> str | None:
    if not isinstance(tool, dict):
        return None
    function = tool.get("function")
    if isinstance(function, dict):
        name = function.get("name")
        return name if isinstance(name, str) else None
    return None


def _normalize_supervised_tools_schema(tools: Any) -> Any:
    if not isinstance(tools, list) or not tools:
        return tools
    names = {_tool_function_name(tool) for tool in tools}
    names.discard(None)
    if "supervised_run" in names and names.issubset(_SUPERVISED_TOOL_NAMES):
        return _supervised_runtime_tools_schema()
    return tools


class MultiTurnSFTDataset(Dataset):
    """
    Dataset for multi-turn conversations where each assistant response should be trained

    Args:
        data_files (str or list): Path(s) to Parquet file(s).
        tokenizer (PreTrainedTokenizer): For the tokenization of text to token IDs.
        config (DictConfig): Options like cache_dir, prompt_key, max_prompt_length, truncation, etc.
        processor (ProcessorMixin, optional): Multimodal preprocessor for images/videos.
        max_samples (int, optional): Limit the number of samples. Defaults to -1 (use all).
    """

    def __init__(
        self,
        parquet_files: str | list[str],
        tokenizer: PreTrainedTokenizer,
        config: DictConfig,
        processor: Optional[ProcessorMixin] = None,
        max_samples: int = -1,
    ):
        # Set defaults and extract parameters from config if provided
        config = config or {}
        self.pad_mode = config.get("pad_mode", "right")
        assert self.pad_mode in ["right", "no_padding"], (
            f"Expect pad_mode to be 'right' or 'no_padding'. Got {self.pad_mode}"
        )
        self.truncation = config.get("truncation", "error")
        # for right padding
        self.max_length = config.get("max_length", 1024)
        # Get messages_key from the new multiturn config structure
        self.messages_key = config.get("messages_key", "messages")
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.image_patch_size = config.get(
            "image_patch_size", processor.image_processor.patch_size if processor else None
        )
        self.image_min_pixels = config.get("image_min_pixels", None)
        self.image_max_pixels = config.get("image_max_pixels", None)
        self.tools_key = config.get("tools_key", "tools")
        self.enable_thinking_key = config.get("enable_thinking_key", "enable_thinking")
        self.enable_thinking_default = config.get("enable_thinking_default", None)
        self.apply_chat_template_kwargs = config.get("apply_chat_template_kwargs", {})
        self.shuffle = config.get("shuffle", False)
        self.seed = config.get("seed")
        self.max_samples = max_samples
        self.ignore_input_ids_mismatch = config.get("ignore_input_ids_mismatch", False)
        assert self.truncation in ["error", "left", "right"]

        if not isinstance(parquet_files, list | ListConfig):
            parquet_files = [parquet_files]

        self.parquet_files = parquet_files
        if isinstance(tokenizer, str):
            tokenizer = hf_tokenizer(tokenizer)
        self.tokenizer: PreTrainedTokenizer = tokenizer
        self.processor = processor
        if config.get("wsi_fulltrace", False):
            template = getattr(processor, "chat_template", None) or tokenizer.chat_template
            self.apply_chat_template_kwargs = dict(self.apply_chat_template_kwargs)
            self.apply_chat_template_kwargs["chat_template"] = fulltrace_chat_template(template)

        self._download()
        self._read_files_and_process()

    def _download(self):
        for i, parquet_file in enumerate(self.parquet_files):
            self.parquet_files[i] = copy_local_path_from_hdfs(parquet_file, verbose=True)

    def _read_files_and_process(self):
        def series_to_item(ls):
            import numpy
            import pandas

            while isinstance(ls, pandas.core.series.Series | numpy.ndarray) and len(ls) == 1:
                ls = ls[0]
            return ls

        dataframes = []
        for parquet_file in self.parquet_files:
            # default loader loads some list as np.ndarray, which fails the tokenizer
            dataframe = pd.read_parquet(parquet_file, dtype_backend="pyarrow")
            dataframes.append(dataframe)
        self.dataframe = pd.concat(dataframes)

        total = len(self.dataframe)
        print(f"dataset len: {len(self.dataframe)}")

        if self.max_samples > 0 and self.max_samples < total:
            if self.shuffle:
                rngs_args = (self.seed,) if self.seed is not None else ()
                rng = np.random.default_rng(*rngs_args)
                indices = rng.choice(total, size=self.max_samples, replace=False)
            else:
                indices = np.arange(self.max_samples)
            self.dataframe = self.dataframe.iloc[indices.tolist()]
            print(f"selected {self.max_samples} random samples out of {total}")

        # Extract messages list from dataframe
        self.messages = self.dataframe[self.messages_key].apply(_parse_parquet_list).tolist()

        # Extract tools list from dataframe
        if self.tools_key in self.dataframe.columns:
            self.tools = (
                self.dataframe[self.tools_key]
                .apply(_parse_parquet_list)
                .apply(_normalize_supervised_tools_schema)
                .tolist()
            )
        else:
            self.tools = None
        # Extract enable_thinking list from dataframe
        if self.enable_thinking_key in self.dataframe.columns:
            self.enable_thinking = self.dataframe[self.enable_thinking_key].tolist()
        else:
            self.enable_thinking = None

        # system prompt: <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n
        # generation prompt: <|im_start|>assistant\n
        self.system_prompt, self.generation_prompt = extract_system_prompt_and_generation(
            self.tokenizer, **self.apply_chat_template_kwargs
        )

    def __len__(self):
        return len(self.messages)

    def _process_single_message(
        self,
        index: int,
        message: dict[str, Any],
        full_message: list,
        tools: Optional[list[dict[str, Any]]] = None,
        enable_thinking: Optional[bool] = None,
    ) -> tuple[list[int], list[int], list[int]]:
        """
        Process a single message and return its tokenized representation.

        Args:
            index: turn index in the conversation
            message: A single message dictionary
            images: List of images to be used
            videos: List of videos to be used
            tools: List of tools to be used
            enable_thinking: Whether to enable thinking mode

        Returns:
            Tuple of (input_ids, loss_mask, attention_mask, dict[str, torch.Tensor])
        """
        processor = self.processor if self.processor is not None else self.tokenizer
        apply_chat_template_kwargs = {**self.apply_chat_template_kwargs}
        if enable_thinking is not None:
            apply_chat_template_kwargs["enable_thinking"] = enable_thinking

        inputs = apply_chat_template(
            processor,
            messages=[message],
            tools=tools,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **apply_chat_template_kwargs,
        )

        inputs = dict(inputs)
        input_ids = inputs.pop("input_ids")[0]
        attention_mask = inputs.pop("attention_mask")[0]

        # remove system prompt if exists
        if index != 0 and message["role"] != "system":
            input_ids = input_ids[len(self.system_prompt) :]
            attention_mask = attention_mask[len(self.system_prompt) :]

        if message["role"] == "assistant":
            loss_mask = torch.ones_like(attention_mask)
            # mask out generation prompt if assistant message
            loss_mask[: len(self.generation_prompt)] = 0
        else:
            loss_mask = torch.zeros_like(attention_mask)

        return input_ids, loss_mask, attention_mask, inputs

    def _build_messages(self, example: dict):
        """Build processor-ready messages.

        Supports both official verl style (<image>/<video> placeholders plus images/videos
        columns) and HuggingFace-style multimodal message blocks where
        message["content"] is a list containing {"type": "image", "image": path}.
        """
        messages: list = convert_nested_value_to_list_recursive(example[self.messages_key])
        images = convert_nested_value_to_list_recursive(example[self.image_key]) if self.image_key in example else []
        videos = convert_nested_value_to_list_recursive(example[self.video_key]) if self.video_key in example else []

        image_offset, video_offset = 0, 0
        for message in messages:
            _normalize_qwen_tool_calls(message)
            message["content"] = _maybe_parse_content_blocks(message["content"])
            content = message["content"]

            if isinstance(content, list):
                content_list = []
                for raw_block in content:
                    if not isinstance(raw_block, dict):
                        content_list.append({"type": "text", "text": str(raw_block)})
                        continue
                    block = _clean_hf_content_block(raw_block)
                    block_type = block.get("type")
                    if block_type == "text":
                        text = block.get("text", "")
                        if text:
                            content_list.append({"type": "text", "text": text})
                    elif block_type == "image":
                        assert self.processor is not None, "processor is needed to process image blocks"
                        image_ref = dict(block)
                        if isinstance(image_ref.get("image"), str):
                            image_ref["image"] = _resolve_supervised_local_path(image_ref["image"])
                        if self.image_min_pixels is not None and "min_pixels" not in image_ref:
                            image_ref["min_pixels"] = int(self.image_min_pixels)
                        if self.image_max_pixels is not None and "max_pixels" not in image_ref:
                            image_ref["max_pixels"] = int(self.image_max_pixels)
                        image = process_image(image_ref, image_patch_size=self.image_patch_size)
                        content_list.append({"type": "image", "image": image})
                    elif block_type == "video":
                        assert self.processor is not None, "processor is needed to process video blocks"
                        video_ref = dict(block)
                        if isinstance(video_ref.get("video"), str):
                            video_ref["video"] = _resolve_supervised_local_path(video_ref["video"])
                        video = process_video(video_ref, image_patch_size=self.image_patch_size)
                        content_list.append({"type": "video", "video": video})
                    else:
                        text = block.get("text")
                        if text is not None:
                            content_list.append({"type": "text", "text": str(text)})
                message["content"] = content_list
                continue

            if not isinstance(content, str):
                continue

            if self.image_key not in example and self.video_key not in example:
                if self.processor is not None:
                    message["content"] = [{"type": "text", "text": content}]
                continue
            assert self.processor is not None, "processor is needed to process image and video"

            content_list = []
            segments = re.split("(<image>|<video>)", content)
            segments = [item for item in segments if item != ""]
            for segment in segments:
                if segment == "<image>":
                    image_ref = images[image_offset]
                    if isinstance(image_ref, dict):
                        image_ref = dict(image_ref)
                        if isinstance(image_ref.get("image"), str):
                            image_ref["image"] = _resolve_supervised_local_path(image_ref["image"])
                        if self.image_min_pixels is not None and "min_pixels" not in image_ref:
                            image_ref["min_pixels"] = int(self.image_min_pixels)
                        if self.image_max_pixels is not None and "max_pixels" not in image_ref:
                            image_ref["max_pixels"] = int(self.image_max_pixels)
                    image = process_image(image_ref, image_patch_size=self.image_patch_size)
                    content_list.append({"type": "image", "image": image})
                    image_offset += 1
                elif segment == "<video>":
                    video_ref = videos[video_offset]
                    if isinstance(video_ref, dict) and isinstance(video_ref.get("video"), str):
                        video_ref = dict(video_ref)
                        video_ref["video"] = _resolve_supervised_local_path(video_ref["video"])
                    video = process_video(video_ref, image_patch_size=self.image_patch_size)
                    content_list.append({"type": "video", "video": video})
                    video_offset += 1
                else:
                    content_list.append({"type": "text", "text": segment})
            message["content"] = content_list

        assert image_offset == len(images), f"image_offset {image_offset} != len(images) {len(images)}"
        assert video_offset == len(videos), f"video_offset {video_offset} != len(videos) {len(videos)}"
        return messages

    def __getitem__(self, item):
        row_dict: dict = self.dataframe.iloc[item].to_dict()
        row_dict[self.messages_key] = self.messages[item]
        messages = self._build_messages(row_dict)
        tools = self.tools[item] if self.tools is not None else None
        enable_thinking = (
            self.enable_thinking[item] if self.enable_thinking is not None else self.enable_thinking_default
        )
        if enable_thinking is not None:
            enable_thinking = bool(enable_thinking)

        # 1. Tokenize the whole conversation at once. Qwen3.5-VL chat templates
        # reject standalone system/assistant messages, so per-turn tokenization is
        # not reliable for multimodal agent traces. Assistant loss spans are built
        # from prefix lengths with and without the assistant generation prompt.
        processor = self.processor if self.processor is not None else self.tokenizer
        apply_chat_template_kwargs = {**self.apply_chat_template_kwargs}
        if enable_thinking is not None:
            apply_chat_template_kwargs["enable_thinking"] = enable_thinking

        full_inputs = apply_chat_template(
            processor,
            messages=messages,
            tools=tools,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **apply_chat_template_kwargs,
        )
        full_inputs = dict(full_inputs)
        input_ids = full_inputs.pop("input_ids")[0]
        attention_mask = full_inputs.pop("attention_mask")[0]
        loss_mask = torch.zeros_like(attention_mask)

        for i, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            prefix_messages = messages[:i]
            if not prefix_messages:
                continue
            start_ids = apply_chat_template(
                processor,
                messages=prefix_messages,
                tools=tools,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=False,
                **apply_chat_template_kwargs,
            )
            end_ids = apply_chat_template(
                processor,
                messages=messages[: i + 1],
                tools=tools,
                add_generation_prompt=False,
                tokenize=True,
                return_dict=False,
                **apply_chat_template_kwargs,
            )
            start = len(_normalize_chat_template_ids(start_ids))
            end = len(_normalize_chat_template_ids(end_ids))
            if end > start:
                loss_mask[start:end] = 1

        multi_modal_inputs = {k: v for k, v in full_inputs.items() if v is not None}
        if "mm_token_type_ids" in multi_modal_inputs:
            del multi_modal_inputs["mm_token_type_ids"]

        assert input_ids.shape == loss_mask.shape == attention_mask.shape, (
            f"Shape mismatch: {input_ids.shape}, {loss_mask.shape}, {attention_mask.shape}"
        )

        print_assembled_message(self.tokenizer, messages, input_ids, loss_mask, attention_mask, tools)

        # 2. handle position_ids for Qwen-VL series models
        if self.processor is not None and "Qwen2VLImageProcessor" in self.processor.image_processor.__class__.__name__:
            image_grid_thw = multi_modal_inputs.get("image_grid_thw", None)
            video_grid_thw = multi_modal_inputs.get("video_grid_thw", None)
            second_per_grid_ts = multi_modal_inputs.get("second_per_grid_ts", None)

            vision_position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
                attention_mask=attention_mask,
            )  # (3, seq_len)
            text_position_ids = torch.arange(input_ids.shape[0], dtype=torch.long).unsqueeze(0)  # (1, seq_len)
            position_ids = torch.cat((text_position_ids, vision_position_ids), dim=0)  # (4, seq_length)
        else:
            position_ids = torch.arange(input_ids.shape[0], dtype=torch.long)  # (seq_len,)

        # 3. handle padding
        sequence_length = input_ids.shape[0]
        # Handle sequence length
        if self.pad_mode == DatasetPadMode.RIGHT:
            if sequence_length < self.max_length:
                # Pad sequences
                pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
                padded_input_ids = torch.full((self.max_length - sequence_length,), pad_token_id, dtype=input_ids.dtype)
                padded_attention_mask = torch.zeros((self.max_length - sequence_length,), dtype=attention_mask.dtype)
                padded_loss_mask = torch.zeros((self.max_length - sequence_length,), dtype=loss_mask.dtype)

                input_ids = torch.cat((input_ids, padded_input_ids))
                attention_mask = torch.cat((attention_mask, padded_attention_mask))
                loss_mask = torch.cat((loss_mask, padded_loss_mask))
                position_ids = F.pad(position_ids, (0, self.max_length - sequence_length), value=0)
            elif sequence_length > self.max_length:
                if self.truncation == "left":
                    input_ids = input_ids[-self.max_length :]
                    attention_mask = attention_mask[-self.max_length :]
                    loss_mask = loss_mask[-self.max_length :]
                    position_ids = position_ids[..., -self.max_length :]
                elif self.truncation == "right":
                    input_ids = input_ids[: self.max_length]
                    attention_mask = attention_mask[: self.max_length]
                    loss_mask = loss_mask[: self.max_length]
                    position_ids = position_ids[..., : self.max_length]
                elif self.truncation == "error":
                    raise ValueError(f"{sequence_length=} is larger than {self.max_length=}")
                else:
                    raise ValueError(f"Unknown truncation method {self.truncation}")

            res = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "loss_mask": loss_mask,
            }
            if len(multi_modal_inputs) > 0:
                res["multi_modal_inputs"] = multi_modal_inputs
            return res
        elif self.pad_mode == DatasetPadMode.NO_PADDING:
            if sequence_length > self.max_length and self.truncation == "error":
                raise ValueError(f"{sequence_length=} is larger than {self.max_length=}")
            # truncate input_ids if it is longer than max_length
            if len(input_ids) > self.max_length:
                input_ids = input_ids[: self.max_length]
                loss_mask = loss_mask[: self.max_length]
                position_ids = position_ids[..., : self.max_length]

            # return nested tensor with out padding
            res = {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "loss_mask": loss_mask,
            }
            if len(multi_modal_inputs) > 0:
                res["multi_modal_inputs"] = multi_modal_inputs
            return res
        else:
            raise ValueError(f"Unknown pad mode {self.pad_mode}")

    def sanity_check(self, input_ids: torch.Tensor, messages: list[dict], tools: list[dict], enable_thinking: bool):
        """Check concatenated input_ids of apply_chat_template to each turn equals
        apply_chat_template to whole messages.
        """
        processor = self.processor if self.processor is not None else self.tokenizer
        apply_chat_template_kwargs = {**self.apply_chat_template_kwargs}
        if enable_thinking is not None:
            apply_chat_template_kwargs["enable_thinking"] = enable_thinking
        inputs = processor.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            **apply_chat_template_kwargs,
        )

        error_message = (
            "MultiTurnSFTDataset apply_chat_template to each turn separately and concat `input_ids` "
            "as a whole sequence, which may not equal to apply_chat_template to whole messages at once.\n"
            "For example, Qwen Thinking series models add <think></think> tags to last turn, please check "
            "your tokenizer chat template settings.\n"
            "Set `ignore_input_ids_mismatch=True` to ignore input_ids mismatch and use the concatenated "
            "input_ids as the final input_ids. "
        )

        if not torch.equal(input_ids, inputs["input_ids"].squeeze(0)):
            if self.ignore_input_ids_mismatch:
                logger.warning_once(error_message)
            else:
                raise AssertionError(error_message)
