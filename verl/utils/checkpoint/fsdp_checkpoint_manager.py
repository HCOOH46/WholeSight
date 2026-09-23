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

import hashlib
import json
import logging
import os
import random
import warnings
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import torch
import torch.distributed
from accelerate import init_empty_weights
from omegaconf import DictConfig
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import (
    FullStateDictConfig,
    ShardedOptimStateDictConfig,
    ShardedStateDictConfig,
    StateDictType,
)
from transformers import GenerationConfig, PreTrainedTokenizer, ProcessorMixin
from transformers.dynamic_module_utils import custom_object_save

from verl.utils.device import is_cuda_available
from verl.utils.fs import copy_to_local, is_non_local, local_mkdir_safe
from verl.utils.fsdp_utils import fsdp_version, get_fsdp_full_state_dict, get_fsdp_state_ctx
from verl.utils.logger import log_with_rank
from verl.utils.transformers_compat import drop_tied_target_keys, get_auto_model_for_vision2seq

from .checkpoint_manager import BaseCheckpointManager

# Setup logging
logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

_PORTABLE_MANIFEST = "portable_fsdp_manifest.json"
_PORTABLE_MODEL = "model_full.pt"
_PORTABLE_OPTIM = "optim_full.pt"


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_torch_save(value, path: str) -> None:
    temporary = f"{path}.tmp"
    torch.save(value, temporary)
    os.replace(temporary, path)


@dataclass
class FSDPConfig:
    """Configuration for FSDP checkpointing.

    Args:
        FSDP_version (int): Version of FSDP being used.
        world_size (int): Number of processes in the distributed training setup.
    """

    FSDP_version: int
    world_size: int


class FSDPCheckpointManager(BaseCheckpointManager):
    """
    Manage FSDP checkpointing in SPMD training.

    - Saves/loads per-rank sharded model & optimizer states
    - Persists full lr_scheduler and RNG state
    - Stores HF tokenizer/processor and model/config for unified restore

    Args:
        model (FSDP): Wrapped model instance.
        optimizer (Optimizer): Training optimizer.
        lr_scheduler (LRScheduler): Learning-rate scheduler.
        processing_class (PreTrainedTokenizer or ProcessorMixin, optional):
            Pre-/post-processing artifact handler.
        checkpoint_contents DictConfig: Configuration for checkpoint contents.
            - 'load': Components to load; must contain 'model'. Defaults to ['model', 'optimizer', 'extra'].
            - 'save': Components to save; must contain 'model'. Defaults to ['model', 'optimizer', 'extra'].
        trust_remote_code: Whether to trust_remote_code when loading the model configuration
    """

    def __init__(
        self,
        model: FSDP,
        optimizer: Optional[torch.optim.Optimizer] = None,
        lr_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        processing_class: PreTrainedTokenizer | ProcessorMixin = None,
        checkpoint_config: DictConfig = None,
        trust_remote_code: bool = False,
        **kwargs,
    ):
        if processing_class is None and "tokenizer" in kwargs:
            warnings.warn(
                "`tokenizer` is deprecated. use `processing_class` instead.", DeprecationWarning, stacklevel=2
            )
            processing_class = kwargs.pop("tokenizer")

        super().__init__(
            model,
            optimizer,
            lr_scheduler=lr_scheduler,
            processing_class=processing_class,
            checkpoint_config=checkpoint_config,
        )
        self.trust_remote_code = trust_remote_code

    def _read_portable_manifest(self, local_path: str) -> dict | None:
        manifest_path = os.path.join(local_path, _PORTABLE_MANIFEST)
        if not os.path.isfile(manifest_path):
            return None
        with open(manifest_path) as handle:
            manifest = json.load(handle)
        required = {
            "format",
            "source_world_size",
            "source_global_step",
            "model_file",
            "model_sha256",
            "optim_file",
            "optim_sha256",
            "new_rank_seed_base",
        }
        missing = required - set(manifest)
        if missing:
            raise ValueError(f"portable FSDP manifest missing fields: {sorted(missing)}")
        if manifest["format"] != "verl-fsdp1-full-state-v1":
            raise ValueError(f"unsupported portable FSDP format: {manifest['format']}")
        verification_error = None
        if self.rank == 0:
            try:
                for file_key, digest_key in (("model_file", "model_sha256"), ("optim_file", "optim_sha256")):
                    path = os.path.join(local_path, manifest[file_key])
                    if not os.path.isfile(path) or os.path.getsize(path) == 0:
                        raise ValueError(f"portable FSDP file is missing or empty: {path}")
                    actual = _sha256(path)
                    if actual != manifest[digest_key]:
                        raise ValueError(
                            f"portable FSDP SHA256 mismatch for {path}: expected={manifest[digest_key]} actual={actual}"
                        )
            except Exception as error:
                verification_error = f"{type(error).__name__}: {error}"
        verification = [verification_error]
        torch.distributed.broadcast_object_list(verification, src=0)
        if verification[0] is not None:
            raise ValueError(verification[0])
        return manifest

    def _export_portable_checkpoint(self, local_path: str) -> None:
        if os.getenv("VERL_FSDP_EXPORT_PORTABLE", "0") != "1":
            return
        if fsdp_version(self.model) != 1:
            raise ValueError("portable FSDP export currently requires FSDP1")
        if not self.should_load_model or not self.should_load_optimizer or self.optimizer is None:
            raise ValueError("portable FSDP export requires model and optimizer checkpoint contents")
        if self.rank == 0:
            os.makedirs(local_path, exist_ok=True)
        torch.distributed.barrier()

        model_path = os.path.join(local_path, _PORTABLE_MODEL)
        full_model_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, full_model_config):
            full_model_state = self.model.state_dict()
        if self.rank == 0:
            _atomic_torch_save(full_model_state, model_path)
        del full_model_state
        torch.distributed.barrier()

        optim_path = os.path.join(local_path, _PORTABLE_OPTIM)
        full_optim_state = FSDP.full_optim_state_dict(
            self.model,
            self.optimizer,
            rank0_only=True,
        )
        if self.rank == 0:
            _atomic_torch_save(full_optim_state, optim_path)
        del full_optim_state
        torch.distributed.barrier()

        if self.rank == 0:
            normalized_path = os.path.normpath(local_path)
            checkpoint_name = os.path.basename(normalized_path)
            if not checkpoint_name.startswith("global_step_"):
                checkpoint_name = os.path.basename(os.path.dirname(normalized_path))
            try:
                source_global_step = int(checkpoint_name.removeprefix("global_step_"))
            except ValueError as error:
                raise ValueError(f"cannot parse global step from {checkpoint_name}") from error
            manifest = {
                "format": "verl-fsdp1-full-state-v1",
                "source_world_size": self.world_size,
                "source_global_step": source_global_step,
                "model_file": _PORTABLE_MODEL,
                "model_sha256": _sha256(model_path),
                "optim_file": _PORTABLE_OPTIM,
                "optim_sha256": _sha256(optim_path),
                "new_rank_seed_base": int(
                    os.environ.get("FSDP_RANK_SEED_BASE", "123456789")
                ),
            }
            manifest_path = os.path.join(local_path, _PORTABLE_MANIFEST)
            temporary = f"{manifest_path}.tmp"
            with open(temporary, "w") as handle:
                json.dump(manifest, handle, indent=2, sort_keys=True)
            os.replace(temporary, manifest_path)
            log_with_rank(
                f"Exported portable FSDP model+optimizer checkpoint to {local_path}",
                rank=self.rank,
                logger=logger,
                log_only_rank_0=True,
            )
        torch.distributed.barrier()

    def _load_portable_checkpoint(self, local_path: str, manifest: dict) -> None:
        source_world_size = int(manifest["source_world_size"])
        if source_world_size == self.world_size:
            raise ValueError("portable FSDP loading is only for a world-size change")
        if fsdp_version(self.model) != 1:
            raise ValueError("portable FSDP loading currently requires FSDP1")

        if self.should_load_model:
            full_model_state = torch.load(
                os.path.join(local_path, manifest["model_file"]),
                map_location="cpu",
                weights_only=False,
            )
            full_model_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
            with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, full_model_config):
                self.model.load_state_dict(full_model_state, strict=True)
            del full_model_state
            log_with_rank(
                f"Locally loaded and sharded portable full model state from world_size={source_world_size} "
                f"into world_size={self.world_size}",
                rank=self.rank,
                logger=logger,
                log_only_rank_0=True,
            )

        if self.should_load_optimizer:
            optim_path = os.path.join(local_path, manifest["optim_file"])
            optim_load_strategy = os.getenv("VERL_FSDP_PORTABLE_OPTIM_LOAD", "local_shard")
            if optim_load_strategy == "local_shard":
                full_optim_state = torch.load(optim_path, map_location="cpu", weights_only=False)
                sharded_optim_state = FSDP.shard_full_optim_state_dict(
                    full_optim_state,
                    self.model,
                    optim=self.optimizer,
                )
            elif optim_load_strategy == "scatter":
                full_optim_state = (
                    torch.load(optim_path, map_location="cpu", weights_only=False) if self.rank == 0 else None
                )
                sharded_optim_state = FSDP.scatter_full_optim_state_dict(
                    full_optim_state,
                    self.model,
                    optim=self.optimizer,
                )
            else:
                raise ValueError(
                    "VERL_FSDP_PORTABLE_OPTIM_LOAD must be 'local_shard' or 'scatter', "
                    f"got {optim_load_strategy!r}"
                )
            self.optimizer.load_state_dict(sharded_optim_state)
            del full_optim_state, sharded_optim_state
            log_with_rank(
                f"Resharded portable optimizer state from world_size={source_world_size} to "
                f"world_size={self.world_size} using {optim_load_strategy}",
                rank=self.rank,
                logger=logger,
                log_only_rank_0=True,
            )

        if self.should_load_extra:
            source_rank = self.rank if self.rank < source_world_size else 0
            extra_path = os.path.join(
                local_path,
                f"extra_state_world_size_{source_world_size}_rank_{source_rank}.pt",
            )
            extra_state = torch.load(copy_to_local(extra_path), map_location="cpu", weights_only=False)
            if extra_state["lr_scheduler"] is not None and self.lr_scheduler is not None:
                self.lr_scheduler.load_state_dict(extra_state["lr_scheduler"])
            if self.rank < source_world_size:
                self.load_rng_state(extra_state["rng"])
            else:
                seed = int(manifest["new_rank_seed_base"]) + self.rank
                random.seed(seed)
                np.random.seed(seed % (2**32 - 1))
                torch.manual_seed(seed)
                if is_cuda_available:
                    torch.cuda.manual_seed_all(seed)
                log_with_rank(
                    f"Initialized deterministic RNG for new target rank {self.rank} with seed={seed}; exact RNG continuity is impossible after a world-size increase",
                    rank=self.rank,
                    logger=logger,
                )
        torch.distributed.barrier()

    def load_checkpoint(self, local_path: str, hdfs_path: str = None, del_local_after_load=False):
        """
        Load an FSDP checkpoint for this rank.

        Downloads and loads:
          - model and optimizer shards
          - extra state dict (scheduler + RNG)

        Args:
            local_path: Directory with per-rank checkpoint files.
            hdfs_path: Unused (for API compatibility).
            del_local_after_load: Remove local files after loading.
        """
        if local_path is None:
            return

        # check if the checkpoint_load_contents is valid
        if self.should_load_model:
            assert self.model is not None, "model must be provided when checkpoint_contents.load includes ['model']"
        if self.should_load_optimizer:
            assert self.optimizer is not None, (
                "optimizer must be provided when checkpoint_contents.load includes ['optimizer']"
            )

        portable_manifest = self._read_portable_manifest(local_path)
        if portable_manifest is not None and int(portable_manifest["source_world_size"]) != self.world_size:
            self._load_portable_checkpoint(local_path, portable_manifest)
            return

        # every rank download its own checkpoint
        state_dict_cfg = (
            ShardedStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
            if self.should_load_model
            else None
        )
        optim_cfg = (
            ShardedOptimStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
            if self.should_load_optimizer
            else None
        )
        with get_fsdp_state_ctx(self.model, StateDictType.SHARDED_STATE_DICT, state_dict_cfg, optim_cfg):
            if self.should_load_model:
                remote_model_path = os.path.join(local_path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
                local_model_path = copy_to_local(remote_model_path)
                model_state_dict = torch.load(local_model_path, weights_only=False)
                self.model.load_state_dict(model_state_dict)
                log_with_rank(f"Loaded model from {remote_model_path}", rank=self.rank, logger=logger)

            if self.should_load_optimizer:
                remote_optim_path = os.path.join(local_path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
                local_optim_path = copy_to_local(remote_optim_path)
                optimizer_state_dict = torch.load(local_optim_path, weights_only=False)
                self.optimizer.load_state_dict(optimizer_state_dict)
                log_with_rank(f"Loaded optimizer from {remote_optim_path}", rank=self.rank, logger=logger)

        if self.should_load_extra:
            remote_extra_state_path = os.path.join(
                local_path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt"
            )
            local_extra_state_path = copy_to_local(remote_extra_state_path)
            extra_state_dict = torch.load(local_extra_state_path, weights_only=False)
            # recover random state
            if "rng" in extra_state_dict:
                # 'rng' may not exist for backward compatibility
                self.load_rng_state(extra_state_dict["rng"])
                log_with_rank(f"Loaded rng from {remote_extra_state_path}", rank=self.rank, logger=logger)

            lr_scheduler_state_dict = extra_state_dict["lr_scheduler"]
            if lr_scheduler_state_dict is not None and self.lr_scheduler is not None:
                self.lr_scheduler.load_state_dict(lr_scheduler_state_dict)
                log_with_rank(f"Loaded lr_scheduler from {remote_extra_state_path}", rank=self.rank, logger=logger)

        self._export_portable_checkpoint(local_path)

        if self.rank == 0 and del_local_after_load:
            try:
                os.remove(local_model_path) if is_non_local(local_model_path) else None
                os.remove(local_optim_path) if is_non_local(local_optim_path) else None
                os.remove(local_extra_state_path) if is_non_local(local_extra_state_path) else None
            except Exception as e:
                log_with_rank(
                    f"remove local resume ckpt file after loading failed, exception {e} will be ignored",
                    rank=self.rank,
                    logger=logger,
                )

        # wait for everyone to load checkpoints
        torch.distributed.barrier()

    def save_checkpoint(self, local_path: str, hdfs_path: str = None, global_step: int = 0, max_ckpt_to_keep=None):
        """
        Save an FSDP checkpoint for this rank.

        Writes:
          - model & optimizer shard files
          - extra state dict (scheduler + RNG)
          - HF tokenizer/processor and model/config on rank 0
          - optional full HF model under 'huggingface/' if requested

        Rotates old checkpoints, keeping at most `max_ckpt_to_keep`.

        Args:
            local_path: Target directory for checkpoint files.
            hdfs_path: Unused (for API compatibility).
            global_step: Current training step (used for bookkeeping).
            max_ckpt_to_keep: Number of recent checkpoints to retain.
        """
        if local_path is None:
            return

        # record the previous global step
        self.previous_global_step = global_step

        if self.rank == 0:
            self.ensure_checkpoint_capacity(max_ckpt_to_keep)

        local_path = local_mkdir_safe(local_path)
        torch.distributed.barrier()

        # check if the checkpoint_save_contents is valid
        if self.should_save_model:
            assert self.model is not None, "model must be provided when checkpoint_contents.save includes ['model']"
        if self.should_save_optimizer:
            assert self.optimizer is not None, (
                "optimizer must be provided when checkpoint_contents.save includes ['optimizer']"
            )

        # every rank will save its own model and optim shard
        state_dict_cfg = ShardedStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
        optim_cfg = ShardedOptimStateDictConfig(offload_to_cpu=True if is_cuda_available else False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with get_fsdp_state_ctx(self.model, StateDictType.SHARDED_STATE_DICT, state_dict_cfg, optim_cfg):
                model_path = os.path.join(local_path, f"model_world_size_{self.world_size}_rank_{self.rank}.pt")
                optim_path = os.path.join(local_path, f"optim_world_size_{self.world_size}_rank_{self.rank}.pt")
                extra_path = os.path.join(local_path, f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt")

                if self.should_save_model:
                    model_state_dict = self.model.state_dict()
                    torch.save(model_state_dict, model_path)
                    log_with_rank(f"Saved model to {os.path.abspath(model_path)}", rank=self.rank, logger=logger)

                if self.should_save_optimizer:
                    optimizer_state_dict = self.optimizer.state_dict()
                    torch.save(optimizer_state_dict, optim_path)
                    log_with_rank(f"Saved optim to {os.path.abspath(optim_path)}", rank=self.rank, logger=logger)

                if self.should_save_extra:
                    lr_scheduler_state_dict = self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None
                    extra_state_dict = {
                        "lr_scheduler": lr_scheduler_state_dict,
                        "rng": self.get_rng_state(),
                    }
                    torch.save(extra_state_dict, extra_path)
                    log_with_rank(f"Saved extra_state to {os.path.abspath(extra_path)}", rank=self.rank, logger=logger)

        if self.rank == 0:
            # Save HF tokenizer/processor and model config on rank 0 to huggingface/ directory, no matter whether
            # huggingface model is requested to be saved or not.

            if fsdp_version(self.model) == 1:
                unwrap_model = self.model._fsdp_wrapped_module
            else:
                unwrap_model = self.model

            hf_config_tokenizer_path = os.path.join(local_path, "huggingface")
            local_mkdir_safe(hf_config_tokenizer_path)
            model_config = unwrap_model.config
            generation_config = None
            if unwrap_model.can_generate() and hasattr(model_config, "name_or_path") and model_config.name_or_path:
                try:
                    # Some model's name_or_path is empty if not initialized from pretrained,
                    # in this cases, we don't save generation config.
                    generation_config = GenerationConfig.from_pretrained(model_config.name_or_path)
                    generation_config.save_pretrained(hf_config_tokenizer_path)
                except Exception:
                    # if the generation config isn't available, we don't save it
                    pass

            if hasattr(model_config, "auto_map") and None in model_config.auto_map:
                model_config.auto_map = {k: v for k, v in model_config.auto_map.items() if k is not None}

            model_config.save_pretrained(hf_config_tokenizer_path)
            if self.processing_class is not None:
                self.processing_class.save_pretrained(hf_config_tokenizer_path)
            log_with_rank(
                f"Saved model config and tokenizer class to {os.path.abspath(hf_config_tokenizer_path)}",
                rank=self.rank,
                logger=logger,
                log_only_rank_0=True,
            )

            # If we have a custom model, we copy the file defining it in the folder and set the attributes so it can be
            # loaded from the Hub.
            if hasattr(model_config, "auto_map"):
                custom_object_save(unwrap_model, hf_config_tokenizer_path, config=model_config)

            # Also save runtime FSDP config
            fsdp_config_path = os.path.join(local_path, "fsdp_config.json")
            fsdp_config = FSDPConfig(
                FSDP_version=fsdp_version(self.model),
                world_size=self.world_size,
            )
            with open(fsdp_config_path, "w") as f:
                json.dump(asdict(fsdp_config), f, indent=4)

        # wait for everyone to dump to local
        torch.distributed.barrier()

        if self.should_save_hf_model:
            # Only rank 0 will save hf model and,
            # offload to cpu to save LLMs which may be too large to fit in one GPU
            state_dict = get_fsdp_full_state_dict(self.model, offload_to_cpu=True, rank0_only=True)

            if self.rank == 0:
                hf_local_path = os.path.join(local_path, "huggingface")
                os.makedirs(hf_local_path, exist_ok=True)

                if "ForTokenClassification" in model_config.architectures[0]:
                    from transformers import AutoModelForTokenClassification

                    auto_model_cls = AutoModelForTokenClassification
                elif "ForCausalLM" in model_config.architectures[0]:
                    from transformers import AutoModelForCausalLM

                    auto_model_cls = AutoModelForCausalLM
                elif "ForConditionalGeneration" in model_config.architectures[0]:
                    auto_model_cls = get_auto_model_for_vision2seq()
                else:
                    raise NotImplementedError(f"Unknown architecture {model_config['architectures']}")

                with init_empty_weights():
                    save_model = auto_model_cls.from_config(
                        model_config, torch_dtype=torch.bfloat16, trust_remote_code=self.trust_remote_code
                    )

                save_model.to_empty(device="cpu")

                if save_model.can_generate():
                    if generation_config is not None:
                        save_model.generation_config = generation_config
                    else:
                        print(
                            f"Warning: {self.__class__.__name__}.save_checkpoint: Generation config file not found "
                            f"in, using a generation config created from the model config when saving hf_model."
                        )

                drop_tied_target_keys(state_dict, save_model, model_config)

                save_model.save_pretrained(hf_local_path, state_dict=state_dict)
                log_with_rank(
                    f"Saved hf_model to {os.path.abspath(hf_local_path)}",
                    rank=self.rank,
                    logger=logger,
                    log_only_rank_0=True,
                )
                del state_dict
                del save_model

            # wait for rank0 to dump hf_model to local
            torch.distributed.barrier()

        if self.rank == 0:
            self.register_checkpoint(local_path, max_ckpt_to_keep)
