"""Batch-safe AgentLoop reward transport for WSI TrajectoryRL.

The stock async agent reward path accepts one scalar per trajectory. TrajectoryRL
needs a validated token-level marker row carrying the gate, format score and
assistant action spans. This external manager keeps verl core untouched: it
runs the native AgentLoopManager without scalar streaming, then uses the same
registered RewardLoopWorkers to assemble rm_scores for the padded batch.
"""

from __future__ import annotations

import asyncio
from collections import Counter
import json
import math
import os
import time
from typing import Any

import numpy as np
import ray
import torch
from omegaconf import DictConfig

from scripts.trajectory_rl_wsi.advantage import decode_marker_row
from verl import DataProto
from verl.experimental.agent_loop.agent_loop import AgentLoopManager
from verl.trainer.ppo.reward import resolve_reward_manager_cls
from verl.utils.ray_utils import auto_await
from verl.workers.rollout.llm_server import LLMServerClient


REWARD_EXTRA_KEYS = (
    "r_answer",
    "r_evidence",
    "r_format",
    "r_tool_protocol",
    "r_process",
    "r_gate",
)
# Legacy names are retained for dashboard compatibility. In simplified mode,
# r_gate is the final scalar reward, while r_answer/r_tool_protocol/r_process
# expose its three components and r_evidence is diagnostic only.


class WsiTrajectoryRLAgentLoopManager(AgentLoopManager):
    """Native AgentLoopManager plus batch-level TrajectoryRL marker assembly."""

    def __init__(
        self,
        config: DictConfig,
        llm_client: LLMServerClient,
        teacher_client: dict[str, LLMServerClient] | None = None,
        reward_loop_worker_handles: list[Any] | None = None,
    ) -> None:
        if config.reward.reward_manager.name != "wsi_trajectory_rl":
            raise ValueError("WsiTrajectoryRLAgentLoopManager requires reward manager wsi_trajectory_rl")
        reward_mode = bool(
            config.reward.get("reward_kwargs", {}).get(
                "simplified_effective", False
            )
        )
        transport_weight = float(
            config.algorithm.get("wsi_trajectory_rl", {}).get(
                "tool_protocol_weight", 0.20
            )
        )
        if reward_mode != (transport_weight == 1.0):
            raise ValueError(
                "simplified reward mode requires scalar transport weight 1.0"
            )
        if not reward_loop_worker_handles:
            raise ValueError("WSI TrajectoryRL requires registered RewardLoopWorker handles")
        self._wsi_reward_loop_worker_handles = list(reward_loop_worker_handles)
        self._wsi_reward_manager_cls = resolve_reward_manager_cls(config)
        self._wsi_audit_path = str(config.algorithm.wsi_trajectory_rl.get("audit_path", ""))
        self._wsi_agent_loop_name = str(
            config.actor_rollout_ref.rollout.agent.default_agent_loop
        ).strip()
        cutoff = config.algorithm.wsi_trajectory_rl.get("straggler_cutoff", None)
        self._straggler_cutoff_enabled = bool(
            cutoff is not None and cutoff.get("enable", False)
        )
        self._straggler_cutoff_fraction = float(
            cutoff.get("completion_fraction", 0.95) if cutoff is not None else 0.95
        )
        self._straggler_cutoff_extra_ratio = float(
            cutoff.get("extra_wait_ratio", 0.50) if cutoff is not None else 0.50
        )
        if not 0.0 < self._straggler_cutoff_fraction <= 1.0:
            raise ValueError("straggler cutoff completion_fraction must be in (0,1]")
        if self._straggler_cutoff_extra_ratio < 0.0:
            raise ValueError("straggler cutoff extra_wait_ratio must be nonnegative")
        if not self._wsi_agent_loop_name:
            raise ValueError(
                "WSI TrajectoryRL requires a configured default_agent_loop"
            )

        # The stock streaming path accepts only one scalar per trajectory.
        # Passing None preserves original non-tensor bindings and defers reward
        # computation until all padded rollout rows are available.
        super().__init__(
            config,
            llm_client,
            teacher_client,
            reward_loop_worker_handles=None,
        )

    def _bind_configured_agent_loop(self, prompts: DataProto) -> DataProto:
        """Make the launcher contract authoritative over legacy Parquet metadata."""

        batch_size = len(prompts)
        configured = np.full(
            batch_size,
            self._wsi_agent_loop_name,
            dtype=object,
        )
        existing = prompts.non_tensor_batch.get("agent_name")
        if existing is not None:
            existing = np.asarray(existing, dtype=object)
            if existing.shape != (batch_size,):
                raise ValueError(
                    "WSI TrajectoryRL agent_name must have one value per trajectory"
                )
            override_count = int(np.count_nonzero(existing != configured))
            if override_count:
                print(
                    "WSI_TRAJECTORY_RL_AGENT_LOOP_OVERRIDE "
                    + json.dumps(
                        {
                            "configured": self._wsi_agent_loop_name,
                            "count": override_count,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
        prompts.non_tensor_batch["agent_name"] = configured
        return prompts

    @staticmethod
    def _reward_telemetry(data: DataProto, rm_scores: torch.Tensor) -> dict[str, float | int]:
        responses = data.batch["responses"]
        if "response_mask" in data.batch:
            response_mask = data.batch["response_mask"]
        else:
            response_mask = data.batch["attention_mask"][:, -responses.shape[1] :]
        decoded = sum(
            decode_marker_row(rm_scores[index], response_mask[index]) is not None
            for index in range(len(data))
        )
        telemetry: dict[str, float | int] = {
            "batch_size": len(data),
            "marker_decode_success": decoded,
            "marker_decode_rate": float(decoded / len(data)) if len(data) else 0.0,
        }
        for key in REWARD_EXTRA_KEYS:
            values = np.asarray(data.non_tensor_batch[key], dtype=np.float32)
            telemetry[f"{key}_mean"] = float(np.mean(values))
            telemetry[f"{key}_min"] = float(np.min(values))
            telemetry[f"{key}_max"] = float(np.max(values))
        return telemetry

    @staticmethod
    def _audit_telemetry(results: list[dict[str, Any]]) -> dict[str, float | int]:
        audits = [result.get("wsi_trajectory_rl_audit") for result in results]
        if not audits or any(not isinstance(audit, dict) for audit in audits):
            return {}

        count = len(audits)
        telemetry: dict[str, float | int] = {}

        def add_boolean_rate(name: str) -> None:
            values = [bool(audit.get(name)) for audit in audits]
            telemetry[f"audit_{name}_count"] = sum(values)
            telemetry[f"audit_{name}_rate"] = float(sum(values) / count)

        for name in (
            "terminal_reached",
            "terminal_format_valid",
            "tool_format_valid",
            "tool_schema_valid",
            "tool_state_valid",
            "success",
        ):
            add_boolean_rate(name)

        reached = sum(bool(audit.get("terminal_reached")) for audit in audits)
        valid_reached = sum(
            bool(audit.get("terminal_reached"))
            and bool(audit.get("terminal_format_valid"))
            for audit in audits
        )
        telemetry["audit_terminal_format_valid_given_reached_rate"] = (
            float(valid_reached / reached) if reached else 0.0
        )

        termination_counts = Counter(
            str(audit.get("termination_reason") or "missing") for audit in audits
        )
        for reason, reason_count in sorted(termination_counts.items()):
            telemetry[f"termination_{reason}_count"] = reason_count
            telemetry[f"termination_{reason}_rate"] = float(reason_count / count)

        error_counts: Counter[str] = Counter()
        invalid_action_any_count = 0
        for audit in audits:
            codes = {str(code) for code in (audit.get("invalid_action_error_codes") or []) if code}
            invalid_action_any_count += int(bool(codes))
            error_counts.update(codes)
        telemetry["invalid_action_any_count"] = invalid_action_any_count
        telemetry["invalid_action_any_rate"] = float(invalid_action_any_count / count)
        for code, error_count in sorted(error_counts.items()):
            telemetry[f"invalid_action_{code}_count"] = error_count
            telemetry[f"invalid_action_{code}_rate"] = float(error_count / count)

        for name in (
            "force_final",
            "turn_limit_hit",
            "token_reserve_termination",
            "image_reserve_termination",
        ):
            values = [bool(audit.get(name)) for audit in audits]
            telemetry[f"{name}_count"] = sum(values)
            telemetry[f"{name}_rate"] = float(sum(values) / count)

        for name in (
            "assistant_turn_count",
            "tool_action_count",
            "crop_count",
            "distinct_crop_view_count",
            "duplicate_crop_count",
            "context_image_count",
        ):
            values = np.asarray(
                [int(audit.get(name, 0) or 0) for audit in audits],
                dtype=np.int64,
            )
            telemetry[f"{name}_mean"] = float(np.mean(values))
            telemetry[f"{name}_p50"] = float(np.percentile(values, 50))
            telemetry[f"{name}_p90"] = float(np.percentile(values, 90))
            telemetry[f"{name}_max"] = int(np.max(values))
        telemetry["context_image_limit_max"] = max(
            int(audit.get("context_image_max", 0) or 0) for audit in audits
        )

        protocol_scores = np.asarray(
            [float(audit["tool_protocol_score"]) for audit in audits],
            dtype=np.float32,
        )
        for percentile in (25, 50, 75, 90):
            telemetry[f"tool_protocol_score_p{percentile}"] = float(
                np.percentile(protocol_scores, percentile)
            )
        return telemetry

    def _attach_reward_results(self, data: DataProto, results: list[dict[str, Any]]) -> DataProto:
        if "rm_scores" in data.batch.keys():
            raise RuntimeError("refusing to overwrite pre-existing rm_scores")
        if len(results) != len(data):
            raise ValueError("WSI TrajectoryRL reward count must match rollout batch")

        audit_path = self._wsi_audit_path
        if audit_path:
            with open(audit_path, "a", encoding="utf-8") as handle:
                for row, result in enumerate(results):
                    audit = result.get("wsi_trajectory_rl_audit")
                    if not isinstance(audit, dict):
                        raise ValueError(f"trajectory {row} missing WSI TrajectoryRL audit")
                    handle.write(json.dumps(audit, ensure_ascii=False, sort_keys=True) + "\n")
        scores = [result.get("reward_score") for result in results]
        if any(score is None for score in scores):
            raise ValueError("WSI TrajectoryRL batch reward cannot be None")

        extras = [result.get("reward_extra_info") for result in results]
        for index, extra in enumerate(extras):
            if not isinstance(extra, dict) or set(extra) != set(REWARD_EXTRA_KEYS):
                raise ValueError(
                    f"trajectory {index} reward extras must be exactly {REWARD_EXTRA_KEYS}"
                )

        rm_scores = self._wsi_reward_manager_cls.assemble_rm_scores(data, scores)
        if rm_scores.shape != data.batch["responses"].shape:
            raise ValueError("WSI TrajectoryRL rm_scores must match responses")
        if rm_scores.dtype not in (torch.float32, torch.float64) or not bool(
            torch.isfinite(rm_scores).all()
        ):
            raise ValueError("WSI TrajectoryRL rm_scores must be finite float32/float64")

        data.batch["rm_scores"] = rm_scores
        for key in REWARD_EXTRA_KEYS:
            values = np.asarray(
                [float(extra[key]) for extra in extras],
                dtype=np.float32,
            )
            if not bool(np.isfinite(values).all()):
                raise ValueError(f"WSI TrajectoryRL reward extra {key} must be finite")
            data.non_tensor_batch[key] = values
        data.meta_info["reward_extra_keys"] = list(REWARD_EXTRA_KEYS)
        telemetry = self._reward_telemetry(data, rm_scores)
        telemetry.update(self._audit_telemetry(results))
        data.meta_info["wsi_trajectory_rl_reward_telemetry"] = telemetry
        print("WSI_TRAJECTORY_RL_REWARD_TELEMETRY " + json.dumps(telemetry, sort_keys=True), flush=True)
        return data

    async def _compute_trajectory_rl_rewards(self, data: DataProto) -> DataProto:
        if len(data) == 0:
            raise ValueError("WSI TrajectoryRL reward batch cannot be empty")
        worker_count = min(len(self._wsi_reward_loop_worker_handles), len(data))
        base, remainder = divmod(len(data), worker_count)
        chunks = []
        start = 0
        for worker_index in range(worker_count):
            size = base + int(worker_index < remainder)
            chunks.append(data[start : start + size])
            start += size
        result_groups = await asyncio.gather(
            *[
                worker.compute_score_batch.remote(chunk)
                for worker, chunk in zip(
                    self._wsi_reward_loop_worker_handles[:worker_count],
                    chunks,
                    strict=True,
                )
            ]
        )
        results = [item for group in result_groups for item in group]
        return self._attach_reward_results(data, results)

    async def _generate_sequences_with_straggler_cutoff(
        self, prompts: DataProto
    ) -> DataProto:
        if len(self.agent_loop_workers) != 1:
            raise ValueError(
                "WSI straggler cutoff requires exactly one agent loop worker"
            )
        worker = self.agent_loop_workers[0]
        started = time.monotonic()
        native_refs = [
            worker.generate_sequences.remote(prompts[index : index + 1])
            for index in range(len(prompts))
        ]
        native_futures = [reference.future() for reference in native_refs]
        task_to_index = {
            asyncio.wrap_future(native_future): index
            for index, native_future in enumerate(native_futures)
        }
        required = int(
            math.ceil(len(task_to_index) * self._straggler_cutoff_fraction)
        )
        pending = set(task_to_index)
        completed: dict[int, DataProto] = {}
        while pending and len(completed) < required:
            done, pending = await asyncio.wait(
                pending, return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                completed[task_to_index[task]] = task.result()

        threshold_elapsed = time.monotonic() - started
        extra_wait = threshold_elapsed * self._straggler_cutoff_extra_ratio
        if pending and extra_wait > 0.0:
            done, pending = await asyncio.wait(pending, timeout=extra_wait)
            for task in done:
                completed[task_to_index[task]] = task.result()

        cutoff_indices = sorted(task_to_index[task] for task in pending)
        for index in cutoff_indices:
            ray.cancel(native_refs[index], force=False, recursive=True)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        if cutoff_indices:
            kept_indices = sorted(completed)
            data_parallel_size = int(self.config.trainer.n_gpus_per_node) * int(
                self.config.trainer.nnodes
            )
            aligned_size = len(kept_indices) - len(kept_indices) % data_parallel_size
            if aligned_size <= 0:
                raise RuntimeError("WSI straggler cutoff left no data-parallel batch")
            alignment_drop_indices = kept_indices[aligned_size:]
            kept_indices = kept_indices[:aligned_size]
            output = DataProto.concat(
                [completed[index] for index in kept_indices]
            )
        else:
            kept_indices = list(range(len(prompts)))
            alignment_drop_indices = []
            output = DataProto.concat(
                [completed[index] for index in kept_indices]
            )

        metrics = [completed[index].meta_info.pop("metrics") for index in kept_indices]
        output.meta_info.pop("metrics", None)
        output.meta_info = {
            "timing": self._performance_metrics(metrics, output),
            **output.meta_info,
        }
        output.meta_info["timing"]["agent_loop/straggler_cutoff/count"] = float(
            len(prompts) - len(kept_indices)
        )
        output.meta_info["timing"][
            "agent_loop/straggler_cutoff/threshold_elapsed"
        ] = float(threshold_elapsed)
        output.meta_info["timing"][
            "agent_loop/straggler_cutoff/extra_wait"
        ] = float(extra_wait)
        if cutoff_indices:
            output.meta_info.update(
                {
                    "wsi_straggler_original_batch_size": len(prompts),
                    "wsi_straggler_cutoff_count": len(prompts) - len(kept_indices),
                    "wsi_straggler_kept_indices": kept_indices,
                }
            )
            print(
                "WSI_TRAJECTORY_RL_STRAGGLER_CUTOFF "
                + json.dumps(
                    {
                        "batch_size": len(prompts),
                        "completion_fraction": self._straggler_cutoff_fraction,
                        "completed_before_cutoff": len(completed),
                        "kept_after_alignment": len(kept_indices),
                        "cutoff_count": len(prompts) - len(kept_indices),
                        "cutoff_indices": cutoff_indices,
                        "alignment_drop_indices": alignment_drop_indices,
                        "threshold_elapsed_seconds": threshold_elapsed,
                        "extra_wait_seconds": extra_wait,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        return output

    @staticmethod
    def _publish_validation_accuracy(output: DataProto) -> None:
        # Validation sums rm_scores over tokens. The training marker includes
        # offsets and a checksum, so only expose binary correctness here.
        accuracy = output.non_tensor_batch["r_answer"]
        output.non_tensor_batch["acc"] = accuracy
        output.meta_info["reward_extra_keys"] = [*REWARD_EXTRA_KEYS, "acc"]
        scores = output.batch["rm_scores"]
        scores.zero_()
        scores[:, -1] = torch.as_tensor(accuracy, device=scores.device)

    @auto_await
    async def generate_sequences(self, prompts: DataProto) -> DataProto:
        prompts = self._bind_configured_agent_loop(prompts)
        if getattr(self, "_straggler_cutoff_enabled", False):
            output = await self._generate_sequences_with_straggler_cutoff(prompts)
        else:
            output = await super().generate_sequences(prompts)
        output = await self._compute_trajectory_rl_rewards(output)
        if prompts.meta_info.get("validate", False):
            self._publish_validation_accuracy(output)
        return output


class WsiTrajectoryRLFullyAsyncAgentLoopManager(WsiTrajectoryRLAgentLoopManager):
    """TrajectoryRL reward transport plus one-sample fully asynchronous dispatch."""

    def _select_best_worker(self) -> Any:
        if not hasattr(self, "_worker_index"):
            self._worker_index = 0
        worker = self.agent_loop_workers[self._worker_index]
        self._worker_index = (self._worker_index + 1) % len(self.agent_loop_workers)
        return worker

    async def generate_sequences_single(self, prompts: DataProto) -> DataProto:
        prompts = self._bind_configured_agent_loop(prompts)
        worker = self._select_best_worker()
        output_future = worker.generate_sequences.remote(prompts)
        output = await asyncio.wrap_future(output_future.future())
        output = await self._compute_trajectory_rl_rewards(output)
        if prompts.meta_info.get("validate", False):
            self._publish_validation_accuracy(output)
        # Each one-prompt async result has different telemetry. DataProto.concat
        # treats meta_info as batch-global and rejects conflicting values, so
        # retain telemetry in stdout/audit rather than per-sample meta_info.
        output.meta_info.pop("wsi_trajectory_rl_reward_telemetry", None)
        return output
