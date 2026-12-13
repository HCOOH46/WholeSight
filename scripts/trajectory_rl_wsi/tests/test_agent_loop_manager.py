from __future__ import annotations

import asyncio
from concurrent.futures import Future
import json

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from scripts.trajectory_rl_wsi.agent_loop_manager import (
    REWARD_EXTRA_KEYS,
    WsiTrajectoryRLAgentLoopManager,
    WsiTrajectoryRLFullyAsyncAgentLoopManager,
)
from scripts.trajectory_rl_wsi.advantage import (
    AssistantStepSignal,
    TrajectorySignal,
    decode_marker_row,
    encode_marker_row,
)
from verl import DataProto
from verl.experimental.agent_loop.agent_loop import AgentLoopManager


class _FakeRewardManager:
    @classmethod
    def assemble_rm_scores(cls, data: DataProto, scores: list[dict]) -> torch.Tensor:
        return torch.stack(
            [
                encode_marker_row(
                    TrajectorySignal(
                    int(score["sample"] == 1),
                    float(score["sample"] == 1),
                    (AssistantStepSignal(2, 4, 0.0),),
                    evidence_quality=float(score["sample"] == 1),
                    tool_efficiency=float(score["sample"] == 1),
                ),
                    data.batch["response_mask"][index],
                )
                for index, score in enumerate(scores)
            ]
        )


class _RemoteMethod:
    def __init__(self, result: list[dict]) -> None:
        self.result = result

    def remote(self, data: DataProto):
        async def complete() -> list[dict]:
            assert len(data) == len(self.result)
            return self.result

        return complete()


class _FakeHandle:
    def __init__(self, result: list[dict]) -> None:
        self.compute_score_batch = _RemoteMethod(result)


class _FutureObjectRef:
    def __init__(self, result: DataProto, *, delay: float = 0.0) -> None:
        self.result = result
        self.delay = delay
        self._future: Future | None = None

    def future(self) -> Future:
        if self._future is None:
            self._future = Future()
            if self.delay == 0.0:
                self._future.set_result(self.result)
            else:
                asyncio.get_running_loop().call_later(
                    self.delay, self._set_result_if_pending
                )
        return self._future

    def _set_result_if_pending(self) -> None:
        assert self._future is not None
        if not self._future.done():
            self._future.set_result(self.result)

    def cancel(self) -> None:
        if self._future is not None:
            self._future.cancel()


class _FakeGenerateMethod:
    def __init__(self, result: DataProto) -> None:
        self.result = result

    def remote(self, prompts: DataProto) -> _FutureObjectRef:
        assert len(prompts) == len(self.result)
        return _FutureObjectRef(self.result)


class _FakeAgentWorker:
    def __init__(self, result: DataProto) -> None:
        self.generate_sequences = _FakeGenerateMethod(result)


class _DelayedGenerateMethod:
    def __init__(self, results: list[DataProto], delays: list[float]) -> None:
        self.results = results
        self.delays = delays
        self.references: list[_FutureObjectRef] = []

    def remote(self, prompts: DataProto) -> _FutureObjectRef:
        index = int(prompts.non_tensor_batch["sample"][0])
        reference = _FutureObjectRef(self.results[index], delay=self.delays[index])
        self.references.append(reference)
        return reference


class _DelayedAgentWorker:
    def __init__(self, results: list[DataProto], delays: list[float]) -> None:
        self.generate_sequences = _DelayedGenerateMethod(results, delays)


def _result(index: int) -> dict:
    return {
        "wsi_trajectory_rl_audit": {
            "termination_reason": "terminal_answer" if index == 1 else "invalid_tool_action",
            "terminal_reached": index == 1,
            "terminal_format_valid": index == 1,
            "tool_format_valid": True,
            "tool_schema_valid": index == 1,
            "tool_state_valid": index == 1,
            "tool_protocol_score": 1.0 if index == 1 else 0.3,
            "invalid_action_error_codes": [] if index == 1 else ["unauthorized_tool"],
            "success": index == 1,
            "assistant_turn_count": 3 + index,
            "tool_action_count": 2 + index,
            "crop_count": 1 + index,
            "distinct_crop_view_count": 1 + index,
            "duplicate_crop_count": index,
            "force_final": index == 1,
            "turn_limit_hit": index == 1,
            "token_reserve_termination": False,
            "image_reserve_termination": False,
            "context_image_count": 6 + index,
            "context_image_max": 16,
        },
        "reward_score": {"sample": index},
        "reward_extra_info": {
            "r_answer": float(index == 1),
            "r_evidence": 1.0,
            "r_format": 1.0,
            "r_tool_protocol": 1.0,
            "r_process": float(index),
            "r_gate": float(index == 1),
        },
    }


def _data(batch_size: int, *, with_scores: bool = False) -> DataProto:
    batch = {
        "prompts": torch.ones((batch_size, 8), dtype=torch.int64),
        "responses": torch.ones((batch_size, 16), dtype=torch.int64),
        "response_mask": torch.ones((batch_size, 16), dtype=torch.int64),
    }
    if with_scores:
        batch["rm_scores"] = torch.zeros((batch_size, 16), dtype=torch.float32)
    return DataProto(
        batch=TensorDict(batch, batch_size=batch_size),
        non_tensor_batch={"sample": np.arange(batch_size, dtype=np.int64)},
        meta_info={},
    )


def test_fully_async_manager_attaches_trajectory_rl_markers_per_sample() -> None:
    expected = _data(1)
    manager = object.__new__(WsiTrajectoryRLFullyAsyncAgentLoopManager)
    manager._wsi_agent_loop_name = "wsi_trajectory_rl_rl_12turn"
    manager._wsi_audit_path = None
    manager._wsi_reward_manager_cls = _FakeRewardManager
    manager._wsi_reward_loop_worker_handles = [_FakeHandle([_result(0)])]
    manager.agent_loop_workers = [_FakeAgentWorker(expected)]

    output = asyncio.run(manager.generate_sequences_single(expected))

    assert output is expected
    assert output.batch["rm_scores"].shape == (1, 16)
    assert output.non_tensor_batch["r_gate"].tolist() == [0.0]
    assert output.meta_info["reward_extra_keys"] == list(REWARD_EXTRA_KEYS)
    assert "wsi_trajectory_rl_reward_telemetry" not in output.meta_info


def test_batch_manager_attaches_marker_rows_and_reward_extras(capsys: pytest.CaptureFixture[str]) -> None:
    manager = object.__new__(WsiTrajectoryRLAgentLoopManager)
    manager._wsi_audit_path = None
    manager._wsi_reward_manager_cls = _FakeRewardManager
    manager._wsi_reward_loop_worker_handles = [
        _FakeHandle([_result(0)]),
        _FakeHandle([_result(1)]),
    ]

    output = asyncio.run(manager._compute_trajectory_rl_rewards(_data(2)))

    assert output.batch["rm_scores"].shape == (2, 16)
    assert output.batch["rm_scores"][:, 0].tolist() == [17293.0, 17293.0]
    decoded = [
        decode_marker_row(output.batch["rm_scores"][index], output.batch["response_mask"][index])
        for index in range(2)
    ]
    assert [signal.gate for signal in decoded] == [0, 1]
    assert output.meta_info["reward_extra_keys"] == list(REWARD_EXTRA_KEYS)
    assert output.non_tensor_batch["r_gate"].tolist() == [0.0, 1.0]
    telemetry = output.meta_info["wsi_trajectory_rl_reward_telemetry"]
    assert telemetry["marker_decode_success"] == 2
    assert telemetry["marker_decode_rate"] == 1.0
    assert telemetry["r_gate_mean"] == pytest.approx(0.5)
    assert telemetry["audit_terminal_reached_rate"] == pytest.approx(0.5)
    assert telemetry["audit_terminal_format_valid_given_reached_rate"] == 1.0
    assert telemetry["invalid_action_unauthorized_tool_count"] == 1
    assert telemetry["termination_invalid_tool_action_rate"] == pytest.approx(0.5)
    assert telemetry["force_final_rate"] == pytest.approx(0.5)
    assert telemetry["turn_limit_hit_rate"] == pytest.approx(0.5)
    assert telemetry["token_reserve_termination_rate"] == 0.0
    assert telemetry["assistant_turn_count_mean"] == pytest.approx(3.5)
    assert telemetry["crop_count_p50"] == pytest.approx(1.5)
    assert telemetry["crop_count_p90"] == pytest.approx(1.9)
    assert telemetry["crop_count_max"] == 2
    assert telemetry["context_image_limit_max"] == 16
    assert telemetry["tool_protocol_score_p50"] == pytest.approx(0.65)
    line = capsys.readouterr().out.strip()
    assert line.startswith("WSI_TRAJECTORY_RL_REWARD_TELEMETRY ")
    assert json.loads(line.split(" ", 1)[1]) == telemetry


def test_validation_exposes_binary_accuracy_instead_of_marker_sums():
    from verl.trainer.ppo.reward import extract_reward

    manager = object.__new__(WsiTrajectoryRLAgentLoopManager)
    manager._wsi_audit_path = None
    manager._wsi_reward_manager_cls = _FakeRewardManager
    output = manager._attach_reward_results(_data(2), [_result(0), _result(1)])
    manager._publish_validation_accuracy(output)
    scores, extras = extract_reward(output)
    assert scores.sum(-1).tolist() == [0.0, 1.0]
    assert extras["acc"].tolist() == extras["r_answer"].tolist() == [0.0, 1.0]


def test_batch_manager_uses_one_worker_for_single_row() -> None:
    manager = object.__new__(WsiTrajectoryRLAgentLoopManager)
    manager._wsi_audit_path = None
    manager._wsi_reward_manager_cls = _FakeRewardManager
    manager._wsi_reward_loop_worker_handles = [
        _FakeHandle([_result(0)]),
        *[_FakeHandle([]) for _ in range(7)],
    ]

    output = asyncio.run(manager._compute_trajectory_rl_rewards(_data(1)))

    assert len(output) == 1
    assert output.non_tensor_batch["r_gate"].tolist() == [0.0]


def test_batch_manager_balances_uneven_batch_without_reordering() -> None:
    manager = object.__new__(WsiTrajectoryRLAgentLoopManager)
    manager._wsi_audit_path = None
    manager._wsi_reward_manager_cls = _FakeRewardManager
    expected_groups = [
        [_result(0), _result(1)],
        [_result(2), _result(3)],
        *[[_result(index)] for index in range(4, 10)],
    ]
    manager._wsi_reward_loop_worker_handles = [
        _FakeHandle(group) for group in expected_groups
    ]

    output = asyncio.run(manager._compute_trajectory_rl_rewards(_data(10)))

    assert len(output) == 10
    assert output.non_tensor_batch["r_process"].tolist() == list(range(10))


def test_batch_manager_refuses_existing_rm_scores() -> None:
    manager = object.__new__(WsiTrajectoryRLAgentLoopManager)
    manager._wsi_reward_manager_cls = _FakeRewardManager
    with pytest.raises(RuntimeError, match="overwrite"):
        manager._attach_reward_results(_data(1, with_scores=True), [_result(0)])


def test_batch_manager_rejects_incomplete_reward_extras() -> None:
    manager = object.__new__(WsiTrajectoryRLAgentLoopManager)
    manager._wsi_audit_path = None
    manager._wsi_reward_manager_cls = _FakeRewardManager
    result = _result(0)
    result["reward_extra_info"].pop("r_gate")
    with pytest.raises(ValueError, match="reward extras"):
        manager._attach_reward_results(_data(1), [result])


def test_generate_sequences_supports_synchronous_trainer_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = object.__new__(WsiTrajectoryRLAgentLoopManager)
    expected = _data(1)

    async def native_generate(self, prompts: DataProto) -> DataProto:
        return prompts

    async def attach_rewards(data: DataProto) -> DataProto:
        return data

    monkeypatch.setattr(AgentLoopManager, "generate_sequences", native_generate)
    monkeypatch.setattr(manager, "_compute_trajectory_rl_rewards", attach_rewards)
    manager._wsi_agent_loop_name = "wsi_trajectory_rl_rl_12turn"
    expected.non_tensor_batch["agent_name"] = np.asarray(
        ["wsi_trajectory_rl_rl"], dtype=object
    )

    output = manager.generate_sequences(expected)
    assert output.non_tensor_batch["agent_name"].tolist() == ["wsi_trajectory_rl_rl_12turn"]


def test_straggler_cutoff_keeps_real_rows_cancels_tail_and_aligns_dp(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    manager = object.__new__(WsiTrajectoryRLAgentLoopManager)
    manager._straggler_cutoff_fraction = 0.95
    manager._straggler_cutoff_extra_ratio = 0.50
    manager.config = type(
        "Config",
        (),
        {"trainer": type("Trainer", (), {"n_gpus_per_node": 4, "nnodes": 1})()},
    )()
    results = []
    for index in range(20):
        row = _data(1)
        row.non_tensor_batch["sample"] = np.asarray([index])
        row.meta_info["metrics"] = [
            {
                "generate_sequences": float(index),
                "tool_calls": 0.0,
                "compute_score": 0.0,
                "num_preempted": 0,
            }
        ]
        results.append(row)
    worker = _DelayedAgentWorker(results, [0.001] * 19 + [60.0])
    manager.agent_loop_workers = [worker]
    cancelled: list[_FutureObjectRef] = []

    def cancel(reference, *, force: bool, recursive: bool) -> None:
        assert force is False
        assert recursive is True
        cancelled.append(reference)
        reference.cancel()

    monkeypatch.setattr("scripts.trajectory_rl_wsi.agent_loop_manager.ray.cancel", cancel)

    output = asyncio.run(manager._generate_sequences_with_straggler_cutoff(_data(20)))

    assert len(output) == 16
    assert output.non_tensor_batch["sample"].tolist() == list(range(16))
    assert output.meta_info["wsi_straggler_original_batch_size"] == 20
    assert output.meta_info["wsi_straggler_cutoff_count"] == 4
    assert output.meta_info["wsi_straggler_kept_indices"] == list(range(16))
    assert cancelled == [worker.generate_sequences.references[19]]
    record = json.loads(capsys.readouterr().out.split(" ", 1)[1])
    assert record["cutoff_indices"] == [19]
    assert record["alignment_drop_indices"] == [16, 17, 18]
    assert record["kept_after_alignment"] == 16
