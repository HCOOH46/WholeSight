from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys

import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from scripts.trajectory_rl_wsi.advantage import compute_wsi_trajectory_rl_advantage, decode_marker_row
from scripts.trajectory_rl_wsi.reward_manager import WsiTrajectoryRLRewardManager
from verl import DataProto
from verl.experimental.reward_loop.reward_manager import get_reward_manager_cls
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase
from verl.utils.dataset.wsi_fulltrace_contract import option_label


RESPONSE_LENGTH = 128


def _terminal_choice(letter: str) -> str:
    return f"<think>grounded morphology</think><answer>{letter}</answer>"


def _assert_constraint_violation(result, expected_error: str) -> None:
    """Malformed rollout traces fail closed without aborting a PPO batch."""
    assert result["reward_score"]["gate"] == 0
    assert result["reward_score"]["format_score"] == 0.0
    assert result["reward_score"]["evidence_quality"] == 0.0
    assert result["reward_score"]["tool_efficiency"] == 0.0
    assert all(step["process_reward"] <= 0.0 for step in result["reward_score"]["steps"])
    assert result["reward_extra_info"]["r_gate"] == 0.0
    assert result["reward_extra_info"]["r_process"] < 0.0
    assert result["wsi_trajectory_rl_audit"]["category"] == "reward_constraint_violation"
    assert expected_error in result["wsi_trajectory_rl_audit"]["constraint_error"]


def _feature_h5(tmp_path, *, pooled: bool = False, dtype="float32") -> tuple[str, dict]:
    path = tmp_path / ("pooled.h5" if pooled else "patches.h5")
    count = 1 if pooled else 5
    with h5py.File(path, "w") as handle:
        handle.create_dataset("features", data=np.zeros((count, 768), dtype=dtype))
        handle.create_dataset("coords", data=np.zeros((count, 2), dtype=np.int64))
    return str(path), {
        "contract_version": "keep-runtime-contract-v2",
        "kind": "patch_features_h5",
        "features_shape": [count, 768],
        "coords_shape": [count, 2],
        "pooled": pooled,
        "encoder": "keep",
        "feature_magnification": 20.0,
        "feature_patch_read_size": 256,
        "coordinate_equality": "exact_rowwise",
        "h5_sha256": {"patch_features_h5": "0" * 64, "patch_h5": "1" * 64},
        "coordinate_sha256": {"feature_coords": "2" * 64, "patch_coords": "2" * 64, "canonical": "2" * 64},
    }


def _record(
    index,
    role,
    action,
    event,
    span,
    text,
    reward,
    potential,
    *,
    tool=None,
    args=None,
    tool_ok=None,
    error=None,
    duplicate=False,
    schema_ok=True,
    format_valid=True,
    details=None,
):
    normalized_details = {} if details is None else dict(details)
    if tool is not None:
        normalized_details.setdefault("tool_call_count", 1)
    return {
        "step_index": index,
        "role": role,
        "action_kind": action,
        "runtime_event": event,
        "assistant_token_span": None if span is None else list(span),
        "assistant_text": text,
        "process_reward": reward,
        "potential_after": potential,
        "tool_name": tool,
        "tool_call_id": f"call-{index}" if tool is not None else None,
        "observation_call_id": f"call-{index}" if tool is not None else None,
        "arguments": args,
        "schema_ok": schema_ok,
        "format_valid": format_valid,
        "tool_ok": tool_ok,
        "error_code": error,
        "image_count": index,
        "duplicate": duplicate,
        "details": normalized_details,
    }


def _navigate(index, span, feature, reward, potential, role="PRIMARY"):
    path, contract = feature
    return _record(
        index,
        role,
        "tool_call",
        "navigate_success",
        span,
        "navigate",
        reward,
        potential,
        tool="navigate_with_keep",
        args={"keywords": ["mitosis"], "max_views": 5},
        tool_ok=True,
        details={"feature_path": path, "feature_contract": contract},
    )


def _crop(index, span, reward, potential, role="PRIMARY", *, duplicate=False):
    return _record(
        index,
        role,
        "tool_call",
        "crop_success",
        span,
        "crop",
        reward,
        potential,
        tool="crop_view",
        args={"view_id": "view-1", "bbox_2d": [0.0, 0.0, 512.0, 512.0]},
        tool_ok=True,
        duplicate=duplicate,
    )


def _region_fork(index, span, reward, potential):
    return _record(
        index,
        "PRIMARY",
        "tool_call",
        "region_fork_control",
        span,
        "region fork",
        reward,
        potential,
        tool="region_fork",
        args={"view_id": "view-1", "bbox_2d": [0.0, 0.0, 512.0, 512.0]},
        tool_ok=True,
    )


def _single_trace(feature, answer="B", *, refinements=0, invalid_first=False):
    terminal_format = isinstance(answer, str) and answer.isalpha() and answer.isupper()
    terminal_answer = _terminal_choice(answer) if terminal_format else answer
    steps = []
    if invalid_first:
        steps.append(
            _record(
                0,
                "PRIMARY",
                "tool_call",
                "invalid",
                (2, 5),
                "bad call",
                -0.25,
                0.0,
                tool="not_allowed",
                args={"x": 1},
                error="unauthorized_tool",
                schema_ok=False,
                tool_ok=False,
                format_valid=True,
            )
        )
    offset = len(steps)
    steps.extend(
        [
            _navigate(offset, (20, 24), feature, 0.2, 0.2),
            _crop(offset + 1, (32, 36), 0.6, 0.8),
        ]
    )
    for refinement in range(refinements):
        start = 50 + 10 * refinement
        steps.append(
            _crop(
                len(steps),
                (start, start + 4),
                0.2 if refinement == 0 else 0.0,
                1.0,
            )
        )
    terminal_start = max(100, 50 + 10 * refinements)
    steps.append(
        _record(
            len(steps),
            "PRIMARY",
            "terminal",
            "terminal",
            (terminal_start, terminal_start + 1),
            terminal_answer,
            0.0,
            1.0 if refinements else 0.8,
            format_valid=terminal_format,
        )
    )
    return {
        "schema_version": "wsi_process_trace_v1",
        "mode": "single",
        "append_only": True,
        "termination_reason": "terminal_answer",
        "steps": steps,
    }


def _mas_trace(feature, answer="C", *, handoff=True):
    terminal_format = isinstance(answer, str) and answer.isalpha() and answer.isupper()
    terminal_answer = _terminal_choice(answer) if terminal_format else answer
    steps = [
        _navigate(0, (10, 13), feature, 0.1, 0.1),
        _crop(1, (20, 23), 0.2, 0.3),
        _region_fork(2, (24, 27), 0.0, 0.3),
        _crop(3, (30, 33), 0.25, 0.55, "REGION_FORK"),
        _crop(4, (40, 43), 0.15, 0.7, "REGION_FORK"),
        _record(
            5,
            "REGION_FORK",
            "evidence_report",
            "grounded_evidence_report",
            (50, 54),
            "Evidence Report: grounded",
            0.2,
            0.9,
        ),
    ]
    if handoff:
        steps.extend(
            [
                _record(6, "REGION_FORK", "handoff", "handoff", None, None, 0.0, 0.9),
                _record(7, "PRIMARY", "environment", "environment_auto_merge", None, None, 0.0, 0.9),
            ]
        )
    steps.append(
        _record(
            len(steps),
            "PRIMARY",
            "terminal",
            "terminal",
            (100, 101),
            terminal_answer,
            0.1 if handoff else 0.0,
            1.0 if handoff else 0.9,
            format_valid=terminal_format,
        )
    )
    return {
        "schema_version": "wsi_process_trace_v1",
        "mode": "mas",
        "append_only": True,
        "termination_reason": "terminal_answer",
        "steps": steps,
    }


def _proto(traces, answers, masks=None):
    batch = len(traces)
    if masks is None:
        masks = torch.ones((batch, RESPONSE_LENGTH), dtype=torch.float32)
    return DataProto.from_dict(
        tensors={
            "responses": torch.zeros((batch, RESPONSE_LENGTH), dtype=torch.long),
            "response_mask": masks,
            "attention_mask": masks,
        },
        non_tensors={
            "wsi_process_trace_v1": traces,
            "reward_model": [{"ground_truth": _ground_truth(answer)} for answer in answers],
            "extra_info": [_extra_info(trace) for trace in traces],
        },
    )


def _ground_truth(letter):
    index0 = next(index for index in range(702) if option_label(index) == letter)
    options = [f"Option {option_label(index)}" for index in range(max(3, index0 + 1))]
    return {
        "answer_index0": index0,
        "answer_number": index0 + 1,
        "answer_letter": letter,
        "answer_text": options[index0],
        "options": options,
    }


def test_thirty_option_ad_terminal_receives_correct_reward(tmp_path):
    result = _run(_single_trace(_feature_h5(tmp_path), answer="AD"), "AD")
    assert result["reward_extra_info"]["r_answer"] == 1.0
    assert result["reward_extra_info"]["r_format"] == 1.0
    assert result["reward_extra_info"]["r_gate"] == 1.0


def _extra_info(trace):
    path = "/unused/feature.h5"
    for step in trace.get("steps", []):
        if step.get("runtime_event") == "navigate_success":
            path = step["details"]["feature_path"]
            break
    return {
        "feature_path": path,
        "feature_contract": {
            "version": "keep-patch-features-mag20-v2",
            "contract_version": "keep-runtime-contract-v2",
            "source": "artifacts.json.patch_features_h5",
            "pooled": False,
            "encoder": "keep",
            "mag": 20,
            "target_magnification": 20,
            "patch_read_size": 256,
            "features": {"dataset": "features", "shape": "[N,768]", "dtype": "float32"},
            "coords": {"dataset": "coords", "shape": "[N,2]", "dtype": "int64"},
            "normalized": True,
            "h5_sha256": {"patch_features_h5": "0" * 64, "patch_h5": "1" * 64},
            "coordinate_sha256": {"feature_coords": "2" * 64, "patch_coords": "2" * 64, "canonical": "2" * 64},
        },
    }


def _run(trace, answer):
    manager = WsiTrajectoryRLRewardManager(config={}, tokenizer=None)
    return asyncio.run(manager.run_single(_proto([trace], [answer])))


def _run_simplified(trace, answer):
    manager = WsiTrajectoryRLRewardManager(
        config={
            "reward": {
                "reward_kwargs": {"simplified_effective": True}
            }
        },
        tokenizer=None,
    )
    return asyncio.run(manager.run_single(_proto([trace], [answer])))


def _process(payload):
    return [step["process_reward"] for step in payload["steps"]]


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_choice_parquet_matches_tool_and_reward_contracts(tmp_path, dtype):
    from neutral_open.wsi_agent.verl_rl_data import build_verl_row, write_parquet
    from neutral_open.wsi_agent.verl_tools import VerlWsiSessionBinding

    feature = _feature_h5(tmp_path, dtype=dtype)
    trace = _single_trace(feature, answer="AD")
    contract = _extra_info(trace)["feature_contract"]
    contract["features"]["dtype"] = dtype
    slide = str(tmp_path / "patches.svs")
    manifest = tmp_path / "artifacts.json"
    manifest.write_text(json.dumps({
        "schema_version": contract["contract_version"],
        "case_id": "patches",
        "slide_path": slide,
        "patch_features_h5": feature[0],
        "contract": {**contract, "patch_size": 256, "overlap": 0},
        "h5_sha256": contract["h5_sha256"],
        "coordinate_sha256": contract["coordinate_sha256"],
    }))
    truth = _ground_truth("AD")
    record = {
        "case_id": "question-1",
        "slide_id": "patches",
        "slide_path": slide,
        "feature_path": feature[0],
        "artifacts_path": str(manifest),
        "question": "Which option?",
        "question_kind": "choice",
        "options": truth["options"],
        "metadata": {"dataset_record": {"answer": "AD", "answer_index": 29}},
    }
    row = build_verl_row(record, ordered_index=0)
    path = write_parquet([row], tmp_path / "train.parquet")
    restored = pq.read_table(path).to_pylist()[0]
    assert restored["reward_model"]["ground_truth"] == truth
    extra = restored["extra_info"]
    tools = extra["tools_kwargs"]
    assert tools["navigate_with_keep"] == tools["crop_view"]
    VerlWsiSessionBinding.model_validate(tools["crop_view"]["create_kwargs"])
    batch = _proto([trace], ["AD"])
    batch.non_tensor_batch["reward_model"][0] = restored["reward_model"]
    batch.non_tensor_batch["extra_info"][0] = extra
    manager = WsiTrajectoryRLRewardManager(
        config={"reward": {"reward_kwargs": {"simplified_effective": True}}}, tokenizer=None
    )
    result = asyncio.run(manager.run_single(batch))
    assert result["reward_extra_info"]["r_answer"] == 1.0
    record["metadata"]["dataset_record"]["answer_index"] = 0
    with pytest.raises(ValueError, match="disagree"):
        build_verl_row(record, ordered_index=0)


def test_uses_experimental_reward_manager_registry():
    assert issubclass(WsiTrajectoryRLRewardManager, RewardManagerBase)
    assert get_reward_manager_cls("wsi_trajectory_rl") is WsiTrajectoryRLRewardManager


def test_external_module_environment_registers_reward_manager_without_explicit_import():
    env = os.environ.copy()
    env["VERL_USE_EXTERNAL_MODULES"] = "scripts.trajectory_rl_wsi"
    env["PYTHONPATH"] = f"{os.getcwd()}:{os.getcwd()}/src"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from verl.experimental.reward_loop.reward_manager import get_reward_manager_cls; "
                "assert get_reward_manager_cls('wsi_trajectory_rl').__name__ == "
                "'WsiTrajectoryRLRewardManager'"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_single_gate_process_and_fixed_extra_info(tmp_path):
    result = _run(_single_trace(_feature_h5(tmp_path)), "B")
    assert result["reward_extra_info"] == {
        "r_answer": 1.0,
        "r_evidence": 1.0,
        "r_format": 1.0,
        "r_tool_protocol": 1.0,
        "r_process": pytest.approx(0.0),
        "r_gate": 1.0,
    }
    assert _process(result["reward_score"]) == pytest.approx([0.0, 0.0, 0.0])


def test_agent_loop_phase_defers_reward_without_extra_key_collision(tmp_path):
    manager = WsiTrajectoryRLRewardManager(config={}, tokenizer=None)
    in_loop = DataProto.from_dict(
        tensors={
            "responses": torch.zeros((2, 8), dtype=torch.long),
            "attention_mask": torch.ones((2, 8), dtype=torch.float32),
        },
        non_tensors={"tool_extra_fields": [{}, {}]},
    )
    early = asyncio.run(manager.run_single(in_loop))
    assert early == {"reward_score": None, "reward_extra_info": {}}

    final = asyncio.run(manager.run_single(_proto([_single_trace(_feature_h5(tmp_path))], ["B"])))
    assert isinstance(final["reward_score"], dict)
    assert set(final["reward_extra_info"]) == {"r_answer", "r_evidence", "r_format", "r_tool_protocol", "r_process", "r_gate"}


def test_shared_tool_schema_and_format_are_separate_from_gate(tmp_path):
    schema_failure = _run(_single_trace(_feature_h5(tmp_path), invalid_first=True), "B")
    assert schema_failure["reward_extra_info"]["r_gate"] == 1.0
    assert schema_failure["reward_extra_info"]["r_format"] == 1.0
    assert schema_failure["reward_extra_info"]["r_tool_protocol"] == pytest.approx(0.75)
    assert _process(schema_failure["reward_score"])[0] == pytest.approx(-0.25)

    malformed = _single_trace(_feature_h5(tmp_path), invalid_first=True)
    malformed["steps"][0]["arguments"] = None
    malformed["steps"][0]["format_valid"] = False
    format_failure = _run(malformed, "B")
    assert format_failure["reward_extra_info"]["r_gate"] == 1.0
    assert format_failure["reward_extra_info"]["r_tool_protocol"] == pytest.approx(0.45)
    assert format_failure["reward_extra_info"]["r_format"] == 1.0
    assert _process(format_failure["reward_score"])[0] == pytest.approx(-0.25)

    trace = _single_trace(_feature_h5(tmp_path))
    trace["steps"][1]["arguments"]["extra"] = 1
    _assert_constraint_violation(_run(trace, "B"), "schema_ok contradicts")


def test_simplified_reward_uses_only_acc_protocol_and_process(tmp_path):
    feature = _feature_h5(tmp_path)
    correct = _run_simplified(_single_trace(feature, answer="B"), "B")
    assert correct["reward_score"]["reward_type"] == "simplified_effective_v1"
    assert correct["reward_score"]["gate"] == 0
    assert correct["reward_score"]["format_score"] == pytest.approx(1.2)
    assert correct["reward_extra_info"] == {
        "r_answer": 1.0,
        "r_evidence": 0.0,
        "r_format": 1.0,
        "r_tool_protocol": 1.0,
        "r_process": 0.0,
        "r_gate": pytest.approx(1.2),
    }
    assert all(
        step["process_reward"] == 0.0
        for step in correct["reward_score"]["steps"]
    )

    wrong = _run_simplified(_single_trace(feature, answer="A"), "B")
    assert wrong["reward_score"]["format_score"] == pytest.approx(0.2)
    assert wrong["reward_extra_info"]["r_answer"] == 0.0
    assert wrong["reward_extra_info"]["r_gate"] == pytest.approx(0.2)

    invalid = _run_simplified(
        _single_trace(feature, answer="B", invalid_first=True), "B"
    )
    expected = 1.0 + 0.20 * 0.75 - 0.25
    assert invalid["reward_extra_info"]["r_tool_protocol"] == pytest.approx(0.75)
    assert invalid["reward_extra_info"]["r_process"] == pytest.approx(-0.25)
    assert invalid["reward_extra_info"]["r_gate"] == pytest.approx(expected)
    assert invalid["reward_score"]["format_score"] == pytest.approx(expected)


def test_simplified_accuracy_is_independent_from_terminal_format(tmp_path):
    trace = _single_trace(_feature_h5(tmp_path), answer="B")
    trace["steps"][-1]["assistant_text"] = (
        "<think>grounded morphology</think><answer>B</answer>trailing"
    )
    trace["steps"][-1]["format_valid"] = False
    result = _run_simplified(trace, "B")
    assert result["reward_extra_info"]["r_answer"] == 1.0
    assert result["reward_extra_info"]["r_format"] == 0.0
    assert result["reward_extra_info"]["r_tool_protocol"] == pytest.approx(0.85)
    assert result["reward_extra_info"]["r_process"] == pytest.approx(-0.25)
    assert result["reward_extra_info"]["r_gate"] == pytest.approx(0.92)


def test_redundant_calls_do_not_increase_same_final_state_return(tmp_path):
    feature = _feature_h5(tmp_path)
    baseline = _process(_run(_single_trace(feature, refinements=1), "B")["reward_score"])
    redundant = _process(_run(_single_trace(feature, refinements=2), "B")["reward_score"])
    assert sum(baseline) == pytest.approx(0.0)
    assert sum(redundant) == pytest.approx(0.0)
    assert redundant[-2] == pytest.approx(0.0)

    duplicate_trace = _single_trace(feature, refinements=2)
    duplicate_trace["steps"][-2]["duplicate"] = True
    duplicate_trace["steps"][-2]["process_reward"] = -0.1
    duplicate = _process(_run(duplicate_trace, "B")["reward_score"])
    assert sum(duplicate) == pytest.approx(-0.1)


@pytest.mark.parametrize(
    ("tool_action_count", "expected_efficiency"),
    [
        (2, 1.0),
        (3, 1.0),
        (9, 1.0),
        (10, 1.0),
        (11, 0.9),
        (12, 0.8),
        (13, 0.0),
    ],
)
def test_tool_efficiency_uses_segmented_action_budget(
    tmp_path, tool_action_count, expected_efficiency
):
    trace = _single_trace(
        _feature_h5(tmp_path), refinements=tool_action_count - 2
    )

    result = _run(trace, "B")

    assert result["reward_extra_info"]["r_gate"] == 1.0
    assert result["reward_score"]["tool_efficiency"] == pytest.approx(expected_efficiency)


def test_tool_efficiency_does_not_prefer_three_calls_over_four_to_nine(tmp_path):
    feature = _feature_h5(tmp_path)
    efficiencies = {
        tool_action_count: _run(
            _single_trace(feature, refinements=tool_action_count - 2), "B"
        )["reward_score"]["tool_efficiency"]
        for tool_action_count in range(3, 10)
    }

    assert all(score == pytest.approx(1.0) for score in efficiencies.values())


def test_invalid_tool_call_consumes_budget_and_keeps_protocol_penalty(tmp_path):
    trace = _single_trace(_feature_h5(tmp_path), refinements=1, invalid_first=True)

    result = _run(trace, "B")

    assert result["reward_extra_info"]["r_gate"] == 1.0
    assert result["reward_score"]["tool_efficiency"] == pytest.approx(0.85)
    assert _process(result["reward_score"])[0] == pytest.approx(-0.25)


def test_second_search_uses_the_standard_failed_tool_penalty(tmp_path):
    from neutral_open.wsi_agent.stage1_rl_agent_loop import _INVALID_ACTION_PENALTIES

    feature = _feature_h5(tmp_path)
    trace = _single_trace(feature)
    penalty = _INVALID_ACTION_PENALTIES["duplicate_navigation"]
    repeated = _navigate(1, (32, 36), feature, penalty, 0.2)
    repeated.update(runtime_event="invalid", error_code="duplicate_navigation", tool_ok=False, image_count=0)
    trace["steps"] = [trace["steps"][0], repeated]
    trace["termination_reason"] = "invalid_tool_action"
    result = _run_simplified(trace, "B")
    assert result["reward_extra_info"]["r_process"] == pytest.approx(-0.25)
    assert result["reward_extra_info"]["r_answer"] == 0.0
    assert result["wsi_trajectory_rl_audit"]["category"] != "reward_constraint_violation"


def test_duplicate_view_consumes_budget_and_keeps_duplicate_penalty(tmp_path):
    trace = _single_trace(_feature_h5(tmp_path), refinements=2)
    duplicate = trace["steps"][-2]
    duplicate["duplicate"] = True
    duplicate["process_reward"] = -0.1

    result = _run(trace, "B")

    assert result["reward_extra_info"]["r_gate"] == 1.0
    assert result["reward_score"]["tool_efficiency"] == pytest.approx(0.9)
    assert _process(result["reward_score"])[-2] == pytest.approx(-0.1)


def test_failed_tool_call_consumes_budget_and_keeps_failure_penalty(tmp_path):
    trace = _single_trace(_feature_h5(tmp_path), refinements=2)
    failed = trace["steps"][-2]
    failed.update(
        runtime_event="invalid",
        tool_ok=False,
        error_code="tool_execution_error",
        process_reward=-0.25,
    )

    result = _run(trace, "B")

    assert result["reward_extra_info"]["r_gate"] == 1.0
    assert result["reward_score"]["tool_efficiency"] == pytest.approx(0.85)
    assert _process(result["reward_score"])[-2] == pytest.approx(-0.25)


def test_mas_evidence_handoff_environment_and_potential_deltas(tmp_path):
    feature = _feature_h5(tmp_path)
    result = _run(_mas_trace(feature), "C")
    assert result["reward_extra_info"]["r_evidence"] == 1.0
    assert result["reward_extra_info"]["r_gate"] == 1.0
    assert _process(result["reward_score"]) == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert result["reward_extra_info"]["r_process"] == pytest.approx(0.0)

    no_handoff = _run(_mas_trace(feature, handoff=False), "C")
    assert no_handoff["reward_extra_info"]["r_evidence"] == 0.0
    assert no_handoff["reward_extra_info"]["r_gate"] == 0.0
    assert no_handoff["reward_extra_info"]["r_process"] == pytest.approx(0.0)


def test_keep_contract_rejects_pooled_or_wrong_runtime_contract(tmp_path):
    _assert_constraint_violation(_run(_single_trace(_feature_h5(tmp_path, pooled=True)), "B"), "unpooled")

    trace = _single_trace(_feature_h5(tmp_path))
    trace["steps"][0]["details"]["feature_contract"]["encoder"] = "pooled"
    _assert_constraint_violation(_run(trace, "B"), "KEEP mag20")

    trace = _single_trace(_feature_h5(tmp_path))
    contract = trace["steps"][0]["details"]["feature_contract"]
    contract["mag"] = contract.pop("feature_magnification")
    contract["patch_read_size"] = contract.pop("feature_patch_read_size")
    _assert_constraint_violation(_run(trace, "B"), "missing required fields")

    trace = _single_trace(_feature_h5(tmp_path))
    data = _proto([trace], ["B"])
    extra_info = data.non_tensor_batch["extra_info"][0]
    expected_contract = dict(extra_info["feature_contract"])
    expected_contract["h5_sha256"] = dict(expected_contract["h5_sha256"])
    expected_contract["h5_sha256"]["patch_features_h5"] = "f" * 64
    extra_info["feature_contract"] = expected_contract
    manager = WsiTrajectoryRLRewardManager(config={}, tokenizer=None)
    _assert_constraint_violation(asyncio.run(manager.run_single(data)), "digests differ")


def test_keep_contract_accepts_content_addressed_alias_without_remote_io(tmp_path, monkeypatch):
    feature = _feature_h5(tmp_path)
    alias = tmp_path / "union-cache-alias.h5"
    alias.symlink_to(feature[0])
    trace = _single_trace(feature)
    data = _proto([trace], ["B"])
    data.non_tensor_batch["extra_info"][0]["feature_path"] = str(alias)

    def fail_remote_io(*_args, **_kwargs):
        raise AssertionError("reward validation must not reopen or stat remote H5 files")

    monkeypatch.setattr(os.path, "samefile", fail_remote_io)
    monkeypatch.setattr(h5py, "File", fail_remote_io)
    manager = WsiTrajectoryRLRewardManager(config={}, tokenizer=None)

    result = asyncio.run(manager.run_single(data))

    assert result["reward_extra_info"]["r_gate"] == 1.0


def test_contract_nonchoice_span_and_recorded_potential_fail_closed(tmp_path):
    feature = _feature_h5(tmp_path)
    nonchoice = _single_trace(feature, answer="Answer: B")
    nonchoice["termination_reason"] = "invalid"
    nonchoice["steps"][-1]["process_reward"] = -0.25
    assert _run(nonchoice, "B")["reward_extra_info"]["r_format"] == 0.0

    whitespace = _run(_single_trace(feature, answer="  B\n"), "B")
    assert whitespace["reward_extra_info"]["r_answer"] == 0.0
    assert whitespace["reward_extra_info"]["r_format"] == 0.0

    outside_options = _single_trace(feature, answer="D")
    outside_options["termination_reason"] = "invalid"
    outside_options["steps"][-1]["process_reward"] = -0.25
    assert _run(outside_options, "B")["reward_extra_info"]["r_gate"] == 0.0

    trace = _single_trace(feature)
    del trace["steps"][0]["assistant_token_span"]
    _assert_constraint_violation(_run(trace, "B"), "missing required fields")

    trace = _single_trace(feature)
    trace["steps"][1]["potential_after"] = 0.7
    _assert_constraint_violation(_run(trace, "B"), "disagrees with recomputation")


def test_ground_truth_struct_must_be_self_consistent(tmp_path):
    trace = _single_trace(_feature_h5(tmp_path))
    data = _proto([trace], ["B"])
    data.non_tensor_batch["reward_model"][0]["ground_truth"]["answer_number"] = 3
    manager = WsiTrajectoryRLRewardManager(config={}, tokenizer=None)
    with pytest.raises(ValueError, match="choice fields are inconsistent"):
        asyncio.run(manager.run_single(data))


def test_model_failures_return_finite_negative_payloads(tmp_path):
    feature = _feature_h5(tmp_path)

    early_terminal = {
        "schema_version": "wsi_process_trace_v1",
        "mode": "single",
        "append_only": True,
        "termination_reason": "terminal_before_navigation",
        "steps": [
            _record(
                0,
                "PRIMARY",
                "terminal",
                "invalid",
                (10, 11),
                "B",
                -0.25,
                0.0,
                schema_ok=False,
                format_valid=False,
                error="terminal_before_navigation",
            )
        ],
    }
    early = _run(early_terminal, "B")
    assert early["reward_extra_info"] == {
        "r_answer": 0.0,
        "r_tool_protocol": 0.0,
        "r_evidence": 0.0,
        "r_format": 0.0,
        "r_process": pytest.approx(-0.25),
        "r_gate": 0.0,
    }

    malformed_terminal = _single_trace(feature, answer="Answer: B")
    malformed = _run(malformed_terminal, "B")
    assert malformed["reward_extra_info"] == {
        "r_answer": 0.0,
        "r_tool_protocol": pytest.approx(0.85),
        "r_evidence": 1.0,
        "r_format": 0.0,
        "r_process": pytest.approx(-0.25),
        "r_gate": 0.0,
    }
    assert _process(malformed["reward_score"])[-1] == pytest.approx(-0.25)
    assert torch.isfinite(torch.tensor(_process(malformed["reward_score"]))).all()

    max_turns = _single_trace(feature)
    max_turns["termination_reason"] = "max_turns"
    max_turns["steps"].pop()
    max_turns["steps"][-1]["process_reward"] = 0.35
    truncated = _run(max_turns, "B")
    assert truncated["reward_extra_info"]["r_answer"] == 0.0
    assert truncated["reward_extra_info"]["r_format"] == 0.0
    assert truncated["reward_extra_info"]["r_process"] == pytest.approx(-0.25)
    assert truncated["reward_extra_info"]["r_gate"] == 0.0



def test_singleton_assistant_text_transport_list_preserves_strict_terminal_format(tmp_path):
    """Ray object transport may wrap one assistant string in a singleton list."""
    trace = _single_trace(_feature_h5(tmp_path))
    terminal = trace["steps"][-1]
    terminal["assistant_text"] = [terminal["assistant_text"]]

    result = _run(trace, "B")

    assert result["reward_extra_info"]["r_format"] == 1.0
    assert result["reward_extra_info"]["r_gate"] == 1.0

    terminal["assistant_text"] = ["bad", "split"]
    _assert_constraint_violation(_run(trace, "B"), "one-element text transport list")

def test_mas_invalid_runtime_states_return_finite_negative_payloads(tmp_path):
    feature = _feature_h5(tmp_path)
    early_terminal = {
        "schema_version": "wsi_process_trace_v1",
        "mode": "mas",
        "append_only": True,
        "termination_reason": "terminal_before_mas_handoff",
        "steps": [
            _record(
                0,
                "PRIMARY",
                "terminal",
                "invalid",
                (10, 11),
                "C",
                -0.25,
                0.0,
                schema_ok=False,
                format_valid=False,
                error="terminal_before_mas_handoff",
            )
        ],
    }
    early = _run(early_terminal, "C")
    assert early["reward_extra_info"]["r_process"] == pytest.approx(-0.25)
    assert early["reward_extra_info"]["r_gate"] == 0.0

    malformed_terminal = _mas_trace(feature, answer="Answer: C")
    malformed = _run(malformed_terminal, "C")
    assert malformed["reward_extra_info"] == {
        "r_answer": 0.0,
        "r_tool_protocol": pytest.approx(0.85),
        "r_evidence": 1.0,
        "r_format": 0.0,
        "r_process": pytest.approx(-0.25),
        "r_gate": 0.0,
    }

    invalid_evidence = _mas_trace(feature)
    invalid_evidence["termination_reason"] = "invalid"
    invalid_evidence["steps"] = invalid_evidence["steps"][:6]
    invalid_evidence["steps"][-1].update(
        runtime_event="invalid",
        process_reward=-0.25,
        potential_after=0.7,
        schema_ok=False,
        error_code="ungrounded_or_malformed_evidence_report",
    )
    invalid = _run(invalid_evidence, "C")
    assert invalid["reward_extra_info"]["r_process"] == pytest.approx(-0.25)
    assert invalid["reward_extra_info"]["r_gate"] == 0.0
    assert torch.isfinite(torch.tensor(_process(invalid["reward_score"]))).all()


def test_runtime_event_state_matrix_rejects_contradictions(tmp_path):
    feature = _feature_h5(tmp_path)

    invalid_with_schema = {
        "schema_version": "wsi_process_trace_v1",
        "mode": "single",
        "append_only": True,
        "termination_reason": "terminal_before_navigation",
        "steps": [
            _record(
                0,
                "PRIMARY",
                "terminal",
                "invalid",
                (10, 11),
                "B",
                -0.25,
                0.0,
                schema_ok=True,
                format_valid=False,
                error="terminal_before_navigation",
            )
        ],
    }
    _assert_constraint_violation(
        _run(invalid_with_schema, "B"), "invalid runtime event requires schema_ok=false"
    )

    wrong_invalid_evidence = _mas_trace(feature)
    wrong_invalid_evidence["termination_reason"] = "invalid"
    wrong_invalid_evidence["steps"] = wrong_invalid_evidence["steps"][:6]
    wrong_invalid_evidence["steps"][-1].update(
        runtime_event="invalid",
        process_reward=-0.25,
        potential_after=0.7,
        schema_ok=False,
        error_code="foreign_error",
    )
    _assert_constraint_violation(_run(wrong_invalid_evidence, "C"), "invalid evidence contradicts")


def test_tool_observation_call_id_must_bind_to_assistant_call(tmp_path):
    trace = _single_trace(_feature_h5(tmp_path))
    trace["steps"][1]["observation_call_id"] = "other-call"
    _assert_constraint_violation(_run(trace, "B"), "must be nonempty and equal")


def test_assemble_marker_roundtrip_mixed_gate_and_batch_reorder(tmp_path):
    feature = _feature_h5(tmp_path)
    good_result = _run(_single_trace(feature, answer="B"), "B")
    wrong_result = _run(_single_trace(feature, answer="A"), "B")
    good = good_result["reward_score"]
    wrong = wrong_result["reward_score"]
    assert good["schema"] == "wsi_trajectory_rl_reward_v2"
    assert good["evidence_quality"] == pytest.approx(0.8)
    assert good["tool_efficiency"] == pytest.approx(1.0)
    # A complete but wrong trace remains gate-zero, while terminal format is
    # retained as a small auxiliary signal; it never grants evidence or outcome credit.
    assert wrong_result["reward_extra_info"]["r_gate"] == 0.0
    assert wrong_result["reward_extra_info"]["r_format"] == 1.0
    assert wrong["format_score"] == 1.0
    assert wrong["evidence_quality"] == 0.0
    assert wrong["tool_efficiency"] == 0.0
    assert _process(wrong) == pytest.approx([0.0, 0.0, 0.0])
    data = _proto([{}, {}], ["B", "B"])
    markers = WsiTrajectoryRLRewardManager.assemble_rm_scores(data, [wrong, good])
    decoded = [decode_marker_row(markers[i], data.batch["response_mask"][i]) for i in range(2)]
    assert [signal.gate for signal in decoded] == [0, 1]
    assert decoded[0].steps[0].start == decoded[1].steps[0].start == 20

    advantages, _ = compute_wsi_trajectory_rl_advantage(
        markers, data.batch["response_mask"], index=["same", "same"], config=None
    )
    assert advantages[0, 20:24].mean() < 0
    assert advantages[1, 20:24].mean() > 0

    reordered = WsiTrajectoryRLRewardManager.assemble_rm_scores(data, [good, wrong])
    decoded_reordered = [decode_marker_row(reordered[i], data.batch["response_mask"][i]) for i in range(2)]
    assert [signal.gate for signal in decoded_reordered] == [1, 0]


def test_assemble_projects_truncated_terminal_to_a_strict_failure(tmp_path):
    payload = _run(_single_trace(_feature_h5(tmp_path)), "B")["reward_score"]
    assert payload["gate"] == 1
    payload["steps"][-1]["end"] = RESPONSE_LENGTH + 1
    data = _proto([{}], ["B"])

    markers = WsiTrajectoryRLRewardManager.assemble_rm_scores(data, [payload])
    signal = decode_marker_row(markers[0], data.batch["response_mask"][0])
    assert signal is not None
    assert signal.gate == 0
    assert signal.format_score == signal.evidence_quality == signal.tool_efficiency == 0.0
    assert signal.steps[-1].end == RESPONSE_LENGTH
    assert signal.steps[-1].process_reward == pytest.approx(-0.25)

    advantages, _ = compute_wsi_trajectory_rl_advantage(
        markers, data.batch["response_mask"], index=["same"], config=None
    )
    assert not bool((advantages > 0).any())
    assert advantages[0, 100:RESPONSE_LENGTH].mean() < 0

    with pytest.raises(ValueError, match="count"):
        WsiTrajectoryRLRewardManager.assemble_rm_scores(data, [])


def test_simplified_projection_does_not_reintroduce_local_process_reward(tmp_path):
    trace = _single_trace(_feature_h5(tmp_path))
    trace["steps"][-1]["assistant_token_span"] = [100, RESPONSE_LENGTH + 1]
    result = _run_simplified(trace, "B")
    payload = result["reward_score"]
    data = _proto([{}], ["B"])

    markers = WsiTrajectoryRLRewardManager.assemble_rm_scores(data, [payload])
    signal = decode_marker_row(markers[0], data.batch["response_mask"][0])
    assert signal is not None
    assert signal.gate == 0
    expected_protocol = 1.0 - 0.15
    expected_score = 0.20 * expected_protocol - 0.50
    assert signal.format_score == pytest.approx(expected_score)
    assert all(step.process_reward == 0.0 for step in signal.steps)
    assert result["reward_extra_info"]["r_answer"] == 0.0
    assert result["reward_extra_info"]["r_tool_protocol"] == pytest.approx(
        expected_protocol
    )
    assert result["reward_extra_info"]["r_process"] == pytest.approx(-0.50)
    assert result["reward_extra_info"]["r_gate"] == pytest.approx(expected_score)

    advantages, _ = compute_wsi_trajectory_rl_advantage(
        markers,
        data.batch["response_mask"],
        index=["same"],
        config={"wsi_trajectory_rl": {"tool_protocol_weight": 1.0}},
    )
    assert torch.count_nonzero(advantages) == 0


def test_simplified_truncation_recomputes_only_the_visible_prefix(tmp_path):
    trace = _single_trace(_feature_h5(tmp_path), refinements=1)
    trace["steps"][2]["assistant_token_span"] = [126, 130]
    trace["steps"][3]["assistant_token_span"] = [131, 132]
    result = _run_simplified(trace, "B")

    expected_protocol = 0.30
    expected_process = -0.50
    expected_score = 0.20 * expected_protocol + expected_process
    assert result["reward_extra_info"]["r_answer"] == 0.0
    assert result["reward_extra_info"]["r_tool_protocol"] == pytest.approx(
        expected_protocol
    )
    assert result["reward_extra_info"]["r_process"] == pytest.approx(
        expected_process
    )
    assert result["reward_extra_info"]["r_gate"] == pytest.approx(expected_score)

    data = _proto([{}], ["B"])
    markers = WsiTrajectoryRLRewardManager.assemble_rm_scores(
        data, [result["reward_score"]]
    )
    signal = decode_marker_row(markers[0], data.batch["response_mask"][0])
    assert signal is not None
    assert signal.format_score == pytest.approx(expected_score)
    assert all(step.end <= RESPONSE_LENGTH for step in signal.steps)
    assert all(step.process_reward == 0.0 for step in signal.steps)


def test_tool_ok_is_typed_by_action_kind(tmp_path):
    feature = _feature_h5(tmp_path)
    tool_without_status = _single_trace(feature)
    tool_without_status["steps"][0]["tool_ok"] = None
    _assert_constraint_violation(_run(tool_without_status, "B"), "tool_ok must be bool")

    terminal_with_status = _single_trace(feature)
    terminal_with_status["steps"][-1]["tool_ok"] = False
    _assert_constraint_violation(_run(terminal_with_status, "B"), "tool_ok must be None for non-tool")

def test_multiple_tool_calls_are_a_finite_process_failure(tmp_path):
    def make_trace(tool_call_count=2):
        trace = _single_trace(_feature_h5(tmp_path), invalid_first=True)
        step = trace["steps"][0]
        step.update(
            {
                "tool_name": "navigate_with_keep",
                "arguments": {"keywords": ["mitosis"], "max_views": 5},
                "schema_ok": False,
                "tool_ok": False,
                "error_code": "multiple_or_malformed_tool_calls",
                "process_reward": -0.5,
                "details": {"tool_call_count": tool_call_count},
            }
        )
        return trace

    result = _run(make_trace(), "B")
    assert result["reward_extra_info"]["r_format"] == 1.0
    assert result["reward_extra_info"]["r_gate"] == 1.0
    assert _process(result["reward_score"])[0] == pytest.approx(-0.5)

    for field, value in (("tool_ok", True), ("schema_ok", True), ("error_code", "wrong")):
        corrupted = make_trace()
        corrupted["steps"][0][field] = value
        _assert_constraint_violation(_run(corrupted, "B"), "contradict")

    for count in (True, 0, None):
        malformed = make_trace(count)
        _assert_constraint_violation(_run(malformed, "B"), "tool_call_count must be positive int")
