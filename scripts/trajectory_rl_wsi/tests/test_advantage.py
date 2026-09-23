from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from scripts.trajectory_rl_wsi.advantage import (
    AssistantStepSignal,
    TrajectorySignal,
    compute_wsi_trajectory_rl_advantage,
    decode_marker_row,
    encode_marker_row,
)
from verl.trainer.ppo.core_algos import get_adv_estimator_fn


RESPONSE_LENGTH = 32


def _mask() -> torch.Tensor:
    return torch.ones(RESPONSE_LENGTH, dtype=torch.float32)


def _signal(
    gate: int,
    process: tuple[float, ...] = (0.0, 0.0),
    format_score: float | None = None,
    evidence_quality: float | None = None,
    tool_efficiency: float | None = None,
) -> TrajectorySignal:
    spans = ((10, 13), (20, 24))
    if format_score is None:
        format_score = float(gate)
    if evidence_quality is None:
        evidence_quality = 0.8 if gate else 0.0
    if tool_efficiency is None:
        tool_efficiency = 1.0 if gate else 0.0
    return TrajectorySignal(
        gate=gate,
        format_score=format_score,
        steps=tuple(
            AssistantStepSignal(start, end, reward)
            for (start, end), reward in zip(spans, process, strict=True)
        ),
        evidence_quality=evidence_quality,
        tool_efficiency=tool_efficiency,
    )


def _batch(signals: list[TrajectorySignal]) -> tuple[torch.Tensor, torch.Tensor]:
    masks = torch.stack([_mask() for _ in signals])
    markers = torch.stack(
        [encode_marker_row(signal, mask) for signal, mask in zip(signals, masks, strict=True)]
    )
    return markers, masks


def _compute(
    signals: list[TrajectorySignal],
    index: list[str] | None = None,
    config: dict | None = None,
) -> torch.Tensor:
    markers, masks = _batch(signals)
    if index is None:
        index = ["prompt"] * len(signals)
    advantages, returns = compute_wsi_trajectory_rl_advantage(
        token_level_rewards=markers,
        response_mask=masks,
        index=index,
        config=config,
    )
    torch.testing.assert_close(returns, advantages)
    return advantages


def _action_mean(advantages: torch.Tensor, row: int, span: tuple[int, int]) -> float:
    return advantages[row, span[0] : span[1]].mean().item()


def test_estimator_is_registered() -> None:
    assert get_adv_estimator_fn("wsi_trajectory_rl") is compute_wsi_trajectory_rl_advantage


def test_verl_external_module_environment_registration() -> None:
    env = os.environ.copy()
    env["VERL_USE_EXTERNAL_MODULES"] = "scripts.trajectory_rl_wsi"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from verl.trainer.ppo.core_algos import get_adv_estimator_fn; "
                "assert get_adv_estimator_fn('wsi_trajectory_rl').__name__ == "
                "'compute_wsi_trajectory_rl_advantage'"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_marker_v2_roundtrip_and_corruption_fail_closed() -> None:
    mask = _mask()
    original = _signal(
        gate=1,
        process=(-0.25, -0.125),
        format_score=0.75,
        evidence_quality=0.8,
        tool_efficiency=0.9,
    )
    encoded = encode_marker_row(original, mask)
    decoded = decode_marker_row(encoded, mask)

    assert encoded[2].item() == 2.0
    assert decoded is not None
    assert decoded.gate == original.gate
    assert decoded.format_score == pytest.approx(original.format_score)
    assert decoded.evidence_quality == pytest.approx(original.evidence_quality)
    assert decoded.tool_efficiency == pytest.approx(original.tool_efficiency)
    assert decoded.steps == original.steps

    corrupted_crc = encoded.clone()
    corrupted_crc[10] += 1.0
    assert decode_marker_row(corrupted_crc, mask) is None

    contaminated_tail = encoded.clone()
    contaminated_tail[-1] = 0.01
    assert decode_marker_row(contaminated_tail, mask) is None


def test_marker_rejects_positive_process_or_failure_ranking_scores() -> None:
    mask = _mask()
    with pytest.raises(ValueError, match="invalid WSI TrajectoryRL trajectory signal"):
        encode_marker_row(_signal(gate=1, process=(0.01, 0.0)), mask)
    with pytest.raises(ValueError, match="invalid WSI TrajectoryRL trajectory signal"):
        encode_marker_row(
            _signal(gate=0, format_score=1.0, evidence_quality=1.0, tool_efficiency=1.0),
            mask,
        )
    decoded = decode_marker_row(encode_marker_row(_signal(gate=0, format_score=1.0), mask), mask)
    assert decoded is not None and decoded.format_score == pytest.approx(1.0)


def test_encode_rejects_tool_or_padding_span() -> None:
    mask = _mask()
    mask[14:18] = 0
    bad = TrajectorySignal(
        gate=0,
        format_score=0.0,
        steps=(AssistantStepSignal(13, 16, -0.5),),
    )
    with pytest.raises(ValueError, match="invalid WSI TrajectoryRL trajectory signal"):
        encode_marker_row(bad, mask)


def test_mixed_gate_combines_binary_grpo_format_auxiliary_and_local_penalty() -> None:
    advantages = _compute(
        [
            _signal(gate=0, process=(-0.25, 0.0)),
            _signal(gate=1, evidence_quality=1.0, tool_efficiency=1.0),
        ]
    )

    outcome = 1.0 / (2.0**0.5)
    format_auxiliary = 0.2 / (2.0**0.5)
    assert _action_mean(advantages, 0, (10, 13)) == pytest.approx(-outcome - format_auxiliary - 0.25 / 3.0, rel=2e-5)
    assert _action_mean(advantages, 0, (20, 24)) == pytest.approx(-outcome - format_auxiliary, rel=2e-5)
    assert _action_mean(advantages, 1, (10, 13)) == pytest.approx(outcome + format_auxiliary, rel=2e-5)
    assert _action_mean(advantages, 1, (20, 24)) == pytest.approx(outcome + format_auxiliary, rel=2e-5)

    # response_mask includes these valid response tokens, but no assistant span does.
    assert torch.count_nonzero(advantages[:, :10]) == 0
    assert torch.count_nonzero(advantages[:, 13:20]) == 0
    assert torch.count_nonzero(advantages[:, 24:]) == 0


def test_all_failure_group_has_zero_relative_advantage_and_only_violations() -> None:
    advantages = _compute(
        [
            _signal(gate=0, process=(-0.25, 0.0)),
            _signal(gate=0, process=(0.0, 0.0)),
        ]
    )
    assert _action_mean(advantages, 0, (10, 13)) == pytest.approx(-0.25 / 3.0)
    assert _action_mean(advantages, 0, (20, 24)) == pytest.approx(0.0)
    assert _action_mean(advantages, 1, (10, 13)) == pytest.approx(0.0)
    assert _action_mean(advantages, 1, (20, 24)) == pytest.approx(0.0)
    assert not bool((advantages > 0).any())


def test_format_ranking_trains_gate_zero_groups_without_crediting_correctness() -> None:
    advantages = _compute(
        [
            _signal(gate=0, format_score=0.0),
            _signal(gate=0, format_score=1.0),
        ]
    )

    expected = 0.2 / (2.0**0.5)
    assert _action_mean(advantages, 0, (10, 13)) == pytest.approx(-expected, rel=2e-5)
    assert _action_mean(advantages, 1, (20, 24)) == pytest.approx(expected, rel=2e-5)


def test_all_success_group_ranks_evidence_quality_and_tool_efficiency() -> None:
    advantages = _compute(
        [
            _signal(gate=1, evidence_quality=0.8, tool_efficiency=1.0),
            _signal(gate=1, evidence_quality=1.0, tool_efficiency=1.0),
        ]
    )
    expected = 1.0 / (2.0**0.5)
    assert _action_mean(advantages, 0, (10, 13)) == pytest.approx(-expected, rel=2e-5)
    assert _action_mean(advantages, 1, (20, 24)) == pytest.approx(expected, rel=2e-5)


def test_format_ranking_is_auxiliary_and_can_be_disabled() -> None:
    advantages = _compute(
        [
            _signal(gate=1, format_score=0.0, evidence_quality=1.0, tool_efficiency=1.0),
            _signal(gate=1, format_score=1.0, evidence_quality=1.0, tool_efficiency=1.0),
        ]
    )
    expected = 0.2 / (2.0**0.5)
    assert _action_mean(advantages, 0, (10, 13)) == pytest.approx(-expected, rel=2e-5)
    assert _action_mean(advantages, 1, (20, 24)) == pytest.approx(expected, rel=2e-5)

    disabled = _compute(
        [
            _signal(gate=1, format_score=0.0, evidence_quality=1.0, tool_efficiency=1.0),
            _signal(gate=1, format_score=1.0, evidence_quality=1.0, tool_efficiency=1.0),
        ],
        config={"wsi_trajectory_rl": {"tool_protocol_weight": 0.0}},
    )
    assert torch.count_nonzero(disabled) == 0


def test_variance_free_groups_have_no_positive_signal() -> None:
    all_success = _compute(
        [
            _signal(gate=1, evidence_quality=1.0, tool_efficiency=1.0),
            _signal(gate=1, evidence_quality=1.0, tool_efficiency=1.0),
        ]
    )
    all_failure = _compute([_signal(gate=0), _signal(gate=0)])
    assert torch.count_nonzero(all_success) == 0
    assert torch.count_nonzero(all_failure) == 0


def test_simplified_scalar_transport_accepts_negative_rewards() -> None:
    scores = [1.2, 0.2, -0.16, -0.5]
    signals = [
        _signal(
            gate=0,
            format_score=score,
            process=(0.0, 0.0),
            evidence_quality=0.0,
            tool_efficiency=0.0,
        )
        for score in scores
    ]
    advantages = _compute(
        signals,
        config={"wsi_trajectory_rl": {"tool_protocol_weight": 1.0}},
    )
    values = torch.tensor(scores, dtype=torch.float32)
    expected = (values - values.mean()) / values.std(unbiased=True)
    for row in range(len(scores)):
        assert _action_mean(advantages, row, (10, 13)) == pytest.approx(
            expected[row].item(), rel=2e-5
        )
        assert _action_mean(advantages, row, (20, 24)) == pytest.approx(
            expected[row].item(), rel=2e-5
        )


def test_one_corrupted_row_fails_the_whole_prompt_group_closed() -> None:
    signals = [_signal(gate=0), _signal(gate=1)]
    markers, masks = _batch(signals)
    markers[0, 10] += 1.0
    advantages, _ = compute_wsi_trajectory_rl_advantage(markers, masks, ["same", "same"], None)
    assert torch.count_nonzero(advantages) == 0


def test_batch_reordering_preserves_group_results() -> None:
    signals = [
        _signal(gate=0, process=(-0.25, 0.0)),
        _signal(gate=1, evidence_quality=1.0, tool_efficiency=1.0),
        _signal(gate=0),
        _signal(gate=0, process=(0.0, -0.10)),
    ]
    indices = ["mixed", "mixed", "failure", "failure"]
    baseline = _compute(signals, indices)

    permutation = [2, 0, 3, 1]
    reordered = _compute(
        [signals[i] for i in permutation],
        [indices[i] for i in permutation],
    )
    inverse = torch.argsort(torch.tensor(permutation))
    torch.testing.assert_close(reordered[inverse], baseline)


def test_missing_index_and_wrong_shape_fail_closed_or_raise_clearly() -> None:
    markers, masks = _batch([_signal(gate=0), _signal(gate=1)])
    advantages, _ = compute_wsi_trajectory_rl_advantage(markers, masks, None, None)
    assert torch.count_nonzero(advantages) == 0

    with pytest.raises(ValueError, match="rank-2"):
        compute_wsi_trajectory_rl_advantage(markers[0], masks[0], ["x"], None)


def test_expected_group_size_fails_incomplete_prompt_group_closed() -> None:
    response_mask = torch.ones((7, 64), dtype=torch.int64)
    marker = encode_marker_row(
        TrajectorySignal(
            gate=1,
            format_score=1.0,
            steps=(AssistantStepSignal(20, 24, 0.0),),
            evidence_quality=1.0,
            tool_efficiency=1.0,
        ),
        response_mask[0],
    )
    token_rewards = torch.stack([marker.clone() for _ in range(7)])
    advantages, returns = compute_wsi_trajectory_rl_advantage(
        token_rewards,
        response_mask,
        index=["prompt"] * 7,
        config={"wsi_trajectory_rl": {"expected_group_size": 8}},
    )
    assert torch.count_nonzero(advantages) == 0
    assert torch.count_nonzero(returns) == 0
