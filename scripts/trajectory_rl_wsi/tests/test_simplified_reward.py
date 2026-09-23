from __future__ import annotations

import pytest

from scripts.trajectory_rl_wsi.simplified_reward import compute_simplified_reward


@pytest.mark.parametrize(
    ("accuracy", "protocol", "process", "score"),
    [
        (0.0, 0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0, 0.2),
        (1.0, 1.0, -0.5, 0.7),
        (0.0, 0.45, -0.25, -0.16),
    ],
)
def test_reward_formula(accuracy, protocol, process, score) -> None:
    result = compute_simplified_reward(
        accuracy=accuracy,
        protocol=protocol,
        process=process,
    )
    assert result["score"] == pytest.approx(score)
