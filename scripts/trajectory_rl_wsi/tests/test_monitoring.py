from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.trajectory_rl_wsi.monitoring import (
    REWARD_EXTRA_KEYS,
    add_trajectory_rl_metrics,
)
from verl.trainer.ppo import metric_utils


def _batch() -> SimpleNamespace:
    rewards = {
        key: np.asarray([index / 10.0, (index + 1) / 10.0], dtype=np.float32)
        for index, key in enumerate(REWARD_EXTRA_KEYS)
    }
    return SimpleNamespace(
        non_tensor_batch=rewards,
        meta_info={
            "wsi_trajectory_rl_reward_telemetry": {
                "batch_size": 2,
                "marker_decode_success": 2,
                "marker_decode_rate": 1.0,
                "r_gate_mean": 0.5,
                "audit_terminal_format_valid_rate": 0.75,
            }
        },
    )


def test_package_installs_metric_hook() -> None:
    assert getattr(metric_utils.compute_data_metrics, "_wsi_trajectory_rl_monitoring", False)


def test_add_trajectory_rl_metrics_replaces_marker_scores_with_real_rewards() -> None:
    metrics = {
        "critic/score/mean": 99.0,
        "critic/rewards/mean": 98.0,
        "actor/grad_norm": 1.5,
    }

    output = add_trajectory_rl_metrics(metrics, _batch())

    assert output is metrics
    assert "critic/score/mean" not in output
    assert "critic/rewards/mean" not in output
    assert output["actor/grad_norm"] == 1.5
    assert output["trajectory_rl/reward/r_answer_mean"] == pytest.approx(0.05)
    assert output["trajectory_rl/reward/r_gate_max"] == pytest.approx(0.6)
    assert output["trajectory_rl/transport/batch_size"] == 2.0
    assert output["trajectory_rl/transport/marker_decode_rate"] == 1.0
    assert output["trajectory_rl/reward_batch/r_gate_mean"] == 0.5
    assert output["trajectory_rl/audit/audit_terminal_format_valid_rate"] == 0.75
    assert output["trajectory_rl/transport/marker_scores_hidden"] == 1.0


def test_add_trajectory_rl_metrics_ignores_unrelated_batches() -> None:
    metrics = {"critic/score/mean": 1.0}
    batch = SimpleNamespace(non_tensor_batch={}, meta_info={})
    assert add_trajectory_rl_metrics(metrics, batch) == {"critic/score/mean": 1.0}
