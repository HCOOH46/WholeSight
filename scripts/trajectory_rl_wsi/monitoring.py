"""Expose real TrajectoryRL rewards to the standard console/W&B trainer logger."""

from __future__ import annotations

from functools import wraps
from typing import Any

import numpy as np


REWARD_EXTRA_KEYS = (
    "r_answer",
    "r_evidence",
    "r_format",
    "r_tool_protocol",
    "r_process",
    "r_gate",
)
_TRANSPORT_METRIC_PREFIXES = ("critic/score/", "critic/rewards/")


def add_trajectory_rl_metrics(metrics: dict[str, Any], batch: Any) -> dict[str, Any]:
    """Replace marker sums with reward, protocol, and audit diagnostics."""

    non_tensor = getattr(batch, "non_tensor_batch", {})
    if not all(key in non_tensor for key in REWARD_EXTRA_KEYS):
        return metrics

    for key in [
        name
        for name in metrics
        if any(name.startswith(prefix) for prefix in _TRANSPORT_METRIC_PREFIXES)
    ]:
        metrics.pop(key)

    for key in REWARD_EXTRA_KEYS:
        values = np.asarray(non_tensor[key], dtype=np.float32)
        if values.size == 0 or not bool(np.isfinite(values).all()):
            raise ValueError(f"invalid TrajectoryRL monitoring values for {key}")
        prefix = f"trajectory_rl/reward/{key}"
        metrics[f"{prefix}_mean"] = float(np.mean(values))
        metrics[f"{prefix}_std"] = float(np.std(values))
        metrics[f"{prefix}_min"] = float(np.min(values))
        metrics[f"{prefix}_max"] = float(np.max(values))

    telemetry = getattr(batch, "meta_info", {}).get(
        "wsi_trajectory_rl_reward_telemetry",
        {},
    )
    if telemetry:
        if not isinstance(telemetry, dict):
            raise ValueError("TrajectoryRL monitoring telemetry must be a mapping")
        for key, value in telemetry.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"TrajectoryRL telemetry {key} must be numeric")
            if not np.isfinite(float(value)):
                raise ValueError(f"TrajectoryRL telemetry {key} must be finite")
            if key.startswith("marker_") or key == "batch_size":
                namespace = "transport"
            elif key.startswith("r_"):
                namespace = "reward_batch"
            else:
                namespace = "audit"
            metrics[f"trajectory_rl/{namespace}/{key}"] = float(value)

    metrics["trajectory_rl/transport/marker_scores_hidden"] = 1.0
    return metrics


def install_trajectory_rl_metrics_patch() -> None:
    """Patch the metric extension point before ray_trainer imports it."""

    from verl.trainer.ppo import metric_utils

    original = metric_utils.compute_data_metrics
    if getattr(original, "_wsi_trajectory_rl_monitoring", False):
        return

    @wraps(original)
    def monitored_compute_data_metrics(*args: Any, **kwargs: Any) -> dict[str, Any]:
        metrics = original(*args, **kwargs)
        batch = kwargs.get("batch") if "batch" in kwargs else args[0]
        return add_trajectory_rl_metrics(metrics, batch)

    monitored_compute_data_metrics._wsi_trajectory_rl_monitoring = True
    metric_utils.compute_data_metrics = monitored_compute_data_metrics
