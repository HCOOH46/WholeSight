"""Trajectory-level reward distilled from the effective WSI signals."""

from __future__ import annotations

import math


def compute_simplified_reward(
    *,
    accuracy: float,
    protocol: float,
    process: float,
) -> dict[str, float]:
    """Return ``accuracy + 0.20 * protocol + process``."""

    values = {
        "accuracy": accuracy,
        "protocol": protocol,
        "process": process,
    }
    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"{name} must be finite numeric")
    accuracy = float(accuracy)
    protocol = float(protocol)
    process = float(process)
    if accuracy not in (0.0, 1.0):
        raise ValueError("accuracy must be binary")
    if not 0.0 <= protocol <= 1.0:
        raise ValueError("protocol must be in [0,1]")
    if process > 0.0:
        raise ValueError("process must be non-positive")
    return {
        "score": accuracy + 0.20 * protocol + process,
        "acc": accuracy,
        "protocol": protocol,
        "process": process,
    }
