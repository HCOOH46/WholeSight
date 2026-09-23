"""Dataset-neutral reward fallback.

This distribution expects a registered or custom reward manager. It does not
ship benchmark-specific scorers.
"""

from __future__ import annotations


def default_compute_score(*args, **kwargs):
    raise NotImplementedError(
        "Configure a registered or custom reward manager for this task"
    )


def get_default_compute_score(reward_name: str | None):
    return default_compute_score


__all__ = ["default_compute_score", "get_default_compute_score"]
