"""External verl components for WSI trajectory-reward training.

Set ``VERL_USE_EXTERNAL_MODULES=scripts.trajectory_rl_wsi`` before importing
``verl`` so the estimator and reward manager are registered without changing
verl core files.
"""

from .advantage import (
    AssistantStepSignal,
    TrajectorySignal,
    compute_wsi_trajectory_rl_advantage,
    decode_marker_row,
    encode_marker_row,
)
from .monitoring import install_trajectory_rl_metrics_patch
from .reward_manager import WsiTrajectoryRLRewardManager
from .simplified_reward import compute_simplified_reward

install_trajectory_rl_metrics_patch()

__all__ = [
    "AssistantStepSignal",
    "TrajectorySignal",
    "WsiTrajectoryRLRewardManager",
    "compute_wsi_trajectory_rl_advantage",
    "decode_marker_row",
    "encode_marker_row",
    "compute_simplified_reward",
]
