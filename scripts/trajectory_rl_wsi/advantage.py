"""TrajectoryRL-style gated process advantages transported through a reward tensor.

This module is deliberately external to :mod:`verl`. The generic custom
advantage hook receives only ``token_level_rewards``, ``response_mask``,
``index`` and ``config``. A reward manager can therefore use
:func:`encode_marker_row` to place a validated, transport-only record in each
reward row. The tensor must not contain ordinary token rewards or an in-reward
KL term.

The gate is strict correctness: answer correctness, complete evidence, and a
valid terminal format must all hold. Mixed groups receive ordinary GRPO from
that binary gate; all-success groups may additionally rank evidence quality
and tool efficiency. Independently, a bounded graded tool-protocol score is
group-normalized in every prompt group, including all-failure groups, so
on-policy malformed calls teach the model the better syntax. Direct protocol
violations remain local non-positive penalties on the offending assistant
span.

A well-formed wrong trajectory can therefore receive only the bounded
tool-protocol auxiliary advantage, never correctness or evidence credit.
Advantages are written only to explicitly encoded assistant action spans, so
tool observations remain masked even when the response mask contains them.
"""

from __future__ import annotations

import math
import struct
import zlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Hashable, Sequence

import torch

from verl.trainer.ppo.core_algos import register_adv_est


_MAGIC_A = 17293.0
_MAGIC_B = -23117.0
_CODEC_VERSION = 2
_FIXED_HEADER_CELLS = 10
_CRC_CELLS = 2
_STEP_CELLS = 3
_MAX_ABS_PROCESS_REWARD = 16.0


@dataclass(frozen=True)
class AssistantStepSignal:
    """One trainable assistant action and its local process reward.

    ``start`` is inclusive and ``end`` is exclusive in response-token
    coordinates. Spans must be ordered, non-overlapping and fully selected by
    ``response_mask``.
    """

    start: int
    end: int
    process_reward: float


@dataclass(frozen=True)
class TrajectorySignal:
    """Decoded transport payload for one sampled trajectory."""

    gate: int
    format_score: float
    steps: tuple[AssistantStepSignal, ...]
    evidence_quality: float = 0.0
    tool_efficiency: float = 0.0


def _as_exact_int(value: float) -> int | None:
    if not math.isfinite(value) or not float(value).is_integer():
        return None
    return int(value)


def _crc32_cells(cells: Sequence[float]) -> int:
    payload = struct.pack(f"<{len(cells)}f", *cells)
    return zlib.crc32(payload) & 0xFFFFFFFF


def _canonical_float32(values: Sequence[float]) -> list[float]:
    return torch.tensor(values, dtype=torch.float32).tolist()


def _valid_binary_mask(mask: torch.Tensor) -> bool:
    if mask.ndim != 1 or not bool(torch.isfinite(mask).all()):
        return False
    return bool(torch.logical_or(mask == 0, mask == 1).all())


def _validate_signal(signal: TrajectorySignal, response_mask: torch.Tensor) -> bool:
    if signal.gate not in (0, 1):
        return False
    # ``format_score`` is the legacy graded scalar transport channel. Reward
    # adapters may place a finite trajectory-level scalar here; the unchanged
    # estimator centers and normalizes it within each prompt group.
    if not math.isfinite(signal.format_score):
        return False
    if not math.isfinite(signal.evidence_quality) or not 0.0 <= signal.evidence_quality <= 1.0:
        return False
    if not math.isfinite(signal.tool_efficiency) or not 0.0 <= signal.tool_efficiency <= 1.0:
        return False
    if signal.gate == 0 and (
        signal.evidence_quality != 0.0
        or signal.tool_efficiency != 0.0
    ):
        return False
    if not signal.steps or not _valid_binary_mask(response_mask):
        return False

    previous_end = 0
    response_length = response_mask.numel()
    for step in signal.steps:
        if isinstance(step.start, bool) or isinstance(step.end, bool):
            return False
        if not isinstance(step.start, int) or not isinstance(step.end, int):
            return False
        if step.start < previous_end or step.end <= step.start or step.end > response_length:
            return False
        if not math.isfinite(step.process_reward):
            return False
        if not -_MAX_ABS_PROCESS_REWARD <= step.process_reward <= 0.0:
            return False
        if not bool((response_mask[step.start : step.end] == 1).all()):
            return False
        previous_end = step.end
    return True


def encode_marker_row(
    signal: TrajectorySignal,
    response_mask: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Encode one trajectory signal as a fail-closed reward-tensor row.

    The entire returned row is transport data. Callers must not add a scalar
    outcome reward, token reward, or KL penalty afterward. Float32 and float64
    are accepted because all integer fields and CRC halves are exactly
    representable in those dtypes.
    """

    if response_mask.ndim != 1:
        raise ValueError("response_mask must be one-dimensional")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("marker transport requires float32 or float64")

    mask_cpu = response_mask.detach().to(device="cpu")
    if not _validate_signal(signal, mask_cpu):
        raise ValueError("invalid WSI TrajectoryRL trajectory signal")

    total_cells = _FIXED_HEADER_CELLS + len(signal.steps) * _STEP_CELLS + _CRC_CELLS
    if total_cells > response_mask.numel():
        raise ValueError(
            f"response length {response_mask.numel()} cannot hold {total_cells} marker cells"
        )

    cells: list[float] = [
        _MAGIC_A,
        _MAGIC_B,
        float(_CODEC_VERSION),
        float(total_cells),
        float(signal.gate),
        float(signal.format_score),
        float(signal.evidence_quality),
        float(signal.tool_efficiency),
        float(len(signal.steps)),
        0.0,
    ]
    for step in signal.steps:
        cells.extend((float(step.start), float(step.end), float(step.process_reward)))
    cells = _canonical_float32(cells)
    crc = _crc32_cells(cells[2:])
    cells.extend((float(crc & 0xFFFF), float((crc >> 16) & 0xFFFF)))

    target_device = response_mask.device if device is None else torch.device(device)
    encoded = torch.zeros(response_mask.numel(), dtype=dtype, device=target_device)
    encoded[:total_cells] = torch.tensor(cells, dtype=dtype, device=target_device)
    return encoded


def decode_marker_row(
    marker_row: torch.Tensor,
    response_mask: torch.Tensor,
) -> TrajectorySignal | None:
    """Decode one marker row, returning ``None`` on any contract violation.

    No best-effort recovery is attempted. Besides header and CRC validation,
    this rejects nonzero data after the declared payload. Consequently an
    accidentally added KL/reward signal fails closed instead of silently
    changing the gate statistics.
    """

    if marker_row.ndim != 1 or marker_row.dtype not in (torch.float32, torch.float64):
        return None
    if marker_row.shape != response_mask.shape:
        return None

    row = marker_row.detach().to(device="cpu", dtype=torch.float32)
    mask = response_mask.detach().to(device="cpu")
    if row.numel() < _FIXED_HEADER_CELLS + _CRC_CELLS:
        return None
    if not _valid_binary_mask(mask) or not bool(torch.isfinite(row).all()):
        return None
    if float(row[0]) != _MAGIC_A or float(row[1]) != _MAGIC_B:
        return None

    version = _as_exact_int(float(row[2]))
    total_cells = _as_exact_int(float(row[3]))
    gate = _as_exact_int(float(row[4]))
    step_count = _as_exact_int(float(row[8]))
    reserved = _as_exact_int(float(row[9]))
    if version != _CODEC_VERSION or gate not in (0, 1) or reserved != 0:
        return None
    if total_cells is None or step_count is None or step_count <= 0:
        return None
    expected_cells = _FIXED_HEADER_CELLS + step_count * _STEP_CELLS + _CRC_CELLS
    if total_cells != expected_cells or total_cells > row.numel():
        return None
    if bool(torch.count_nonzero(row[total_cells:])):
        return None

    crc_low = _as_exact_int(float(row[total_cells - 2]))
    crc_high = _as_exact_int(float(row[total_cells - 1]))
    if (
        crc_low is None
        or crc_high is None
        or not 0 <= crc_low <= 0xFFFF
        or not 0 <= crc_high <= 0xFFFF
    ):
        return None
    cells = row[: total_cells - _CRC_CELLS].tolist()
    expected_crc = crc_low | (crc_high << 16)
    if _crc32_cells(cells[2:]) != expected_crc:
        return None

    format_score = float(row[5])
    evidence_quality = float(row[6])
    tool_efficiency = float(row[7])
    steps: list[AssistantStepSignal] = []
    cursor = _FIXED_HEADER_CELLS
    for _ in range(step_count):
        start = _as_exact_int(float(row[cursor]))
        end = _as_exact_int(float(row[cursor + 1]))
        process_reward = float(row[cursor + 2])
        if start is None or end is None:
            return None
        steps.append(AssistantStepSignal(start, end, process_reward))
        cursor += _STEP_CELLS

    signal = TrajectorySignal(
        gate=gate,
        format_score=format_score,
        steps=tuple(steps),
        evidence_quality=evidence_quality,
        tool_efficiency=tool_efficiency,
    )
    return signal if _validate_signal(signal, mask) else None


def _index_list(index: Any, batch_size: int) -> list[Hashable] | None:
    if index is None:
        return None
    if isinstance(index, torch.Tensor):
        if index.ndim != 1:
            return None
        values = index.detach().to(device="cpu").tolist()
    elif hasattr(index, "tolist"):
        values = index.tolist()
    else:
        try:
            values = list(index)
        except TypeError:
            return None
    if not isinstance(values, list) or len(values) != batch_size:
        return None
    try:
        for value in values:
            hash(value)
    except TypeError:
        return None
    return values


def _config_value(config: Any, name: str, default: Any) -> Any:
    if config is None:
        return default

    section = None
    try:
        section = config.get("wsi_trajectory_rl", None)
    except (AttributeError, TypeError):
        section = getattr(config, "wsi_trajectory_rl", None)
    if section is not None:
        try:
            value = section.get(name, default)
        except (AttributeError, TypeError):
            value = getattr(section, name, default)
        if value is not None:
            return value

    direct_name = f"wsi_trajectory_rl_{name}"
    try:
        value = config.get(direct_name, default)
    except (AttributeError, TypeError):
        value = getattr(config, direct_name, default)
    return default if value is None else value


def _normalized(
    values: torch.Tensor,
    *,
    epsilon: float,
    normalize_by_std: bool,
    std_unbiased: bool = True,
) -> torch.Tensor | None:
    """Center group values, returning None unless a real variance exists."""

    if values.numel() < 2 or not bool(torch.isfinite(values).all()):
        return None
    if float(torch.max(values) - torch.min(values)) <= epsilon:
        return None
    centered = values - torch.mean(values)
    if not normalize_by_std:
        return centered
    std = torch.std(values, unbiased=std_unbiased)
    if not bool(torch.isfinite(std)) or float(std) <= epsilon:
        return None
    return centered / (std + epsilon)


def _action_mask(
    signal: TrajectorySignal,
    *,
    response_length: int,
    device: torch.device,
) -> torch.Tensor:
    mask = torch.zeros(response_length, dtype=torch.bool, device=device)
    for step in signal.steps:
        mask[step.start : step.end] = True
    return mask


@register_adv_est("wsi_trajectory_rl")
def compute_wsi_trajectory_rl_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: Any,
    config: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute gated outcome/process advantages from marker-encoded rewards.

    The signature intentionally uses only the four fields passed by verl's
    generic external estimator path. Invalid rows fail the whole prompt group
    closed, since partial group normalization would change valid rows' signal.
    """

    if token_level_rewards.ndim != 2 or response_mask.ndim != 2:
        raise ValueError("token_level_rewards and response_mask must be rank-2")
    if token_level_rewards.shape != response_mask.shape:
        raise ValueError("token_level_rewards and response_mask shapes must match")

    batch_size, response_length = token_level_rewards.shape
    advantages = torch.zeros_like(token_level_rewards, dtype=torch.float32)
    indices = _index_list(index, batch_size)
    if indices is None:
        return advantages, advantages.clone()

    rewards_cpu = token_level_rewards.detach().to(device="cpu", dtype=torch.float32)
    masks_cpu = response_mask.detach().to(device="cpu")
    decoded = [decode_marker_row(rewards_cpu[i], masks_cpu[i]) for i in range(batch_size)]

    groups: dict[Hashable, list[int]] = defaultdict(list)
    for row_index, prompt_index in enumerate(indices):
        groups[prompt_index].append(row_index)

    epsilon = float(_config_value(config, "epsilon", 1e-6))
    tool_protocol_weight = float(
        _config_value(
            config,
            "tool_protocol_weight",
            _config_value(config, "format_weight", 0.20),
        )
    )
    evidence_quality_weight = float(
        _config_value(config, "evidence_quality_weight", 1.0)
    )
    tool_efficiency_weight = float(
        _config_value(config, "tool_efficiency_weight", 0.25)
    )
    normalize_by_std = bool(
        _config_value(
            config,
            "norm_adv_by_std",
            _config_value(config, "norm_adv_by_std_in_grpo", True),
        )
    )
    expected_group_size = int(_config_value(config, "expected_group_size", 0))
    if expected_group_size < 0:
        raise ValueError("wsi_trajectory_rl expected_group_size must be nonnegative")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("wsi_trajectory_rl epsilon must be finite and positive")
    for name, value in (
        ("tool_protocol_weight", tool_protocol_weight),
        ("evidence_quality_weight", evidence_quality_weight),
        ("tool_efficiency_weight", tool_efficiency_weight),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"wsi_trajectory_rl {name} must be finite and nonnegative")

    for group_rows in groups.values():
        if expected_group_size and len(group_rows) != expected_group_size:
            continue
        signals = [decoded[row] for row in group_rows]
        if any(signal is None for signal in signals):
            continue
        valid_signals = [signal for signal in signals if signal is not None]
        action_masks = [
            _action_mask(signal, response_length=response_length, device=advantages.device)
            for signal in valid_signals
        ]
        gates = [signal.gate for signal in valid_signals]

        # These are direct, local violation penalties only. They are never
        # group-normalized, so an all-failure group cannot turn a smaller
        # violation into a positive relative advantage.
        for local_index, (row, signal) in enumerate(zip(group_rows, valid_signals, strict=True)):
            for step in signal.steps:
                if step.process_reward < 0.0:
                    span_length = step.end - step.start
                    advantages[row, step.start : step.end] += step.process_reward / span_length

        if 0 in gates and 1 in gates:
            gate_values = torch.tensor(gates, dtype=torch.float32, device=advantages.device)
            gate_advantages = _normalized(
                gate_values,
                epsilon=epsilon,
                normalize_by_std=normalize_by_std,
            )
            if gate_advantages is not None:
                for local_index, row in enumerate(group_rows):
                    advantages[row, action_masks[local_index]] += gate_advantages[local_index]
        elif all(gate == 1 for gate in gates):
            quality_values = torch.tensor(
                [
                    evidence_quality_weight * signal.evidence_quality
                    + tool_efficiency_weight * signal.tool_efficiency
                    for signal in valid_signals
                ],
                dtype=torch.float32,
                device=advantages.device,
            )
            quality_advantages = _normalized(
                quality_values,
                epsilon=epsilon,
                normalize_by_std=normalize_by_std,
            )
            if quality_advantages is not None:
                for local_index, row in enumerate(group_rows):
                    advantages[row, action_masks[local_index]] += quality_advantages[local_index]

        # The transport field retains its v2 name for checkpoint compatibility;
        # its value is now the graded tool-protocol score, not terminal XML format.
        if tool_protocol_weight > 0:
            tool_protocol_values = torch.tensor(
                [signal.format_score for signal in valid_signals],
                dtype=torch.float32,
                device=advantages.device,
            )
            tool_protocol_advantages = _normalized(
                tool_protocol_values,
                epsilon=epsilon,
                normalize_by_std=normalize_by_std,
            )
            if tool_protocol_advantages is not None:
                for local_index, row in enumerate(group_rows):
                    advantages[row, action_masks[local_index]] += (
                        tool_protocol_weight * tool_protocol_advantages[local_index]
                    )


    advantages *= response_mask.to(device=advantages.device, dtype=advantages.dtype)
    return advantages, advantages.clone()
