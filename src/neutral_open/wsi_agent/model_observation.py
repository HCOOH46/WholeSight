from __future__ import annotations

import json
from typing import Any


def model_visible_observation(observation: dict[str, Any]) -> str:
    """Render the canonical compact JSON shown to both SFT and rollout models."""

    if not observation.get("ok"):
        return json.dumps(
            {
                "ok": False,
                "call_id": observation.get("call_id"),
                "error": observation.get("error"),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    data = observation.get("data") or {}
    if observation.get("tool_name") == "navigate_with_keep":
        compact = {
            "ok": True,
            "call_id": observation["call_id"],
            "keywords": data.get("keywords"),
            "views": [
                {
                    "rank": view["rank"],
                    "view_id": view["view_id"],
                    "bbox_l0": view["bbox_l0"],
                    "mean_similarity": view["ranking"]["mean_similarity"],
                }
                for view in data.get("views", [])
            ],
        }
    else:
        compact = {
            "ok": True,
            "call_id": observation["call_id"],
            "crop_id": data.get("crop_id"),
            "parent_view_id": data.get("parent_view_id"),
            "requested_bbox_2d": data.get("requested_bbox_2d"),
            "effective_bbox_l0": data.get("effective_bbox_l0"),
            "output_size_at_target": data.get("output_size_at_target"),
            "adjustments": data.get("adjustments"),
        }
        if isinstance(data.get("fork_evidence"), dict):
            compact["fork_evidence"] = data["fork_evidence"]
        if isinstance(data.get("fork_handoff"), dict):
            compact["fork_handoff"] = data["fork_handoff"]
    return json.dumps(compact, ensure_ascii=False, sort_keys=True)


def model_tool_response_text(observation: dict[str, Any]) -> str:
    """Match the exact text prefix and compact JSON used by the SFT snapshots."""

    return "Tool observation: " + model_visible_observation(observation)
