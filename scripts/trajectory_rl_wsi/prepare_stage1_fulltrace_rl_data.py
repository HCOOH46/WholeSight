from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from neutral_open.wsi_agent.native_prompt import (
    FULLTRACE_V5_TERMINAL_CONTRACT,
    NATIVE_SYSTEM_PROMPT,
    render_native_system_prompt,
)


_OLD_CHOICE_SUFFIX = (
    "End with a normal assistant response containing only the allowed option letter."
)
_FULLTRACE_V5_CHOICE_SUFFIX = (
    "The terminal <answer>...</answer> block must contain only one allowed option "
    "letter."
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _migrate_row(row: dict[str, Any], *, split: str) -> dict[str, Any]:
    migrated = copy.deepcopy(row)
    if migrated.get("agent_name") != "wsi_trajectory_rl_rl":
        raise ValueError("single Stage1 source must use agent_name=wsi_trajectory_rl_rl")
    prompt = migrated.get("prompt")
    if (
        not isinstance(prompt, list)
        or len(prompt) != 2
        or [message.get("role") for message in prompt] != ["system", "user"]
    ):
        raise ValueError("source prompt must contain exactly system,user")
    if prompt[0].get("content") != NATIVE_SYSTEM_PROMPT:
        raise ValueError("source system prompt differs from the canonical Stage1 base")
    user_content = prompt[1].get("content")
    if not isinstance(user_content, str) or not user_content.endswith(_OLD_CHOICE_SUFFIX):
        raise ValueError("source user prompt has an unexpected terminal suffix")

    prompt[0]["content"] = render_native_system_prompt(
        terminal_contract=FULLTRACE_V5_TERMINAL_CONTRACT
    )
    prompt[1]["content"] = (
        user_content[: -len(_OLD_CHOICE_SUFFIX)] + _FULLTRACE_V5_CHOICE_SUFFIX
    )

    extra = migrated.get("extra_info")
    if not isinstance(extra, dict) or extra.get("question_kind") != "choice":
        raise ValueError("Stage1 TrajectoryRL training currently supports choice rows only")
    if not isinstance(extra.get("tools_kwargs"), dict):
        raise ValueError("source row is missing tools_kwargs")
    source_protocol = extra.get("rl_protocol")
    extra["source_rl_protocol"] = source_protocol
    extra["rl_protocol"] = "stage1_standalone_fulltrace_v5"
    extra["terminal_contract"] = FULLTRACE_V5_TERMINAL_CONTRACT
    extra["answer_contract"] = FULLTRACE_V5_TERMINAL_CONTRACT
    extra["split"] = split
    return migrated


def _distinct_slide_canary(rows: list[dict[str, Any]], size: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        slide_id = row["extra_info"].get("slide_id")
        if not isinstance(slide_id, str) or not slide_id or slide_id in seen:
            continue
        seen.add(slide_id)
        selected.append(copy.deepcopy(row))
        if len(selected) == size:
            return selected
    raise ValueError(f"cannot select {size} distinct-slide canary rows")


def _write(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Migrate immutable single-agent TrajectoryRL rows to Stage1 fulltrace-v5."
    )
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--canary-size", type=int, default=8)
    args = parser.parse_args()

    source_root = Path(args.source_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite output root: {output_root}")
    if args.canary_size <= 0:
        raise ValueError("canary-size must be positive")

    outputs: dict[str, Any] = {}
    migrated_by_split: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "val"):
        source = source_root / f"{split}.parquet"
        rows = pq.read_table(source).to_pylist()
        migrated = [_migrate_row(row, split=split) for row in rows]
        target = output_root / f"{split}.parquet"
        _write(migrated, target)
        migrated_by_split[split] = migrated
        outputs[split] = {
            "rows": len(migrated),
            "source": str(source),
            "source_sha256": _sha256(source),
            "target": str(target),
            "target_sha256": _sha256(target),
        }

    canary = _distinct_slide_canary(
        migrated_by_split["train"], args.canary_size
    )
    canary_path = output_root / "canary" / "canary.parquet"
    _write(canary, canary_path)
    outputs["canary"] = {
        "rows": len(canary),
        "target": str(canary_path),
        "target_sha256": _sha256(canary_path),
    }

    strict_system = render_native_system_prompt(
        terminal_contract=FULLTRACE_V5_TERMINAL_CONTRACT
    )
    manifest = {
        "schema_version": "wsi-trajectory_rl-stage1-fulltrace-v5-data-v1",
        "source_root": str(source_root),
        "output_root": str(output_root),
        "terminal_contract": FULLTRACE_V5_TERMINAL_CONTRACT,
        "system_prompt_sha256": hashlib.sha256(strict_system.encode()).hexdigest(),
        "prompt_policy": (
            "preserve source question/options byte-for-byte; replace only the "
            "audited terminal suffix and append the canonical Stage1 fulltrace-v5 "
            "system contract"
        ),
        "tools_kwargs_policy": "deep-copy unchanged from source rows",
        "outputs": outputs,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
