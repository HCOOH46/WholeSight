from __future__ import annotations

import argparse
import copy
import heapq
import json
from collections import OrderedDict, deque
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from .keep_feature_contract import dataset_feature_contract
from .native_prompt import (
    FULLTRACE_V5_TERMINAL_CONTRACT,
    option_label,
    render_native_system_prompt,
    render_native_user_task,
)
from .trajectory import digest_json
from verl.utils.dataset.wsi_fulltrace_contract import validate_fulltrace_messages


ROLLOUT_AGENT = "wsi_trajectory_rl_rl_12turn"
QUESTION_KINDS = {"choice", "open", "judgement_yesno", "judgement_other"}


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    manifest_path = Path(path).expanduser().resolve()
    records: list[dict[str, Any]] = []
    with manifest_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON at {manifest_path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"manifest row must be an object at {manifest_path}:{line_number}"
                )
            record = copy.deepcopy(record)
            record["_manifest_index"] = line_number - 1
            records.append(record)
    if not records:
        raise ValueError(f"manifest is empty: {manifest_path}")
    return records


def round_robin_by_slide(
    records: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    buckets: OrderedDict[str, deque[dict[str, Any]]] = OrderedDict()
    for record in records:
        slide_id = record.get("slide_id")
        if not isinstance(slide_id, str) or not slide_id:
            raise ValueError("every manifest row requires a non-empty slide_id")
        buckets.setdefault(slide_id, deque()).append(record)
    ordered: list[dict[str, Any]] = []
    while buckets:
        exhausted: list[str] = []
        for slide_id, bucket in buckets.items():
            ordered.append(bucket.popleft())
            if not bucket:
                exhausted.append(slide_id)
        for slide_id in exhausted:
            del buckets[slide_id]
    return ordered


def batch_unique_by_slide(
    records: Iterable[dict[str, Any]],
    *,
    batch_size: int,
) -> list[dict[str, Any]]:
    """Order rows so every contiguous batch uses distinct slides.

    Samples from the largest remaining slide buckets are scheduled first. A
    bucket is removed from the heap until the current batch is complete, which
    makes duplicate slide IDs inside a batch impossible. The function fails
    closed when the requested batch uniqueness is not feasible.
    """
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer")

    buckets: OrderedDict[str, deque[dict[str, Any]]] = OrderedDict()
    for record in records:
        slide_id = record.get("slide_id")
        if not isinstance(slide_id, str) or not slide_id:
            raise ValueError("every manifest row requires a non-empty slide_id")
        buckets.setdefault(slide_id, deque()).append(record)

    heap: list[tuple[int, int, str]] = [
        (-len(bucket), order, slide_id)
        for order, (slide_id, bucket) in enumerate(buckets.items())
    ]
    heapq.heapify(heap)
    remaining = sum(len(bucket) for bucket in buckets.values())
    ordered: list[dict[str, Any]] = []

    while remaining:
        target_size = min(batch_size, remaining)
        if len(heap) < target_size:
            counts = sorted((-count, slide_id) for count, _, slide_id in heap)
            raise ValueError(
                "cannot make every batch slide-unique for "
                f"batch_size={batch_size}; remaining slide counts={counts}"
            )
        selected = [heapq.heappop(heap) for _ in range(target_size)]
        for _, order, slide_id in selected:
            bucket = buckets[slide_id]
            ordered.append(bucket.popleft())
            remaining -= 1
            if bucket:
                heapq.heappush(heap, (-len(bucket), order, slide_id))

    return ordered


def _require_string(record: dict[str, Any], name: str) -> str:
    value = record.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"manifest row requires a non-empty {name}")
    return value


def _session_binding(record: dict[str, Any]) -> dict[str, str]:
    binding = {"slide_id": _require_string(record, "slide_id")}
    for key in ("slide_path", "feature_path", "artifacts_path"):
        binding[key] = str(Path(_require_string(record, key)).expanduser().resolve())
    return {"session_id": f"slide_{digest_json(binding)[:32]}", **binding}


def _choice_ground_truth(dataset_record: dict[str, Any], options: list[str]) -> dict[str, Any]:
    """Keep labels, zero-based indices and answer text consistent, including AA and beyond."""
    answer = _require_string(dataset_record, "answer").strip()
    labels = [option_label(i) for i in range(len(options))]
    index = dataset_record.get("answer_index")
    if index is None:
        matches = [i for i, label in enumerate(labels) if answer in (label, options[i])]
        if len(matches) != 1:
            raise ValueError("choice answer needs an unambiguous label or answer_index")
        index = matches[0]
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(options):
        raise ValueError("choice answer_index must be a valid zero-based index")
    if answer not in (labels[index], options[index]) or dataset_record.get(
        "answer_text", options[index]
    ) != options[index]:
        raise ValueError("choice answer, answer_index and option text disagree")
    return {
        "answer_index0": index,
        "answer_number": index + 1,
        "answer_letter": labels[index],
        "answer_text": options[index],
        "options": list(options),
    }


def build_verl_row(
    record: dict[str, Any],
    *,
    ordered_index: int,
    split: str = "holdout",
    data_source: str = "wsi_agent_data",
    agent_name: str = ROLLOUT_AGENT,
) -> dict[str, Any]:
    case_id = _require_string(record, "case_id")
    question = _require_string(record, "question")
    question_kind = _require_string(record, "question_kind")
    if question_kind not in QUESTION_KINDS:
        raise ValueError(f"unsupported question_kind: {question_kind}")
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("manifest row requires metadata")
    dataset_record = metadata.get("dataset_record")
    if not isinstance(dataset_record, dict):
        raise ValueError("manifest metadata requires dataset_record")
    options = record.get("options", [])
    if not isinstance(options, list):
        raise ValueError("manifest options must be a list")
    user_prompt, _ = render_native_user_task(
        case_id=case_id,
        question=question,
        question_kind=question_kind,
        options=options,
        output_format=record.get("output_format"),
        terminal_contract=FULLTRACE_V5_TERMINAL_CONTRACT,
    )
    if question_kind == "choice":
        ground_truth = _choice_ground_truth(dataset_record, options)
        answer_index = ground_truth["answer_index0"]
    else:
        if agent_name == ROLLOUT_AGENT:
            raise ValueError("WholeSight RL and evaluation require choice questions")
        ground_truth = _require_string(dataset_record, "answer")
        answer_index = dataset_record.get("answer_index")
        if answer_index is not None and type(answer_index) is not int:
            raise ValueError("dataset_record.answer_index must be an integer or null")
    binding = _session_binding(record)
    manifest_index = record.get("_manifest_index", ordered_index)
    if isinstance(manifest_index, bool) or not isinstance(manifest_index, int):
        raise ValueError("_manifest_index must be an integer")
    collection_id = metadata.get("collection_id", "default")
    if not isinstance(collection_id, str) or not collection_id:
        raise ValueError("manifest metadata collection_id must be a string")
    prompt = [
        {
            "role": "system",
            "content": render_native_system_prompt(
                terminal_contract=FULLTRACE_V5_TERMINAL_CONTRACT
            ),
        },
        {"role": "user", "content": user_prompt},
    ]
    validate_fulltrace_messages(prompt, complete=False)
    return {
        "data_source": data_source,
        "agent_name": agent_name,
        "prompt": prompt,
        "ability": "pathology",
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": {
            "index": manifest_index,
            "ordered_index": ordered_index,
            "split": split,
            "case_id": case_id,
            "slide_id": binding["slide_id"],
            "slide_path": binding["slide_path"],
            "feature_path": binding["feature_path"],
            "feature_contract": dataset_feature_contract(binding),
            "collection_id": collection_id,
            "question_kind": question_kind,
            "answer_index": answer_index,
            "options": copy.deepcopy(options),
            "need_tools_kwargs": True,
            "tools_kwargs": {
                "navigate_with_keep": {"create_kwargs": copy.deepcopy(binding)},
                "crop_view": {"create_kwargs": copy.deepcopy(binding)},
            },
        },
    }


def build_verl_rows(
    records: Iterable[dict[str, Any]],
    *,
    limit: int | None = None,
    batch_size: int | None = None,
    split: str = "holdout",
    data_source: str = "wsi_agent_data",
    agent_name: str = ROLLOUT_AGENT,
) -> list[dict[str, Any]]:
    if limit is not None and (isinstance(limit, bool) or limit <= 0):
        raise ValueError("limit must be a positive integer")
    ordered = (
        round_robin_by_slide(records)
        if batch_size is None
        else batch_unique_by_slide(records, batch_size=batch_size)
    )
    if limit is not None:
        ordered = ordered[:limit]
    return [
        build_verl_row(
            record,
            ordered_index=index,
            split=split,
            data_source=data_source,
            agent_name=agent_name,
        )
        for index, record in enumerate(ordered)
    ]


def write_parquet(rows: Sequence[dict[str, Any]], output: str | Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not rows:
        raise ValueError("cannot write an empty RL dataset")
    output_path = Path(output).expanduser().resolve()
    if output_path.exists() and output_path.stat().st_size:
        raise FileExistsError(f"refusing to overwrite non-empty output: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(list(rows)), output_path)
    return output_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a WSI holdout manifest to verl ToolAgentLoop Parquet."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="require distinct slide IDs within each contiguous batch (default: 8)",
    )
    parser.add_argument("--split", default="holdout")
    parser.add_argument("--data-source", default="wsi_agent_data")
    parser.add_argument("--agent-name", default=ROLLOUT_AGENT)
    parser.add_argument(
        "--artifacts-root", type=Path,
        help="Use <root>/wsi_<slide_id>/artifacts.json for rows without artifacts_path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    records = load_manifest(args.manifest)
    if args.artifacts_root is not None:
        for record in records:
            slide_id = _require_string(record, "slide_id")
            path = args.artifacts_root / f"wsi_{slide_id}" / "artifacts.json"
            record.setdefault("artifacts_path", str(path))
    rows = build_verl_rows(
        records,
        limit=args.limit,
        batch_size=args.batch_size,
        split=args.split,
        data_source=args.data_source,
        agent_name=args.agent_name,
    )
    output = write_parquet(rows, args.output)
    print(json.dumps({"output": str(output), "rows": len(rows)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
