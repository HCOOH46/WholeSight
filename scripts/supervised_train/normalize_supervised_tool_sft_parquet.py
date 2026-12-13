#!/usr/bin/env python3
"""Legacy SUPERVISED ReAct conversion, for archived data only.

WholeSight consumes the prepared fulltrace Parquet directly. Running this
converter on those trajectories would replace their tool and answer schemas.

Input parquet came from Codex/SUPERVISED traces using assistant text like:
  <observation>...</observation><think>...</think><tool_call>{...}</tool_call>
and tool observations as role=user with <observation>...</observation>.

This script rewrites it to Qwen3.5-compatible multi-turn SFT:
- assistant tool calls are stored as native assistant.tool_calls by default; Qwen chat template renders function XML
- assistant content no longer contains observation/evidence_saturation/next_move
- tool observations are role=tool and use text/image blocks as context
- final assistant keeps <think>...</think><answer>...</answer> and preserves the question-specific answer JSON contract
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
FUNC_RE = re.compile(r"<function=([^>]+)>\s*(.*?)\s*</function>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", re.S)
THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.S)
ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.S)
OBS_RE = re.compile(r"<observation>\s*(.*?)\s*</observation>", re.S)
EVIDENCE_RE = re.compile(r"<evidence_saturation>\s*.*?\s*</evidence_saturation>", re.S)
NEXT_RE = re.compile(r"<next_move>\s*.*?\s*</next_move>", re.S)


def to_builtin(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [to_builtin(x) for x in value.tolist()]
    if isinstance(value, list):
        return [to_builtin(x) for x in value]
    if isinstance(value, tuple):
        return [to_builtin(x) for x in value]
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    return value




def clean_content_blocks(content: Any) -> Any:
    """Remove null fields from HF-style content blocks so Qwen templates do not treat image=None as an image."""
    content = to_builtin(content)
    if isinstance(content, list):
        cleaned = []
        for block in content:
            if not isinstance(block, dict):
                cleaned.append({"type": "text", "text": str(block)})
                continue
            b = {str(k): to_builtin(v) for k, v in block.items() if v is not None}
            if b.get("type") == "text":
                b = {"type": "text", "text": str(b.get("text", ""))}
            elif b.get("type") == "image" and b.get("image"):
                b = {k: v for k, v in b.items() if k in {"type", "image", "min_pixels", "max_pixels"}}
            elif b.get("text") is not None:
                b = {"type": "text", "text": str(b.get("text", ""))}
            else:
                continue
            cleaned.append(b)
        return cleaned or [{"type": "text", "text": ""}]
    return content

def text_from_content(content: Any) -> str:
    content = to_builtin(content)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content)


def text_block(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": text}]


ACTIVE_KEEP_INSPECT = "active_keep_inspect"


def roi_candidates_tool_schema() -> dict[str, Any]:
    return {"type": "function", "function": {"name": "supervised_roi_candidates", "description": "Return task-aware KEEP-guided ROI candidates.", "parameters": {"type": "object", "properties": {"slide_id": {"type": "string"}, "query_text": {"type": "string"}, "max_rois": {"type": "integer"}, "candidate_pool": {"type": "integer"}, "exclude_visited": {"type": "boolean"}, "groups": {"type": "array", "items": {"type": "string"}}, "max_images_per_group": {"type": "integer"}}, "required": ["slide_id"]}}}


def inspect_roi_tool_schema() -> dict[str, Any]:
    return {"type": "function", "function": {"name": "supervised_inspect_roi", "description": "Inspect one concrete ROI id or level-0 bbox.", "parameters": {"type": "object", "properties": {"slide_id": {"type": "string"}, "roi_id": {"type": "string"}, "bbox": {"type": "string"}, "size": {"type": "integer"}}, "required": ["slide_id"]}}}


def qwen_tools_schema(tool_flow_mode: str | None = None) -> list[dict[str, Any]]:
    """Runtime-matched narrow tool schemas for Qwen tool SFT."""
    if tool_flow_mode == ACTIVE_KEEP_INSPECT:
        return [roi_candidates_tool_schema(), inspect_roi_tool_schema()]
    return [
        {"type": "function", "function": {"name": "supervised_run", "description": "Run SUPERVISED preprocessing for a WSI case.", "parameters": {"type": "object", "properties": {"slide_id": {"type": "string"}, "task": {"type": "string", "enum": ["seg", "coords", "patch_feat", "slide_feat", "all"]}}, "required": ["slide_id", "task"]}}},
        {"type": "function", "function": {"name": "supervised_status", "description": "Inspect SUPERVISED run state and stage errors.", "parameters": {"type": "object", "properties": {"slide_id": {"type": "string"}}, "required": ["slide_id"]}}},
        {"type": "function", "function": {"name": "supervised_global_map", "description": "Return whole-slide thumbnail/grid context.", "parameters": {"type": "object", "properties": {"slide_id": {"type": "string"}, "grid_size": {"type": "integer"}, "thumbnail_size": {"type": "integer"}}, "required": ["slide_id"]}}},
        roi_candidates_tool_schema(),
        inspect_roi_tool_schema(),
        {"type": "function", "function": {"name": "supervised_evidence_pack", "description": "Export compact evidence pack for audit.", "parameters": {"type": "object", "properties": {"slide_id": {"type": "string"}, "max_rois": {"type": "integer"}}, "required": ["slide_id"]}}},
    ]


def strict_answer_number(messages: list[dict[str, Any]]) -> int | None:
    """Return final option number only for trajectories ending in <answer>{"answer":N}</answer>."""
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        text = text_from_content(msg.get("content", ""))
        match = ANSWER_RE.search(text)
        if not match:
            continue
        try:
            obj = json.loads(match.group(1).strip())
        except Exception:
            return None
        if isinstance(obj, dict) and set(obj.keys()) == {"answer"} and isinstance(obj.get("answer"), (int, float)):
            value = int(obj["answer"])
            return value if value == obj["answer"] and value > 0 else None
        return None
    return None


DROP_OBS_KEYS = {
    "timestamp", "path", "image_path", "slide_path", "agent_trace_path", "evidence_pack_path",
    "source_predictions", "ground_truth", "correct", "benchmark_name", "stage_logs", "stage_log",
    "log", "logs", "result", "output_dir", "artifacts", "manifest", "manifest_path", "cache_dir",
    "patch_features_h5", "slide_features_h5", "features_h5", "coords_h5", "contours_dir",
}


def compact_observation_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in DROP_OBS_KEYS:
                continue
            if k in {"navigation", "visited_rois"}:
                continue
            if isinstance(v, str) and os.path.isabs(v):
                continue
            if isinstance(v, str) and re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", v):
                continue
            out[str(k)] = compact_observation_json(v)
        return out
    if isinstance(obj, list):
        return [compact_observation_json(x) for x in obj[:8]]
    return obj


def clean_observation_text(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        raw = match.group(1).strip()
        try:
            obj = json.loads(raw)
        except Exception:
            return "<observation>{}</observation>"
        cleaned = compact_observation_json(obj)
        return "<observation>" + json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "</observation>"
    return OBS_RE.sub(repl, text)


def _strip_frontmatter(text: str) -> str:
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return text.strip()


def load_skill_context(skill_dir: str | None, include_references: bool, max_chars: int) -> str | None:
    if not skill_dir:
        return None
    root = Path(skill_dir)
    skill = root / "SKILL.md"
    if not skill.exists():
        raise FileNotFoundError(f"skill not found: {skill}")
    sections = ["# Loaded SUPERVISED Skill", _strip_frontmatter(skill.read_text(encoding="utf-8"))]
    if include_references:
        refs = root / "references"
        if refs.exists():
            for ref in sorted(refs.glob("*.md")):
                sections.append(f"\n# Reference: {ref.name}\n" + _strip_frontmatter(ref.read_text(encoding="utf-8")))
    text = "\n\n".join(sections).strip()
    text = scrub_skill_context_paths(text)
    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n\n[TRUNCATED: skill context exceeded max_chars]"
    return text


def scrub_skill_context_paths(text: str) -> str:
    source = os.environ.get("SFT_PATH_PREFIX_FROM", "")
    if source:
        text = text.replace(source, "$EXTERNAL_ASSET_ROOT")
    return text


def qwen_runtime_policy(tool_flow_mode: str | None = None) -> str:
    if tool_flow_mode == ACTIVE_KEEP_INSPECT:
        return """Qwen runtime format requirements:
- SUPERVISED preprocessing and coarse navigation have already run outside the model-visible conversation.
- Use only the two tool functions exposed in the schema for this sample: first request question-focused ROI candidates, then inspect concrete returned ROI ids or bboxes.
- Assistant tool calls must be literal Qwen function XML: <tool_call><function=TOOL><parameter=ARG>VALUE</parameter></function></tool_call>.
- Use <think> before each tool call with a short reason.
- Start with supervised_roi_candidates using question-focused arguments, then call supervised_inspect_roi on a concrete returned roi_id or bbox. Repeat candidates/inspect only when more local evidence is needed.
- Runtime observations arrive as role=tool messages containing images and <observation>{...}</observation>.
- Final answers must use <answer>{"answer": <option_number>}</answer> only when numbered options are present. Otherwise follow the JSON schema requested by the question, or use <answer>{"answer":"direct answer"}</answer> for a direct open answer.
""".strip()
    return """Qwen runtime format requirements:
- Assistant tool calls must be literal Qwen function XML: <tool_call><function=TOOL><parameter=ARG>VALUE</parameter></function></tool_call>.
- Use <think> before each tool call with a short reason.
- The first tool should normally be supervised_run with task=all.
- Then call supervised_global_map, supervised_roi_candidates with question-matched arguments, and supervised_inspect_roi on a concrete returned roi_id or bbox.
- Runtime observations arrive as role=tool messages containing images and <observation>{...}</observation>.
- Final answers must use <answer>{"answer": <option_number>}</answer> only when numbered options are present. Otherwise follow the JSON schema requested by the question, or use <answer>{"answer":"direct answer"}</answer> for a direct open answer.
""".strip()


def build_runtime_system(skill_context: str | None = None, *, tool_flow_mode: str | None = None) -> list[dict[str, Any]]:
    parts = [
        "You are a pathology WSI tool agent for research benchmarks.",
        "Use only returned SUPERVISED evidence. Do not use filenames, dataset folders, benchmark names, metadata labels, or ground-truth leakage as diagnostic evidence.",
        qwen_runtime_policy(tool_flow_mode),
    ]
    if skill_context:
        parts.append(skill_context)
    return text_block("\n\n".join(parts))


def clean_train_visible_user_text(text: str) -> str:
    text = text.replace(
        "No numbered options were provided. This sample should be skipped for strict option-number SFT/eval.",
        "No numbered options were provided. Answer the requested pathology field directly using the JSON schema requested by the question.",
    )
    text = text.replace(
        'Use the SUPERVISED tools, inspect returned evidence, then return exactly one strict JSON object: {"answer": <option_number>}.',
        'Use the SUPERVISED tools, inspect returned evidence, then return exactly one strict JSON object inside <answer>...</answer>. Use {"answer": <option_number>} only when numbered options are present; otherwise follow the JSON schema requested by the question, or use {"answer":"direct answer"}.',
    )
    return text

def parse_qwen_xml_tool_call(raw: str) -> tuple[str, dict[str, Any]] | None:
    match = FUNC_RE.search(raw)
    if not match:
        return None
    args: dict[str, Any] = {}
    for key, value in PARAM_RE.findall(match.group(2)):
        value = value.strip()
        try:
            args[key.strip()] = json.loads(value)
        except Exception:
            args[key.strip()] = value
    return match.group(1).strip(), {str(k): v for k, v in args.items() if v is not None}


def normalize_tool_call(raw: str) -> tuple[str, dict[str, Any]]:
    raw = raw.strip()
    parsed_xml = parse_qwen_xml_tool_call(raw)
    if parsed_xml is not None:
        return parsed_xml
    obj = json.loads(raw)
    if "function" in obj:
        fn = obj["function"]
        name = fn["name"]
        args = fn.get("arguments", {})
    else:
        name = obj["name"]
        args = obj.get("arguments", {})
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict):
        raise ValueError(f"tool arguments must be object, got {type(args).__name__}")
    args = {str(k): v for k, v in args.items() if v is not None}
    return str(name), args


def render_qwen_tool_call(name: str, args: dict[str, Any]) -> str:
    parts = ["<tool_call>", f"<function={name}>"]
    for key, value in args.items():
        if isinstance(value, (dict, list)):
            rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        else:
            rendered = str(value)
        parts.extend([f"<parameter={key}>", rendered, "</parameter>"])
    parts.extend(["</function>", "</tool_call>"])
    return "\n".join(parts)


def native_tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "arguments": args}}


def normalize_assistant(msg: dict[str, Any], stats: collections.Counter, *, native_tool_calls: bool = True) -> dict[str, Any]:
    content = text_from_content(msg.get("content", ""))
    out = {k: to_builtin(v) for k, v in msg.items() if k not in {"content", "tool_calls"}}
    out["role"] = "assistant"

    tool_calls = [normalize_tool_call(m.group(1)) for m in TOOL_CALL_RE.finditer(content)]
    think_match = THINK_RE.search(content)
    answer_match = ANSWER_RE.search(content)

    if tool_calls:
        think = think_match.group(1).strip() if think_match else ""
        out["content"] = text_block(f"<think>\n{think}\n</think>")
        if native_tool_calls:
            out["tool_calls"] = json.dumps([native_tool_call(name, args) for name, args in tool_calls], ensure_ascii=False, separators=(",", ":"))
            stats["assistant_native_tool_call"] += 1
        else:
            rendered_calls = "\n".join(render_qwen_tool_call(name, args) for name, args in tool_calls)
            out["content"] = text_block(f"<think>\n{think}\n</think>\n\n{rendered_calls}")
            stats["assistant_xml_tool_call"] += 1
        stats["assistant_tool_call"] += 1
        return out

    if answer_match:
        think = think_match.group(1).strip() if think_match else ""
        answer = answer_match.group(1).strip()
        out["content"] = text_block(f"<think>\n{think}\n</think>\n\n<answer>{answer}</answer>")
        stats["assistant_answer"] += 1
        return out

    cleaned = OBS_RE.sub("", content)
    cleaned = EVIDENCE_RE.sub("", cleaned)
    cleaned = NEXT_RE.sub("", cleaned)
    cleaned = TOOL_CALL_RE.sub("", cleaned).strip()
    out["content"] = text_block(cleaned)
    stats["assistant_other"] += 1
    return out

def normalize_observation_user(msg: dict[str, Any], stats: collections.Counter) -> dict[str, Any]:
    content = to_builtin(msg.get("content", ""))
    blocks = []
    observation_texts = []
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                observation_texts.append(str(block))
                continue
            if block.get("type") == "image" and block.get("image"):
                image_block = {"type": "image", "image": block["image"]}
                for key in ("min_pixels", "max_pixels"):
                    if key in block and block[key] is not None:
                        image_block[key] = block[key]
                blocks.append(image_block)
            elif block.get("type") == "text":
                observation_texts.append(str(block.get("text") or ""))
    else:
        observation_texts.append(str(content))

    text = clean_observation_text("".join(observation_texts).strip())
    # Qwen's tool template wraps role=tool content in <tool_response>...</tool_response>.
    # Keep the original observation XML inside as plain evidence text.
    if text:
        blocks.append({"type": "text", "text": text})
    if not blocks:
        blocks.append({"type": "text", "text": "{}"})
    out = {k: to_builtin(v) for k, v in msg.items() if k != "content"}
    out["role"] = "tool"
    out["content"] = blocks
    stats["user_observation_to_tool"] += 1
    return out


def row_tool_flow_mode(item: dict[str, Any]) -> str:
    meta = to_builtin(item.get("meta", {}))
    if isinstance(meta, str) and meta.strip():
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    if isinstance(meta, dict):
        return str(meta.get("tool_flow_mode") or "").strip()
    return ""


def normalize_messages(messages: list[dict[str, Any]], stats: collections.Counter, skill_context: str | None = None, *, native_tool_calls: bool = True, replace_system: bool = True, tool_flow_mode: str | None = None) -> list[dict[str, Any]]:
    out = []
    for msg in to_builtin(messages):
        role = msg.get("role")
        text = text_from_content(msg.get("content", ""))
        if role == "assistant":
            out.append(normalize_assistant(msg, stats, native_tool_calls=native_tool_calls))
        elif role in {"user", "tool"} and "<observation>" in text:
            out.append(normalize_observation_user(msg, stats))
        else:
            copied = to_builtin(msg)
            copied.pop("tool_calls", None)
            copied["content"] = clean_content_blocks(copied.get("content", ""))
            if role == "user":
                cleaned_text = clean_train_visible_user_text(text_from_content(copied.get("content", "")))
                copied["content"] = text_block(cleaned_text)
                stats["plain_user_cleaned"] += 1
            out.append(copied)
    if replace_system:
        replaced = False
        for msg in out:
            if msg.get("role") == "system":
                msg["content"] = build_runtime_system(skill_context, tool_flow_mode=tool_flow_mode)
                replaced = True
                stats["system_replaced"] += 1
                break
        if not replaced:
            out.insert(0, {"role": "system", "content": build_runtime_system(skill_context, tool_flow_mode=tool_flow_mode)})
            stats["system_inserted"] += 1
    return out

def validate_row(messages: list[dict[str, Any]]) -> list[str]:
    issues = []
    if not any(m.get("role") == "assistant" and ("<tool_call>" in text_from_content(m.get("content", "")) or m.get("tool_calls")) for m in messages):
        issues.append("no_assistant_tool_calls")
    for i, m in enumerate(messages):
        role = m.get("role")
        text = text_from_content(m.get("content", ""))
        if role == "assistant" and "<observation>" in text:
            issues.append(f"assistant_observation:{i}")
        if role == "user" and "<observation>" in text:
            issues.append(f"user_observation_left:{i}")
        if role == "tool" and m.get("tool_calls"):
            issues.append(f"tool_has_tool_calls:{i}")
    return issues


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--skill-dir", default=None, help="Optional original SUPERVISED skill directory to inject into the first system message.")
    ap.add_argument("--include-skill-references", action="store_true", help="Append references/*.md from --skill-dir to the injected skill context.")
    ap.add_argument("--max-skill-chars", type=int, default=32000, help="Maximum characters of skill context to inject; <=0 disables truncation.")
    ap.add_argument("--strict-answer-number", action=argparse.BooleanOptionalAction, default=False, help="Keep only rows whose final assistant answer is exactly {\"answer\": N}. Default false so open-answer and structured-answer trajectories are preserved.")
    ap.add_argument("--native-tool-calls", action=argparse.BooleanOptionalAction, default=True, help="Export assistant tool calls in native assistant.tool_calls format. Use --no-native-tool-calls to keep legacy XML in assistant content.")
    ap.add_argument("--replace-system", action=argparse.BooleanOptionalAction, default=True, help="Replace old/conflicting system prompts with the current runtime-compatible system prompt.")
    ap.add_argument("--runtime-tool-schema", action=argparse.BooleanOptionalAction, default=True, help="Replace tools column with the runtime-matched narrow SUPERVISED tool schema.")
    args = ap.parse_args()

    skill_context = load_skill_context(args.skill_dir, args.include_skill_references, args.max_skill_chars)
    df = pd.read_parquet(args.input)
    stats = collections.Counter()
    bad = []
    rows = []
    runtime_tool_rows: list[list[dict[str, Any]]] = []
    for idx, row in df.iterrows():
        item = row.to_dict()
        raw_messages = to_builtin(item["messages"])
        tool_flow_mode = row_tool_flow_mode(item)
        if tool_flow_mode:
            stats[f"tool_flow_mode:{tool_flow_mode}"] += 1
        if args.strict_answer_number and strict_answer_number(raw_messages) is None:
            stats["dropped_non_answer_number"] += 1
            bad.append({"row": int(idx), "id": str(item.get("id", idx)), "issues": ["non_strict_answer_number"]})
            continue
        item["messages"] = normalize_messages(raw_messages, stats, skill_context=skill_context, native_tool_calls=args.native_tool_calls, replace_system=args.replace_system, tool_flow_mode=tool_flow_mode)
        if args.runtime_tool_schema:
            item["tools"] = qwen_tools_schema(tool_flow_mode)
            runtime_tool_rows.append(item["tools"])
            stats["tools_replaced_runtime_schema"] += 1
            if tool_flow_mode == ACTIVE_KEEP_INSPECT:
                stats["tools_replaced_active_keep_inspect_schema"] += 1
        issues = validate_row(item["messages"])
        if issues:
            bad.append({"row": int(idx), "id": str(item.get("id", idx)), "issues": issues[:10]})
        rows.append(item)
    out_df = pd.DataFrame(rows).reset_index(drop=True)
    if args.runtime_tool_schema and len(out_df) > 0:
        # Drop and reinsert to avoid carrying the wide nested pyarrow schema from the input parquet.
        if "tools" in out_df.columns:
            out_df = out_df.drop(columns=["tools"])
        out_df.insert(1, "tools", pd.Series(runtime_tool_rows, dtype=object))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out, index=False)

    report = {
        "input": args.input,
        "output": str(out),
        "rows": int(len(out_df)),
        "skill_dir": args.skill_dir,
        "include_skill_references": args.include_skill_references,
        "skill_context_chars": len(skill_context) if skill_context else 0,
        "native_tool_calls": args.native_tool_calls,
        "strict_answer_number": args.strict_answer_number,
        "replace_system": args.replace_system,
        "stats": dict(stats),
        "input_rows": int(len(df)),
        "kept_rows": int(len(out_df)),
        "bad_count": len(bad),
        "bad_examples": bad[:20],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.report:
        rp = Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
