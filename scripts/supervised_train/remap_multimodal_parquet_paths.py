#!/usr/bin/env python3
"""Create a host-local copy of a multimodal verl SFT parquet by remapping paths."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def to_builtin(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return [to_builtin(v) for v in x.tolist()]
    if isinstance(x, list):
        return [to_builtin(v) for v in x]
    if isinstance(x, tuple):
        return [to_builtin(v) for v in x]
    if isinstance(x, dict):
        return {str(k): to_builtin(v) for k, v in x.items()}
    return x


def remap_string(s: str, pairs: list[tuple[str, str]]) -> tuple[str, bool]:
    for src, dst in pairs:
        if src and dst and s.startswith(src):
            return dst + s[len(src):], True
    return s, False


def remap_obj(x: Any, pairs: list[tuple[str, str]], stats: dict[str, int]) -> Any:
    x = to_builtin(x)
    if isinstance(x, str):
        y, changed = remap_string(x, pairs)
        if changed:
            stats["strings_remapped"] += 1
        return y
    if isinstance(x, list):
        return [remap_obj(v, pairs, stats) for v in x]
    if isinstance(x, dict):
        return {k: remap_obj(v, pairs, stats) for k, v in x.items()}
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--map", action="append", default=[], help="Prefix mapping SRC=DST; can be repeated")
    ap.add_argument("--check-images", action="store_true")
    args = ap.parse_args()

    pairs: list[tuple[str, str]] = []
    for raw in args.map:
        if "=" not in raw:
            raise SystemExit(f"Bad --map value, expected SRC=DST: {raw}")
        src, dst = raw.split("=", 1)
        pairs.append((src, dst))
    if not pairs:
        raise SystemExit("At least one --map SRC=DST is required")

    inp = Path(args.input)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(inp)
    stats = {"rows": int(len(df)), "strings_remapped": 0, "missing_images": 0}
    for col in df.columns:
        if col in {"messages", "tools", "meta"}:
            df[col] = df[col].map(lambda v: remap_obj(v, pairs, stats))

    if args.check_images and "messages" in df.columns:
        missing: list[str] = []
        for messages in df["messages"]:
            for msg in to_builtin(messages):
                content = msg.get("content") if isinstance(msg, dict) else None
                if not isinstance(content, list):
                    continue
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "image" and block.get("image"):
                        p = str(block["image"])
                        if not Path(p).exists():
                            missing.append(p)
        stats["missing_images"] = len(missing)
        if missing:
            preview = "\n".join(missing[:10])
            raise SystemExit(f"Missing image paths after remap: {len(missing)}\n{preview}")

    df.to_parquet(out, index=False)
    manifest = out.with_suffix(out.suffix + ".manifest.json")
    manifest.write_text(json.dumps({"input": str(inp), "output": str(out), "maps": pairs, **stats}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out), **stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
