#!/usr/bin/env python3
"""Create deterministic train/val splits for SUPERVISED multiturn SFT parquet files."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd


def meta_get(meta: Any, key: str, default: str = "unknown") -> str:
    if isinstance(meta, dict):
        value = meta.get(key, default)
    else:
        value = default
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def label_for_row(row: pd.Series, keys: list[str]) -> str:
    meta = row.get("meta", {})
    parts = []
    for key in keys:
        if key in row and row[key] is not None:
            value = row[key]
        else:
            value = meta_get(meta, key)
        parts.append(str(value))
    return "|".join(parts) if parts else "all"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input verl multiturn SFT parquet")
    parser.add_argument("--out-dir", required=True, help="Output split directory")
    parser.add_argument("--val-size", type=int, default=0, help="Exact validation size; overrides --val-ratio")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stratify-keys",
        default="category,label",
        help="Comma-separated optional row/meta keys",
    )
    parser.add_argument("--id-key", default="id")
    args = parser.parse_args()

    src = Path(args.input)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(src)
    if len(df) < 2:
        raise SystemExit(f"Need at least 2 rows to split, got {len(df)}")

    keys = [x.strip() for x in args.stratify_keys.split(",") if x.strip()]
    rng = random.Random(args.seed)
    val_target = args.val_size if args.val_size > 0 else max(1, round(len(df) * args.val_ratio))
    val_target = min(max(1, val_target), len(df) - 1)

    groups: dict[str, list[int]] = {}
    for idx, row in df.iterrows():
        groups.setdefault(label_for_row(row, keys), []).append(idx)

    val_indices: list[int] = []
    for _, idxs in sorted(groups.items(), key=lambda kv: kv[0]):
        idxs = list(idxs)
        rng.shuffle(idxs)
        take = 1 if len(idxs) > 1 else 0
        if take and len(val_indices) < val_target:
            val_indices.extend(idxs[:take])

    remaining = [i for i in df.index.tolist() if i not in set(val_indices)]
    rng.shuffle(remaining)
    while len(val_indices) < val_target and remaining:
        val_indices.append(remaining.pop())

    val_set = set(val_indices)
    train_df = df.loc[[i for i in df.index.tolist() if i not in val_set]].reset_index(drop=True)
    val_df = df.loc[[i for i in df.index.tolist() if i in val_set]].reset_index(drop=True)

    train_path = out / "train.parquet"
    val_path = out / "val.parquet"
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)

    manifest = {
        "source": str(src),
        "train_path": str(train_path),
        "val_path": str(val_path),
        "num_total": int(len(df)),
        "num_train": int(len(train_df)),
        "num_val": int(len(val_df)),
        "seed": args.seed,
        "stratify_keys": keys,
        "train_ids": [str(x) for x in train_df.get(args.id_key, pd.Series(dtype=str)).tolist()],
        "val_ids": [str(x) for x in val_df.get(args.id_key, pd.Series(dtype=str)).tolist()],
    }
    (out / "split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
