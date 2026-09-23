#!/usr/bin/env python3
"""Summarize verl SFT logs into CSV/JSON/Markdown loss reports."""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

LOSS_RE = re.compile(r"step:(\d+)\s+-.*?train/loss:([0-9.eE+-]+).*?train/global_tokens:(\d+)")
VAL_RE = re.compile(r"val/loss[:=]\s*([0-9.eE+-]+)")
ALLOC_RE = re.compile(r"perf/max_memory_allocated_gb:([0-9.]+)")
RES_RE = re.compile(r"perf/max_memory_reserved_gb:([0-9.]+)")
TOTAL_STEPS_RE = re.compile(r"Total steps:\s*(\d+)")
EPOCH_RE = re.compile(r"Epoch\s+(\d+)/(\d+)")


def parse_log(path: Path, steps_per_epoch: int | None = None) -> dict:
    text = path.read_text(errors="ignore")
    records = []
    for m in LOSS_RE.finditer(text):
        step = int(m.group(1))
        loss = float(m.group(2))
        tokens = int(m.group(3))
        epoch = ((step - 1) // steps_per_epoch + 1) if steps_per_epoch else None
        records.append({"step": step, "epoch": epoch, "loss": loss, "tokens": tokens})
    alloc = [float(x) for x in ALLOC_RE.findall(text)]
    reserved = [float(x) for x in RES_RE.findall(text)]
    val_losses = [float(x) for x in VAL_RE.findall(text)]
    total_steps = [int(x) for x in TOTAL_STEPS_RE.findall(text)]
    return {
        "path": str(path),
        "records": records,
        "num_steps": len(records),
        "total_steps_declared": total_steps[-1] if total_steps else None,
        "sum_tokens": sum(r["tokens"] for r in records),
        "first_loss": records[0]["loss"] if records else None,
        "last_loss": records[-1]["loss"] if records else None,
        "min_loss": min((r["loss"] for r in records), default=None),
        "max_memory_allocated_gb": max(alloc) if alloc else None,
        "max_memory_reserved_gb": max(reserved) if reserved else None,
        "val_losses": val_losses,
        "oom_count": text.count("OutOfMemoryError") + text.lower().count("out of memory"),
        "fallback_count": text.count("Falling back to torch implementation"),
    }


def epoch_rows(summary: dict, steps_per_epoch: int | None) -> list[dict]:
    rows = []
    if not steps_per_epoch:
        return rows
    records = summary["records"]
    max_epoch = (records[-1]["step"] - 1) // steps_per_epoch + 1 if records else 0
    for epoch in range(1, max_epoch + 1):
        xs = [r for r in records if r["epoch"] == epoch]
        if not xs:
            continue
        losses = [r["loss"] for r in xs]
        rows.append({
            "epoch": epoch,
            "steps": len(xs),
            "mean_loss": statistics.mean(losses),
            "min_loss": min(losses),
            "max_loss": max(losses),
            "tokens": sum(r["tokens"] for r in xs),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--steps-per-epoch", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    steps_per_epoch = args.steps_per_epoch or None
    all_summaries = [parse_log(Path(p), steps_per_epoch) for p in args.logs]

    (out / "sft_log_summary.json").write_text(json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "sft_step_losses.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["log", "step", "epoch", "loss", "tokens"])
        writer.writeheader()
        for s in all_summaries:
            for r in s["records"]:
                writer.writerow({"log": s["path"], **r})
    with (out / "sft_epoch_losses.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["log", "epoch", "steps", "mean_loss", "min_loss", "max_loss", "tokens"])
        writer.writeheader()
        for s in all_summaries:
            for r in epoch_rows(s, steps_per_epoch):
                writer.writerow({"log": s["path"], **r})
    lines = ["# SUPERVISED SFT Loss Report", ""]
    for s in all_summaries:
        lines.append(f"## {s['path']}")
        lines.append("")
        lines.append(f"- steps: {s['num_steps']} / declared {s['total_steps_declared']}")
        lines.append(f"- first_loss: {s['first_loss']}")
        lines.append(f"- last_loss: {s['last_loss']}")
        lines.append(f"- min_loss: {s['min_loss']}")
        lines.append(f"- tokens: {s['sum_tokens']}")
        lines.append(f"- max_memory: allocated {s['max_memory_allocated_gb']} GB, reserved {s['max_memory_reserved_gb']} GB")
        lines.append(f"- fallback_count: {s['fallback_count']}, oom_count: {s['oom_count']}")
        rows = epoch_rows(s, steps_per_epoch)
        if rows:
            lines.append("")
            lines.append("| epoch | mean_loss | min | max | tokens |")
            lines.append("|---:|---:|---:|---:|---:|")
            for r in rows:
                lines.append(f"| {r['epoch']} | {r['mean_loss']:.4f} | {r['min_loss']:.4f} | {r['max_loss']:.4f} | {r['tokens']} |")
        lines.append("")
    (out / "sft_loss_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(out / "sft_loss_report.md")


if __name__ == "__main__":
    main()
