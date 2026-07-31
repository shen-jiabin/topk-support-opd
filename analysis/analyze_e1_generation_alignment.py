#!/usr/bin/env python3
"""Compare E1 first-token tool entry with full-generation APIGen parsing."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, List


DEFAULT_SCORE_DIR = Path("phase2-experiment/results/e1_boundary/scores")
DEFAULT_GENERATION_ROOT = Path("phase2-experiment/results/multiseed_eval/ckpt_trajectory")
DEFAULT_OUTPUT_DIR = Path("phase2-experiment/results/e1_boundary/summary")

MODELS = [
    "gkd_vanilla_seed42",
    "gkd_vanilla_seed44",
    "gkd_vanilla_seed60",
    "gkd_soft_clamp_seed42",
    "gkd_soft_clamp_seed44",
    "gkd_soft_clamp_seed60",
]

THINK_PATTERN = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def strip_thinking(text: str) -> str:
    return THINK_PATTERN.sub("", text or "").strip()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def pct(value: float) -> float:
    return 100.0 * value


def summarize(values: List[float]) -> str:
    return f"{mean(values):.1f} +/- {stdev(values):.1f}"


def analyze_model(score_dir: Path, generation_root: Path, model: str) -> Dict[str, Any]:
    score_path = score_dir / f"{model}.test.jsonl"
    generation_path = generation_root / model / "checkpoint-319" / "apigen_mt_decision_points.jsonl"
    scores = read_jsonl(score_path)
    generations = read_jsonl(generation_path)
    if len(scores) != len(generations):
        raise ValueError(
            f"{model}: score/generation length mismatch: {len(scores)} vs {len(generations)}"
        )

    counters = {
        "total": 0,
        "first_tool": 0,
        "full_tool": 0,
        "disagree": 0,
        "first_tool_full_no_tool": 0,
        "first_no_tool_full_tool": 0,
        "response_total": 0,
        "response_first_tool": 0,
        "response_full_tool": 0,
        "response_disagree": 0,
        "response_first_tool_full_no_tool": 0,
        "response_first_no_tool_full_tool": 0,
        "call_total": 0,
        "call_first_tool": 0,
        "call_full_tool": 0,
        "call_disagree": 0,
    }

    for score, generation in zip(scores, generations):
        label = score["label"]
        if label != generation.get("decision_label"):
            raise ValueError(
                f"{model}: label mismatch at {score.get('uid')}: "
                f"{label} vs {generation.get('decision_label')}"
            )

        first_tool = bool(score["tool_top1"])
        full_response = strip_thinking(generation.get("response", ""))
        full_tool = "<tool_call>" in full_response
        disagree = first_tool != full_tool

        counters["total"] += 1
        counters["first_tool"] += int(first_tool)
        counters["full_tool"] += int(full_tool)
        counters["disagree"] += int(disagree)
        counters["first_tool_full_no_tool"] += int(first_tool and not full_tool)
        counters["first_no_tool_full_tool"] += int((not first_tool) and full_tool)

        if label == "should_respond":
            prefix = "response"
        elif label == "should_call":
            prefix = "call"
        else:
            continue

        counters[f"{prefix}_total"] += 1
        counters[f"{prefix}_first_tool"] += int(first_tool)
        counters[f"{prefix}_full_tool"] += int(full_tool)
        counters[f"{prefix}_disagree"] += int(disagree)
        if prefix == "response":
            counters["response_first_tool_full_no_tool"] += int(first_tool and not full_tool)
            counters["response_first_no_tool_full_tool"] += int((not first_tool) and full_tool)

    row = {"model": model, **counters}
    for prefix in ["", "response_", "call_"]:
        total = counters[f"{prefix}total"] if prefix else counters["total"]
        row[f"{prefix}first_tool_rate"] = counters[f"{prefix}first_tool"] / total
        row[f"{prefix}full_tool_rate"] = counters[f"{prefix}full_tool"] / total
        row[f"{prefix}disagree_rate"] = counters[f"{prefix}disagree"] / total
        if prefix == "response_":
            row["response_first_tool_full_no_tool_rate"] = (
                counters["response_first_tool_full_no_tool"] / total
            )
            row["response_first_no_tool_full_tool_rate"] = (
                counters["response_first_no_tool_full_tool"] / total
            )
    return row


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, rows: List[Dict[str, Any]]) -> None:
    groups = {
        "Vanilla GKD": [r for r in rows if r["model"].startswith("gkd_vanilla")],
        "Soft Clamp": [r for r in rows if r["model"].startswith("gkd_soft_clamp")],
    }

    lines = [
        "# E1 First-Token vs Full-Generation Alignment",
        "",
        "This report compares the APIGen-MT E1 first-token tool-entry diagnostic with full-generation tool-call parsing on the same test examples.",
        "",
        "Definitions:",
        "",
        "- `response first-token entry error`: should-respond examples where `<tool_call>` is the top-1 first token.",
        "- `response full-generation over-calling`: should-respond examples whose generated response contains the `<tool_call>` marker after removing `<think>` blocks.",
        "- `response disagreement`: should-respond examples where these two decisions differ.",
        "",
        "## Three-seed summary",
        "",
        "| Method | First-token entry error | Full-generation over-calling | Disagreement | First-tool/full-no-tool | First-no-tool/full-tool |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, items in groups.items():
        lines.append(
            f"| {name} | "
            f"{summarize([pct(r['response_first_tool_rate']) for r in items])} | "
            f"{summarize([pct(r['response_full_tool_rate']) for r in items])} | "
            f"{summarize([pct(r['response_disagree_rate']) for r in items])} | "
            f"{summarize([pct(r['response_first_tool_full_no_tool_rate']) for r in items])} | "
            f"{summarize([pct(r['response_first_no_tool_full_tool_rate']) for r in items])} |"
        )

    lines.extend(
        [
            "",
            "## Per-seed details",
            "",
            "| Model | Response first-token entry error | Response full-generation over-calling | Response disagreement | Should-call first-token recall | Should-call full-generation recall |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['model']} | "
            f"{pct(row['response_first_tool_rate']):.2f} | "
            f"{pct(row['response_full_tool_rate']):.2f} | "
            f"{pct(row['response_disagree_rate']):.2f} | "
            f"{pct(row['call_first_tool_rate']):.2f} | "
            f"{pct(row['call_full_tool_rate']):.2f} |"
        )

    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- The first-token diagnostic and full-generation APIGen over-calling are close but not identical.",
            "- Soft Clamp shows a larger first-token/full-generation gap because some examples whose first-token top-1 is `<tool_call>` do not contain the `<tool_call>` marker in the generated output.",
            "- This supports reporting E1 as a boundary diagnostic, not as the same metric as full-generation APIGen over-calling.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score_dir", type=Path, default=DEFAULT_SCORE_DIR)
    parser.add_argument("--generation_root", type=Path, default=DEFAULT_GENERATION_ROOT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = [analyze_model(args.score_dir, args.generation_root, model) for model in MODELS]
    write_csv(args.output_dir / "e1_generation_alignment.csv", rows)
    write_report(args.output_dir / "e1_generation_alignment_report.md", rows)


if __name__ == "__main__":
    main()
