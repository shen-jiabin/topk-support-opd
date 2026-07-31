"""Loop and over-calling metrics for BFCL multi-turn trajectories."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_rollouts(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def compute_summary(rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    overall = compute_bucket(rollouts)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rollout in rollouts:
        by_category[str(rollout.get("category", "unknown"))].append(rollout)

    return {
        "overall": overall,
        "by_category": {
            category: compute_bucket(items) for category, items in sorted(by_category.items())
        },
    }


def compute_bucket(rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    task_count = len(rollouts)
    turn_count = 0
    model_step_count = 0
    tool_call_count = 0
    invalid_step_count = 0
    max_step_hit_count = 0
    final_answer_count = 0
    repeat_tool_call_count = 0
    turns_ge_3 = 0
    turns_ge_5 = 0

    for rollout in rollouts:
        for turn in rollout.get("turns", []):
            if turn.get("skipped_empty_turn"):
                continue
            turn_count += 1
            turn_tool_calls = 0
            seen_in_turn: set[str] = set()

            for step in turn.get("steps", []):
                model_step_count += 1
                calls = step.get("calls", [])
                if step.get("invalid_tool_call"):
                    invalid_step_count += 1
                for call in calls:
                    executable = call.get("executable")
                    if not executable:
                        continue
                    tool_call_count += 1
                    turn_tool_calls += 1
                    if executable in seen_in_turn:
                        repeat_tool_call_count += 1
                    seen_in_turn.add(executable)

            if turn.get("max_step_hit"):
                max_step_hit_count += 1
            if turn.get("final_answer"):
                final_answer_count += 1
            if turn_tool_calls >= 3:
                turns_ge_3 += 1
            if turn_tool_calls >= 5:
                turns_ge_5 += 1

    return {
        "task_count": task_count,
        "turn_count": turn_count,
        "model_step_count": model_step_count,
        "tool_call_count": tool_call_count,
        "avg_tool_calls_per_task": safe_div(tool_call_count, task_count),
        "avg_tool_calls_per_turn": safe_div(tool_call_count, turn_count),
        "loop_rate@3": safe_div(turns_ge_3, turn_count),
        "loop_rate@5": safe_div(turns_ge_5, turn_count),
        "max_step_hit_rate": safe_div(max_step_hit_count, turn_count),
        "repeat_same_tool_call_rate": safe_div(repeat_tool_call_count, tool_call_count),
        "invalid_tool_call_rate": safe_div(invalid_step_count, model_step_count),
        "final_answer_rate": safe_div(final_answer_count, turn_count),
    }


def safe_div(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def write_summary_files(output_dir: Path, rollouts: list[dict[str, Any]]) -> dict[str, Any]:
    summary = compute_summary(rollouts)
    summary_path = output_dir / "bfcl_multiturn_loop_summary.json"
    report_path = output_dir / "bfcl_multiturn_loop_report.md"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(render_report(summary), encoding="utf-8")
    return summary


def render_report(summary: dict[str, Any]) -> str:
    lines = ["# BFCL Multi-Turn Loop Report", ""]
    lines.extend(render_bucket_table("Overall", {"overall": summary["overall"]}))
    lines.append("")
    lines.extend(render_bucket_table("By Category", summary.get("by_category", {})))
    return "\n".join(lines) + "\n"


def render_bucket_table(title: str, buckets: dict[str, dict[str, Any]]) -> list[str]:
    metrics = [
        "task_count",
        "turn_count",
        "avg_tool_calls_per_task",
        "avg_tool_calls_per_turn",
        "loop_rate@3",
        "loop_rate@5",
        "max_step_hit_rate",
        "repeat_same_tool_call_rate",
        "invalid_tool_call_rate",
        "final_answer_rate",
    ]
    lines = [f"## {title}", ""]
    lines.append("| bucket | " + " | ".join(metrics) + " |")
    lines.append("|---|" + "|".join("---" for _ in metrics) + "|")
    for bucket, values in buckets.items():
        rendered = [format_metric(values.get(metric)) for metric in metrics]
        lines.append(f"| {bucket} | " + " | ".join(rendered) + " |")
    return lines


def format_metric(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("--output_dir", type=Path)
    args = parser.parse_args()

    rollouts = load_rollouts(args.rollouts)
    output_dir = args.output_dir or args.rollouts.parent
    write_summary_files(output_dir, rollouts)


if __name__ == "__main__":
    main()
