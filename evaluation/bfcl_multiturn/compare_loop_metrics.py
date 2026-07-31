"""Compare loop metrics across BFCL multi-turn rollout directories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SUMMARY_FILE = "bfcl_multiturn_loop_summary.json"


METRICS = [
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


def load_summary(run_dir: Path) -> dict[str, Any]:
    path = run_dir / SUMMARY_FILE
    if not path.exists():
        raise FileNotFoundError(f"Missing summary file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def render_compare(run_dirs: list[Path]) -> str:
    rows = []
    for run_dir in run_dirs:
        summary = load_summary(run_dir)
        overall = summary.get("overall", {})
        rows.append((run_dir.name, overall))

    lines = ["# BFCL Multi-Turn Loop Metric Comparison", ""]
    lines.append("| run | " + " | ".join(METRICS) + " |")
    lines.append("|---|" + "|".join("---" for _ in METRICS) + "|")
    for run_name, values in rows:
        rendered = [format_metric(values.get(metric)) for metric in METRICS]
        lines.append(f"| {run_name} | " + " | ".join(rendered) + " |")
    return "\n".join(lines) + "\n"


def format_metric(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = render_compare(args.run_dirs)
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
