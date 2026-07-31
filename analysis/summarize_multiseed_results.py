"""Summarize single-turn multi-seed evaluation results.

The script regenerates the paper-facing multi-seed tables from per-run
``eval_summary.json`` files. It intentionally uses an explicit run manifest so
that discarded or duplicate-seed runs are not picked up accidentally.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any


PHASE2_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PHASE2_DIR / "results"
DEFAULT_OUT_DIR = RESULTS_DIR / "multiseed_eval" / "single_turn"

RUNS: dict[str, list[tuple[str, Path]]] = {
    "Vanilla GKD": [
        ("seed42", RESULTS_DIR / "single_seed_eval" / "gkd_vanilla" / "eval_summary.json"),
        ("seed44", RESULTS_DIR / "multiseed_eval" / "single_turn" / "gkd_vanilla_seed44" / "eval_summary.json"),
        ("seed60", RESULTS_DIR / "multiseed_eval" / "single_turn" / "gkd_vanilla_seed60" / "eval_summary.json"),
    ],
    "Soft Clamp": [
        ("seed42", RESULTS_DIR / "single_seed_eval" / "gkd_soft_clamp" / "eval_summary.json"),
        ("seed44", RESULTS_DIR / "multiseed_eval" / "single_turn" / "gkd_soft_clamp_seed44" / "eval_summary.json"),
        ("seed60", RESULTS_DIR / "multiseed_eval" / "single_turn" / "gkd_soft_clamp_seed60" / "eval_summary.json"),
    ],
    "Hard Clip": [
        ("seed42", RESULTS_DIR / "single_seed_eval" / "gkd_hard_clip" / "eval_summary.json"),
        ("seed44", RESULTS_DIR / "multiseed_eval" / "single_turn" / "gkd_hard_clip_seed44" / "eval_summary.json"),
        ("seed60", RESULTS_DIR / "multiseed_eval" / "single_turn" / "gkd_hard_clip_seed60" / "eval_summary.json"),
    ],
    "Global Reweight": [
        ("seed42", RESULTS_DIR / "single_seed_eval" / "gkd_global_reweight" / "eval_summary.json"),
        ("seed44", RESULTS_DIR / "multiseed_eval" / "single_turn" / "gkd_global_reweight_seed44" / "eval_summary.json"),
        ("seed60", RESULTS_DIR / "multiseed_eval" / "single_turn" / "gkd_global_reweight_seed60" / "eval_summary.json"),
    ],
}

MAIN_METRICS = [
    "APIGen Acc",
    "APIGen Over-call",
    "APIGen Call Recall",
    "APIGen Respond Recall",
    "BFCL Overall",
    "BFCL Tool AST",
    "BFCL Irrel Refusal",
    "When2Call MCQ",
]

WHEN2CALL_METRICS = [
    "MCQ Acc",
    "tool_call",
    "request_for_info",
    "cannot_answer",
]
PLUS_MINUS = "\u00b1"


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def extract_main_metrics(summary: dict[str, Any]) -> dict[str, float]:
    apigen = summary["apigen_mt"]
    bfcl = summary["bfcl"]
    when2call = summary["when2call_mcq"]
    toolcall_overall = bfcl["toolcall_overall"]
    return {
        "APIGen Acc": float(apigen["decision_accuracy"]),
        "APIGen Over-call": float(apigen["over_calling_rate"]),
        "APIGen Call Recall": float(apigen["should_call"]["recall"]),
        "APIGen Respond Recall": float(apigen["should_respond"]["recall"]),
        "BFCL Overall": float(bfcl["overall"]["accuracy"]),
        "BFCL Tool AST": float(toolcall_overall.get("ast_accuracy", toolcall_overall.get("ast_match_accuracy"))),
        "BFCL Irrel Refusal": float(bfcl["irrelevance_overall"]["refusal_accuracy"]),
        "When2Call MCQ": float(when2call["accuracy"]),
    }


def extract_when2call_metrics(summary: dict[str, Any]) -> dict[str, float]:
    when2call = summary["when2call_mcq"]
    by_category = when2call["by_category"]
    return {
        "MCQ Acc": float(when2call["accuracy"]),
        "tool_call": float(by_category["tool_call"]["accuracy"]),
        "request_for_info": float(by_category["request_for_info"]["accuracy"]),
        "cannot_answer": float(by_category["cannot_answer"]["accuracy"]),
    }


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) < 2:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def collect_runs() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    main_summary_rows: list[dict[str, Any]] = []
    per_seed_rows: list[dict[str, Any]] = []
    when2call_rows: list[dict[str, Any]] = []

    for method, runs in RUNS.items():
        main_values: dict[str, list[float]] = {metric: [] for metric in MAIN_METRICS}
        when2call_values: dict[str, list[float]] = {metric: [] for metric in WHEN2CALL_METRICS}

        for run_name, path in runs:
            if not path.exists():
                raise FileNotFoundError(f"Missing eval summary for {method} {run_name}: {path}")
            summary = load_json(path)
            main = extract_main_metrics(summary)
            when2call = extract_when2call_metrics(summary)

            for metric, value in main.items():
                main_values[metric].append(value)
            for metric, value in when2call.items():
                when2call_values[metric].append(value)

            seed_row: dict[str, Any] = {"Method": method, "Run": run_name}
            seed_row.update(main)
            per_seed_rows.append(seed_row)

        summary_row: dict[str, Any] = {"method": method, "n": len(runs)}
        for metric in MAIN_METRICS:
            mean, std = mean_std(main_values[metric])
            summary_row[f"{metric}_mean"] = mean
            summary_row[f"{metric}_std"] = std
        main_summary_rows.append(summary_row)

        when2call_row: dict[str, Any] = {"Method": method, "n": len(runs)}
        for metric in WHEN2CALL_METRICS:
            mean, std = mean_std(when2call_values[metric])
            when2call_row[f"{metric}_mean"] = mean
            when2call_row[f"{metric}_std"] = std
        when2call_rows.append(when2call_row)

    return main_summary_rows, per_seed_rows, when2call_rows


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def fmt_mean_std(row: dict[str, Any], metric: str, percent: bool = False) -> str:
    mean = float(row[f"{metric}_mean"])
    std = float(row[f"{metric}_std"])
    if percent:
        return f"{mean * 100:.1f} {PLUS_MINUS} {std * 100:.1f}"
    return f"{mean:.4f} {PLUS_MINUS} {std:.4f}"


def write_main_markdown(path: Path, summary_rows: list[dict[str, Any]], per_seed_rows: list[dict[str, Any]]) -> None:
    with path.open("w") as f:
        f.write("# Single-Turn Multi-Seed Summary\n\n")
        f.write("| Method | n | APIGen Acc | Over-call | Call Recall | Respond Recall | BFCL Overall | BFCL Tool AST | BFCL Irrel Refusal | When2Call MCQ |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in summary_rows:
            f.write(
                "| {method} | {n} | {acc} | {over} | {call} | {resp} | {bfcl} | {ast} | {refusal} | {w2c} |\n".format(
                    method=row["method"],
                    n=row["n"],
                    acc=fmt_mean_std(row, "APIGen Acc"),
                    over=fmt_mean_std(row, "APIGen Over-call"),
                    call=fmt_mean_std(row, "APIGen Call Recall"),
                    resp=fmt_mean_std(row, "APIGen Respond Recall"),
                    bfcl=fmt_mean_std(row, "BFCL Overall"),
                    ast=fmt_mean_std(row, "BFCL Tool AST"),
                    refusal=fmt_mean_std(row, "BFCL Irrel Refusal"),
                    w2c=fmt_mean_std(row, "When2Call MCQ"),
                )
            )

        f.write("\n## Per-Seed Metrics\n\n")
        f.write("| Method | Run | APIGen Acc | Over-call | Call Recall | Respond Recall | BFCL Overall | When2Call MCQ |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|---:|\n")
        for row in per_seed_rows:
            f.write(
                "| {Method} | {Run} | {acc:.4f} | {over:.4f} | {call:.4f} | {resp:.4f} | {bfcl:.4f} | {w2c:.4f} |\n".format(
                    Method=row["Method"],
                    Run=row["Run"],
                    acc=row["APIGen Acc"],
                    over=row["APIGen Over-call"],
                    call=row["APIGen Call Recall"],
                    resp=row["APIGen Respond Recall"],
                    bfcl=row["BFCL Overall"],
                    w2c=row["When2Call MCQ"],
                )
            )


def write_when2call_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as f:
        f.write("# When2Call Category Multi-Seed Summary\n\n")
        f.write("| Method | n | MCQ Acc | tool_call | request_for_info | cannot_answer |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for row in rows:
            f.write(
                "| {Method} | {n} | {acc} | {tool} | {request} | {cannot} |\n".format(
                    Method=row["Method"],
                    n=row["n"],
                    acc=fmt_mean_std(row, "MCQ Acc", percent=True),
                    tool=fmt_mean_std(row, "tool_call", percent=True),
                    request=fmt_mean_std(row, "request_for_info", percent=True),
                    cannot=fmt_mean_std(row, "cannot_answer", percent=True),
                )
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate multi-seed single-turn evaluation summaries.")
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows, per_seed_rows, when2call_rows = collect_runs()

    summary_columns = ["method", "n"]
    for metric in MAIN_METRICS:
        summary_columns.extend([f"{metric}_mean", f"{metric}_std"])
    write_csv(out_dir / "multiseed_summary.csv", summary_rows, summary_columns)

    per_seed_columns = ["Method", "Run", *MAIN_METRICS]
    write_csv(out_dir / "multiseed_per_seed_metrics.csv", per_seed_rows, per_seed_columns)
    write_main_markdown(out_dir / "multiseed_summary.md", summary_rows, per_seed_rows)

    when2call_columns = ["Method", "n"]
    for metric in WHEN2CALL_METRICS:
        when2call_columns.extend([f"{metric}_mean", f"{metric}_std"])
    write_csv(out_dir / "when2call_category_multiseed_summary.csv", when2call_rows, when2call_columns)
    write_when2call_markdown(out_dir / "when2call_category_multiseed_summary.md", when2call_rows)

    print(f"Wrote multi-seed summaries to {out_dir}")


if __name__ == "__main__":
    main()
