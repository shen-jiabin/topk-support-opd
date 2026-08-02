#!/usr/bin/env python3
"""Plot E1 inference-time tool-entry bias Pareto curves."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, Iterable, List

import matplotlib.pyplot as plt


DEFAULT_SUMMARY_DIR = Path(
    "phase2-experiment/results/e1_boundary/summary"
)
DEFAULT_OUTPUT_DIR = Path(
    "phase2-experiment/results/analysis_outputs/e1_boundary"
)
DEFAULT_TOPK_UNION_SCORE_DIR = Path(
    "phase2-experiment/results/topk_union/e1/scores"
)


COLORS = {
    "vanilla": "#0173B2",
    "soft": "#029E73",
    "union": "#D55E00",
    "matched_over": "#CA9161",
    "matched_call": "#CC78BC",
}


def read_csv(path: Path) -> List[Dict[str, Any]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def f(row: Dict[str, Any], key: str) -> float:
    return float(row[key])


def pct(row: Dict[str, Any], key: str) -> float:
    return 100.0 * f(row, key)


def sample_std(values: List[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 12,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 8,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def aggregate_by_bias(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, float]]:
    grouped: Dict[float, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[round(f(row, "bias"), 6)].append(row)

    out = []
    for bias, items in sorted(grouped.items()):
        x_vals = [pct(r, "response_tool_entry_rate") for r in items]
        y_vals = [pct(r, "tool_entry_call_recall") for r in items]
        acc_vals = [pct(r, "first_token_decision_accuracy") for r in items]
        out.append(
            {
                "bias": bias,
                "x_mean": mean(x_vals),
                "x_std": sample_std(x_vals),
                "y_mean": mean(y_vals),
                "y_std": sample_std(y_vals),
                "acc_mean": mean(acc_vals),
                "acc_std": sample_std(acc_vals),
            }
        )
    return out


def summarize_union_scores(score_dir: Path) -> List[Dict[str, float]]:
    rows = []
    for seed in (42, 44, 60):
        records = read_jsonl(score_dir / f"gkd_topk_union_seed{seed}.test.jsonl")
        call = [record for record in records if record["label"] == "should_call"]
        response = [record for record in records if record["label"] == "should_respond"]
        if len(call) != 2000 or len(response) != 2000:
            raise ValueError(f"unexpected support-union E1 counts for seed {seed}")
        call_recall = mean(float(record["tool_top1"]) for record in call)
        response_error = mean(float(record["tool_top1"]) for record in response)
        rows.append(
            {
                "seed": float(seed),
                "response_tool_entry_rate": response_error,
                "tool_entry_call_recall": call_recall,
                "first_token_decision_accuracy": (call_recall + 1.0 - response_error) / 2.0,
            }
        )
    return rows


def write_points_csv(
    path: Path,
    vanilla_rows: List[Dict[str, Any]],
    soft_rows: List[Dict[str, Any]],
    union_rows: List[Dict[str, Any]],
    matched_rows: List[Dict[str, Any]],
) -> None:
    settings = [
        ("Reference", "Vanilla GKD", vanilla_rows),
        ("Loss calibration", "Soft Clamp", soft_rows),
        ("Support construction", "Teacher/student support union", union_rows),
        (
            "Decoding calibration",
            "Biased Vanilla: matched response entry",
            [row for row in matched_rows if row["bias_source"] == "matched_over_calling"],
        ),
        (
            "Decoding calibration",
            "Biased Vanilla: matched call recall",
            [row for row in matched_rows if row["bias_source"] == "matched_call_recall"],
        ),
    ]
    output = []
    for layer, setting, rows in settings:
        x = [pct(row, "response_tool_entry_rate") for row in rows]
        y = [pct(row, "tool_entry_call_recall") for row in rows]
        acc = [pct(row, "first_token_decision_accuracy") for row in rows]
        output.append(
            {
                "layer": layer,
                "setting": setting,
                "n_seeds": len(rows),
                "response_entry_error_mean": mean(x),
                "response_entry_error_std": sample_std(x),
                "call_entry_recall_mean": mean(y),
                "call_entry_recall_std": sample_std(y),
                "decision_accuracy_mean": mean(acc),
                "decision_accuracy_std": sample_std(acc),
            }
        )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


def write_report(
    path: Path,
    soft_rows: List[Dict[str, Any]],
    union_rows: List[Dict[str, Any]],
    vanilla_rows: List[Dict[str, Any]],
    matched_rows: List[Dict[str, Any]],
) -> None:
    def summarize(rows: List[Dict[str, Any]]) -> Dict[str, float]:
        return {
            "entry_error_mean": mean(pct(r, "response_tool_entry_rate") for r in rows),
            "entry_error_std": sample_std([pct(r, "response_tool_entry_rate") for r in rows]),
            "call_recall_mean": mean(pct(r, "tool_entry_call_recall") for r in rows),
            "call_recall_std": sample_std([pct(r, "tool_entry_call_recall") for r in rows]),
            "acc_mean": mean(pct(r, "first_token_decision_accuracy") for r in rows),
            "acc_std": sample_std([pct(r, "first_token_decision_accuracy") for r in rows]),
        }

    soft = summarize(soft_rows)
    union = summarize(union_rows)
    vanilla = summarize(vanilla_rows)
    matched_over = summarize([r for r in matched_rows if r["bias_source"] == "matched_over_calling"])
    matched_call = summarize([r for r in matched_rows if r["bias_source"] == "matched_call_recall"])

    lines = [
        "# E1 Boundary Bias Pareto Summary",
        "",
        "All metrics are first-token tool-entry diagnostics on the APIGen-MT test split.",
        "They should not be conflated with full-generation APIGen over-calling.",
        "",
        "| Setting | Response tool-entry error | Tool-entry call recall | First-token decision acc. |",
        "|---|---:|---:|---:|",
    ]
    for name, data in [
        ("Vanilla GKD, no bias", vanilla),
        ("Soft Clamp, no inference bias", soft),
        ("Teacher/student support union", union),
        ("Biased Vanilla, val-matched response entry error", matched_over),
        ("Biased Vanilla, val-matched call recall", matched_call),
    ]:
        lines.append(
            f"| {name} | {data['entry_error_mean']:.1f} +/- {data['entry_error_std']:.1f} | "
            f"{data['call_recall_mean']:.1f} +/- {data['call_recall_std']:.1f} | "
            f"{data['acc_mean']:.1f} +/- {data['acc_std']:.1f} |"
        )

    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- A per-seed validation-tuned scalar bias nearly reproduces Soft Clamp's mean response-side first-token entry reduction.",
            "- At that operating point, biased Vanilla has lower tool-entry call recall, lower first-token decision accuracy, and larger seed variability than Soft Clamp.",
            "- The teacher/student support union reaches a lower response-entry error while retaining higher call-entry recall than Soft Clamp; its separate AUC increase indicates more than a scalar threshold shift.",
            "- This is a first-token counterfactual. It does not determine whether the difference persists under full-generation or multi-turn inference.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary_dir", type=Path, default=DEFAULT_SUMMARY_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--topk_union_score_dir", type=Path, default=DEFAULT_TOPK_UNION_SCORE_DIR
    )
    args = parser.parse_args()

    configure_matplotlib()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sweep_test = read_csv(args.summary_dir / "vanilla_bias_sweep_test.csv")
    boundary = read_csv(args.summary_dir / "boundary_metrics_unbiased.csv")
    matched = read_csv(args.summary_dir / "matched_counterfactuals.csv")

    vanilla_test = [
        r
        for r in boundary
        if r["split"] == "test" and r["model"].startswith("gkd_vanilla")
    ]
    soft_test = [
        r
        for r in boundary
        if r["split"] == "test" and r["model"].startswith("gkd_soft_clamp")
    ]
    matched_test = [r for r in matched if r["split"] == "test" and r["model"].startswith("gkd_vanilla")]
    union_test = summarize_union_scores(args.topk_union_score_dir)

    fig, ax = plt.subplots(figsize=(6.2, 3.6))

    by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in sweep_test:
        by_model[row["model"]].append(row)

    for model, rows in sorted(by_model.items()):
        rows = sorted(rows, key=lambda r: f(r, "bias"))
        ax.plot(
            [pct(r, "response_tool_entry_rate") for r in rows],
            [pct(r, "tool_entry_call_recall") for r in rows],
            color=COLORS["vanilla"],
            alpha=0.28,
            linewidth=1.0,
        )

    agg = aggregate_by_bias(sweep_test)
    ax.plot(
        [r["x_mean"] for r in agg],
        [r["y_mean"] for r in agg],
        color=COLORS["vanilla"],
        linewidth=2.3,
        label="Vanilla + bias sweep",
    )

    vanilla_x = [pct(r, "response_tool_entry_rate") for r in vanilla_test]
    vanilla_y = [pct(r, "tool_entry_call_recall") for r in vanilla_test]
    ax.errorbar(
        mean(vanilla_x),
        mean(vanilla_y),
        xerr=sample_std(vanilla_x),
        yerr=sample_std(vanilla_y),
        fmt="o",
        color=COLORS["vanilla"],
        markersize=6,
        capsize=3,
        label="Vanilla",
        zorder=5,
    )

    soft_x = [pct(r, "response_tool_entry_rate") for r in soft_test]
    soft_y = [pct(r, "tool_entry_call_recall") for r in soft_test]
    ax.errorbar(
        mean(soft_x),
        mean(soft_y),
        xerr=sample_std(soft_x),
        yerr=sample_std(soft_y),
        fmt="*",
        color=COLORS["soft"],
        markersize=11,
        capsize=3,
        label="Loss: Soft Clamp",
        zorder=6,
    )

    union_x = [pct(r, "response_tool_entry_rate") for r in union_test]
    union_y = [pct(r, "tool_entry_call_recall") for r in union_test]
    ax.errorbar(
        mean(union_x),
        mean(union_y),
        xerr=sample_std(union_x),
        yerr=sample_std(union_y),
        fmt="P",
        color=COLORS["union"],
        markersize=8,
        capsize=3,
        label="Support: union",
        zorder=7,
    )

    for source, label, color, marker in [
        ("matched_over_calling", "Decode: match entry", COLORS["matched_over"], "X"),
        ("matched_call_recall", "Decode: match recall", COLORS["matched_call"], "D"),
    ]:
        rows = [r for r in matched_test if r["bias_source"] == source]
        x_vals = [pct(r, "response_tool_entry_rate") for r in rows]
        y_vals = [pct(r, "tool_entry_call_recall") for r in rows]
        ax.errorbar(
            mean(x_vals),
            mean(y_vals),
            xerr=sample_std(x_vals),
            yerr=sample_std(y_vals),
            fmt=marker,
            color=color,
            markersize=6,
            capsize=3,
            label=label,
            zorder=8,
        )

    ax.set_xlabel("Response tool-entry error (%)")
    ax.set_ylabel("Tool-entry call recall (%)")
    ax.set_xlim(7.5, 17.5)
    ax.set_ylim(86.5, 93.5)
    ax.legend(
        loc="lower right",
        frameon=True,
        framealpha=0.92,
        handlelength=1.8,
        ncol=2,
    )
    fig.tight_layout()

    pdf_path = args.output_dir / "e1_tool_entry_pareto.pdf"
    png_path = args.output_dir / "e1_tool_entry_pareto.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)

    write_report(
        args.summary_dir / "e1_boundary_pareto_report.md",
        soft_test,
        union_test,
        vanilla_test,
        matched_test,
    )
    write_points_csv(
        args.output_dir / "e1_intervention_layer_points.csv",
        vanilla_test,
        soft_test,
        union_test,
        matched_test,
    )
    print(f"[DONE] wrote {pdf_path}")
    print(f"[DONE] wrote {png_path}")
    print(f"[DONE] wrote {args.summary_dir / 'e1_boundary_pareto_report.md'}")


if __name__ == "__main__":
    main()
