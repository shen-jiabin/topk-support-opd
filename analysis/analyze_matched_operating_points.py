#!/usr/bin/env python3
"""Matched operating-point and cost-sensitive calibration analysis.

This analysis reuses two existing, protocol-separated result sources:

1. APIGen-MT full-generation decisions for four loss-calibration variants
   and the student-aware support-union intervention.
2. E1 first-token scores for Vanilla GKD, Soft Clamp, support union, and a
   non-positive Vanilla ``<tool_call>`` logit-bias sweep.

The two protocols are never pooled.  For a cost ratio
``rho = C_over_call / C_missed_call``, the reported class-balanced normalized
risk is

    R_rho = (rho * FPR_response + FNR_call) / (rho + 1).

For inference bias, a separate bias is selected for every seed and cost ratio
on validation, then frozen on test.  No test-set operating-point selection is
performed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "paper-one-dragon-matplotlib"),
)

import matplotlib.pyplot as plt


PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_E1_DIR = PROJECT / "phase2-experiment/results/e1_boundary/summary"
DEFAULT_APIGEN_CSV = (
    PROJECT
    / "phase2-experiment/results/multiseed_eval/single_turn/multiseed_per_seed_metrics.csv"
)
DEFAULT_TOPK_UNION_CSV = PROJECT / "phase2-experiment/results/topk_union/per_seed.csv"
DEFAULT_OUTPUT_DIR = (
    PROJECT / "phase2-experiment/results/analysis_outputs/matched_operating_points"
)

SEEDS = (42, 44, 60)
REPRESENTATIVE_RATIOS = (0.25, 0.5, 1.0, 2.0, 4.0)

COLORS = {
    "Vanilla GKD": "#0173B2",
    "Hard Clip": "#DE8F05",
    "Global Reweight": "#CC78BC",
    "Soft Clamp": "#029E73",
    "Top-K Union": "#333333",
    "Vanilla + val-tuned bias": "#D55E00",
}
LINESTYLES = {
    "Vanilla GKD": "-",
    "Hard Clip": "--",
    "Global Reweight": "-.",
    "Soft Clamp": ":",
    "Top-K Union": (0, (3, 1, 1, 1)),
    "Vanilla + val-tuned bias": "-",
}
DISPLAY_NAMES = {"Top-K Union": "Support union"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample_std(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def normalized_risk(over_calling: float, call_recall: float, ratio: float) -> float:
    if ratio <= 0:
        raise ValueError("cost ratio must be positive")
    false_negative = 1.0 - call_recall
    return (ratio * over_calling + false_negative) / (ratio + 1.0)


def seed_from_name(value: str) -> int:
    match = re.search(r"seed(\d+)", value)
    if not match:
        raise ValueError(f"cannot extract seed from {value!r}")
    return int(match.group(1))


def cost_grid() -> list[float]:
    # Dense log-spaced grid, augmented with exact paper-facing ratios.
    values = {
        round(math.exp(math.log(0.25) + i * (math.log(4.0) - math.log(0.25)) / 80), 10)
        for i in range(81)
    }
    values.update(REPRESENTATIVE_RATIOS)
    return sorted(values)


def aggregate(
    rows: Iterable[dict[str, Any]],
    keys: Sequence[str],
    metrics: Sequence[str],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)

    output: list[dict[str, Any]] = []
    for group_key, items in sorted(grouped.items()):
        out = dict(zip(keys, group_key))
        out["n"] = len(items)
        for metric in metrics:
            values = [float(item[metric]) for item in items]
            out[f"{metric}_mean"] = statistics.mean(values)
            out[f"{metric}_std"] = sample_std(values)
        output.append(out)
    return output


def validate_e1_sweeps(
    val_rows: list[dict[str, str]], test_rows: list[dict[str, str]]
) -> dict[str, Any]:
    if len(val_rows) != len(test_rows):
        raise ValueError("validation/test bias sweep row counts differ")

    validation: dict[str, Any] = {"models": {}, "all_checks_pass": True}
    for split_name, rows in (("val", val_rows), ("test", test_rows)):
        by_model: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            by_model[row["model"]].append(row)
        if len(by_model) != 3:
            raise ValueError(f"expected three Vanilla seeds in {split_name}, got {len(by_model)}")
        for model, items in by_model.items():
            biases = sorted(float(item["bias"]) for item in items)
            steps = [round(b - a, 8) for a, b in zip(biases, biases[1:])]
            if len(items) != 101 or biases[0] != -5.0 or biases[-1] != 0.0:
                raise ValueError(f"unexpected bias grid for {model} {split_name}")
            if not steps or max(abs(step - 0.05) for step in steps) > 1e-8:
                raise ValueError(f"bias grid is not step 0.05 for {model} {split_name}")
            validation["models"].setdefault(model, {})[split_name] = {
                "rows": len(items),
                "bias_min": biases[0],
                "bias_max": biases[-1],
                "bias_step": 0.05,
            }

    val_keys = {(row["model"], float(row["bias"])) for row in val_rows}
    test_keys = {(row["model"], float(row["bias"])) for row in test_rows}
    if val_keys != test_keys:
        raise ValueError("validation/test model-bias keys differ")
    return validation


def collect_matched_rows(
    matched: list[dict[str, str]], boundary: list[dict[str, str]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    test_matched = [row for row in matched if row["split"] == "test"]
    vanilla_test = [
        row
        for row in boundary
        if row["split"] == "test" and row["model"].startswith("gkd_vanilla_seed")
    ]
    if len(vanilla_test) != 3:
        raise ValueError(f"expected three unbiased Vanilla E1 rows, got {len(vanilla_test)}")

    rows: list[dict[str, Any]] = []
    for row in vanilla_test:
        rows.append(
            {
                "setting": "Vanilla GKD, no bias",
                "seed": seed_from_name(row["model"]),
                "bias": 0.0,
                "response_entry_error": 100.0 * float(row["response_tool_entry_rate"]),
                "call_recall": 100.0 * float(row["tool_entry_call_recall"]),
                "decision_accuracy": 100.0 * float(row["first_token_decision_accuracy"]),
            }
        )

    source_names = {
        "soft_unbiased": "Soft Clamp, no bias",
        "matched_over_calling": "Biased Vanilla, val-matched response entry",
        "matched_call_recall": "Biased Vanilla, val-matched call recall",
    }
    for row in test_matched:
        rows.append(
            {
                "setting": source_names[row["bias_source"]],
                "seed": seed_from_name(row["model"]),
                "bias": float(row["bias"]),
                "response_entry_error": 100.0 * float(row["response_tool_entry_rate"]),
                "call_recall": 100.0 * float(row["tool_entry_call_recall"]),
                "decision_accuracy": 100.0 * float(row["first_token_decision_accuracy"]),
            }
        )

    expected_settings = {
        "Vanilla GKD, no bias",
        "Soft Clamp, no bias",
        "Biased Vanilla, val-matched response entry",
        "Biased Vanilla, val-matched call recall",
    }
    for setting in expected_settings:
        seeds = sorted(row["seed"] for row in rows if row["setting"] == setting)
        if seeds != list(SEEDS):
            raise ValueError(f"unexpected seeds for {setting}: {seeds}")

    summary = aggregate(
        rows,
        keys=("setting",),
        metrics=("bias", "response_entry_error", "call_recall", "decision_accuracy"),
    )

    by_setting_seed = {(row["setting"], row["seed"]): row for row in rows}
    deltas: list[dict[str, Any]] = []
    for matched_setting, target in (
        ("Biased Vanilla, val-matched response entry", "response_entry"),
        ("Biased Vanilla, val-matched call recall", "call_recall"),
    ):
        for seed in SEEDS:
            bias_row = by_setting_seed[(matched_setting, seed)]
            soft_row = by_setting_seed[("Soft Clamp, no bias", seed)]
            deltas.append(
                {
                    "target": target,
                    "seed": seed,
                    "bias_minus_soft_response_entry_error": (
                        bias_row["response_entry_error"] - soft_row["response_entry_error"]
                    ),
                    "bias_minus_soft_call_recall": bias_row["call_recall"] - soft_row["call_recall"],
                    "bias_minus_soft_decision_accuracy": (
                        bias_row["decision_accuracy"] - soft_row["decision_accuracy"]
                    ),
                }
            )
    return rows, summary + aggregate(
        deltas,
        keys=("target",),
        metrics=(
            "bias_minus_soft_response_entry_error",
            "bias_minus_soft_call_recall",
            "bias_minus_soft_decision_accuracy",
        ),
    )


def collect_e1_cost_rows(
    val_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    boundary: list[dict[str, str]],
    union_source: list[dict[str, str]],
    ratios: Sequence[float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    by_val: dict[str, list[dict[str, str]]] = defaultdict(list)
    test_lookup: dict[tuple[str, float], dict[str, str]] = {}
    for row in val_rows:
        by_val[row["model"]].append(row)
    for row in test_rows:
        test_lookup[(row["model"], round(float(row["bias"]), 8))] = row

    soft_lookup = {
        seed_from_name(row["model"]): row
        for row in boundary
        if row["split"] == "test" and row["model"].startswith("gkd_soft_clamp_seed")
    }
    vanilla_lookup = {
        seed_from_name(row["model"]): row
        for row in boundary
        if row["split"] == "test" and row["model"].startswith("gkd_vanilla_seed")
    }
    if sorted(soft_lookup) != list(SEEDS) or sorted(vanilla_lookup) != list(SEEDS):
        raise ValueError("missing E1 fixed-method seed rows")
    union_lookup = {
        int(row["seed"]): row for row in union_source if row["method"] == "union"
    }
    if sorted(union_lookup) != list(SEEDS):
        raise ValueError("missing support-union E1 seed rows")

    per_seed: list[dict[str, Any]] = []
    selected_biases: list[dict[str, Any]] = []
    for ratio in ratios:
        for seed in SEEDS:
            model = f"gkd_vanilla_seed{seed}"
            candidates = by_val[model]
            selected = min(
                candidates,
                key=lambda row: (
                    normalized_risk(
                        float(row["response_tool_entry_rate"]),
                        float(row["tool_entry_call_recall"]),
                        ratio,
                    ),
                    abs(float(row["bias"])),
                ),
            )
            bias = float(selected["bias"])
            test = test_lookup[(model, round(bias, 8))]
            selected_biases.append(
                {
                    "cost_ratio": ratio,
                    "seed": seed,
                    "selected_bias": bias,
                    "validation_response_entry_error": float(selected["response_tool_entry_rate"]),
                    "validation_call_recall": float(selected["tool_entry_call_recall"]),
                    "validation_normalized_risk": normalized_risk(
                        float(selected["response_tool_entry_rate"]),
                        float(selected["tool_entry_call_recall"]),
                        ratio,
                    ),
                    "test_response_entry_error": float(test["response_tool_entry_rate"]),
                    "test_call_recall": float(test["tool_entry_call_recall"]),
                    "test_normalized_risk": normalized_risk(
                        float(test["response_tool_entry_rate"]),
                        float(test["tool_entry_call_recall"]),
                        ratio,
                    ),
                }
            )

            for method, row in (
                ("Vanilla GKD", vanilla_lookup[seed]),
                ("Soft Clamp", soft_lookup[seed]),
                ("Top-K Union", union_lookup[seed]),
                ("Vanilla + val-tuned bias", test),
            ):
                if method == "Top-K Union":
                    over = float(row["e1_over_calling"])
                    recall = float(row["e1_call_recall"])
                else:
                    over = float(row["response_tool_entry_rate"])
                    recall = float(row["tool_entry_call_recall"])
                per_seed.append(
                    {
                        "cost_ratio": ratio,
                        "method": method,
                        "seed": seed,
                        "response_entry_error": over,
                        "call_recall": recall,
                        "normalized_risk": normalized_risk(over, recall, ratio),
                        "selected_bias": bias if method == "Vanilla + val-tuned bias" else 0.0,
                    }
                )

    summary = aggregate(
        per_seed,
        keys=("cost_ratio", "method"),
        metrics=("response_entry_error", "call_recall", "normalized_risk", "selected_bias"),
    )
    bias_summary = aggregate(
        selected_biases,
        keys=("cost_ratio",),
        metrics=(
            "selected_bias",
            "validation_response_entry_error",
            "validation_call_recall",
            "validation_normalized_risk",
            "test_response_entry_error",
            "test_call_recall",
            "test_normalized_risk",
        ),
    )
    return per_seed, summary, selected_biases + bias_summary


def collect_apigen_cost_rows(
    path: Path, union_source: list[dict[str, str]], ratios: Sequence[float]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source = read_csv(path)
    expected_methods = {"Vanilla GKD", "Hard Clip", "Global Reweight", "Soft Clamp"}
    source = [row for row in source if row["Method"] in expected_methods]
    if len(source) != 12:
        raise ValueError(f"expected 12 APIGen method-seed rows, got {len(source)}")

    union_rows = [row for row in union_source if row["method"] == "union"]
    if sorted(int(row["seed"]) for row in union_rows) != list(SEEDS):
        raise ValueError("missing support-union APIGen seed rows")

    rows: list[dict[str, Any]] = []
    for ratio in ratios:
        for row in source:
            over = float(row["APIGen Over-call"])
            recall = float(row["APIGen Call Recall"])
            rows.append(
                {
                    "cost_ratio": ratio,
                    "method": row["Method"],
                    "seed": seed_from_name(row["Run"]),
                    "over_calling": over,
                    "call_recall": recall,
                    "normalized_risk": normalized_risk(over, recall, ratio),
                }
            )
        for row in union_rows:
            over = float(row["apigen_over_calling"])
            recall = float(row["apigen_call_recall"])
            rows.append(
                {
                    "cost_ratio": ratio,
                    "method": "Top-K Union",
                    "seed": int(row["seed"]),
                    "over_calling": over,
                    "call_recall": recall,
                    "normalized_risk": normalized_risk(over, recall, ratio),
                }
            )
    summary = aggregate(
        rows,
        keys=("cost_ratio", "method"),
        metrics=("over_calling", "call_recall", "normalized_risk"),
    )
    return rows, summary


def configure_plot() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_risk_curves(
    apigen_summary: list[dict[str, Any]],
    e1_summary: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    configure_plot()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65), sharey=False)
    tick_values = list(REPRESENTATIVE_RATIOS)

    for ax, rows, methods, title in (
        (
            axes[0],
            apigen_summary,
            (
                "Vanilla GKD",
                "Hard Clip",
                "Global Reweight",
                "Soft Clamp",
                "Top-K Union",
            ),
            "(a) APIGen full-generation",
        ),
        (
            axes[1],
            e1_summary,
            (
                "Vanilla GKD",
                "Soft Clamp",
                "Top-K Union",
                "Vanilla + val-tuned bias",
            ),
            "(b) E1 first-token operating points",
        ),
    ):
        for method in methods:
            method_rows = sorted(
                (row for row in rows if row["method"] == method),
                key=lambda row: float(row["cost_ratio"]),
            )
            x = [float(row["cost_ratio"]) for row in method_rows]
            mean = [100.0 * float(row["normalized_risk_mean"]) for row in method_rows]
            std = [100.0 * float(row["normalized_risk_std"]) for row in method_rows]
            ax.plot(
                x,
                mean,
                color=COLORS[method],
                linestyle=LINESTYLES[method],
                linewidth=1.8,
                label=DISPLAY_NAMES.get(method, method),
            )
            ax.fill_between(
                x,
                [max(0.0, m - s) for m, s in zip(mean, std)],
                [m + s for m, s in zip(mean, std)],
                color=COLORS[method],
                alpha=0.10,
                linewidth=0,
            )
        ax.axvline(1.0, color="#777777", linewidth=0.8, alpha=0.55)
        ax.set_xscale("log", base=2)
        ax.set_xticks(tick_values, [str(v).rstrip("0").rstrip(".") for v in tick_values])
        ax.set_xlabel(r"Over-call / missed-call cost ratio $\rho$")
        ax.set_ylabel("Normalized decision risk (%)")
        ax.set_title(title)
        ax.legend(frameon=True, framealpha=0.9, loc="best")

    fig.tight_layout(w_pad=1.6)
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(output_dir / f"cost_sensitive_operating_points.{suffix}")
    plt.close(fig)


def find_summary_row(
    rows: Sequence[dict[str, Any]], **keys: Any
) -> dict[str, Any]:
    matches = [row for row in rows if all(row.get(key) == value for key, value in keys.items())]
    if len(matches) != 1:
        raise ValueError(f"expected one row for {keys}, got {len(matches)}")
    return matches[0]


def fmt_pm(mean_value: float, std_value: float, scale: float = 100.0) -> str:
    return f"{scale * mean_value:.2f} +/- {scale * std_value:.2f}"


def write_report(
    path: Path,
    matched_summary: list[dict[str, Any]],
    apigen_summary: list[dict[str, Any]],
    e1_summary: list[dict[str, Any]],
    bias_summary: list[dict[str, Any]],
    validation: dict[str, Any],
) -> None:
    settings = [row for row in matched_summary if "setting" in row]
    deltas = [row for row in matched_summary if "target" in row]

    lines = [
        "# Matched Operating-Point and Cost-Sensitive Analysis",
        "",
        "This is an offline analysis of existing APIGen-MT full-generation outputs and E1 first-token score sweeps. No training or inference is rerun.",
        "",
        "## Metric",
        "",
        "Let `rho = C_over-call / C_missed-call`. We report class-balanced normalized decision risk",
        "",
        "`R_rho = (rho * over-calling + (1 - call recall)) / (rho + 1)`.",
        "",
        "At `rho=1`, this is the balanced decision error. APIGen and E1 are reported separately because APIGen parses complete generations while E1 scores only the first assistant token.",
        "",
        "## Validation-matched E1 operating points",
        "",
        "Biases are selected independently for each seed on validation, then frozen on test.",
        "",
        "| Setting | Response entry error | Tool-entry call recall | First-token accuracy |",
        "|---|---:|---:|---:|",
    ]
    setting_order = [
        "Vanilla GKD, no bias",
        "Soft Clamp, no bias",
        "Biased Vanilla, val-matched response entry",
        "Biased Vanilla, val-matched call recall",
    ]
    for setting in setting_order:
        row = find_summary_row(settings, setting=setting)
        lines.append(
            f"| {setting} | {row['response_entry_error_mean']:.2f} +/- {row['response_entry_error_std']:.2f} | "
            f"{row['call_recall_mean']:.2f} +/- {row['call_recall_std']:.2f} | "
            f"{row['decision_accuracy_mean']:.2f} +/- {row['decision_accuracy_std']:.2f} |"
        )

    lines.extend(["", "Paired test differences for biased Vanilla minus Soft Clamp:", ""])
    for target, label in (("response_entry", "validation-matched response entry"), ("call_recall", "validation-matched call recall")):
        row = find_summary_row(deltas, target=target)
        lines.append(
            f"- {label}: response-entry error {row['bias_minus_soft_response_entry_error_mean']:+.2f} +/- "
            f"{row['bias_minus_soft_response_entry_error_std']:.2f} points; call recall "
            f"{row['bias_minus_soft_call_recall_mean']:+.2f} +/- {row['bias_minus_soft_call_recall_std']:.2f}; "
            f"accuracy {row['bias_minus_soft_decision_accuracy_mean']:+.2f} +/- "
            f"{row['bias_minus_soft_decision_accuracy_std']:.2f}."
        )

    lines.extend(
        [
            "",
            "## Cost-sensitive results",
            "",
            "| rho | Best fixed APIGen method | APIGen risk | E1 Soft Clamp risk | E1 Support union risk | E1 tuned-bias risk | Mean selected bias |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for ratio in REPRESENTATIVE_RATIOS:
        apigen_at_ratio = [row for row in apigen_summary if float(row["cost_ratio"]) == ratio]
        best = min(apigen_at_ratio, key=lambda row: float(row["normalized_risk_mean"]))
        soft = find_summary_row(e1_summary, cost_ratio=ratio, method="Soft Clamp")
        union = find_summary_row(e1_summary, cost_ratio=ratio, method="Top-K Union")
        tuned = find_summary_row(e1_summary, cost_ratio=ratio, method="Vanilla + val-tuned bias")
        bias = find_summary_row(bias_summary, cost_ratio=ratio)
        lines.append(
            f"| {ratio:g} | {DISPLAY_NAMES.get(str(best['method']), best['method'])} | {fmt_pm(best['normalized_risk_mean'], best['normalized_risk_std'])} | "
            f"{fmt_pm(soft['normalized_risk_mean'], soft['normalized_risk_std'])} | "
            f"{fmt_pm(union['normalized_risk_mean'], union['normalized_risk_std'])} | "
            f"{fmt_pm(tuned['normalized_risk_mean'], tuned['normalized_risk_std'])} | "
            f"{bias['selected_bias_mean']:.2f} +/- {bias['selected_bias_std']:.2f} |"
        )

    wins = []
    for ratio in REPRESENTATIVE_RATIOS:
        soft = find_summary_row(e1_summary, cost_ratio=ratio, method="Soft Clamp")
        union = find_summary_row(e1_summary, cost_ratio=ratio, method="Top-K Union")
        tuned = find_summary_row(e1_summary, cost_ratio=ratio, method="Vanilla + val-tuned bias")
        candidates = {
            "Soft Clamp": soft["normalized_risk_mean"],
            "Top-K Union": union["normalized_risk_mean"],
            "tuned bias": tuned["normalized_risk_mean"],
        }
        winner_key = min(candidates, key=candidates.get)
        winner = DISPLAY_NAMES.get(winner_key, winner_key)
        wins.append(f"rho={ratio:g}: {winner}")

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- The APIGen fixed methods exchange rank as the deployment cost ratio changes: Vanilla is preferred when missed calls dominate, while Support union is preferred from equal costs upward.",
            "- Validation-matched comparisons give Soft Clamp a small test-set advantage over a scalar entry bias at the two pre-specified operating points, but the gap is not large relative to three-seed variation.",
            f"- Cost-aware validation tuning gives the following representative E1 winners: {', '.join(wins)}.",
            "- Inference bias is therefore a strong deployment-time comparator. Soft Clamp's distinct value is that it fixes an operating point during training and needs no decoder hook or deployment-time cost selection, not that it uniformly dominates calibrated inference.",
            "",
            "## Limitations",
            "",
            "- E1 is a first-token counterfactual and must not be read as full-generation APIGen over-calling.",
            "- The inference sweep contains only non-positive biases, matching the intervention goal of reducing excess calls.",
            "- All uncertainty is sample standard deviation over seeds 42, 44, and 60; three seeds do not support a strong significance claim.",
            f"- The audited inference grid has 101 points from -5 to 0 in steps of 0.05 ({'PASS' if validation['all_checks_pass'] else 'FAIL'}).",
            "",
            "## Artifacts",
            "",
            "- `cost_sensitive_operating_points.pdf` / `.png`: paper figure.",
            "- `matched_operating_points_per_seed.csv`, `matched_operating_points_summary.csv`, and `matched_operating_point_deltas.csv`: validation-matched E1 comparison.",
            "- `e1_cost_risk_per_seed.csv`, `e1_cost_risk_summary.csv`, and `e1_selected_biases.csv`: E1 cost analysis.",
            "- `apigen_cost_risk_per_seed.csv` and `apigen_cost_risk_summary.csv`: full-generation trained-method comparison.",
            "- `summary.json`: definitions, validation checks, and representative rows.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e1_dir", type=Path, default=DEFAULT_E1_DIR)
    parser.add_argument("--apigen_csv", type=Path, default=DEFAULT_APIGEN_CSV)
    parser.add_argument("--topk_union_csv", type=Path, default=DEFAULT_TOPK_UNION_CSV)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    val_rows = read_csv(args.e1_dir / "vanilla_bias_sweep_val.csv")
    test_rows = read_csv(args.e1_dir / "vanilla_bias_sweep_test.csv")
    boundary = read_csv(args.e1_dir / "boundary_metrics_unbiased.csv")
    matched = read_csv(args.e1_dir / "matched_counterfactuals.csv")
    union_source = read_csv(args.topk_union_csv)
    validation = validate_e1_sweeps(val_rows, test_rows)
    ratios = cost_grid()

    matched_per_seed, matched_summary = collect_matched_rows(matched, boundary)
    e1_per_seed, e1_summary, bias_rows = collect_e1_cost_rows(
        val_rows, test_rows, boundary, union_source, ratios
    )
    selected_biases = [row for row in bias_rows if "seed" in row]
    bias_summary = [row for row in bias_rows if "n" in row]
    apigen_per_seed, apigen_summary = collect_apigen_cost_rows(
        args.apigen_csv, union_source, ratios
    )

    write_csv(args.output_dir / "matched_operating_points_per_seed.csv", matched_per_seed)
    write_csv(
        args.output_dir / "matched_operating_points_summary.csv",
        [row for row in matched_summary if "setting" in row],
    )
    write_csv(
        args.output_dir / "matched_operating_point_deltas.csv",
        [row for row in matched_summary if "target" in row],
    )
    write_csv(args.output_dir / "e1_cost_risk_per_seed.csv", e1_per_seed)
    write_csv(args.output_dir / "e1_cost_risk_summary.csv", e1_summary)
    write_csv(args.output_dir / "e1_selected_biases.csv", selected_biases)
    write_csv(args.output_dir / "e1_selected_bias_summary.csv", bias_summary)
    write_csv(args.output_dir / "apigen_cost_risk_per_seed.csv", apigen_per_seed)
    write_csv(args.output_dir / "apigen_cost_risk_summary.csv", apigen_summary)

    representative = {
        "apigen": [row for row in apigen_summary if row["cost_ratio"] in REPRESENTATIVE_RATIOS],
        "e1": [row for row in e1_summary if row["cost_ratio"] in REPRESENTATIVE_RATIOS],
        "selected_bias": [row for row in bias_summary if row["cost_ratio"] in REPRESENTATIVE_RATIOS],
    }
    summary = {
        "definitions": {
            "cost_ratio": "C_over_call / C_missed_call",
            "normalized_risk": "(cost_ratio * over_calling + (1 - call_recall)) / (cost_ratio + 1)",
            "selection": "per-seed bias minimizes validation normalized risk; ties choose smallest absolute bias; selected bias is frozen on test",
            "protocol_separation": "APIGen full-generation and E1 first-token results are never pooled",
        },
        "validation": validation,
        "matched_operating_points": matched_summary,
        "representative_cost_rows": representative,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )

    plot_risk_curves(apigen_summary, e1_summary, args.output_dir)
    write_report(
        args.output_dir / "report.md",
        matched_summary,
        apigen_summary,
        e1_summary,
        bias_summary,
        validation,
    )
    print(f"[DONE] wrote matched operating-point analysis to {args.output_dir}")


if __name__ == "__main__":
    main()
