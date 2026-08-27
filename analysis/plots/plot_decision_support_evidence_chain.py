#!/usr/bin/env python3
"""Plot the support-omission evidence chain from canonical Phase-2 artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "paper-one-dragon-matplotlib"),
)

import matplotlib.pyplot as plt


PROJECT = Path(__file__).resolve().parents[3]
PHASE2 = PROJECT / "phase2-experiment"
DEFAULT_SUPPORT_AUDIT = (
    PHASE2
    / "results/analysis_outputs/mode_mismatch_replay/topk_support_sensitivity/summary.json"
)
DEFAULT_FIRST_POSITION = (
    PHASE2
    / "results/analysis_outputs/support_injection/support_injection_plot_data.csv"
)
DEFAULT_FIRST_POSITION_SUMMARY = (
    PHASE2 / "results/support_injection/multiseed_summary.json"
)
DEFAULT_SUPPORT_CONTROLS = PHASE2 / "results/support_controls/per_seed.csv"
DEFAULT_OUTPUT_DIR = PHASE2 / "results/analysis_outputs/support_evidence_chain"

SEEDS = (42, 44, 60)
COLORS = {
    "blue": "#0173B2",
    "orange": "#DE8F05",
    "green": "#029E73",
    "vermillion": "#D55E00",
    "purple": "#CC78BC",
    "gray": "#7A7A7A",
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
        }
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sample_summary(values: list[float]) -> tuple[float, float]:
    if len(values) != len(SEEDS):
        raise ValueError(f"expected {len(SEEDS)} seed values, found {len(values)}")
    return mean(values), stdev(values)


def validate_seeds(rows: list[dict[str, str]], methods: set[str]) -> None:
    for method in methods:
        observed = {int(row["seed"]) for row in rows if row["method"] == method}
        if observed != set(SEEDS):
            raise ValueError(f"{method}: expected seeds {SEEDS}, found {sorted(observed)}")


def load_panel_a(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    pooled = payload["pooled"]
    rows: list[dict[str, object]] = []
    for k in (32, 64, 128, 256):
        rows.append(
            {
                "support": f"K={k}",
                "coverage_pct": 100.0 * float(pooled["coverage"][f"k{k}"]),
                "teacher_mass_pct": 100.0 * float(pooled["teacher_mass"][f"k{k}"]),
            }
        )
    rows.append(
        {
            "support": "K=32+entry",
            "coverage_pct": 100.0,
            "teacher_mass_pct": None,
        }
    )
    if int(pooled["samples"]) != 1500:
        raise ValueError(f"expected 1500 support-audit prompts, found {pooled['samples']}")
    return rows


def load_panel_b(
    first_position_path: Path, controls_path: Path
) -> list[dict[str, object]]:
    first_rows = read_csv(first_position_path)
    controls = read_csv(controls_path)
    validate_seeds(controls, {"vanilla", "all_position"})

    by_metric_method: dict[tuple[str, str], list[float]] = defaultdict(list)
    method_map = {"vanilla": "Vanilla", "support": "First-position"}
    metric_map = {
        "E1 response entry error": "E1 entry error",
        "APIGen over-calling": "Full-generation over-calling",
    }
    for row in first_rows:
        if row["metric"] not in metric_map or row["method"] not in method_map:
            continue
        by_metric_method[(metric_map[row["metric"]], method_map[row["method"]])].append(
            float(row["value"])
        )

    all_position = [row for row in controls if row["method"] == "all_position"]
    by_metric_method[("E1 entry error", "All-position")] = [
        100.0 * float(row["e1_response_entry_error"]) for row in all_position
    ]
    by_metric_method[("Full-generation over-calling", "All-position")] = [
        100.0 * float(row["apigen_over_calling"]) for row in all_position
    ]

    output: list[dict[str, object]] = []
    for metric in ("E1 entry error", "Full-generation over-calling"):
        for method in ("Vanilla", "First-position", "All-position"):
            values = by_metric_method[(metric, method)]
            avg, std = sample_summary(values)
            output.append(
                {
                    "metric": metric,
                    "method": method,
                    "mean_pct": avg,
                    "std_pct": std,
                    "seed_values_pct": values,
                }
            )
    return output


def load_panel_c(
    first_position_summary_path: Path, controls_path: Path
) -> list[dict[str, object]]:
    controls = read_csv(controls_path)
    validate_seeds(controls, {"vanilla", "placebo", "all_position"})
    with first_position_summary_path.open(encoding="utf-8") as handle:
        first_position_payload = json.load(handle)
    first_by_seed = first_position_payload["single_turn"]["by_seed"]
    observed_first_seeds = {int(seed) for seed in first_by_seed}
    if observed_first_seeds != set(SEEDS):
        raise ValueError(
            f"first-position: expected seeds {SEEDS}, found {sorted(observed_first_seeds)}"
        )

    controls_vanilla = {
        int(row["seed"]): row for row in controls if row["method"] == "vanilla"
    }
    first_position_rows: list[dict[str, object]] = []
    for seed in SEEDS:
        summary = first_by_seed[str(seed)]
        expected_vanilla = {
            "apigen_over_calling": float(summary["vanilla"]["apigen_overcall"]),
            "apigen_call_recall": float(summary["vanilla"]["apigen_call_recall"]),
        }
        for key, expected in expected_vanilla.items():
            if abs(float(controls_vanilla[seed][key]) - expected) > 1e-12:
                raise ValueError(f"vanilla mismatch for seed={seed}, metric={key}")
        first_position_rows.append(
            {
                "seed": seed,
                "apigen_over_calling": float(summary["support"]["apigen_overcall"]),
                "apigen_call_recall": float(summary["support"]["apigen_call_recall"]),
            }
        )

    method_rows = {
        "Vanilla": [row for row in controls if row["method"] == "vanilla"],
        "First-position": first_position_rows,
        "Placebo": [row for row in controls if row["method"] == "placebo"],
        "All-position": [row for row in controls if row["method"] == "all_position"],
    }
    output: list[dict[str, object]] = []
    for method, rows in method_rows.items():
        over = [100.0 * float(row["apigen_over_calling"]) for row in rows]
        recall = [100.0 * float(row["apigen_call_recall"]) for row in rows]
        over_mean, over_std = sample_summary(over)
        recall_mean, recall_std = sample_summary(recall)
        output.append(
            {
                "method": method,
                "over_calling_mean_pct": over_mean,
                "over_calling_std_pct": over_std,
                "call_recall_mean_pct": recall_mean,
                "call_recall_std_pct": recall_std,
                "over_calling_seed_values_pct": over,
                "call_recall_seed_values_pct": recall,
            }
        )
    return output


def write_plot_data(
    path: Path,
    panel_a: list[dict[str, object]],
    panel_b: list[dict[str, object]],
    panel_c: list[dict[str, object]],
) -> None:
    rows: list[dict[str, object]] = []
    for row in panel_a:
        rows.append({"panel": "support_audit", **row})
    for row in panel_b:
        rows.append({"panel": "temporal_scope", **row})
    for row in panel_c:
        rows.append({"panel": "operating_point", **row})
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(
    panel_a: list[dict[str, object]],
    panel_b: list[dict[str, object]],
    panel_c: list[dict[str, object]],
    output_dir: Path,
) -> tuple[Path, Path]:
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(6.5, 2.35),
        gridspec_kw={"width_ratios": (1.0, 1.05, 1.15)},
    )

    # (a) Probability mass versus decision-token coverage.
    ax = axes[0]
    xs = list(range(len(panel_a)))
    coverage = [float(row["coverage_pct"]) for row in panel_a]
    bars = ax.bar(
        xs,
        coverage,
        width=0.64,
        color=[COLORS["blue"]] * 4 + [COLORS["green"]],
        alpha=0.9,
        label="Entry-token coverage",
        zorder=2,
    )
    mass_x = xs[:4]
    mass_y = [float(row["teacher_mass_pct"]) for row in panel_a[:4]]
    ax.plot(
        mass_x,
        mass_y,
        color=COLORS["orange"],
        marker="D",
        markersize=3.5,
        linewidth=1.2,
        label="Teacher mass retained",
        zorder=3,
    )
    for idx, (bar, value) in enumerate(zip(bars, coverage)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value - 5.0 if idx == 4 else value + 3.0,
            f"{value:.0f}%" if idx == 4 else f"{value:.1f}",
            ha="center",
            va="top" if idx == 4 else "bottom",
            fontsize=6.8,
            color="white" if idx == 4 else "black",
            rotation=90 if idx == 4 else 0,
        )
    ax.set_xticks(xs, ("32", "64", "128", "256", "32+\nentry"))
    ax.set_xlabel("Teacher support", labelpad=7)
    ax.set_ylabel("Coverage / mass (%)")
    ax.set_ylim(0, 112)
    ax.set_yticks((0, 25, 50, 75, 100))
    ax.grid(axis="y", color="#D0D0D0", linewidth=0.5, alpha=0.55)
    ax.set_axisbelow(True)
    ax.set_title("(a) Mass vs. decision support", pad=5, fontsize=8.2)
    ax.text(
        0.05,
        102.5,
        "≈99.99% teacher mass",
        color=COLORS["orange"],
        fontsize=6.8,
        ha="left",
        va="bottom",
    )

    # (b) First-position restoration relocates rather than removes calls.
    ax = axes[1]
    methods = ("Vanilla", "First-position", "All-position")
    xbase = list(range(len(methods)))
    styles = {
        "E1 entry error": (COLORS["blue"], "o", -0.07),
        "Full-generation over-calling": (COLORS["orange"], "s", 0.07),
    }
    for metric, (color, marker, offset) in styles.items():
        rows = {str(row["method"]): row for row in panel_b if row["metric"] == metric}
        means = [float(rows[method]["mean_pct"]) for method in methods]
        stds = [float(rows[method]["std_pct"]) for method in methods]
        xpos = [x + offset for x in xbase]
        ax.errorbar(
            xpos,
            means,
            yerr=stds,
            color=color,
            marker=marker,
            markersize=4.5,
            linewidth=1.4,
            capsize=2.0,
            label=metric,
            zorder=3,
        )
    ax.annotate(
        "calls move later",
        xy=(1.07, 13.48),
        xytext=(0.72, 16.2),
        fontsize=6.7,
        arrowprops={"arrowstyle": "->", "color": COLORS["gray"], "lw": 0.8},
    )
    ax.set_xticks(xbase, ("Vanilla", "First\npos.", "All\npos."))
    ax.set_ylabel("Error / over-calling (%)")
    ax.set_ylim(0, 19)
    ax.set_yticks((0, 5, 10, 15))
    ax.grid(axis="y", color="#D0D0D0", linewidth=0.5, alpha=0.55)
    ax.set_axisbelow(True)
    ax.set_title("(b) Calls migrate after entry repair", pad=5, fontsize=8.2)
    ax.text(1.08, 4.5, "E1 entry", color=COLORS["blue"], fontsize=6.8)
    ax.text(1.08, 12.45, "Full generation", color=COLORS["orange"], fontsize=6.8)

    # (c) Diagnostic support interventions retain different amounts of call capability.
    ax = axes[2]
    style = {
        "Vanilla": (COLORS["blue"], "o"),
        "First-position": (COLORS["purple"], "^"),
        "Placebo": (COLORS["gray"], "D"),
        "All-position": (COLORS["vermillion"], "v"),
    }
    for row in panel_c:
        method = str(row["method"])
        color, marker = style[method]
        x = float(row["over_calling_mean_pct"])
        y = float(row["call_recall_mean_pct"])
        ax.errorbar(
            x,
            y,
            xerr=float(row["over_calling_std_pct"]),
            yerr=float(row["call_recall_std_pct"]),
            fmt=marker,
            color=color,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.6,
            markersize=6.0,
            linewidth=1.0,
            capsize=2.0,
            label=method,
            zorder=3,
        )
    ax.annotate(
        "better",
        xy=(0.08, 0.93),
        xytext=(0.23, 0.80),
        xycoords="axes fraction",
        textcoords="axes fraction",
        fontsize=6.8,
        color=COLORS["gray"],
        arrowprops={"arrowstyle": "->", "color": COLORS["gray"], "lw": 0.8},
    )
    ax.set_xlabel("APIGen over-calling (%)")
    ax.set_ylabel("APIGen call recall (%)")
    ax.set_xlim(1.5, 17.5)
    ax.set_ylim(75.0, 95.0)
    ax.set_xticks((4, 8, 12, 16))
    ax.set_yticks((75, 80, 85, 90, 95))
    ax.grid(color="#D0D0D0", linewidth=0.5, alpha=0.55)
    ax.set_axisbelow(True)
    ax.legend(
        loc="lower right",
        frameon=False,
        fontsize=6.6,
        handletextpad=0.4,
        labelspacing=0.3,
        borderaxespad=0.3,
    )
    ax.set_title("(c) Diagnostic support interventions", pad=5, fontsize=8.2)

    fig.tight_layout(w_pad=2.5)
    pdf_path = output_dir / "decision_support_evidence_chain.pdf"
    png_path = output_dir / "decision_support_evidence_chain.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    return pdf_path, png_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--support-audit", type=Path, default=DEFAULT_SUPPORT_AUDIT)
    parser.add_argument("--first-position", type=Path, default=DEFAULT_FIRST_POSITION)
    parser.add_argument(
        "--first-position-summary", type=Path, default=DEFAULT_FIRST_POSITION_SUMMARY
    )
    parser.add_argument("--support-controls", type=Path, default=DEFAULT_SUPPORT_CONTROLS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    panel_a = load_panel_a(args.support_audit)
    panel_b = load_panel_b(args.first_position, args.support_controls)
    panel_c = load_panel_c(args.first_position_summary, args.support_controls)
    csv_path = args.output_dir / "decision_support_evidence_chain_plot_data.csv"
    write_plot_data(csv_path, panel_a, panel_b, panel_c)
    pdf_path, png_path = plot(panel_a, panel_b, panel_c, args.output_dir)
    print(f"[DONE] wrote {csv_path}")
    print(f"[DONE] wrote {pdf_path}")
    print(f"[DONE] wrote {png_path}")


if __name__ == "__main__":
    main()
