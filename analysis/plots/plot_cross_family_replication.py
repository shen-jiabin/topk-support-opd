#!/usr/bin/env python3
"""Plot cross-family behavioral and decision-support replication."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "opd-clamp-matplotlib"))

import matplotlib.pyplot as plt


PROJECT = Path(__file__).resolve().parents[3]
RESULTS = PROJECT / "phase2-experiment" / "results"
LLAMA_RESULTS = PROJECT / "phase2-experiment" / "llama31" / "results"
OUTPUT = RESULTS / "analysis_outputs" / "cross_family_replication"

COLORS = {
    "Mixed SFT": "#777777",
    "Vanilla GKD": "#0173B2",
    "Soft Clamp": "#029E73",
    "Support union": "#DE8F05",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def qwen_points() -> list[dict]:
    base = read_json(RESULTS / "single_seed_eval/base_sft_model/eval_summary.json")["apigen_mt"]
    with (RESULTS / "multiseed_eval/single_turn/multiseed_summary.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        multiseed = {row["method"]: row for row in csv.DictReader(handle)}
    with (RESULTS / "topk_union/aggregate.csv").open(encoding="utf-8", newline="") as handle:
        union = {row["metric"]: row for row in csv.DictReader(handle)}

    return [
        {
            "method": "Mixed SFT",
            "over": 100 * base["over_calling_rate"],
            "call": 100 * base["should_call"]["recall"],
            "over_std": 0.0,
            "call_std": 0.0,
        },
        {
            "method": "Vanilla GKD",
            "over": 100 * float(multiseed["Vanilla GKD"]["APIGen Over-call_mean"]),
            "call": 100 * float(multiseed["Vanilla GKD"]["APIGen Call Recall_mean"]),
            "over_std": 100 * float(multiseed["Vanilla GKD"]["APIGen Over-call_std"]),
            "call_std": 100 * float(multiseed["Vanilla GKD"]["APIGen Call Recall_std"]),
        },
        {
            "method": "Soft Clamp",
            "over": 100 * float(multiseed["Soft Clamp"]["APIGen Over-call_mean"]),
            "call": 100 * float(multiseed["Soft Clamp"]["APIGen Call Recall_mean"]),
            "over_std": 100 * float(multiseed["Soft Clamp"]["APIGen Over-call_std"]),
            "call_std": 100 * float(multiseed["Soft Clamp"]["APIGen Call Recall_std"]),
        },
        {
            "method": "Support union",
            "over": 100 * float(union["apigen_over_calling"]["union_mean"]),
            "call": 100 * float(union["apigen_call_recall"]["union_mean"]),
            "over_std": 100 * float(union["apigen_over_calling"]["union_std"]),
            "call_std": 100 * float(union["apigen_call_recall"]["union_std"]),
        },
    ]


def llama_points() -> list[dict]:
    sft = read_json(LLAMA_RESULTS / "sft_checkpoint210_eval/summary.json")
    mixed = next(row for row in sft["models"] if row["model"] == "llama31_mixed_sft")
    vanilla = read_json(LLAMA_RESULTS / "gkd_vanilla_checkpoint306_eval/summary.json")["aggregate"]
    interventions = read_json(
        LLAMA_RESULTS / "gkd_soft_clamp_topk_union_checkpoint306_eval/summary.json"
    )["aggregate"]

    def aggregate_point(method: str, aggregate: dict) -> dict:
        return {
            "method": method,
            "over": 100 * aggregate["apigen_over_calling_rate"]["mean"],
            "call": 100 * aggregate["apigen_call_recall"]["mean"],
            "over_std": 100 * aggregate["apigen_over_calling_rate"]["sample_std"],
            "call_std": 100 * aggregate["apigen_call_recall"]["sample_std"],
        }

    return [
        {
            "method": "Mixed SFT",
            "over": 100 * mixed["apigen_over_calling_rate"],
            "call": 100 * mixed["apigen_call_recall"],
            "over_std": 0.0,
            "call_std": 0.0,
        },
        aggregate_point("Vanilla GKD", vanilla),
        aggregate_point("Soft Clamp", interventions["soft_clamp"]),
        aggregate_point("Support union", interventions["topk_union"]),
    ]


def support_points() -> list[dict]:
    qwen = read_json(
        RESULTS / "analysis_outputs/mode_mismatch_replay/topk_support_sensitivity/summary.json"
    )["pooled"]
    llama = read_json(LLAMA_RESULTS / "support_audit/summary.json")["teacher_unique_prompts"]
    rows = []
    for family, summary in (("Qwen3.5-9B", qwen), ("Llama-3.1-8B", llama)):
        for k in (32, 64, 128, 256):
            rows.append(
                {
                    "family": family,
                    "k": k,
                    "coverage": 100 * summary["coverage" if family.startswith("Qwen") else "teacher_coverage"][f"k{k}"],
                    "mass": 100 * summary["teacher_mass"][f"k{k}"],
                }
            )
    return rows


def write_plot_data(behavior: list[dict], support: list[dict]) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "behavior_points.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["family", "method", "over", "over_std", "call", "call_std"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(behavior)
    with (OUTPUT / "support_points.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["family", "k", "coverage", "mass"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(support)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8.0,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.8,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 7.0,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_behavior(ax, points: list[dict], title: str, xlim, ylim, annotations: dict[str, tuple[float, float]]):
    by_method = {row["method"]: row for row in points}
    for target in ("Vanilla GKD", "Soft Clamp", "Support union"):
        start = by_method["Mixed SFT"] if target == "Vanilla GKD" else by_method["Vanilla GKD"]
        end = by_method[target]
        ax.plot(
            [start["over"], end["over"]],
            [start["call"], end["call"]],
            color="#BBBBBB",
            lw=0.8,
            zorder=1,
        )
    for row in points:
        ax.errorbar(
            row["over"],
            row["call"],
            xerr=row["over_std"] or None,
            yerr=row["call_std"] or None,
            fmt="o",
            ms=4.6,
            color=COLORS[row["method"]],
            ecolor=COLORS[row["method"]],
            elinewidth=0.8,
            capsize=1.8,
            markeredgecolor="white",
            markeredgewidth=0.45,
            zorder=3,
        )
        dx, dy = annotations[row["method"]]
        ax.annotate(
            row["method"].replace(" GKD", ""),
            (row["over"], row["call"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.7,
            color=COLORS[row["method"]],
        )
    ax.set_title(title, pad=3)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Over-calling (\%)")
    ax.set_ylabel("Call recall (\%)")
    ax.tick_params(length=2.5, width=0.6)
    ax.text(0.04, 0.94, "$\\nwarrow$ better", transform=ax.transAxes, fontsize=6.8, va="top")


def main() -> None:
    qwen = qwen_points()
    llama = llama_points()
    support = support_points()
    behavior = [{"family": "Qwen3.5-9B", **row} for row in qwen] + [
        {"family": "Llama-3.1-8B", **row} for row in llama
    ]
    write_plot_data(behavior, support)

    configure_style()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(6.5, 2.35),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.08], "wspace": 0.38},
    )
    plot_behavior(
        axes[0],
        qwen,
        "(a) Qwen3.5-9B",
        (3.5, 16.2),
        (73.0, 94.0),
        {
            "Mixed SFT": (3, -9),
            "Vanilla GKD": (-38, 4),
            "Soft Clamp": (3, -10),
            "Support union": (-8, 6),
        },
    )
    plot_behavior(
        axes[1],
        llama,
        "(b) Llama-3.1-8B",
        (8.0, 31.0),
        (89.0, 98.5),
        {
            "Mixed SFT": (4, 4),
            "Vanilla GKD": (-35, 4),
            "Soft Clamp": (-29, -13),
            "Support union": (4, -15),
        },
    )

    support_ax = axes[2]
    family_style = {
        "Qwen3.5-9B": ("#0173B2", "o"),
        "Llama-3.1-8B": ("#CC78BC", "s"),
    }
    for family, (color, marker) in family_style.items():
        rows = [row for row in support if row["family"] == family]
        support_ax.plot(
            range(len(rows)),
            [row["coverage"] for row in rows],
            color=color,
            marker=marker,
            ms=4.2,
            lw=1.25,
            label=family.replace("-8B", ""),
        )
    support_ax.set_title("(c) Response-teacher support", pad=3)
    support_ax.set_xticks(range(4), ["32", "64", "128", "256"])
    support_ax.set_xlabel("Teacher $K$")
    support_ax.set_ylabel("Entry coverage (\%)")
    support_ax.set_ylim(-2.5, 58.5)
    support_ax.tick_params(length=2.5, width=0.6)
    support_ax.legend(loc="upper left", frameon=False, handlelength=1.5, borderaxespad=0.2)
    support_ax.text(
        0.04,
        0.67,
        "Mass@32:\nQwen 99.990\%\nLlama 99.977\%",
        transform=support_ax.transAxes,
        fontsize=6.8,
        linespacing=1.15,
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(
            OUTPUT / f"cross_family_replication.{suffix}",
            format=suffix,
            bbox_inches="tight",
            pad_inches=0.03,
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
