"""Generate cleaner seaborn-based figures for GKD dynamics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PALETTE = {
    "base_sft": "#7F7F7F",
    "vanilla": "#4C78A8",
    "hard_clip": "#F58518",
    "global_reweight": "#54A24B",
    "soft_clamp": "#E45756",
}

METHOD_LABELS = {
    "base_sft": "SFT",
    "vanilla": "Vanilla",
    "hard_clip": "Hard Clip",
    "global_reweight": "Global Reweight",
    "soft_clamp": "Soft Clamp",
}

MAIN_ORDER = ["base_sft", "vanilla", "hard_clip", "global_reweight", "soft_clamp"]
GKD_ORDER = ["vanilla", "hard_clip", "global_reweight", "soft_clamp"]

DEFAULT_GKD_LOGS = {
    "vanilla": "gkd-vanilla/RUN_DIR/logging.jsonl",
    "hard_clip": "gkd-hard-clip/RUN_DIR/logging.jsonl",
    "global_reweight": "gkd-global-reweight/RUN_DIR/logging.jsonl",
    "soft_clamp": "gkd-soft-clamp/RUN_DIR/logging.jsonl",
}

DEFAULT_GKD_RUNS = {
    "vanilla": "gkd-vanilla/RUN_DIR",
    "hard_clip": "gkd-hard-clip/RUN_DIR",
    "global_reweight": "gkd-global-reweight/RUN_DIR",
    "soft_clamp": "gkd-soft-clamp/RUN_DIR",
}


def setup_style() -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def load_packed_safe_tag_audit(path: Path) -> pd.DataFrame:
    audit = load_json(path)
    rows = []
    for method, item in audit["methods"].items():
        row = {"method": method}
        for metric, values in item["estimates"].items():
            if isinstance(values, (int, float)):
                row[metric] = values
                continue
            if not isinstance(values, dict) or "estimate" not in values:
                continue
            row[metric] = values["estimate"]
            row[f"{metric}_ci95_low"] = values["ci95_low"]
            row[f"{metric}_ci95_high"] = values["ci95_high"]
        rows.append(row)
    return pd.DataFrame(rows)


def load_final_metrics(results_dir: Path) -> pd.DataFrame:
    mapping = {
        "base_sft": "base_sft_model",
        "vanilla": "gkd_vanilla",
        "hard_clip": "gkd_hard_clip",
        "global_reweight": "gkd_global_reweight",
        "soft_clamp": "gkd_soft_clamp",
    }
    rows = []
    for method, dirname in mapping.items():
        summary = load_json(results_dir / dirname / "eval_summary.json")
        apigen = summary["apigen_mt"]
        bfcl = summary["bfcl"]
        when2call = summary["when2call_mcq"]
        rows.append(
            {
                "method": method,
                "label": METHOD_LABELS[method],
                "Decision accuracy": apigen["decision_accuracy"],
                "Over-calling": apigen["over_calling_rate"],
                "Call recall": apigen["should_call"]["recall"],
                "Respond recall": apigen["should_respond"]["recall"],
                "When2Call accuracy": when2call["accuracy"],
                "BFCL overall": bfcl["overall"]["accuracy"],
                "BFCL irrelevance refusal": bfcl["irrelevance_overall"]["refusal_accuracy"],
            }
        )
    df = pd.DataFrame(rows)
    df["method"] = pd.Categorical(df["method"], MAIN_ORDER, ordered=True)
    return df.sort_values("method").reset_index(drop=True)


def parse_iteration_step(value: object) -> int | None:
    if value is None:
        return None
    text = str(value)
    if "/" in text:
        text = text.split("/", 1)[0]
    try:
        return int(text)
    except ValueError:
        return None


def load_step_decision_pressure(
    ckpt_dir: Path,
    window: int = 5,
    run_paths: dict[str, str] | None = None,
) -> pd.DataFrame:
    rows = []
    for method, rel_path in (run_paths or DEFAULT_GKD_RUNS).items():
        diag_path = ckpt_dir / rel_path / "diagnostics.jsonl"
        if not diag_path.exists():
            continue
        with diag_path.open() as f:
            for line in f:
                record = json.loads(line)
                if record.get("teacher_tag") != "response":
                    continue
                decision = record.get("decision_first_token") or {}
                if decision.get("toolcall_prob") is None or decision.get("toolcall_top1") is None:
                    continue
                rows.append(
                    {
                        "method": method,
                        "step": int(record["step"]),
                        "prob_sum": float(decision["toolcall_prob"]),
                        "prob_count": 1.0,
                        "top1_sum": float(decision["toolcall_top1"]),
                        "top1_count": 1.0,
                    }
                )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    out = []
    for method, sub in df.sort_values(["method", "step"]).groupby("method", sort=False):
        sub = sub.copy()
        for prefix in ("prob", "top1"):
            sum_key = f"{prefix}_sum"
            count_key = f"{prefix}_count"
            roll_sum = sub[sum_key].rolling(window=window, min_periods=max(3, window // 5)).sum()
            roll_count = sub[count_key].rolling(window=window, min_periods=max(3, window // 5)).sum()
            sub[f"{prefix}_rolling"] = roll_sum / roll_count.replace(0, np.nan)
            sub[f"{prefix}_cumulative"] = sub[sum_key].cumsum() / sub[count_key].cumsum().replace(0, np.nan)
        out.append(sub)
    return pd.concat(out, ignore_index=True)


def top_mass_share(values: list[float], frac: float) -> float:
    vals = sorted((max(0.0, float(v)) for v in values), reverse=True)
    total = sum(vals)
    if total <= 0 or not vals:
        return np.nan
    k = max(1, int(np.ceil(len(vals) * frac)))
    return sum(vals[:k]) / total


def load_diagnostic_concentration(ckpt_dir: Path, run_paths: dict[str, str] | None = None) -> pd.DataFrame:
    rows = []
    for method, rel_path in (run_paths or DEFAULT_GKD_RUNS).items():
        diag_path = ckpt_dir / rel_path / "diagnostics.jsonl"
        if not diag_path.exists():
            continue
        with diag_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                jsd = record.get("per_token_jsd") or []
                if not jsd:
                    continue
                rows.append(
                    {
                        "method": method,
                        "teacher_tag": record.get("teacher_tag", "unknown"),
                        "top1pct_jsd_share": top_mass_share(jsd, 0.01),
                        "top5pct_jsd_share": top_mass_share(jsd, 0.05),
                        "top10pct_jsd_share": top_mass_share(jsd, 0.10),
                        "grad_shrinkage_ratio": float(record.get("grad_shrinkage_ratio", 1.0) or 1.0),
                        "clamp_ratio": float(record.get("clamp_ratio", 0.0) or 0.0),
                    }
                )
    return pd.DataFrame(rows)


def save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png")
    plt.close(fig)


def fig1_apigen_dotplot(final_df: pd.DataFrame, out_dir: Path) -> None:
    metrics = ["Decision accuracy", "Over-calling", "Call recall", "Respond recall"]
    plot_df = final_df.melt(
        id_vars=["method", "label"],
        value_vars=metrics,
        var_name="metric",
        value_name="value",
    )
    metric_limits = {
        "Decision accuracy": (0.82, 0.91),
        "Over-calling": (0.03, 0.15),
        "Call recall": (0.72, 0.94),
        "Respond recall": (0.84, 0.97),
    }

    fig, axes = plt.subplots(1, 4, figsize=(6.875, 2.05), sharey=True)
    y_positions = {method: i for i, method in enumerate(MAIN_ORDER)}
    for ax, metric in zip(axes, metrics):
        sub = plot_df[plot_df["metric"] == metric]
        for _, row in sub.iterrows():
            y = y_positions[row["method"]]
            ax.scatter(row["value"], y, s=30, color=PALETTE[row["method"]], edgecolor="white", linewidth=0.5, zorder=3)
            ax.hlines(y, metric_limits[metric][0], row["value"], color=PALETTE[row["method"]], alpha=0.24, linewidth=1.8)
        ax.set_title(metric, pad=3)
        ax.set_xlim(metric_limits[metric])
        ax.set_xlabel("")
        ax.grid(axis="x", color="#D0D0D0", linewidth=0.5, alpha=0.45)
        ax.set_ylim(-0.6, len(MAIN_ORDER) - 0.4)
        ax.invert_yaxis()
    axes[0].set_yticks(range(len(MAIN_ORDER)))
    axes[0].set_yticklabels([METHOD_LABELS[m] for m in MAIN_ORDER])
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
    sns.despine(fig=fig, left=False, bottom=False)
    fig.tight_layout(w_pad=0.9)
    save(fig, out_dir, "apigen_behavior_tradeoff")


def fig2_decision_boundary(final_dyn: pd.DataFrame, out_dir: Path) -> None:
    df = final_dyn.set_index("method").loc[GKD_ORDER].reset_index()
    x = df["decision_toolcall_prob_response"].to_numpy()
    y = df["apigen_over_calling_rate"].to_numpy()

    fig, ax = plt.subplots(figsize=(3.4, 2.45))
    label_offsets = {
        "vanilla": (7, 0),
        "hard_clip": (7, 0),
        "global_reweight": (7, 0),
        "soft_clamp": (7, -1),
    }
    for _, row in df.iterrows():
        ax.scatter(
            row["decision_toolcall_prob_response"],
            row["apigen_over_calling_rate"],
            s=70,
            color=PALETTE[row["method"]],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.annotate(
            METHOD_LABELS[row["method"]],
            xy=(row["decision_toolcall_prob_response"], row["apigen_over_calling_rate"]),
            xytext=label_offsets[row["method"]],
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=7,
        )
    ax.set_xlabel("P(tool) on response samples")
    ax.set_ylabel("APIGen over-calling")
    x_pad = max((float(x.max()) - float(x.min())) * 0.12, 0.008)
    ax.set_xlim(float(x.min()) - x_pad, float(x.max()) + x_pad)
    ax.set_ylim(0.085, 0.142)
    ax.grid(color="#D0D0D0", linewidth=0.6, alpha=0.5)
    sns.despine(fig=fig)
    fig.tight_layout()
    save(fig, out_dir, "decision_boundary_scatter")


def fig3_sanity_lollipop(audit_df: pd.DataFrame, out_dir: Path) -> None:
    metrics = [
        ("sampled_token_ratio_toolcall_to_response", "Token exposure"),
        ("raw_per_token_jsd_ratio_toolcall_to_response", "Raw JSD"),
        ("raw_per_token_squared_divergence_ratio_toolcall_to_response", "Raw squared-div."),
    ]
    df = audit_df.set_index("method").loc[GKD_ORDER].reset_index()

    fig, ax = plt.subplots(figsize=(5.25, 2.55))
    x_positions = {label: i for i, (_, label) in enumerate(metrics)}
    offsets = np.linspace(-0.18, 0.18, len(GKD_ORDER))
    for offset, method in zip(offsets, GKD_ORDER):
        row = df[df["method"] == method].iloc[0]
        for metric_key, metric_label in metrics:
            point = float(row[metric_key])
            low = float(row[f"{metric_key}_ci95_low"])
            high = float(row[f"{metric_key}_ci95_high"])
            x = x_positions[metric_label] + offset
            ax.errorbar(
                x,
                point,
                yerr=np.array([[point - low], [high - point]]),
                fmt="o",
                markersize=5.0,
                color=PALETTE[method],
                markeredgecolor="white",
                markeredgewidth=0.5,
                elinewidth=1.0,
                capsize=2.0,
                zorder=3,
            )
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=0.9)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylabel("Tool / response ratio")
    ax.set_yscale("log")
    ax.set_ylim(0.55, 2.4)
    ax.set_yticks([0.6, 0.8, 1.0, 1.5, 2.0])
    ax.set_yticklabels(["0.6", "0.8", "1.0", "1.5", "2.0"])
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color=PALETTE[m], label=METHOD_LABELS[m], markersize=4.8)
        for m in GKD_ORDER
    ]
    ax.legend(handles=handles, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15), columnspacing=1.1)
    ax.grid(axis="y", color="#D0D0D0", linewidth=0.6, alpha=0.5)
    sns.despine(fig=fig)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out_dir, "exposure_jsd_sanity")


def fig4_intervention_panels(dyn_df: pd.DataFrame, out_dir: Path) -> None:
    df = dyn_df.set_index("method").loc[GKD_ORDER].reset_index()
    y = np.arange(len(GKD_ORDER))
    vanilla = df[df["method"] == "vanilla"].iloc[0]
    df = df.copy()
    df["over_calling_reduction"] = vanilla["apigen_over_calling_rate"] - df["apigen_over_calling_rate"]
    df["bfcl_refusal_gain"] = df["bfcl_irrelevance_refusal"] - vanilla["bfcl_irrelevance_refusal"]
    df["suppression_toolcall"] = 1.0 - df["retained_grad_proxy_toolcall"]
    df["suppression_response"] = 1.0 - df["retained_grad_proxy_response"]

    fig, axes = plt.subplots(1, 2, figsize=(6.875, 2.7), sharey=True, gridspec_kw={"width_ratios": [1.08, 1.0]})

    ax = axes[0]
    for idx, row in df.iterrows():
        color = PALETTE[row["method"]]
        values = [row["suppression_toolcall"], row["suppression_response"]]
        ax.plot(values, [idx, idx], color=color, alpha=0.28, linewidth=2.2, solid_capstyle="round", zorder=1)
        ax.scatter(values[0], idx, marker="o", s=42, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter(values[1], idx, marker="s", s=42, facecolor="white", edgecolor=color, linewidth=1.2, zorder=3)
    ax.set_title("Training signal proxy shrinkage", pad=4)
    ax.set_xlabel("Squared-divergence proxy shrinkage")
    ax.set_xlim(-0.03, 0.96)
    ax.set_yticks(y)
    ax.set_yticklabels([METHOD_LABELS[m] for m in GKD_ORDER])
    ax.invert_yaxis()
    ax.grid(axis="x", color="#D0D0D0", linewidth=0.55, alpha=0.5)
    ax.legend(
        handles=[
            plt.Line2D([0], [0], marker="o", color="#555555", linestyle="", label="Tool tokens", markersize=4.6),
            plt.Line2D([0], [0], marker="s", markerfacecolor="white", markeredgecolor="#555555", color="#555555", linestyle="", label="Resp. tokens", markersize=4.6),
        ],
        frameon=False,
        loc="upper right",
        handletextpad=0.4,
        borderaxespad=0.2,
    )

    ax = axes[1]
    ax.axvline(0, color="#333333", linewidth=0.8, linestyle="--")
    for idx, row in df.iterrows():
        color = PALETTE[row["method"]]
        values = [row["over_calling_reduction"], row["bfcl_refusal_gain"]]
        ax.plot(values, [idx, idx], color=color, alpha=0.28, linewidth=2.2, solid_capstyle="round", zorder=1)
        ax.scatter(values[0], idx, marker="o", s=42, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter(values[1], idx, marker="^", s=48, facecolor="white", edgecolor=color, linewidth=1.2, zorder=3)
    ax.set_title("Final behavior improved", pad=4)
    ax.set_xlabel("Change vs. Vanilla")
    ax.set_xlim(-0.005, 0.064)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.grid(axis="x", color="#D0D0D0", linewidth=0.55, alpha=0.5)
    ax.legend(
        handles=[
            plt.Line2D([0], [0], marker="o", color="#555555", linestyle="", label="Over-call red.", markersize=4.6),
            plt.Line2D([0], [0], marker="^", markerfacecolor="white", markeredgecolor="#555555", color="#555555", linestyle="", label="BFCL gain", markersize=4.6),
        ],
        frameon=False,
        loc="upper right",
        handletextpad=0.4,
        borderaxespad=0.2,
    )

    sns.despine(fig=fig)
    fig.tight_layout(w_pad=1.0)
    save(fig, out_dir, "intervention_strength_behavior")


def fig5_step_decision_pressure(step_df: pd.DataFrame, out_dir: Path) -> None:
    if step_df.empty:
        return

    panels = [
        ("prob_cumulative", "P(tool) on sampled response diagnostics"),
        ("top1_cumulative", "Tool top-1 rate on sampled response diagnostics"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(6.875, 2.4), sharex=True)
    for ax, (metric, title) in zip(axes, panels):
        max_y = 0.0
        for method in GKD_ORDER:
            sub = step_df[step_df["method"] == method].sort_values("step")
            if sub.empty or metric not in sub:
                continue
            ax.plot(
                sub["step"],
                sub[metric],
                color=PALETTE[method],
                linewidth=1.5,
                alpha=0.95,
                label=METHOD_LABELS[method],
            )
            max_y = max(max_y, float(sub[metric].max(skipna=True) or 0.0))
        ax.set_title(title, pad=3)
        ax.set_ylabel("Cumulative sampled mean")
        ax.set_ylim(0, min(0.8, max(0.12, max_y * 1.15)))
        ax.grid(color="#D0D0D0", linewidth=0.5, alpha=0.45)
        ax.set_xlabel("Training step")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02), columnspacing=1.1)
    sns.despine(fig=fig)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.9)
    save(fig, out_dir, "response_decision_pressure_steps")


def fig9_token_signal_concentration(diag_df: pd.DataFrame, out_dir: Path) -> None:
    if diag_df.empty:
        return

    summary = (
        diag_df.groupby("method", as_index=False)
        .agg(
            top1pct_jsd_share=("top1pct_jsd_share", "mean"),
            top5pct_jsd_share=("top5pct_jsd_share", "mean"),
            top10pct_jsd_share=("top10pct_jsd_share", "mean"),
            grad_shrinkage_ratio=("grad_shrinkage_ratio", "mean"),
            clamp_ratio=("clamp_ratio", "mean"),
        )
    )
    summary["method"] = pd.Categorical(summary["method"], GKD_ORDER, ordered=True)
    summary = summary.sort_values("method").reset_index(drop=True)
    plot_df = summary.melt(
        id_vars=["method"],
        value_vars=["top1pct_jsd_share", "top5pct_jsd_share", "top10pct_jsd_share"],
        var_name="metric",
        value_name="share",
    )
    metric_labels = {
        "top1pct_jsd_share": "Top 1%",
        "top5pct_jsd_share": "Top 5%",
        "top10pct_jsd_share": "Top 10%",
    }
    plot_df["metric"] = plot_df["metric"].map(metric_labels)

    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    x_positions = np.arange(3)
    offsets = np.linspace(-0.24, 0.24, len(GKD_ORDER))
    for offset, method in zip(offsets, GKD_ORDER):
        sub = plot_df[plot_df["method"] == method]
        values = [float(sub[sub["metric"] == label]["share"].iloc[0]) for label in metric_labels.values()]
        ax.bar(
            x_positions + offset,
            values,
            width=0.15,
            color=PALETTE[method],
            edgecolor="white",
            linewidth=0.5,
            label=METHOD_LABELS[method],
        )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(list(metric_labels.values()))
    ax.set_ylabel("Share of per-token JSD")
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", color="#D0D0D0", linewidth=0.55, alpha=0.5)
    ax.legend(ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02), columnspacing=1.0)
    sns.despine(fig=fig)
    fig.tight_layout()
    save(fig, out_dir, "token_signal_concentration")
    summary.to_csv(out_dir.parent / "token_signal_concentration.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot seaborn-based GKD dynamics figures.")
    parser.add_argument("--phase2_dir", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--results_dir", default=None)
    parser.add_argument("--dynamics_csv", default=None)
    parser.add_argument("--ckpt_dir", default=None)
    parser.add_argument(
        "--logs_config",
        type=Path,
        default=None,
        help="Optional JSON mapping method names to relative logging.jsonl paths under --ckpt_dir.",
    )
    parser.add_argument(
        "--runs_config",
        type=Path,
        default=None,
        help="Optional JSON mapping method names to relative run directories under --ckpt_dir.",
    )
    parser.add_argument("--rolling_window", type=int, default=5)
    parser.add_argument(
        "--tag_audit_json",
        type=Path,
        default=None,
        help="Packed-safe sampled tag diagnostic audit used only for Figure 3.",
    )
    parser.add_argument("--output_dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    phase2_dir = Path(args.phase2_dir)
    results_dir = Path(args.results_dir) if args.results_dir else phase2_dir / "results/single_seed_eval"
    dynamics_csv = (
        Path(args.dynamics_csv)
        if args.dynamics_csv
        else phase2_dir / "results" / "analysis_outputs" / "gkd_dynamics" / "gkd_dynamics_summary.csv"
    )
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else phase2_dir / "results" / "analysis_outputs" / "gkd_dynamics" / "figures"
    )
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else phase2_dir / "ckpt"
    run_paths = json.loads(args.runs_config.read_text(encoding="utf-8")) if args.runs_config else DEFAULT_GKD_RUNS
    tag_audit_json = (
        args.tag_audit_json
        if args.tag_audit_json
        else phase2_dir / "results" / "analysis_outputs" / "gkd_dynamics" / "packed_tag_metric_audit.json"
    )

    setup_style()
    final_df = load_final_metrics(results_dir)
    dyn_df = pd.read_csv(dynamics_csv)
    step_df = load_step_decision_pressure(ckpt_dir, window=args.rolling_window, run_paths=run_paths)
    diag_df = load_diagnostic_concentration(ckpt_dir, run_paths=run_paths)
    tag_audit_df = load_packed_safe_tag_audit(tag_audit_json)
    corrected_dyn_df = dyn_df.copy().set_index("method")
    corrected_tag_df = tag_audit_df.set_index("method")
    corrected_columns = {
        "decision_toolcall_prob_response": "decision_toolcall_prob_response",
        "decision_toolcall_top1_rate_response": "decision_toolcall_top1_rate_response",
        "retained_grad_proxy_toolcall": "retained_squared_divergence_toolcall",
        "retained_grad_proxy_response": "retained_squared_divergence_response",
    }
    for target, source in corrected_columns.items():
        corrected_dyn_df.loc[GKD_ORDER, target] = corrected_tag_df.loc[GKD_ORDER, source]
    corrected_dyn_df = corrected_dyn_df.reset_index()

    fig1_apigen_dotplot(final_df, output_dir)
    fig2_decision_boundary(corrected_dyn_df, output_dir)
    fig3_sanity_lollipop(tag_audit_df, output_dir)
    fig4_intervention_panels(corrected_dyn_df, output_dir)
    fig5_step_decision_pressure(step_df, output_dir)
    fig9_token_signal_concentration(diag_df, output_dir)
    if not step_df.empty:
        step_df.to_csv(output_dir.parent / "step_response_decision_pressure.csv", index=False)

    print(f"Wrote figures to: {output_dir}")
    for path in sorted(output_dir.glob("*.pdf")):
        print(path)


if __name__ == "__main__":
    main()
