"""Summarize multi-seed process diagnostics for the MOPD paper.

The main evaluation already reports multi-seed final behavior. This script
adds the matching process-level evidence from training logs and diagnostic
samples, so mechanism claims do not depend on a single representative run.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable


PROJECT_DIR = Path(__file__).resolve().parents[2]
CKPT_DIR = PROJECT_DIR / "phase2-experiment" / "ckpt"
RESULTS_DIR = PROJECT_DIR / "phase2-experiment" / "results"
OUT_DIR = RESULTS_DIR / "analysis_outputs" / "multiseed_mechanism"
EVAL_PER_SEED = RESULTS_DIR / "multiseed_eval" / "single_turn" / "multiseed_per_seed_metrics.csv"

METHODS = {
    "vanilla": {
        "label": "Vanilla GKD",
        "dir": "gkd-vanilla",
    },
    "hard_clip": {
        "label": "Hard Clip",
        "dir": "gkd-hard-clip",
    },
    "global_reweight": {
        "label": "Global Reweight",
        "dir": "gkd-global-reweight",
    },
    "soft_clamp": {
        "label": "Soft Clamp",
        "dir": "gkd-soft-clamp",
    },
}

METHOD_ORDER = ["vanilla", "hard_clip", "global_reweight", "soft_clamp"]
SEED_ORDER = [42, 44, 60]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def safe_float(value: Any) -> float:
    if value is None or value == "":
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def safe_ratio(num: float, den: float) -> float:
    if den == 0 or math.isnan(den):
        return math.nan
    return num / den


def sum_field(rows: Iterable[dict[str, Any]], key: str) -> float:
    return sum(float(row.get(key, 0.0) or 0.0) for row in rows)


def mean_from_sum_count(rows: list[dict[str, Any]], prefix: str) -> float:
    return safe_ratio(sum_field(rows, f"{prefix}_sum"), sum_field(rows, f"{prefix}_count"))


def is_train_row(row: dict[str, Any]) -> bool:
    return row.get("raw_token_count_toolcall") is not None and row.get("raw_token_count_response") is not None


def per_token_ratio(rows: list[dict[str, Any]], value_prefix: str, count_prefix: str) -> float:
    tool = safe_ratio(sum_field(rows, f"{value_prefix}_toolcall_sum"), sum_field(rows, f"{count_prefix}_toolcall"))
    response = safe_ratio(
        sum_field(rows, f"{value_prefix}_response_sum"), sum_field(rows, f"{count_prefix}_response")
    )
    return safe_ratio(tool, response)


def top_mass_share(values: list[float], frac: float) -> float:
    vals = sorted((max(0.0, float(v)) for v in values), reverse=True)
    total = sum(vals)
    if total <= 0.0 or not vals:
        return math.nan
    k = max(1, int(math.ceil(len(vals) * frac)))
    return sum(vals[:k]) / total


def mean(values: list[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    if not vals:
        return math.nan
    return sum(vals) / len(vals)


def std(values: list[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    if len(vals) <= 1:
        return 0.0 if vals else math.nan
    mu = mean(vals)
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1))


def fmt(value: float, digits: int = 3, pct: bool = False) -> str:
    if value is None or math.isnan(value):
        return "-"
    if pct:
        return f"{value * 100:.1f}"
    return f"{value:.{digits}f}"


def fmt_pm(mu: float, sd: float, pct: bool = False) -> str:
    return f"{fmt(mu, pct=pct)}$\\pm${fmt(sd, pct=pct)}"


def load_eval_rows() -> dict[tuple[str, int], dict[str, float]]:
    out: dict[tuple[str, int], dict[str, float]] = {}
    with EVAL_PER_SEED.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            run = row["Run"].replace("seed", "")
            seed = int(run)
            method_label = row["Method"]
            method_key = next(key for key, meta in METHODS.items() if meta["label"] == method_label)
            out[(method_key, seed)] = {
                "apigen_acc": safe_float(row["APIGen Acc"]),
                "apigen_over_call": safe_float(row["APIGen Over-call"]),
                "apigen_call_recall": safe_float(row["APIGen Call Recall"]),
                "apigen_respond_recall": safe_float(row["APIGen Respond Recall"]),
            }
    return out


def discover_runs() -> dict[str, dict[int, Path]]:
    discovered: dict[str, dict[int, Path]] = {method: {} for method in METHODS}
    for method, meta in METHODS.items():
        root = CKPT_DIR / meta["dir"]
        for run_dir in sorted(root.glob("v*")):
            if "废弃" in run_dir.name:
                continue
            args_path = run_dir / "args.json"
            log_path = run_dir / "logging.jsonl"
            diag_path = run_dir / "diagnostics.jsonl"
            if not args_path.exists() or not log_path.exists() or not diag_path.exists():
                continue
            seed = int(load_json(args_path).get("seed"))
            if seed in discovered[method]:
                raise ValueError(f"Duplicate active run for {method} seed {seed}: {discovered[method][seed]} and {run_dir}")
            discovered[method][seed] = run_dir
    missing = {
        method: sorted(set(SEED_ORDER) - set(seed_map))
        for method, seed_map in discovered.items()
        if set(seed_map) != set(SEED_ORDER)
    }
    if missing:
        raise FileNotFoundError(f"Missing active runs: {missing}")
    return discovered


def diagnostic_summary(diag_path: Path) -> dict[str, float]:
    top1: list[float] = []
    top5: list[float] = []
    top10: list[float] = []
    shrinkage: list[float] = []
    clamp_ratio: list[float] = []
    tagged: dict[str, list[dict[str, Any]]] = {"tool_call": [], "response": []}
    n = 0
    with diag_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            jsd = row.get("per_token_jsd") or []
            if not jsd:
                continue
            n += 1
            tag = row.get("teacher_tag")
            if tag in tagged:
                tagged[tag].append(row)
            top1.append(top_mass_share(jsd, 0.01))
            top5.append(top_mass_share(jsd, 0.05))
            top10.append(top_mass_share(jsd, 0.10))
            shrinkage.append(safe_float(row.get("grad_shrinkage_ratio", 1.0)))
            clamp_ratio.append(safe_float(row.get("clamp_ratio", 0.0)))
    result = {
        "diagnostic_samples": float(n),
        "top1pct_jsd_share": mean(top1),
        "top5pct_jsd_share": mean(top5),
        "top10pct_jsd_share": mean(top10),
        "diagnostic_grad_shrinkage_ratio": mean(shrinkage),
        "diagnostic_clamp_ratio": mean(clamp_ratio),
    }
    totals = {}
    for tag, rows in tagged.items():
        token_count = sum(len(row.get("per_token_jsd") or []) for row in rows)
        totals[tag] = {
            "sample_count": len(rows),
            "token_count": token_count,
            "raw_jsd_sum": sum(safe_float(row.get("raw_jsd_sum")) for row in rows),
            "adjusted_jsd_sum": sum(safe_float(row.get("jsd_sum")) for row in rows),
            "raw_sq_sum": sum(safe_float(row.get("raw_grad_proxy"))**2 for row in rows),
            "adjusted_sq_sum": sum(safe_float(row.get("grad_proxy"))**2 for row in rows),
            "clamp_count": sum(int(row.get("clamp_count", 0) or 0) for row in rows),
            "decision_prob": mean([
                safe_float(row.get("decision_first_token", {}).get("toolcall_prob")) for row in rows
            ]),
            "decision_top1": mean([
                safe_float(row.get("decision_first_token", {}).get("toolcall_top1")) for row in rows
            ]),
        }

    tool = totals["tool_call"]
    response = totals["response"]
    result.update(
        {
            "sampled_sample_ratio_toolcall_to_response": safe_ratio(tool["sample_count"], response["sample_count"]),
            "sampled_token_ratio_toolcall_to_response": safe_ratio(tool["token_count"], response["token_count"]),
            "raw_per_token_jsd_ratio_toolcall_response": safe_ratio(
                safe_ratio(tool["raw_jsd_sum"], tool["token_count"]),
                safe_ratio(response["raw_jsd_sum"], response["token_count"]),
            ),
            "raw_per_token_squared_divergence_ratio_toolcall_response": safe_ratio(
                safe_ratio(tool["raw_sq_sum"], tool["token_count"]),
                safe_ratio(response["raw_sq_sum"], response["token_count"]),
            ),
            "adjusted_per_token_jsd_ratio_toolcall_response": safe_ratio(
                safe_ratio(tool["adjusted_jsd_sum"], tool["token_count"]),
                safe_ratio(response["adjusted_jsd_sum"], response["token_count"]),
            ),
            "decision_toolcall_prob_response": response["decision_prob"],
            "decision_toolcall_top1_rate_response": response["decision_top1"],
            "clamp_ratio_toolcall": safe_ratio(tool["clamp_count"], tool["token_count"]),
            "clamp_ratio_response": safe_ratio(response["clamp_count"], response["token_count"]),
        }
    )
    return result


def summarize_run(method: str, seed: int, run_dir: Path, eval_rows: dict[tuple[str, int], dict[str, float]]) -> dict[str, Any]:
    all_log_rows = read_jsonl(run_dir / "logging.jsonl")
    train_rows = [row for row in all_log_rows if is_train_row(row)]

    row: dict[str, Any] = {
        "method": method,
        "method_label": METHODS[method]["label"],
        "seed": seed,
        "run_dir": str(run_dir.relative_to(PROJECT_DIR / "phase2-experiment")),
        "train_steps": len(train_rows),
    }
    row.update(eval_rows[(method, seed)])
    row.update(diagnostic_summary(run_dir / "diagnostics.jsonl"))
    return row


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metric_keys = [
        key
        for key in rows[0]
        if key not in {"method", "method_label", "seed", "run_dir"}
        and isinstance(rows[0].get(key), (int, float))
    ]
    out: list[dict[str, Any]] = []
    for method in METHOD_ORDER:
        sub = [row for row in rows if row["method"] == method]
        agg: dict[str, Any] = {"method": method, "method_label": METHODS[method]["label"], "n": len(sub)}
        for key in metric_keys:
            vals = [safe_float(row.get(key)) for row in sub]
            agg[f"{key}_mean"] = mean(vals)
            agg[f"{key}_std"] = std(vals)
        out.append(agg)
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def write_markdown(path: Path, agg_rows: list[dict[str, Any]], per_seed_rows: list[dict[str, Any]]) -> None:
    lines: list[str] = [
        "# Multi-seed Mechanism Diagnostics",
        "",
        "This report aggregates custom training diagnostics across seeds 42, 44, and 60.",
        "It complements the multi-seed final evaluation tables by checking whether the process-level mechanism signals are stable across runs.",
        "",
        "## Mean / Std Summary",
        "",
    ]
    table_rows = []
    for row in agg_rows:
        table_rows.append(
            [
                row["method_label"],
                fmt_pm(row["apigen_over_call_mean"], row["apigen_over_call_std"], pct=True),
                fmt_pm(row["decision_toolcall_prob_response_mean"], row["decision_toolcall_prob_response_std"]),
                fmt_pm(row["decision_toolcall_top1_rate_response_mean"], row["decision_toolcall_top1_rate_response_std"], pct=True),
                fmt_pm(row["raw_per_token_jsd_ratio_toolcall_response_mean"], row["raw_per_token_jsd_ratio_toolcall_response_std"]),
                fmt_pm(row["top1pct_jsd_share_mean"], row["top1pct_jsd_share_std"], pct=True),
                fmt_pm(row["top5pct_jsd_share_mean"], row["top5pct_jsd_share_std"], pct=True),
                fmt_pm(row["diagnostic_clamp_ratio_mean"], row["diagnostic_clamp_ratio_std"], pct=True),
            ]
        )
    lines.extend(
        markdown_table(
            [
                "Method",
                "APIGen over-call (%)",
                "P(tool) on response",
                "Tool top-1 on response (%)",
                "Raw JSD tool/response",
                "Top-1% JSD share (%)",
                "Top-5% JSD share (%)",
                "Diag. clamp ratio (%)",
            ],
            table_rows,
        )
    )
    lines.extend(
        [
            "",
            "## Paired observations",
            "",
            "- Soft Clamp lowers APIGen over-calling relative to Vanilla GKD in all three paired seeds.",
            "- The sampled response-side decision metrics are directionally lower for calibrated methods on average, but they are noisy and do not rank Global Reweight and Soft Clamp consistently.",
            "- The sampled raw per-token JSD tool/response ratio stays near one and has no stable direction across methods or seeds.",
            "- Diagnostic token-level JSD remains sparse across seeds. Soft Clamp reduces the top-1% and top-5% JSD concentration relative to Vanilla GKD in all three paired seeds.",
            "",
            "## Per-seed rows",
            "",
        ]
    )
    seed_table = []
    for row in sorted(per_seed_rows, key=lambda r: (METHOD_ORDER.index(r["method"]), r["seed"])):
        seed_table.append(
            [
                row["method_label"],
                str(row["seed"]),
                fmt(row["apigen_over_call"], pct=True),
                fmt(row["decision_toolcall_prob_response"]),
                fmt(row["decision_toolcall_top1_rate_response"], pct=True),
                fmt(row["raw_per_token_jsd_ratio_toolcall_response"]),
                fmt(row["top1pct_jsd_share"], pct=True),
                fmt(row["top5pct_jsd_share"], pct=True),
                fmt(row["diagnostic_clamp_ratio"], pct=True),
            ]
        )
    lines.extend(
        markdown_table(
            [
                "Method",
                "Seed",
                "Over-call (%)",
                "P(tool) resp.",
                "Top1 tool resp. (%)",
                "Raw JSD ratio",
                "Top1% share (%)",
                "Top5% share (%)",
                "Diag. clamp (%)",
            ],
            seed_table,
        )
    )
    path.write_text("\n".join(lines) + "\n")


def write_latex_table(path: Path, agg_rows: list[dict[str, Any]]) -> None:
    lines = [
        "% Generated by phase2-experiment/analysis_scripts/summarize_multiseed_mechanism.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Method & P(tool) resp. & Top1 resp. & Top1\\% JSD & Top5\\% JSD \\\\",
        "\\midrule",
    ]
    for row in agg_rows:
        lines.append(
            f"{row['method_label']} & "
            f"{fmt_pm(row['decision_toolcall_prob_response_mean'], row['decision_toolcall_prob_response_std'])} & "
            f"{fmt_pm(row['decision_toolcall_top1_rate_response_mean'], row['decision_toolcall_top1_rate_response_std'], pct=True)} & "
            f"{fmt_pm(row['top1pct_jsd_share_mean'], row['top1pct_jsd_share_std'], pct=True)} & "
            f"{fmt_pm(row['top5pct_jsd_share_mean'], row['top5pct_jsd_share_std'], pct=True)} \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Multi-seed process diagnostics. Values are mean$\\pm$std over seeds 42, 44, and 60.}",
            "\\label{tab:multiseed-mechanism}",
            "\\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_rows = load_eval_rows()
    runs = discover_runs()
    per_seed_rows = [
        summarize_run(method, seed, runs[method][seed], eval_rows)
        for method in METHOD_ORDER
        for seed in SEED_ORDER
    ]
    agg_rows = aggregate(per_seed_rows)
    write_csv(OUT_DIR / "multiseed_mechanism_per_seed.csv", per_seed_rows)
    write_csv(OUT_DIR / "multiseed_mechanism_summary.csv", agg_rows)
    write_markdown(OUT_DIR / "multiseed_mechanism_report.md", agg_rows, per_seed_rows)
    write_latex_table(OUT_DIR / "multiseed_mechanism_table.tex", agg_rows)
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
