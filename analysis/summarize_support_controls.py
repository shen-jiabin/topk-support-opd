#!/usr/bin/env python3
"""Validate and summarize support diagnostics, placebo, and penalty runs."""

from __future__ import annotations

import csv
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any


PHASE2 = Path(__file__).resolve().parents[1]
PROJECT = PHASE2.parent
RESULT = Path(os.environ.get("SUPPORT_CONTROLS_RESULT_ROOT", PHASE2 / "results/support_controls"))
ALL_POSITION = PHASE2 / "results/support_injection_all_position"
DATA = PROJECT / "data/sampled/test_infer"
SEEDS = (42, 44, 60)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_boundary_calibration import load_score_records, metric_summary  # noqa: E402


VANILLA_SINGLE = {
    42: PHASE2 / "results/single_seed_eval/gkd_vanilla/eval_summary.json",
    44: PHASE2 / "results/multiseed_eval/single_turn/gkd_vanilla_seed44/eval_summary.json",
    60: PHASE2 / "results/multiseed_eval/single_turn/gkd_vanilla_seed60/eval_summary.json",
}
VANILLA_BFCL = {
    42: PHASE2 / "results/bfcl_multiturn/gkd_vanilla/bfcl_multiturn_loop_summary.json",
    44: PHASE2 / "results/multiseed_eval/bfcl_multiturn/gkd_vanilla_seed44/bfcl_multiturn_loop_summary.json",
    60: PHASE2 / "results/multiseed_eval/bfcl_multiturn/gkd_vanilla_seed60/bfcl_multiturn_loop_summary.json",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def fmt_pct(mean: float, std: float) -> str:
    return f"{mean * 100:.2f}±{std * 100:.2f}%"


def fmt_pp(value: float) -> str:
    return f"{value * 100:+.2f} pp"


def verify_outputs() -> dict[str, Any]:
    if not (RESULT / "ALL_INFERENCE_DONE").is_file():
        raise RuntimeError("missing ALL_INFERENCE_DONE")
    if (RESULT / "INFERENCE_FAILED").exists():
        raise RuntimeError("INFERENCE_FAILED is present")
    expected_counts = {path.name: sum(1 for _ in path.open()) for path in DATA.glob("*.jsonl")}
    if len(expected_counts) != 10 or sum(expected_counts.values()) != 8535:
        raise RuntimeError(f"unexpected test data: {expected_counts}")

    verified: dict[str, Any] = {"source_counts": expected_counts, "runs": {}}
    for method, prefix in (("placebo", "gkd_replacebo"), ("penalty", "gkd_logit_penalty")):
        for seed in SEEDS:
            name = f"{prefix}_seed{seed}"
            single = RESULT / f"single_turn/{name}/checkpoint-319"
            total = 0
            for filename, expected in expected_counts.items():
                path = single / filename
                if not path.is_file():
                    raise RuntimeError(f"missing {path}")
                actual = sum(1 for _ in path.open())
                if actual != expected:
                    raise RuntimeError(f"count mismatch for {path}: {actual} != {expected}")
                total += actual
            errors = list(single.glob("*.errors.json"))
            if errors:
                raise RuntimeError(f"request errors for {name}: {errors}")
            bfcl = RESULT / f"bfcl_multiturn/{name}_full/bfcl_multiturn_rollouts.jsonl"
            e1 = RESULT / f"e1/scores/{name}.test.jsonl"
            bfcl_count = sum(1 for _ in bfcl.open())
            e1_count = sum(1 for _ in e1.open())
            meta = read_json(RESULT / f"e1/scores/{name}.test.meta.json")
            if bfcl_count != 800 or e1_count != 4000 or meta.get("count") != 4000:
                raise RuntimeError(f"incomplete BFCL/E1 output for {name}")
            verified["runs"][name] = {
                "single_turn_total": total,
                "bfcl_multiturn_tasks": bfcl_count,
                "e1_test_examples": e1_count,
            }
    return verified


def strict_group_summary() -> dict[str, dict[str, float]]:
    mappings = {
        "vanilla": (RESULT, "Vanilla GKD"),
        "placebo": (RESULT, "Probability-matched Placebo"),
        "penalty": (RESULT, "Tool Logit Penalty"),
        "all_position": (ALL_POSITION, "All-position Support"),
    }
    output = {}
    for method, (root, label) in mappings.items():
        rows = read_csv(root / "bfcl_multiturn_correctness/group_summary.csv")
        row = next((item for item in rows if item["group"] == label), None)
        if row is None or int(row["n_runs"]) != 3:
            raise RuntimeError(f"missing three-seed strict summary for {label}")
        output[method] = {
            "bfcl_official_execution_mean": float(row["official_execution_success_rate_mean"]),
            "bfcl_official_execution_std": float(row["official_execution_success_rate_std"]),
            "bfcl_joint_strict_mean": float(row["joint_strict_success_rate_mean"]),
            "bfcl_joint_strict_std": float(row["joint_strict_success_rate_std"]),
            "bfcl_required_turn_call_mean": float(row["required_turn_call_rate_mean"]),
            "bfcl_required_turn_call_std": float(row["required_turn_call_rate_std"]),
            "bfcl_empty_gt_no_call_mean": float(row["empty_gt_no_call_rate_mean"]),
            "bfcl_empty_gt_no_call_std": float(row["empty_gt_no_call_rate_std"]),
        }
    return output


def paths_for(method: str, seed: int) -> tuple[Path, Path, Path]:
    if method == "vanilla":
        return (
            VANILLA_SINGLE[seed],
            VANILLA_BFCL[seed],
            PHASE2 / f"results/e1_boundary/scores/gkd_vanilla_seed{seed}.test.jsonl",
        )
    if method == "placebo":
        name = f"gkd_replacebo_seed{seed}"
        root = RESULT
    elif method == "penalty":
        name = f"gkd_logit_penalty_seed{seed}"
        root = RESULT
    elif method == "all_position":
        name = f"gkd_vanilla_support_all_seed{seed}"
        root = ALL_POSITION
    else:
        raise ValueError(method)
    return (
        root / f"single_turn/{name}/checkpoint-319/eval_summary.json",
        root / f"bfcl_multiturn/{name}_full/bfcl_multiturn_loop_summary.json",
        root / f"e1/scores/{name}.test.jsonl",
    )


def collect_per_seed() -> list[dict[str, Any]]:
    rows = []
    for method in ("vanilla", "placebo", "penalty", "all_position"):
        for seed in SEEDS:
            single_path, bfcl_path, e1_path = paths_for(method, seed)
            single = read_json(single_path)
            loop = read_json(bfcl_path)["overall"]
            e1 = metric_summary(load_score_records(e1_path))
            api = single["apigen_mt"]
            rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "apigen_call_recall": api["should_call"]["recall"],
                    "apigen_response_recall": api["should_respond"]["recall"],
                    "apigen_over_calling": api["over_calling_rate"],
                    "apigen_decision_accuracy": api["decision_accuracy"],
                    "when2call_mcq_accuracy": single["when2call_mcq"]["accuracy"],
                    "bfcl_single_accuracy": single["bfcl"]["overall"]["accuracy"],
                    "bfcl_calls_per_turn": loop["avg_tool_calls_per_turn"],
                    "bfcl_loop_rate_3": loop["loop_rate@3"],
                    "bfcl_repeat_same_call": loop["repeat_same_tool_call_rate"],
                    "e1_call_recall": e1["call_recall"],
                    "e1_response_entry_error": e1["over_calling"],
                    "e1_decision_accuracy": e1["decision_accuracy"],
                    "e1_boundary_auc": e1["boundary_auc"],
                }
            )
    return rows


def aggregate(per_seed: list[dict[str, Any]], strict: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    metrics = [key for key in per_seed[0] if key not in {"method", "seed"}]
    output = []
    for method in ("vanilla", "placebo", "penalty", "all_position"):
        method_rows = [row for row in per_seed if row["method"] == method]
        row: dict[str, Any] = {"method": method, "n_seeds": 3}
        for metric in metrics:
            mean, std = mean_std([float(item[metric]) for item in method_rows])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        row.update(strict[method])
        output.append(row)
    return output


def matched_deltas(per_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = [key for key in per_seed[0] if key not in {"method", "seed"}]
    indexed = {(row["method"], int(row["seed"])): row for row in per_seed}
    output = []
    for method in ("placebo", "penalty", "all_position"):
        for metric in metrics:
            values = [
                float(indexed[(method, seed)][metric]) - float(indexed[("vanilla", seed)][metric])
                for seed in SEEDS
            ]
            mean, std = mean_std(values)
            output.append(
                {
                    "candidate": method,
                    "baseline": "vanilla",
                    "metric": metric,
                    "matched_delta_mean": mean,
                    "matched_delta_std": std,
                }
            )
    return output


def write_report(aggregates: list[dict[str, Any]], deltas: list[dict[str, Any]], verified: dict[str, Any]) -> None:
    agg = {row["method"]: row for row in aggregates}
    delta = {(row["candidate"], row["metric"]): row for row in deltas}
    labels = {
        "vanilla": "Vanilla GKD",
        "placebo": "Probability-matched placebo",
        "penalty": "Tool-logit penalty=0.15",
        "all_position": "All-position `<tool_call>` restoration",
    }

    def cell(method: str, metric: str) -> str:
        return fmt_pct(agg[method][f"{metric}_mean"], agg[method][f"{metric}_std"])

    lines = [
        "# Support 诊断、因果对照与校准实验（三种子）",
        "",
        "完成时间：2026-07-30。Probability-matched placebo 与 tool-logit penalty=0.15 均完成 seeds 42/44/60；Vanilla 和 all-position 使用相同 matched seeds。表中为均值±样本标准差。",
        "",
        "## 完整性",
        "",
        f"Placebo/penalty 共6个 checkpoint 均完成 {verified['runs']['gkd_logit_penalty_seed42']['single_turn_total']:,} 条单轮生成、800条 BFCL 多轮任务和4,000条 E1 test 评分；无请求错误。",
        "",
        "## 单轮与 E1",
        "",
        "| 方法 | APIGen call recall | APIGen response recall | Over-calling | Decision acc. | BFCL single | E1 response entry | E1 AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("vanilla", "placebo", "penalty", "all_position"):
        lines.append(
            f"| {labels[method]} | {cell(method, 'apigen_call_recall')} | "
            f"{cell(method, 'apigen_response_recall')} | {cell(method, 'apigen_over_calling')} | "
            f"{cell(method, 'apigen_decision_accuracy')} | {cell(method, 'bfcl_single_accuracy')} | "
            f"{cell(method, 'e1_response_entry_error')} | {cell(method, 'e1_boundary_auc')} |"
        )

    lines += [
        "",
        "## BFCL 多轮",
        "",
        "| 方法 | Calls/turn | Loop@3 | Repeat same call | Required-turn call | Empty-GT no-call | Joint strict |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("vanilla", "placebo", "penalty", "all_position"):
        row = agg[method]
        lines.append(
            f"| {labels[method]} | {row['bfcl_calls_per_turn_mean']:.3f}±{row['bfcl_calls_per_turn_std']:.3f} | "
            f"{fmt_pct(row['bfcl_loop_rate_3_mean'], row['bfcl_loop_rate_3_std'])} | "
            f"{fmt_pct(row['bfcl_repeat_same_call_mean'], row['bfcl_repeat_same_call_std'])} | "
            f"{fmt_pct(row['bfcl_required_turn_call_mean'], row['bfcl_required_turn_call_std'])} | "
            f"{fmt_pct(row['bfcl_empty_gt_no_call_mean'], row['bfcl_empty_gt_no_call_std'])} | "
            f"{fmt_pct(row['bfcl_joint_strict_mean'], row['bfcl_joint_strict_std'])} |"
        )

    p_over = delta[("penalty", "apigen_over_calling")]["matched_delta_mean"]
    p_call = delta[("penalty", "apigen_call_recall")]["matched_delta_mean"]
    p_e1 = delta[("penalty", "e1_response_entry_error")]["matched_delta_mean"]
    p_auc = delta[("penalty", "e1_boundary_auc")]["matched_delta_mean"]
    placebo_over = delta[("placebo", "apigen_over_calling")]["matched_delta_mean"]
    all_over = delta[("all_position", "apigen_over_calling")]["matched_delta_mean"]
    lines += [
        "",
        "## 结论",
        "",
        f"1. 作为 matched causal control，Placebo 的 APIGen over-calling matched 变化为 {fmt_pp(placebo_over)}，远小于 all-position 目标 token restoration 的 {fmt_pp(all_over)}。这一区分支持效果依赖决策关键 token 身份；all-position restoration 在此承担 diagnostic intervention，而不是通用训练方案。",
        f"2. Tool-logit penalty 的三 seed APIGen over-calling matched 变化为 {fmt_pp(p_over)}，call recall 变化为 {fmt_pp(p_call)}；E1 response entry 变化为 {fmt_pp(p_e1)}，AUC 变化为 {fmt_pp(p_auc)}。这决定它更像简单 operating-point 校准，还是能改善类别可分性。",
        f"3. Penalty 的 joint strict task success 为 {fmt_pct(agg['penalty']['bfcl_joint_strict_mean'], agg['penalty']['bfcl_joint_strict_std'])}，需与 Vanilla 的 {fmt_pct(agg['vanilla']['bfcl_joint_strict_mean'], agg['vanilla']['bfcl_joint_strict_std'])} 一起解读；降低调用倾向不自动等于端到端完成率提高。",
        "",
        "逐 seed 数值见 `per_seed.csv`，matched 差值见 `matched_delta.csv`，机器可读汇总见 `summary.json`。",
    ]
    (RESULT / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    verified = verify_outputs()
    strict = strict_group_summary()
    per_seed = collect_per_seed()
    aggregates = aggregate(per_seed, strict)
    deltas = matched_deltas(per_seed)
    write_csv(RESULT / "per_seed.csv", per_seed)
    write_csv(RESULT / "aggregate.csv", aggregates)
    write_csv(RESULT / "matched_delta.csv", deltas)
    payload = {
        "experiment": "support_controls",
        "seeds": list(SEEDS),
        "verification": verified,
        "aggregate": aggregates,
        "matched_delta": deltas,
    }
    (RESULT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    write_report(aggregates, deltas, verified)
    print(f"wrote {RESULT / 'summary.md'}")


if __name__ == "__main__":
    main()
