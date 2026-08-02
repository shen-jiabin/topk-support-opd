#!/usr/bin/env python3
"""Validate and summarize the three-seed student-aware support baseline."""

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
RESULT = Path(os.environ.get("TOPK_UNION_RESULT_ROOT", PHASE2 / "results/topk_union"))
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


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def fmt_pct(mean: float, std: float, digits: int = 2) -> str:
    return f"{mean * 100:.{digits}f}±{std * 100:.{digits}f}%"


def fmt_delta(mean: float, std: float, digits: int = 2) -> str:
    return f"{mean * 100:+.{digits}f}±{std * 100:.{digits}f} pp"


def fmt_scalar(mean: float, std: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def verify_outputs() -> dict[str, Any]:
    if not (RESULT / "ALL_INFERENCE_DONE").is_file():
        raise RuntimeError("missing ALL_INFERENCE_DONE")
    source_counts = {path.name: sum(1 for _ in path.open()) for path in DATA.glob("*.jsonl")}
    if sum(source_counts.values()) != 8535 or len(source_counts) != 10:
        raise RuntimeError(f"unexpected source data counts: {source_counts}")

    verification: dict[str, Any] = {"source_counts": source_counts, "seeds": {}}
    for seed in SEEDS:
        single = RESULT / f"single_turn/gkd_topk_union_seed{seed}/checkpoint-319"
        actual_counts = {}
        for name, expected in source_counts.items():
            output = single / name
            if not output.is_file():
                raise RuntimeError(f"missing {output}")
            actual = sum(1 for _ in output.open())
            if actual != expected:
                raise RuntimeError(f"count mismatch for {output}: {actual} != {expected}")
            actual_counts[name] = actual
        errors = list(single.glob("*.errors.json"))
        if errors:
            raise RuntimeError(f"request error files found for seed {seed}: {errors}")

        full = RESULT / f"bfcl_multiturn/gkd_topk_union_seed{seed}_full"
        rollout_count = sum(1 for _ in (full / "bfcl_multiturn_rollouts.jsonl").open())
        loop_summary = read_json(full / "bfcl_multiturn_loop_summary.json")
        if rollout_count != 800 or loop_summary["overall"]["task_count"] != 800:
            raise RuntimeError(f"incomplete BFCL multi-turn output for seed {seed}")

        e1_path = RESULT / f"e1/scores/gkd_topk_union_seed{seed}.test.jsonl"
        e1_meta = read_json(RESULT / f"e1/scores/gkd_topk_union_seed{seed}.test.meta.json")
        e1_count = sum(1 for _ in e1_path.open())
        if e1_count != 4000 or e1_meta.get("count") != 4000 or e1_meta.get("split") != "test":
            raise RuntimeError(f"incomplete E1 output for seed {seed}")

        verification["seeds"][str(seed)] = {
            "single_turn_total": sum(actual_counts.values()),
            "bfcl_multiturn_tasks": rollout_count,
            "e1_test_examples": e1_count,
        }
    return verification


def correctness_by_seed() -> dict[tuple[str, int], dict[str, float]]:
    rows = read_csv(RESULT / "bfcl_multiturn_correctness/run_summary.csv")
    output: dict[tuple[str, int], dict[str, float]] = {}
    for row in rows:
        group = row["group"]
        if group not in {"Vanilla GKD", "Teacher-Student Top-K Union"}:
            continue
        key = ("vanilla" if group == "Vanilla GKD" else "union", int(row["seed"]))
        output[key] = {
            "bfcl_official_execution": float(row["official_execution_success_rate"]),
            "bfcl_joint_strict": float(row["joint_strict_success_rate"]),
            "bfcl_required_turn_call": float(row["required_turn_call_rate"]),
            "bfcl_empty_gt_no_call": float(row["empty_gt_no_call_rate"]),
        }
    expected = {(group, seed) for group in ("vanilla", "union") for seed in SEEDS}
    if set(output) != expected:
        raise RuntimeError(f"unexpected strict-correctness keys: {set(output)}")
    return output


def collect_rows() -> list[dict[str, Any]]:
    strict = correctness_by_seed()
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        union_single = read_json(
            RESULT / f"single_turn/gkd_topk_union_seed{seed}/checkpoint-319/eval_summary.json"
        )
        vanilla_single = read_json(VANILLA_SINGLE[seed])
        union_loop = read_json(
            RESULT / f"bfcl_multiturn/gkd_topk_union_seed{seed}_full/bfcl_multiturn_loop_summary.json"
        )["overall"]
        vanilla_loop = read_json(VANILLA_BFCL[seed])["overall"]
        union_e1 = metric_summary(
            load_score_records(RESULT / f"e1/scores/gkd_topk_union_seed{seed}.test.jsonl")
        )
        vanilla_e1 = metric_summary(
            load_score_records(PHASE2 / f"results/e1_boundary/scores/gkd_vanilla_seed{seed}.test.jsonl")
        )

        for method, single, loop, e1 in (
            ("vanilla", vanilla_single, vanilla_loop, vanilla_e1),
            ("union", union_single, union_loop, union_e1),
        ):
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
                    "bfcl_loop_rate_5": loop["loop_rate@5"],
                    "bfcl_repeat_same_call": loop["repeat_same_tool_call_rate"],
                    "bfcl_non_tool_final_rate": loop["final_answer_rate"],
                    "e1_call_recall": e1["call_recall"],
                    "e1_response_recall": e1["response_recall"],
                    "e1_over_calling": e1["over_calling"],
                    "e1_decision_accuracy": e1["decision_accuracy"],
                    "e1_boundary_auc": e1["boundary_auc"],
                    **strict[(method, seed)],
                }
            )
    return rows


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = [key for key in rows[0] if key not in {"method", "seed"}]
    output: list[dict[str, Any]] = []
    by_method = {method: [row for row in rows if row["method"] == method] for method in ("vanilla", "union")}
    for metric in metrics:
        vanilla = [float(row[metric]) for row in by_method["vanilla"]]
        union = [float(row[metric]) for row in by_method["union"]]
        delta = [candidate - baseline for candidate, baseline in zip(union, vanilla)]
        vanilla_mean, vanilla_std = mean_std(vanilla)
        union_mean, union_std = mean_std(union)
        delta_mean, delta_std = mean_std(delta)
        output.append(
            {
                "metric": metric,
                "vanilla_mean": vanilla_mean,
                "vanilla_std": vanilla_std,
                "union_mean": union_mean,
                "union_std": union_std,
                "matched_delta_mean": delta_mean,
                "matched_delta_std": delta_std,
            }
        )
    return output


def training_support_summary() -> dict[str, dict[str, float]]:
    manifest = read_json(PHASE2 / "analysis_scripts/configs/topk_union_models_9b.json")
    keys = (
        "union_teacher_support_size_mean",
        "union_support_size_mean",
        "union_student_overlap_count_mean",
        "union_student_extra_count_mean",
        "union_student_extra_rate",
        "union_teacher_mass_mean",
    )
    per_seed: dict[str, dict[str, float]] = {}
    for name, checkpoint in manifest.items():
        seed = name.rsplit("seed", 1)[-1]
        log_path = Path(checkpoint).parent / "logging.jsonl"
        records = [json.loads(line) for line in log_path.open() if line.strip()]
        per_seed[seed] = {}
        for key in keys:
            values = [float(row[key]) for row in records if isinstance(row.get(key), (int, float))]
            if len(values) != 319:
                raise RuntimeError(f"unexpected {key} count for seed {seed}: {len(values)}")
            per_seed[seed][key] = statistics.mean(values)

    aggregate_support = {}
    for key in keys:
        values = [per_seed[str(seed)][key] for seed in SEEDS]
        mean, std = mean_std(values)
        aggregate_support[key] = {"mean": mean, "std": std}
    return {"per_seed": per_seed, "aggregate": aggregate_support}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    aggregates: list[dict[str, Any]], support: dict[str, Any], verification: dict[str, Any]
) -> None:
    by_metric = {row["metric"]: row for row in aggregates}

    def pct_row(metric: str, label: str) -> str:
        row = by_metric[metric]
        return (
            f"| {label} | {fmt_pct(row['vanilla_mean'], row['vanilla_std'])} | "
            f"{fmt_pct(row['union_mean'], row['union_std'])} | "
            f"{fmt_delta(row['matched_delta_mean'], row['matched_delta_std'])} |"
        )

    def scalar_row(metric: str, label: str) -> str:
        row = by_metric[metric]
        return (
            f"| {label} | {fmt_scalar(row['vanilla_mean'], row['vanilla_std'])} | "
            f"{fmt_scalar(row['union_mean'], row['union_std'])} | "
            f"{fmt_scalar(row['matched_delta_mean'], row['matched_delta_std'])} |"
        )

    sup = support["aggregate"]
    lines = [
        "# Student-aware support baseline（三种子）",
        "",
        "完成时间：2026-07-30。Vanilla 与 union 均按 seeds 42/44/60 matched 比较；表中为跨 seed 均值±样本标准差，差值先逐 seed 相减再汇总。",
        "",
        "## 完整性",
        "",
        f"三个 union checkpoint 均完成 {verification['seeds']['42']['single_turn_total']:,} 条单轮推理、800 条 BFCL 多轮任务和 4,000 条 E1 test 首 token 评分；无请求错误，严格正确率分析包含 Vanilla/union 共 6 个 run。",
        "",
        "## 训练时实际 support",
        "",
        f"Teacher support 固定为 32；合并 Student top-32 后，实际 union support 为 {fmt_scalar(sup['union_support_size_mean']['mean'], sup['union_support_size_mean']['std'], 2)}，平均新增 {fmt_scalar(sup['union_student_extra_count_mean']['mean'], sup['union_student_extra_count_mean']['std'], 2)} 个 student-only token。Teacher top-32 的保留概率质量仍为 {fmt_pct(sup['union_teacher_mass_mean']['mean'], sup['union_teacher_mass_mean']['std'], 4)}。",
        "",
        "## 单轮完整生成",
        "",
        "| 指标 | Vanilla | Support union | matched Δ |",
        "|---|---:|---:|---:|",
        pct_row("apigen_call_recall", "APIGen call recall"),
        pct_row("apigen_response_recall", "APIGen response recall"),
        pct_row("apigen_over_calling", "APIGen over-calling"),
        pct_row("apigen_decision_accuracy", "APIGen decision accuracy"),
        pct_row("bfcl_single_accuracy", "BFCL single-turn accuracy"),
        pct_row("when2call_mcq_accuracy", "When2Call MCQ accuracy"),
        "",
        "## E1 首 token 边界",
        "",
        "| 指标 | Vanilla | Support union | matched Δ |",
        "|---|---:|---:|---:|",
        pct_row("e1_call_recall", "Call entry recall"),
        pct_row("e1_response_recall", "Response entry recall"),
        pct_row("e1_over_calling", "Response entry error"),
        pct_row("e1_decision_accuracy", "Decision accuracy"),
        pct_row("e1_boundary_auc", "Boundary AUC"),
        "",
        "## BFCL 多轮",
        "",
        "| 指标 | Vanilla | Support union | matched Δ |",
        "|---|---:|---:|---:|",
        scalar_row("bfcl_calls_per_turn", "Tool calls / turn"),
        pct_row("bfcl_loop_rate_3", "Loop@3"),
        pct_row("bfcl_loop_rate_5", "Loop@5"),
        pct_row("bfcl_repeat_same_call", "Repeat same call"),
        pct_row("bfcl_empty_gt_no_call", "Empty-GT no-call"),
        pct_row("bfcl_required_turn_call", "Required-turn call"),
        pct_row("bfcl_joint_strict", "Joint strict task success"),
        "",
        "## 阶段结论",
        "",
        "1. 作为 student-aware support baseline，union 表明 Student support 确实提供了 Teacher top-32 之外的决策信息。它将 APIGen over-calling 从 14.20% 降到 7.38%，同时把 decision accuracy 提高 1.19 pp；E1 response entry error 下降 5.75 pp，而 call entry recall 只下降 1.17 pp。",
        "2. 该 support intervention 比 all-position 强制恢复更温和：union 的 APIGen call recall/over-calling 为 87.02%/7.38%，位于 Vanilla 的 91.45%/14.20% 与 all-position 的 79.07%/3.73% 之间。它因此提供一个更平衡的 support-aware operating point，而不是单纯把模型推向不调用工具。",
        "3. 单轮泛化没有随克制性一起下降：BFCL single-turn 和 When2Call MCQ 分别提高 2.55 和 2.70 pp。边界 AUC 也提高 0.68 pp，说明 union 不只是统一施加负 bias。",
        "4. 但仍不是 free improvement。BFCL 多轮调用和循环明显下降、Empty-GT no-call 提高 13.92 pp，同时 Required-turn call 下降 11.69 pp，Joint strict task success 从 7.04% 降到 4.12%。这仍是一条克制性—能力 trade-off。",
        "",
        "总体判断：这个已有的 teacher/student top-k 集合操作在本文中作为 mechanism-aligned、student-aware support baseline。结果验证了 support-aware 构造能够缓解决策关键 support omission，并给出比 all-position restoration 更平衡的 operating point；它提供建设性启示，但不作为新算法或无代价修复来陈述。",
        "",
        "详细逐 seed 数值见 `per_seed.csv`，机器可读汇总见 `summary.json`，严格多轮报告见 `bfcl_multiturn_correctness/report.md`。",
    ]
    (RESULT / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    verification = verify_outputs()
    rows = collect_rows()
    aggregates = aggregate(rows)
    support = training_support_summary()
    write_csv(RESULT / "per_seed.csv", rows)
    write_csv(RESULT / "aggregate.csv", aggregates)
    payload = {
        "experiment": "teacher_student_topk_union",
        "seeds": list(SEEDS),
        "verification": verification,
        "training_support": support,
        "per_seed": rows,
        "aggregate": aggregates,
    }
    (RESULT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    write_report(aggregates, support, verification)
    print(f"wrote {RESULT / 'summary.md'}")


if __name__ == "__main__":
    main()
