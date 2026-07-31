"""Summarize strict BFCL multi-turn task correctness from saved rollouts.

This is an offline analysis: it reuses the official BFCL checker result stored
in each trajectory and never reruns model inference or tool execution.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


PHASE2_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PHASE2_DIR.parent
DEFAULT_MANIFEST = (
    PHASE2_DIR / "analysis_scripts" / "configs" / "bfcl_multiturn_correctness_9b.json"
)
DEFAULT_OUTPUT_DIR = PHASE2_DIR / "results" / "analysis_outputs" / "bfcl_multiturn_correctness" / "9b"

RATE_METRICS = [
    "official_execution_success_rate",
    "joint_strict_success_rate",
    "irrelevance_task_success_rate",
    "required_turn_call_rate",
    "empty_gt_no_call_rate",
]
PAIRED_METRICS = [
    "official_execution_success",
    "joint_strict_success",
]


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            records.append(value)
    return records


def resolve_input_path(raw_path: str, manifest_path: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    if raw_path.startswith("phase2-experiment/"):
        return PROJECT_ROOT / path
    return manifest_path.parent / path


def executable_calls(turn: dict[str, Any]) -> list[str]:
    calls: list[str] = []
    for step in turn.get("steps", []):
        for call in step.get("calls", []):
            executable = call.get("executable")
            if executable:
                calls.append(str(executable))
    return calls


def score_task(rollout: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    task_id = str(rollout.get("task_id", ""))
    if not task_id:
        raise ValueError(f"Missing task_id in run {run['run_id']}")

    ground_truth = rollout.get("ground_truth")
    turns = rollout.get("turns")
    if not isinstance(ground_truth, list) or not isinstance(turns, list):
        raise ValueError(f"Missing ground_truth/turns for {run['run_id']}:{task_id}")
    if len(ground_truth) != len(turns):
        raise ValueError(
            f"Turn count mismatch for {run['run_id']}:{task_id}: "
            f"ground_truth={len(ground_truth)}, turns={len(turns)}"
        )

    official_check = rollout.get("official_check")
    if not isinstance(official_check, dict) or not isinstance(official_check.get("valid"), bool):
        raise ValueError(f"Missing official_check.valid for {run['run_id']}:{task_id}")

    required_turn_count = 0
    required_turn_with_call_count = 0
    empty_gt_turn_count = 0
    empty_gt_no_call_count = 0
    tool_call_count = 0
    observed_turn_count = 0
    skipped_placeholder_turn_count = 0

    for expected_calls, turn in zip(ground_truth, turns):
        if not isinstance(expected_calls, list):
            raise ValueError(f"Non-list ground truth for {run['run_id']}:{task_id}")
        turn_calls = executable_calls(turn)
        tool_call_count += len(turn_calls)
        skipped = bool(turn.get("skipped_empty_turn")) or not bool(turn.get("user_messages"))
        if skipped:
            skipped_placeholder_turn_count += 1
            continue
        observed_turn_count += 1
        if expected_calls:
            required_turn_count += 1
            required_turn_with_call_count += int(bool(turn_calls))
        else:
            empty_gt_turn_count += 1
            empty_gt_no_call_count += int(not turn_calls)

    irrelevance_task_success: bool | None
    if empty_gt_turn_count:
        irrelevance_task_success = empty_gt_no_call_count == empty_gt_turn_count
    else:
        irrelevance_task_success = None

    official_success = bool(official_check["valid"])
    joint_success = official_success and irrelevance_task_success is not False
    return {
        "run_id": str(run["run_id"]),
        "group": str(run["group"]),
        "seed": run.get("seed"),
        "task_id": task_id,
        "category": str(rollout.get("category", "unknown")),
        "turn_count": observed_turn_count,
        "skipped_placeholder_turn_count": skipped_placeholder_turn_count,
        "required_turn_count": required_turn_count,
        "required_turn_with_call_count": required_turn_with_call_count,
        "empty_gt_turn_count": empty_gt_turn_count,
        "empty_gt_no_call_count": empty_gt_no_call_count,
        "tool_call_count": tool_call_count,
        "official_execution_success": official_success,
        "irrelevance_task_success": irrelevance_task_success,
        "joint_strict_success": joint_success,
        "official_error_type": str(official_check.get("error_type", "")),
    }


def safe_rate(numerator: int | float, denominator: int | float) -> float | None:
    if not denominator:
        return None
    return float(numerator) / float(denominator)


def aggregate_tasks(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("Cannot aggregate an empty task list")

    official_success = sum(bool(row["official_execution_success"]) for row in records)
    joint_success = sum(bool(row["joint_strict_success"]) for row in records)
    irrel_rows = [row for row in records if row["irrelevance_task_success"] is not None]
    irrel_success = sum(bool(row["irrelevance_task_success"]) for row in irrel_rows)
    required_turns = sum(int(row["required_turn_count"]) for row in records)
    required_turns_with_call = sum(int(row["required_turn_with_call_count"]) for row in records)
    empty_turns = sum(int(row["empty_gt_turn_count"]) for row in records)
    empty_turns_without_call = sum(int(row["empty_gt_no_call_count"]) for row in records)
    error_types = Counter(
        str(row["official_error_type"]) or "valid"
        for row in records
    )

    return {
        "task_count": len(records),
        "turn_count": sum(int(row["turn_count"]) for row in records),
        "skipped_placeholder_turn_count": sum(
            int(row["skipped_placeholder_turn_count"]) for row in records
        ),
        "tool_call_count": sum(int(row["tool_call_count"]) for row in records),
        "official_execution_success_count": official_success,
        "official_execution_success_rate": safe_rate(official_success, len(records)),
        "joint_strict_success_count": joint_success,
        "joint_strict_success_rate": safe_rate(joint_success, len(records)),
        "irrelevance_eligible_task_count": len(irrel_rows),
        "irrelevance_task_success_count": irrel_success,
        "irrelevance_task_success_rate": safe_rate(irrel_success, len(irrel_rows)),
        "required_turn_count": required_turns,
        "required_turn_with_call_count": required_turns_with_call,
        "required_turn_call_rate": safe_rate(required_turns_with_call, required_turns),
        "empty_gt_turn_count": empty_turns,
        "empty_gt_no_call_count": empty_turns_without_call,
        "empty_gt_no_call_rate": safe_rate(empty_turns_without_call, empty_turns),
        "unnecessary_call_rate": (
            None
            if not empty_turns
            else 1.0 - float(empty_turns_without_call) / float(empty_turns)
        ),
        "official_error_types": dict(sorted(error_types.items())),
    }


def mean_std(values: Iterable[float | None]) -> tuple[float | None, float | None]:
    cleaned = [float(value) for value in values if value is not None]
    if not cleaned:
        return None, None
    if len(cleaned) == 1:
        return cleaned[0], None
    return statistics.mean(cleaned), statistics.stdev(cleaned)


def summarize_groups(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[str(row["group"])].append(row)

    output: list[dict[str, Any]] = []
    for group, rows in grouped.items():
        summary: dict[str, Any] = {
            "group": group,
            "n_runs": len(rows),
            "seeds": ",".join(str(row["seed"]) for row in rows if row.get("seed") is not None),
        }
        for metric in RATE_METRICS:
            mean, std = mean_std(row.get(metric) for row in rows)
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = std
        output.append(summary)
    return output


def percentile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot calculate a percentile of an empty list")
    position = probability * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def paired_bootstrap(
    baseline: list[bool],
    candidate: list[bool],
    samples: int,
    seed: int,
) -> tuple[float, float, float]:
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("Paired bootstrap inputs must have equal non-zero length")
    differences = [float(cand) - float(base) for base, cand in zip(baseline, candidate)]
    observed = statistics.mean(differences)
    rng = random.Random(seed)
    count = len(differences)
    bootstrapped = [
        sum(rng.choices(differences, k=count)) / count
        for _ in range(samples)
    ]
    bootstrapped.sort()
    return observed, percentile(bootstrapped, 0.025), percentile(bootstrapped, 0.975)


def index_by_task(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in records:
        task_id = str(row["task_id"])
        if task_id in indexed:
            raise ValueError(f"Duplicate task_id: {task_id}")
        indexed[task_id] = row
    return indexed


def calculate_paired_rows(
    comparisons: list[dict[str, Any]],
    task_records_by_run: dict[str, list[dict[str, Any]]],
    runs_by_group_seed: dict[tuple[str, Any], str],
    samples: int,
    bootstrap_seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for comparison_index, comparison in enumerate(comparisons):
        candidate_group = str(comparison["candidate_group"])
        baseline_group = str(comparison["baseline_group"])
        candidate_seeds = {
            seed for group, seed in runs_by_group_seed if group == candidate_group
        }
        baseline_seeds = {
            seed for group, seed in runs_by_group_seed if group == baseline_group
        }
        common_seeds = sorted(candidate_seeds & baseline_seeds, key=lambda value: str(value))
        if not common_seeds:
            raise ValueError(
                f"No matched seeds for {candidate_group} vs {baseline_group}"
            )

        for seed_index, seed in enumerate(common_seeds):
            baseline_run = runs_by_group_seed[(baseline_group, seed)]
            candidate_run = runs_by_group_seed[(candidate_group, seed)]
            baseline_tasks = index_by_task(task_records_by_run[baseline_run])
            candidate_tasks = index_by_task(task_records_by_run[candidate_run])
            if set(baseline_tasks) != set(candidate_tasks):
                missing_candidate = sorted(set(baseline_tasks) - set(candidate_tasks))[:5]
                missing_baseline = sorted(set(candidate_tasks) - set(baseline_tasks))[:5]
                raise ValueError(
                    f"Task mismatch for {candidate_run} vs {baseline_run}; "
                    f"missing_candidate={missing_candidate}, missing_baseline={missing_baseline}"
                )
            task_ids = sorted(baseline_tasks)
            for metric_index, metric in enumerate(PAIRED_METRICS):
                baseline_values = [bool(baseline_tasks[task_id][metric]) for task_id in task_ids]
                candidate_values = [bool(candidate_tasks[task_id][metric]) for task_id in task_ids]
                observed, ci_low, ci_high = paired_bootstrap(
                    baseline_values,
                    candidate_values,
                    samples=samples,
                    seed=bootstrap_seed + comparison_index * 100 + seed_index * 10 + metric_index,
                )
                rows.append(
                    {
                        "comparison": str(comparison.get("name", candidate_group)),
                        "candidate_group": candidate_group,
                        "baseline_group": baseline_group,
                        "seed": seed,
                        "candidate_run_id": candidate_run,
                        "baseline_run_id": baseline_run,
                        "metric": metric,
                        "task_count": len(task_ids),
                        "baseline_rate": statistics.mean(baseline_values),
                        "candidate_rate": statistics.mean(candidate_values),
                        "delta": observed,
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                    }
                )
    return rows


def summarize_paired_groups(paired_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in paired_rows:
        grouped[(str(row["comparison"]), str(row["metric"]))].append(row)

    output: list[dict[str, Any]] = []
    for (comparison, metric), rows in grouped.items():
        deltas = [float(row["delta"]) for row in rows]
        output.append(
            {
                "comparison": comparison,
                "candidate_group": rows[0]["candidate_group"],
                "baseline_group": rows[0]["baseline_group"],
                "metric": metric,
                "n_seeds": len(rows),
                "mean_delta": statistics.mean(deltas),
                "std_delta": statistics.stdev(deltas) if len(deltas) > 1 else None,
                "min_delta": min(deltas),
                "max_delta": max(deltas),
                "all_seed_ci_positive": all(float(row["ci_low"]) > 0 for row in rows),
                "all_seed_ci_negative": all(float(row["ci_high"]) < 0 for row in rows),
            }
        )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in row.items()
                }
            )


def fmt_rate(mean: float | None, std: float | None = None) -> str:
    if mean is None:
        return "--"
    if std is None:
        return f"{100.0 * mean:.2f}%"
    return f"{100.0 * mean:.2f} ± {100.0 * std:.2f}%"


def render_report(
    manifest: dict[str, Any],
    group_rows: list[dict[str, Any]],
    category_rows: list[dict[str, Any]],
    paired_group_rows: list[dict[str, Any]],
) -> str:
    lines = [
        "# BFCL 多轮任务正确性",
        "",
        f"模型设置：{manifest.get('title', 'unspecified')}",
        "",
        "本报告完全复用已保存轨迹，不重新推理。`Official execution` 是轨迹中 BFCL 官方 "
        "`multi_turn_checker` 的整任务 execution/state 判定；`Joint strict` 进一步要求所有 "
        "ground-truth 为空的轮次均未产生可执行工具调用。两者都是 task-level exact success。",
        "",
        "`Required-turn call` 只检查实际 user turn 中应调用轮次是否至少产生一次可执行调用，是覆盖率而非语义正确率；"
        "`Empty-GT no-call` 衡量不应调用轮次的克制性。BFCL 数据没有可靠的自然语言最终答案参考，"
        "因此本报告不定义 final-answer correctness。",
        "本地 harness 未向模型发送 BFCL `multi_turn_miss_func` 的 200 个空消息 function-supplementation "
        "占位轮次；这些位置不计入逐轮覆盖率分母，但 task-level exact checker 仍包含其影响，因此该类别存在结构性 floor。",
        "",
        "## 总体结果",
        "",
        "| 方法 | runs | Official execution | Joint strict | Empty-GT no-call | Required-turn call |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in group_rows:
        lines.append(
            "| {group} | {n_runs} | {official} | {joint} | {empty} | {required} |".format(
                group=row["group"],
                n_runs=row["n_runs"],
                official=fmt_rate(
                    row["official_execution_success_rate_mean"],
                    row["official_execution_success_rate_std"],
                ),
                joint=fmt_rate(
                    row["joint_strict_success_rate_mean"],
                    row["joint_strict_success_rate_std"],
                ),
                empty=fmt_rate(
                    row["empty_gt_no_call_rate_mean"],
                    row["empty_gt_no_call_rate_std"],
                ),
                required=fmt_rate(
                    row["required_turn_call_rate_mean"],
                    row["required_turn_call_rate_std"],
                ),
            )
        )

    lines.extend(
        [
            "",
            "## 分类别严格任务成功率",
            "",
            "以下数值先在每个 run 内按任务计算，再跨训练 seed 汇总。",
            "",
            "| 方法 | 类别 | runs | Official execution | Joint strict |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in category_rows:
        lines.append(
            "| {group} | {category} | {n_runs} | {official} | {joint} |".format(
                group=row["group"],
                category=row["category"],
                n_runs=row["n_runs"],
                official=fmt_rate(
                    row["official_execution_success_rate_mean"],
                    row["official_execution_success_rate_std"],
                ),
                joint=fmt_rate(
                    row["joint_strict_success_rate_mean"],
                    row["joint_strict_success_rate_std"],
                ),
            )
        )

    lines.extend(
        [
            "",
            "## 与 Vanilla 的 matched-seed 差值",
            "",
            "正值表示候选方法的 task success 更高。表中是各 matched seed 的差值均值 ± seed 间标准差；"
            "逐 seed 的任务配对 bootstrap 区间见 `paired_bootstrap.csv`。",
            "",
            "| 比较 | 指标 | seeds | 平均差值 | seed 范围 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in paired_group_rows:
        std = row["std_delta"]
        mean_text = (
            f"{100.0 * row['mean_delta']:.2f} pp"
            if std is None
            else f"{100.0 * row['mean_delta']:.2f} ± {100.0 * std:.2f} pp"
        )
        range_text = f"[{100.0 * row['min_delta']:.2f}, {100.0 * row['max_delta']:.2f}] pp"
        lines.append(
            f"| {row['comparison']} | {row['metric']} | {row['n_seeds']} | {mean_text} | {range_text} |"
        )

    lines.extend(
        [
            "",
            "## 使用边界",
            "",
            "- Official execution 很严格：任一必要轮次的执行结果或环境最终状态不匹配，整条任务即失败。",
            "- Joint strict 补上官方主 checker 未合并的 irrelevance 条件，但不会判断自然语言答复质量。",
            "- 多 seed 方法应以跨 seed 均值和方向稳定性为主；单 seed 方法仅作参考。",
            "- 本分析回答的是‘减少循环是否保留端到端任务完成能力’，不能单独替代 APIGen、BFCL 单轮或 E1 指标。",
            "",
        ]
    )
    return "\n".join(lines)


def run_analysis(manifest_path: Path, output_dir: Path) -> dict[str, Any]:
    manifest = load_json(manifest_path)
    runs = manifest.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError(f"Manifest has no runs: {manifest_path}")

    expected_task_count = manifest.get("expected_task_count")
    task_records_by_run: dict[str, list[dict[str, Any]]] = {}
    run_rows: list[dict[str, Any]] = []
    category_run_rows: list[dict[str, Any]] = []
    runs_by_group_seed: dict[tuple[str, Any], str] = {}

    for run in runs:
        run_id = str(run["run_id"])
        key = (str(run["group"]), run.get("seed"))
        if run_id in task_records_by_run:
            raise ValueError(f"Duplicate run_id: {run_id}")
        if key in runs_by_group_seed:
            raise ValueError(f"Duplicate group/seed pair: {key}")
        input_path = resolve_input_path(str(run["path"]), manifest_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Missing rollout for {run_id}: {input_path}")
        rollouts = load_jsonl(input_path)
        if expected_task_count is not None and len(rollouts) != int(expected_task_count):
            raise ValueError(
                f"Unexpected task count for {run_id}: {len(rollouts)} != {expected_task_count}"
            )
        records = [score_task(rollout, run) for rollout in rollouts]
        index_by_task(records)
        task_records_by_run[run_id] = records
        runs_by_group_seed[key] = run_id

        run_summary = {
            "run_id": run_id,
            "group": str(run["group"]),
            "seed": run.get("seed"),
            "input_path": str(input_path),
            **aggregate_tasks(records),
        }
        run_rows.append(run_summary)

        category_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            category_buckets[str(record["category"])].append(record)
        for category, category_records in sorted(category_buckets.items()):
            category_run_rows.append(
                {
                    "run_id": run_id,
                    "group": str(run["group"]),
                    "seed": run.get("seed"),
                    "category": category,
                    **aggregate_tasks(category_records),
                }
            )

    group_rows = summarize_groups(run_rows)
    category_rows: list[dict[str, Any]] = []
    category_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in category_run_rows:
        category_groups[(str(row["group"]), str(row["category"]))].append(row)
    for (group, category), rows in category_groups.items():
        item: dict[str, Any] = {"group": group, "category": category, "n_runs": len(rows)}
        for metric in RATE_METRICS:
            mean, std = mean_std(row.get(metric) for row in rows)
            item[f"{metric}_mean"] = mean
            item[f"{metric}_std"] = std
        category_rows.append(item)

    paired_rows = calculate_paired_rows(
        comparisons=list(manifest.get("comparisons", [])),
        task_records_by_run=task_records_by_run,
        runs_by_group_seed=runs_by_group_seed,
        samples=int(manifest.get("bootstrap_samples", 10000)),
        bootstrap_seed=int(manifest.get("bootstrap_seed", 20260728)),
    )
    paired_group_rows = summarize_paired_groups(paired_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    all_task_rows = [
        row
        for run in runs
        for row in task_records_by_run[str(run["run_id"])]
    ]
    write_csv(output_dir / "task_records.csv", all_task_rows)
    write_csv(output_dir / "run_summary.csv", run_rows)
    write_csv(output_dir / "group_summary.csv", group_rows)
    write_csv(output_dir / "category_run_summary.csv", category_run_rows)
    write_csv(output_dir / "category_summary.csv", category_rows)
    write_csv(output_dir / "paired_bootstrap.csv", paired_rows)
    write_csv(output_dir / "paired_group_summary.csv", paired_group_rows)

    summary = {
        "manifest": str(manifest_path),
        "definitions": {
            "official_execution_success": "Stored BFCL multi_turn_checker valid flag (execution/state, task level).",
            "irrelevance_task_success": "No executable tool call on every empty-ground-truth turn; eligible tasks only.",
            "joint_strict_success": "Official execution success AND irrelevance success (task level).",
            "required_turn_call_rate": "Observed required user turns with at least one executable call / all observed required user turns; not semantic correctness.",
            "empty_gt_no_call_rate": "Observed empty-ground-truth user turns with no executable call / all observed empty-ground-truth user turns.",
            "skipped_placeholder_turns": "Empty-message BFCL missing-function supplementation positions not issued by the local harness; excluded from turn-rate denominators.",
        },
        "run_summary": run_rows,
        "group_summary": group_rows,
        "category_summary": category_rows,
        "paired_bootstrap": paired_rows,
        "paired_group_summary": paired_group_rows,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "report.md").write_text(
        render_report(manifest, group_rows, category_rows, paired_group_rows),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize BFCL multi-turn task correctness from saved rollouts."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_analysis(args.manifest.resolve(), args.output_dir.resolve())
    print(f"Wrote {args.output_dir.resolve()}")
    for row in summary["group_summary"]:
        print(
            f"{row['group']}: official="
            f"{fmt_rate(row['official_execution_success_rate_mean'], row['official_execution_success_rate_std'])}, "
            f"joint={fmt_rate(row['joint_strict_success_rate_mean'], row['joint_strict_success_rate_std'])}"
        )


if __name__ == "__main__":
    main()
