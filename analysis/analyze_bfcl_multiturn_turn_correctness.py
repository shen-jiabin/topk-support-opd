#!/usr/bin/env python3
"""Re-score saved BFCL multi-turn rollouts at turn checkpoints.

The existing task-level score is all-or-nothing over a dialogue.  This offline
analysis replays the already saved executable calls through BFCL's official
execution/state checker and records correctness after every turn.  It never
queries a model.  Empty placeholder turns used by BFCL's missing-function
protocol are replayed for state continuity but excluded from observed-turn
rates because the local rollout harness did not issue BFCL's function-
supplementation prompt on those turns.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable


PHASE2_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PHASE2_DIR.parent
DEFAULT_MANIFEST = (
    PHASE2_DIR / "analysis_scripts" / "configs" / "bfcl_multiturn_correctness_9b.json"
)
DEFAULT_OUTPUT_DIR = (
    PHASE2_DIR / "results" / "analysis_outputs" / "bfcl_multiturn_turn_correctness" / "9b"
)
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "bfcl_v4"
DEFAULT_BFCL_PATH = Path(
    os.environ.get(
        "BFCL_PATH",
        "${WORKSPACE_ROOT}/third_party/gorilla/"
        "berkeley-function-call-leaderboard",
    )
)

CATEGORY_FILES = {
    "multi_turn_base": "BFCL_v4_multi_turn_base.json",
    "multi_turn_miss_func": "BFCL_v4_multi_turn_miss_func.json",
    "multi_turn_miss_param": "BFCL_v4_multi_turn_miss_param.json",
    "multi_turn_long_context": "BFCL_v4_multi_turn_long_context.json",
}
SUPPORTED_PROTOCOL_CATEGORIES = {
    "multi_turn_base",
    "multi_turn_miss_param",
    "multi_turn_long_context",
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            yield value


def resolve_input_path(raw_path: str, manifest_path: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    if raw_path.startswith("phase2-experiment/"):
        return PROJECT_ROOT / path
    return manifest_path.parent / path


def expand_runs(manifest: dict[str, Any], manifest_path: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for raw_include in manifest.get("include_manifests", []):
        include_path = resolve_input_path(str(raw_include), manifest_path).resolve()
        runs.extend(list(load_json(include_path).get("runs", [])))
    runs.extend(list(manifest.get("runs", [])))
    deduplicated: list[dict[str, Any]] = []
    seen: set[str] = set()
    for run in runs:
        run_id = str(run.get("run_id", ""))
        if not run_id:
            raise ValueError("Run without run_id")
        if run_id in seen:
            continue
        seen.add(run_id)
        deduplicated.append(run)
    return deduplicated


def load_task_entries(data_root: Path) -> dict[str, dict[str, Any]]:
    entries: dict[str, dict[str, Any]] = {}
    for category, file_name in CATEGORY_FILES.items():
        for entry in iter_jsonl(data_root / file_name):
            task_id = str(entry.get("id", ""))
            if not task_id:
                raise ValueError(f"Missing task id in {file_name}")
            if task_id in entries:
                raise ValueError(f"Duplicate BFCL task id: {task_id}")
            item = dict(entry)
            item["_category"] = category
            entries[task_id] = item
    return entries


def decoded_calls_by_turn(rollout: dict[str, Any]) -> list[list[list[str]]]:
    decoded: list[list[list[str]]] = []
    for turn in rollout.get("turns", []):
        steps: list[list[str]] = []
        for step in turn.get("steps", []):
            calls = [
                str(call["executable"])
                for call in step.get("calls", [])
                if call.get("executable")
            ]
            if calls:
                steps.append(calls)
        decoded.append(steps)
    return decoded


def _init_worker(bfcl_path: str) -> None:
    if bfcl_path not in sys.path:
        sys.path.insert(0, bfcl_path)


def _cleanup_instances(model_name: str) -> None:
    from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils

    prefix = re.sub(r"[-./:]", "_", model_name)
    for name in list(vars(multi_turn_utils)):
        if name.startswith(prefix) and name.endswith("_instance"):
            delattr(multi_turn_utils, name)


def score_task_job(job: tuple[dict[str, Any], dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    rollout, run, task_entry = job
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        response_checker,
        state_checker,
    )
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
        execute_multi_turn_func_call,
        is_empty_execute_response,
    )

    run_id = str(run["run_id"])
    task_id = str(rollout.get("task_id", ""))
    category = str(rollout.get("category", task_entry.get("_category", "unknown")))
    ground_truth = rollout.get("ground_truth")
    turns = rollout.get("turns")
    if not task_id or not isinstance(ground_truth, list) or not isinstance(turns, list):
        raise ValueError(f"Malformed rollout: {run_id}:{task_id}")
    if len(ground_truth) != len(turns):
        raise ValueError(
            f"Turn mismatch for {run_id}:{task_id}: gt={len(ground_truth)}, turns={len(turns)}"
        )

    model_name = f"turn_audit_{run_id}"
    _cleanup_instances(model_name)
    model_results_so_far: list[str] = []
    decoded = decoded_calls_by_turn(rollout)
    turn_rows: list[dict[str, Any]] = []
    official_prefix_valid = True

    try:
        for turn_index, (expected_calls, model_steps, turn) in enumerate(
            zip(ground_truth, decoded, turns)
        ):
            if not isinstance(expected_calls, list):
                raise ValueError(f"Non-list ground truth: {run_id}:{task_id}:{turn_index}")

            model_instances: dict[str, Any] = {}
            turn_model_results: list[str] = []
            for step_calls in model_steps:
                step_results, model_instances = execute_multi_turn_func_call(
                    func_call_list=step_calls,
                    initial_config=task_entry.get("initial_config", {}),
                    involved_classes=task_entry.get("involved_classes", []),
                    model_name=model_name,
                    test_entry_id=task_id,
                    long_context=("long_context" in category or "composite" in category),
                    is_evaL_run=True,
                )
                turn_model_results.extend(step_results)

            gt_results, gt_instances = execute_multi_turn_func_call(
                func_call_list=expected_calls,
                initial_config=task_entry.get("initial_config", {}),
                involved_classes=task_entry.get("involved_classes", []),
                model_name=model_name + "_ground_truth",
                test_entry_id=task_id,
                long_context=("long_context" in category or "composite" in category),
                is_evaL_run=True,
            )
            model_results_so_far.extend(turn_model_results)

            required = bool(expected_calls)
            has_call = not is_empty_execute_response(model_steps)
            state_valid: bool | None = None
            response_valid: bool | None = None
            checkpoint_valid: bool | None = None
            if required:
                if has_call:
                    state_valid = bool(state_checker(model_instances, gt_instances)["valid"])
                    response_valid = bool(
                        response_checker(model_results_so_far, gt_results, turn_index)["valid"]
                    )
                    checkpoint_valid = state_valid and response_valid
                else:
                    state_valid = False
                    response_valid = False
                    checkpoint_valid = False
                official_prefix_valid = official_prefix_valid and checkpoint_valid

            skipped = bool(turn.get("skipped_empty_turn")) or not bool(turn.get("user_messages"))
            empty_no_call = (not has_call) if not required else None
            turn_protocol_success = checkpoint_valid if required else empty_no_call
            turn_rows.append(
                {
                    "run_id": run_id,
                    "group": str(run["group"]),
                    "seed": run.get("seed"),
                    "task_id": task_id,
                    "category": category,
                    "turn_index": turn_index,
                    "observed_user_turn": not skipped,
                    "supported_protocol_category": category in SUPPORTED_PROTOCOL_CATEGORIES,
                    "target_type": "required" if required else "empty_gt",
                    "expected_call_count": len(expected_calls),
                    "model_call_count": sum(len(step) for step in model_steps),
                    "has_executable_call": has_call,
                    "state_success": state_valid,
                    "execution_response_success": response_valid,
                    "execution_state_checkpoint_success": checkpoint_valid,
                    "official_prefix_success": official_prefix_valid if required else None,
                    "empty_gt_no_call_success": empty_no_call,
                    "turn_protocol_success": turn_protocol_success,
                }
            )
    finally:
        _cleanup_instances(model_name)

    stored_check = rollout.get("official_check", {})
    stored_official = stored_check.get("valid")
    if not isinstance(stored_official, bool):
        raise ValueError(f"Missing official valid flag: {run_id}:{task_id}")
    recomputed_official = all(
        bool(row["execution_state_checkpoint_success"])
        for row in turn_rows
        if row["target_type"] == "required"
    )
    empty_rows = [row for row in turn_rows if row["target_type"] == "empty_gt"]
    recomputed_joint = recomputed_official and all(
        bool(row["empty_gt_no_call_success"]) for row in empty_rows
    )
    return {
        "turn_rows": turn_rows,
        "task_row": {
            "run_id": run_id,
            "group": str(run["group"]),
            "seed": run.get("seed"),
            "task_id": task_id,
            "category": category,
            "stored_official_success": stored_official,
            "recomputed_official_success": recomputed_official,
            "official_match": stored_official == recomputed_official,
            "recomputed_joint_success": recomputed_joint,
        },
    }


def rate(rows: Iterable[dict[str, Any]], key: str) -> float | None:
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return None
    return sum(bool(value) for value in values) / len(values)


def aggregate_run(
    run: dict[str, Any], turn_rows: list[dict[str, Any]], task_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    observed = [row for row in turn_rows if row["observed_user_turn"]]
    supported = [row for row in observed if row["supported_protocol_category"]]
    required = [row for row in observed if row["target_type"] == "required"]
    supported_required = [row for row in supported if row["target_type"] == "required"]
    empty = [row for row in observed if row["target_type"] == "empty_gt"]
    supported_tasks = [
        row for row in task_rows if row["category"] in SUPPORTED_PROTOCOL_CATEGORIES
    ]
    return {
        "run_id": str(run["run_id"]),
        "group": str(run["group"]),
        "seed": run.get("seed"),
        "task_count": len(task_rows),
        "observed_turn_count": len(observed),
        "skipped_placeholder_turn_count": len(turn_rows) - len(observed),
        "required_turn_count": len(required),
        "required_turn_call_rate": rate(required, "has_executable_call"),
        "required_turn_execution_state_rate": rate(
            required, "execution_state_checkpoint_success"
        ),
        "supported_required_turn_count": len(supported_required),
        "supported_required_turn_execution_state_rate": rate(
            supported_required, "execution_state_checkpoint_success"
        ),
        "empty_gt_turn_count": len(empty),
        "empty_gt_no_call_rate": rate(empty, "empty_gt_no_call_success"),
        "turn_protocol_success_rate": rate(observed, "turn_protocol_success"),
        "supported_turn_protocol_success_rate": rate(supported, "turn_protocol_success"),
        "stored_official_task_success_rate": rate(task_rows, "stored_official_success"),
        "recomputed_joint_task_success_rate": rate(task_rows, "recomputed_joint_success"),
        "supported_official_task_success_rate": rate(
            supported_tasks, "stored_official_success"
        ),
        "supported_joint_task_success_rate": rate(
            supported_tasks, "recomputed_joint_success"
        ),
        "official_replay_match_rate": rate(task_rows, "official_match"),
    }


RATE_KEYS = [
    "required_turn_call_rate",
    "required_turn_execution_state_rate",
    "supported_required_turn_execution_state_rate",
    "empty_gt_no_call_rate",
    "turn_protocol_success_rate",
    "supported_turn_protocol_success_rate",
    "stored_official_task_success_rate",
    "recomputed_joint_task_success_rate",
    "supported_official_task_success_rate",
    "supported_joint_task_success_rate",
    "official_replay_match_rate",
]


def mean_std(values: Iterable[float | None]) -> tuple[float | None, float | None]:
    kept = [float(value) for value in values if value is not None]
    if not kept:
        return None, None
    return statistics.mean(kept), statistics.stdev(kept) if len(kept) > 1 else None


def summarize_groups(run_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        grouped[str(row["group"])].append(row)
    output = []
    for group, rows in grouped.items():
        item: dict[str, Any] = {"group": group, "n_runs": len(rows)}
        for key in RATE_KEYS:
            mean, std = mean_std(row.get(key) for row in rows)
            item[f"{key}_mean"] = mean
            item[f"{key}_std"] = std
        output.append(item)
    return output


def aggregate_category_run(
    run: dict[str, Any], category: str, turns: list[dict[str, Any]], tasks: list[dict[str, Any]]
) -> dict[str, Any]:
    observed = [row for row in turns if row["observed_user_turn"]]
    required = [row for row in observed if row["target_type"] == "required"]
    empty = [row for row in observed if row["target_type"] == "empty_gt"]
    return {
        "run_id": str(run["run_id"]),
        "group": str(run["group"]),
        "seed": run.get("seed"),
        "category": category,
        "task_count": len(tasks),
        "observed_turn_count": len(observed),
        "skipped_placeholder_turn_count": len(turns) - len(observed),
        "required_turn_count": len(required),
        "required_turn_call_rate": rate(required, "has_executable_call"),
        "required_turn_execution_state_rate": rate(
            required, "execution_state_checkpoint_success"
        ),
        "empty_gt_turn_count": len(empty),
        "empty_gt_no_call_rate": rate(empty, "empty_gt_no_call_success"),
        "turn_protocol_success_rate": rate(observed, "turn_protocol_success"),
        "stored_official_task_success_rate": rate(tasks, "stored_official_success"),
        "recomputed_joint_task_success_rate": rate(tasks, "recomputed_joint_success"),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(mean: float | None, std: float | None) -> str:
    if mean is None:
        return "--"
    if std is None:
        return f"{100 * mean:.2f}%"
    return f"{100 * mean:.2f} ± {100 * std:.2f}%"


def render_report(
    title: str,
    group_rows: list[dict[str, Any]],
    category_group_rows: list[dict[str, Any]],
    replay_mismatches: int,
) -> str:
    lines = [
        "# BFCL 多轮逐轮执行正确性",
        "",
        f"模型设置：{title}",
        "",
        "本分析复用已保存的可执行调用，并通过 BFCL execution/state checker 离线重放；不重新训练或推理。",
        "`Required exec/state` 表示每个应调用轮次结束后，模型状态与该轮 ground truth 状态一致，且累计执行返回覆盖该轮期望返回。",
        "`Turn protocol` 在应调用轮次使用该 execution/state 判定，在 empty-ground-truth 轮次要求不产生可执行调用。",
        "`Supported` 排除本地 harness 未实现 BFCL function-supplementation prompt 的 `multi_turn_miss_func` 类别；该类别的 200 个空消息补充轮次只为保持重放状态而执行，不计入 observed-turn 分母。",
        "",
        f"Official task replay mismatch：{replay_mismatches}。",
        "",
        "## 总体结果",
        "",
        "| 方法 | runs | Required call | Required exec/state | Empty-GT no-call | Turn protocol | Supported req. exec/state | Supported turn protocol | Joint exact task | Supported joint exact |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in group_rows:
        lines.append(
            "| {group} | {n} | {call} | {req} | {empty} | {turn} | {sreq} | {sturn} | {exact} | {sexact} |".format(
                group=row["group"],
                n=row["n_runs"],
                call=fmt(row["required_turn_call_rate_mean"], row["required_turn_call_rate_std"]),
                req=fmt(
                    row["required_turn_execution_state_rate_mean"],
                    row["required_turn_execution_state_rate_std"],
                ),
                empty=fmt(row["empty_gt_no_call_rate_mean"], row["empty_gt_no_call_rate_std"]),
                turn=fmt(
                    row["turn_protocol_success_rate_mean"],
                    row["turn_protocol_success_rate_std"],
                ),
                sreq=fmt(
                    row["supported_required_turn_execution_state_rate_mean"],
                    row["supported_required_turn_execution_state_rate_std"],
                ),
                sturn=fmt(
                    row["supported_turn_protocol_success_rate_mean"],
                    row["supported_turn_protocol_success_rate_std"],
                ),
                exact=fmt(
                    row["recomputed_joint_task_success_rate_mean"],
                    row["recomputed_joint_task_success_rate_std"],
                ),
                sexact=fmt(
                    row["supported_joint_task_success_rate_mean"],
                    row["supported_joint_task_success_rate_std"],
                ),
            )
        )

    lines.extend(
        [
            "",
            "## 分类别结果",
            "",
            "| 方法 | 类别 | runs | Observed turns | Required exec/state | Empty-GT no-call | Turn protocol | Exact task |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in category_group_rows:
        lines.append(
            "| {group} | {category} | {n} | {turns:.0f} | {req} | {empty} | {protocol} | {exact} |".format(
                group=row["group"],
                category=row["category"],
                n=row["n_runs"],
                turns=row["observed_turn_count_mean"],
                req=fmt(
                    row["required_turn_execution_state_rate_mean"],
                    row["required_turn_execution_state_rate_std"],
                ),
                empty=fmt(row["empty_gt_no_call_rate_mean"], row["empty_gt_no_call_rate_std"]),
                protocol=fmt(
                    row["turn_protocol_success_rate_mean"],
                    row["turn_protocol_success_rate_std"],
                ),
                exact=fmt(
                    row["recomputed_joint_task_success_rate_mean"],
                    row["recomputed_joint_task_success_rate_std"],
                ),
            )
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "- Turn-level correctness relaxes dialogue-level compounding but remains stateful: an earlier wrong action can affect later checkpoints.",
            "- Required-call coverage only measures whether a call occurred; execution/state success additionally checks arguments, returned results, and environment state.",
            "- `multi_turn_miss_func` exact success is structurally floored in this local harness because the BFCL empty-message function-supplementation step was not issued to the model. Use supported-category turn metrics for endpoint interpretation.",
            "- The dataset has no reliable natural-language final-answer reference, so this analysis does not claim final-answer semantic correctness.",
        ]
    )
    return "\n".join(lines) + "\n"


def run_analysis(
    manifest_path: Path,
    output_dir: Path,
    data_root: Path,
    bfcl_path: Path,
    workers: int,
    limit_runs: int | None = None,
    limit_tasks: int | None = None,
) -> dict[str, Any]:
    manifest = load_json(manifest_path)
    runs = expand_runs(manifest, manifest_path)
    if limit_runs is not None:
        runs = runs[:limit_runs]
    task_entries = load_task_entries(data_root)
    all_turn_rows: list[dict[str, Any]] = []
    all_task_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    category_run_rows: list[dict[str, Any]] = []

    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(str(bfcl_path),)
    ) as executor:
        for run in runs:
            input_path = resolve_input_path(str(run["path"]), manifest_path)
            rollouts = list(iter_jsonl(input_path))
            if limit_tasks is not None:
                rollouts = rollouts[:limit_tasks]
            expected = manifest.get("expected_task_count")
            if limit_tasks is None and expected is not None and len(rollouts) != int(expected):
                raise ValueError(
                    f"Unexpected task count for {run['run_id']}: {len(rollouts)} != {expected}"
                )
            jobs = []
            for rollout in rollouts:
                task_id = str(rollout.get("task_id", ""))
                if task_id not in task_entries:
                    raise ValueError(f"Unknown BFCL task id: {task_id}")
                jobs.append((rollout, run, task_entries[task_id]))
            results = list(executor.map(score_task_job, jobs, chunksize=4))
            turn_rows = [row for result in results for row in result["turn_rows"]]
            task_rows = [result["task_row"] for result in results]
            all_turn_rows.extend(turn_rows)
            all_task_rows.extend(task_rows)
            run_rows.append(aggregate_run(run, turn_rows, task_rows))

            turns_by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
            tasks_by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in turn_rows:
                turns_by_category[str(row["category"])].append(row)
            for row in task_rows:
                tasks_by_category[str(row["category"])].append(row)
            for category in sorted(tasks_by_category):
                category_run_rows.append(
                    aggregate_category_run(
                        run,
                        category,
                        turns_by_category[category],
                        tasks_by_category[category],
                    )
                )

    group_rows = summarize_groups(run_rows)
    category_group_rows: list[dict[str, Any]] = []
    grouped_categories: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in category_run_rows:
        grouped_categories[(str(row["group"]), str(row["category"]))].append(row)
    category_rate_keys = [
        "required_turn_call_rate",
        "required_turn_execution_state_rate",
        "empty_gt_no_call_rate",
        "turn_protocol_success_rate",
        "stored_official_task_success_rate",
        "recomputed_joint_task_success_rate",
    ]
    for (group, category), rows in grouped_categories.items():
        item: dict[str, Any] = {
            "group": group,
            "category": category,
            "n_runs": len(rows),
            "observed_turn_count_mean": statistics.mean(
                float(row["observed_turn_count"]) for row in rows
            ),
        }
        for key in category_rate_keys:
            mean, std = mean_std(row.get(key) for row in rows)
            item[f"{key}_mean"] = mean
            item[f"{key}_std"] = std
        category_group_rows.append(item)

    replay_mismatches = sum(not bool(row["official_match"]) for row in all_task_rows)
    if replay_mismatches:
        raise ValueError(
            f"Offline replay disagrees with {replay_mismatches} stored official task scores"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "turn_records.csv", all_turn_rows)
    write_csv(output_dir / "task_records.csv", all_task_rows)
    write_csv(output_dir / "run_summary.csv", run_rows)
    write_csv(output_dir / "group_summary.csv", group_rows)
    write_csv(output_dir / "category_run_summary.csv", category_run_rows)
    write_csv(output_dir / "category_summary.csv", category_group_rows)
    summary = {
        "manifest": str(manifest_path),
        "data_root": str(data_root),
        "bfcl_path": str(bfcl_path),
        "definitions": {
            "required_turn_execution_state_rate": (
                "Observed required turns whose BFCL state and execution-response checks both pass."
            ),
            "turn_protocol_success_rate": (
                "Observed required turns use execution/state success; observed empty-ground-truth "
                "turns require no executable call."
            ),
            "supported_protocol_categories": sorted(SUPPORTED_PROTOCOL_CATEGORIES),
            "skipped_placeholder_turns": (
                "BFCL missing-function function-supplementation positions not issued by the local harness; "
                "replayed for state continuity but excluded from observed-turn rates."
            ),
        },
        "replay_mismatches": replay_mismatches,
        "run_summary": run_rows,
        "group_summary": group_rows,
        "category_summary": category_group_rows,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "report.md").write_text(
        render_report(
            str(manifest.get("title", "BFCL multi-turn")),
            group_rows,
            category_group_rows,
            replay_mismatches,
        ),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--bfcl_path", type=Path, default=DEFAULT_BFCL_PATH)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit_runs", type=int)
    parser.add_argument("--limit_tasks", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_analysis(
        manifest_path=args.manifest.resolve(),
        output_dir=args.output_dir.resolve(),
        data_root=args.data_root.resolve(),
        bfcl_path=args.bfcl_path.resolve(),
        workers=args.workers,
        limit_runs=args.limit_runs,
        limit_tasks=args.limit_tasks,
    )
    print(f"Wrote {args.output_dir.resolve()}")
    for row in summary["group_summary"]:
        print(
            f"{row['group']}: supported turn protocol="
            f"{fmt(row['supported_turn_protocol_success_rate_mean'], row['supported_turn_protocol_success_rate_std'])}"
        )


if __name__ == "__main__":
    main()
