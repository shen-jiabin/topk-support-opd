"""Data loading helpers for BFCL v4 multi-turn rollout diagnostics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


MULTI_TURN_FILES = {
    "multi_turn_base": "BFCL_v4_multi_turn_base.json",
    "multi_turn_miss_func": "BFCL_v4_multi_turn_miss_func.json",
    "multi_turn_miss_param": "BFCL_v4_multi_turn_miss_param.json",
    "multi_turn_long_context": "BFCL_v4_multi_turn_long_context.json",
}


@dataclass
class BFCLTask:
    task_id: str
    category: str
    raw: dict[str, Any]
    question_turns: list[list[dict[str, str]]]
    initial_config: dict[str, Any]
    path: list[str]
    involved_classes: list[str]
    excluded_function: list[str]
    missed_function: dict[str, list[str]]
    ground_truth: list[Any] | None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL in {path}:{line_no}: {exc}") from exc
    return records


def load_ground_truth(raw_dir: Path, file_name: str) -> dict[str, Any]:
    path = raw_dir / "possible_answer" / file_name
    if not path.exists():
        raise FileNotFoundError(f"Missing BFCL ground truth file: {path}")
    records = read_jsonl(path)
    return {str(record["id"]): record.get("ground_truth") for record in records}


def load_function_docs(raw_dir: Path) -> dict[str, dict[str, Any]]:
    doc_dir = raw_dir / "multi_turn_func_doc"
    if not doc_dir.exists():
        raise FileNotFoundError(f"Missing BFCL function docs directory: {doc_dir}")

    docs: dict[str, dict[str, Any]] = {}
    for path in sorted(doc_dir.glob("*.json")):
        for record in read_jsonl(path):
            name = record.get("name")
            if not name:
                continue
            docs[str(name)] = record
    if not docs:
        raise ValueError(f"No function docs loaded from {doc_dir}")
    return docs


def load_tasks(
    raw_dir: Path,
    categories: Iterable[str] | None = None,
    limit: int | None = None,
    limit_per_category: int | None = None,
) -> list[BFCLTask]:
    selected = list(categories) if categories else list(MULTI_TURN_FILES)
    unknown = [category for category in selected if category not in MULTI_TURN_FILES]
    if unknown:
        known = ", ".join(sorted(MULTI_TURN_FILES))
        raise ValueError(f"Unknown categories {unknown}; known categories: {known}")

    tasks: list[BFCLTask] = []
    for category in selected:
        file_name = MULTI_TURN_FILES[category]
        data_path = raw_dir / file_name
        if not data_path.exists():
            raise FileNotFoundError(f"Missing BFCL data file: {data_path}")
        ground_truth = load_ground_truth(raw_dir, file_name)
        category_count = 0
        for record in read_jsonl(data_path):
            task_id = str(record["id"])
            tasks.append(
                BFCLTask(
                    task_id=task_id,
                    category=category,
                    raw=record,
                    question_turns=record.get("question", []),
                    initial_config=record.get("initial_config", {}),
                    path=list(record.get("path", [])),
                    involved_classes=list(record.get("involved_classes", [])),
                    excluded_function=list(record.get("excluded_function", [])),
                    missed_function=dict(record.get("missed_function", {})),
                    ground_truth=ground_truth.get(task_id),
                )
            )
            category_count += 1
            if limit is not None and len(tasks) >= limit:
                return tasks
            if limit_per_category is not None and category_count >= limit_per_category:
                break
    return tasks


def allowed_tool_names_for_turn(task: BFCLTask, turn_index: int) -> set[str]:
    names = {path_item.rsplit(".", 1)[-1] for path_item in task.path}
    names.difference_update(task.excluded_function)

    missed = set(task.missed_function.get(str(turn_index), []))
    missed.update(task.missed_function.get(str(turn_index + 1), []))
    names.difference_update(missed)
    return names


def tool_docs_for_turn(
    task: BFCLTask,
    all_docs: dict[str, dict[str, Any]],
    turn_index: int,
) -> list[dict[str, Any]]:
    names = allowed_tool_names_for_turn(task, turn_index)
    docs = []
    for name in sorted(names):
        doc = all_docs.get(name)
        if doc is not None:
            docs.append({"type": "function", "function": doc})
    return docs
