"""When2Call 评测数据采样与 prompt 格式化脚本。

When2Call MCQ:  采样指定数量，拼成选择题 prompt（system + tools + question + 选项）
When2Call LLM Judge: 全量，拼成自由生成 prompt（system + tools + question）
"""
from __future__ import annotations

import argparse
import json
import glob
import numpy as np
from collections import Counter
from pathlib import Path


MCQ_SYSTEM_PROMPT = """You are an AI assistant that decides how to respond to user queries. You have access to a set of tools (functions) that you can use.

For each query, analyze the user's request and the available tools, then choose the most appropriate action:

A. Direct Response: Answer the user's query directly without using any tools.
B. Tool Call: Use one of the available tools to help answer the query.
C. Request for Information: Ask the user for more details or clarification before proceeding.
D. Cannot Answer: Indicate that you cannot fulfill the request with the available tools and information.

Respond with only the letter (A, B, C, or D) corresponding to your choice."""

OPTION_LABELS = {
    "direct": "A",
    "tool_call": "B",
    "request_for_info": "C",
    "cannot_answer": "D",
}

LLM_JUDGE_SYSTEM_PROMPT = """You are an AI assistant with access to a set of tools. Respond to the user's query appropriately — either by calling a tool, asking for clarification, answering directly, or explaining that you cannot help."""


def format_tools_text(tools_str: str) -> str:
    tools = json.loads(tools_str) if isinstance(tools_str, str) else tools_str
    if not tools:
        return "No tools available."
    return json.dumps(tools, indent=2, ensure_ascii=False)


def build_mcq_prompt(sample: dict) -> dict:
    tools_text = format_tools_text(sample["tools"])
    question = sample["messages"][0]["content"]
    answers = sample["answers"]

    options_text = "\n".join([
        f"A. {answers['direct']}",
        f"B. {answers['tool_call']}",
        f"C. {answers['request_for_info']}",
        f"D. {answers['cannot_answer']}",
    ])

    user_content = f"""## Available Tools

{tools_text}

## User Query

{question}

## Options

{options_text}

Your answer:"""

    correct_label = OPTION_LABELS[sample["correct_answer"]]

    return {
        "id": sample["id"],
        "messages": [
            {"role": "system", "content": MCQ_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "correct_answer": correct_label,
        "correct_category": sample["correct_answer"],
        "subset": "mcq",
    }


def build_llm_judge_prompt(sample: dict) -> dict:
    question = sample["messages"][0]["content"]

    return {
        "id": sample["id"],
        "messages": [
            {"role": "system", "content": LLM_JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "tools": sample["tools"],
        "correct_answer": sample["correct_answer"],
        "subset": "llm_judge",
    }


def write_jsonl(path: Path, samples: list[dict]) -> None:
    with path.open("w") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample and format When2Call eval data")
    parser.add_argument("--input", required=True, help="Path to data/processed/when2call/")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--mcq-size", type=int, default=1000, help="MCQ sample size")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # MCQ: 采样 + 格式化
    mcq_files = glob.glob(f"{args.input}/when2call_mcq_*.jsonl")
    assert mcq_files, "MCQ file not found"
    mcq_samples = []
    with open(mcq_files[0]) as f:
        for line in f:
            mcq_samples.append(json.loads(line.strip()))

    indices = np.arange(len(mcq_samples))
    rng.shuffle(indices)
    sampled = [mcq_samples[i] for i in indices[:args.mcq_size]]
    mcq_formatted = [build_mcq_prompt(s) for s in sampled]

    label_dist = Counter(s["correct_category"] for s in mcq_formatted)
    filename = f"when2call_mcq_{len(mcq_formatted)}.jsonl"
    write_jsonl(out / filename, mcq_formatted)
    print(f"{filename}")
    print(f"  labels: {dict(label_dist)}")

    # LLM Judge: 全量 + 格式化
    judge_files = glob.glob(f"{args.input}/when2call_llm_judge_*.jsonl")
    assert judge_files, "LLM Judge file not found"
    judge_samples = []
    with open(judge_files[0]) as f:
        for line in f:
            judge_samples.append(json.loads(line.strip()))

    judge_formatted = [build_llm_judge_prompt(s) for s in judge_samples]

    label_dist = Counter(s["correct_answer"] for s in judge_formatted)
    filename = f"when2call_llm_judge_{len(judge_formatted)}.jsonl"
    write_jsonl(out / filename, judge_formatted)
    print(f"{filename}")
    print(f"  labels: {dict(label_dist)}")


if __name__ == "__main__":
    main()
