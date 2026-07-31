"""BFCL v4 评测数据预处理脚本。

将 BFCL v4 的 7 个子集格式化为统一的 messages + tools 结构，
保留 ground truth 以便评测时对比。

子集:
- simple_python (399): 单函数调用
- multiple (199): 多函数选一
- parallel (199): 并行调用
- live_simple (257): 真实API单调用
- live_multiple (1052): 真实API多选
- irrelevance (239): 给了工具但不该调（合成）
- live_irrelevance (884): 给了真实API但不该调
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SUBSETS = [
    "simple_python",
    "multiple",
    "parallel",
    "live_simple",
    "live_multiple",
    "irrelevance",
    "live_irrelevance",
]


def _parse_bfcl_question(question: list) -> list[dict]:
    """BFCL question 是 list[list[dict]]，取第一个对话。"""
    if not question:
        return []
    conv = question[0]
    if isinstance(conv, list):
        return conv
    return [conv]


def process_bfcl_v4(raw_dir: str, out_dir: str) -> None:
    raw = Path(raw_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    answer_dir = raw / "possible_answer"

    for subset in SUBSETS:
        src_path = raw / f"BFCL_v4_{subset}.json"
        if not src_path.exists():
            print(f"  [skip] {src_path} not found")
            continue

        answers: dict[str, Any] = {}
        ans_path = answer_dir / f"BFCL_v4_{subset}.json"
        if ans_path.exists():
            with ans_path.open() as f:
                for line in f:
                    line = line.strip()
                    if line:
                        d = json.loads(line)
                        answers[d["id"]] = d.get("ground_truth")

        samples: list[dict] = []
        with src_path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)

                messages = _parse_bfcl_question(item["question"])
                tools = item.get("function", [])
                tools_str = json.dumps(tools, ensure_ascii=False)
                ground_truth = answers.get(item["id"])

                sample: dict[str, Any] = {
                    "id": item["id"],
                    "messages": messages,
                    "tools": tools_str,
                    "subset": subset,
                }
                if ground_truth is not None:
                    sample["ground_truth"] = ground_truth
                samples.append(sample)

        out_path = out / f"bfcl_{subset}_{len(samples)}.jsonl"
        with out_path.open("w") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"  bfcl_{subset}: {len(samples)} samples -> {out_path.name}")

    print("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess BFCL v4 evaluation dataset")
    parser.add_argument("--input", required=True, help="Path to data/raw/bfcl_v4/")
    parser.add_argument("--output-dir", required=True, help="Path to data/processed/bfcl_v4/")
    args = parser.parse_args()

    process_bfcl_v4(args.input, args.output_dir)


if __name__ == "__main__":
    main()
