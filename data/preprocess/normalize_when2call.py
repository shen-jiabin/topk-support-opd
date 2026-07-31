"""When2Call 评测数据预处理脚本。

将 When2Call 的 MCQ 和 LLM Judge 评测集格式化为统一的 messages + tools 结构，
保留 ground truth 和候选答案以便评测时对比。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


FILES = {
    "mcq": "when2call_test_mcq.jsonl",
    "llm_judge": "when2call_test_llm_judge.jsonl",
}


def process_when2call(raw_dir: str, out_dir: str) -> None:
    raw = Path(raw_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    test_dir = raw / "test"

    for subset_name, filename in FILES.items():
        src_path = test_dir / filename
        if not src_path.exists():
            print(f"  [skip] {src_path} not found")
            continue

        samples: list[dict] = []
        label_dist: Counter[str] = Counter()

        with src_path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)

                tools_raw = item.get("tools", [])
                tools_parsed = []
                for t in tools_raw:
                    if isinstance(t, str):
                        tools_parsed.append(json.loads(t))
                    else:
                        tools_parsed.append(t)
                tools_str = json.dumps(tools_parsed, ensure_ascii=False)

                messages = [{"role": "user", "content": item["question"]}]

                sample: dict[str, Any] = {
                    "id": item["uuid"],
                    "messages": messages,
                    "tools": tools_str,
                    "subset": subset_name,
                    "correct_answer": item["correct_answer"],
                    "answers": item["answers"],
                }
                samples.append(sample)
                label_dist[item["correct_answer"]] += 1

        out_path = out / f"when2call_{subset_name}_{len(samples)}.jsonl"
        with out_path.open("w") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"when2call_{subset_name}.jsonl: {len(samples)} samples, labels: {dict(label_dist)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess When2Call evaluation dataset")
    parser.add_argument("--input", required=True, help="Path to data/raw/when2call/")
    parser.add_argument("--output-dir", required=True, help="Path to data/processed/when2call/")
    args = parser.parse_args()

    process_when2call(args.input, args.output_dir)


if __name__ == "__main__":
    main()
