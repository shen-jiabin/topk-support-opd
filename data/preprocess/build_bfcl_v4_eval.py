"""BFCL v4 评测数据 prompt 格式化脚本。

全量保留，格式化为 system + tools + question prompt，输出到 test 和 test_infer。
- test/bfcl_v4/: 含 ground_truth 的完整数据（用于离线评测对比）
- test_infer/: 仅推理 prompt（用于模型推理）
"""
from __future__ import annotations

import argparse
import json
import glob
from pathlib import Path


SYSTEM_PROMPT = "You are a helpful assistant with access to the following tools. Use them if required."

IRRELEVANCE_SUBSETS = {"irrelevance", "live_irrelevance"}


def _normalize_messages(messages: list[dict]) -> list[dict]:
    """Normalize messages for swift compatibility.

    - Merge all system messages into the first one
    - Merge consecutive same-role messages
    - Ensure conversation starts with system, then alternates user/assistant
    """
    if not messages:
        return []

    system_parts = []
    non_system = []
    for msg in messages:
        if msg["role"] == "system":
            system_parts.append(msg["content"])
        else:
            non_system.append(msg)

    merged_system = "\n\n".join(system_parts) if system_parts else ""

    normalized = []
    for msg in non_system:
        if normalized and normalized[-1]["role"] == msg["role"]:
            normalized[-1]["content"] += "\n" + msg["content"]
        else:
            normalized.append({"role": msg["role"], "content": msg["content"]})

    if not normalized or normalized[0]["role"] != "user":
        normalized.insert(0, {"role": "user", "content": ""})

    result = []
    if merged_system:
        result.append({"role": "system", "content": merged_system})
    result.extend(normalized)
    return result


def build_bfcl_infer_prompt(sample: dict) -> dict:
    raw_messages = sample["messages"]

    has_system = any(m["role"] == "system" for m in raw_messages)
    if has_system:
        combined = [{"role": "system", "content": SYSTEM_PROMPT}, *raw_messages]
    else:
        combined = [{"role": "system", "content": SYSTEM_PROMPT}, *raw_messages]

    messages = _normalize_messages(combined)

    result = {
        "id": sample["id"],
        "messages": messages,
        "tools": sample["tools"],
        "subset": sample["subset"],
    }
    if "ground_truth" in sample:
        result["ground_truth"] = json.dumps(sample["ground_truth"], ensure_ascii=False)
    if sample["subset"] in IRRELEVANCE_SUBSETS:
        result["expected_action"] = "refuse"
    return result


def write_jsonl(path: Path, samples: list[dict]) -> None:
    with path.open("w") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Format BFCL v4 eval data for inference")
    parser.add_argument("--input", required=True, help="Path to data/processed/bfcl_v4/")
    parser.add_argument("--test-dir", required=True, help="Output: data/sampled/test/bfcl_v4/")
    parser.add_argument("--infer-dir", required=True, help="Output: data/sampled/test_infer/")
    args = parser.parse_args()

    test_dir = Path(args.test_dir)
    infer_dir = Path(args.infer_dir)
    test_dir.mkdir(parents=True, exist_ok=True)
    infer_dir.mkdir(parents=True, exist_ok=True)

    bfcl_files = sorted(glob.glob(f"{args.input}/bfcl_*.jsonl"))
    assert bfcl_files, f"No BFCL files found in {args.input}"

    total = 0
    for filepath in bfcl_files:
        samples = []
        with open(filepath) as f:
            for line in f:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))

        formatted = [build_bfcl_infer_prompt(s) for s in samples]
        subset_name = formatted[0]["subset"] if formatted else "unknown"

        # test dir: 保留完整文件（含 ground_truth）
        test_filename = f"bfcl_{subset_name}_{len(formatted)}.jsonl"
        write_jsonl(test_dir / test_filename, formatted)

        # infer dir: 合并为单文件方便推理
        infer_filename = f"bfcl_{subset_name}.jsonl"
        write_jsonl(infer_dir / infer_filename, formatted)

        print(f"  {subset_name}: {len(formatted)} samples")
        total += len(formatted)

    print(f"Total: {total} samples across {len(bfcl_files)} subsets")


if __name__ == "__main__":
    main()
