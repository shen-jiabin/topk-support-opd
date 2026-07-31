"""Preprocess APIGen-MT 5K dataset.

Reads raw JSON, normalizes role names, and writes one JSONL record per conversation.

Role mapping:
  human -> user
  gpt -> assistant
  function_call -> tool_call
  observation -> tool_response

Usage:
    python scripts/data_pipeline/normalize_apigen_mt.py
"""
import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "apigen_mt" / "apigen-mt_5k.json"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "apigen_mt"

ROLE_MAP = {
    "human": "user",
    "gpt": "assistant",
    "function_call": "tool_call",
    "observation": "tool_response",
}


def preprocess(raw_path: Path, output_dir: Path) -> None:
    with open(raw_path) as f:
        data = json.load(f)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"conversations_{len(data)}.jsonl"

    role_counter = Counter()
    turn_counts = []
    domain_counter = Counter()

    with open(output_path, "w") as out:
        for idx, item in enumerate(data):
            messages = []
            for turn in item["conversations"]:
                role = ROLE_MAP.get(turn["from"], turn["from"])
                role_counter[role] += 1

                content = turn["value"]
                if role == "tool_call":
                    try:
                        parsed = json.loads(content)
                        content = json.dumps(parsed, ensure_ascii=False)
                    except (json.JSONDecodeError, TypeError):
                        pass

                messages.append({"role": role, "content": content})

            system = item.get("system", "")
            if system:
                messages.insert(0, {"role": "system", "content": system})

            tools = item.get("tools", [])
            tools_str = json.dumps(tools, ensure_ascii=False) if isinstance(tools, list) else tools

            domain = "airline" if "Airline" in system else "retail" if "retail" in system.lower() or "Retail" in system else "other"
            domain_counter[domain] += 1
            turn_counts.append(len(messages))

            record = {
                "messages": messages,
                "tools": tools_str,
                "domain": domain,
                "idx": idx,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Preprocessed {len(data)} conversations -> {output_path}")
    print(f"  Roles: {dict(role_counter)}")
    print(f"  Domains: {dict(domain_counter)}")
    print(f"  Turns: min={min(turn_counts)}, max={max(turn_counts)}, mean={sum(turn_counts)/len(turn_counts):.1f}")


if __name__ == "__main__":
    preprocess(RAW_PATH, OUTPUT_DIR)
