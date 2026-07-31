"""Prepare test data for ms-swift inference.

Reads sampled test data, extracts ground truth from the last message where needed,
and writes inference-ready JSONL files to data/sampled/test_infer/.

Usage:
    python scripts/data_pipeline/build_inference_inputs.py
"""
import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data" / "sampled"


def prepare_glaive_first_decision(input_path: Path, output_path: Path):
    """Convert first-decision test set to inference format.

    Truncates each conversation to [system, first_user] and stores
    the first action as ground_truth.
    """
    from collections import Counter

    records = []
    with open(input_path) as f:
        for line in f:
            d = json.loads(line)
            messages = d["messages"]

            system_msg = None
            first_user_msg = None
            first_action = None

            for msg in messages:
                if msg["role"] == "system" and system_msg is None:
                    system_msg = msg
                elif msg["role"] == "user" and first_user_msg is None:
                    first_user_msg = msg
                elif first_user_msg and msg["role"] in ("assistant", "tool_call"):
                    first_action = msg
                    break

            if not first_user_msg or not first_action:
                continue

            trunc_messages = []
            if system_msg:
                trunc_messages.append(system_msg)
            trunc_messages.append(first_user_msg)

            record = stringify_nested_fields({
                "messages": trunc_messages,
                "tools": d.get("tools"),
                "ground_truth": first_action["content"],
                "decision_label": d["decision_label"],
                "sub_category": d["sub_category"],
                "type": d.get("type", ""),
            })
            records.append(record)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    label_counts = Counter(r["decision_label"] for r in records)
    sub_counts = Counter(r["sub_category"] for r in records)
    print(f"  {input_path.name} -> {output_path.name}: {len(records)} samples")
    print(f"     Decision: {dict(label_counts)}")
    print(f"     Sub-category: {dict(sub_counts)}")


def stringify_nested_fields(record: dict) -> dict:
    """Ensure complex nested fields are stored as JSON strings.

    HF datasets/Arrow infers schema from JSONL and fails when nested objects
    have inconsistent types across rows. Serializing to string avoids this.
    """
    for key in ("tools", "ground_truth"):
        if key in record and not isinstance(record[key], str):
            record[key] = json.dumps(record[key], ensure_ascii=False)
    return record


def copy_dataset(input_path: Path, output_path: Path):
    """Copy dataset with nested fields serialized as strings.

    Filters out samples with multiple system messages (data quality issue
    from BFCL preprocessing — duplicate system prompts).
    """
    records = []
    filtered = 0
    with open(input_path) as f:
        for line in f:
            d = stringify_nested_fields(json.loads(line))
            sys_count = sum(1 for m in d["messages"] if m["role"] == "system")
            if sys_count > 1:
                filtered += 1
                continue
            records.append(d)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    msg = f"  {input_path.name} -> {output_path.name}: {len(records)} samples"
    if filtered:
        msg += f" (filtered {filtered} with duplicate system prompts)"
    print(msg)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT, help="Root directory containing sampled test data.")
    parser.add_argument("--test-dir", type=Path, default=None, help="Input test directory. Defaults to <data-root>/test.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory. Defaults to <data-root>/test_infer.")
    return parser.parse_args()


def main():
    args = parse_args()
    test_dir = args.test_dir or args.data_root / "test"
    output_dir = args.output_dir or args.data_root / "test_infer"

    print("Preparing inference data...")
    print(f"  Source: {test_dir}")
    print(f"  Output: {output_dir}")
    print()

    # APIGen-MT
    print("[APIGen-MT]")
    apigen_dir = test_dir / "apigen_mt"
    if apigen_dir.exists():
        for ap_file in sorted(apigen_dir.glob("decision_points_*.jsonl")):
            parts = ap_file.stem.split("_")
            if parts[-1].isdigit():
                parts = parts[:-1]
            out_name = "apigen_mt_" + "_".join(parts) + ".jsonl"
            copy_dataset(ap_file, output_dir / out_name)

    # When2Call
    print("\n[When2Call]")
    w2c_dir = test_dir / "when2call"
    copy_dataset(
        w2c_dir / "when2call_mcq_1000.jsonl",
        output_dir / "when2call_mcq.jsonl",
    )
    copy_dataset(
        w2c_dir / "when2call_llm_judge_300.jsonl",
        output_dir / "when2call_llm_judge.jsonl",
    )

    # BFCL
    print("\n[BFCL]")
    bfcl_dir = test_dir / "bfcl"
    for bfcl_file in sorted(bfcl_dir.glob("bfcl_*.jsonl")):
        parts = bfcl_file.stem.split("_")
        if parts[-1].isdigit():
            parts = parts[:-1]
        out_name = "_".join(parts) + ".jsonl"
        copy_dataset(bfcl_file, output_dir / out_name)

    print(f"\nDone. All inference data written to {output_dir}")


if __name__ == "__main__":
    main()
