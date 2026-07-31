"""Sample APIGen-MT train/val/test splits.

Conversation-level split → train/val generate sft_conv × 3 + gkd × 2;
test generates decision-point evaluation samples.

Sampling:
  Train: 3500 conversations → sft_conv × 3 (shared) + gkd × 2
  Val:   500 conversations → same format
  Test:  1000 conversations → decision points by bucket

Turn balancing (train/val):
  Count tool_call and assistant turns, take min, downsample the larger set.
  sft_conv and gkd use the same selected turns.

Usage:
    python scripts/data_pipeline/build_apigen_mt_splits.py
    python scripts/data_pipeline/build_apigen_mt_splits.py --train-size 3500 --val-size 500 --test-size 1000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import numpy as np
import re
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "apigen_mt" / "conversations_5000.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "data" / "sampled"
VALID_TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
OPENAI_TOOL_CALL_RE = re.compile(r'\[\s*\{\s*"id"\s*:\s*"call_', re.S)


def write_jsonl(path: Path, samples: list[dict]) -> None:
    with path.open("w") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def sample_indices(indices: list[int], n: int, rng: np.random.RandomState) -> list[int]:
    arr = np.array(indices)
    rng.shuffle(arr)
    return arr[:n].tolist()


def parse_json_maybe(value):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def normalize_tools_for_qwen35_disk(tools: str) -> str:
    """Store tools in the same wrapped function schema used by v8 training data."""
    parsed_tools = parse_json_maybe(tools)
    if not isinstance(parsed_tools, list):
        return tools

    wrapped_tools = []
    for tool in parsed_tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            wrapped_tools.append(tool)
        else:
            wrapped_tools.append({"type": "function", "function": tool})
    return json.dumps(wrapped_tools, ensure_ascii=False)


def normalize_tool_call_message(message: dict) -> dict:
    """Normalize historical tool_call content to JSON with dict arguments."""
    if message.get("role") != "tool_call":
        return dict(message)

    tool_call = parse_json_maybe(message.get("content") or "")
    if not isinstance(tool_call, dict):
        return dict(message)

    arguments = parse_json_maybe(tool_call.get("arguments") or {})
    if not isinstance(arguments, dict):
        arguments = {}
    tool_call["arguments"] = arguments
    return {**message, "content": json.dumps(tool_call, ensure_ascii=False)}


def normalize_context_messages(messages: list[dict]) -> list[dict]:
    return [normalize_tool_call_message(message) for message in messages]


def format_tool_call_xml(content: str) -> str:
    """Render APIGen tool_call JSON as Qwen3.5 native tool-call text."""
    tool_call = parse_json_maybe(content)
    if not isinstance(tool_call, dict):
        return ""

    name = tool_call.get("name", "")
    if not isinstance(name, str) or not VALID_TOOL_NAME_RE.match(name):
        return ""

    arguments = parse_json_maybe(tool_call.get("arguments") or {})
    if not isinstance(arguments, dict):
        arguments = {}

    parts = [f"<tool_call>\n<function={name}>\n"]
    for arg_name, arg_value in arguments.items():
        if isinstance(arg_value, (dict, list)):
            arg_value = json.dumps(arg_value, ensure_ascii=False)
        else:
            arg_value = str(arg_value)
        parts.append(f"<parameter={arg_name}>\n{arg_value}\n</parameter>\n")
    parts.append("</function>\n</tool_call>")
    return "".join(parts)


def is_dirty_response_target(content: str) -> bool:
    """Detect assistant responses that accidentally include tool-call payloads."""
    return (
        "<tool_call>" in content
        or "</tool_call>" in content
        or bool(OPENAI_TOOL_CALL_RE.search(content))
        or '"type":"function"' in content
        or '"type": "function"' in content
    )


# ---------------------------------------------------------------------------
# Train / Val generation
# ---------------------------------------------------------------------------

def collect_turn_indices(
    conv_indices: list[int],
    conversations: list[dict],
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    tc_turns: list[tuple[int, int]] = []
    rp_turns: list[tuple[int, int]] = []
    for ci in conv_indices:
        messages = conversations[ci]["messages"]
        for mi, msg in enumerate(messages):
            if msg["role"] == "tool_call":
                tc_turns.append((ci, mi))
            elif msg["role"] == "assistant":
                rp_turns.append((ci, mi))
    return tc_turns, rp_turns


def balance_turns(
    tc_turns: list[tuple[int, int]],
    rp_turns: list[tuple[int, int]],
    rng: np.random.RandomState,
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    n_tc = len(tc_turns)
    n_rp = len(rp_turns)
    base = min(n_tc, n_rp)
    if n_tc > base:
        sampled = sample_indices(list(range(n_tc)), base, rng)
        return {tc_turns[i] for i in sampled}, set(rp_turns)
    elif n_rp > base:
        sampled = sample_indices(list(range(n_rp)), base, rng)
        return set(tc_turns), {rp_turns[i] for i in sampled}
    return set(tc_turns), set(rp_turns)


def build_sft_conv(
    messages: list[dict],
    tools: str,
    domain: str,
    active_turns: set[int],
) -> tuple[dict, dict, dict]:
    tc_msgs = []
    rp_msgs = []
    all_msgs = []
    for mi, msg in enumerate(messages):
        role = msg["role"]
        if role in ("assistant", "tool_call"):
            is_active = mi in active_turns
            is_tc = role == "tool_call"
            tc_msgs.append({**msg, "loss": is_active and is_tc})
            rp_msgs.append({**msg, "loss": is_active and not is_tc})
            all_msgs.append({**msg, "loss": is_active})
        else:
            tc_msgs.append(msg)
            rp_msgs.append(msg)
            all_msgs.append(msg)
    common = {"tools": tools, "domain": domain}
    return (
        {"messages": tc_msgs, **common},
        {"messages": rp_msgs, **common},
        {"messages": all_msgs, **common},
    )


def build_gkd(
    messages: list[dict],
    tools: str,
    domain: str,
    active_turns: set[int],
) -> list[dict]:
    samples = []
    for mi, msg in enumerate(messages):
        if msg["role"] not in ("assistant", "tool_call"):
            continue
        if mi not in active_turns:
            continue
        context = normalize_context_messages(messages[:mi])
        if msg["role"] == "tool_call":
            # Megatron GKD expects the final response role to be assistant, so
            # pre-render tool calls into Qwen3.5's native XML target format.
            rendered_tool_call = format_tool_call_xml(msg["content"])
            if not rendered_tool_call:
                continue
            target = {"role": "assistant", "content": rendered_tool_call}
            teacher_tag = "tool_call"
        else:
            if is_dirty_response_target(msg["content"]):
                continue
            target = {"role": "assistant", "content": msg["content"]}
            teacher_tag = "response"
        context.append(target)
        samples.append({"messages": context, "tools": tools, "teacher_tag": teacher_tag})
    return samples


def generate_train_val(
    split_name: str,
    conv_indices: list[int],
    conversations: list[dict],
    out_dir: Path,
    rng: np.random.RandomState,
) -> None:
    split_dir = out_dir / split_name / "apigen_mt"
    split_dir.mkdir(parents=True, exist_ok=True)

    tc_turns, rp_turns = collect_turn_indices(conv_indices, conversations)
    selected_tc, selected_rp = balance_turns(tc_turns, rp_turns, rng)
    all_selected = selected_tc | selected_rp

    active_per_conv: dict[int, set[int]] = {}
    for ci, mi in all_selected:
        active_per_conv.setdefault(ci, set()).add(mi)

    sft_tc, sft_rp, sft_all = [], [], []
    gkd_tc, gkd_rp = [], []

    for ci in conv_indices:
        conv = conversations[ci]
        messages = conv["messages"]
        tools = normalize_tools_for_qwen35_disk(conv["tools"])
        domain = conv["domain"]
        active = active_per_conv.get(ci, set())

        tc_conv, rp_conv, all_conv = build_sft_conv(messages, tools, domain, active)
        sft_tc.append(tc_conv)
        sft_rp.append(rp_conv)
        sft_all.append(all_conv)

        for gs in build_gkd(messages, tools, domain, active):
            if gs["teacher_tag"] == "tool_call":
                gkd_tc.append(gs)
            else:
                gkd_rp.append(gs)

    outputs = {
        f"sft_conv_toolcall_{len(sft_tc)}.jsonl": sft_tc,
        f"sft_conv_response_{len(sft_rp)}.jsonl": sft_rp,
        f"sft_conv_all_{len(sft_all)}.jsonl": sft_all,
        f"gkd_toolcall_{len(selected_tc)}.jsonl": gkd_tc,
        f"gkd_response_{len(selected_rp)}.jsonl": gkd_rp,
    }

    print(f"\n--- {split_name} ---")
    print(f"Conversations: {len(conv_indices)}")
    print(f"Active turns: tc={len(selected_tc)}, rp={len(selected_rp)} "
          f"(balanced from tc={len(tc_turns)}, rp={len(rp_turns)})")
    skipped_rp = len(selected_rp) - len(gkd_rp)
    if skipped_rp:
        print(f"Skipped dirty response targets: {skipped_rp}")
    for filename, samples in outputs.items():
        write_jsonl(split_dir / filename, samples)
        print(f"  {filename}")


# ---------------------------------------------------------------------------
# Test generation (decision points)
# ---------------------------------------------------------------------------

def extract_decision_points(conversations: list[dict]) -> list[dict]:
    points = []
    for conv in conversations:
        messages = conv["messages"]
        tools = conv["tools"]
        conv_idx = conv["idx"]
        domain = conv["domain"]

        for i in range(len(messages) - 1):
            cur = messages[i]
            nxt = messages[i + 1]

            if cur["role"] == "user":
                context_type = "after_human"
            elif cur["role"] == "tool_response":
                context_type = "after_observation"
            else:
                continue

            if nxt["role"] == "tool_call":
                decision_label = "should_call"
            elif nxt["role"] == "assistant":
                decision_label = "should_respond"
            else:
                continue

            context = messages[:i + 1]
            ground_truth = nxt["content"]
            dedup_key = hashlib.md5(
                json.dumps([m["content"][:200] for m in context], ensure_ascii=False).encode()
            ).hexdigest()

            points.append({
                "messages": context,
                "tools": tools,
                "ground_truth": ground_truth,
                "decision_label": decision_label,
                "context_type": context_type,
                "domain": domain,
                "conv_idx": conv_idx,
                "dedup_key": dedup_key,
            })
    return points


def generate_test(
    conv_indices: list[int],
    conversations: list[dict],
    out_dir: Path,
    n_per_bucket: int,
    rng: np.random.RandomState,
) -> None:
    split_dir = out_dir / "test" / "apigen_mt"
    split_dir.mkdir(parents=True, exist_ok=True)

    test_convs = [conversations[ci] for ci in conv_indices]
    points = extract_decision_points(test_convs)

    seen = set()
    deduped = []
    for p in points:
        if p["dedup_key"] not in seen:
            seen.add(p["dedup_key"])
            deduped.append(p)

    buckets: dict[str, list[dict]] = {}
    for p in deduped:
        key = f"{p['context_type']}_{p['decision_label']}"
        buckets.setdefault(key, []).append(p)

    all_sampled = []
    print(f"\n--- test ---")
    print(f"Conversations: {len(conv_indices)}, decision points: {len(points)}, deduped: {len(deduped)}")
    for bucket_name in sorted(buckets.keys()):
        pool = buckets[bucket_name]
        quota = n_per_bucket
        if len(pool) < quota:
            print(f"  WARNING: {bucket_name} has {len(pool)} < {quota}, using all")
            chosen = pool
        else:
            idx = np.arange(len(pool))
            rng.shuffle(idx)
            chosen = [pool[i] for i in idx[:quota]]
        all_sampled.extend(chosen)
        print(f"  {bucket_name}: {len(chosen)} (pool: {len(pool)})")

    for p in all_sampled:
        del p["dedup_key"]

    filename = f"decision_points_{len(all_sampled)}.jsonl"
    write_jsonl(split_dir / filename, all_sampled)
    print(f"  -> {filename}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Sample APIGen-MT train/val/test splits")
    parser.add_argument("--input", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--train-size", type=int, default=3500)
    parser.add_argument("--val-size", type=int, default=500)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--n-per-bucket", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    out = Path(args.output_dir)

    conversations = []
    with open(args.input) as f:
        for line in f:
            conversations.append(json.loads(line))
    print(f"Loaded {len(conversations)} conversations")

    total_needed = args.train_size + args.val_size + args.test_size
    assert len(conversations) >= total_needed, (
        f"Not enough conversations: {len(conversations)} < {total_needed}"
    )

    indices = np.arange(len(conversations))
    rng.shuffle(indices)

    train_idx = indices[:args.train_size].tolist()
    val_idx = indices[args.train_size:args.train_size + args.val_size].tolist()
    test_idx = indices[args.train_size + args.val_size:total_needed].tolist()

    generate_train_val("train", train_idx, conversations, out, rng)
    generate_train_val("val", val_idx, conversations, out, rng)
    generate_test(test_idx, conversations, out, args.n_per_bucket, rng)

    meta = {
        "seed": args.seed,
        "train_size": args.train_size,
        "val_size": args.val_size,
        "test_size": args.test_size,
        "n_per_bucket": args.n_per_bucket,
        "splits": {
            "train": {
                "conversation_indices": [conversations[ci]["idx"] for ci in train_idx],
                "count": len(train_idx),
            },
            "val": {
                "conversation_indices": [conversations[ci]["idx"] for ci in val_idx],
                "count": len(val_idx),
            },
            "test": {
                "conversation_indices": [conversations[ci]["idx"] for ci in test_idx],
                "count": len(test_idx),
            },
        },
    }
    meta_path = out / "apigen_mt_split_meta.json"
    with meta_path.open("w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"\nSplit metadata saved to {meta_path}")


if __name__ == "__main__":
    main()
