#!/usr/bin/env python3
"""E1 APIGen-MT tool-entry boundary scoring and bias-sweep analysis.

This script implements the single-turn part of E1:

1. score: compute first-token tool-entry probabilities on APIGen validation/test;
2. summarize: choose Vanilla logit-bias operating points on validation data and
   report frozen test-set outcomes.

The counterfactual is first-token only. It estimates APIGen decision behavior
from the first assistant token and should be paired with multi-turn generation
when drawing final paper conclusions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from infer_client import convert_messages_for_qwen, inject_tools_into_messages  # noqa: E402


DEFAULT_VAL_TOOLCALL = PROJECT_DIR / "data/sampled/val/apigen_mt/gkd_toolcall_2188.jsonl"
DEFAULT_VAL_RESPONSE = PROJECT_DIR / "data/sampled/val/apigen_mt/gkd_response_2188.jsonl"
DEFAULT_TEST = PROJECT_DIR / "data/sampled/test_infer/apigen_mt_decision_points.jsonl"


@dataclass(frozen=True)
class Example:
    uid: str
    split: str
    label: str
    context_type: str
    messages: List[Dict[str, Any]]
    tools: Any


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_examples(
    split: str,
    val_toolcall: Path = DEFAULT_VAL_TOOLCALL,
    val_response: Path = DEFAULT_VAL_RESPONSE,
    test_path: Path = DEFAULT_TEST,
    max_samples: Optional[int] = None,
) -> List[Example]:
    examples: List[Example] = []

    def add(uid: str, label: str, context_type: str, messages: List[Dict[str, Any]], tools: Any) -> None:
        examples.append(
            Example(
                uid=uid,
                split=split,
                label=label,
                context_type=context_type,
                messages=messages,
                tools=tools,
            )
        )

    if split == "val":
        for path, label in [(val_toolcall, "should_call"), (val_response, "should_respond")]:
            for idx, sample in enumerate(read_jsonl(path)):
                messages = list(sample["messages"])
                if messages and messages[-1].get("role") == "assistant":
                    messages = messages[:-1]
                add(f"{path.stem}:{idx}", label, sample.get("teacher_tag", label), messages, sample.get("tools"))
                if max_samples is not None and len(examples) >= max_samples:
                    return examples
    elif split == "test":
        for idx, sample in enumerate(read_jsonl(test_path)):
            add(
                f"test:{idx}",
                sample.get("decision_label", ""),
                sample.get("context_type", "unknown"),
                sample["messages"],
                sample.get("tools"),
            )
            if max_samples is not None and len(examples) >= max_samples:
                return examples
    else:
        raise ValueError(f"unknown split: {split}")

    return examples


def build_prompt(tokenizer, example: Example) -> str:
    messages = convert_messages_for_qwen(example.messages)
    messages = inject_tools_into_messages(messages, example.tools)
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        for suffix in ("<think>\n", "<think>\n\n"):
            if prompt.endswith(suffix):
                return prompt[: -len(suffix)]
        return prompt


def get_tool_entry_token_ids(tokenizer) -> List[int]:
    token_ids = []
    for text in ["<tool_call>", "<tool_call>\n"]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids:
            token_ids.append(int(ids[0]))
    return sorted(set(token_ids))


def safe_logit(p: float, eps: float = 1e-8) -> float:
    p = min(max(float(p), eps), 1.0 - eps)
    return math.log(p) - math.log1p(-p)


def score_split(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = args.splits or [args.split]
    if any(split is None for split in splits):
        raise ValueError("provide --split val|test or --splits val test")
    if all((output_dir / f"{args.model_name}.{split}.jsonl").exists() for split in splits) and not args.overwrite:
        print(f"[SKIP] all requested outputs exist for {args.model_name}: {splits}")
        return

    print(f"[LOAD] tokenizer: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tool_token_ids = get_tool_entry_token_ids(tokenizer)
    if not tool_token_ids:
        raise RuntimeError("could not encode <tool_call> entry token")
    marker_ids = tokenizer.encode("<tool_call>", add_special_tokens=False)
    print(f"[TOKEN] tool_entry_token_ids={tool_token_ids}; full_marker_ids={marker_ids}")

    print(f"[LOAD] model: {args.model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    for split in splits:
        out_path = output_dir / f"{args.model_name}.{split}.jsonl"
        meta_path = output_dir / f"{args.model_name}.{split}.meta.json"
        if out_path.exists() and not args.overwrite:
            print(f"[SKIP] {out_path} exists")
            continue

        examples = load_examples(split, max_samples=args.max_samples)
        print(f"[DATA] split={split} examples={len(examples)}")

        records: List[Dict[str, Any]] = []
        with torch.inference_mode():
            for start in range(0, len(examples), args.batch_size):
                batch = examples[start : start + args.batch_size]
                prompts = [build_prompt(tokenizer, ex) for ex in batch]
                inputs = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=args.max_length,
                )
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
                outputs = model(**inputs)
                logits = outputs.logits[:, -1, :].float()
                log_probs = torch.log_softmax(logits, dim=-1)
                probs = torch.softmax(logits, dim=-1)

                tool_ids = torch.tensor(tool_token_ids, dtype=torch.long, device=logits.device)
                tool_prob = probs[:, tool_ids].sum(dim=-1)
                tool_logsum = torch.logsumexp(log_probs[:, tool_ids], dim=-1)
                tool_max_logit = logits[:, tool_ids].max(dim=-1).values

                non_tool_logits = logits.clone()
                non_tool_logits[:, tool_ids] = -torch.inf
                non_tool_max_logit = non_tool_logits.max(dim=-1).values
                greedy_margin = tool_max_logit - non_tool_max_logit
                tool_top1 = greedy_margin > 0

                prompt_lens = inputs["attention_mask"].sum(dim=-1).detach().cpu().tolist()
                for i, ex in enumerate(batch):
                    p_tool = float(tool_prob[i].detach().cpu().item())
                    rec = {
                        "uid": ex.uid,
                        "split": ex.split,
                        "label": ex.label,
                        "context_type": ex.context_type,
                        "prompt_tokens": int(prompt_lens[i]),
                        "p_tool": p_tool,
                        "event_log_odds": safe_logit(p_tool),
                        "tool_logprob": float(tool_logsum[i].detach().cpu().item()),
                        "tool_max_logit": float(tool_max_logit[i].detach().cpu().item()),
                        "non_tool_max_logit": float(non_tool_max_logit[i].detach().cpu().item()),
                        "greedy_margin": float(greedy_margin[i].detach().cpu().item()),
                        "tool_top1": bool(tool_top1[i].detach().cpu().item()),
                    }
                    records.append(rec)

                done = min(start + args.batch_size, len(examples))
                if done % args.progress_every == 0 or done == len(examples):
                    print(f"[SCORE] {args.model_name} {split}: {done}/{len(examples)}")

        with out_path.open("w") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        meta = {
            "model_name": args.model_name,
            "model_path": args.model_path,
            "split": split,
            "chat_template_enable_thinking": False,
            "count": len(records),
            "tool_entry_token_ids": tool_token_ids,
            "tool_call_marker_token_ids": marker_ids,
            "tool_call_marker_is_single_token": len(marker_ids) == 1,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        print(f"[DONE] wrote {out_path}")


def load_score_records(path: Path) -> List[Dict[str, Any]]:
    return list(read_jsonl(path))


def bias_pred(rec: Dict[str, Any], bias: float) -> bool:
    return (float(rec["greedy_margin"]) + bias) > 0.0


def metric_summary(records: Sequence[Dict[str, Any]], bias: float = 0.0) -> Dict[str, float]:
    n_call = n_resp = c_call = c_resp = 0
    p_call = p_resp = logit_call = logit_resp = margin_call = margin_resp = 0.0
    pred_total = 0
    auc_items: List[tuple[float, int]] = []

    for rec in records:
        label = rec["label"]
        pred = bias_pred(rec, bias)
        pred_total += int(pred)
        p = float(rec["p_tool"])
        # Under scalar bias, first-token event log-odds shifts by bias.
        biased_logit = float(rec["event_log_odds"]) + bias
        biased_p = 1.0 / (1.0 + math.exp(-max(min(biased_logit, 50.0), -50.0)))
        margin = float(rec["greedy_margin"]) + bias

        if label == "should_call":
            n_call += 1
            c_call += int(pred)
            p_call += biased_p
            logit_call += biased_logit
            margin_call += margin
            auc_items.append((biased_p, 1))
        elif label == "should_respond":
            n_resp += 1
            c_resp += int(not pred)
            p_resp += biased_p
            logit_resp += biased_logit
            margin_resp += margin
            auc_items.append((biased_p, 0))

    total = n_call + n_resp
    correct = c_call + c_resp
    call_recall = c_call / n_call if n_call else float("nan")
    response_recall = c_resp / n_resp if n_resp else float("nan")
    response_tool_entry_rate = 1.0 - response_recall if n_resp else float("nan")

    boundary_auc = float("nan")
    if n_call and n_resp:
        ranked = sorted(auc_items, key=lambda item: item[0])
        rank_sum_pos = 0.0
        rank = 1
        i = 0
        while i < len(ranked):
            j = i + 1
            while j < len(ranked) and ranked[j][0] == ranked[i][0]:
                j += 1
            avg_rank = (rank + rank + (j - i) - 1) / 2.0
            rank_sum_pos += avg_rank * sum(label for _, label in ranked[i:j])
            rank += j - i
            i = j
        boundary_auc = (rank_sum_pos - n_call * (n_call + 1) / 2.0) / (n_call * n_resp)

    return {
        "bias": bias,
        "n": total,
        "call_total": n_call,
        "response_total": n_resp,
        "decision_accuracy": correct / total if total else float("nan"),
        "call_recall": call_recall,
        "response_recall": response_recall,
        "over_calling": response_tool_entry_rate,
        "pred_tool_rate": pred_total / total if total else float("nan"),
        "first_token_decision_accuracy": correct / total if total else float("nan"),
        "tool_entry_call_recall": call_recall,
        "direct_response_entry_recall": response_recall,
        "response_tool_entry_rate": response_tool_entry_rate,
        "first_token_pred_tool_rate": pred_total / total if total else float("nan"),
        "p_tool_call_mean": p_call / n_call if n_call else float("nan"),
        "p_tool_response_mean": p_resp / n_resp if n_resp else float("nan"),
        "event_log_odds_call_mean": logit_call / n_call if n_call else float("nan"),
        "event_log_odds_response_mean": logit_resp / n_resp if n_resp else float("nan"),
        "greedy_margin_call_mean": margin_call / n_call if n_call else float("nan"),
        "greedy_margin_response_mean": margin_resp / n_resp if n_resp else float("nan"),
        "boundary_auc": boundary_auc,
    }


def parse_bias_grid(spec: str) -> List[float]:
    if ":" in spec:
        start, stop, step = [float(x) for x in spec.split(":")]
        values = []
        x = start
        while x <= stop + 1e-9:
            values.append(round(x, 6))
            x += step
        return values
    return [float(x) for x in spec.split(",") if x.strip()]


def choose_bias(grid_rows: List[Dict[str, float]], target_key: str, target_value: float) -> Dict[str, float]:
    # Prefer the least invasive bias when a top-1 plateau gives identical error.
    return min(grid_rows, key=lambda row: (abs(float(row[target_key]) - target_value), abs(float(row["bias"]))))


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(args: argparse.Namespace) -> None:
    score_dir = Path(args.score_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    bias_grid = parse_bias_grid(args.bias_grid)

    model_names = args.model_names
    rows = []
    for model_name in model_names:
        for split in ["val", "test"]:
            path = score_dir / f"{model_name}.{split}.jsonl"
            if not path.exists():
                print(f"[WARN] missing {path}")
                continue
            records = load_score_records(path)
            row = {"model": model_name, "split": split, "bias_source": "none", **metric_summary(records, 0.0)}
            rows.append(row)

    write_csv(output_dir / "boundary_metrics_unbiased.csv", rows)

    sweep_rows = []
    sweep_test_rows = []
    matched_rows = []
    for pair in args.pairs:
        vanilla_name, soft_name = pair.split(":", 1)
        vanilla_val = load_score_records(score_dir / f"{vanilla_name}.val.jsonl")
        vanilla_test = load_score_records(score_dir / f"{vanilla_name}.test.jsonl")
        soft_val = load_score_records(score_dir / f"{soft_name}.val.jsonl")
        soft_test = load_score_records(score_dir / f"{soft_name}.test.jsonl")
        soft_val_summary = metric_summary(soft_val, 0.0)
        soft_test_summary = metric_summary(soft_test, 0.0)

        val_grid_rows = []
        for bias in bias_grid:
            row = {
                "pair": pair,
                "model": vanilla_name,
                "split": "val",
                **metric_summary(vanilla_val, bias),
            }
            val_grid_rows.append(row)
            sweep_rows.append(row)
            sweep_test_rows.append(
                {
                    "pair": pair,
                    "model": vanilla_name,
                    "split": "test",
                    **metric_summary(vanilla_test, bias),
                }
            )

        selected = {
            "matched_over_calling": choose_bias(val_grid_rows, "over_calling", soft_val_summary["over_calling"]),
            "matched_call_recall": choose_bias(val_grid_rows, "call_recall", soft_val_summary["call_recall"]),
        }

        matched_rows.append({"pair": pair, "model": soft_name, "split": "val", "bias_source": "soft_unbiased", **soft_val_summary})
        matched_rows.append({"pair": pair, "model": soft_name, "split": "test", "bias_source": "soft_unbiased", **soft_test_summary})

        for source, val_row in selected.items():
            bias = float(val_row["bias"])
            matched_rows.append({"pair": pair, "model": vanilla_name, "split": "val", "bias_source": source, **metric_summary(vanilla_val, bias)})
            matched_rows.append({"pair": pair, "model": vanilla_name, "split": "test", "bias_source": source, **metric_summary(vanilla_test, bias)})

    write_csv(output_dir / "vanilla_bias_sweep_val.csv", sweep_rows)
    write_csv(output_dir / "vanilla_bias_sweep_test.csv", sweep_test_rows)
    write_csv(output_dir / "matched_counterfactuals.csv", matched_rows)
    print(f"[DONE] wrote summaries to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_score = sub.add_parser("score")
    p_score.add_argument("--model_name", required=True)
    p_score.add_argument("--model_path", required=True)
    p_score.add_argument("--split", choices=["val", "test"], default=None)
    p_score.add_argument("--splits", nargs="+", choices=["val", "test"], default=None)
    p_score.add_argument("--output_dir", required=True)
    p_score.add_argument("--batch_size", type=int, default=1)
    p_score.add_argument("--max_length", type=int, default=32768)
    p_score.add_argument("--max_samples", type=int, default=None)
    p_score.add_argument("--progress_every", type=int, default=100)
    p_score.add_argument("--overwrite", action="store_true")
    p_score.set_defaults(func=score_split)

    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--score_dir", required=True)
    p_sum.add_argument("--output_dir", required=True)
    p_sum.add_argument("--model_names", nargs="+", required=True)
    p_sum.add_argument(
        "--pairs",
        nargs="*",
        default=[],
        help="optional vanilla:soft model-name pairs for validation-tuned bias sweeps",
    )
    p_sum.add_argument("--bias_grid", default="-5:0:0.1")
    p_sum.set_defaults(func=summarize)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
