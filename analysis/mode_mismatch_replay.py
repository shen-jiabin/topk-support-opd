#!/usr/bin/env python3
"""Large-scale frozen-checkpoint replay for teacher/student mode mismatch.

The script has four resumable subcommands:

* ``manifest`` samples a balanced APIGen-MT validation set;
* ``generate`` creates frozen-student on-policy rollouts with vLLM;
* ``score`` reproduces the training-time teacher-top-32 JSD;
* ``summarize`` reports the four entry-mode cells with bootstrap intervals.

No subcommand modifies model checkpoints or source datasets.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[2]
SCRIPT_DIR = PROJECT_DIR / "scripts"
if not SCRIPT_DIR.is_dir():
    # In the generated public artifact this module lives directly under
    # analysis/, while the shared inference client lives under evaluation/.
    PROJECT_DIR = Path(__file__).resolve().parents[1]
    SCRIPT_DIR = PROJECT_DIR / "evaluation" / "single_turn"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from infer_client import convert_messages_for_qwen, inject_tools_into_messages  # noqa: E402


DEFAULT_TOOL_DATA = PROJECT_DIR / "data/sampled/val/apigen_mt/gkd_toolcall_2188.jsonl"
DEFAULT_RESPONSE_DATA = PROJECT_DIR / "data/sampled/val/apigen_mt/gkd_response_2188.jsonl"


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _prompt_only_messages(sample: dict[str, Any]) -> list[dict[str, Any]]:
    messages = [dict(message) for message in sample["messages"]]
    if messages and messages[-1].get("role") == "assistant":
        messages.pop()
    return messages


def build_manifest(
    tool_path: Path,
    response_path: Path,
    samples_per_tag: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Return a deterministic, balanced prompt-only validation manifest."""
    rng = random.Random(seed)
    output: list[dict[str, Any]] = []
    for path, expected_tag in ((tool_path, "tool_call"), (response_path, "response")):
        source_rows = list(read_jsonl(path))
        if samples_per_tag > len(source_rows):
            raise ValueError(f"requested {samples_per_tag} rows from {path}, which has {len(source_rows)}")
        indices = sorted(rng.sample(range(len(source_rows)), samples_per_tag))
        for source_index in indices:
            sample = source_rows[source_index]
            teacher_tag = str(sample.get("teacher_tag") or expected_tag)
            if teacher_tag != expected_tag:
                raise ValueError(
                    f"unexpected teacher_tag={teacher_tag!r} in {path}:{source_index}; expected {expected_tag!r}"
                )
            output.append(
                {
                    "uid": f"{path.stem}:{source_index}",
                    "source_path": str(path),
                    "source_index": source_index,
                    "teacher_tag": teacher_tag,
                    "messages": _prompt_only_messages(sample),
                    "tools": sample.get("tools"),
                }
            )
    return output


def build_prompt(tokenizer, row: dict[str, Any]) -> tuple[str, list[int]]:
    messages = convert_messages_for_qwen(row["messages"])
    messages = inject_tools_into_messages(messages, row.get("tools"))
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text, tokenizer.encode(text, add_special_tokens=False)


def classify_entry(completion_ids: Sequence[int], tool_token_id: int) -> tuple[str, bool]:
    entry_mode = "tool_call" if completion_ids and int(completion_ids[0]) == int(tool_token_id) else "response"
    return entry_mode, int(tool_token_id) in {int(token_id) for token_id in completion_ids}


def beta_jsd_from_topk(
    student_topk_logits,
    teacher_topk_logprobs,
    beta: float = 0.5,
):
    """Match ``MegatronGKDTrainer._jsd_topk`` on one or more token rows."""
    import torch
    import torch.nn.functional as F

    s_log_p = F.log_softmax(student_topk_logits.float(), dim=-1)
    t_log_p = F.log_softmax(teacher_topk_logprobs.float(), dim=-1)
    t_p = torch.exp(t_log_p)
    if beta == 0:
        return (t_p * (t_log_p - s_log_p)).sum(dim=-1)
    s_p = torch.exp(s_log_p)
    if beta == 1:
        return (s_p * (s_log_p - t_log_p)).sum(dim=-1)
    mixture = beta * t_p + (1.0 - beta) * s_p
    mixture_log = torch.log(mixture.clamp(min=1e-30))
    return beta * (t_p * (t_log_p - mixture_log)).sum(dim=-1) + (1.0 - beta) * (
        s_p * (s_log_p - mixture_log)
    ).sum(dim=-1)


def first_token_tool_descent_direction(
    student_logits,
    teacher_logprobs,
    teacher_token_ids,
    tool_token_id: int,
    beta: float = 0.5,
) -> tuple[bool, float]:
    """Return whether tool is in teacher support and ``-dL/dz_tool``."""
    import torch

    matches = (teacher_token_ids == int(tool_token_id)).nonzero(as_tuple=False).flatten()
    if matches.numel() == 0:
        return False, 0.0
    logits = student_logits.detach().float().clone().requires_grad_(True)
    loss = beta_jsd_from_topk(logits.unsqueeze(0), teacher_logprobs.unsqueeze(0), beta=beta).sum()
    grad = torch.autograd.grad(loss, logits)[0]
    return True, float(-grad[int(matches[0].item())].detach().cpu().item())


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _completed_uids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {str(row["uid"]) for row in read_jsonl(path) if row.get("uid")}


def command_manifest(args: argparse.Namespace) -> None:
    rows = build_manifest(args.tool_data, args.response_data, args.samples_per_tag, args.seed)
    write_jsonl(args.output, rows)
    meta = {
        "tool_data": str(args.tool_data),
        "response_data": str(args.response_data),
        "samples_per_tag": args.samples_per_tag,
        "seed": args.seed,
        "count": len(rows),
    }
    args.output.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[DONE] manifest={args.output} rows={len(rows)}", flush=True)


def command_generate(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = list(read_jsonl(args.manifest))
    done = _completed_uids(args.output) if args.resume else set()
    pending = [row for row in rows if row["uid"] not in done]
    if not pending:
        print(f"[SKIP] all {len(rows)} generations already exist in {args.output}", flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tool_ids = tokenizer.encode("<tool_call>", add_special_tokens=False)
    if len(tool_ids) != 1:
        raise RuntimeError(f"expected a single <tool_call> token, got {tool_ids}")
    tool_token_id = int(tool_ids[0])
    im_end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if len(im_end_ids) != 1:
        raise RuntimeError(f"expected a single <|im_end|> token, got {im_end_ids}")
    im_end_id = int(im_end_ids[0])

    prompts: list[str] = []
    prompt_ids: list[list[int]] = []
    kept_rows: list[dict[str, Any]] = []
    for row in pending:
        prompt, ids = build_prompt(tokenizer, row)
        if len(ids) + args.max_tokens > args.max_model_len:
            print(f"[DROP] {row['uid']} prompt_tokens={len(ids)} exceeds model budget", flush=True)
            continue
        prompts.append(prompt)
        prompt_ids.append(ids)
        kept_rows.append(row)

    llm = LLM(
        model=str(args.model),
        tokenizer=str(args.model),
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.generation_seed,
    )
    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        max_tokens=args.max_tokens,
        seed=args.generation_seed,
        skip_special_tokens=False,
    )
    outputs = llm.generate(prompts, sampling, use_tqdm=True)
    for index, (row, p_ids, output) in enumerate(zip(kept_rows, prompt_ids, outputs), start=1):
        candidate = output.outputs[0]
        completion_ids = [int(token_id) for token_id in candidate.token_ids]
        if not completion_ids or completion_ids[-1] != im_end_id:
            completion_ids.append(im_end_id)
        entry_mode, contains_tool = classify_entry(completion_ids, tool_token_id)
        record = {
            **row,
            "model_path": str(args.model),
            "prompt_token_ids": p_ids,
            "completion_token_ids": completion_ids,
            "response": candidate.text,
            "finish_reason": candidate.finish_reason,
            "entry_mode": entry_mode,
            "contains_tool_call": contains_tool,
            "prompt_tokens": len(p_ids),
            "completion_tokens": len(completion_ids),
        }
        _append_jsonl(args.output, record)
        if index % 100 == 0 or index == len(outputs):
            print(f"[WRITE] {index}/{len(outputs)} -> {args.output}", flush=True)

    meta = {
        "model": str(args.model),
        "manifest": str(args.manifest),
        "count": len(outputs),
        "enable_thinking": False,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
        "max_tokens": args.max_tokens,
        "generation_seed": args.generation_seed,
        "tool_token_id": tool_token_id,
        "im_end_id": im_end_id,
    }
    args.output.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _teacher_request(
    session,
    url: str,
    full_ids_batch: list[list[int]],
    completion_lengths: list[int],
    topk: int,
    tool_token_id: int,
) -> list[dict[str, np.ndarray]]:
    payload = {
        "input_ids_batch": full_ids_batch,
        "topk": topk,
        "logits_to_keep_list": [length + 1 for length in completion_lengths],
        "probe_token_ids": [tool_token_id],
    }
    response = session.post(f"{url.rstrip('/')}/v1/logprobs/batch", json=payload, timeout=600)
    response.raise_for_status()
    data = np.load(io.BytesIO(response.content), allow_pickle=False)
    results = []
    for index, expected_length in enumerate(completion_lengths):
        if not bool(data["success"][index]):
            raise RuntimeError(f"teacher server marked sequence {index} unsuccessful")
        logprobs = data[f"logprobs_{index}"]
        token_ids = data[f"indices_{index}"]
        probe = data[f"probe_logprobs_{index}"]
        if logprobs.shape[0] != expected_length:
            raise RuntimeError(
                f"teacher returned {logprobs.shape[0]} rows for completion length {expected_length}"
            )
        results.append({"logprobs": logprobs, "token_ids": token_ids, "probe_logprobs": probe})
    return results


def _student_forward(model, rows: list[dict[str, Any]], teacher: list[dict[str, np.ndarray]], beta: float):
    import torch

    full_ids = [row["prompt_token_ids"] + row["completion_token_ids"] for row in rows]
    completion_lengths = [len(row["completion_token_ids"]) for row in rows]
    max_length = max(len(ids) for ids in full_ids)
    max_keep = max(length + 1 for length in completion_lengths)
    input_ids = torch.zeros(len(rows), max_length, dtype=torch.long, device=model.device)
    attention_mask = torch.zeros_like(input_ids)
    for index, ids in enumerate(full_ids):
        offset = max_length - len(ids)
        input_ids[index, offset:] = torch.tensor(ids, dtype=torch.long, device=model.device)
        attention_mask[index, offset:] = 1
    position_ids = attention_mask.cumsum(dim=-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outputs = model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            logits_to_keep=max_keep,
        )
    scored = []
    for index, (row, teacher_row, completion_length) in enumerate(zip(rows, teacher, completion_lengths)):
        logits = outputs.logits[index, max_keep - completion_length - 1 : max_keep - 1].float()
        teacher_ids = torch.from_numpy(teacher_row["token_ids"]).to(device=logits.device, dtype=torch.long)
        teacher_lp = torch.from_numpy(teacher_row["logprobs"]).to(device=logits.device, dtype=torch.float32)
        student_topk = torch.gather(logits, dim=-1, index=teacher_ids)
        jsd = beta_jsd_from_topk(student_topk, teacher_lp, beta=beta)
        supported, descent = first_token_tool_descent_direction(
            student_topk[0], teacher_lp[0], teacher_ids[0], row["tool_token_id"], beta=beta
        )
        values = jsd.detach().cpu().float().tolist()
        scored.append(
            {
                "per_token_jsd": [round(float(value), 8) for value in values],
                "jsd_sum": float(sum(values)),
                "jsd_mean": float(sum(values) / len(values)),
                "squared_divergence_sum": float(sum(value * value for value in values)),
                "squared_divergence_proxy": float(math.sqrt(sum(value * value for value in values))),
                "jsd_first1": float(sum(values[:1]) / max(len(values[:1]), 1)),
                "jsd_first4": float(sum(values[:4]) / max(len(values[:4]), 1)),
                "jsd_5_10": float(sum(values[4:10]) / max(len(values[4:10]), 1)),
                "jsd_after10": float(sum(values[10:]) / max(len(values[10:]), 1)),
                "tool_token_in_teacher_topk_first": supported,
                "tool_logit_descent_direction_first": descent,
                "teacher_tool_logprob_first": float(teacher_row["probe_logprobs"][0, 0]),
            }
        )
    del outputs, input_ids, attention_mask, position_ids
    return scored


def command_score(args: argparse.Namespace) -> None:
    import requests
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = list(read_jsonl(args.generations))
    done = _completed_uids(args.output) if args.resume else set()
    pending = [row for row in rows if row["uid"] not in done]
    if args.teacher_tag:
        pending = [row for row in pending if row["teacher_tag"] == args.teacher_tag]
    if not pending:
        print(f"[SKIP] all {len(rows)} scores already exist in {args.output}", flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tool_ids = tokenizer.encode("<tool_call>", add_special_tokens=False)
    if len(tool_ids) != 1:
        raise RuntimeError(f"expected one tool token, got {tool_ids}")
    tool_token_id = int(tool_ids[0])
    for row in pending:
        row["tool_token_id"] = tool_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    model.config.use_cache = False
    session = requests.Session()
    session.trust_env = False
    teacher_urls = {"tool_call": args.tool_teacher_url, "response": args.response_teacher_url}

    tag_groups = {
        tag: sorted(
            [row for row in pending if row["teacher_tag"] == tag],
            key=lambda row: len(row["prompt_token_ids"]) + len(row["completion_token_ids"]),
        )
        for tag in ("tool_call", "response")
    }
    completed = 0
    for tag, tag_rows in tag_groups.items():
        for start in range(0, len(tag_rows), args.batch_size):
            batch = tag_rows[start : start + args.batch_size]
            full_ids = [row["prompt_token_ids"] + row["completion_token_ids"] for row in batch]
            completion_lengths = [len(row["completion_token_ids"]) for row in batch]
            try:
                teacher = _teacher_request(
                    session,
                    teacher_urls[tag],
                    full_ids,
                    completion_lengths,
                    args.topk,
                    tool_token_id,
                )
                scores = _student_forward(model, batch, teacher, args.beta)
            except torch.cuda.OutOfMemoryError:
                if len(batch) == 1:
                    raise
                torch.cuda.empty_cache()
                print(f"[OOM] retrying batch {start} one sequence at a time", flush=True)
                teacher = []
                scores = []
                for row, ids, completion_length in zip(batch, full_ids, completion_lengths):
                    t = _teacher_request(
                        session,
                        teacher_urls[tag],
                        [ids],
                        [completion_length],
                        args.topk,
                        tool_token_id,
                    )
                    teacher.extend(t)
                    scores.extend(_student_forward(model, [row], t, args.beta))

            for row, score in zip(batch, scores):
                output_row = {
                    "uid": row["uid"],
                    "base_uid": row.get("base_uid"),
                    "entry_intervention": row.get("entry_intervention"),
                    "teacher_tag": row["teacher_tag"],
                    "entry_mode": row["entry_mode"],
                    "contains_tool_call": row["contains_tool_call"],
                    "prompt_tokens": row["prompt_tokens"],
                    "completion_tokens": row["completion_tokens"],
                    "model_path": str(args.model),
                    **score,
                }
                _append_jsonl(args.output, output_row)
            completed += len(batch)
            if completed % 50 == 0 or completed == len(pending):
                print(f"[SCORE] {completed}/{len(pending)}", flush=True)


def mode_cell(row: dict[str, Any]) -> str:
    return f"{row['teacher_tag']}→{row['entry_mode']}"


def _aggregate(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    token_count = sum(int(row["completion_tokens"]) for row in rows)
    jsd_sum = sum(float(row["jsd_sum"]) for row in rows)
    squared_sum = sum(float(row["squared_divergence_sum"]) for row in rows)
    return {
        "samples": len(rows),
        "tokens": token_count,
        "per_token_jsd": jsd_sum / token_count if token_count else float("nan"),
        "mean_sample_jsd_sum": jsd_sum / len(rows) if rows else float("nan"),
        "squared_divergence_proxy_per_sample": (
            sum(float(row["squared_divergence_proxy"]) for row in rows) / len(rows) if rows else float("nan")
        ),
        "jsd_sum": jsd_sum,
        "squared_divergence_sum": squared_sum,
        "jsd_first1": np.mean([row["jsd_first1"] for row in rows]) if rows else float("nan"),
        "jsd_first4": np.mean([row["jsd_first4"] for row in rows]) if rows else float("nan"),
        "jsd_5_10": np.mean([row["jsd_5_10"] for row in rows]) if rows else float("nan"),
        "jsd_after10": np.mean([row["jsd_after10"] for row in rows]) if rows else float("nan"),
        "later_tool_rate": np.mean([row["contains_tool_call"] for row in rows]) if rows else float("nan"),
        "tool_support_rate_first": (
            np.mean([row["tool_token_in_teacher_topk_first"] for row in rows]) if rows else float("nan")
        ),
        "tool_logit_descent_first": (
            np.mean([row["tool_logit_descent_direction_first"] for row in rows]) if rows else float("nan")
        ),
    }


def _bootstrap_ratio(
    mismatch: Sequence[dict[str, Any]],
    aligned: Sequence[dict[str, Any]],
    replicates: int,
    seed: int,
) -> dict[str, float]:
    if not mismatch or not aligned:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    rng = np.random.default_rng(seed)

    def per_token(rows: Sequence[dict[str, Any]]) -> float:
        return sum(float(row["jsd_sum"]) for row in rows) / sum(int(row["completion_tokens"]) for row in rows)

    point = per_token(mismatch) / per_token(aligned)
    values = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        m_idx = rng.integers(0, len(mismatch), len(mismatch))
        a_idx = rng.integers(0, len(aligned), len(aligned))
        m_rows = [mismatch[int(i)] for i in m_idx]
        a_rows = [aligned[int(i)] for i in a_idx]
        values[index] = per_token(m_rows) / per_token(a_rows)
    return {
        "point": float(point),
        "ci_low": float(np.quantile(values, 0.025)),
        "ci_high": float(np.quantile(values, 0.975)),
    }


def command_summarize(args: argparse.Namespace) -> None:
    rows = [row for path in args.scores for row in read_jsonl(path)]
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cell[mode_cell(row)].append(row)
    ordered_cells = ["tool_call→tool_call", "tool_call→response", "response→response", "response→tool_call"]
    aggregates = {cell: _aggregate(by_cell[cell]) for cell in ordered_cells}
    total_jsd = sum(float(row["jsd_sum"]) for row in rows)
    total_squared = sum(float(row["squared_divergence_sum"]) for row in rows)
    for cell in ordered_cells:
        aggregates[cell]["jsd_contribution_share"] = aggregates[cell]["jsd_sum"] / total_jsd
        aggregates[cell]["squared_contribution_share"] = aggregates[cell]["squared_divergence_sum"] / total_squared

    ratios = {
        "tool_mismatch_over_aligned": _bootstrap_ratio(
            by_cell["tool_call→response"],
            by_cell["tool_call→tool_call"],
            args.bootstrap_replicates,
            args.bootstrap_seed,
        ),
        "response_mismatch_over_aligned": _bootstrap_ratio(
            by_cell["response→tool_call"],
            by_cell["response→response"],
            args.bootstrap_replicates,
            args.bootstrap_seed + 1,
        ),
    }
    support = (
        math.isfinite(ratios["tool_mismatch_over_aligned"]["ci_low"])
        and ratios["tool_mismatch_over_aligned"]["ci_low"] > 1.0
        and ratios["tool_mismatch_over_aligned"]["point"]
        > ratios["response_mismatch_over_aligned"]["point"]
    )
    summary = {
        "scores": [str(path) for path in args.scores],
        "count": len(rows),
        "cells": aggregates,
        "ratios": ratios,
        "screening_support": support,
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.bootstrap_seed,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    with (args.output_dir / "cell_records.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "uid",
            "teacher_tag",
            "entry_mode",
            "contains_tool_call",
            "completion_tokens",
            "jsd_mean",
            "jsd_sum",
            "squared_divergence_proxy",
            "jsd_first1",
            "jsd_first4",
            "jsd_5_10",
            "jsd_after10",
            "tool_token_in_teacher_topk_first",
            "tool_logit_descent_direction_first",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})

    lines = [
        "# Mode-mismatch replay summary",
        "",
        f"Records: {len(rows)}",
        "",
        "| Cell | Samples | Per-token JSD | JSD contribution | Squared-proxy contribution | First-token tool descent |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cell in ordered_cells:
        item = aggregates[cell]
        lines.append(
            f"| {cell} | {item['samples']} | {item['per_token_jsd']:.6f} | "
            f"{item['jsd_contribution_share']:.1%} | {item['squared_contribution_share']:.1%} | "
            f"{item['tool_logit_descent_first']:.6f} |"
        )
    lines.extend(["", "## Mismatch ratios", ""])
    for name, item in ratios.items():
        lines.append(f"- {name}: {item['point']:.3f} [{item['ci_low']:.3f}, {item['ci_high']:.3f}]")
    lines.extend(["", f"Screening support: **{support}**", ""])
    (args.output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest = subparsers.add_parser("manifest")
    manifest.add_argument("--tool-data", type=Path, default=DEFAULT_TOOL_DATA)
    manifest.add_argument("--response-data", type=Path, default=DEFAULT_RESPONSE_DATA)
    manifest.add_argument("--samples-per-tag", type=int, default=500)
    manifest.add_argument("--seed", type=int, default=42)
    manifest.add_argument("--output", type=Path, required=True)
    manifest.set_defaults(func=command_manifest)

    generate = subparsers.add_parser("generate")
    generate.add_argument("--manifest", type=Path, required=True)
    generate.add_argument("--model", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--temperature", type=float, default=0.9)
    generate.add_argument("--top-p", type=float, default=1.0)
    generate.add_argument("--top-k", type=int, default=-1)
    generate.add_argument("--repetition-penalty", type=float, default=1.0)
    generate.add_argument("--max-tokens", type=int, default=512)
    generate.add_argument("--generation-seed", type=int, default=42)
    generate.add_argument("--max-model-len", type=int, default=15000)
    generate.add_argument("--tensor-parallel-size", type=int, default=1)
    generate.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    generate.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    generate.set_defaults(func=command_generate)

    score = subparsers.add_parser("score")
    score.add_argument("--generations", type=Path, required=True)
    score.add_argument("--model", type=Path, required=True)
    score.add_argument("--tool-teacher-url", required=True)
    score.add_argument("--response-teacher-url", required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--topk", type=int, default=32)
    score.add_argument("--beta", type=float, default=0.5)
    score.add_argument("--batch-size", type=int, default=4)
    score.add_argument("--teacher-tag", choices=["tool_call", "response"], default=None)
    score.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    score.set_defaults(func=command_score)

    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--scores", type=Path, nargs="+", required=True)
    summarize.add_argument("--output-dir", type=Path, required=True)
    summarize.add_argument("--bootstrap-replicates", type=int, default=10000)
    summarize.add_argument("--bootstrap-seed", type=int, default=20260727)
    summarize.set_defaults(func=command_summarize)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    started = time.time()
    args.func(args)
    print(f"[ELAPSED] {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
