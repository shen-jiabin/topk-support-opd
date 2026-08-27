#!/usr/bin/env python3
"""Frozen feasibility audit for a student/gradient-matched non-tool placebo.

The audit reuses the canonical Qwen response-teacher validation prompts and
final vanilla students.  At the first supervised response position it compares
the exact ``<tool_call>`` insertion against three non-tool candidate selectors:

1. teacher-probability only (the existing placebo principle),
2. joint teacher/student probability, and
3. joint teacher/student probability plus realized coordinate descent.

No model parameters are updated.  All descents use the training JSD
temperature and the teacher-top-32-plus-one support actually used by the
diagnostic intervention.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mode_mismatch_replay import _append_jsonl, read_jsonl  # noqa: E402
from topk_support_sensitivity import (  # noqa: E402
    _first_logits,
    _jsd_and_tool_descent,
    _load_model,
    _validated_student_seed,
)


AUDIT_SCHEMA_VERSION = 1
DEFAULT_TOPK = 32
DEFAULT_CHUNK_SIZE = 8192
PRIMARY_DESCENT_FLOOR = 1e-4
CALIPERS = {
    "strict": 0.10,
    "primary": 0.25,
    "loose": 0.50,
}
PRIMARY_POOLED_COVERAGE_GATE = 0.80
PRIMARY_PER_SEED_COVERAGE_GATE = 0.75
PRIMARY_DIRECTION_GATE = 0.95
STRUCTURAL_FRAGMENTS = ("tool", "function", "parameter", "call", "<", ">")
EXPLICIT_BANNED_TEXTS = (
    " ",
    "\n",
    "\n\n",
    "\t",
    "<",
    ">",
    "</",
    "=",
    "/>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
)


def _candidate_descents(
    student_logits,
    teacher_logprobs,
    support_ids,
    *,
    beta: float,
    temperature: float,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
):
    """Return exact ``-dJSD/dz_v`` for top-K plus every candidate ``v``.

    The computation is vectorized over vocabulary chunks and is algebraically
    equivalent to calling ``_jsd_and_tool_descent`` once per candidate.
    """
    import torch

    if student_logits.ndim != 1 or teacher_logprobs.ndim != 1:
        raise ValueError("student_logits and teacher_logprobs must be one-dimensional")
    if student_logits.shape != teacher_logprobs.shape:
        raise ValueError("student and teacher vocabulary sizes differ")
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie strictly between zero and one")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")

    device = student_logits.device
    support_ids = support_ids.to(device=device, dtype=torch.long)
    s_top_scaled = student_logits[support_ids].detach().float() / temperature
    t_top_scaled = teacher_logprobs[support_ids].detach().float() / temperature
    s_top_lse = torch.logsumexp(s_top_scaled, dim=0)
    t_top_lse = torch.logsumexp(t_top_scaled, dim=0)
    vocab_size = int(student_logits.numel())
    descents = torch.empty(vocab_size, dtype=torch.float32, device=device)

    for start in range(0, vocab_size, int(chunk_size)):
        end = min(start + int(chunk_size), vocab_size)
        s_c_scaled = student_logits[start:end].detach().float() / temperature
        t_c_scaled = teacher_logprobs[start:end].detach().float() / temperature
        s_log_z = torch.logaddexp(s_top_lse.expand_as(s_c_scaled), s_c_scaled)
        t_log_z = torch.logaddexp(t_top_lse.expand_as(t_c_scaled), t_c_scaled)

        s_top_log = s_top_scaled.unsqueeze(0) - s_log_z.unsqueeze(1)
        t_top_log = t_top_scaled.unsqueeze(0) - t_log_z.unsqueeze(1)
        s_c_log = s_c_scaled - s_log_z
        t_c_log = t_c_scaled - t_log_z
        s_top_prob = s_top_log.exp()
        t_top_prob = t_top_log.exp()
        s_c_prob = s_c_log.exp()
        t_c_prob = t_c_log.exp()
        mixture_top = beta * t_top_prob + (1.0 - beta) * s_top_prob
        mixture_c = beta * t_c_prob + (1.0 - beta) * s_c_prob
        probability_gradient_top = (1.0 - beta) * (
            s_top_log - mixture_top.clamp(min=1e-30).log()
        )
        probability_gradient_c = (1.0 - beta) * (
            s_c_log - mixture_c.clamp(min=1e-30).log()
        )
        centered_c = probability_gradient_c - (
            (probability_gradient_top * s_top_prob).sum(dim=1)
            + probability_gradient_c * s_c_prob
        )
        descents[start:end] = -s_c_prob * centered_c / temperature

    return descents


def _encoded_ids(tokenizer, texts: Sequence[str]) -> set[int]:
    ids: set[int] = set()
    for text in texts:
        ids.update(int(token_id) for token_id in tokenizer.encode(text, add_special_tokens=False))
    return ids


def build_allowed_candidate_mask(tokenizer, vocab_size: int):
    """Build a tokenizer-level lexical non-tool candidate mask on CPU."""
    import torch

    vocab_size = int(vocab_size)
    tokenizer_size = int(len(tokenizer))
    if tokenizer_size > vocab_size:
        raise ValueError(
            f"tokenizer size {tokenizer_size} exceeds model vocabulary size {vocab_size}"
        )
    # Some Qwen checkpoints pad the LM head beyond the tokenizer vocabulary.
    # Those output coordinates have no decodable token and are never eligible.
    allowed = torch.zeros(vocab_size, dtype=torch.bool)
    allowed[:tokenizer_size] = True
    banned = set(int(token_id) for token_id in getattr(tokenizer, "all_special_ids", []))
    banned.update(_encoded_ids(tokenizer, EXPLICIT_BANNED_TEXTS))
    banned.update(range(tokenizer_size, vocab_size))
    lexical_banned = 0
    for start in range(0, tokenizer_size, 4096):
        end = min(start + 4096, tokenizer_size)
        pieces = tokenizer.convert_ids_to_tokens(list(range(start, end)))
        for offset, piece in enumerate(pieces):
            normalized = str(piece).replace("Ġ", " ").replace("▁", " ").strip().lower()
            if (
                not normalized
                or not any(char.isalnum() for char in normalized)
                or any(fragment in normalized for fragment in STRUCTURAL_FRAGMENTS)
            ):
                token_id = start + offset
                if token_id not in banned:
                    lexical_banned += 1
                banned.add(token_id)
    valid_banned = sorted(token_id for token_id in banned if 0 <= token_id < vocab_size)
    if valid_banned:
        allowed[torch.tensor(valid_banned, dtype=torch.long)] = False
    allowed_ids = torch.nonzero(allowed, as_tuple=False).flatten().numpy().tobytes()
    policy = {
        "vocab_size": vocab_size,
        "tokenizer_size": tokenizer_size,
        "padded_output_count": vocab_size - tokenizer_size,
        "allowed_count": int(allowed.sum().item()),
        "banned_count": int((~allowed).sum().item()),
        "lexical_banned_count": int(lexical_banned),
        "structural_fragments": list(STRUCTURAL_FRAGMENTS),
        "explicit_banned_texts": list(EXPLICIT_BANNED_TEXTS),
        "requires_alphanumeric_piece": True,
        "allowed_ids_sha256": hashlib.sha256(allowed_ids).hexdigest(),
    }
    return allowed, policy


def _selected_candidate(
    token_id: int,
    teacher_logprobs,
    student_logprobs,
    descents,
    *,
    target_teacher_logprob: float,
    target_student_logprob: float,
    target_descent: float,
    descent_scale: float,
    tokenizer=None,
) -> dict[str, Any]:
    token_id = int(token_id)
    teacher_logprob = float(teacher_logprobs[token_id].detach().cpu().item())
    student_logprob = float(student_logprobs[token_id].detach().cpu().item())
    descent = float(descents[token_id].detach().cpu().item())
    teacher_delta = abs(teacher_logprob - float(target_teacher_logprob))
    student_delta = abs(student_logprob - float(target_student_logprob))
    descent_delta = abs(descent - float(target_descent))
    descent_relative_error = descent_delta / float(descent_scale)
    record = {
        "token_id": token_id,
        "teacher_logprob": teacher_logprob,
        "student_logprob": student_logprob,
        "descent": descent,
        "teacher_logprob_abs_delta": teacher_delta,
        "student_logprob_abs_delta": student_delta,
        "descent_abs_delta": descent_delta,
        "descent_relative_error": descent_relative_error,
        "same_descent_direction": bool(
            descent == 0.0
            or target_descent == 0.0
            or math.copysign(1.0, descent) == math.copysign(1.0, target_descent)
        ),
    }
    if tokenizer is not None:
        record["token_text"] = tokenizer.decode([token_id], skip_special_tokens=False)
        record["token_piece"] = str(tokenizer.convert_ids_to_tokens(token_id))
    for label, threshold in CALIPERS.items():
        record[f"within_{label}_caliper"] = bool(
            teacher_delta <= threshold
            and student_delta <= threshold
            and descent_relative_error <= threshold
        )
    return record


def score_matchability(
    student_logits,
    teacher_logits,
    *,
    tool_token_id: int,
    target_token_id: int,
    allowed_candidate_mask,
    tokenizer=None,
    topk: int = DEFAULT_TOPK,
    beta: float = 0.5,
    temperature: float = 0.9,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Score the exact coordinate and three matched non-tool selectors."""
    import torch
    import torch.nn.functional as F

    student_logits = student_logits.detach().float()
    teacher_logits = teacher_logits.detach().float()
    if student_logits.shape != teacher_logits.shape or student_logits.ndim != 1:
        raise ValueError("student and teacher logits must be matching vocabulary vectors")
    vocab_size = int(student_logits.numel())
    if allowed_candidate_mask.shape != (vocab_size,):
        raise ValueError("allowed_candidate_mask must have one entry per vocabulary item")

    teacher_logprobs = F.log_softmax(teacher_logits, dim=-1)
    student_logprobs = F.log_softmax(student_logits, dim=-1)
    support_ids = torch.topk(teacher_logits, k=int(topk), dim=-1).indices
    tool_matches = (support_ids == int(tool_token_id)).nonzero(as_tuple=False).flatten()
    if tool_matches.numel():
        target_support_ids = support_ids
        target_support_index = int(tool_matches[0].item())
    else:
        target_support_ids = torch.cat(
            [support_ids, torch.tensor([tool_token_id], device=support_ids.device)]
        )
        target_support_index = int(target_support_ids.numel() - 1)
    _, target_descent = _jsd_and_tool_descent(
        student_logits[target_support_ids],
        teacher_logprobs[target_support_ids],
        target_support_index,
        beta,
        temperature,
    )
    descents = _candidate_descents(
        student_logits,
        teacher_logprobs,
        support_ids,
        beta=beta,
        temperature=temperature,
        chunk_size=chunk_size,
    )
    target_teacher_logprob = float(teacher_logprobs[int(tool_token_id)].cpu().item())
    target_student_logprob = float(student_logprobs[int(tool_token_id)].cpu().item())
    descent_scale = max(abs(float(target_descent)), PRIMARY_DESCENT_FLOOR)

    candidate_mask = allowed_candidate_mask.to(device=student_logits.device).clone()
    candidate_mask[support_ids] = False
    candidate_mask[int(tool_token_id)] = False
    if 0 <= int(target_token_id) < vocab_size:
        candidate_mask[int(target_token_id)] = False
    candidate_mask &= torch.isfinite(descents)
    if not candidate_mask.any():
        raise RuntimeError("candidate policy leaves no finite non-tool coordinate")

    teacher_delta = (teacher_logprobs - target_teacher_logprob).abs()
    student_delta = (student_logprobs - target_student_logprob).abs()
    descent_relative_error = (descents - float(target_descent)).abs() / descent_scale
    inf = torch.full_like(teacher_delta, float("inf"))

    teacher_score = torch.where(candidate_mask, teacher_delta, inf)
    joint_probability_score = torch.where(
        candidate_mask, torch.maximum(teacher_delta, student_delta), inf
    )
    triple_score = torch.where(
        candidate_mask,
        torch.maximum(torch.maximum(teacher_delta, student_delta), descent_relative_error),
        inf,
    )
    selected_ids = {
        "teacher_probability": int(torch.argmin(teacher_score).item()),
        "joint_probability": int(torch.argmin(joint_probability_score).item()),
        "joint_probability_descent": int(torch.argmin(triple_score).item()),
    }
    selected = {
        name: _selected_candidate(
            token_id,
            teacher_logprobs,
            student_logprobs,
            descents,
            target_teacher_logprob=target_teacher_logprob,
            target_student_logprob=target_student_logprob,
            target_descent=target_descent,
            descent_scale=descent_scale,
            tokenizer=tokenizer,
        )
        for name, token_id in selected_ids.items()
    }
    result = {
        "vocab_size": vocab_size,
        "topk": int(topk),
        "temperature": float(temperature),
        "beta": float(beta),
        "tool_token_id": int(tool_token_id),
        "target_token_id": int(target_token_id),
        "tool_in_teacher_topk": bool(tool_matches.numel()),
        "teacher_tool_logprob": target_teacher_logprob,
        "student_tool_logprob": target_student_logprob,
        "teacher_tool_prob": math.exp(target_teacher_logprob),
        "student_tool_prob": math.exp(target_student_logprob),
        "student_overestimates_tool": bool(target_student_logprob > target_teacher_logprob),
        "target_injected_descent": float(target_descent),
        "target_descent_scale": float(descent_scale),
        "primary_matchability_pair": bool(
            not tool_matches.numel()
            and target_student_logprob > target_teacher_logprob
            and target_descent < -PRIMARY_DESCENT_FLOOR
        ),
        "selected": selected,
    }
    for value in (
        target_teacher_logprob,
        target_student_logprob,
        target_descent,
    ):
        if not math.isfinite(float(value)):
            raise RuntimeError(f"non-finite target metric: {value}")
    return result


def _validated_resume_uids(
    path: Path,
    *,
    run_name: str,
    student_seed: int,
    teacher_model: Path,
    student_model: Path,
    generations: Path,
    temperature: float,
    candidate_policy_sha256: str,
) -> set[str]:
    if not path.exists():
        return set()
    rows = list(read_jsonl(path))
    expected = {
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "run_name": run_name,
        "student_seed": int(student_seed),
        "teacher_tag": "response",
        "teacher_model": str(teacher_model),
        "student_model": str(student_model),
        "generations": str(generations),
        "temperature": float(temperature),
        "candidate_policy_sha256": candidate_policy_sha256,
    }
    for row in rows:
        for key, value in expected.items():
            if row.get(key) != value:
                raise RuntimeError(
                    f"refusing to resume {path}: {key}={row.get(key)!r}, expected {value!r}"
                )
    uids = [str(row["uid"]) for row in rows]
    if len(uids) != len(set(uids)):
        raise RuntimeError(f"refusing to resume {path}: duplicate UIDs")
    return set(uids)


def command_score(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoConfig, AutoTokenizer

    student_seed = _validated_student_seed(args.student_model, args.student_seed)
    rows = [row for row in read_jsonl(args.generations) if row.get("teacher_tag") == "response"]
    if args.max_samples is not None:
        rows = rows[: int(args.max_samples)]
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    tool_ids = tokenizer.encode("<tool_call>", add_special_tokens=False)
    if len(tool_ids) != 1:
        raise RuntimeError(f"expected one <tool_call> token, got {tool_ids}")
    tool_token_id = int(tool_ids[0])
    teacher_config = AutoConfig.from_pretrained(args.teacher_model, trust_remote_code=True)
    student_config = AutoConfig.from_pretrained(args.student_model, trust_remote_code=True)
    teacher_vocab_size = int(teacher_config.get_text_config().vocab_size)
    student_vocab_size = int(student_config.get_text_config().vocab_size)
    if teacher_vocab_size != student_vocab_size:
        raise RuntimeError("teacher and student vocabulary sizes differ")
    allowed_mask, candidate_policy = build_allowed_candidate_mask(
        tokenizer, teacher_vocab_size
    )
    policy_sha = str(candidate_policy["allowed_ids_sha256"])
    done = (
        _validated_resume_uids(
            args.output,
            run_name=args.run_name,
            student_seed=student_seed,
            teacher_model=args.teacher_model,
            student_model=args.student_model,
            generations=args.generations,
            temperature=args.temperature,
            candidate_policy_sha256=policy_sha,
        )
        if args.resume
        else set()
    )
    pending = sorted(
        [row for row in rows if str(row["uid"]) not in done],
        key=lambda row: len(row["prompt_token_ids"]),
    )
    if not pending:
        print(f"[SKIP] all {len(rows)} response rows already scored", flush=True)
        return

    print(f"[POLICY] {json.dumps(candidate_policy, ensure_ascii=False)}", flush=True)
    print(f"[LOAD] teacher={args.teacher_model}", flush=True)
    teacher = _load_model(args.teacher_model)
    print(f"[LOAD] student={args.student_model}", flush=True)
    student = _load_model(args.student_model)
    if int(teacher.config.vocab_size) != int(student.config.vocab_size):
        raise RuntimeError("teacher and student vocabulary sizes differ")
    if int(teacher.config.vocab_size) != int(allowed_mask.numel()):
        raise RuntimeError("tokenizer and model vocabulary sizes differ")

    completed = 0
    started = time.perf_counter()
    for start in range(0, len(pending), int(args.batch_size)):
        batch = pending[start : start + int(args.batch_size)]
        try:
            teacher_logits = _first_logits(teacher, batch)
            student_logits = _first_logits(student, batch)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
            torch.cuda.empty_cache()
            teacher_logits = torch.cat([_first_logits(teacher, [row]) for row in batch], dim=0)
            student_logits = torch.cat([_first_logits(student, [row]) for row in batch], dim=0)

        for row, t_logits, s_logits in zip(batch, teacher_logits, student_logits):
            completion_ids = row.get("completion_token_ids") or []
            if not completion_ids:
                raise RuntimeError(f"row {row.get('uid')} has no completion token")
            metrics = score_matchability(
                s_logits,
                t_logits,
                tool_token_id=tool_token_id,
                target_token_id=int(completion_ids[0]),
                allowed_candidate_mask=allowed_mask,
                tokenizer=tokenizer,
                topk=args.topk,
                beta=args.beta,
                temperature=args.temperature,
                chunk_size=args.chunk_size,
            )
            _append_jsonl(
                args.output,
                {
                    "uid": str(row["uid"]),
                    "audit_schema_version": AUDIT_SCHEMA_VERSION,
                    "run_name": args.run_name,
                    "student_seed": int(student_seed),
                    "teacher_tag": "response",
                    "entry_mode": row.get("entry_mode"),
                    "prompt_tokens": int(row["prompt_tokens"]),
                    "teacher_model": str(args.teacher_model),
                    "student_model": str(args.student_model),
                    "generations": str(args.generations),
                    "candidate_policy_sha256": policy_sha,
                    "candidate_policy_allowed_count": int(candidate_policy["allowed_count"]),
                    **metrics,
                },
            )
        completed += len(batch)
        del teacher_logits, student_logits
        if completed % 25 == 0 or completed == len(pending):
            elapsed = time.perf_counter() - started
            print(f"[SCORE] {completed}/{len(pending)} elapsed={elapsed:.1f}s", flush=True)


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p50": float(np.quantile(array, 0.50)),
        "p90": float(np.quantile(array, 0.90)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(array.max()),
    }


def _selector_summary(rows: Sequence[dict[str, Any]], selector: str) -> dict[str, Any]:
    selected = [row["selected"][selector] for row in rows]
    return {
        "teacher_logprob_abs_delta": _quantiles(
            [float(item["teacher_logprob_abs_delta"]) for item in selected]
        ),
        "student_logprob_abs_delta": _quantiles(
            [float(item["student_logprob_abs_delta"]) for item in selected]
        ),
        "descent_relative_error": _quantiles(
            [float(item["descent_relative_error"]) for item in selected]
        ),
        "descent_abs_delta": _quantiles(
            [float(item["descent_abs_delta"]) for item in selected]
        ),
        "same_descent_direction_rate": float(
            np.mean([bool(item["same_descent_direction"]) for item in selected])
        ),
        "caliper_coverage": {
            label: float(np.mean([bool(item[f"within_{label}_caliper"]) for item in selected]))
            for label in CALIPERS
        },
        "unique_candidate_tokens": len({int(item["token_id"]) for item in selected}),
        "most_common_candidates": [
            {"token": token, "count": count}
            for token, count in Counter(str(item.get("token_text", "")) for item in selected).most_common(10)
        ],
    }


def _cluster_bootstrap_coverage(
    rows: Sequence[dict[str, Any]],
    *,
    selector: str,
    caliper: str,
    replicates: int,
    seed: int,
) -> dict[str, float]:
    by_uid: dict[str, list[float]] = defaultdict(list)
    key = f"within_{caliper}_caliper"
    for row in rows:
        by_uid[str(row["uid"])].append(float(bool(row["selected"][selector][key])))
    clusters = [np.asarray(values, dtype=np.float64) for _, values in sorted(by_uid.items())]
    rng = np.random.default_rng(int(seed))
    draws = np.empty(int(replicates), dtype=np.float64)
    for index in range(int(replicates)):
        sampled = rng.integers(0, len(clusters), size=len(clusters))
        draws[index] = float(np.concatenate([clusters[i] for i in sampled]).mean())
    return {
        "mean": float(np.mean([value for cluster in clusters for value in cluster])),
        "ci95_low": float(np.quantile(draws, 0.025)),
        "ci95_high": float(np.quantile(draws, 0.975)),
        "unique_prompt_clusters": len(clusters),
    }


def command_summarize(args: argparse.Namespace) -> None:
    all_rows: list[dict[str, Any]] = []
    for path in args.scores:
        all_rows.extend(read_jsonl(path))
    if not all_rows:
        raise RuntimeError("no score rows")
    if any(int(row.get("audit_schema_version", -1)) != AUDIT_SCHEMA_VERSION for row in all_rows):
        raise RuntimeError("score schema mismatch")
    seeds = sorted({int(row["student_seed"]) for row in all_rows})
    if args.expected_student_seeds and seeds != sorted(args.expected_student_seeds):
        raise RuntimeError(f"student seeds {seeds} != expected {sorted(args.expected_student_seeds)}")
    by_seed = defaultdict(list)
    for row in all_rows:
        by_seed[int(row["student_seed"])].append(row)
    per_seed_counts = {seed: len(rows) for seed, rows in sorted(by_seed.items())}
    if any(count != int(args.expected_per_seed) for count in per_seed_counts.values()):
        raise RuntimeError(
            f"per-seed counts {per_seed_counts} do not match expected {args.expected_per_seed}"
        )
    policy_hashes = {str(row["candidate_policy_sha256"]) for row in all_rows}
    if len(policy_hashes) != 1:
        raise RuntimeError(f"mixed candidate policies: {policy_hashes}")

    primary_rows = [row for row in all_rows if bool(row["primary_matchability_pair"])]
    if not primary_rows:
        raise RuntimeError("no primary matchability pairs")
    selectors = ("teacher_probability", "joint_probability", "joint_probability_descent")
    selector_summaries = {
        selector: _selector_summary(primary_rows, selector) for selector in selectors
    }
    per_seed_primary = {
        str(seed): [row for row in rows if bool(row["primary_matchability_pair"])]
        for seed, rows in sorted(by_seed.items())
    }
    per_seed_primary_coverage = {
        seed: float(
            np.mean(
                [
                    bool(row["selected"]["joint_probability_descent"]["within_primary_caliper"])
                    for row in rows
                ]
            )
        )
        for seed, rows in per_seed_primary.items()
    }
    primary_selector = selector_summaries["joint_probability_descent"]
    pooled_primary_coverage = float(primary_selector["caliper_coverage"]["primary"])
    same_direction_rate = float(primary_selector["same_descent_direction_rate"])
    passes_gate = bool(
        pooled_primary_coverage >= PRIMARY_POOLED_COVERAGE_GATE
        and min(per_seed_primary_coverage.values()) >= PRIMARY_PER_SEED_COVERAGE_GATE
        and same_direction_rate >= PRIMARY_DIRECTION_GATE
    )
    bootstrap = _cluster_bootstrap_coverage(
        primary_rows,
        selector="joint_probability_descent",
        caliper="primary",
        replicates=args.bootstrap_replicates,
        seed=args.bootstrap_seed,
    )
    summary = {
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "scores": [str(path) for path in args.scores],
        "student_seeds": seeds,
        "pairs": len(all_rows),
        "unique_prompts": len({str(row["uid"]) for row in all_rows}),
        "primary_pair_definition": {
            "tool_omitted_from_teacher_top32": True,
            "student_tool_logprob_greater_than_teacher": True,
            "target_injected_descent_less_than": -PRIMARY_DESCENT_FLOOR,
        },
        "primary_pairs": len(primary_rows),
        "primary_pair_rate": len(primary_rows) / len(all_rows),
        "calipers": CALIPERS,
        "gate": {
            "pooled_primary_coverage_min": PRIMARY_POOLED_COVERAGE_GATE,
            "per_seed_primary_coverage_min": PRIMARY_PER_SEED_COVERAGE_GATE,
            "same_direction_rate_min": PRIMARY_DIRECTION_GATE,
            "observed_pooled_primary_coverage": pooled_primary_coverage,
            "observed_per_seed_primary_coverage": per_seed_primary_coverage,
            "observed_same_direction_rate": same_direction_rate,
            "passes": passes_gate,
        },
        "primary_coverage_cluster_bootstrap": bootstrap,
        "selectors_on_primary_pairs": selector_summaries,
        "target": {
            "teacher_tool_logprob": _quantiles(
                [float(row["teacher_tool_logprob"]) for row in primary_rows]
            ),
            "student_tool_logprob": _quantiles(
                [float(row["student_tool_logprob"]) for row in primary_rows]
            ),
            "target_injected_descent": _quantiles(
                [float(row["target_injected_descent"]) for row in primary_rows]
            ),
        },
        "candidate_policy_sha256": next(iter(policy_hashes)),
        "conclusion": (
            "The frozen audit passes the pre-registered matchability gate; proceed to a seed-42 "
            "training control using the locked joint probability/descent selector."
            if passes_gate
            else "The frozen audit does not pass the pre-registered matchability gate; do not label "
            "the proposed training control gradient-matched without revising the selector or claim."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Student/gradient-matched non-tool placebo frozen audit",
        "",
        f"Matched teacher--student pairs: {len(all_rows)} ({len(seeds)} seeds)",
        f"Primary pairs: {len(primary_rows)} ({len(primary_rows) / len(all_rows):.1%})",
        "",
        "Primary pairs omit the tool coordinate from teacher top-32, have student overestimation, "
        f"and exact-insertion descent below {-PRIMARY_DESCENT_FLOOR:g}.",
        "",
        "| Selector | Teacher LP delta p50/p90 | Student LP delta p50/p90 | Descent rel. err. p50/p90 | Direction match | 0.10 / 0.25 / 0.50 coverage |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "teacher_probability": "Teacher probability only",
        "joint_probability": "Teacher + student probability",
        "joint_probability_descent": "Teacher + student + descent",
    }
    for selector in selectors:
        item = selector_summaries[selector]
        coverage = item["caliper_coverage"]
        lines.append(
            f"| {labels[selector]} | "
            f"{item['teacher_logprob_abs_delta']['p50']:.4f}/{item['teacher_logprob_abs_delta']['p90']:.4f} | "
            f"{item['student_logprob_abs_delta']['p50']:.4f}/{item['student_logprob_abs_delta']['p90']:.4f} | "
            f"{item['descent_relative_error']['p50']:.3f}/{item['descent_relative_error']['p90']:.3f} | "
            f"{item['same_descent_direction_rate']:.1%} | "
            f"{coverage['strict']:.1%} / {coverage['primary']:.1%} / {coverage['loose']:.1%} |"
        )
    lines.extend(
        [
            "",
            "## Pre-registered feasibility gate",
            "",
            f"- Pooled 0.25-caliper coverage: {pooled_primary_coverage:.1%} "
            f"(required {PRIMARY_POOLED_COVERAGE_GATE:.0%})",
            "- Per-seed 0.25-caliper coverage: "
            + ", ".join(f"{seed}={value:.1%}" for seed, value in per_seed_primary_coverage.items())
            + f" (each required {PRIMARY_PER_SEED_COVERAGE_GATE:.0%})",
            f"- Same descent direction: {same_direction_rate:.1%} "
            f"(required {PRIMARY_DIRECTION_GATE:.0%})",
            f"- Prompt-cluster bootstrap 95% CI: [{bootstrap['ci95_low']:.1%}, {bootstrap['ci95_high']:.1%}]",
            f"- **Gate: {'PASS' if passes_gate else 'FAIL'}**",
            "",
            f"Conclusion: **{summary['conclusion']}**",
            "",
            "The teacher-only selector reproduces the existing placebo principle and serves as a "
            "sanity baseline. Candidate token IDs and decoded pieces are retained per pair for audit.",
            "",
        ]
    )
    (args.output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    score = subparsers.add_parser("score")
    score.add_argument("--generations", type=Path, required=True)
    score.add_argument("--teacher-model", type=Path, required=True)
    score.add_argument("--student-model", type=Path, required=True)
    score.add_argument("--student-seed", type=int, required=True)
    score.add_argument("--run-name", required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    score.add_argument("--beta", type=float, default=0.5)
    score.add_argument("--temperature", type=float, default=0.9)
    score.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    score.add_argument("--batch-size", type=int, default=1)
    score.add_argument("--max-samples", type=int)
    score.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    score.set_defaults(func=command_score)

    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--scores", type=Path, nargs="+", required=True)
    summarize.add_argument("--output-dir", type=Path, required=True)
    summarize.add_argument("--expected-student-seeds", type=int, nargs="+")
    summarize.add_argument("--expected-per-seed", type=int, default=500)
    summarize.add_argument("--bootstrap-replicates", type=int, default=5000)
    summarize.add_argument("--bootstrap-seed", type=int, default=20260826)
    summarize.set_defaults(func=command_summarize)
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
