#!/usr/bin/env python3
"""Frozen audit for an identity-rerouted logit-gradient control.

The synthetic control uses the exact ``<tool_call>`` student logit and teacher
log-probability in the forward JSD, but redirects the selected-coordinate
backward gradient to a legal non-tool token through a straight-through proxy.
It therefore targets exact loss and logit-gradient-dose equivalence, not full
parameter-gradient equivalence.
"""

from __future__ import annotations

import argparse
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

from gradient_matched_placebo_audit import build_allowed_candidate_mask  # noqa: E402
from mode_mismatch_replay import _append_jsonl, read_jsonl  # noqa: E402
from topk_support_sensitivity import (  # noqa: E402
    _first_logits,
    _load_model,
    _validated_student_seed,
)


AUDIT_SCHEMA_VERSION = 1
DEFAULT_TOPK = 32
PRIMARY_DESCENT_FLOOR = 1e-4
EQUIVALENCE_ATOL = 1e-7
NORM_RTOL = 1e-6
ZERO_ATOL = 1e-12


def _jsd_loss(student_support, teacher_support, *, beta: float, temperature: float):
    """Differentiable training-form JSD on one retained support."""
    import torch.nn.functional as F

    if not 0.0 < beta < 1.0:
        raise ValueError("beta must lie strictly between zero and one")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    s_log = F.log_softmax(student_support.float() / temperature, dim=-1)
    t_log = F.log_softmax(teacher_support.detach().float() / temperature, dim=-1)
    s_prob = s_log.exp()
    t_prob = t_log.exp()
    mixture = beta * t_prob + (1.0 - beta) * s_prob
    mixture_log = mixture.clamp(min=1e-30).log()
    return beta * (t_prob * (t_log - mixture_log)).sum() + (1.0 - beta) * (
        s_prob * (s_log - mixture_log)
    ).sum()


def _select_probability_matched_candidate(
    teacher_logprobs,
    support_ids,
    allowed_candidate_mask,
    *,
    tool_token_id: int,
    target_token_id: int,
) -> int:
    """Select the legal non-tool tail token nearest the tool teacher LP."""
    import torch

    candidate_mask = allowed_candidate_mask.to(teacher_logprobs.device).clone()
    candidate_mask[support_ids] = False
    candidate_mask[int(tool_token_id)] = False
    if 0 <= int(target_token_id) < int(candidate_mask.numel()):
        candidate_mask[int(target_token_id)] = False
    if not candidate_mask.any():
        raise RuntimeError("candidate policy leaves no legal non-tool coordinate")
    delta = (teacher_logprobs - teacher_logprobs[int(tool_token_id)]).abs()
    score = torch.where(candidate_mask, delta, torch.full_like(delta, float("inf")))
    return int(torch.argmin(score).item())


def score_identity_rerouting(
    student_logits,
    teacher_logits,
    *,
    tool_token_id: int,
    target_token_id: int,
    allowed_candidate_mask,
    output_weight=None,
    tokenizer=None,
    topk: int = DEFAULT_TOPK,
    beta: float = 0.5,
    temperature: float = 0.9,
) -> dict[str, Any]:
    """Compare exact tool insertion with selected-coordinate gradient rerouting."""
    import torch
    import torch.nn.functional as F

    student_logits = student_logits.detach().float()
    teacher_logits = teacher_logits.detach().float()
    if student_logits.ndim != 1 or teacher_logits.ndim != 1:
        raise ValueError("student and teacher logits must be one-dimensional")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher vocabulary sizes differ")
    if allowed_candidate_mask.shape != student_logits.shape:
        raise ValueError("candidate mask must match the model vocabulary")

    teacher_logprobs = F.log_softmax(teacher_logits, dim=-1)
    student_logprobs = F.log_softmax(student_logits, dim=-1)
    support_ids = torch.topk(teacher_logits, k=int(topk), dim=-1).indices
    tool_matches = (support_ids == int(tool_token_id)).nonzero(as_tuple=False).flatten()
    tool_in_topk = bool(tool_matches.numel())
    target_teacher_logprob = float(teacher_logprobs[int(tool_token_id)].cpu().item())
    target_student_logprob = float(student_logprobs[int(tool_token_id)].cpu().item())
    result: dict[str, Any] = {
        "vocab_size": int(student_logits.numel()),
        "topk": int(topk),
        "temperature": float(temperature),
        "beta": float(beta),
        "tool_token_id": int(tool_token_id),
        "target_token_id": int(target_token_id),
        "tool_in_teacher_topk": tool_in_topk,
        "teacher_tool_logprob": target_teacher_logprob,
        "student_tool_logprob": target_student_logprob,
        "student_overestimates_tool": bool(
            target_student_logprob > target_teacher_logprob
        ),
        "eligible_for_rerouting": not tool_in_topk,
    }
    if tool_in_topk:
        result["primary_pair"] = False
        return result

    candidate_id = _select_probability_matched_candidate(
        teacher_logprobs,
        support_ids,
        allowed_candidate_mask,
        tool_token_id=tool_token_id,
        target_token_id=target_token_id,
    )
    augmented_ids = torch.cat(
        [support_ids, torch.tensor([tool_token_id], device=support_ids.device)]
    )
    teacher_support = teacher_logprobs[augmented_ids]

    exact_logits = student_logits.clone().requires_grad_(True)
    exact_loss = _jsd_loss(
        exact_logits[augmented_ids],
        teacher_support,
        beta=beta,
        temperature=temperature,
    )
    (exact_gradient,) = torch.autograd.grad(exact_loss, exact_logits)

    rerouted_logits = student_logits.clone().requires_grad_(True)
    # Forward value equals z_tool exactly; backward derivative is one only for
    # z_candidate.  The tool coordinate is intentionally detached.
    proxy = (
        rerouted_logits[int(tool_token_id)].detach()
        + rerouted_logits[candidate_id]
        - rerouted_logits[candidate_id].detach()
    )
    rerouted_support = torch.cat([rerouted_logits[support_ids], proxy.unsqueeze(0)])
    rerouted_loss = _jsd_loss(
        rerouted_support,
        teacher_support,
        beta=beta,
        temperature=temperature,
    )
    (rerouted_gradient,) = torch.autograd.grad(rerouted_loss, rerouted_logits)

    exact_coefficients = torch.cat(
        [exact_gradient[support_ids], exact_gradient[int(tool_token_id)].unsqueeze(0)]
    )
    rerouted_coefficients = torch.cat(
        [rerouted_gradient[support_ids], rerouted_gradient[candidate_id].unsqueeze(0)]
    )
    exact_unexpected = exact_gradient.clone()
    exact_unexpected[support_ids] = 0.0
    exact_unexpected[int(tool_token_id)] = 0.0
    rerouted_unexpected = rerouted_gradient.clone()
    rerouted_unexpected[support_ids] = 0.0
    rerouted_unexpected[candidate_id] = 0.0

    exact_l1 = float(exact_gradient.abs().sum().cpu().item())
    rerouted_l1 = float(rerouted_gradient.abs().sum().cpu().item())
    exact_l2 = float(torch.linalg.vector_norm(exact_gradient).cpu().item())
    rerouted_l2 = float(torch.linalg.vector_norm(rerouted_gradient).cpu().item())
    exact_descent = float((-exact_gradient[int(tool_token_id)]).cpu().item())
    rerouted_descent = float((-rerouted_gradient[candidate_id]).cpu().item())
    loss_abs_error = abs(float(exact_loss.cpu().item()) - float(rerouted_loss.cpu().item()))
    support_gradient_max_abs_error = float(
        (exact_coefficients - rerouted_coefficients).abs().max().cpu().item()
    )
    l1_relative_error = abs(exact_l1 - rerouted_l1) / max(exact_l1, 1e-30)
    l2_relative_error = abs(exact_l2 - rerouted_l2) / max(exact_l2, 1e-30)
    rerouted_tool_gradient_abs = float(
        rerouted_gradient[int(tool_token_id)].abs().cpu().item()
    )
    exact_candidate_gradient_abs = float(exact_gradient[candidate_id].abs().cpu().item())
    exact_unexpected_gradient_max_abs = float(exact_unexpected.abs().max().cpu().item())
    rerouted_unexpected_gradient_max_abs = float(
        rerouted_unexpected.abs().max().cpu().item()
    )
    passes = bool(
        loss_abs_error <= EQUIVALENCE_ATOL
        and support_gradient_max_abs_error <= EQUIVALENCE_ATOL
        and l1_relative_error <= NORM_RTOL
        and l2_relative_error <= NORM_RTOL
        and rerouted_tool_gradient_abs <= ZERO_ATOL
        and exact_candidate_gradient_abs <= ZERO_ATOL
        and exact_unexpected_gradient_max_abs <= ZERO_ATOL
        and rerouted_unexpected_gradient_max_abs <= ZERO_ATOL
    )

    candidate: dict[str, Any] = {
        "token_id": candidate_id,
        "teacher_logprob": float(teacher_logprobs[candidate_id].cpu().item()),
        "student_logprob": float(student_logprobs[candidate_id].cpu().item()),
        "teacher_logprob_abs_delta": abs(
            float(teacher_logprobs[candidate_id].cpu().item()) - target_teacher_logprob
        ),
    }
    if tokenizer is not None:
        candidate["token_text"] = tokenizer.decode(
            [candidate_id], skip_special_tokens=False
        )
        candidate["token_piece"] = str(tokenizer.convert_ids_to_tokens(candidate_id))

    parameter_interface: dict[str, Any] = {
        "selected_output_row_gradient_norm_ratio": 1.0,
        "selected_output_row_gradient_cosine": 0.0,
    }
    if output_weight is not None:
        tool_weight = output_weight[int(tool_token_id)].detach().float()
        candidate_weight = output_weight[candidate_id].detach().float()
        tool_norm = float(torch.linalg.vector_norm(tool_weight).cpu().item())
        candidate_norm = float(torch.linalg.vector_norm(candidate_weight).cpu().item())
        parameter_interface.update(
            {
                "tool_output_weight_norm": tool_norm,
                "candidate_output_weight_norm": candidate_norm,
                "selected_hidden_gradient_norm_ratio": candidate_norm
                / max(tool_norm, 1e-30),
                "selected_hidden_gradient_cosine": float(
                    F.cosine_similarity(tool_weight, candidate_weight, dim=0).cpu().item()
                ),
            }
        )

    result.update(
        {
            "candidate": candidate,
            "exact_loss": float(exact_loss.cpu().item()),
            "rerouted_loss": float(rerouted_loss.cpu().item()),
            "loss_abs_error": loss_abs_error,
            "exact_tool_descent": exact_descent,
            "rerouted_candidate_descent": rerouted_descent,
            "support_gradient_max_abs_error": support_gradient_max_abs_error,
            "rerouted_tool_gradient_abs": rerouted_tool_gradient_abs,
            "exact_candidate_gradient_abs": exact_candidate_gradient_abs,
            "exact_unexpected_gradient_max_abs": exact_unexpected_gradient_max_abs,
            "rerouted_unexpected_gradient_max_abs": rerouted_unexpected_gradient_max_abs,
            "exact_logit_gradient_l1": exact_l1,
            "rerouted_logit_gradient_l1": rerouted_l1,
            "logit_gradient_l1_relative_error": l1_relative_error,
            "exact_logit_gradient_l2": exact_l2,
            "rerouted_logit_gradient_l2": rerouted_l2,
            "logit_gradient_l2_relative_error": l2_relative_error,
            "parameter_interface": parameter_interface,
            "primary_pair": bool(
                target_student_logprob > target_teacher_logprob
                and exact_descent < -PRIMARY_DESCENT_FLOOR
            ),
            "passes_equivalence_gate": passes,
        }
    )
    return result


def _validated_resume_uids(
    path: Path,
    *,
    run_name: str,
    student_seed: int,
    teacher_model: Path,
    student_model: Path,
    generations: Path,
    topk: int,
    beta: float,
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
        "topk": int(topk),
        "beta": float(beta),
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
            topk=args.topk,
            beta=args.beta,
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
    if int(student.config.vocab_size) != int(allowed_mask.numel()):
        raise RuntimeError("candidate mask and model vocabulary sizes differ")
    output_weight = student.get_output_embeddings().weight.detach()
    tied_embeddings = bool(
        student.get_input_embeddings().weight.data_ptr()
        == student.get_output_embeddings().weight.data_ptr()
    )
    allowed_mask = allowed_mask.to(student.device)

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
            teacher_logits = torch.cat([_first_logits(teacher, [row]) for row in batch])
            student_logits = torch.cat([_first_logits(student, [row]) for row in batch])

        for row, t_logits, s_logits in zip(batch, teacher_logits, student_logits):
            completion_ids = row.get("completion_token_ids") or []
            if not completion_ids:
                raise RuntimeError(f"row {row.get('uid')} has no completion token")
            metrics = score_identity_rerouting(
                s_logits,
                t_logits,
                tool_token_id=tool_token_id,
                target_token_id=int(completion_ids[0]),
                allowed_candidate_mask=allowed_mask,
                output_weight=output_weight,
                tokenizer=tokenizer,
                topk=args.topk,
                beta=args.beta,
                temperature=args.temperature,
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
                    "tied_input_output_embeddings": tied_embeddings,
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
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        by_seed[int(row["student_seed"])].append(row)
    counts = {seed: len(rows) for seed, rows in sorted(by_seed.items())}
    if any(count != int(args.expected_per_seed) for count in counts.values()):
        raise RuntimeError(f"per-seed counts {counts} != expected {args.expected_per_seed}")
    if len({str(row["candidate_policy_sha256"]) for row in all_rows}) != 1:
        raise RuntimeError("mixed candidate policies")
    tied_embedding_values = {
        bool(row["tied_input_output_embeddings"]) for row in all_rows
    }
    if len(tied_embedding_values) != 1:
        raise RuntimeError(f"mixed tied-embedding states: {tied_embedding_values}")
    tied_input_output_embeddings = next(iter(tied_embedding_values))

    eligible = [row for row in all_rows if bool(row["eligible_for_rerouting"])]
    primary = [row for row in eligible if bool(row["primary_pair"])]
    if not eligible or not primary:
        raise RuntimeError("audit has no eligible or primary pairs")
    per_seed_eligible = {
        str(seed): [row for row in rows if bool(row["eligible_for_rerouting"])]
        for seed, rows in sorted(by_seed.items())
    }
    per_seed_pass_rate = {
        seed: float(np.mean([bool(row["passes_equivalence_gate"]) for row in rows]))
        for seed, rows in per_seed_eligible.items()
    }
    eligible_pass_rate = float(
        np.mean([bool(row["passes_equivalence_gate"]) for row in eligible])
    )
    primary_pass_rate = float(
        np.mean([bool(row["passes_equivalence_gate"]) for row in primary])
    )
    passes = bool(
        eligible_pass_rate == 1.0
        and primary_pass_rate == 1.0
        and min(per_seed_pass_rate.values()) == 1.0
    )
    metric_names = (
        "loss_abs_error",
        "support_gradient_max_abs_error",
        "rerouted_tool_gradient_abs",
        "exact_candidate_gradient_abs",
        "exact_unexpected_gradient_max_abs",
        "rerouted_unexpected_gradient_max_abs",
        "logit_gradient_l1_relative_error",
        "logit_gradient_l2_relative_error",
    )
    exactness = {
        name: _quantiles([float(row[name]) for row in eligible]) for name in metric_names
    }
    hidden_norm_ratio = [
        float(row["parameter_interface"]["selected_hidden_gradient_norm_ratio"])
        for row in eligible
    ]
    hidden_cosine = [
        float(row["parameter_interface"]["selected_hidden_gradient_cosine"])
        for row in eligible
    ]
    candidate_counts = Counter(
        str(row["candidate"].get("token_text", "")) for row in eligible
    )
    summary = {
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "scores": [str(path) for path in args.scores],
        "student_seeds": seeds,
        "pairs": len(all_rows),
        "unique_prompts": len({str(row["uid"]) for row in all_rows}),
        "eligible_pairs": len(eligible),
        "primary_pairs": len(primary),
        "gate": {
            "equivalence_atol": EQUIVALENCE_ATOL,
            "norm_rtol": NORM_RTOL,
            "zero_atol": ZERO_ATOL,
            "required_eligible_pass_rate": 1.0,
            "required_primary_pass_rate": 1.0,
            "observed_eligible_pass_rate": eligible_pass_rate,
            "observed_primary_pass_rate": primary_pass_rate,
            "observed_per_seed_eligible_pass_rate": per_seed_pass_rate,
            "passes": passes,
        },
        "exactness_on_eligible_pairs": exactness,
        "parameter_interface_on_eligible_pairs": {
            "tied_input_output_embeddings": tied_input_output_embeddings,
            "selected_output_row_gradient_norm_ratio": 1.0,
            "selected_output_row_gradient_cosine": 0.0,
            "selected_hidden_gradient_norm_ratio": _quantiles(hidden_norm_ratio),
            "selected_hidden_gradient_cosine": _quantiles(hidden_cosine),
            "interpretation": (
                "Logit-gradient coefficients are exactly rerouted, but the selected hidden-state "
                "gradient contribution changes from g*W_tool to g*W_candidate; this audit does "
                "not claim full-parameter-gradient equality."
            ),
        },
        "candidate_policy_sha256": next(
            iter({str(row["candidate_policy_sha256"]) for row in all_rows})
        ),
        "unique_candidate_tokens": len(
            {int(row["candidate"]["token_id"]) for row in eligible}
        ),
        "most_common_candidates": [
            {"token": token, "count": count}
            for token, count in candidate_counts.most_common(10)
        ],
        "conclusion": (
            "The identity-rerouted construction passes exact frozen logit-gradient equivalence; "
            "it is eligible for a seed-42 pilot as a synthetic diagnostic control."
            if passes
            else "The identity-rerouted construction fails frozen equivalence; do not modify or "
            "launch training until the implementation discrepancy is resolved."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Identity-rerouted logit-gradient frozen audit",
        "",
        f"Pairs: {len(all_rows)} ({len(seeds)} seeds; {summary['unique_prompts']} unique prompts)",
        f"Eligible tool-omitted pairs: {len(eligible)}",
        f"Primary overestimated/descent pairs: {len(primary)}",
        "",
        "| Check | Maximum error | Tolerance |",
        "|---|---:|---:|",
        f"| Forward JSD loss | {exactness['loss_abs_error']['max']:.3e} | {EQUIVALENCE_ATOL:.1e} |",
        f"| Support-gradient coefficient vector | {exactness['support_gradient_max_abs_error']['max']:.3e} | {EQUIVALENCE_ATOL:.1e} |",
        f"| Rerouted direct tool gradient | {exactness['rerouted_tool_gradient_abs']['max']:.3e} | {ZERO_ATOL:.1e} |",
        f"| Exact direct candidate gradient | {exactness['exact_candidate_gradient_abs']['max']:.3e} | {ZERO_ATOL:.1e} |",
        f"| Exact unexpected gradient | {exactness['exact_unexpected_gradient_max_abs']['max']:.3e} | {ZERO_ATOL:.1e} |",
        f"| Rerouted unexpected gradient | {exactness['rerouted_unexpected_gradient_max_abs']['max']:.3e} | {ZERO_ATOL:.1e} |",
        f"| Logit-gradient L1 relative error | {exactness['logit_gradient_l1_relative_error']['max']:.3e} | {NORM_RTOL:.1e} |",
        f"| Logit-gradient L2 relative error | {exactness['logit_gradient_l2_relative_error']['max']:.3e} | {NORM_RTOL:.1e} |",
        "",
        "## Gate",
        "",
        f"- Eligible pass rate: {eligible_pass_rate:.1%} (required 100%)",
        f"- Primary pass rate: {primary_pass_rate:.1%} (required 100%)",
        "- Per-seed eligible pass rate: "
        + ", ".join(f"{seed}={rate:.1%}" for seed, rate in per_seed_pass_rate.items()),
        f"- **Gate: {'PASS' if passes else 'FAIL'}**",
        "",
        "## Parameter-interface boundary",
        "",
        "The selected output-row gradient norm is preserved exactly, but the hidden-state "
        "contribution changes from `g*W_tool` to `g*W_candidate`. Across eligible pairs, the "
        f"weight-norm ratio has median {np.median(hidden_norm_ratio):.4f}, and the row cosine has "
        f"median {np.median(hidden_cosine):.4f}. Input/output embeddings are "
        f"{'tied' if tied_input_output_embeddings else 'untied'} in these checkpoints. This is "
        "a logit-gradient control, not a full-parameter-gradient match.",
        "",
        f"Conclusion: **{summary['conclusion']}**",
    ]
    (args.output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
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
    score.add_argument("--batch-size", type=int, default=1)
    score.add_argument("--max-samples", type=int)
    score.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    score.set_defaults(func=command_score)

    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--scores", type=Path, nargs="+", required=True)
    summarize.add_argument("--output-dir", type=Path, required=True)
    summarize.add_argument("--expected-student-seeds", type=int, nargs="+")
    summarize.add_argument("--expected-per-seed", type=int, default=500)
    summarize.set_defaults(func=command_summarize)
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
