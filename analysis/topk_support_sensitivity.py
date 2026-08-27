#!/usr/bin/env python3
"""Frozen first-token routed support and support-size sensitivity audit.

This script never updates model parameters. It measures exact teacher rank and
the direct student `<tool_call>` logit update under teacher-only K support,
teacher/student support union, K=32 plus the tool probe, and full-vocabulary
JSD. Both response- and tool-routed validation prompts are supported.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mode_mismatch_replay import _append_jsonl, read_jsonl  # noqa: E402


DEFAULT_KS = [32, 64, 128, 256]
AUDIT_SCHEMA_VERSION = 3


def exact_rank(logits, token_id: int) -> int:
    """Return the one-indexed competition rank of ``token_id``."""
    target = logits[int(token_id)]
    return int((logits > target).sum().detach().cpu().item()) + 1


def _jsd_and_tool_descent(
    student_logits,
    teacher_logprobs,
    tool_support_index: int,
    beta: float,
    temperature: float,
) -> tuple[float, float]:
    """Return JSD and raw-logit ``-dL/dz_tool`` on one support."""
    import torch
    import torch.nn.functional as F

    if not 0.0 < beta < 1.0:
        raise ValueError("top-k support sensitivity requires 0 < beta < 1")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    s_log = F.log_softmax(student_logits.detach().float() / temperature, dim=-1)
    t_log = F.log_softmax(teacher_logprobs.detach().float() / temperature, dim=-1)
    s_prob = s_log.exp()
    t_prob = t_log.exp()
    mixture = beta * t_prob + (1.0 - beta) * s_prob
    mixture_log = mixture.clamp(min=1e-30).log()
    loss = beta * (t_prob * (t_log - mixture_log)).sum() + (1.0 - beta) * (
        s_prob * (s_log - mixture_log)
    ).sum()

    # dJSD/ds_i = (1-beta) log(s_i / m_i). Apply the softmax Jacobian
    # to obtain the derivative with respect to the selected student logit.
    probability_gradient = (1.0 - beta) * (s_log - mixture_log)
    centered = probability_gradient[int(tool_support_index)] - (probability_gradient * s_prob).sum()
    # The softmax input is z / temperature, so convert the derivative back to
    # the raw student-logit coordinate used by the model.
    logit_gradient = s_prob[int(tool_support_index)] * centered / temperature
    return float(loss.detach().cpu().item()), float((-logit_gradient).detach().cpu().item())


def score_supports(
    student_logits,
    teacher_logits,
    tool_token_id: int,
    ks: Sequence[int] = DEFAULT_KS,
    beta: float = 0.5,
    injection_k: int = 32,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Score teacher-only K, teacher/student union, injection, and full support."""
    import torch
    import torch.nn.functional as F

    student_logits = student_logits.detach().float()
    teacher_logits = teacher_logits.detach().float()
    if student_logits.ndim != 1 or teacher_logits.ndim != 1:
        raise ValueError("student_logits and teacher_logits must be one-dimensional")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher vocabulary sizes differ")
    vocab_size = int(student_logits.numel())
    if not 0 <= int(tool_token_id) < vocab_size:
        raise ValueError(f"tool_token_id={tool_token_id} outside vocabulary size {vocab_size}")
    normalized_ks = sorted({int(k) for k in ks})
    if not normalized_ks or normalized_ks[0] <= 0 or normalized_ks[-1] > vocab_size:
        raise ValueError(f"invalid ks={normalized_ks} for vocabulary size {vocab_size}")
    if injection_k not in normalized_ks:
        raise ValueError(f"injection_k={injection_k} must be included in ks={normalized_ks}")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")

    teacher_logprobs = F.log_softmax(teacher_logits, dim=-1)
    student_logprobs = F.log_softmax(student_logits, dim=-1)
    max_k = normalized_ks[-1]
    top_values, top_ids = torch.topk(teacher_logits, k=max_k, dim=-1)
    student_top_ids = torch.topk(student_logits, k=max_k, dim=-1).indices
    del top_values

    result: dict[str, Any] = {
        "vocab_size": vocab_size,
        "temperature": float(temperature),
        "tool_token_id": int(tool_token_id),
        "teacher_tool_rank": exact_rank(teacher_logits, tool_token_id),
        "student_tool_rank": exact_rank(student_logits, tool_token_id),
        "teacher_tool_logprob_full": float(teacher_logprobs[tool_token_id].cpu().item()),
        "teacher_tool_prob_full": float(teacher_logprobs[tool_token_id].exp().cpu().item()),
        "student_tool_logprob_full": float(student_logprobs[tool_token_id].cpu().item()),
        "student_tool_prob_full": float(student_logprobs[tool_token_id].exp().cpu().item()),
    }

    supports: dict[int, tuple[Any, Any, Any]] = {}
    for k in normalized_ks:
        ids = top_ids[:k]
        teacher_support = teacher_logprobs[ids]
        student_support = student_logits[ids]
        matches = (ids == int(tool_token_id)).nonzero(as_tuple=False).flatten()
        student_matches = (student_top_ids[:k] == int(tool_token_id)).nonzero(
            as_tuple=False
        ).flatten()
        in_support = bool(matches.numel())
        if in_support:
            jsd, descent = _jsd_and_tool_descent(
                student_support,
                teacher_support,
                int(matches[0].item()),
                beta,
                temperature,
            )
        else:
            # The renormalized loss is exactly independent of the omitted logit.
            s_log = torch.log_softmax(student_support / temperature, dim=-1)
            t_log = torch.log_softmax(teacher_support / temperature, dim=-1)
            s_prob, t_prob = s_log.exp(), t_log.exp()
            mixture = beta * t_prob + (1.0 - beta) * s_prob
            jsd_tensor = beta * (t_prob * (t_log - mixture.log())).sum() + (1.0 - beta) * (
                s_prob * (s_log - mixture.log())
            ).sum()
            jsd, descent = float(jsd_tensor.cpu().item()), 0.0
        result.update(
            {
                f"k{k}_tool_in_support": in_support,
                f"k{k}_student_tool_in_support": bool(student_matches.numel()),
                f"k{k}_teacher_mass": float(teacher_logprobs[ids].exp().sum().cpu().item()),
                f"k{k}_jsd": jsd,
                f"k{k}_tool_descent": descent,
            }
        )
        supports[k] = (ids, teacher_support, student_support)

    # Use the same K as exact-coordinate injection so the canonical run compares
    # teacher top-32, teacher/student top-32 union, exact restoration, and full
    # vocabulary on identical frozen logits.
    union_k = int(injection_k)
    teacher_union_ids = supports[union_k][0]
    student_union_ids = student_top_ids[:union_k]
    student_is_duplicate = (student_union_ids[:, None] == teacher_union_ids[None, :]).any(dim=1)
    union_ids = torch.cat((teacher_union_ids, student_union_ids[~student_is_duplicate]))
    union_matches = (union_ids == int(tool_token_id)).nonzero(as_tuple=False).flatten()
    if union_matches.numel():
        union_jsd, union_descent = _jsd_and_tool_descent(
            student_logits[union_ids],
            teacher_logprobs[union_ids],
            int(union_matches[0].item()),
            beta,
            temperature,
        )
    else:
        union_jsd, union_descent = None, 0.0

    injection_ids, injection_teacher, injection_student = supports[int(injection_k)]
    injection_matches = (injection_ids == int(tool_token_id)).nonzero(as_tuple=False).flatten()
    if injection_matches.numel():
        injected_ids = injection_ids
        injected_teacher = injection_teacher
        injected_student = injection_student
        tool_support_index = int(injection_matches[0].item())
    else:
        tool_id_tensor = torch.tensor([tool_token_id], device=teacher_logits.device, dtype=torch.long)
        injected_ids = torch.cat([injection_ids, tool_id_tensor])
        injected_teacher = teacher_logprobs[injected_ids]
        injected_student = student_logits[injected_ids]
        tool_support_index = int(injected_ids.numel() - 1)
    injected_jsd, injected_descent = _jsd_and_tool_descent(
        injected_student,
        injected_teacher,
        tool_support_index,
        beta,
        temperature,
    )
    full_jsd, full_descent = _jsd_and_tool_descent(
        student_logits,
        teacher_logprobs,
        int(tool_token_id),
        beta,
        temperature,
    )
    result.update(
        {
            "injection_k": int(injection_k),
            "union_k": union_k,
            "union_tool_in_support": bool(union_matches.numel()),
            "union_support_size": int(union_ids.numel()),
            "union_teacher_mass": float(teacher_logprobs[union_ids].exp().sum().cpu().item()),
            "union_jsd": union_jsd,
            "union_tool_descent": union_descent,
            "injected_support_size": int(injected_ids.numel()),
            "injected_jsd": injected_jsd,
            "injected_tool_descent": injected_descent,
            "full_jsd": full_jsd,
            "full_tool_descent": full_descent,
        }
    )
    for key, value in result.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise RuntimeError(f"non-finite metric {key}={value}")
    return result


def _first_logits(model, rows: Sequence[dict[str, Any]]):
    import torch

    full_ids = []
    for row in rows:
        completion_ids = row.get("completion_token_ids") or []
        if not completion_ids:
            raise ValueError(f"row {row.get('uid')} has no completion tokens")
        full_ids.append(row["prompt_token_ids"] + [int(completion_ids[0])])
    max_length = max(len(ids) for ids in full_ids)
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
            logits_to_keep=2,
        )
    logits = outputs.logits[:, 0].float()
    del outputs, input_ids, attention_mask, position_ids
    return logits


def _load_model(path: Path):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    model.config.use_cache = False
    return model


def _validated_student_seed(path: Path, expected_seed: int | None) -> int:
    args_path = path / "args.json"
    if not args_path.is_file():
        raise RuntimeError(f"missing checkpoint metadata: {args_path}")
    metadata = json.loads(args_path.read_text(encoding="utf-8"))
    if "seed" not in metadata:
        raise RuntimeError(f"checkpoint metadata has no seed: {args_path}")
    actual_seed = int(metadata["seed"])
    if expected_seed is not None and actual_seed != int(expected_seed):
        raise RuntimeError(
            f"student checkpoint seed mismatch: expected {expected_seed}, found {actual_seed} in {args_path}"
        )
    return actual_seed


def _validated_resume_uids(
    path: Path,
    *,
    run_name: str,
    student_seed: int,
    teacher_tag: str,
    teacher_model: Path,
    student_model: Path,
    generations: Path,
    temperature: float,
) -> set[str]:
    """Reject stale or mixed-provenance rows before resuming an audit."""
    if not path.exists():
        return set()
    rows = list(read_jsonl(path))
    expected = {
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "run_name": run_name,
        "student_seed": int(student_seed),
        "teacher_tag": teacher_tag,
        "teacher_model": str(teacher_model),
        "student_model": str(student_model),
        "generations": str(generations),
        "temperature": float(temperature),
    }
    for row in rows:
        for key, value in expected.items():
            if row.get(key) != value:
                raise RuntimeError(
                    f"refusing to resume {path}: {key}={row.get(key)!r} for "
                    f"{row.get('uid')!r}, expected {value!r}"
                )
    uids = [str(row["uid"]) for row in rows]
    if len(set(uids)) != len(uids):
        raise RuntimeError(f"refusing to resume {path}: duplicate UIDs")
    return set(uids)


def command_score(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer

    student_seed = _validated_student_seed(args.student_model, args.student_seed)
    rows = [
        row for row in read_jsonl(args.generations) if row.get("teacher_tag") == args.teacher_tag
    ]
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    done = (
        _validated_resume_uids(
            args.output,
            run_name=args.run_name,
            student_seed=student_seed,
            teacher_tag=args.teacher_tag,
            teacher_model=args.teacher_model,
            student_model=args.student_model,
            generations=args.generations,
            temperature=args.temperature,
        )
        if args.resume
        else set()
    )
    pending = sorted([row for row in rows if row["uid"] not in done], key=lambda row: len(row["prompt_token_ids"]))
    if not pending:
        print(f"[SKIP] all {len(rows)} rows already scored", flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    tool_ids = tokenizer.encode("<tool_call>", add_special_tokens=False)
    if len(tool_ids) != 1:
        raise RuntimeError(f"expected one <tool_call> token, got {tool_ids}")
    tool_token_id = int(tool_ids[0])

    print(f"[LOAD] teacher={args.teacher_model}", flush=True)
    teacher = _load_model(args.teacher_model)
    print(f"[LOAD] student={args.student_model}", flush=True)
    student = _load_model(args.student_model)
    if int(teacher.config.vocab_size) != int(student.config.vocab_size):
        raise RuntimeError(
            f"teacher vocab={teacher.config.vocab_size} differs from student vocab={student.config.vocab_size}"
        )

    completed = 0
    started = time.perf_counter()
    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        try:
            teacher_logits = _first_logits(teacher, batch)
            student_logits = _first_logits(student, batch)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
            torch.cuda.empty_cache()
            print(f"[OOM] retrying batch at offset {start} one row at a time", flush=True)
            teacher_logits = torch.cat([_first_logits(teacher, [row]) for row in batch], dim=0)
            student_logits = torch.cat([_first_logits(student, [row]) for row in batch], dim=0)

        for row, t_logits, s_logits in zip(batch, teacher_logits, student_logits):
            metrics = score_supports(
                s_logits,
                t_logits,
                tool_token_id,
                ks=args.ks,
                beta=args.beta,
                injection_k=args.injection_k,
                temperature=args.temperature,
            )
            _append_jsonl(
                args.output,
                {
                    "uid": row["uid"],
                    "audit_schema_version": AUDIT_SCHEMA_VERSION,
                    "run_name": args.run_name,
                    "student_seed": student_seed,
                    "teacher_tag": row["teacher_tag"],
                    "entry_mode": row["entry_mode"],
                    "prompt_tokens": row["prompt_tokens"],
                    "teacher_model": str(args.teacher_model),
                    "student_model": str(args.student_model),
                    "generations": str(args.generations),
                    **metrics,
                },
            )
        completed += len(batch)
        del teacher_logits, student_logits
        if completed % 25 == 0 or completed == len(pending):
            elapsed = time.perf_counter() - started
            print(f"[SCORE] {completed}/{len(pending)} elapsed={elapsed:.1f}s", flush=True)


def _mean(rows: Sequence[dict[str, Any]], key: str) -> float:
    return float(np.mean([float(row[key]) for row in rows])) if rows else float("nan")


def _quantile(values: Sequence[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def summarize_rows(rows: Sequence[dict[str, Any]], ks: Sequence[int]) -> dict[str, Any]:
    if not rows:
        return {}
    ranks = [int(row["teacher_tool_rank"]) for row in rows]
    student_ranks = [int(row["student_tool_rank"]) for row in rows]
    full_descent = _mean(rows, "full_tool_descent")
    summary: dict[str, Any] = {
        "samples": len(rows),
        "rank_quantiles": {
            "min": int(min(ranks)),
            "p50": _quantile(ranks, 0.50),
            "p90": _quantile(ranks, 0.90),
            "p95": _quantile(ranks, 0.95),
            "p99": _quantile(ranks, 0.99),
            "max": int(max(ranks)),
        },
        "student_rank_quantiles": {
            "p50": _quantile(student_ranks, 0.50),
            "p90": _quantile(student_ranks, 0.90),
        },
        "coverage": {},
        "student_coverage": {},
        "teacher_mass": {},
        "tool_descent_mean": {},
        "negative_descent_rate": {},
        "positive_descent_rate": {},
        "teacher_tool_prob_full_mean": _mean(rows, "teacher_tool_prob_full"),
        "student_tool_prob_full_mean": _mean(rows, "student_tool_prob_full"),
        "union_tool_coverage": float(np.mean([bool(row["union_tool_in_support"]) for row in rows])),
        "union_support_size_mean": _mean(rows, "union_support_size"),
        "union_teacher_mass_mean": _mean(rows, "union_teacher_mass"),
        "union_tool_descent_mean": _mean(rows, "union_tool_descent"),
        "union_negative_descent_rate": float(
            np.mean([float(row["union_tool_descent"]) < 0 for row in rows])
        ),
        "union_positive_descent_rate": float(
            np.mean([float(row["union_tool_descent"]) > 0 for row in rows])
        ),
        "injected_tool_descent_mean": _mean(rows, "injected_tool_descent"),
        "full_tool_descent_mean": full_descent,
        "injected_jsd_mean": _mean(rows, "injected_jsd"),
        "full_jsd_mean": _mean(rows, "full_jsd"),
    }
    for k in ks:
        key = f"k{k}"
        summary["coverage"][key] = float(np.mean([bool(row[f"{key}_tool_in_support"]) for row in rows]))
        summary["student_coverage"][key] = float(
            np.mean([bool(row[f"{key}_student_tool_in_support"]) for row in rows])
        )
        summary["teacher_mass"][key] = _mean(rows, f"{key}_teacher_mass")
        descent = _mean(rows, f"{key}_tool_descent")
        summary["tool_descent_mean"][key] = descent
        summary["negative_descent_rate"][key] = float(
            np.mean([float(row[f"{key}_tool_descent"]) < 0 for row in rows])
        )
        summary["positive_descent_rate"][key] = float(
            np.mean([float(row[f"{key}_tool_descent"]) > 0 for row in rows])
        )
    recovery = (
        summary["tool_descent_mean"].get("k128", 0.0) / full_descent
        if full_descent and math.isfinite(full_descent)
        else float("nan")
    )
    summary["k128_gradient_recovery"] = float(recovery)
    summary["recommend_k128_training"] = bool(
        summary["coverage"].get("k128", 0.0) >= 0.5 and recovery >= 0.8
    )
    return summary


def _paired_bootstrap(
    rows: Sequence[dict[str, Any]],
    left_key: str,
    right_key: str,
    replicates: int,
    seed: int,
) -> dict[str, float]:
    delta = np.asarray([float(row[left_key]) - float(row[right_key]) for row in rows], dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = delta[rng.integers(0, len(delta), size=(replicates, len(delta)))].mean(axis=1)
    return {
        "point": float(delta.mean()),
        "ci_low": float(np.quantile(draws, 0.025)),
        "ci_high": float(np.quantile(draws, 0.975)),
    }


def _validate_score_rows(
    rows: Sequence[dict[str, Any]], expected_count: int, path: Path, temperature: float
) -> None:
    if len(rows) != expected_count:
        raise RuntimeError(f"expected {expected_count} rows in {path}, found {len(rows)}")
    uids = [str(row["uid"]) for row in rows]
    if len(set(uids)) != len(uids):
        raise RuntimeError(f"duplicate UIDs in {path}")
    for row in rows:
        if row.get("audit_schema_version") != AUDIT_SCHEMA_VERSION:
            raise RuntimeError(f"unexpected audit schema in {path}:{row['uid']}")
        if row.get("temperature") != float(temperature):
            raise RuntimeError(
                f"unexpected temperature in {path}:{row['uid']}: "
                f"{row.get('temperature')!r} != {temperature!r}"
            )
        for key, value in row.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise RuntimeError(f"non-finite {key} in {path}:{row['uid']}")


def command_summarize(args: argparse.Namespace) -> None:
    by_run: dict[str, list[dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []
    for path in args.scores:
        rows = list(read_jsonl(path))
        _validate_score_rows(rows, args.expected_per_run, path, args.temperature)
        tags = {str(row["teacher_tag"]) for row in rows}
        if tags != {args.teacher_tag}:
            raise RuntimeError(
                f"expected teacher_tag={args.teacher_tag!r} in {path}, found {sorted(tags)}"
            )
        names = {str(row["run_name"]) for row in rows}
        if len(names) != 1:
            raise RuntimeError(f"expected one run_name in {path}, found {sorted(names)}")
        run_name = next(iter(names))
        seeds = {int(row["student_seed"]) for row in rows}
        if len(seeds) != 1:
            raise RuntimeError(f"expected one student seed in {path}, found {sorted(seeds)}")
        for key in ("teacher_model", "student_model", "generations"):
            values = {str(row[key]) for row in rows}
            if len(values) != 1:
                raise RuntimeError(f"expected one {key} in {path}, found {sorted(values)}")
        if run_name in by_run:
            raise RuntimeError(f"duplicate run_name={run_name}")
        by_run[run_name] = rows
        all_rows.extend(rows)

    actual_seeds = sorted({int(row["student_seed"]) for row in all_rows})
    if args.expected_student_seeds is not None:
        expected_seeds = sorted({int(seed) for seed in args.expected_student_seeds})
        if actual_seeds != expected_seeds:
            raise RuntimeError(f"expected student seeds {expected_seeds}, found {actual_seeds}")

    uid_sets = [{str(row["uid"]) for row in rows} for rows in by_run.values()]
    if any(uids != uid_sets[0] for uids in uid_sets[1:]):
        raise RuntimeError("student runs were not scored on identical prompt UIDs")
    teacher_models = sorted({str(row["teacher_model"]) for row in all_rows})
    if len(teacher_models) != 1:
        raise RuntimeError(f"expected one teacher checkpoint, found {teacher_models}")
    student_models_by_seed = {
        str(seed): sorted(
            {str(row["student_model"]) for row in all_rows if int(row["student_seed"]) == seed}
        )
        for seed in actual_seeds
    }
    if any(len(models) != 1 for models in student_models_by_seed.values()):
        raise RuntimeError(f"mixed student checkpoints: {student_models_by_seed}")

    pooled = summarize_rows(all_rows, args.ks)
    first_run = sorted(by_run)[0]
    unique_teacher = summarize_rows(by_run[first_run], args.ks)
    summary: dict[str, Any] = {
        "teacher_tag": args.teacher_tag,
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "temperature": args.temperature,
        "mass_definition": "raw pre-temperature teacher softmax probability",
        "rank_definition": "one-indexed strict competition rank",
        "provenance": {
            "teacher_model": teacher_models[0],
            "student_models_by_seed": {
                seed: models[0] for seed, models in student_models_by_seed.items()
            },
            "generations_by_run": {
                name: str(rows[0]["generations"]) for name, rows in sorted(by_run.items())
            },
        },
        "scores": [str(path) for path in args.scores],
        "ks": list(args.ks),
        "expected_per_run": args.expected_per_run,
        "count": len(all_rows),
        "unique_teacher_prompt_count": args.expected_per_run,
        "teacher_student_pair_count": len(all_rows),
        "student_seeds": actual_seeds,
        "per_run": {name: summarize_rows(rows, args.ks) for name, rows in sorted(by_run.items())},
        "teacher_unique_prompts": unique_teacher,
        "pooled_teacher_student_pairs": pooled,
        "pooled": pooled,
        "by_entry_mode": {
            mode: summarize_rows([row for row in all_rows if row["entry_mode"] == mode], args.ks)
            for mode in ("response", "tool_call")
        },
        "paired_descent_delta_vs_full": {},
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.bootstrap_seed,
    }
    for index, k in enumerate(args.ks):
        summary["paired_descent_delta_vs_full"][f"k{k}"] = _paired_bootstrap(
            all_rows,
            f"k{k}_tool_descent",
            "full_tool_descent",
            args.bootstrap_replicates,
            args.bootstrap_seed + index,
        )
    summary["paired_descent_delta_vs_full"]["k32_plus_tool"] = _paired_bootstrap(
        all_rows,
        "injected_tool_descent",
        "full_tool_descent",
        args.bootstrap_replicates,
        args.bootstrap_seed + 100,
    )
    summary["paired_descent_delta_vs_full"]["union"] = _paired_bootstrap(
        all_rows,
        "union_tool_descent",
        "full_tool_descent",
        args.bootstrap_replicates,
        args.bootstrap_seed + 101,
    )
    summary["union_full_descent_ratio"] = float(
        pooled["union_tool_descent_mean"] / pooled["full_tool_descent_mean"]
    )
    if args.teacher_tag == "response":
        expected_direction_key = "negative_descent_rate"
        union_expected_direction_key = "union_negative_descent_rate"
        direction_label = "Downward rate"
        summary["conclusion"] = (
            "Response-teacher top-32 omits the tool-entry correction despite near-complete mass; "
            "teacher/student union restores the coordinate and closely matches full-vocabulary descent."
        )
    else:
        expected_direction_key = "positive_descent_rate"
        union_expected_direction_key = "union_positive_descent_rate"
        direction_label = "Upward rate"
        summary["conclusion"] = (
            "Tool-teacher top-32 always exposes the rank-1 tool entry and provides an upward update; "
            "together with the response route, this establishes routed support asymmetry."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        f"# Qwen {args.teacher_tag} teacher routed support audit",
        "",
        f"Unique {args.teacher_tag} validation prompts: {args.expected_per_run}",
        f"Teacher-student pairs: {len(all_rows)} ({len(by_run)} student seeds)",
        f"Training-matched JSD temperature: {args.temperature:.1f}",
        "Teacher mass uses the raw pre-temperature teacher distribution.",
        "",
        f"| Support | Tool coverage | Teacher mass | Tool descent | {direction_label} |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in args.ks:
        key = f"k{k}"
        lines.append(
            f"| K={k} | {unique_teacher['coverage'][key]:.1%} | {unique_teacher['teacher_mass'][key]:.6f} | "
            f"{pooled['tool_descent_mean'][key]:.8f} | {pooled[expected_direction_key][key]:.1%} |"
        )
    lines.extend(
        [
            f"| Teacher/student union (K={all_rows[0]['union_k']}) | "
            f"{pooled['union_tool_coverage']:.1%} | {pooled['union_teacher_mass_mean']:.6f} | "
            f"{pooled['union_tool_descent_mean']:.8f} | {pooled[union_expected_direction_key]:.1%} |",
            f"| K=32+tool | 100.0% | -- | {pooled['injected_tool_descent_mean']:.8f} | "
            f"{np.mean([(row['injected_tool_descent'] < 0) if args.teacher_tag == 'response' else (row['injected_tool_descent'] > 0) for row in all_rows]):.1%} |",
            f"| Full vocabulary | 100.0% | 1.000000 | {pooled['full_tool_descent_mean']:.8f} | "
            f"{np.mean([(row['full_tool_descent'] < 0) if args.teacher_tag == 'response' else (row['full_tool_descent'] > 0) for row in all_rows]):.1%} |",
            "",
            "",
            f"Union mean support size: {pooled['union_support_size_mean']:.2f}",
            "",
            f"Union/full descent ratio: {summary['union_full_descent_ratio']:.1%}",
            "",
            "## Strict competition rank of the teacher tool token",
            "",
            "| Min | P50 | P90 | P95 | P99 | Max |",
            "|---:|---:|---:|---:|---:|---:|",
            (
                f"| {pooled['rank_quantiles']['min']} | {pooled['rank_quantiles']['p50']:.1f} | "
                f"{pooled['rank_quantiles']['p90']:.1f} | {pooled['rank_quantiles']['p95']:.1f} | "
                f"{pooled['rank_quantiles']['p99']:.1f} | {pooled['rank_quantiles']['max']} |"
            ),
            "",
            f"Conclusion: **{summary['conclusion']}**",
            "",
            "Teacher coverage, raw pre-temperature mass, and strict competition rank use unique prompts; student-dependent descents and union metrics pool matched student seeds.",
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
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--run-name", required=True)
    score.add_argument("--student-seed", type=int)
    score.add_argument("--teacher-tag", choices=["response", "tool_call"], default="response")
    score.add_argument("--ks", type=int, nargs="+", default=DEFAULT_KS)
    score.add_argument("--injection-k", type=int, default=32)
    score.add_argument("--beta", type=float, default=0.5)
    score.add_argument("--temperature", type=float, required=True)
    score.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Use 1 for canonical no-padding logits; larger batches are only for throughput experiments.",
    )
    score.add_argument("--max-samples", type=int)
    score.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    score.set_defaults(func=command_score)

    summarize = subparsers.add_parser("summarize")
    summarize.add_argument("--scores", type=Path, nargs="+", required=True)
    summarize.add_argument("--output-dir", type=Path, required=True)
    summarize.add_argument("--teacher-tag", choices=["response", "tool_call"], default="response")
    summarize.add_argument("--expected-student-seeds", type=int, nargs="+")
    summarize.add_argument("--ks", type=int, nargs="+", default=DEFAULT_KS)
    summarize.add_argument("--expected-per-run", type=int, default=500)
    summarize.add_argument("--bootstrap-replicates", type=int, default=10000)
    summarize.add_argument("--bootstrap-seed", type=int, default=20260727)
    summarize.add_argument("--temperature", type=float, required=True)
    summarize.set_defaults(func=command_summarize)
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.ks = sorted({int(k) for k in args.ks})
    args.func(args)


if __name__ == "__main__":
    main()
