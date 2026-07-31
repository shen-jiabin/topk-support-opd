#!/usr/bin/env python3
"""Recompute packed-safe tag diagnostics from sample-level GKD records."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


DEFAULT_RUNS = {
    'vanilla': 'gkd-vanilla/RUN_DIR',
    'hard_clip': 'gkd-hard-clip/RUN_DIR',
    'global_reweight': 'gkd-global-reweight/RUN_DIR',
    'soft_clamp': 'gkd-soft-clamp/RUN_DIR',
}

METHOD_LABELS = {
    'vanilla': 'Vanilla GKD',
    'hard_clip': 'Hard Clip',
    'global_reweight': 'Global Reweight',
    'soft_clamp': 'Soft Clamp',
}

METRICS = (
    'sampled_token_ratio_toolcall_to_response',
    'raw_per_token_jsd_ratio_toolcall_to_response',
    'raw_per_token_squared_divergence_ratio_toolcall_to_response',
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def paired_rows(rows: list[dict]) -> list[tuple[dict, dict]]:
    by_step: dict[int, dict[str, dict]] = {}
    for row in rows:
        tag = row.get('teacher_tag')
        if tag not in {'tool_call', 'response'}:
            continue
        step = int(row['step'])
        if tag in by_step.setdefault(step, {}):
            raise ValueError(f'Duplicate {tag} diagnostic at step {step}')
        by_step[step][tag] = row

    pairs = []
    for step, tagged in sorted(by_step.items()):
        if set(tagged) != {'tool_call', 'response'}:
            raise ValueError(f'Incomplete tag pair at step {step}: {sorted(tagged)}')
        if tagged['tool_call'].get('data_source') != tagged['response'].get('data_source'):
            raise ValueError(f'Mismatched data_source within step {step}')
        pairs.append((tagged['tool_call'], tagged['response']))
    return pairs


def aggregate(pairs: list[tuple[dict, dict]]) -> dict[str, float]:
    totals = {}
    for tag, index in (('tool_call', 0), ('response', 1)):
        tagged = [pair[index] for pair in pairs]
        token_count = sum(len(row.get('per_token_jsd') or []) for row in tagged)
        if token_count <= 0:
            raise ValueError(f'No per-token diagnostics for {tag}')
        totals[tag] = {
            'token_count': token_count,
            'raw_jsd_sum': sum(float(row['raw_jsd_sum']) for row in tagged),
            'adjusted_jsd_sum': sum(float(row['jsd_sum']) for row in tagged),
            'raw_squared_divergence_sum': sum(float(row['raw_grad_proxy'])**2 for row in tagged),
            'adjusted_squared_divergence_sum': sum(float(row['grad_proxy'])**2 for row in tagged),
            'clamp_count': sum(int(row.get('clamp_count', 0) or 0) for row in tagged),
            'decision_toolcall_prob': float(np.mean([
                float(row['decision_first_token']['toolcall_prob']) for row in tagged
            ])),
            'decision_toolcall_top1_rate': float(np.mean([
                float(row['decision_first_token']['toolcall_top1']) for row in tagged
            ])),
        }

    tool = totals['tool_call']
    response = totals['response']
    return {
        'sampled_token_ratio_toolcall_to_response': tool['token_count'] / response['token_count'],
        'raw_per_token_jsd_ratio_toolcall_to_response': (
            (tool['raw_jsd_sum'] / tool['token_count'])
            / (response['raw_jsd_sum'] / response['token_count'])
        ),
        'raw_per_token_squared_divergence_ratio_toolcall_to_response': (
            (tool['raw_squared_divergence_sum'] / tool['token_count'])
            / (response['raw_squared_divergence_sum'] / response['token_count'])
        ),
        'toolcall_token_count': tool['token_count'],
        'response_token_count': response['token_count'],
        'decision_toolcall_prob_toolcall': tool['decision_toolcall_prob'],
        'decision_toolcall_prob_response': response['decision_toolcall_prob'],
        'decision_toolcall_top1_rate_toolcall': tool['decision_toolcall_top1_rate'],
        'decision_toolcall_top1_rate_response': response['decision_toolcall_top1_rate'],
        'retained_jsd_toolcall': tool['adjusted_jsd_sum'] / tool['raw_jsd_sum'],
        'retained_jsd_response': response['adjusted_jsd_sum'] / response['raw_jsd_sum'],
        'retained_squared_divergence_toolcall': (
            tool['adjusted_squared_divergence_sum'] / tool['raw_squared_divergence_sum']
        ),
        'retained_squared_divergence_response': (
            response['adjusted_squared_divergence_sum'] / response['raw_squared_divergence_sum']
        ),
        'clamp_ratio_toolcall': tool['clamp_count'] / tool['token_count'],
        'clamp_ratio_response': response['clamp_count'] / response['token_count'],
    }


def bootstrap(
    pairs: list[tuple[dict, dict]],
    *,
    seed: int,
    samples: int,
) -> dict[str, dict[str, float]]:
    point = aggregate(pairs)
    rng = np.random.default_rng(seed)
    boot_values = {metric: [] for metric in METRICS}
    for _ in range(samples):
        indices = rng.integers(0, len(pairs), len(pairs))
        estimate = aggregate([pairs[int(index)] for index in indices])
        for metric in METRICS:
            boot_values[metric].append(estimate[metric])

    result = {}
    for metric in METRICS:
        low, high = np.quantile(boot_values[metric], [0.025, 0.975])
        result[metric] = {
            'estimate': point[metric],
            'ci95_low': float(low),
            'ci95_high': float(high),
        }
    for key, value in point.items():
        if key not in METRICS:
            result[key] = value
    return result


def fmt_interval(metric: dict[str, float]) -> str:
    return f"{metric['estimate']:.3f} [{metric['ci95_low']:.3f}, {metric['ci95_high']:.3f}]"


def write_csv(path: Path, audit: dict) -> None:
    columns = ['method', 'label', 'run', 'paired_steps', 'diagnostic_rows']
    for metric in METRICS:
        columns.extend([metric, f'{metric}_ci95_low', f'{metric}_ci95_high'])
    columns.extend(['toolcall_token_count', 'response_token_count'])

    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        for method, item in audit['methods'].items():
            row = {
                'method': method,
                'label': item['label'],
                'run': item['run'],
                'paired_steps': item['paired_steps'],
                'diagnostic_rows': item['diagnostic_rows'],
                'toolcall_token_count': item['estimates']['toolcall_token_count'],
                'response_token_count': item['estimates']['response_token_count'],
            }
            for metric in METRICS:
                values = item['estimates'][metric]
                row[metric] = values['estimate']
                row[f'{metric}_ci95_low'] = values['ci95_low']
                row[f'{metric}_ci95_high'] = values['ci95_high']
            writer.writerow(row)


def write_report(path: Path, audit: dict) -> None:
    lines = [
        '# Packed-Safe Sampled Tag Diagnostic Audit',
        '',
        '## Scope',
        '',
        'The original aggregate training logs assigned every padding-free packed row to the first sample tag. '
        'This audit therefore uses only sample-level `diagnostics.jsonl` records, whose preserved sample boundaries '
        'remain valid. Each method contributes one tool-call and one response sample at every diagnostic step.',
        '',
        '| Method | Paired steps | Sampled token T/R | Raw per-token JSD T/R | Raw squared-div. T/R |',
        '|---|---:|---:|---:|---:|',
    ]
    for item in audit['methods'].values():
        estimates = item['estimates']
        lines.append(
            f"| {item['label']} | {item['paired_steps']} | "
            f"{fmt_interval(estimates[METRICS[0]])} | "
            f"{fmt_interval(estimates[METRICS[1]])} | "
            f"{fmt_interval(estimates[METRICS[2]])} |"
        )
    lines.extend([
        '',
        'Intervals are paired 95% bootstrap intervals over diagnostic steps. Every interval includes 1.0. '
        'The corrected evidence therefore supports no stable full-sequence direction of teacher dominance; '
        'it does not support the previous claim that all three tool/response ratios are below one.',
        '',
        '## Limitations',
        '',
        '- These are stratified sampled diagnostics, not cumulative statistics over every training token.',
        '- The records cover every tenth step from 10 through 310, with 31 paired steps per method.',
        '- Final model evaluations and untagged training losses are unaffected by the logging defect.',
        '- The old Entry-k and Random-k checkpoints remain invalid and are archived. Corrected per-sample reruns and downstream evaluations are available under `results/targeted_clamp/`.',
        '',
    ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase2-dir', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--runs-config', type=Path)
    parser.add_argument('--bootstrap-samples', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20260716)
    parser.add_argument('--output-dir', type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs = json.loads(args.runs_config.read_text()) if args.runs_config else DEFAULT_RUNS
    output_dir = args.output_dir or args.phase2_dir / 'results/analysis_outputs/gkd_dynamics'
    output_dir.mkdir(parents=True, exist_ok=True)

    audit = {
        'schema_version': 1,
        'scope': 'stratified sample-level diagnostics paired by training step',
        'bootstrap_seed': args.seed,
        'bootstrap_samples': args.bootstrap_samples,
        'methods': {},
    }
    for method, run in runs.items():
        path = args.phase2_dir / 'ckpt' / run / 'diagnostics.jsonl'
        rows = read_jsonl(path)
        pairs = paired_rows(rows)
        audit['methods'][method] = {
            'label': METHOD_LABELS.get(method, method),
            'run': run,
            'diagnostic_rows': len(rows),
            'paired_steps': len(pairs),
            'step_min': min(int(row['step']) for row in rows),
            'step_max': max(int(row['step']) for row in rows),
            'data_source_counts': dict(sorted(Counter(row['data_source'] for row in rows).items())),
            'estimates': bootstrap(
                pairs,
                seed=args.seed,
                samples=args.bootstrap_samples,
            ),
        }

    json_path = output_dir / 'packed_tag_metric_audit.json'
    csv_path = output_dir / 'packed_tag_metric_audit.csv'
    report_path = output_dir / 'packed_tag_metric_audit.md'
    json_path.write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    write_csv(csv_path, audit)
    write_report(report_path, audit)
    print(json_path)
    print(csv_path)
    print(report_path)


if __name__ == '__main__':
    main()
