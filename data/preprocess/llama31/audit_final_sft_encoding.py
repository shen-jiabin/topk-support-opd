#!/usr/bin/env python3
"""CPU-only full encoding audit for the final Llama 3.1 SFT files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'protocols'))

from llama31_tool_protocol import AGENT_TEMPLATE_NAME  # noqa: E402,F401
from swift.dataset import load_dataset  # noqa: E402
from swift.model import get_model_processor  # noqa: E402
from swift.template import get_template  # noqa: E402


DEFAULT_ROOT = (
    PROJECT_ROOT / 'data' / 'rendered' / 'llama31_8b_instruct' / 'final' / 'sft')
DEFAULT_MODEL = Path('${BASE_MODEL}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--training-max-length', type=int, default=10000)
    return parser.parse_args()


def percentile(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def resolve_path(path_string: str) -> Path:
    path = Path(path_string)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    args = parse_args()
    manifest = json.loads((args.root / 'manifest.json').read_text(encoding='utf-8'))
    _, processor = get_model_processor(
        str(args.model), load_model=False, model_type='llama')
    template = get_template(
        processor,
        template_type='llama3_2',
        agent_template=AGENT_TEMPLATE_NAME,
        template_backend='swift',
        loss_scale='default',
        max_length=131072,
    )
    template.set_mode('train')

    summary = {}
    for key, record in manifest['output_files'].items():
        path = resolve_path(record['path'])
        # Use the same dataset-loading path as ``swift sft``.  Directly reading
        # JSON rows misses Arrow schema transformations and previously failed
        # to detect nested-tool schema inflation.
        dataset, _ = load_dataset(
            [str(path)],
            split_dataset_ratio=0.0,
            shuffle=False,
            num_proc=4,
            load_from_cache_file=False,
        )
        if len(dataset) != record['lines']:
            raise AssertionError(
                f'{path}: swift.load_dataset changed row count '
                f'{record["lines"]} -> {len(dataset)}')
        if not isinstance(dataset[0].get('tools'), str):
            raise AssertionError(
                f'{path}: tools were expanded by the dataset loader instead of remaining opaque')
        lengths = []
        supervised = []
        for line_no, row in enumerate(dataset, 1):
            encoded = template.encode(row)
            if not encoded or 'input_ids' not in encoded or 'labels' not in encoded:
                raise AssertionError(f'{path}:{line_no}: encoding returned no training item')
            lengths.append(len(encoded['input_ids']))
            supervised.append(sum(label != -100 for label in encoded['labels']))
        zero_supervised = sum(value == 0 for value in supervised)
        if zero_supervised:
            raise AssertionError(f'{path}: {zero_supervised} rows have zero supervised tokens')
        summary[key] = {
            'rows': len(lengths),
            'tokens': {
                'min': min(lengths),
                'p50': percentile(lengths, 0.50),
                'p90': percentile(lengths, 0.90),
                'p95': percentile(lengths, 0.95),
                'p99': percentile(lengths, 0.99),
                'max': max(lengths),
            },
            'over_training_max_length': sum(
                value > args.training_max_length for value in lengths),
            'zero_supervised_tokens': zero_supervised,
            'supervised_tokens_min': min(supervised),
        }
        print(f'audited {key}: {len(lengths)} rows', file=sys.stderr, flush=True)

    print(json.dumps({
        'status': 'ok',
        'model': str(args.model),
        'template': 'llama3_2',
        'agent_template': AGENT_TEMPLATE_NAME,
        'training_max_length': args.training_max_length,
        'files': summary,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
