#!/usr/bin/env python3
"""Validate Llama 3.1 tool rendering and training loss masks without a GPU."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from llama31_tool_protocol import (  # noqa: F401 - import registers the plugin
    AGENT_TEMPLATE_NAME,
    ENVIRONMENT_MARKER,
)
from swift.model import get_model_processor
from swift.template import get_template


DEFAULT_MODEL = Path('${BASE_MODEL}')
DEFAULT_DATA = Path(
    '${PROJECT_DIR}/'
    'data/sampled/train/apigen_mt/sft_conv_toolcall_3500.jsonl')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--line-number', type=int, default=1)
    return parser.parse_args()


def active_label_spans(input_ids, labels, tokenizer):
    spans = []
    start = None
    for i, label in enumerate(labels + [-100]):
        if label != -100 and start is None:
            start = i
        elif label == -100 and start is not None:
            spans.append(tokenizer.decode(input_ids[start:i], skip_special_tokens=False))
            start = None
    return spans


def validate_opd_last_round(processor) -> dict:
    """Check that an OPD-style final assistant target is the only loss span."""
    row = {
        'tools': [{
            'type': 'function',
            'function': {
                'name': 'lookup',
                'description': 'Look up a record.',
                'parameters': {
                    'type': 'object',
                    'properties': {'id': {'type': 'string'}},
                    'required': ['id'],
                },
            },
        }],
        'messages': [
            {'role': 'system', 'content': 'Follow the tool policy.'},
            {'role': 'user', 'content': 'Inspect the first record.'},
            {'role': 'tool_call', 'content': '{"name":"lookup","arguments":{"id":"A1"}}'},
            {'role': 'tool_response', 'content': '{"status":"ok"}'},
            {'role': 'assistant', 'content': 'The first lookup is complete.'},
            {'role': 'user', 'content': 'Now inspect the final record.'},
            {
                'role': 'assistant',
                'content': '{"name":"lookup","parameters":{"id":"FINAL42"}}',
            },
        ],
    }
    template = get_template(
        processor,
        template_type='llama3_2',
        agent_template=AGENT_TEMPLATE_NAME,
        template_backend='swift',
        loss_scale='last_round',
        max_length=4096,
    )
    template.set_mode('train')
    encoded = template.encode(row)
    active_text = '\n'.join(active_label_spans(
        encoded['input_ids'], encoded['labels'], processor))
    if 'FINAL42' not in active_text:
        raise AssertionError('The final OPD assistant target is not supervised.')
    for leaked_text in ('A1', 'first lookup', 'Now inspect'):
        if leaked_text in active_text:
            raise AssertionError(
                f'Non-final OPD content leaked into the loss mask: {leaked_text!r}')
    return {
        'num_tokens': len(encoded['input_ids']),
        'supervised_tokens': sum(label != -100 for label in encoded['labels']),
    }


def main() -> None:
    args = parse_args()
    if not args.model.is_dir():
        raise FileNotFoundError(args.model)
    if not args.data.is_file():
        raise FileNotFoundError(args.data)

    if args.line_number < 1:
        raise ValueError('--line-number must be >= 1')
    with args.data.open(encoding='utf-8') as f:
        for line_number, line in enumerate(f, 1):
            if line_number == args.line_number:
                row = json.loads(line)
                break
        else:
            raise IndexError(
                f'{args.data} has fewer than {args.line_number} lines')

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
    encoded = template.encode(row, return_template_inputs=True)
    rendered = processor.decode(encoded['input_ids'], skip_special_tokens=False)
    headers = re.findall(
        r'<\|start_header_id\|>(.*?)<\|end_header_id\|>', rendered)
    active_spans = active_label_spans(
        encoded['input_ids'], encoded['labels'], processor)

    bad_headers = sorted(set(headers) & {'tool_call', 'tool_response', 'tool'})
    if bad_headers:
        raise AssertionError(f'Unexpected rendered headers: {bad_headers}')
    if 'ipython' not in headers:
        raise AssertionError('No ipython tool-response header was rendered.')
    if ENVIRONMENT_MARKER not in rendered:
        raise AssertionError('Missing Llama 3.1 environment marker.')
    if '"arguments"' in '\n'.join(active_spans):
        raise AssertionError('A supervised tool call still contains "arguments".')
    if '"parameters"' not in '\n'.join(active_spans):
        raise AssertionError('No supervised tool call contains "parameters".')
    if not active_spans:
        raise AssertionError('Training encoding produced no supervised tokens.')

    opd_check = validate_opd_last_round(processor)

    print(json.dumps({
        'status': 'ok',
        'template_backend': template.template_backend,
        'agent_template': AGENT_TEMPLATE_NAME,
        'num_tokens': len(encoded['input_ids']),
        'headers': dict(Counter(headers)),
        'remaining_roles_after_preprocessing': dict(Counter(
            message['role'] for message in encoded['template_inputs'].messages)),
        'num_supervised_spans': len(active_spans),
        'supervised_tokens': sum(label != -100 for label in encoded['labels']),
        'opd_last_round_check': opd_check,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
