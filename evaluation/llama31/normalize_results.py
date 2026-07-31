#!/usr/bin/env python3
"""Convert strict Llama JSON tool calls for the existing Qwen-style evaluator."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'protocols'))

from llama31_json import parse_generated_tool_call, render_qwen_xml  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    return parser.parse_args()


def normalize_record(record: dict) -> tuple[dict, bool]:
    raw_response = record.get('response', '')
    tool_calls = parse_generated_tool_call(raw_response)
    record = dict(record)
    record['response_raw_llama31'] = raw_response
    if not tool_calls:
        return record, False

    normalized = '\n'.join(render_qwen_xml(tool_call) for tool_call in tool_calls)
    record['response'] = normalized
    messages = [dict(message) for message in record.get('messages', [])]
    if messages and messages[-1].get('role') == 'assistant':
        messages[-1]['content'] = normalized
    record['messages'] = messages
    return record, True


def normalize_file(input_path: Path, output_path: Path) -> dict:
    rows = 0
    calls = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + '.tmp')
    with input_path.open(encoding='utf-8') as src, temp_path.open('w', encoding='utf-8') as dst:
        for line in src:
            if not line.strip():
                continue
            record, is_call = normalize_record(json.loads(line))
            rows += 1
            calls += int(is_call)
            dst.write(json.dumps(record, ensure_ascii=False) + '\n')
    os.replace(temp_path, output_path)
    return {'rows': rows, 'parsed_tool_calls': calls}


def main() -> None:
    args = parse_args()
    files = sorted(args.input_dir.glob('*.jsonl'))
    if not files:
        raise FileNotFoundError(f'No JSONL files under {args.input_dir}')
    summary = {}
    for input_path in files:
        stats = normalize_file(input_path, args.output_dir / input_path.name)
        summary[input_path.name] = stats
        print(f'{input_path.name}: {stats}')
    summary_path = args.output_dir / 'normalization_summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
