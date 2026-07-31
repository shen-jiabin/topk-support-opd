#!/usr/bin/env python3
"""Build isolated, cleaned SFT data for the Llama 3.1 replication.

The historical Qwen files are immutable inputs.  This script preserves their
fixed train/validation split and per-message loss masks, while materializing
Llama-specific copies under ``data/rendered``.  It removes only rows that are
unsafe as supervised examples:

* an assistant message contains embedded OpenAI/Qwen tool-call markup;
* a tool call cannot be normalized to ``name + arguments``; or
* the selected SFT variant has no supervised assistant/tool-call message.

Tool-call arguments encoded as JSON strings are normalized to JSON objects.
No source file is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_DIR = PROJECT_ROOT / 'scripts' / 'protocols'
sys.path.insert(0, str(PROTOCOL_DIR))

from llama31_json import normalize_tool_call  # noqa: E402


DEFAULT_SOURCE_ROOT = PROJECT_ROOT / 'data' / 'sampled'
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT / 'data' / 'rendered' / 'llama31_8b_instruct' / 'final' / 'sft')
OPENAI_TOOL_CALL_RE = re.compile(r'\[\s*\{\s*"id"\s*:\s*"call_', re.S)
ALLOWED_ROLES = {'system', 'user', 'assistant', 'tool_call', 'tool_response'}
VARIANTS = {
    'mixed': 'all',
    'toolcall': 'toolcall',
    'response': 'response',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict:
    with path.open('rb') as stream:
        lines = sum(1 for _ in stream)
    try:
        display_path = str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        display_path = str(path)
    return {
        'path': display_path,
        'lines': lines,
        'bytes': path.stat().st_size,
        'sha256': sha256_file(path),
    }


def is_dirty_assistant(content: object) -> bool:
    if not isinstance(content, str):
        return True
    return (
        '<tool_call>' in content
        or '</tool_call>' in content
        or bool(OPENAI_TOOL_CALL_RE.search(content))
        or '"type":"function"' in content
        or '"type": "function"' in content
    )


def normalize_row(row: dict) -> tuple[dict | None, str | None]:
    messages = row.get('messages')
    if not isinstance(messages, list) or not messages:
        return None, 'missing_messages'

    tools = row.get('tools')
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            return None, 'invalid_tools'
    if not isinstance(tools, list) or not tools:
        return None, 'invalid_tools'

    normalized_messages = []
    for message in messages:
        if not isinstance(message, dict):
            return None, 'invalid_message'
        role = message.get('role')
        if role not in ALLOWED_ROLES:
            return None, 'unsupported_role'
        content = message.get('content')
        if not isinstance(content, str):
            return None, 'invalid_content'
        if role == 'assistant' and is_dirty_assistant(content):
            return None, 'embedded_tool_call_in_assistant'

        normalized_message = dict(message)
        if role == 'tool_call':
            try:
                tool_call = normalize_tool_call(content)
            except ValueError:
                return None, 'invalid_tool_call'
            normalized_message['content'] = json.dumps(
                tool_call, ensure_ascii=False, separators=(',', ':'))
        normalized_messages.append(normalized_message)

    normalized = dict(row)
    normalized['messages'] = normalized_messages
    # Keep heterogeneous tool schemas opaque to HuggingFace Dataset/Arrow.
    # If stored as a nested list, Arrow unifies every function's
    # ``parameters.properties`` struct and fills absent keys with null.  The
    # Llama prompt then becomes much longer.  ms-swift parses this JSON string
    # back into a list inside Template._preprocess_function_call.
    normalized['tools'] = json.dumps(
        tools, ensure_ascii=False, separators=(',', ':'))
    return normalized, None


def has_supervision(row: dict) -> bool:
    return any(
        message.get('loss') is True
        and message.get('role') in {'assistant', 'tool_call'}
        for message in row['messages'])


def content_signature(row: dict) -> str:
    """Compare variants after removing their intentionally different masks."""
    comparable = dict(row)
    comparable['messages'] = [
        {key: value for key, value in message.items() if key != 'loss'}
        for message in row['messages']
    ]
    payload = json.dumps(comparable, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def source_path(source_root: Path, split: str, source_kind: str) -> Path:
    size = 3500 if split == 'train' else 500
    return source_root / split / 'apigen_mt' / f'sft_conv_{source_kind}_{size}.jsonl'


def load_and_normalize(path: Path) -> tuple[list[dict | None], Counter]:
    rows = []
    rejected = Counter()
    with path.open(encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                rejected['blank_line'] += 1
                rows.append(None)
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON: {exc}') from exc
            normalized, reason = normalize_row(raw)
            if reason is not None:
                rejected[reason] += 1
            rows.append(normalized)
    return rows, rejected


def build_split(source_root: Path, output_root: Path, split: str) -> tuple[dict, dict, dict]:
    sources = {
        variant: source_path(source_root, split, source_kind)
        for variant, source_kind in VARIANTS.items()
    }
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    normalized_by_variant = {}
    rejected_by_variant = {}
    for variant, path in sources.items():
        normalized_by_variant[variant], rejected = load_and_normalize(path)
        rejected_by_variant[variant] = rejected

    lengths = {variant: len(rows) for variant, rows in normalized_by_variant.items()}
    if len(set(lengths.values())) != 1:
        raise AssertionError(f'{split}: source row counts are not aligned: {lengths}')

    # The three canonical SFT variants must differ only in their loss flags.
    row_count = next(iter(lengths.values()))
    for index in range(row_count):
        valid_rows = [
            normalized_by_variant[variant][index]
            for variant in VARIANTS
            if normalized_by_variant[variant][index] is not None
        ]
        if valid_rows and len(valid_rows) != len(VARIANTS):
            raise AssertionError(
                f'{split}:{index + 1}: variants disagree on row validity')
        if valid_rows and len({content_signature(row) for row in valid_rows}) != 1:
            raise AssertionError(
                f'{split}:{index + 1}: variants differ beyond loss masks')

    split_dir = output_root / split / 'apigen_mt'
    split_dir.mkdir(parents=True, exist_ok=True)
    output_records = {}
    build_stats = {}
    for variant, rows in normalized_by_variant.items():
        kept = []
        no_supervision = 0
        for row in rows:
            if row is None:
                continue
            if not has_supervision(row):
                no_supervision += 1
                continue
            kept.append(row)

        output_path = split_dir / f'sft_{variant}_{len(kept)}.jsonl'
        with output_path.open('w', encoding='utf-8') as stream:
            for row in kept:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')

        output_records[f'{split}/{variant}'] = file_record(output_path)
        rejected = dict(rejected_by_variant[variant])
        if no_supervision:
            rejected['no_supervised_message'] = no_supervision
        build_stats[f'{split}/{variant}'] = {
            'source_rows': len(rows),
            'written_rows': len(kept),
            'rejected_rows': len(rows) - len(kept),
            'rejection_reasons': rejected,
        }

    source_records = {
        f'{split}/{variant}': file_record(path)
        for variant, path in sources.items()
    }
    return source_records, output_records, build_stats


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f'{output_root} already exists; pass --overwrite to rebuild intentionally')
        shutil.rmtree(output_root)

    temp_root = output_root.with_name(f'.{output_root.name}.tmp-{os.getpid()}')
    if temp_root.exists():
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True)

    all_sources = {}
    all_outputs = {}
    all_stats = {}
    try:
        for split in ('train', 'val'):
            source_records, output_records, build_stats = build_split(
                source_root, temp_root, split)
            all_sources.update(source_records)
            all_outputs.update(output_records)
            all_stats.update(build_stats)

        # Paths were recorded under the temporary directory.  Rewrite them to
        # their final locations before publishing the manifest atomically.
        for record in all_outputs.values():
            record['path'] = record['path'].replace(
                str(temp_root.relative_to(PROJECT_ROOT)),
                str(output_root.relative_to(PROJECT_ROOT)),
                1,
            )

        manifest = {
            'format_version': 1,
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'purpose': 'Isolated final SFT data for Llama-3.1-8B-Instruct',
            'source_policy': 'read-only historical Qwen APIGen splits',
            'builder': 'scripts/data_pipeline/llama31/build_final_sft_data.py',
            'protocol': {
                'template': 'llama3_2',
                'template_backend': 'swift',
                'external_plugin': 'scripts/protocols/llama31_tool_protocol.py',
                'agent_template': 'llama3_1_native',
            },
            'cleaning_policy': [
                'preserve fixed train/validation split and original loss masks',
                'normalize tool-call arguments to JSON objects',
                'serialize heterogeneous tools as compact JSON strings to prevent Arrow schema inflation',
                'drop conversations with embedded tool-call markup in assistant messages',
                'drop conversations with invalid tool calls',
                'drop variant rows without a supervised assistant/tool-call message',
            ],
            'source_files': all_sources,
            'output_files': all_outputs,
            'build_stats': all_stats,
        }
        with (temp_root / 'manifest.json').open('w', encoding='utf-8') as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.write('\n')

        output_root.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temp_root, output_root)
    except Exception:
        shutil.rmtree(temp_root, ignore_errors=True)
        raise

    print(json.dumps(all_stats, ensure_ascii=False, indent=2))
    print(f'Manifest: {output_root / "manifest.json"}')


if __name__ == '__main__':
    main()
