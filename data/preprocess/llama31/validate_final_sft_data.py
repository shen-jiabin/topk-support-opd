#!/usr/bin/env python3
"""Validate the isolated final Llama 3.1 SFT dataset and its provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'protocols'))

from llama31_json import normalize_tool_call  # noqa: E402


DEFAULT_ROOT = (
    PROJECT_ROOT / 'data' / 'rendered' / 'llama31_8b_instruct' / 'final' / 'sft')
OPENAI_TOOL_CALL_RE = re.compile(r'\[\s*\{\s*"id"\s*:\s*"call_', re.S)
ALLOWED_ROLES = {'system', 'user', 'assistant', 'tool_call', 'tool_response'}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(path_string: str) -> Path:
    path = Path(path_string)
    return path if path.is_absolute() else PROJECT_ROOT / path


def validate_record(record: dict) -> Path:
    path = resolve_path(record['path'])
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != record['bytes']:
        raise AssertionError(f'{path}: byte size differs from manifest')
    with path.open('rb') as stream:
        lines = sum(1 for _ in stream)
    if lines != record['lines']:
        raise AssertionError(f'{path}: line count differs from manifest')
    if sha256_file(path) != record['sha256']:
        raise AssertionError(f'{path}: SHA256 differs from manifest')
    return path


def is_dirty_assistant(content: str) -> bool:
    return (
        '<tool_call>' in content
        or '</tool_call>' in content
        or bool(OPENAI_TOOL_CALL_RE.search(content))
        or '"type":"function"' in content
        or '"type": "function"' in content
    )


def validate_output(path: Path, variant: str) -> dict:
    rows = 0
    roles = Counter()
    supervised_roles = Counter()
    supervised_messages = 0
    for line_no, line in enumerate(path.open(encoding='utf-8'), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AssertionError(f'{path}:{line_no}: invalid JSON: {exc}') from exc
        rows += 1
        messages = row.get('messages')
        tools_raw = row.get('tools')
        if not isinstance(tools_raw, str):
            raise AssertionError(
                f'{path}:{line_no}: tools must be stored as an opaque JSON string')
        try:
            tools = json.loads(tools_raw)
        except json.JSONDecodeError as exc:
            raise AssertionError(f'{path}:{line_no}: invalid tools JSON') from exc
        if not isinstance(messages, list) or not messages:
            raise AssertionError(f'{path}:{line_no}: missing messages')
        if not isinstance(tools, list) or not tools:
            raise AssertionError(f'{path}:{line_no}: missing tools')

        row_supervised = 0
        for message in messages:
            role = message.get('role')
            content = message.get('content')
            if role not in ALLOWED_ROLES:
                raise AssertionError(f'{path}:{line_no}: unsupported role {role!r}')
            if not isinstance(content, str):
                raise AssertionError(f'{path}:{line_no}: non-string content')
            roles[role] += 1
            if role == 'assistant' and is_dirty_assistant(content):
                raise AssertionError(f'{path}:{line_no}: dirty assistant target/context')
            if role == 'tool_call':
                parsed = json.loads(content)
                if set(parsed) != {'name', 'arguments'}:
                    raise AssertionError(
                        f'{path}:{line_no}: tool call is not canonical name+arguments')
                if not isinstance(parsed['arguments'], dict):
                    raise AssertionError(f'{path}:{line_no}: arguments are not an object')
                normalize_tool_call(parsed)

            loss = message.get('loss')
            if loss is not None and not isinstance(loss, bool):
                raise AssertionError(f'{path}:{line_no}: loss is not boolean')
            if loss is True and role in {'assistant', 'tool_call'}:
                row_supervised += 1
                supervised_messages += 1
                supervised_roles[role] += 1

        if row_supervised == 0:
            raise AssertionError(f'{path}:{line_no}: no supervised message')

    if variant == 'toolcall' and set(supervised_roles) != {'tool_call'}:
        raise AssertionError(f'{path}: toolcall variant supervises {dict(supervised_roles)}')
    if variant == 'response' and set(supervised_roles) != {'assistant'}:
        raise AssertionError(f'{path}: response variant supervises {dict(supervised_roles)}')
    if variant == 'mixed' and not {'assistant', 'tool_call'} <= set(supervised_roles):
        raise AssertionError(f'{path}: mixed variant misses one behavior')

    return {
        'rows': rows,
        'roles': dict(roles),
        'supervised_messages': supervised_messages,
        'supervised_roles': dict(supervised_roles),
    }


def main() -> None:
    args = parse_args()
    manifest_path = args.root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))

    # Re-hashing source files proves that validation has not mutated the Qwen
    # inputs and detects any later change to historical experiment data.
    for record in manifest['source_files'].values():
        validate_record(record)

    summary = {}
    for key, record in manifest['output_files'].items():
        path = validate_record(record)
        variant = key.rsplit('/', 1)[-1]
        result = validate_output(path, variant)
        if result['rows'] != manifest['build_stats'][key]['written_rows']:
            raise AssertionError(f'{key}: build-stat row count mismatch')
        summary[key] = result

    print(json.dumps({
        'status': 'ok',
        'source_files_verified_unchanged': len(manifest['source_files']),
        'output_files': summary,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
