#!/usr/bin/env python3
"""Validate final Llama 3.1 OPD JSONL files and provenance hashes."""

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
    PROJECT_ROOT / 'data' / 'rendered' / 'llama31_8b_instruct' / 'final' / 'opd')
ALLOWED_ROLES = {'system', 'user', 'assistant', 'tool_call', 'tool_response'}
OPENAI_TOOL_CALL_RE = re.compile(r'\[\s*\{\s*"id"\s*:\s*"call_', re.S)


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
        raise AssertionError(f'{path}: byte-size mismatch')
    with path.open('rb') as stream:
        lines = sum(1 for _ in stream)
    if lines != record['lines']:
        raise AssertionError(f'{path}: line-count mismatch')
    if sha256_file(path) != record['sha256']:
        raise AssertionError(f'{path}: SHA256 mismatch')
    return path


def dirty_assistant(content: str) -> bool:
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
    domains = Counter()
    expected_tag = 'tool_call' if variant == 'toolcall' else 'response'
    for line_no, line in enumerate(path.open(encoding='utf-8'), 1):
        row = json.loads(line)
        rows += 1
        if row.get('teacher_tag') != expected_tag:
            raise AssertionError(f'{path}:{line_no}: incorrect teacher_tag')
        messages = row.get('messages')
        if not isinstance(messages, list) or not messages:
            raise AssertionError(f'{path}:{line_no}: missing messages')
        if messages[-1].get('role') != 'assistant':
            raise AssertionError(f'{path}:{line_no}: final role is not assistant')
        if any('loss' in message for message in messages):
            raise AssertionError(f'{path}:{line_no}: leaked SFT loss flag')
        tools_raw = row.get('tools')
        if not isinstance(tools_raw, str):
            raise AssertionError(
                f'{path}:{line_no}: tools must be stored as an opaque JSON string')
        try:
            tools = json.loads(tools_raw)
        except json.JSONDecodeError as exc:
            raise AssertionError(f'{path}:{line_no}: invalid tools JSON') from exc
        if not isinstance(tools, list) or not tools:
            raise AssertionError(f'{path}:{line_no}: missing tools')

        for message in messages:
            role = message.get('role')
            content = message.get('content')
            if role not in ALLOWED_ROLES or not isinstance(content, str):
                raise AssertionError(f'{path}:{line_no}: invalid message')
            if role == 'assistant' and dirty_assistant(content):
                raise AssertionError(f'{path}:{line_no}: dirty assistant content')
            if role == 'tool_call':
                normalize_tool_call(content)
            roles[role] += 1

        if variant == 'toolcall':
            target = json.loads(messages[-1]['content'])
            if set(target) != {'name', 'parameters'}:
                raise AssertionError(f'{path}:{line_no}: invalid final tool-call schema')
            normalize_tool_call(target)
        domains[str(row.get('domain', 'missing'))] += 1

    return {'rows': rows, 'roles': dict(roles), 'domains': dict(domains)}


def main() -> None:
    args = parse_args()
    manifest = json.loads((args.root / 'manifest.json').read_text(encoding='utf-8'))
    validate_record(manifest['source_manifest'])
    for record in manifest['source_sft_files'].values():
        validate_record(record)

    summary = {}
    for key, record in manifest['opd_outputs'].items():
        path = validate_record(record)
        variant = key.rsplit('/', 1)[-1]
        result = validate_output(path, variant)
        if result['rows'] != manifest['build_stats'][key]['selected_targets']:
            raise AssertionError(f'{key}: selected target count mismatch')
        summary[key] = result

    print(json.dumps({
        'status': 'ok',
        'source_manifest_and_sft_hashes_verified': True,
        'outputs': summary,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
