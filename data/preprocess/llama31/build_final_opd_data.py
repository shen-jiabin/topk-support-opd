#!/usr/bin/env python3
"""Derive isolated final Llama 3.1 OPD data from cleaned final SFT data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / 'scripts' / 'protocols'))

from llama31_json import render_tool_call  # noqa: E402


DEFAULT_SFT_ROOT = (
    PROJECT_ROOT / 'data' / 'rendered' / 'llama31_8b_instruct' / 'final' / 'sft')
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT / 'data' / 'rendered' / 'llama31_8b_instruct' / 'final' / 'opd')
TARGETS = {
    'toolcall': ('tool_call', 'tool_call'),
    'response': ('assistant', 'response'),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sft-root', type=Path, default=DEFAULT_SFT_ROOT)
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


def resolve_path(path_string: str) -> Path:
    path = Path(path_string)
    return path if path.is_absolute() else PROJECT_ROOT / path


def clean_context(messages: list[dict], end: int) -> list[dict]:
    return [
        {key: value for key, value in message.items() if key != 'loss'}
        for message in messages[:end]
    ]


def build_file(source: Path, temp_output: Path, target_role: str, teacher_tag: str) -> dict:
    source_rows = 0
    selected_targets = 0
    targets_by_domain = Counter()
    with source.open(encoding='utf-8') as src, temp_output.open('w', encoding='utf-8') as dst:
        for line_no, line in enumerate(src, 1):
            row = json.loads(line)
            source_rows += 1
            messages = row['messages']
            for index, message in enumerate(messages):
                if message.get('role') != target_role or message.get('loss') is not True:
                    continue
                selected_targets += 1
                context = clean_context(messages, index)
                if target_role == 'tool_call':
                    target_content = render_tool_call(message['content'])
                else:
                    target_content = message['content']
                context.append({'role': 'assistant', 'content': target_content})

                output = {
                    'messages': context,
                    'tools': row['tools'],
                    'teacher_tag': teacher_tag,
                }
                if 'domain' in row:
                    output['domain'] = row['domain']
                    targets_by_domain[str(row['domain'])] += 1
                dst.write(json.dumps(output, ensure_ascii=False) + '\n')

    return {
        'source_rows': source_rows,
        'selected_targets': selected_targets,
        'written_rows': selected_targets,
        'targets_by_domain': dict(targets_by_domain),
    }


def main() -> None:
    args = parse_args()
    sft_root = args.sft_root.resolve()
    output_root = args.output_root.resolve()
    sft_manifest_path = sft_root / 'manifest.json'
    sft_manifest = json.loads(sft_manifest_path.read_text(encoding='utf-8'))

    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f'{output_root} already exists; pass --overwrite to rebuild intentionally')
        shutil.rmtree(output_root)
    temp_root = output_root.with_name(f'.{output_root.name}.tmp-{os.getpid()}')
    if temp_root.exists():
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True)

    source_records = {}
    output_records = {}
    build_stats = {}
    try:
        for split in ('train', 'val'):
            split_dir = temp_root / split / 'apigen_mt'
            split_dir.mkdir(parents=True)
            for variant, (target_role, teacher_tag) in TARGETS.items():
                source_record = sft_manifest['output_files'][f'{split}/{variant}']
                source = resolve_path(source_record['path'])
                if not source.is_file():
                    raise FileNotFoundError(source)
                if sha256_file(source) != source_record['sha256']:
                    raise AssertionError(f'{source}: differs from final SFT manifest')

                temp_output = split_dir / f'.gkd_{variant}.jsonl.tmp'
                stats = build_file(source, temp_output, target_role, teacher_tag)
                output = split_dir / f'gkd_{variant}_{stats["written_rows"]}.jsonl'
                os.replace(temp_output, output)

                key = f'{split}/{variant}'
                source_records[key] = file_record(source)
                output_records[key] = file_record(output)
                build_stats[key] = stats

        temp_relative = str(temp_root.relative_to(PROJECT_ROOT))
        final_relative = str(output_root.relative_to(PROJECT_ROOT))
        for record in output_records.values():
            record['path'] = record['path'].replace(temp_relative, final_relative, 1)

        manifest = {
            'format_version': 1,
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'purpose': 'Isolated final OPD data for Llama-3.1-8B-Instruct',
            'builder': 'scripts/data_pipeline/llama31/build_final_opd_data.py',
            'source_manifest': file_record(sft_manifest_path),
            'source_sft_files': source_records,
            'opd_outputs': output_records,
            'build_stats': build_stats,
            'notes': [
                'Derived only from cleaned final Llama SFT data.',
                'Every row has teacher_tag and ends with role=assistant.',
                'Tool-call targets use Llama name+parameters assistant JSON.',
                'No historical Qwen or legacy Llama OPD file is modified.',
            ],
        }
        with (temp_root / 'manifest.json').open('w', encoding='utf-8') as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.write('\n')

        output_root.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temp_root, output_root)
    except Exception:
        shutil.rmtree(temp_root, ignore_errors=True)
        raise

    print(json.dumps(build_stats, ensure_ascii=False, indent=2))
    print(f'Manifest: {output_root / "manifest.json"}')


if __name__ == '__main__':
    main()
