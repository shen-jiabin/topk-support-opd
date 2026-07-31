#!/usr/bin/env python3
"""Run Llama 3.1 evaluation through vLLM's raw completions endpoint.

Prompts are rendered locally with the same opt-in ms-swift agent template used
for training.  Sending raw prompts avoids a second server-side chat/tool
template pass and keeps train/eval serialization identical.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_DIR = PROJECT_ROOT / 'scripts' / 'protocols'
sys.path.insert(0, str(PROTOCOL_DIR))

from llama31_tool_protocol import AGENT_TEMPLATE_NAME  # noqa: E402,F401
from swift.model import get_model_processor  # noqa: E402
from swift.template import get_template  # noqa: E402


DEFAULT_DATA_DIR = PROJECT_ROOT / 'data' / 'sampled' / 'test_infer'
DEFAULT_TOKENIZER = Path('${BASE_MODEL}')
TIMEOUT = 120
THREAD_LOCAL = threading.local()
DATASET_MAX_NEW_TOKENS = {
    'when2call_mcq': 16,
    'when2call_llm_judge': 512,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument('--port', type=int, default=8721)
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--max-workers', type=int, default=8)
    parser.add_argument('--repetition-penalty', type=float, default=None)
    parser.add_argument('--dataset-files', nargs='+', default=None)
    return parser.parse_args()


def request_session() -> requests.Session:
    session = getattr(THREAD_LOCAL, 'session', None)
    if session is None:
        session = requests.Session()
        session.trust_env = False
        THREAD_LOCAL.session = session
    return session


def get_model_name(base_url: str) -> str:
    response = request_session().get(f'{base_url}/v1/models', timeout=10)
    response.raise_for_status()
    return response.json()['data'][0]['id']


def max_new_tokens_for(path: Path, fallback: int) -> int:
    if path.stem in DATASET_MAX_NEW_TOKENS:
        return DATASET_MAX_NEW_TOKENS[path.stem]
    if path.stem.startswith('apigen_mt_'):
        return 512
    if path.stem.startswith('bfcl_'):
        return 256
    return fallback


def load_renderer(tokenizer_path: Path):
    _, processor = get_model_processor(
        str(tokenizer_path), load_model=False, model_type='llama')
    template = get_template(
        processor,
        template_type='llama3_2',
        agent_template=AGENT_TEMPLATE_NAME,
        template_backend='swift',
        max_length=131072,
    )
    template.set_mode('transformers')
    return processor, template


def render_prompt(sample: dict, processor, template) -> str:
    request = {
        'messages': copy.deepcopy(sample['messages']),
        'tools': copy.deepcopy(sample.get('tools')),
    }
    encoded = template.encode(request)
    return processor.decode(encoded['input_ids'], skip_special_tokens=False)


def send_completion(
    base_url: str,
    model_name: str,
    prompt: str,
    max_new_tokens: int,
    stop_token_ids: list[int],
    repetition_penalty: float | None,
) -> str:
    payload = {
        'model': model_name,
        'prompt': prompt,
        'max_tokens': max_new_tokens,
        'temperature': 0,
        'top_p': 1,
        'stream': False,
        'add_special_tokens': False,
        'stop_token_ids': stop_token_ids,
    }
    if repetition_penalty is not None:
        payload['repetition_penalty'] = repetition_penalty
    response = request_session().post(
        f'{base_url}/v1/completions', json=payload, timeout=TIMEOUT)
    if response.status_code != 200:
        raise RuntimeError(f'HTTP {response.status_code}: {response.text[:500]}')
    return response.json()['choices'][0].get('text', '')


def process_dataset(
    data_path: Path,
    output_path: Path,
    base_url: str,
    model_name: str,
    processor,
    template,
    max_new_tokens: int,
    max_workers: int,
    repetition_penalty: float | None,
) -> None:
    if output_path.exists():
        print(f'[SKIP] {output_path.name}')
        return

    with data_path.open(encoding='utf-8') as f:
        samples = [json.loads(line) for line in f if line.strip()]
    prompts = [render_prompt(sample, processor, template) for sample in samples]
    stop_token_ids = [
        token_id
        for token in ('<|eot_id|>', '<|eom_id|>')
        if (token_id := processor.convert_tokens_to_ids(token))
        != processor.unk_token_id
    ]

    print(f'[INFER] {data_path.name}: {len(samples)} samples, max_tokens={max_new_tokens}')
    start = time.time()
    results = [''] * len(samples)
    errors = []

    def infer_one(index: int):
        response = send_completion(
            base_url,
            model_name,
            prompts[index],
            max_new_tokens,
            stop_token_ids,
            repetition_penalty,
        )
        return index, response

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(infer_one, index): index for index in range(len(samples))}
        for completed, future in enumerate(as_completed(futures), 1):
            index = futures[future]
            try:
                _, results[index] = future.result()
            except Exception as exc:  # Keep line alignment for evaluator recovery.
                errors.append((index, str(exc)))
            if completed % 200 == 0 or completed == len(samples):
                print(f'  {completed}/{len(samples)} ({time.time() - start:.1f}s)')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + '.tmp')
    with temp_path.open('w', encoding='utf-8') as f:
        for sample, response in zip(samples, results):
            record = {
                'messages': sample['messages'] + [{'role': 'assistant', 'content': response}],
                'response': response,
            }
            for key, value in sample.items():
                if key not in {'messages', 'tools'}:
                    record[key] = value
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
    os.replace(temp_path, output_path)
    print(f'  saved={output_path}, errors={len(errors)}')
    if errors:
        error_path = output_path.with_suffix('.errors.json')
        error_path.write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding='utf-8')


def main() -> None:
    args = parse_args()
    if args.dataset_files:
        datasets = [args.data_dir / filename for filename in args.dataset_files]
    else:
        datasets = sorted(args.data_dir.glob('*.jsonl'))
    missing = [str(path) for path in datasets if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing datasets: {missing}')
    if not datasets:
        raise FileNotFoundError(f'No JSONL datasets under {args.data_dir}')

    processor, template = load_renderer(args.tokenizer)
    base_url = f'http://127.0.0.1:{args.port}'
    model_name = get_model_name(base_url)
    print(f'Model: {model_name}')
    print('Protocol: llama3_1_native + swift backend; endpoint: completions')

    for data_path in datasets:
        process_dataset(
            data_path,
            args.output_dir / data_path.name,
            base_url,
            model_name,
            processor,
            template,
            max_new_tokens_for(data_path, args.max_new_tokens),
            args.max_workers,
            args.repetition_penalty,
        )


if __name__ == '__main__':
    main()
