"""Client for server-based inference: sends requests to vLLM OpenAI-compatible API.

Called by infer_server.sh. Processes all .jsonl files in data_dir, writes one
output file per dataset to output_dir.
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

TIMEOUT = 120
_THREAD_LOCAL = threading.local()

DATASET_MAX_NEW_TOKENS = {
    "when2call_mcq": 16,
    "when2call_llm_judge": 512,
}


def get_request_session():
    """Return a per-thread session that ignores cluster-level proxy variables."""
    session = getattr(_THREAD_LOCAL, "request_session", None)
    if session is None:
        session = requests.Session()
        session.trust_env = False
        _THREAD_LOCAL.request_session = session
    return session


def get_dataset_max_new_tokens(data_path, fallback):
    """Return the generation length used by the original infer.sh for this dataset."""
    stem = data_path.stem
    if stem in DATASET_MAX_NEW_TOKENS:
        return DATASET_MAX_NEW_TOKENS[stem]
    if stem.startswith("apigen_mt_"):
        return 512
    if stem.startswith("bfcl_"):
        return 256
    return fallback


def get_model_name(base_url):
    """Query /v1/models to get the served model name."""
    resp = get_request_session().get(f"{base_url}/v1/models", timeout=10)
    resp.raise_for_status()
    models = resp.json()["data"]
    return models[0]["id"]


def convert_messages_for_qwen(messages):
    """Convert ms-swift tool_call/tool_response roles to Qwen3.5 native format.

    Qwen3.5 template expects:
    - tool_call → assistant message with <tool_call> formatted content
    - tool_response → user message wrapped in <tool_response>...</tool_response>
    """
    converted = []
    for msg in messages:
        role = msg["role"]

        if role == "tool_call":
            content = msg["content"]
            try:
                tc_data = json.loads(content)
                name = tc_data.get("name", "unknown")
                arguments = tc_data.get("arguments", {})
                # Format as Qwen3.5 native tool_call
                parts = [f"<tool_call>\n<function={name}>"]
                if isinstance(arguments, dict):
                    for k, v in arguments.items():
                        if isinstance(v, (dict, list)):
                            v = json.dumps(v, ensure_ascii=False)
                        parts.append(f"<parameter={k}>\n{v}\n</parameter>")
                parts.append("</function>\n</tool_call>")
                formatted = "\n".join(parts)
            except (json.JSONDecodeError, TypeError):
                formatted = f"<tool_call>\n{content}\n</tool_call>"
            converted.append({"role": "assistant", "content": formatted})

        elif role == "tool_response":
            converted.append({
                "role": "user",
                "content": f"<tool_response>\n{msg['content']}\n</tool_response>",
            })
        else:
            converted.append(msg)

    return converted


TOOL_PROMPT_PREFIX = """# Tools

You have access to the following functions:

<tools>
{tools_json}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"""


def inject_tools_into_messages(messages, tools_field):
    """Inject tools into system message following Qwen3.5 chat template format.

    This avoids passing tools as API-level parameter which triggers vLLM's
    tool call parsing layer that conflicts with the model's native format.
    """
    if not tools_field:
        return messages

    tools_field = normalize_tools_for_qwen(tools_field)

    tools_json = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools_field)
    tool_section = TOOL_PROMPT_PREFIX.format(tools_json=tools_json)

    messages = list(messages)
    if messages and messages[0]["role"] == "system":
        original_system = messages[0]["content"]
        messages[0] = {
            "role": "system",
            "content": tool_section + "\n\n" + original_system,
        }
    else:
        messages.insert(0, {"role": "system", "content": tool_section})

    return messages


def normalize_tools_for_qwen(tools_field):
    """Match ms-swift Qwen3.5 tool rendering used during training.

    The training template wraps raw tools as
    {"type": "function", "function": {...}} before rendering them inside the
    <tools> block. Keep already-wrapped tools unchanged.
    """
    if isinstance(tools_field, str):
        tools_field = json.loads(tools_field)

    if isinstance(tools_field, dict):
        tools_field = [tools_field]

    normalized = []
    for tool in tools_field:
        if isinstance(tool, str):
            tool = json.loads(tool)
        if isinstance(tool, dict) and "type" in tool and "function" in tool:
            normalized.append(tool)
        else:
            normalized.append({"type": "function", "function": tool})
    return normalized


def send_request(
    base_url, model_name, messages, max_new_tokens, repetition_penalty=None
):
    """Send a single chat completion request.

    Tools are injected in the system prompt by the training template, so we do NOT
    pass them as API-level tools — this avoids vLLM's tool parsing layer which
    conflicts with the model's native <tool_call> format.
    """
    payload = {
        "model": model_name,
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": 0,
        "top_p": 1,
        "stream": False,
    }
    if repetition_penalty is not None:
        payload["repetition_penalty"] = repetition_penalty

    resp = get_request_session().post(
        f"{base_url}/v1/chat/completions",
        json=payload,
        timeout=TIMEOUT,
    )
    if resp.status_code != 200:
        error_detail = resp.text[:500]
        raise RuntimeError(f"HTTP {resp.status_code}: {error_detail}")
    result = resp.json()
    choice = result["choices"][0]
    return choice["message"].get("content", "")


def process_dataset(
    base_url,
    model_name,
    data_path,
    output_path,
    max_new_tokens,
    max_workers=8,
    repetition_penalty=None,
):
    """Process one dataset file, writing results to output_path."""
    if output_path.exists():
        print(f"  [SKIP] {output_path.name} already exists")
        return

    samples = []
    with open(data_path) as f:
        for line in f:
            if line.strip():
                samples.append(json.loads(line))

    if not samples:
        print(f"  [SKIP] {data_path.name} is empty")
        return

    print(f"  [INFER] {data_path.name} ({len(samples)} samples) -> {output_path.name}")
    start_time = time.time()

    results = [None] * len(samples)
    errors = []

    def infer_one(idx):
        sample = samples[idx]
        messages = convert_messages_for_qwen(sample["messages"])
        messages = inject_tools_into_messages(messages, sample.get("tools"))
        response = send_request(
            base_url,
            model_name,
            messages,
            max_new_tokens,
            repetition_penalty,
        )
        return idx, response

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(infer_one, i): i for i in range(len(samples))}
        done_count = 0
        for future in as_completed(futures):
            try:
                idx, response = future.result()
                results[idx] = response
            except Exception as e:
                idx = futures[future]
                results[idx] = ""
                errors.append((idx, str(e)))
            done_count += 1
            if done_count % 200 == 0 or done_count == len(samples):
                elapsed = time.time() - start_time
                print(f"    {done_count}/{len(samples)} ({elapsed:.1f}s)")

    if errors:
        print(f"    WARNING: {len(errors)} errors (first: sample {errors[0][0]}: {errors[0][1][:100]})")

    with open(output_path, "w") as f:
        for i, sample in enumerate(samples):
            output_record = {
                "messages": sample["messages"] + [{"role": "assistant", "content": results[i] or ""}],
                "response": results[i] or "",
            }
            for key in sample:
                if key not in ("messages", "tools"):
                    output_record[key] = sample[key]
            f.write(json.dumps(output_record, ensure_ascii=False) + "\n")

    elapsed = time.time() - start_time
    print(f"    Done in {elapsed:.1f}s ({len(samples)/elapsed:.1f} samples/s)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Directory with test_infer .jsonl files")
    parser.add_argument("--output_dir", required=True, help="Directory to write results")
    parser.add_argument("--port", type=int, default=8721)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=None,
        help="Optional explicit value to override model-specific generation defaults.",
    )
    parser.add_argument(
        "--dataset_files",
        nargs="+",
        default=None,
        help="Optional dataset filenames under data_dir. Defaults to all *.jsonl files.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    base_url = f"http://127.0.0.1:{args.port}"

    # Collect dataset files
    if args.dataset_files:
        datasets = [data_dir / name for name in args.dataset_files]
        missing = [path.name for path in datasets if not path.exists()]
        if missing:
            print(f"Error: dataset file(s) not found in {data_dir}: {', '.join(missing)}")
            sys.exit(1)
    else:
        datasets = sorted(data_dir.glob("*.jsonl"))
    if not datasets:
        print(f"Error: No .jsonl files found in {data_dir}")
        sys.exit(1)

    # Get the actual model name from server
    model_name = get_model_name(base_url)
    print(f"Found {len(datasets)} datasets to process")
    print(f"Server: {base_url}")
    print(f"Model: {model_name}")
    print("Max new tokens: per-dataset overrides; fallback =", args.max_new_tokens)
    print(f"Max workers: {args.max_workers}")
    print(f"Repetition penalty: {args.repetition_penalty or 'model default'}")
    print()

    for data_path in datasets:
        output_path = output_dir / data_path.name
        max_new_tokens = get_dataset_max_new_tokens(data_path, args.max_new_tokens)
        print(f"Dataset max_new_tokens: {data_path.name} -> {max_new_tokens}")
        process_dataset(
            base_url,
            model_name,
            data_path,
            output_path,
            max_new_tokens,
            args.max_workers,
            args.repetition_penalty,
        )

    print("\nAll datasets processed.")


if __name__ == "__main__":
    main()
