#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:?Usage: infer_server.sh MODEL OUTPUT_DIR GPU_ID PORT}"
OUTPUT_DIR="${2:?Usage: infer_server.sh MODEL OUTPUT_DIR GPU_ID PORT}"
GPU_ID="${3:?Usage: infer_server.sh MODEL OUTPUT_DIR GPU_ID PORT}"
PORT="${4:?Usage: infer_server.sh MODEL OUTPUT_DIR GPU_ID PORT}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
REPO_ROOT="$(cd "${PROJECT_DIR}/../.." && pwd)"
PYTHON="${PYTHON:-python}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/sampled/test_infer}"
TOKENIZER="${TOKENIZER:-${BASE_MODEL}}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.82}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-32768}"
VLLM_TENSOR_PARALLEL_SIZE="${VLLM_TENSOR_PARALLEL_SIZE:-1}"
SERVER_MAX_WAIT="${SERVER_MAX_WAIT:-900}"
MAX_WORKERS="${MAX_WORKERS:-8}"

export PATH="${REPO_ROOT}/envs/paper/bin:${PATH}"
export no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "${OUTPUT_DIR}"
if curl --noproxy '*' -s --max-time 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "Port ${PORT} already serves a model." >&2
    exit 1
fi

# Use vLLM's native completions endpoint. ms-swift's deploy wrapper parses a
# valid Llama JSON function call into ``tool_calls`` and then rejects it while
# converting the response back to the legacy completions schema. Prompt
# rendering remains client-side and identical to training.
CUDA_VISIBLE_DEVICES="${GPU_ID}" setsid "${PYTHON}" \
    -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" \
    --served-model-name "${MODEL}" \
    --trust-remote-code \
    --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
    --max-model-len "${VLLM_MAX_MODEL_LEN}" \
    --tensor-parallel-size "${VLLM_TENSOR_PARALLEL_SIZE}" \
    --port "${PORT}" \
    --host 127.0.0.1 \
    > "${OUTPUT_DIR}/server.log" 2>&1 &
SERVER_PID=$!

cleanup() {
    kill -- -"${SERVER_PID}" 2>/dev/null || true
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
    sleep 5
}
trap cleanup EXIT

waited=0
until curl --noproxy '*' -s --max-time 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo "Server exited before readiness; see ${OUTPUT_DIR}/server.log." >&2
        exit 1
    fi
    sleep 2
    waited=$((waited + 2))
    if [ "${waited}" -ge "${SERVER_MAX_WAIT}" ]; then
        echo "Server did not start within ${SERVER_MAX_WAIT}s." >&2
        exit 1
    fi
done
echo "Server ready after ${waited}s; running Llama-native inference."

"${PYTHON}" -u "${SCRIPT_DIR}/infer_client.py" \
    --data-dir "${DATA_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --tokenizer "${TOKENIZER}" \
    --port "${PORT}" \
    --max-new-tokens 512 \
    --max-workers "${MAX_WORKERS}"

if find "${OUTPUT_DIR}" -maxdepth 1 -type f -name '*.errors.json' -print -quit | grep -q .; then
    echo "At least one dataset contains request errors." >&2
    exit 1
fi
