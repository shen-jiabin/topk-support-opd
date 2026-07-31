#!/bin/bash
# Server-based batch inference: load model once, infer all test sets via OpenAI-compatible API.
#
# Usage:
#   bash scripts/infer_server.sh <model_path> <output_dir> [gpu_ids] [tp_size] [fallback_max_new_tokens]
#
# Examples:
#   bash scripts/infer_server.sh /path/to/checkpoint output/eval_v1 4,5,6,7 4
#   bash scripts/infer_server.sh /path/to/checkpoint output/eval_v1 0,1,2,3,4,5,6,7 8 512
#
# infer_client.py uses per-dataset generation lengths matching infer.sh:
#   APIGen-MT=512, When2Call MCQ=16, When2Call LLM Judge=512, BFCL=256.
# The fifth argument is only a fallback for unknown dataset files.

set -euo pipefail

MODEL="${1:?Usage: bash scripts/infer_server.sh <model_path> <output_dir> [gpu_ids] [tp_size] [fallback_max_new_tokens]}"
OUTPUT_DIR="${2:?Usage: bash scripts/infer_server.sh <model_path> <output_dir> [gpu_ids] [tp_size] [fallback_max_new_tokens]}"
GPU_IDS="${3:-0,1,2,3,4,5,6,7}"
TP_SIZE="${4:-8}"
MAX_NEW_TOKENS="${5:-512}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.9}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-32768}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data/sampled/test_infer}"
PORT="${PORT:-8721}"

# Some cluster shells export http_proxy/https_proxy globally. The inference
# client talks to a local vLLM server, so localhost must bypass those proxies.
export no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"

if [ ! -d "$DATA_DIR" ]; then
    echo "Error: Inference data not found at $DATA_DIR"
    echo "Run 'python scripts/data_pipeline/build_inference_inputs.py' first."
    exit 1
fi

if curl --noproxy "*" -s "http://127.0.0.1:${PORT}/v1/models" > /dev/null 2>&1; then
    echo "Error: port ${PORT} is already serving a model. Stop the existing server before starting inference."
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "========================================"
echo " Server-based Inference"
echo "========================================"
echo "Model:          $MODEL"
echo "Output:         $OUTPUT_DIR"
echo "GPUs:           $GPU_IDS (TP=$TP_SIZE)"
echo "Fallback max new tokens: $MAX_NEW_TOKENS"
echo "Dataset max new tokens:  APIGen-MT=512, When2Call MCQ=16, When2Call Judge=512, BFCL=256"
echo "Port:           $PORT"
echo "vLLM GPU memory utilization: $VLLM_GPU_MEMORY_UTILIZATION"
echo "vLLM max model length: $VLLM_MAX_MODEL_LEN"
echo ""

# --- Start vLLM server ---
echo "[1/3] Starting vLLM server..."
CUDA_VISIBLE_DEVICES=$GPU_IDS \
setsid swift deploy \
    --model "$MODEL" \
    --infer_backend vllm \
    --vllm_gpu_memory_utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
    --max_model_len "$VLLM_MAX_MODEL_LEN" \
    --vllm_tensor_parallel_size "$TP_SIZE" \
    --vllm_enable_prefix_caching true \
    --enable_thinking false \
    --port "$PORT" \
    --host 127.0.0.1 \
    > "${OUTPUT_DIR}/server.log" 2>&1 &

SERVER_PID=$!
echo "  Server PID: $SERVER_PID"

cleanup() {
    echo ""
    echo "[CLEANUP] Shutting down server (PID=$SERVER_PID)..."
    kill -- -$SERVER_PID 2>/dev/null || true
    kill $SERVER_PID 2>/dev/null || true
    wait $SERVER_PID 2>/dev/null || true
    sleep 2
    echo "[CLEANUP] Server stopped."
}
trap cleanup EXIT

# Wait for server to be ready
echo "  Waiting for server to be ready..."
MAX_WAIT="${SERVER_MAX_WAIT:-300}"
WAITED=0
while ! curl --noproxy "*" -s "http://127.0.0.1:${PORT}/v1/models" > /dev/null 2>&1; do
    sleep 2
    WAITED=$((WAITED + 2))
    if [ $WAITED -ge $MAX_WAIT ]; then
        echo "Error: Server did not start within ${MAX_WAIT}s. Check ${OUTPUT_DIR}/server.log"
        exit 1
    fi
done
echo "  Server ready! (waited ${WAITED}s)"
echo ""

# --- Run inference ---
echo "[2/3] Running inference on all datasets..."
CLIENT_ARGS=(
    --data_dir "$DATA_DIR"
    --output_dir "$OUTPUT_DIR"
    --port "$PORT"
    --max_new_tokens "$MAX_NEW_TOKENS"
)
if [ -n "${REPETITION_PENALTY:-}" ]; then
    CLIENT_ARGS+=(--repetition_penalty "$REPETITION_PENALTY")
fi

python3 -u "${SCRIPT_DIR}/infer_client.py" \
    "${CLIENT_ARGS[@]}"

echo ""
echo "[3/3] Inference complete. Results in: $OUTPUT_DIR"
echo "Server will be shut down automatically."
