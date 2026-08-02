#!/bin/bash
# Llama-3.1 student-aware support baseline using teacher/student top-K union.
# Set BASE_MODEL, TOOLCALL_TRAIN_DATA, RESPONSE_TRAIN_DATA, teacher URLs, and OUTPUT_DIR before running.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
BASE_MODEL="${BASE_MODEL:?Set BASE_MODEL=/path/to/base/model}"
TOOLCALL_TRAIN_DATA="${TOOLCALL_TRAIN_DATA:-${PROJECT_DIR}/data/processed/llama31/opd/gkd_toolcall.jsonl}"
RESPONSE_TRAIN_DATA="${RESPONSE_TRAIN_DATA:-${PROJECT_DIR}/data/processed/llama31/opd/gkd_response.jsonl}"
TOOLCALL_TEACHER_URL="${TOOLCALL_TEACHER_URL:-http://TOOLCALL_TEACHER_HOST:9001}"
RESPONSE_TEACHER_URL="${RESPONSE_TEACHER_URL:-http://RESPONSE_TEACHER_HOST:9002}"
TEACHER_MODEL_SERVERS="${TEACHER_MODEL_SERVERS:-{\"tool_call\": \"${TOOLCALL_TEACHER_URL}\", \"response\": \"${RESPONSE_TEACHER_URL}\"}}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/outputs/checkpoints/llama31-topk-union}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
TP_SIZE="${TP_SIZE:-8}"
VLLM_TP_SIZE="${VLLM_TP_SIZE:-4}"
SEED="${SEED:-42}"
DATA_SEED="${DATA_SEED:-${SEED}}"

NPROC_PER_NODE="${NPROC_PER_NODE}" \
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
NCCL_TIMEOUT="${NCCL_TIMEOUT:-300}" \
TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-300}" \
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
megatron rlhf \
    --rlhf_type gkd \
    --finetune \
    --tuner_type full \
    --torch_dtype bfloat16 \
    --attention_backend flash \
    --optimizer_cpu_offload true \
    --seed "${SEED}" \
    --data_seed "${DATA_SEED}" \
    \
    --dataset "${TOOLCALL_TRAIN_DATA}" "${RESPONSE_TRAIN_DATA}" \
    --padding_free true \
    --max_length 14000 \
    --truncation_strategy delete \
    \
    --model "${BASE_MODEL}" \
    --model_type llama \
    --template llama3_2 \
    --template_backend swift \
    --external_plugins "${PROJECT_DIR}/code/protocols/llama31_tool_protocol.py" \
    --agent_template llama3_1_native \
    --loss_scale 'last_response' \
    \
    --teacher_model_servers "${TEACHER_MODEL_SERVERS}" \
    --teacher_api_max_workers 1 \
    --teacher_api_min_success_ratio 0.8 \
    --teacher_api_max_step_retries 1 \
    --teacher_api_type hf \
    --gkd_monitoring true \
    --gkd_diag_steps 10 \
    --gkd_diag_samples 2 \
    --gkd_diag_topk 16 \
    \
    --enable_thinking false \
    --use_vllm true \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.4 \
    --vllm_max_model_len 15000 \
    --vllm_tensor_parallel_size "${VLLM_TP_SIZE}" \
    --sleep_level 2 \
    \
    --lmbda 0.8 \
    --seq_kd false \
    --sft_alpha 0.3 \
    --beta 0.5 \
    --gkd_logits_topk 32 \
    --gkd_tool_entry_prefix '{"name"' \
    --gkd_support_mode teacher_student_union \
    --max_completion_length 512 \
    \
    --num_train_epochs 1 \
    --micro_batch_size 4 \
    --global_batch_size 96 \
    \
    --lr 5e-6 \
    --lr_warmup_fraction 0.1 \
    \
    --tensor_model_parallel_size "${TP_SIZE}" \
    --sequence_parallel true \
    --expert_model_parallel_size 1 \
    --pipeline_model_parallel_size 1 \
    --context_parallel_size 1 \
    \
    --logging_steps 1 \
    --no_save_optim \
    --no_save_rng \
    --save_steps 50 \
    --save_total_limit 20 \
    --output_dir "${OUTPUT_DIR}"
