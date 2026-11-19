#!/usr/bin/env bash
# ==============================================================================
# Kosera SPK — Persistent GPU vLLM Inference Server Launcher (Phase 7.2)
#
# Serves the merged bfloat16 Qwen2.5-7B-Instruct + QLoRA model exported by
# notebooks/phase7_export_model.ipynb with an OpenAI-compatible API and Hermes
# tool-call parser (compatible with Qwen2.5 <tool_call> format).
#
# Usage:
#   chmod +x deploy/vllm_launch.sh
#   MODEL_PATH=/path/to/outputs-phase-7/merged_bf16 LLM_API_KEY=your-secret ./deploy/vllm_launch.sh
#
# Corresponding kosera-spk/.env.local configuration:
#   LLM_PROVIDER=openai-compatible
#   LLM_SERVICE_URL=http://<gpu-host>:8001
#   LLM_MODEL_NAME=kosera-qwen2.5-7b
#   LLM_API_KEY=your-secret
# ==============================================================================

set -euo pipefail

MODEL_PATH="${MODEL_PATH:-./outputs-phase-7/merged_bf16}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-kosera-qwen2.5-7b}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8001}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
DTYPE="${DTYPE:-bfloat16}"

EXTRA_ARGS=()
if [[ -n "${LLM_API_KEY:-}" ]]; then
  EXTRA_ARGS+=(--api-key "${LLM_API_KEY}")
fi

echo "Launching vLLM OpenAI-compatible server..."
echo "  Model path        : ${MODEL_PATH}"
echo "  Served model name : ${SERVED_MODEL_NAME}"
echo "  Bind              : ${HOST}:${PORT}"

exec python3 -m vllm.entrypoints.openai.api_server \
  --model "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --dtype "${DTYPE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  "${EXTRA_ARGS[@]}"
