#!/usr/bin/env bash
set -euo pipefail

args=(
  "${MODEL_PATH}"
  --host 0.0.0.0
  --port "${PORT:-8000}"
  --served-model-name "${SERVED_MODEL_NAME:-voiceify}"
  --max-model-len "${MAX_MODEL_LEN:-4096}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}"
  --limit-mm-per-prompt '{"image": 0, "audio": 0}'
)

if [[ -n "${QUANTIZATION:-}" ]]; then
  args+=(--quantization "${QUANTIZATION}")
fi

exec vllm serve "${args[@]}" "$@"
