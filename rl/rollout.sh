#!/usr/bin/env bash
# 启动 GRPO 的 vLLM rollout 服务（工具在这个进程里执行），先于 train_rl.sh 启动。
# 用法（在仓库根目录执行）：bash rl/rollout.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common_env.sh"

ROLLOUT_CUDA_VISIBLE_DEVICES="${ROLLOUT_CUDA_VISIBLE_DEVICES:-0,1}"

CUDA_VISIBLE_DEVICES="${ROLLOUT_CUDA_VISIBLE_DEVICES}" \
swift rollout \
  --model "${MODEL_PATH}" \
  --external_plugins "${SCHEDULER_PLUGIN}" \
  --multi_turn_scheduler travel_tool_loop \
  --vllm_use_async_engine true \
  --vllm_max_model_len "${MAX_LENGTH}" \
  --vllm_tensor_parallel_size 2 \
  --vllm_gpu_memory_utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
  --max_turns "${MAX_TURNS}"
