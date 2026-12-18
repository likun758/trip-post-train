#!/usr/bin/env bash
# 在测试集上跑 ReAct 推理，输出供 harness/llm_judge.py 打分（通常由 sft/eval_sft.sh、rl/eval_rl.sh 调用）。
# 用法（在仓库根目录执行）：
#   MODEL_DIR=pretrained/Qwen/Qwen3-4B-Instruct-2507 OUTPUT_PATH=saved/predictions/base.jsonl bash harness/infer.sh
#   MODEL_DIR=saved/output/qwen3_4b_sft_merged      OUTPUT_PATH=saved/predictions/sft.jsonl  bash harness/infer.sh
#   MODEL_DIR=saved/output/grpo_parser_aligned_run/vX-xxx/checkpoint-150 OUTPUT_PATH=saved/predictions/rl.jsonl bash harness/infer.sh
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

MODEL_DIR="${MODEL_DIR:-pretrained/Qwen/Qwen3-4B-Instruct-2507}"
DATASET_PATH="${DATASET_PATH:-data/final/test_final.jsonl}"
OUTPUT_PATH="${OUTPUT_PATH:-saved/predictions/predict_output.jsonl}"
INFER_BACKEND="${INFER_BACKEND:-transformers}"
[[ -f "${DATASET_PATH}" ]] || { echo "missing ${DATASET_PATH}: run bash data/download.sh first" >&2; exit 1; }
NUM_SAMPLES="${NUM_SAMPLES:-$(wc -l < "${DATASET_PATH}" | tr -d ' ')}"
for p in "${MODEL_DIR}"; do
  [[ "${p}" != *vX-xxx* ]] || { echo "${p}: replace vX-xxx with your actual run dir (saved/output/.../vX-xxx is a placeholder, see saved/README.md)" >&2; exit 1; }
done

python harness/run_react.py \
  --infer_backend "${INFER_BACKEND}" \
  --dataset_path "${DATASET_PATH}" \
  --model_dir "${MODEL_DIR}" \
  --tools_dir harness/tools \
  --start_idx 0 \
  --num_samples "${NUM_SAMPLES}" \
  --max_turns 13 \
  --max_new_tokens 5000 \
  --temperature 0.2 \
  --top_p 0.95 \
  --top_k 50 \
  --tool_first_enforce \
  --system_max_tool_calls 13 \
  --max_same_tool_call_rounds 3 \
  --save_full_messages \
  --output_path "${OUTPUT_PATH}" \
  "$@"
