#!/usr/bin/env bash
# SFT 阶段评测：base / SFT 模型在测试集上推理 → LLM-as-Judge（SFT vs base）→ 过程指标。
# 结果写入 sft/results/，rl/eval_rl.sh 会复用这里的 base / SFT 预测，不再重复推理。
#
# 用法（在仓库根目录执行）：
#   SFT_MODEL=saved/output/qwen3_4b_sft_merged bash sft/eval_sft.sh
#   JUDGES="gpt=gpt-5.4-mini gemini=gemini-3-flash-preview" bash sft/eval_sft.sh   # 多裁判交叉打分
#   STAGES="judge stats" bash sft/eval_sft.sh                                      # 跳过推理，只重新打分
#   SFT_LOG=saved/output/qwen3_4b_sft/vX-xxx/logging.jsonl STAGES=plot bash sft/eval_sft.sh  # 训练曲线
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PYTHON:-python}"
BASE_MODEL="${BASE_MODEL:-pretrained/Qwen/Qwen3-4B-Instruct-2507}"
SFT_MODEL="${SFT_MODEL:-saved/output/qwen3_4b_sft_merged}"
RESULTS_DIR="${RESULTS_DIR:-sft/results}"
# 空格分隔的 tag=裁判模型；裁判接口见 .env 中 LLM_JUDGE_* / OPENAI_*
JUDGES="${JUDGES:-gpt=${LLM_JUDGE_MODEL:-gpt-5.4-mini}}"
STAGES="${STAGES:-infer judge stats}"
SFT_LOG="${SFT_LOG:-}"
for p in "${SFT_LOG}" "${SFT_MODEL:-}"; do
  [[ "${p}" != *vX-xxx* ]] || { echo "${p}: replace vX-xxx with your actual run dir (saved/output/.../vX-xxx is a placeholder, see saved/README.md)" >&2; exit 1; }
done

PRED_DIR="${RESULTS_DIR}/predictions"
mkdir -p "${PRED_DIR}" "${RESULTS_DIR}/judge"

has_stage() { [[ " ${STAGES} " == *" $1 "* ]]; }

if has_stage infer; then
  MODEL_DIR="${BASE_MODEL}" OUTPUT_PATH="${PRED_DIR}/base.jsonl" bash harness/infer.sh
  MODEL_DIR="${SFT_MODEL}"  OUTPUT_PATH="${PRED_DIR}/sft.jsonl"  bash harness/infer.sh
fi

if has_stage judge; then
  for spec in ${JUDGES}; do
    tag="${spec%%=*}"; model="${spec#*=}"
    "${PYTHON}" harness/llm_judge.py \
      --baseline "${PRED_DIR}/base.jsonl" \
      --prediction "${PRED_DIR}/sft.jsonl" \
      --model "${model}" \
      --output "${RESULTS_DIR}/judge/sft_vs_base.${tag}.jsonl"
  done
fi

if has_stage stats; then
  "${PYTHON}" harness/eval_stats.py \
    --input base="${PRED_DIR}/base.jsonl" sft="${PRED_DIR}/sft.jsonl" \
    --output "${RESULTS_DIR}/eval_stats.json"
fi

if has_stage plot; then
  "${PYTHON}" sft/analysis/plot_training.py --log "${SFT_LOG:?set SFT_LOG to swift sft logging.jsonl}" \
    --out-dir "${RESULTS_DIR}/training"
fi
