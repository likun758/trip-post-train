#!/usr/bin/env bash
# RL 阶段评测：GRPO 模型在测试集上推理 → LLM-as-Judge（RL vs base / RL vs SFT / 可选 RL vs Qwen3-14B）→ 过程指标。
# base / SFT 的预测复用 sft/results/predictions/（先运行 sft/eval_sft.sh）。
#
# 用法（在仓库根目录执行）：
#   RL_MODEL=saved/output/grpo_parser_aligned_run/vX-xxx/checkpoint-150 bash rl/eval_rl.sh
#   WITH_14B=1 RL_MODEL=... bash rl/eval_rl.sh                       # 额外对比 Qwen3-14B
#   JUDGES="gpt=gpt-5.4-mini gemini=gemini-3-flash-preview" STAGES="judge stats" bash rl/eval_rl.sh
#   RL_RUN_DIR=saved/output/grpo_parser_aligned_run/vX-xxx STAGES=plot bash rl/eval_rl.sh  # 训练曲线 + rollout 检查
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON="${PYTHON:-python}"
RL_MODEL="${RL_MODEL:-}"
LARGE_MODEL="${LARGE_MODEL:-pretrained/Qwen/Qwen3-14B}"
WITH_14B="${WITH_14B:-0}"
RESULTS_DIR="${RESULTS_DIR:-rl/results}"
SFT_RESULTS_DIR="${SFT_RESULTS_DIR:-sft/results}"
JUDGES="${JUDGES:-gpt=${LLM_JUDGE_MODEL:-gpt-5.4-mini}}"
STAGES="${STAGES:-infer judge stats}"
RL_RUN_DIR="${RL_RUN_DIR:-}"
for p in "${RL_MODEL}" "${RL_RUN_DIR}"; do
  [[ "${p}" != *vX-xxx* ]] || { echo "${p}: replace vX-xxx with your actual run dir (saved/output/.../vX-xxx is a placeholder, see saved/README.md)" >&2; exit 1; }
done

PRED_DIR="${RESULTS_DIR}/predictions"
BASE_PRED="${SFT_RESULTS_DIR}/predictions/base.jsonl"
SFT_PRED="${SFT_RESULTS_DIR}/predictions/sft.jsonl"
mkdir -p "${PRED_DIR}" "${RESULTS_DIR}/judge"

has_stage() { [[ " ${STAGES} " == *" $1 "* ]]; }

if has_stage infer; then
  MODEL_DIR="${RL_MODEL:?set RL_MODEL to the GRPO checkpoint}" OUTPUT_PATH="${PRED_DIR}/rl.jsonl" bash harness/infer.sh
  if [[ "${WITH_14B}" == "1" ]]; then
    MODEL_DIR="${LARGE_MODEL}" OUTPUT_PATH="${PRED_DIR}/qwen3_14b.jsonl" bash harness/infer.sh
  fi
fi

if has_stage judge; then
  for f in "${BASE_PRED}" "${SFT_PRED}"; do
    [[ -f "${f}" ]] || { echo "missing ${f}: run sft/eval_sft.sh first" >&2; exit 1; }
  done
  # 对照组名=预测文件
  pairs=("base=${BASE_PRED}" "sft=${SFT_PRED}")
  [[ -f "${PRED_DIR}/qwen3_14b.jsonl" ]] && pairs+=("14b=${PRED_DIR}/qwen3_14b.jsonl")
  for spec in ${JUDGES}; do
    tag="${spec%%=*}"; model="${spec#*=}"
    for pair in "${pairs[@]}"; do
      ref_name="${pair%%=*}"; ref_path="${pair#*=}"
      "${PYTHON}" harness/llm_judge.py \
        --baseline "${ref_path}" \
        --prediction "${PRED_DIR}/rl.jsonl" \
        --model "${model}" \
        --output "${RESULTS_DIR}/judge/rl_vs_${ref_name}.${tag}.jsonl"
    done
  done
fi

if has_stage stats; then
  inputs=("base=${BASE_PRED}" "sft=${SFT_PRED}" "rl=${PRED_DIR}/rl.jsonl")
  [[ -f "${PRED_DIR}/qwen3_14b.jsonl" ]] && inputs+=("qwen3_14b=${PRED_DIR}/qwen3_14b.jsonl")
  "${PYTHON}" harness/eval_stats.py --input "${inputs[@]}" --output "${RESULTS_DIR}/eval_stats.json"
fi

if has_stage plot; then
  "${PYTHON}" rl/analysis/plot_training.py --run-dir "${RL_RUN_DIR:?set RL_RUN_DIR to the swift rlhf output dir}" \
    --out-dir "${RESULTS_DIR}/training"
  if [[ -f "${RL_RUN_DIR}/completions.jsonl" ]]; then
    "${PYTHON}" rl/analysis/inspect_rollouts.py --completions "${RL_RUN_DIR}/completions.jsonl" \
      --out-dir "${RESULTS_DIR}/training"
  fi
fi
