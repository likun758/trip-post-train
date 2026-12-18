#!/usr/bin/env bash
# 数据处理流水线：蒸馏轨迹 -> 规则过滤 -> 格式转换 -> LLM-as-Judge -> 切分。
#
# 在仓库根目录执行：
#   bash data/run_pipeline.sh                # 从 saved/ 下的原始轨迹开始，重跑全部清洗与切分（会调用 Judge 模型）
#   REUSE_JUDGE=1 bash data/run_pipeline.sh  # 复用 data/clean/*_judged_full.jsonl 中已有的打分，不调用 LLM
#   REUSE_SPLIT=/path/to/final bash data/run_pipeline.sh  # 复用已有切分的 id 与顺序
#
# 前置步骤（耗时 / 花钱，按需单独执行）：
#   0. 问题扩增：data/data_expansion.ipynb  -> data/seed/train_expansion.jsonl
#   1. 轨迹蒸馏：python data/data_distill.py -> saved/train_expansion/*.json, saved/test/*.json
set -euo pipefail

SAVED_DIR="${SAVED_DIR:-saved}"
CLEAN_DIR="${CLEAN_DIR:-data/clean}"
FINAL_DIR="${FINAL_DIR:-data/final}"
REUSE_JUDGE="${REUSE_JUDGE:-0}"
REUSE_SPLIT="${REUSE_SPLIT:-}"
RL_SIZE="${RL_SIZE:-200}"
VAL_SIZE="${VAL_SIZE:-31}"
SEED="${SEED:-42}"

# 各阶段的过滤模式（与 data/final 的实际生成方式一致）：
# 训练集过滤掉含失败工具返回的轨迹；测试集只过滤空返回与无效答案。
TRAIN_FILTER_MODE="${TRAIN_FILTER_MODE:-strict_practical}"
TEST_FILTER_MODE="${TEST_FILTER_MODE:-empty_and_invalid}"

# 只有两个目录里都有蒸馏轨迹（*.json）时才重跑第 2 步；空目录（如仓库自带的占位目录）不能覆盖 data/clean/。
has_trajectories() { compgen -G "$1/*.json" > /dev/null; }
if has_trajectories "${SAVED_DIR}/train_expansion" && has_trajectories "${SAVED_DIR}/test"; then
  echo "== Stage 2: rule-based filtering"
  python data/simple_filter.py --input-dir "${SAVED_DIR}/train_expansion" --output "${CLEAN_DIR}/train.jsonl"
  python data/simple_filter.py --input-dir "${SAVED_DIR}/test" --output "${CLEAN_DIR}/test.jsonl"
else
  echo "== Stage 2: skipped (no trajectories in ${SAVED_DIR}/{train_expansion,test}), using existing ${CLEAN_DIR}/{train,test}.jsonl"
fi

echo "== Stage 3: format conversion"
python data/format_filter.py --filter-mode "${TRAIN_FILTER_MODE}" \
  --input "${CLEAN_DIR}/train.jsonl" \
  --output "${CLEAN_DIR}/train_clean_openai_toolcalls.jsonl" \
  --report "${CLEAN_DIR}/train_clean_openai_toolcalls_report.json" > /dev/null
python data/format_filter.py --filter-mode "${TEST_FILTER_MODE}" \
  --input "${CLEAN_DIR}/test.jsonl" \
  --output "${CLEAN_DIR}/test_clean_openai_toolcalls.jsonl" \
  --report "${CLEAN_DIR}/test_clean_openai_toolcalls_report.json" > /dev/null

echo "== Stage 4: LLM-as-Judge"
for split in train test; do
  judge_args=(--output "${CLEAN_DIR}/${split}_clean_judged_full.jsonl")
  if [[ "${REUSE_JUDGE}" == "1" ]]; then
    judge_args=(--judged-input "${CLEAN_DIR}/${split}_clean_judged_full.jsonl")
  fi
  python data/quality_filter.py \
    --input "${CLEAN_DIR}/${split}_clean_openai_toolcalls.jsonl" \
    "${judge_args[@]}" \
    --summary-output "${CLEAN_DIR}/${split}_clean_judged_summary.json" \
    --filtered-output "${CLEAN_DIR}/${split}_clean_judged_filtered.jsonl" > /dev/null
done

echo "== Stage 5: split"
split_args=(--train-input "${CLEAN_DIR}/train_clean_judged_filtered.jsonl" --output-dir "${FINAL_DIR}")
if [[ -n "${REUSE_SPLIT}" ]]; then
  # 复用切分时，测试集从格式转换后的全集中按 id 选取。
  split_args+=(--test-input "${CLEAN_DIR}/test_clean_openai_toolcalls.jsonl" --reuse-split "${REUSE_SPLIT}")
else
  split_args+=(--test-input "${CLEAN_DIR}/test_clean_judged_filtered.jsonl"
               --rl-size "${RL_SIZE}" --val-size "${VAL_SIZE}" --seed "${SEED}")
fi
python data/split_dataset.py "${split_args[@]}"
