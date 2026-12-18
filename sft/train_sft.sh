#!/usr/bin/env bash
# SFT 冷启动（LoRA）。在仓库根目录执行：bash sft/train_sft.sh
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

MODEL_PATH="${MODEL_PATH:-pretrained/Qwen/Qwen3-4B-Instruct-2507}"
TRAIN_DATA="${TRAIN_DATA:-data/final/sft_train.jsonl}"
VAL_DATA="${VAL_DATA:-data/final/sft_val.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-saved/output/qwen3_4b_sft}"

for f in "${TRAIN_DATA}" "${VAL_DATA}"; do
  [[ -f "${f}" ]] || { echo "missing ${f}: run bash data/download.sh first" >&2; exit 1; }
done

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-4}"

swift sft \
  --model "${MODEL_PATH}" \
  --dataset "${TRAIN_DATA}" \
  --val_dataset "${VAL_DATA}" \
  --tuner_type lora \
  --lora_rank 128 \
  --num_train_epochs 2 \
  --learning_rate 8e-6 \
  --max_length 32768 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --gradient_checkpointing true \
  --dataloader_num_workers 8 \
  --save_steps 200 \
  --eval_steps 50 \
  --logging_steps 5 \
  --output_dir "${OUTPUT_DIR}"
