#!/usr/bin/env bash
# 合并 SFT 的 LoRA 权重，得到 RL 的初始模型。
# 用法：ADAPTER_DIR=saved/output/qwen3_4b_sft/vX-xxx/checkpoint-420 bash sft/merge_lora.sh
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

BASE_MODEL="${BASE_MODEL:-pretrained/Qwen/Qwen3-4B-Instruct-2507}"
ADAPTER_DIR="${ADAPTER_DIR:?set ADAPTER_DIR to the SFT LoRA checkpoint}"
OUTPUT_DIR="${OUTPUT_DIR:-saved/output/qwen3_4b_sft_merged}"
for p in "${ADAPTER_DIR}"; do
  [[ "${p}" != *vX-xxx* ]] || { echo "${p}: replace vX-xxx with your actual run dir (saved/output/.../vX-xxx is a placeholder, see saved/README.md)" >&2; exit 1; }
done

swift export \
  --model "${BASE_MODEL}" \
  --adapters "${ADAPTER_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --merge_lora true \
  --safe_serialization true
