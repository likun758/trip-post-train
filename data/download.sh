#!/usr/bin/env bash
# 从 Hugging Face 或 ModelScope 下载数据集到 data/（final/、clean/；seed/ 已在仓库中）。
# 用法（在仓库根目录执行）：
#   bash data/download.sh                    # 默认从 Hugging Face 下载
#   SOURCE=modelscope bash data/download.sh  # 国内网络建议用 ModelScope
#   SOURCE=hf HF_ENDPOINT=https://hf-mirror.com bash data/download.sh  # 或使用 HF 镜像
#   INCLUDE="final/*" bash data/download.sh  # 只下载训练 / 评测所需的 final/（约 36MB）
# 依赖 hf / modelscope 命令行，均随项目依赖安装（uv sync）。
# 数据集：https://huggingface.co/datasets/timek/trip-post-train ，https://modelscope.cn/datasets/likun758/trip-post-train
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

SOURCE="${SOURCE:-hf}"
HF_REPO="${HF_REPO:-timek/trip-post-train}"
MS_REPO="${MS_REPO:-likun758/trip-post-train}"
if [[ "${HF_REPO}${MS_REPO}" == *"<"* ]]; then
  echo "dataset repo id not configured: set HF_REPO / MS_REPO" >&2
fi
INCLUDE="${INCLUDE:-final/* clean/*}"

# 关闭通配符展开，按空格拆分 INCLUDE
set -f
# shellcheck disable=SC2206
patterns=(${INCLUDE})
set +f

case "${SOURCE}" in
  hf|huggingface)
    # hf CLI 的 --include 每个 pattern 需要单独一个参数
    hf_args=()
    for p in "${patterns[@]}"; do hf_args+=(--include "${p}"); done
    hf download "${HF_REPO}" --repo-type dataset --local-dir data "${hf_args[@]}"
    ;;
  ms|modelscope)
    modelscope download --repo-type dataset "${MS_REPO}" --local-dir data --include "${patterns[@]}"
    ;;
  *)
    echo "unknown SOURCE=${SOURCE} (use hf or modelscope)" >&2
    exit 1
    ;;
esac

ls -la data/final
