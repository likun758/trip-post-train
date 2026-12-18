# 数据

数据集发布在 Hugging Face 和 ModelScope（数据集说明见 [`hub/README.md`](hub/README.md)）。
GitHub 仓库只保留处理脚本和种子问题；训练、评测用的数据文件需要先下载：

```bash
bash data/download.sh                    # 从 Hugging Face 下载 final/ 与 clean/
SOURCE=modelscope bash data/download.sh  # 国内网络建议用 ModelScope
INCLUDE="final/*" bash data/download.sh  # 只下载训练 / 评测需要的 final/
```

## 目录

| 路径 | 是否在 Git 中 | 内容 |
|---|---|---|
| `seed/` | 是 | 问题文件：种子问题 `train_seed.jsonl`、扩增后的训练问题 `train_expansion.jsonl`、测试问题 `test.jsonl` |
| `final/` | 否，下载 | 训练与评测数据：`sft_train` / `sft_val` / `rl`（只含 prompt）/ `rl_gold`（奖励参考答案）/ `test_final` |
| `clean/` | 否，下载 | 清洗的中间产物：规则过滤、格式转换、LLM 打分，以及各步统计报告 |
| `hub/README.md` | 是 | 数据集卡片（发布时同步到 Hugging Face / ModelScope） |

各文件条数、样本格式、问题来源（Alibaba-NLP/Open-Travel）与许可见数据集卡片 [`hub/README.md`](hub/README.md)。
`seed/` 下的问题文件与数据集一样以 CC BY-NC 4.0 授权（不适用仓库代码的 Apache-2.0）。

## 处理流程

| 步骤 | 脚本 | 输入 → 输出 |
|---|---|---|
| 0. 问题扩增 | `data_expansion.ipynb` | `seed/train_seed.jsonl` → `seed/train_expansion.jsonl` |
| 1. 轨迹蒸馏 | `data_distill.py` | `seed/*.jsonl` → `saved/{train_expansion,test}/<qid>.json` |
| 2. 规则过滤 | `simple_filter.py` | `saved/…` → `clean/{train,test}.jsonl` |
| 3. 格式转换 | `format_filter.py` | → `clean/*_clean_openai_toolcalls.jsonl` |
| 4. LLM-as-Judge | `quality_filter.py` | → `clean/*_clean_judged_full.jsonl`（打分）、`*_judged_filtered.jsonl`（保留） |
| 5. 切分 | `split_dataset.py` | → `final/*` |

第 0、1 步要调用教师模型和工具 API，耗时较长，需要单独执行；第 2–5 步由 `run_pipeline.sh` 串起来：

```bash
# 重新蒸馏后，从 saved/ 开始完整重跑（第 4 步会调用 Judge 模型）
bash data/run_pipeline.sh

# 用下载的 clean/ 复现 final/：没有 saved/ 时跳过第 2 步，复用已有打分和切分，不调用任何 API
REUSE_JUDGE=1 REUSE_SPLIT=data/final bash data/run_pipeline.sh
```

## 发布（维护者）

模型的发布见[顶层 README](../README.md#发布维护者)。

```bash
# 打包到 build/dataset 并校验（条数、id 无重叠、rl 与 rl_gold 一致）
python data/publish_dataset.py --hf-repo timek/trip-post-train --ms-repo likun758/trip-post-train
# 上传（需 HF_TOKEN / MODELSCOPE_API_TOKEN，或事先登录）；--private 先私有上传检查
python data/publish_dataset.py --hf-repo ... --ms-repo ... --upload --private
```
