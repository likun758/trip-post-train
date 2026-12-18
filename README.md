<h1 align="center">trip-post-train</h1>

<p align="center">
  <a href="https://github.com/likun758/trip-post-train/actions/workflows/ci.yml"><img src="https://github.com/likun758/trip-post-train/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-Apache--2.0-blue" alt="Code: Apache-2.0"></a>
  <a href="https://creativecommons.org/licenses/by-nc/4.0/"><img src="https://img.shields.io/badge/data%20%26%20models-CC%20BY--NC%204.0-lightgrey" alt="Data &amp; Models: CC BY-NC 4.0"></a>
  <a href="https://huggingface.co/datasets/timek/trip-post-train"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20dataset-trip--post--train-yellow" alt="Dataset"></a>
</p>

用 **SFT + 多轮工具调用 GRPO**，把 Qwen3-4B-Instruct-2507 后训练成会调用地图、搜索、天气、票务等工具的中文出行规划 Agent。
仓库覆盖从工具环境、数据构建、训练到评测的完整流程，数据、模型权重和实验结果全部公开。

出行规划没有标准答案：模型要组合多个工具收集信息，再给出可执行的方案。
这比有固定答案的数学题更接近真实业务，也更考验工具环境的稳定性和 LLM-as-Judge 的质量。

## 亮点

- **真实工具环境**：蒸馏、评测和 RL rollout 都在真实工具上运行（高德地图、Firecrawl 网页搜索与抓取等 8 个工具），共用同一套工具执行逻辑。
- **多轮工具调用的 GRPO**：基于 ms-swift 的两个插件——在 rollout 中执行工具的多轮调度器，以及 6 个分项、分阶段调整权重的课程式奖励。
- **可信的评测**：AB 相对打分 + 位置交换 + 跨厂商裁判交叉验证 + 配对 bootstrap 95% 置信区间。
- **小模型、低成本**：4B 的 GRPO 模型在相对打分中胜过 Qwen3-14B（+17.3%），全流程花费约 410 元。

## 发布

| 内容 | Hugging Face | ModelScope |
|---|---|---|
| 数据集 | [timek/trip-post-train](https://huggingface.co/datasets/timek/trip-post-train) | [likun758/trip-post-train](https://modelscope.cn/datasets/likun758/trip-post-train) |
| SFT 模型 | [timek/trip-post-train-Qwen3-4B-SFT](https://huggingface.co/timek/trip-post-train-Qwen3-4B-SFT) | [likun758/trip-post-train-Qwen3-4B-SFT](https://modelscope.cn/models/likun758/trip-post-train-Qwen3-4B-SFT) |
| GRPO 模型 | [timek/trip-post-train-Qwen3-4B-GRPO](https://huggingface.co/timek/trip-post-train-Qwen3-4B-GRPO) | [likun758/trip-post-train-Qwen3-4B-GRPO](https://modelscope.cn/models/likun758/trip-post-train-Qwen3-4B-GRPO) |

两个模型分别是 SFT 合并模型与 GRPO checkpoint-150，即[第 4 步](#4-sft-评测)、[第 6 步](#6-grpo-评测)中评测的权重。

## 开发流程

![开发流程：Harness 环境 → 数据准备 → SFT 冷启动 → SFT 评测 → GRPO 训练 → GRPO 评测](docs/assets/pipeline.svg)

| 阶段 | 做什么 | 入口 |
|---|---|---|
| [1. Harness 环境准备](#1-harness-环境准备) | 安装依赖、配置工具 key，跑通 ReAct 推理 | `harness/infer.sh` |
| [2. 数据准备](#2-数据准备) | 下载数据集，或从种子问题重新扩增、蒸馏、过滤、切分 | `data/download.sh`、`data/run_pipeline.sh` |
| [3. SFT 冷启动训练](#3-sft-冷启动训练) | LoRA 训练并合并权重 | `sft/train_sft.sh`、`sft/merge_lora.sh` |
| [4. SFT 评测](#4-sft-评测) | SFT vs base 的 AB 相对打分与过程指标 | `sft/eval_sft.sh` |
| [5. GRPO 训练](#5-grpo-训练) | 以 SFT 模型为起点，多轮工具调用的在线 RL | `rl/rollout.sh` + `rl/train_rl.sh` |
| [6. GRPO 评测](#6-grpo-评测) | GRPO vs base / SFT / Qwen3-14B，双裁判交叉验证 | `rl/eval_rl.sh` |

只想试用模型：完成第 1 步后直接看[试用已发布的模型](#试用已发布的模型)。

## 项目架构

![项目架构：data / sft / rl 入口脚本复用 harness 共享核心，工具连接外部服务](docs/assets/architecture.svg)

| 路径 | 内容 |
|---|---|
| [`harness/`](harness) | 共享核心：ReAct 推理（`run_react.py`）、提示词（`prompt.py`）、8 个工具（`tools/`）、LLM-as-Judge（`llm_judge.py`）、过程指标（`eval_stats.py`） |
| [`data/`](data) | 扩增、蒸馏、清洗、切分、发布脚本；`seed/` 为问题文件，数据集卡片在 `hub/`（见 [data/README.md](data/README.md)） |
| [`sft/`](sft) | SFT 训练、LoRA 合并、评测脚本与结果（[sft/results](sft/results/README.md)）；模型卡在 `hub/` |
| [`rl/`](rl) | GRPO 训练与 rollout 脚本、ms-swift 插件、评测脚本与结果（[rl/results](rl/results/README.md)）；模型卡在 `hub/` |
| [`scripts/`](scripts) | 模型发布（`publish_model.py`）、上传 Hugging Face / ModelScope 的公共函数、示意图生成（`gen_diagrams.py`） |
| [`pretrained/`](pretrained) | 基座模型下载说明 |
| [`saved/`](saved) | 运行产物：蒸馏轨迹、训练输出、推理结果；仓库中只有目录结构和占位文件（见 [saved/README.md](saved/README.md)） |
| [`tests/`](tests) | 不依赖 GPU / API key 的单元测试 |

## 1. Harness 环境准备

Harness 是整个项目的基础：数据蒸馏、SFT / GRPO 评测推理、GRPO rollout 都调用同一套工具和 ReAct 解析逻辑，
因此先把它跑通。

### 安装

需要 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync                                  # 推理、数据处理、评测
uv sync --extra train                    # + SFT / GRPO 训练（ms-swift 4.2.0、DeepSpeed）
uv sync --extra train --extra vllm       # + vLLM（GRPO rollout 必需；推理可选）。仅 Linux + CUDA
source .venv/bin/activate                # 脚本中直接调用 python / swift
```

### 配置 API key

```bash
cp .env.example .env    # 按注释填写；.env 已被 .gitignore 忽略
```

| 用途 | 变量 | 何时需要 |
|---|---|---|
| OpenAI 兼容接口 | `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`SUMMARY_LLM_MODEL_ID`、`MOCK_LLM_MODEL_ID` | 推理 / RL rollout（网页摘要、票务模拟）；问题扩增（模型名在 notebook 中，默认 `deepseek-v4-pro`） |
| 工具 | `FIRECRAWL_API_KEY`、`AMAP_MAPS_API_KEY` | 推理 / RL rollout |
| 裁判 | `LLM_JUDGE_*`（评测）、`JUDGE_*`（RL 质量奖励）、`JUDGE_MODEL_ID`（数据打分） | 评测、RL、数据清洗 |
| 蒸馏 | `AGENT_MODEL_ID`、`AGENT_BASE_URL`、`AGENT_API_KEY` | 仅重新蒸馏数据时 |

只训练 SFT 不需要任何 key。

### 工具

| 工具 | 功能 | 依赖服务 |
|---|---|---|
| `search` | 网页搜索 | [Firecrawl](https://www.firecrawl.dev) |
| `visit` | 网页抓取 + LLM 摘要 | Firecrawl（失败时回退到 requests + BeautifulSoup），摘要用 OpenAI 兼容接口 |
| `poi_search` / `around_search` / `route_planning` / `weather_search` | 地点、周边、路线、天气 | [高德开放平台](https://lbs.amap.com) Web 服务 |
| `flights_search` / `train_tickets_search` | 机票、火车票 | **LLM 模拟**返回，OpenAI 兼容接口 |

- **票务为什么用模拟**：票务接口按次计费，RL 中每条样本要 rollout 多次，调用量太大。模拟结果只用于训练“查询 → 比较 → 作答”的行为，不是真实票务数据。
- **容错**：工具做了重试、超时和返回截断；失败时把错误信息返回给模型，而不是中断轨迹。
- **路线重试**：`route_planning` 的起终点是地名时，RL rollout 会先用 `poi_search` 查坐标再重新规划（`TOOL_LOOP_ROUTE_POI_RETRY=1`）；
  推理默认不重试（加 `--route_poi_retry` 开启）。发布的结果即按这一设置得到。
- `search` 的工具描述写的是 Google Search，这是蒸馏时 system prompt 的原文（已写入训练数据），实际由 Firecrawl 提供。

### 跑通推理

`harness/infer.sh` 在测试集上跑完整的 ReAct 循环：模型输出 `<tool_call>` → 执行工具 → 结果以 `role: tool` 追加 → 直到给出 `<answer>`（最多 13 轮）。
测试集需要先完成[第 2 步](#2-数据准备)的下载。

```bash
modelscope download --model Qwen/Qwen3-4B-Instruct-2507 --local_dir pretrained/Qwen/Qwen3-4B-Instruct-2507   # 其他方式见 pretrained/README.md
MODEL_DIR=pretrained/Qwen/Qwen3-4B-Instruct-2507 OUTPUT_PATH=saved/predictions/base.jsonl NUM_SAMPLES=3 bash harness/infer.sh
```

#### 试用已发布的模型

```bash
hf download timek/trip-post-train-Qwen3-4B-GRPO --local-dir saved/models/grpo   # 国内网络可改用 modelscope download
MODEL_DIR=saved/models/grpo OUTPUT_PATH=saved/predictions/grpo.jsonl bash harness/infer.sh
```

不经过 harness、直接用 transformers 调用的方式见模型卡。

## 2. 数据准备

```bash
bash data/download.sh                    # 从 Hugging Face 下载；国内网络用 SOURCE=modelscope bash data/download.sh
```

数据由以下流程得到。扩增（`data/data_expansion.ipynb`）和蒸馏（`data/data_distill.py`）需要单独运行，之后的过滤与切分由 `bash data/run_pipeline.sh` 串起来；各步需要的 API key 见上表：

1. **扩增**：306 个种子问题（来自 Open-Travel）经 DeepSeek-V4-Pro 扩增到 1,831 个；
2. **蒸馏**：MiniMax-M2.7 在第 1 步的真实工具环境中跑 ReAct，生成完整轨迹；
3. **过滤**：规则过滤（轮数、工具调用、语言、长度）→ 格式统一（标准 tool_call JSON、`role: tool`）→ DeepSeek-V4-Flash 五维质量打分，保留 1,081 条；
4. **切分**：SFT 训练 850 / 验证 31，RL 200（只含问题，参考答案在 `rl_gold`），测试 80；各集合 id 互不重叠。

各步条数、过滤规则、样本格式见[数据集卡片](data/hub/README.md)，脚本见 [data/README.md](data/README.md)。

## 3. SFT 冷启动训练

```bash
bash sft/train_sft.sh                                                              # 默认 4 卡（CUDA_VISIBLE_DEVICES / NPROC_PER_NODE 可覆盖）
ADAPTER_DIR=saved/output/qwen3_4b_sft/vX-xxx/checkpoint-xxx bash sft/merge_lora.sh # → saved/output/qwen3_4b_sft_merged
```

LoRA（r128，α32，all-linear）在 850 条蒸馏轨迹上训练 2 个 epoch（420 步，lr 8e-6），之后合并为完整权重。
目标是让模型学会调用协议（`<tool_call>` / `<answer>`）和多工具组合，为 GRPO 提供一个能稳定完成多轮交互的起点。
训练曲线：train loss 1.38 → 0.54，eval loss 最低 0.614。

## 4. SFT 评测

```bash
SFT_MODEL=saved/output/qwen3_4b_sft_merged bash sft/eval_sft.sh    # 推理 base / SFT → 打分 → 过程指标
```

**评测方法**（第 6 步相同）：开放式任务的绝对分漂移大，所以采用 **AB 相对打分**——
同一问题下两个模型的完整轨迹交给裁判对比打分（过程 30% + 结果 70%，0–10 分），A/B 交换位置各打一次取平均，
并报告配对 bootstrap 95% 置信区间；同时统计闭环率、`<answer>` 闭合率、轮数、工具调用与失败分布等过程指标。

评测结果默认写入 `sft/results/`、`rl/results/`，会覆盖仓库中发布的结果；如需保留，用 `RESULTS_DIR`（GRPO 评测另需 `SFT_RESULTS_DIR`）指定其他目录。

`test_final` 80 条，裁判 gpt-5.4-mini：

| 对比 | base | SFT | 相对提升 | 95% CI（差值） | 胜 / 平 / 负 |
|---|---:|---:|---:|---|---|
| SFT vs base | 6.23 | 6.51 | +4.5% | [-0.08, 0.63] | 51 / 2 / 27 |

SFT 主要改变了行为模式：100% 正常作答，工具使用从几乎只查 POI 变成多工具组合（平均调用 5.7 → 9.4 次）；
质量提升不显著（置信区间跨过 0）。完整指标与分析见 [sft/results](sft/results/README.md)。

## 5. GRPO 训练

```bash
bash rl/rollout.sh      # vLLM rollout 服务，工具在这个进程里执行；默认 GPU 0,1
bash rl/train_rl.sh     # 另开终端；默认 GPU 2–7（TRAIN_CUDA_VISIBLE_DEVICES / NPROC_PER_NODE 可覆盖）
```

初始模型和参考模型都是第 3 步合并后的 SFT 权重；在 8 张 RTX 6000 上训练约 2.5 小时。

![GRPO 训练循环：rollout 服务多轮生成并执行工具，奖励课程式加权，训练进程更新策略并同步回 vLLM](docs/assets/grpo.svg)

- **Rollout**：ms-swift 的 vLLM server 模式。多轮调度器 [`tooluse_multi_turn_scheduler.py`](rl/plugins/tooluse_multi_turn_scheduler.py)
  在 rollout 中真实执行工具，处理先调工具再作答、重复调用、强制收口（第 12 轮起，最多 13 轮）。每个问题生成 6 条完整轨迹。
- **奖励**：[`tooluse_reward_parser_aligned.py`](rl/plugins/tooluse_reward_parser_aligned.py) 由 6 个分项组成——
  过程、工具 schema、工具效率、answer 标签、阶段感知 5 个规则奖励，加上对比参考答案的 LLM 质量打分。
- **课程式权重**：分三个阶段逐步降低结构类奖励、提高质量奖励的权重（0.60 → 0.70 → 0.75，在第 30、70 步切换）。
- **质量打分只看最终答案**：同样的答案可以有不同的工具路径，按路径打分会让训练不稳定。
- **训练设置**：全参数，lr 1e-6，β 0.04，ε 0.2，DeepSpeed ZeRO-3；计划 200 步，发布 checkpoint-150。

## 6. GRPO 评测

```bash
RL_MODEL=saved/output/grpo_parser_aligned_run/vX-xxx/checkpoint-150 WITH_14B=1 bash rl/eval_rl.sh
JUDGES="gpt=gpt-5.4-mini gemini=gemini-3-flash-preview" STAGES="judge stats" bash rl/eval_rl.sh   # 双裁判重新打分
```

方法同[第 4 步](#4-sft-评测)；base / SFT 的预测复用第 4 步的结果。`test_final` 80 条：

| 对比 | 裁判 | 对照组 | GRPO | 相对提升 | 95% CI（差值） | 胜 / 平 / 负 |
|---|---|---:|---:|---:|---|---|
| GRPO vs base | gpt-5.4-mini | 6.12 | 6.94 | **+13.5%** | [0.52, 1.13] | 56 / 3 / 21 |
| GRPO vs base | gemini-3-flash-preview | 7.80 | 8.34 | +6.9% | [0.05, 1.05] | 50 / 1 / 29 |
| GRPO vs SFT | gpt-5.4-mini | 6.31 | 6.85 | +8.5% | [0.20, 0.90] | 47 / 4 / 29 |
| GRPO vs Qwen3-14B | gpt-5.4-mini | 5.86 | 6.88 | **+17.3%** | [0.59, 1.45] | 53 / 4 / 23 |

- 四组对比的置信区间都在 0 以上，两个裁判对 GRPO vs base 的结论一致；GRPO 是质量提升的主要来源。
- 不同对比各自独立打分，绝对分不可跨行比较。
- 解读时请结合训练记录：rollout 中 42.8% 的工具返回失败、prompt 带有参考轨迹、总 reward 的上升大部分来自课程权重切换，
  因此提升不完全来自 RL 对工具结果的利用。训练曲线、rollout 检查与分析见 [rl/results](rl/results/README.md)。

表中数字摘自 `sft/results`、`rl/results` 下的 `judge/*.summary.json`。

## 成本

| 环节 | 花费 |
|---|---:|
| 问题扩增（DeepSeek-V4-Pro，约 300 → 1,800 条） | 约 20 元 |
| 轨迹蒸馏（MiniMax-M2.7，约 2,000 条） | 约 150 元 |
| 工具 API（Firecrawl、高德等） | 约 90 元 |
| GRPO 训练（8 × RTX 6000，约 2.5 小时） | 约 150 元 |

## 局限

- 数据层面（票务为 LLM 模拟、内容有时效性、未脱敏、教师模型偏差、与 Open-Travel test 划分重叠）见[数据集卡片](data/hub/README.md#局限与注意事项)；
- 测试集只有 80 条，裁判打分有噪声，请结合置信区间看结果；
- GRPO 训练记录中工具返回失败率高、prompt 带有参考轨迹（见[第 6 步](#6-grpo-评测)），用发布的代码和数据训练，结果可能与发布的模型不同；
- 只在中文出行规划场景、本项目的 8 个工具和 system prompt 下训练与评测，换用其他工具定义或任务效果未知。

## 开发

### 测试

```bash
uv sync --only-group test && uv run --no-sync pytest    # 解析、清洗、切分、打分汇总、工具执行、奖励函数；不需要 GPU / API key
```

### 发布（维护者）

```bash
# 数据集：打包校验 → 上传（见 data/README.md）
python data/publish_dataset.py --hf-repo timek/trip-post-train --ms-repo likun758/trip-post-train --upload --private

# 模型：权重来自训练输出，config / tokenizer 取自基座（避免 transformers 版本差异），模型卡为 sft/hub、rl/hub 下的 README.md
python scripts/publish_model.py --kind grpo \
    --weights-dir saved/output/grpo_parser_aligned_run/v8-xxx/checkpoint-150 \
    --hf-repo timek/trip-post-train-Qwen3-4B-GRPO --ms-repo likun758/trip-post-train-Qwen3-4B-GRPO --upload --private
```

需要事先 `hf auth login` / `modelscope login`（或设置 `HF_TOKEN` / `MODELSCOPE_API_TOKEN`）。先私有上传，在网页上检查后再改为公开。

示意图由 `python scripts/gen_diagrams.py` 生成到 `docs/assets/`。

## 许可与致谢

- **代码**：[Apache-2.0](LICENSE)。
- **数据**：[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，仅限非商业用途，不适用仓库的 Apache-2.0。
  包括发布到 Hugging Face / ModelScope 的数据集，以及仓库中的数据文件：`data/seed/` 下的问题文件，
  `sft/results/`、`rl/results/` 下的预测、打分与训练日志（含工具返回的网页原文）。种子问题与测试问题来自
  [Alibaba-NLP/Open-Travel](https://huggingface.co/datasets/Alibaba-NLP/Open-Travel)（CC BY-NC 4.0，问题文本有修改）。
- **模型权重**：CC BY-NC 4.0，基座 Qwen3-4B-Instruct-2507 的许可证（Apache-2.0）随权重一起发布，见各模型卡。
- 数据中的轨迹与答案由 MiniMax-M2.7 生成；问题扩增使用 DeepSeek-V4-Pro，质量打分与 RL 质量奖励使用 DeepSeek-V4-Flash；
  网页摘要与票务模拟使用 Qwen3.6-Plus；工具返回来自高德、Firecrawl 及被抓取的网页；
  使用数据或用它训练的模型时，还需遵守这些服务的条款及原内容的版权要求。
- 训练框架：[ms-swift](https://github.com/modelscope/ms-swift)；基座模型：[Qwen3](https://github.com/QwenLM/Qwen3)。

## 引用

```bibtex
@misc{trip_post_train_2026,
  title        = {Trip Post-Train: SFT and GRPO for a Chinese Travel-Planning Tool-Use Agent},
  howpublished = {\url{https://github.com/likun758/trip-post-train}},
  year         = {2026}
}
```

问题来源 Open-Travel 的引用见[数据集卡片](data/hub/README.md#引用)。
