# trip-post-train

用 **SFT + GRPO** 把 Qwen3-4B-Instruct-2507 后训练成一个会调用工具的中文出行规划 Agent。

仓库包含完整流程：问题扩增 → 教师模型 ReAct 轨迹蒸馏 → 多级清洗 → SFT 冷启动 → 多轮工具调用的 GRPO → LLM-as-Judge 评测。

| 发布内容 | Hugging Face | ModelScope |
|---|---|---|
| 数据集 | [timek/trip-post-train](https://huggingface.co/datasets/timek/trip-post-train) | [likun758/trip-post-train](https://modelscope.cn/datasets/likun758/trip-post-train) |
| SFT 模型（历史版本） | [timek/trip-post-train-Qwen3-4B-SFT](https://huggingface.co/timek/trip-post-train-Qwen3-4B-SFT) | [likun758/trip-post-train-Qwen3-4B-SFT](https://modelscope.cn/models/likun758/trip-post-train-Qwen3-4B-SFT) |
| GRPO 模型（历史版本） | [timek/trip-post-train-Qwen3-4B-GRPO](https://huggingface.co/timek/trip-post-train-Qwen3-4B-GRPO) | [likun758/trip-post-train-Qwen3-4B-GRPO](https://modelscope.cn/models/likun758/trip-post-train-Qwen3-4B-GRPO) |

两个模型是下文“结果”中历史实验的权重（SFT 合并模型与 GRPO checkpoint-150），已知问题见各自的模型卡。

> 出行规划是开放式任务，没有标准答案：模型需要组合地图、搜索、网页、天气、票务等工具收集信息，再给出可执行的方案。
> 这比有固定答案的数学题更接近真实业务场景，也更依赖工具环境的稳定性和 LLM-as-Judge 的质量。

## 流程

```text
种子问题 (306) ──DeepSeek 扩增──▶ 训练问题 (1,831)
                                    │
                MiniMax-M2.7 + 8 个工具，ReAct 蒸馏
                                    ▼
  规则过滤 → 格式转换（标准 tool_call JSON）→ LLM 质量打分 → 切分
                                    ▼
  sft_train 850 / sft_val 31 ──▶ SFT（LoRA）──▶ 合并权重
  rl 200（prompt only）+ rl_gold 200 ──▶ GRPO（vLLM rollout + 多轮工具调度 + 课程式奖励）
  test_final 80 ──▶ ReAct 推理 ──▶ LLM-as-Judge AB 相对打分 + 过程指标
```

## 目录

| 路径 | 内容 |
|---|---|
| [`harness/`](harness) | ReAct 推理（`run_react.py`）、系统提示词、8 个工具实现、LLM-as-Judge（`llm_judge.py`）、过程指标统计（`eval_stats.py`） |
| [`data/`](data) | 扩增、蒸馏、清洗、切分、发布脚本；`seed/` 为问题文件，训练数据需下载（见 [data/README.md](data/README.md)） |
| [`sft/`](sft) | SFT 训练、LoRA 合并、评测脚本与历史结果（见 [sft/results/README.md](sft/results/README.md)） |
| [`rl/`](rl) | GRPO 训练与 rollout 脚本、ms-swift 插件（多轮工具调度器、课程式奖励）、评测脚本与历史结果（见 [rl/results/README.md](rl/results/README.md)） |
| [`pretrained/`](pretrained) | 基座模型下载说明 |
| [`saved/`](saved) | 运行产物：蒸馏轨迹、SFT / GRPO 训练输出、单独推理结果；仓库中只有目录结构和占位文件（见 [saved/README.md](saved/README.md)） |
| [`tests/`](tests) | 不依赖 GPU / API key 的单元测试 |

### 工具

| 工具 | 实现 | 依赖服务 |
|---|---|---|
| `search` | 网页搜索（`tool_web_search.py`） | [Firecrawl](https://www.firecrawl.dev) |
| `visit` | 网页抓取 + LLM 摘要（`tool_visit.py`） | Firecrawl（失败时回退到 requests + BeautifulSoup），摘要用 OpenAI 兼容接口 |
| `poi_search` / `around_search` / `route_planning` / `weather_search` | 高德地图 Web 服务（`harness/utils/amap.py`） | 高德开放平台 |
| `flights_search` / `train_tickets_search` | **LLM 模拟**返回（`tool_transport.py`、`tool_train_ticket.py`） | OpenAI 兼容接口 |

票务接口按次计费，RL 中每条样本要 rollout 多次，调用量太大，所以用 LLM 模拟；模拟结果只用于训练“查询 → 比较 → 作答”的行为，不是真实票务数据。
工具实现中做了重试、超时、返回截断，失败时把错误信息返回给模型，而不是中断轨迹；
推理（`harness/run_react.py`）与 RL rollout（`rl/plugins/tooluse_multi_turn_scheduler.py`）共用同一套工具执行逻辑。

- `route_planning` 的起终点是地名时，RL rollout 会先用 `poi_search` 查坐标再重新规划（`TOOL_LOOP_ROUTE_POI_RETRY=1`），
  推理默认不重试（`--route_poi_retry` 开启）——与历史实验的设置一致；
- `search` 的工具描述写的是 Google Search，这是蒸馏时 system prompt 的原文（已写入训练数据，未改动），实际由 Firecrawl 提供。

## 快速开始

### 1. 安装

需要 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync                                  # 推理、数据处理、评测
uv sync --extra train                    # + SFT / GRPO 训练（ms-swift 4.2.0、DeepSpeed）
uv sync --extra train --extra vllm       # + vLLM（GRPO rollout 必需；推理可选）。仅 Linux + CUDA
source .venv/bin/activate                # 脚本中直接调用 python / swift
```

### 2. 配置 API key

```bash
cp .env.example .env    # 按注释填写；.env 已被 .gitignore 忽略
```

| 用途 | 变量 | 何时需要 |
|---|---|---|
| OpenAI 兼容接口 | `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`SUMMARY_LLM_MODEL_ID`、`MOCK_LLM_MODEL_ID` | 推理 / RL rollout（网页摘要、票务模拟） |
| 工具 | `FIRECRAWL_API_KEY`、`AMAP_MAPS_API_KEY` | 推理 / RL rollout |
| 裁判 | `LLM_JUDGE_*`（评测）、`JUDGE_*`（RL 质量奖励）、`JUDGE_MODEL_ID`（数据打分） | 评测、RL、数据清洗 |
| 蒸馏 | `AGENT_MODEL_ID`、`AGENT_BASE_URL`、`AGENT_API_KEY` | 仅重新蒸馏数据时 |

只训练 SFT 不需要任何 key。

### 3. 下载模型与数据

```bash
modelscope download --model Qwen/Qwen3-4B-Instruct-2507 --local_dir pretrained/Qwen/Qwen3-4B-Instruct-2507   # 其他方式见 pretrained/README.md
bash data/download.sh                    # Hugging Face；国内网络用 SOURCE=modelscope bash data/download.sh
```

### 4. SFT

```bash
bash sft/train_sft.sh                                                              # 默认 4 卡（CUDA_VISIBLE_DEVICES / NPROC_PER_NODE 可覆盖）
ADAPTER_DIR=saved/output/qwen3_4b_sft/vX-xxx/checkpoint-xxx bash sft/merge_lora.sh # → saved/output/qwen3_4b_sft_merged
SFT_MODEL=saved/output/qwen3_4b_sft_merged bash sft/eval_sft.sh                    # 推理 base / SFT → 打分 → 过程指标
```

### 5. GRPO

```bash
bash rl/rollout.sh      # vLLM rollout 服务，工具在这个进程里执行；默认 GPU 0,1
bash rl/train_rl.sh     # 另开终端；默认 GPU 2–7（TRAIN_CUDA_VISIBLE_DEVICES / NPROC_PER_NODE 可覆盖）
RL_MODEL=saved/output/grpo_parser_aligned_run/vX-xxx/checkpoint-150 bash rl/eval_rl.sh
```

RL 的初始模型是第 4 步合并后的 SFT 权重。历史实验在 8 张 RTX 6000 上训练约 2.5 小时。

### 6. 单独推理

```bash
MODEL_DIR=pretrained/Qwen/Qwen3-4B-Instruct-2507 OUTPUT_PATH=saved/predictions/base.jsonl bash harness/infer.sh

# 直接使用已发布的模型（不训练）
hf download timek/trip-post-train-Qwen3-4B-GRPO --local-dir saved/models/grpo
MODEL_DIR=saved/models/grpo OUTPUT_PATH=saved/predictions/grpo.jsonl bash harness/infer.sh
```

## 方法要点

- **数据**：MiniMax-M2.7 在真实工具环境中跑 ReAct 生成轨迹，经规则过滤、格式统一、LLM 打分过滤后得到 1,081 条训练轨迹；
  各步条数、过滤规则、样本格式见[数据集卡片](data/hub/README.md)，脚本与复现命令见 [data/README.md](data/README.md)。
- **SFT**：LoRA 冷启动，让模型学会稳定的调用协议（`<think>` / `<tool_call>` / `<answer>`）和多工具组合。
- **GRPO**（ms-swift，vLLM server 模式）：
  - 多轮调度器 [`tooluse_multi_turn_scheduler.py`](rl/plugins/tooluse_multi_turn_scheduler.py) 在 rollout 中真实执行工具，处理无效调用、重复调用、强制收口；
  - 奖励 [`tooluse_reward_parser_aligned.py`](rl/plugins/tooluse_reward_parser_aligned.py) 由 6 个分项组成：过程、工具 schema、工具效率、answer 标签、阶段感知（规则奖励），以及对比参考答案的 LLM 质量打分；
  - 课程式权重：分三个阶段逐步降低结构类奖励的权重、提高质量奖励的权重（0.60 → 0.70 → 0.75）；
  - 质量打分只看最终答案，不看推理路径：同样的答案可以有不同的路径，按路径打分会让训练不稳定。
- **评测**：开放式任务的绝对分漂移大，所以采用 **AB 相对打分**：同一问题下两个模型的轨迹交给裁判对比打分（过程 30% + 结果 70%），
  A/B 交换位置各打一次取平均；用不同厂商的裁判交叉验证，并报告配对 bootstrap 95% 置信区间。

## 结果（历史实验）

> 来自开源整理前的一次完整实验，那次训练有几个已知问题（代码已修复，**尚未用修复后的流程重新训练**），
> 问题说明、完整指标和分析见 [sft/results](sft/results/README.md)、[rl/results](rl/results/README.md)。
> 下表数字摘自这两个目录的 `judge/*.summary.json`，重新评测后需同步更新。

`test_final` 80 条，裁判 gpt-5.4-mini（RL vs base 另用 gemini-3-flash-preview 交叉验证），0–10 分：

| 对比 | 对照组 | 实验组 | 相对提升 | 95% CI（差值） | 胜/平/负 |
|---|---|---|---|---|---|
| SFT vs base | 6.23 | 6.51 | +4.5% | [-0.08, 0.63] | 51 / 2 / 27 |
| RL vs base | 6.12 | 6.94 | +13.5% | [0.52, 1.13] | 56 / 3 / 21 |
| RL vs base（Gemini） | 7.80 | 8.34 | +6.9% | [0.05, 1.05] | 50 / 1 / 29 |
| RL vs SFT | 6.31 | 6.85 | +8.5% | [0.20, 0.90] | 47 / 4 / 29 |
| RL vs Qwen3-14B | 5.86 | 6.88 | +17.3% | [0.59, 1.45] | 53 / 4 / 23 |

SFT 主要改变了行为模式（多工具组合、100% 正常作答），质量提升不显著；RL 是质量提升的主要来源。
不同对比各自独立打分，绝对分不可跨行比较。

## 成本参考（历史实验）

| 环节 | 花费 |
|---|---|
| 问题扩增（DeepSeek-V4-Pro，约 300 → 1,800 条） | 约 20 元 |
| 轨迹蒸馏（MiniMax-M2.7，约 2,000 条） | 约 150 元 |
| 工具 API（Firecrawl、高德等） | 约 90 元 |
| GRPO 训练（8 × RTX 6000，约 2.5 小时） | 约 150 元 |

## 发布（维护者）

```bash
# 数据集：打包校验 → 上传（见 data/README.md）
python data/publish_dataset.py --hf-repo timek/trip-post-train --ms-repo likun758/trip-post-train --upload --private

# 模型：权重来自训练输出，config / tokenizer 取自基座（避免 transformers 版本差异），模型卡为 sft/hub、rl/hub 下的 README.md
python scripts/publish_model.py --kind grpo \
    --weights-dir saved/output/grpo_parser_aligned_run/v8-xxx/checkpoint-150 \
    --hf-repo timek/trip-post-train-Qwen3-4B-GRPO --ms-repo likun758/trip-post-train-Qwen3-4B-GRPO --upload --private
```

需要事先 `hf auth login` / `modelscope login`（或设置 `HF_TOKEN` / `MODELSCOPE_API_TOKEN`）。先私有上传，在网页上检查后再改为公开。

## 测试

```bash
uv sync --only-group test && uv run --no-sync pytest    # 解析、清洗、切分、打分汇总、工具执行、奖励函数；不需要 GPU / API key
```

## 局限

- 数据层面（票务为 LLM 模拟、内容有时效性、未脱敏、教师模型偏差、与 Open-Travel test 划分重叠）见[数据集卡片](data/hub/README.md#局限与注意事项)；
- 测试集只有 80 条，裁判打分有噪声，请结合置信区间看结果；
- 历史结果来自存在已知问题的训练流程（见上文），修复后的流程还没有在 GPU 上完整跑过。

## 许可与致谢

- **代码**：[Apache-2.0](LICENSE)。
- **数据**：[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，仅限非商业用途，不适用仓库的 Apache-2.0。
  包括发布到 Hugging Face / ModelScope 的数据集，以及仓库中的数据文件：`data/seed/` 下的问题文件，
  `sft/results/`、`rl/results/` 下的预测、打分与训练日志（含工具返回的网页原文）。种子问题与测试问题来自
  [Alibaba-NLP/Open-Travel](https://huggingface.co/datasets/Alibaba-NLP/Open-Travel)（CC BY-NC 4.0，问题文本有修改）。
- 数据中的轨迹与答案由 MiniMax-M2.7 生成；问题扩增使用 DeepSeek-V4-Pro，质量打分与 RL 质量奖励使用 DeepSeek-V4-Flash；
  网页摘要与票务模拟使用 Qwen3.6-Plus；工具返回来自高德、Firecrawl 及被抓取的网页；
  使用数据或用它训练的模型时，还需遵守这些服务的条款及原内容的版权要求。
- **模型权重**：CC BY-NC 4.0，基座 Qwen3-4B-Instruct-2507 的许可证（Apache-2.0）随权重一起发布，见各模型卡。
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
