---
license: cc-by-nc-4.0
language:
- zh
task_categories:
- text-generation
tags:
- agent
- tool-use
- function-calling
- travel
- sft
- grpo
- reinforcement-learning
- distillation
size_categories:
- 1K<n<10K
pretty_name: Trip Post-Train
configs:
- config_name: sft
  default: true
  data_files:
  - split: train
    path: final/sft_train.jsonl
  - split: validation
    path: final/sft_val.jsonl
- config_name: rl
  data_files:
  - split: train
    path: final/rl.jsonl
- config_name: rl_gold
  data_files:
  - split: train
    path: final/rl_gold.jsonl
- config_name: test
  data_files:
  - split: test
    path: final/test_final.jsonl
- config_name: questions_seed
  data_files:
  - split: train
    path: seed/train_seed.jsonl
- config_name: questions_expansion
  data_files:
  - split: train
    path: seed/train_expansion.jsonl
- config_name: questions_test
  data_files:
  - split: test
    path: seed/test.jsonl
---

# Trip Post-Train：中文出行规划 Agent 的多轮工具调用轨迹

中文出行规划场景下的多轮工具调用（ReAct）轨迹数据，用于对 Qwen3-4B-Instruct-2507 做 SFT 冷启动与 GRPO 强化学习。
代码、训练脚本与评测见 GitHub：[likun758/trip-post-train](https://github.com/likun758/trip-post-train)。
用本数据训练的模型（历史版本）：[trip-post-train-Qwen3-4B-SFT](https://huggingface.co/timek/trip-post-train-Qwen3-4B-SFT)、[trip-post-train-Qwen3-4B-GRPO](https://huggingface.co/timek/trip-post-train-Qwen3-4B-GRPO)。

*Multi-turn tool-use trajectories for a Chinese travel-planning agent, distilled from MiniMax-M2.7 with 8 real/mocked tools,
filtered by rules and LLM-as-Judge, and split for SFT, GRPO and evaluation. Code: [likun758/trip-post-train](https://github.com/likun758/trip-post-train).*

## 数据概览

| 配置 | 文件 | 条数 | 用途 |
|---|---|---|---|
| `sft` | `final/sft_train.jsonl` / `final/sft_val.jsonl` | 850 / 31 | SFT 训练 / 验证（完整轨迹） |
| `rl` | `final/rl.jsonl` | 200 | GRPO 训练 prompt（只含 system + user） |
| `rl_gold` | `final/rl_gold.jsonl` | 200 | 与 `rl` 同 id 的完整轨迹，作为 LLM-as-Judge 奖励的参考答案 |
| `test` | `final/test_final.jsonl` | 80 | 最终评测集（完整轨迹，可作参考答案） |
| `questions_seed` | `seed/train_seed.jsonl` | 306 | 种子问题（来自 [Alibaba-NLP/Open-Travel](https://huggingface.co/datasets/Alibaba-NLP/Open-Travel)） |
| `questions_expansion` | `seed/train_expansion.jsonl` | 1,831 | LLM 扩增后的训练问题（含全部种子问题） |
| `questions_test` | `seed/test.jsonl` | 100 | 测试问题（来自 [Alibaba-NLP/Open-Travel](https://huggingface.co/datasets/Alibaba-NLP/Open-Travel)，与训练问题无重叠） |

问题文件每行为 `{"id": ..., "question": ...}`，`id` 与 `final/`、`clean/` 中同一问题的 `id` 一致。

`clean/` 目录为数据清洗的中间产物（不在 viewer 中展示），用于复现 `data/run_pipeline.sh`：

| 文件 | 条数 | 说明 |
|---|---|---|
| `clean/{train,test}.jsonl` | 1,698 / 86 | 规则过滤后的原始蒸馏轨迹（工具返回以 user 消息中的 `<tool_response>` 表示） |
| `clean/*_clean_openai_toolcalls.jsonl` | 1,143 / 85 | 统一为训练格式后的轨迹 |
| `clean/*_clean_judged_full.jsonl` | 1,143 / 85 | LLM-as-Judge 逐条打分（5 个维度 + 总分 + verdict） |
| `clean/*_clean_judged_filtered.jsonl` | 1,081 / 63 | 按打分过滤后保留的轨迹 |
| `clean/*.json`, `final/split_report.json` | — | 各步骤的统计报告 |

轨迹统计（`sft_train`）：平均 4.3 个 assistant 轮次（最多 13），平均 5.9 次工具调用，平均约 1.85 万字符。
工具调用占比：`poi_search` 37.6%、`search` 22.7%、`route_planning` 18.8%、`around_search` 7.3%、
`train_tickets_search` 5.5%、`flights_search` 3.5%、`visit` 3.0%、`weather_search` 1.7%。

## 数据格式

`final/` 下每行一条样本：

```json
{
  "id": "样本唯一标识",
  "conversations": [
    {"role": "system", "content": "你是旅行规划助手……（含工具定义）"},
    {"role": "user", "content": "香港是目的地，明天从南昌动身，高铁和飞机哪个先到？"},
    {"role": "assistant", "content": "<think>\n……\n</think>\n\n<tool_call>\n{\"name\": \"train_tickets_search\", \"arguments\": {\"date\": \"…\", \"from_city\": \"南昌\", \"to_city\": \"香港\"}}\n</tool_call>\n<tool_call>\n{…}\n</tool_call>"},
    {"role": "tool", "content": "工具原始返回"},
    {"role": "tool", "content": "工具原始返回"},
    {"role": "assistant", "content": "<think>\n……\n</think>\n\n<answer>\n最终回答（Markdown）\n</answer>"}
  ]
}
```

- assistant 每轮二选一：一个或多个 `<tool_call>`（内部为合法 JSON：`{"name": str, "arguments": object}`），或最终的 `<answer>`；
- 工具返回为 `role: tool`、内容不带标签。Qwen3 的 chat template / ms-swift 的 hermes agent template 会把连续的 tool 消息合并到一个 user 轮中，并包裹 `<tool_response>`，与推理和 RL rollout 时的格式一致；
- 与 [ms-swift](https://github.com/modelscope/ms-swift) 的 `conversations` 格式兼容，可直接用于 `swift sft` / `swift rlhf`。

## 构建流程

1. **问题**：从 [Alibaba-NLP/Open-Travel](https://huggingface.co/datasets/Alibaba-NLP/Open-Travel) 选取 306 条种子问题和 100 条测试问题，种子问题经 DeepSeek-V4-Pro 扩增为训练问题。
2. **蒸馏**：以 MiniMax-M2.7 为教师模型，在 ReAct 循环中调用 8 个工具生成轨迹（最多 13 轮）：

   | 工具 | 来源 |
   |---|---|
   | `search`（网页搜索）、`visit`（网页抓取 + LLM 摘要） | Firecrawl（真实），摘要由 Qwen3.6-Plus 生成 |
   | `poi_search`、`around_search`、`route_planning`、`weather_search` | 高德开放平台 Web 服务（真实） |
   | `train_tickets_search`、`flights_search` | **由 LLM（Qwen3.6-Plus）模拟生成**，车次、航班、票价不是真实数据 |

3. **规则过滤**（`data/simple_filter.py`）：去掉超过 13 轮、未调用工具、触发调用上限、回答“没有找到”、英文、过短的轨迹（1,831 → 1,698）。
4. **格式统一**（`data/format_filter.py`）：tool_call 转为标准 JSON、工具返回统一为 `role: tool`，并做严格校验（1,698 → 1,143）。
5. **LLM-as-Judge 过滤**（`data/quality_filter.py`，DeepSeek-V4-Flash）：从任务相关性、完整性、事实安全、工具使用合理性、格式质量 5 个维度打分（训练集均分 8.26），保留 1,081 条。
6. **切分**（`data/split_dataset.py`）：SFT 训练 850 / 验证 31 / RL 200，测试集 80；各集合 id 无重叠。

## 使用

```python
from datasets import load_dataset

sft = load_dataset("{{HF_REPO}}", "sft")            # train / validation
rl = load_dataset("{{HF_REPO}}", "rl", split="train")
test = load_dataset("{{HF_REPO}}", "test", split="test")
```

```python
from modelscope.msdatasets import MsDataset

sft_train = MsDataset.load("{{MS_REPO}}", subset_name="sft", split="train")
```

配合训练代码使用时，在仓库根目录运行 `bash data/download.sh`，文件会按上面的目录结构下载到 `data/` 下。

## 局限与注意事项

- **与 Open-Travel 的重叠**：训练问题中有 146 条来自 Open-Travel 的 test 划分，测试问题全部来自 Open-Travel 的 test 划分；用本数据训练的模型不宜再以 Open-Travel test 作为评测集；
- **模拟数据**：火车票、机票工具的返回由 LLM 生成，只用于训练“查询 → 比较 → 作答”的行为，不能作为事实；
- **时效性**：POI、路线、天气、网页内容为 2026 年 4–5 月采集时的结果（system prompt 中的“当前日期”为 2026-04 前后），可能已过期；
- **未脱敏**：工具返回中包含抓取网页与地图 POI 的原文，可能出现商家或网页上公开的电话、邮箱等信息；
- **教师模型偏差**：轨迹与答案来自 MiniMax-M2.7，质量过滤依赖 LLM 打分，仍可能存在事实错误；
- **可复现性**：原始切分为无固定种子的随机打乱，现通过 `split_dataset.py --reuse-split` 保持 id 不变；
  `test_final` 由 85 条中选出 80 条，选择依据未保留；`train_expansion` 只包含成功保存了蒸馏轨迹的问题。

## 许可

问题来源于 [Alibaba-NLP/Open-Travel](https://huggingface.co/datasets/Alibaba-NLP/Open-Travel)（CC BY-NC 4.0），本数据集对问题文本有修改。
数据以 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 发布，仅限非商业用途。
数据中包含第三方服务（MiniMax-M2.7、DeepSeek-V4-Pro / V4-Flash、Qwen3.6-Plus、高德、Firecrawl 及被抓取网页）产生的内容，使用时还需遵守相应服务条款及原内容的版权要求。
代码部分见 GitHub 仓库（Apache-2.0）。

## 引用

```bibtex
@misc{trip_post_train_2026,
  title        = {Trip Post-Train: SFT and GRPO for a Chinese Travel-Planning Tool-Use Agent},
  howpublished = {\url{https://github.com/likun758/trip-post-train}},
  year         = {2026}
}
```

问题来源 Open-Travel 的论文：

```bibtex
@misc{zhang2026arenarlscalingrlopenended,
  title         = {ArenaRL: Scaling RL for Open-Ended Agents via Tournament-based Relative Ranking},
  author        = {Qiang Zhang and Boli Chen and Fanrui Zhang and Ruixue Ding and Shihang Wang and Qiuchen Wang and Yinfeng Huang and Haonan Zhang and Rongxiang Zhu and Pengyong Wang and Ailin Ren and Xin Li and Pengjun Xie and Jiawei Liu and Ning Guo and Jingren Zhou and Zheng-Jun Zha},
  year          = {2026},
  eprint        = {2601.06487},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2601.06487}
}
```
