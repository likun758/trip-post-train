---
license: cc-by-nc-4.0
language:
- zh
base_model: timek/trip-post-train-Qwen3-4B-SFT
base_model_relation: finetune
datasets:
- timek/trip-post-train
pipeline_tag: text-generation
library_name: transformers
tags:
- agent
- tool-use
- function-calling
- travel
- grpo
- reinforcement-learning
- qwen3
---

# trip-post-train Qwen3-4B GRPO

中文出行规划 Agent 的 **GRPO 强化学习模型**：从 SFT 模型 [trip-post-train-Qwen3-4B-SFT](https://huggingface.co/timek/trip-post-train-Qwen3-4B-SFT)
出发，在真实工具环境中做多轮工具调用的在线 RL（全参数）。基座为 Qwen3-4B-Instruct-2507。
训练、推理与评测代码：[likun758/trip-post-train](https://github.com/likun758/trip-post-train)；数据：[timek/trip-post-train](https://huggingface.co/datasets/timek/trip-post-train)。

*A Qwen3-4B travel-planning tool-use agent trained with multi-turn GRPO on top of an SFT cold start. Historical research release, non-commercial.*

> **历史版本，训练过程存在已知问题。** 这是项目开源整理前一次完整实验的 checkpoint-150，训练时：
> 1. rollout 进程的工具目录配置错误，**42.8% 的工具返回失败**（绝大多数为工具加载失败），模型很多时候拿不到真实工具结果；
> 2. RL prompt 中带入了参考轨迹（**prompt 泄露**），rollout 的探索空间被提前固定；
> 3. 总 reward 的上升大部分来自课程权重切换，质量奖励分项本身变化很小。
>
> 评测时工具正常，模型仍有稳定的质量提升（见下文），但这些提升不完全来自 RL 本身。代码已修复，重新训练的模型会以新的仓库或版本发布。

## 模型信息

| 项目 | 内容 |
|---|---|
| 初始模型 | [trip-post-train-Qwen3-4B-SFT](https://huggingface.co/timek/trip-post-train-Qwen3-4B-SFT)（基座 Qwen3-4B-Instruct-2507；结构、词表未改动，config 与 tokenizer 即基座官方文件） |
| 训练方式 | GRPO，全参数，bf16，DeepSpeed ZeRO-3；ms-swift + vLLM server 模式 rollout |
| 训练数据 | `rl` 200 条 prompt；奖励参考答案为 `rl_gold` |
| 训练设置 | lr 1e-6（cosine），每组 6 条 rollout，temperature 0.9 / top_p 0.9 / top_k 50，β 0.04，ε 0.2，每条最多 13 轮、单轮最多 5000 token |
| 训练长度 | 计划 200 步，运行到 167 步停止；发布 checkpoint-150 |
| 硬件 | 8 × RTX 6000（2 卡 rollout + 6 卡训练），约 2.5 小时 |

**奖励**：6 个分项加权求和——过程、工具 schema、answer 标签、阶段感知、工具效率（规则奖励），以及对比参考答案的 LLM 质量打分。
课程式权重分三个阶段（step 30、70 切换），质量打分的权重 0.60 → 0.70 → 0.75。质量打分只看最终答案，不看推理路径。

## 使用

协议与 SFT 模型相同，需要外部程序执行工具：

1. system prompt 中给出工具定义（与训练数据一致，可直接取数据集中样本的 system 消息）；
2. 每轮输出一个或多个 `<tool_call>{"name": …, "arguments": …}</tool_call>`，或最终的 `<answer>…</answer>`。
   训练数据每轮带 `<think>…</think>`，但模型实际输出中基本不出现；`arguments` 约 2/3 为 JSON 字符串（如 `"{\"city\": \"杭州\"}"`），
   其余为 JSON 对象，解析时需兼容（`harness/run_react.py` 的 `extract_call` 已处理）；
3. 工具结果以 `role: tool` 消息追加后继续生成，直到给出 `<answer>`。

**完整的工具调用循环**（真实地图 / 搜索工具，需要配置 API key）见 GitHub 仓库的 `harness/`：

```bash
hf download {{HF_REPO}} --local-dir saved/models/grpo     # 或 modelscope download --model {{MS_REPO}} --local_dir saved/models/grpo
MODEL_DIR=saved/models/grpo OUTPUT_PATH=saved/predictions/rl.jsonl bash harness/infer.sh
```

**只看第一轮输出**（不执行工具，需要 transformers ≥ 4.56）：

```python
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{{HF_REPO}}"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype="auto", device_map="auto")

sample = load_dataset("timek/trip-post-train", "test", split="test")[0]
messages = sample["conversations"][:2]          # system（含工具定义）+ user
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=1024, do_sample=True, temperature=0.2, top_p=0.95, top_k=50)
print(tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))
# 期望输出：一个或多个 <tool_call>
```

## 评测

测试集 `test_final` 80 条，完整工具调用循环（最多 13 轮；temperature 0.2，top_p 0.95，top_k 50）。
LLM-as-Judge AB 相对打分：同一问题下两个模型的轨迹交给裁判对比（过程 30% + 结果 70%，0–10 分），A/B 交换位置各打一次取平均；
各组对比独立打分，绝对分不可跨行比较。

| 对比 | 裁判 | 对照组 | GRPO | 差值 | 95% CI | 胜/平/负 |
|---|---|---|---|---|---|---|
| vs Qwen3-4B-Instruct-2507 | gpt-5.4-mini | 6.12 | 6.94 | +0.82（+13.5%） | [0.52, 1.13] | 56 / 3 / 21 |
| vs Qwen3-4B-Instruct-2507 | gemini-3-flash-preview | 7.80 | 8.34 | +0.54（+6.9%） | [0.05, 1.05] | 50 / 1 / 29 |
| vs SFT 模型 | gpt-5.4-mini | 6.31 | 6.85 | +0.54（+8.5%） | [0.20, 0.90] | 47 / 4 / 29 |
| vs Qwen3-14B | gpt-5.4-mini | 5.86 | 6.88 | +1.02（+17.3%） | [0.59, 1.45] | 53 / 4 / 23 |

| 过程指标 | Qwen3-4B-Instruct-2507 | SFT | GRPO | Qwen3-14B |
|---|---|---|---|---|
| 正常给出答案 | 98.8% | 100% | 100% | 100% |
| `<answer>` 闭合率 | 98.8% | 100% | 100% | 80.0% |
| 平均工具调用次数 | 5.7 | 9.4 | 10.8 | 4.5 |
| 工具返回失败率 | 12.8% | 10.0% | 10.7% | 5.8% |

完整指标、训练曲线与分析见 [rl/results](https://github.com/likun758/trip-post-train/blob/main/rl/results/README.md)。

## 局限

- 只在中文出行规划场景、本项目的 8 个工具和 system prompt 下训练与评测，换用其他工具定义或任务效果未知；
- 训练数据中的火车票、机票结果由 LLM 模拟，模型给出的车次、票价等不能当作事实；地图、网页信息有时效性；
- 工具调用偏多（平均 10.8 次），效率仍有优化空间；回答应经过核实后再使用；
- 测试集只有 80 条，裁判打分有噪声，请结合置信区间看结果。

## 许可

- 本模型以 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 发布，仅限非商业用途，与训练数据的许可一致。
- 基座模型 Qwen3-4B-Instruct-2507 以 Apache-2.0 发布，许可证见本仓库的 `LICENSE-Qwen3`；本模型在其基础上做了微调。
- 训练数据与奖励由第三方模型及工具服务生成（MiniMax-M2.7 轨迹、DeepSeek-V4-Pro 问题扩增、DeepSeek-V4-Flash 质量打分与奖励、Qwen3.6-Plus 网页摘要与票务模拟），问题来源于 [Alibaba-NLP/Open-Travel](https://huggingface.co/datasets/Alibaba-NLP/Open-Travel)（CC BY-NC 4.0）；
  使用本模型时还需遵守这些服务的条款。

## 引用

```bibtex
@misc{trip_post_train_2026,
  title        = {Trip Post-Train: SFT and GRPO for a Chinese Travel-Planning Tool-Use Agent},
  howpublished = {\url{https://github.com/likun758/trip-post-train}},
  year         = {2026}
}
```
