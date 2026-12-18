---
license: cc-by-nc-4.0
language:
- zh
base_model: Qwen/Qwen3-4B-Instruct-2507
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
- sft
- qwen3
---

# trip-post-train Qwen3-4B SFT

中文出行规划 Agent 的 **SFT 冷启动模型**：在 Qwen3-4B-Instruct-2507 上用教师模型（MiniMax-M2.7）蒸馏的多轮工具调用轨迹做 LoRA 微调后合并的权重。
它是 GRPO 模型 [trip-post-train-Qwen3-4B-GRPO](https://huggingface.co/timek/trip-post-train-Qwen3-4B-GRPO) 的初始模型。
训练、推理与评测代码：[likun758/trip-post-train](https://github.com/likun758/trip-post-train)；数据：[timek/trip-post-train](https://huggingface.co/datasets/timek/trip-post-train)。

*A Qwen3-4B-Instruct-2507 model fine-tuned (LoRA, merged) on multi-turn tool-use trajectories for Chinese travel planning. Historical research release, non-commercial.*

> **历史版本。** 这是项目开源整理前一次完整实验的产物。那次 SFT 的训练数据中 tool_call 为 Python 字面量格式
> （现在发布的数据集已改为标准 JSON）；评测中模型实际输出的 tool_call 均为合法 JSON。用修复后的数据重新训练的模型会以新的仓库或版本发布。

## 模型信息

| 项目 | 内容 |
|---|---|
| 基座模型 | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)（结构、词表未改动；config 与 tokenizer 文件即基座的官方文件） |
| 训练方式 | LoRA（rank 128，alpha 32，dropout 0.05，all-linear）→ 合并为完整权重，bf16 |
| 训练数据 | `sft_train` 850 条 / `sft_val` 31 条完整工具调用轨迹 |
| 训练设置 | ms-swift，lr 8e-6（cosine），2 epoch（420 步），max_length 32768，4 卡，checkpoint-420 |
| 训练结果 | train loss 1.38 → 0.54；eval loss 0.614，eval token_acc 0.833 |

## 使用

模型按下面的协议工作，需要外部程序执行工具：

1. system prompt 中给出工具定义（与训练数据一致，可直接取数据集中样本的 system 消息）；
2. 每轮输出一个或多个 `<tool_call>{"name": …, "arguments": {…}}</tool_call>`，或最终的 `<answer>…</answer>`。
   训练数据每轮带 `<think>…</think>`，但模型实际输出中基本不出现；`arguments` 大多是 JSON 对象，约 10% 为 JSON 字符串，解析时需兼容；
3. 工具结果以 `role: tool` 消息追加后继续生成，直到给出 `<answer>`。

**完整的工具调用循环**（真实地图 / 搜索工具，需要配置 API key）见 GitHub 仓库的 `harness/`：

```bash
hf download {{HF_REPO}} --local-dir saved/models/sft     # 或 modelscope download --model {{MS_REPO}} --local_dir saved/models/sft
MODEL_DIR=saved/models/sft OUTPUT_PATH=saved/predictions/sft.jsonl bash harness/infer.sh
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
LLM-as-Judge AB 相对打分：同一问题下两个模型的轨迹交给裁判对比（过程 30% + 结果 70%，0–10 分），A/B 交换位置各打一次取平均。

| 对比 | 裁判 | base | SFT | 差值 | 95% CI | 胜/平/负 |
|---|---|---|---|---|---|---|
| SFT vs Qwen3-4B-Instruct-2507 | gpt-5.4-mini | 6.23 | 6.51 | +0.28（+4.5%） | [-0.08, 0.63] | 51 / 2 / 27 |

| 过程指标 | base | SFT |
|---|---|---|
| 正常给出答案 | 98.8% | 100% |
| 平均工具调用次数 | 5.7 | 9.4 |
| 工具返回失败率 | 12.8% | 10.0% |

SFT 主要改变了行为模式：协议稳定（100% 给出闭合的 `<answer>`），工具使用从以 `poi_search` 为主变为多工具组合；
质量提升不显著（置信区间跨过 0），且工具调用偏多。完整分析见 [sft/results](https://github.com/likun758/trip-post-train/blob/main/sft/results/README.md)。

## 局限

- 只在中文出行规划场景、本项目的 8 个工具和 system prompt 下训练与评测，换用其他工具定义或任务效果未知；
- 训练数据中的火车票、机票结果由 LLM 模拟，模型给出的车次、票价等不能当作事实；地图、网页信息有时效性；
- 轨迹来自教师模型，模型可能沿用其事实错误；回答应经过核实后再使用；
- 测试集只有 80 条，裁判打分有噪声，请结合置信区间看结果。

## 许可

- 本模型以 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 发布，仅限非商业用途，与训练数据的许可一致。
- 基座模型 Qwen3-4B-Instruct-2507 以 Apache-2.0 发布，许可证见本仓库的 `LICENSE-Qwen3`；本模型在其基础上做了微调。
- 训练数据由第三方模型及工具服务生成（MiniMax-M2.7 轨迹、DeepSeek-V4-Pro 问题扩增、DeepSeek-V4-Flash 质量打分、Qwen3.6-Plus 网页摘要与票务模拟），问题来源于 [Alibaba-NLP/Open-Travel](https://huggingface.co/datasets/Alibaba-NLP/Open-Travel)（CC BY-NC 4.0）；
  使用本模型时还需遵守这些服务的条款。

## 引用

```bibtex
@misc{trip_post_train_2026,
  title        = {Trip Post-Train: SFT and GRPO for a Chinese Travel-Planning Tool-Use Agent},
  howpublished = {\url{https://github.com/likun758/trip-post-train}},
  year         = {2026}
}
```
