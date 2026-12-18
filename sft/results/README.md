# SFT 冷启动：评测与结果分析

> 本目录是发布的 SFT 模型（Qwen3-4B-Instruct-2507，LoRA，checkpoint-420）的评测结果与训练记录。
> 该模型训练时，轨迹中的 tool_call 是 Python 字面量格式（`{'name': ..., 'arguments': ...}`）；
> 发布的 `data/final/sft_train.jsonl` 统一为标准 JSON，与推理提示词和 RL 奖励插件一致，用它训练的结果可能与本目录略有不同。

## 目录

本目录的预测、打分与训练日志属于数据，以 CC BY-NC 4.0 授权（不适用仓库代码的 Apache-2.0）；预测中含工具返回的网页原文，未脱敏。

| 路径 | 内容 |
|---|---|
| `predictions/base.jsonl` | 基座模型 Qwen3-4B-Instruct-2507 在 `test_final`（80 条）上的推理结果（`harness/run_react.py` 输出，含完整轨迹） |
| `predictions/sft.jsonl` | SFT 模型的推理结果。base / sft 两份预测同时被 `rl/eval_rl.sh` 复用 |
| `judge/sft_vs_base.<裁判>.jsonl` | 逐样本 AB 相对分数（prediction = SFT，reference = base） |
| `judge/sft_vs_base.<裁判>.summary.json` | 均值、差值、相对提升、胜/平/负、配对 bootstrap 95% 置信区间 |
| `eval_stats.json` | 过程指标（`harness/eval_stats.py`）：闭环率、`<answer>` 闭合率、轮数、工具调用与失败分布 |
| `training/` | 训练曲线 `sft_training.png`、去掉本地路径的 `logging.jsonl`、`training_summary.json` |

预测文件中 `around_search` 返回里带出的高德 key 已清除（`'key': '…', ` 片段被删去），其余内容未改动。

## 复现

训练与合并 LoRA 见[顶层 README](../../README.md#3-sft-冷启动训练)。评测与分析：

```bash
# 推理 base / SFT → 打分 → 过程指标（推理各需约 40 分钟 ~ 1 小时，transformers 后端）
SFT_MODEL=saved/output/qwen3_4b_sft_merged bash sft/eval_sft.sh
# 多裁判交叉打分 / 跳过推理只重新打分
JUDGES="gpt=gpt-5.4-mini gemini=gemini-3-flash-preview" STAGES="judge stats" bash sft/eval_sft.sh
# 训练曲线（vX-xxx 换成实际的运行目录）
SFT_LOG=saved/output/qwen3_4b_sft/vX-xxx/logging.jsonl STAGES=plot bash sft/eval_sft.sh
```

## 结果

### 1. 质量：LLM-as-Judge 相对打分

同一问题下 SFT 与 base 的轨迹交给裁判模型对比打分（过程 30% + 结果 70%，0–10 分），
A/B 交换位置各打一次取平均以消除位置偏差。

| 对比 | 裁判 | base | SFT | 差值 | 相对提升 | 95% CI | 胜/平/负 |
|---|---|---|---|---|---|---|---|
| SFT vs base | gpt-5.4-mini | 6.23 | 6.51 | +0.28 | +4.5% | [-0.08, 0.63] | 51 / 2 / 27 |

### 2. 过程指标

| 指标 | base | SFT |
|---|---|---|
| 正常给出答案（status=answer） | 98.8% | 100% |
| `<answer>` 闭合率 | 98.8% | 100% |
| 平均轮数 | 6.3 | 7.6 |
| 平均工具调用次数 | 5.7 | 9.4 |
| 工具返回失败率 | 12.8% | 10.0% |

工具使用分布（次数）：base 以 `poi_search`（204）为主，`search` 53、`visit` 8；
SFT 明显更均衡，`route_planning` 151、`search` 126、`visit` 70、`train_tickets_search` 65。

### 3. 训练曲线

![SFT training](training/sft_training.png)

- 420 步（2 epoch），train loss 1.38 → 0.54，eval loss 在 step 420 达到最低 0.614，eval token_acc 0.833；
- eval loss 在 step 300 之后基本走平（0.618 → 0.614），继续训练收益很小。

## 分析

1. **SFT 主要提升的是行为模式，而不是裁判分数。** 格式和闭环已经稳定（100% 给出答案且标签闭合），
   工具使用从“几乎只查 POI”变成多工具组合：`poi_search` 占比 45% → 22%，`route_planning` 13% → 20%，
   `visit` 2% → 9%。这正是冷启动的目标——给 RL 一个协议稳定、会多步探索的起点。
   但它也**探索过度**：蒸馏教师（MiniMax-M2.7）在测试集参考轨迹上平均 7.8 次工具调用、`visit` 占 3%，
   SFT 模型平均 9.4 次、`visit` 占 9%，多出的调用并没有换来显著的分数提升。
2. **质量提升不显著。** 平均 +0.28 分（+4.5%），但 bootstrap 95% 置信区间跨过 0；
   80 条测试样本下不能认为 SFT 在质量上显著优于基座。质量提升要看 RL 阶段（见 `rl/results/README.md`）。
3. **其他观察：**
   - 训练轨迹的 tool_call 为 Python 字面量格式，而推理提示词要求 JSON；模型在评测中输出的 tool_call 均为合法 JSON，
     其中约 10% 的 `arguments` 是 JSON 字符串而不是对象，解析端兼容这两种写法；
   - `eval_stats.json` 中 SFT 的 8 次 `TOOL_ERROR: NameError` 来自评测时 `train_tickets_search` 工具内部未定义的 `logger`，与模型无关；
   - “No POI data available” 失败占比最高，主要是模型给 `poi_search`/`around_search` 传入了高德无法识别的地名或坐标。
