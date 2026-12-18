# GRPO 强化学习：评测与结果分析

> **当前为历史结果**，来自本项目开源整理前的一次完整实验（SFT 合并模型 → GRPO，checkpoint-150）。
> 那次训练存在两个后来才发现的问题（下文“训练过程检查”有数据）：
> 1. **工具加载失败**：rollout 进程的工具目录配置错误，训练中 42% 的工具返回是 `TOOL_ERROR`（5,430 次工具加载失败），模型很多时候拿不到真实工具结果；
> 2. **prompt 泄露参考轨迹**：`rl.jsonl` 存的是完整轨迹，swift 只去掉最后一条 assistant，100% 的 rollout prompt 里带着参考答案前的全部工具调用与返回。
>
> 现在的代码已修复：`rl.jsonl` 只含 system + user（参考答案在 `rl_gold.jsonl`），调度器和奖励插件启动时校验工具目录与裁判配置。
> 因此下面的分数只能作为“旧流程”的参考，重新训练后运行 `rl/eval_rl.sh` 会覆盖本目录下的结果。

## 目录

本目录的预测、打分与训练日志属于数据，以 CC BY-NC 4.0 授权（不适用仓库代码的 Apache-2.0）；预测中含工具返回的网页原文，未脱敏。

| 路径 | 内容 |
|---|---|
| `predictions/rl.jsonl` | GRPO 模型在 `test_final`（80 条）上的推理结果 |
| `predictions/qwen3_14b.jsonl` | Qwen3-14B（未训练）对照组的推理结果 |
| `judge/rl_vs_{base,sft,14b}.<裁判>.jsonl` | 逐样本 AB 相对分数（prediction = RL）；base / SFT 的预测来自 `sft/results/predictions/` |
| `judge/*.summary.json` | 均值、差值、相对提升、胜/平/负、配对 bootstrap 95% 置信区间 |
| `eval_stats.json` | base / SFT / RL / 14B 的过程指标（`harness/eval_stats.py`） |
| `training/rl_training.png` | reward、reward_std、loss、kl、num_turns、completion 长度、截断率、零方差组比例、lr |
| `training/rl_reward_components.png` | 课程式奖励 6 个分项（所有 rank 平均）与三阶段权重 |
| `training/rl_rollouts.png`, `rollout_stats.json` | 由 `completions.jsonl` 统计的每步工具失败率、答案率、prompt 泄露率（原始 completions 体积大且含工具原文，不提交） |
| `training/logging.jsonl`, `parser_reward_rank*.jsonl` | 去掉本地路径后的训练日志 |

## 复现

训练见[顶层 README](../../README.md#5-grpo)。评测与分析（`vX-xxx` 换成实际的运行目录）：

```bash
# 推理 RL（可选 14B）→ 与 base / SFT / 14B 对比打分 → 过程指标；需要先运行 sft/eval_sft.sh
RL_MODEL=saved/output/grpo_parser_aligned_run/vX-xxx/checkpoint-150 bash rl/eval_rl.sh
WITH_14B=1 RL_MODEL=... bash rl/eval_rl.sh
JUDGES="gpt=gpt-5.4-mini gemini=gemini-3-flash-preview" STAGES="judge stats" bash rl/eval_rl.sh

# 训练曲线 + rollout 检查（读取 logging.jsonl / parser_reward_rank*.jsonl / completions.jsonl）
RL_RUN_DIR=saved/output/grpo_parser_aligned_run/vX-xxx STAGES=plot bash rl/eval_rl.sh
# 人工查看某一步的 rollout
python rl/analysis/inspect_rollouts.py --completions <RL_RUN_DIR>/completions.jsonl --show-step 120 --show 2
```

## 结果

### 1. 质量：LLM-as-Judge 相对打分

过程 30% + 结果 70%，0–10 分，A/B 交换位置各打一次取平均；同一组对比内部比较差值，不同对比之间的绝对分不可比。

| 对比 | 裁判 | 对照组 | RL | 差值 | 相对提升 | 95% CI | 胜/平/负 |
|---|---|---|---|---|---|---|---|
| RL vs base | gpt-5.4-mini | 6.12 | 6.94 | +0.82 | +13.5% | [0.52, 1.13] | 56 / 3 / 21 |
| RL vs base | gemini-3-flash-preview | 7.80 | 8.34 | +0.54 | +6.9% | [0.05, 1.05] | 50 / 1 / 29 |
| RL vs SFT | gpt-5.4-mini | 6.31 | 6.85 | +0.54 | +8.5% | [0.20, 0.90] | 47 / 4 / 29 |
| RL vs Qwen3-14B | gpt-5.4-mini | 5.86 | 6.88 | +1.02 | +17.3% | [0.59, 1.45] | 53 / 4 / 23 |

两个裁判对 RL vs base 的结论一致（均显著为正），GPT 与 Gemini 的相对提升平均约 10%。
Gemini 打分整体偏高、置信区间更宽，下限接近 0。

### 2. 过程指标

| 指标 | base | SFT | RL | Qwen3-14B |
|---|---|---|---|---|
| 正常给出答案（status=answer） | 98.8% | 100% | 100% | 100% |
| `<answer>` 闭合率 | 98.8% | 100% | 100% | 80.0% |
| 平均轮数 | 6.3 | 7.6 | 7.9 | 3.0 |
| 平均工具调用次数 | 5.7 | 9.4 | 10.8 | 4.5 |
| 工具返回失败率 | 12.8% | 10.0% | 10.7% | 5.8% |

工具使用占比：RL 为 `poi_search` 28% / `route_planning` 23% / `search` 18% / `around_search` 17% / `visit` 2%；
SFT 的 `visit` 占比 9%，RL 后降到 2%。Qwen3-14B 有 59% 的调用是 `poi_search`，轮数少，且 20% 的回答 `<answer>` 标签未闭合。

### 3. 训练过程

![GRPO training](training/rl_training.png)
![reward components](training/rl_reward_components.png)

- 计划 200 步，实际运行到 step 167 后停止，评测用 checkpoint-150；课程阶段切换在 step 30、70（llm_judge 权重 0.60 → 0.70 → 0.75）。
- 总 reward 从前 10 步均值 0.49 升到最后 10 步的 0.60；kl 平稳上升到约 0.006，loss 量级 1e-4，未见发散。
- num_turns 在 6–7.5 之间波动；completion 平均长度从约 2700 降到约 1900 token。
- reward_std 只有 0.05–0.10，组内差异小，优势信号弱，这也是曲线抖动大的原因之一（另见原 README：query 难度、工具结果、裁判噪声）。
- **总 reward 的上升大部分来自课程权重切换，而不是模型变好。** llm_judge 分值本身较高（约 0.73），
  权重从 0.60 提到 0.75，仅这一项就让加权和多出约 0.12；结构分项的加权贡献反而从 0.059 降到 0.051。
  用第一阶段的固定权重重新加权，最后 10 步的 reward 为 0.523，相比开始的 0.490 只提升 0.033。
  分项本身：llm_judge 0.72 → 0.74，process_step 0.13 → 0.25，stage_aware 0.10 → 0.16，tool_efficiency 0.06 → 0.09。
  看课程式奖励的训练效果时，应按固定权重比较各分项，不能直接看总 reward 曲线。

### 4. 训练过程检查（rollout）

![rollouts](training/rl_rollouts.png)

| 指标（全部 167 步、1002 条 rollout） | 值 |
|---|---|
| 工具返回失败率（失败次数 / 工具返回总数） | 42.8%（5,530 / 12,915） |
| 其中 `failed to load tool` | 5,430 次（search 2403、route_planning 1216、visit 745 …） |
| prompt 泄露率（prompt 中 assistant 轮数 > num_turns） | 100% |
| completion 给出 `<answer>` | 99.0% |

## 分析

1. **RL 在旧流程下仍有稳定的质量提升。** 对 base、SFT、14B 的四组对比置信区间都在 0 以上；
   相比 SFT 阶段（+4.5%，不显著），RL 是质量提升的主要来源。
2. **但训练信号是“打了折扣”的。** 训练中 llm_judge 分项几乎没有变化，总 reward 的上升主要是权重切换带来的（见上文）；四成以上的工具返回在训练中失败，模型学到的更多是“在工具失败/泄露上下文下如何收口作答”，
   而不是如何利用真实工具结果；prompt 中带着参考轨迹的工具调用，也让 rollout 的探索空间被提前固定。
   评测时工具是正常的，所以评测分数里有一部分是 SFT 学到的工具能力 + RL 学到的作答风格。
3. **RL 让行为更收敛。** 相比 SFT，`visit`（抓取整页网页，开销最大）从 9% 降到 2%，`<answer>` 稳定闭合，
   completion 变短；但平均工具调用数仍在增加（9.4 → 10.8），tool_efficiency 分项始终是最低的一项（< 0.1），效率还有优化空间。
4. **修复后需要重新训练与评测**：用 JSON 格式数据重训 SFT → 用 prompt-only 的 `rl.jsonl` 和正确的工具目录重训 GRPO →
   运行 `sft/eval_sft.sh`、`rl/eval_rl.sh`（建议 GPT + Gemini 双裁判），再与本目录的历史结果对比。
