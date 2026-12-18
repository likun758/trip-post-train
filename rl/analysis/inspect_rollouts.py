r"""检查 GRPO rollout 日志（swift rlhf --log_completions true 生成的 completions.jsonl）。

completions.jsonl 每行是一个 step 的一批 rollout：prompt 为渲染后的完整多轮上下文
（system / user / assistant / 工具返回），completion 为最后一轮 assistant 输出。

统计（按 step）：
- reward 均值、num_turns 均值、completion 中给出 <answer> 的比例；
- 工具调用数、工具返回失败率（判定规则与评测相同，见 harness/eval_stats.py）——工具目录或 key 配错时这里会接近 100%；
- prompt 泄露率：prompt 中 assistant 轮数多于本次 rollout 的 num_turns，说明数据集 prompt
  带入了参考轨迹（rl.jsonl 应只含 system + user；swift 只会去掉最后一条 assistant）。
  正常 rollout 中 prompt 的 assistant 轮数 = num_turns - 1，这里留 1 轮余量。

用法（在仓库根目录执行）：
    python rl/analysis/inspect_rollouts.py \
        --completions saved/output/grpo_parser_aligned_run/vX-xxx/completions.jsonl \
        --out-dir rl/results/training
    # 打印某一步的样本，人工检查轨迹
    python rl/analysis/inspect_rollouts.py --completions ... --show-step 120 --show 2
completions.jsonl 体积大且包含工具原始返回，不要提交；只提交统计结果。
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 工具返回的提取与失败判定与评测共用（harness/eval_stats.py），保证 rollout 与评测的失败率口径一致。
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
from eval_stats import TOOL_RESPONSE_RE, failure_kind  # noqa: E402

TURN_RE = re.compile(r"<\|im_start\|>(\w+)\n(.*?)(?:<\|im_end\|>|$)", re.DOTALL)
TOOL_CALL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.DOTALL)
REWARD_KEYS = ("ParserAlignedCurriculumReward", "reward")


def parse_turns(prompt: str) -> list[tuple[str, str]]:
    return [(role, content) for role, content in TURN_RE.findall(prompt or "")]


def analyse_sample(prompt: str, completion: str, num_turns: int | None) -> dict:
    turns = parse_turns(prompt)
    assistant = [c for r, c in turns if r == "assistant"]
    responses = [resp for r, c in turns if r in ("user", "tool") for resp in TOOL_RESPONSE_RE.findall(c)]
    failures = Counter(kind for kind in map(failure_kind, responses) if kind)
    return {
        "tool_calls": sum(len(TOOL_CALL_RE.findall(c)) for c in assistant) + len(TOOL_CALL_RE.findall(completion or "")),
        "tool_responses": len(responses),
        "tool_failures": sum(failures.values()),
        "failure_kinds": failures,
        "answer": "<answer>" in (completion or ""),
        "prompt_leak": num_turns is not None and len(assistant) > num_turns,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-step statistics of GRPO rollouts")
    parser.add_argument("--completions", required=True)
    parser.add_argument("--out-dir", default="", help="写 rollout_stats.json 与 rl_rollouts.png")
    parser.add_argument("--show-step", type=int, default=None, help="打印该 step 的样本")
    parser.add_argument("--show", type=int, default=1, help="打印的样本数")
    parser.add_argument("--max-chars", type=int, default=3000)
    args = parser.parse_args()

    per_step = []
    failure_total: Counter = Counter()
    with open(args.completions, encoding="utf-8") as fd:
        for line in fd:
            if not line.strip():
                continue
            row = json.loads(line)
            prompts, completions = row.get("prompt") or [], row.get("completion") or []
            step = (row.get("step") or [None])[0]
            reward_key = next((k for k in REWARD_KEYS if k in row), None)
            rewards = row.get(reward_key) or [] if reward_key else []
            turns = row.get("num_turns") or [None] * len(prompts)
            samples = [analyse_sample(p, c, t) for p, c, t in zip(prompts, completions, turns)]
            for s in samples:
                failure_total.update(s["failure_kinds"])
            n = len(samples) or 1
            responses = sum(s["tool_responses"] for s in samples)
            failures = sum(s["tool_failures"] for s in samples)
            per_step.append({
                "step": int(step) if step is not None else len(per_step),
                "samples": len(samples),
                "reward_mean": round(sum(rewards) / len(rewards), 4) if rewards else None,
                "num_turns_mean": round(sum(row.get("num_turns") or [0]) / n, 3),
                "tool_calls_mean": round(sum(s["tool_calls"] for s in samples) / n, 3),
                "tool_responses": responses,
                "tool_failures": failures,
                "tool_fail_rate": round(failures / responses, 4) if responses else 0.0,
                "answer_rate": round(sum(s["answer"] for s in samples) / n, 4),
                "prompt_leak_rate": round(sum(s["prompt_leak"] for s in samples) / n, 4),
            })
            if args.show_step is not None and per_step[-1]["step"] == args.show_step:
                for i, (p, c) in enumerate(zip(prompts, completions)):
                    if i >= args.show:
                        break
                    print(f"===== step {args.show_step} sample {i} reward={rewards[i] if i < len(rewards) else None}")
                    print(p[-args.max_chars:])
                    print("----- completion")
                    print(c[: args.max_chars])

    total = {
        "steps": len(per_step),
        "samples": sum(s["samples"] for s in per_step),
        # 失败次数 / 工具返回总数（不是各步失败率的平均：各步的工具返回数差别很大）
        "tool_responses": sum(s["tool_responses"] for s in per_step),
        "tool_failures": sum(s["tool_failures"] for s in per_step),
        "tool_fail_rate": round(sum(s["tool_failures"] for s in per_step) / max(1, sum(s["tool_responses"] for s in per_step)), 4),
        "answer_rate": round(sum(s["answer_rate"] * s["samples"] for s in per_step) / max(1, sum(s["samples"] for s in per_step)), 4),
        "prompt_leak_rate": round(sum(s["prompt_leak_rate"] * s["samples"] for s in per_step) / max(1, sum(s["samples"] for s in per_step)), 4),
        "tool_failure_kinds": dict(failure_total.most_common(20)),
    }
    print(json.dumps(total, ensure_ascii=False, indent=2))

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "rollout_stats.json").write_text(
            json.dumps({"overall": total, "per_step": per_step}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        steps = [s["step"] for s in per_step]
        fig, axes = plt.subplots(1, 4, figsize=(18, 4))
        for ax, key in zip(axes, ["tool_fail_rate", "answer_rate", "prompt_leak_rate", "tool_calls_mean"]):
            ax.plot(steps, [s[key] for s in per_step])
            ax.set_title(key)
            ax.set_xlabel("step")
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "rl_rollouts.png", dpi=120)
        print(f"wrote {out_dir}/rollout_stats.json and rl_rollouts.png")


if __name__ == "__main__":
    main()
