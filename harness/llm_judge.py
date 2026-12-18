r"""最终评测：AB 相对打分（LLM-as-Judge）。

被 sft/eval_sft.sh 与 rl/eval_rl.sh 调用；也可单独使用。

对同一批测试问题，比较实验组（--prediction）与对照组（--baseline）的推理路径和最终答案，
由裁判模型按 30% 过程 + 70% 结果打分；每个样本 A/B 交换位置各打一次取平均，消除位置偏差。
输入为 harness/run_react.py 的输出（需要 --save_full_messages），按 query 对齐。

用法（在仓库根目录执行）：
    python harness/llm_judge.py \
        --baseline saved/predictions/base.jsonl \
        --prediction saved/predictions/rl.jsonl \
        --model gpt-5.4-mini \
        --output rl/results/judge/rl_vs_base.gpt.jsonl
--output 写出逐样本分数，并在同目录生成 <stem>.summary.json（均值、差值、相对提升、
胜平负、配对 bootstrap 95% 置信区间）。已有逐样本分数时可只重算汇总：
    python harness/llm_judge.py --summarize rl/results/judge/rl_vs_base.gpt.jsonl
建议换用不同厂商的裁判模型（如 GPT + Gemini）交叉打分。
"""

import argparse
import asyncio
import os
import json
import re
import sys

from openai import AsyncOpenAI
from dotenv import load_dotenv

from prompt import llm_judge_system_prompt

# 加载环境变量
load_dotenv(override=True)

_API_KEY = os.getenv("LLM_JUDGE_API_KEY") or os.getenv("OPENAI_API_KEY", "")
_BASE_URL = os.getenv("LLM_JUDGE_BASE_URL") or os.getenv("OPENAI_BASE_URL", "")
_MODEL = os.getenv("LLM_JUDGE_MODEL", "gpt-5.4-mini")


class LLMJudge:
    def __init__(self, llm=None, model: str = _MODEL):
        if not llm:
            if not _API_KEY or not _BASE_URL:
                raise RuntimeError("set LLM_JUDGE_API_KEY/LLM_JUDGE_BASE_URL or OPENAI_API_KEY/OPENAI_BASE_URL")
            self.llm = AsyncOpenAI(
                base_url=_BASE_URL,
                api_key=_API_KEY,
                timeout=300
            )
        else:
            self.llm = llm

        self.model = model
        self.system_prompt = llm_judge_system_prompt

        self.score_a_pattern = re.compile(
            r'"combined_scores"\s*:\s*\{[^{}]*?"Agent_A"\s*:\s*([0-9]+(?:\.[0-9]+)?)',
            re.S | re.I,
        )
        self.score_b_pattern = re.compile(
            r'"combined_scores"\s*:\s*\{[^{}]*?"Agent_B"\s*:\s*([0-9]+(?:\.[0-9]+)?)',
            re.S | re.I,
        )
        self.winner_pattern = re.compile(
            r'"winner"\s*:\s*"(?P<winner>Agent_A|Agent_B|Tie)"', re.I
        )

    async def _compute_unidirectional(
        self, prediction: list[dict], reference: list[dict], query: str
    ) -> tuple[float, float]:
        trajectory_a, answer_a = self.process_messages(prediction)
        trajectory_b, answer_b = self.process_messages(reference)
        # print("trajectory_a", trajectory_a)
        # print("answer_a", answer_a)
        # print("trajectory_b", trajectory_b)
        # print("answer_b", answer_b)

        prompt = f"""<USER_QUERY>\n{query}\n</USER_QUERY>\n\n<PATH_A>\n{trajectory_a}\n</PATH_A>\n\n<PATH_B>\n{trajectory_b}\n</PATH_B>\n\n<Answer_A>\n{answer_a}\n</Answer_A>\n\n<Answer_B>\n{answer_b}\n</Answer_B>"""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]

        response = await self.llm.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.0,
            top_p=1.0,
            seed=0,
        )
        score_a, score_b = self.get_judge_scores(response.choices[0].message.content)

        return score_a, score_b

    async def compute(
        self, prediction: list[dict], reference: list[dict], query: str
    ) -> dict[str, float]:
        # 双向打分，消除位置的bias
        results = await asyncio.gather(
            self._compute_unidirectional(prediction, reference, query=query),
            self._compute_unidirectional(reference, prediction, query=query),
        )

        # 这里要注意顺序
        score_prediction = (results[0][0] + results[1][1]) / 2
        score_reference = (results[0][1] + results[1][0] ) / 2

        return {"query": query, "prediction": round(score_prediction, 2), "reference": round(score_reference, 2)}

    def process_messages(self, messages: list[dict]) -> tuple[list[dict], str]:
        step_idx = 0
        trajectory = []
        for message in messages[:-1]:
            if message["role"] != "assistant":
                continue

            if "tool_calls" in message:
                trajectory.append(
                    {
                        "step": step_idx,
                        "tool_calls": message.get("tool_calls", ""),
                    }
                )
            else:
                content = re.sub(r'<think>.*?</think>', '', message["content"], flags=re.DOTALL).strip()
                if content:
                    trajectory.append(
                        {
                            "step": step_idx,
                            "tool_calls": content,
                        }
                    )
            step_idx += 1

        answer = "未回复"
        if messages[-1]["role"] == "assistant":
            answer = messages[-1].get("content") or answer
            answer = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL).strip()

        return trajectory, answer

    def get_judge_scores(self, response: str) -> tuple[float, float]:
        match_a = self.score_a_pattern.search(response)
        match_b = self.score_b_pattern.search(response)

        if not (match_a and match_b):
            raise ValueError(f"Failed to get judge scores in response: {response}")

        score_a = float(match_a.group(1))
        score_b = float(match_b.group(1))

        return score_a, score_b


    def chunk_by_size(self, lst, chunk_size):
        """将列表按固定大小拆分"""
        return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


    async def process_batch(self, prediction, reference, query, chunk_task_size=20):
        """并发处理所有数据"""
        tasks = [self.compute(p, r, q) for p, r, q in zip(prediction, reference, query)]
        split_tasks = self.chunk_by_size(tasks, chunk_task_size)
        final_results = []
        for idx, single_task in enumerate(split_tasks):
            results = await asyncio.wait_for(
                asyncio.gather(*single_task, return_exceptions=True),
                timeout=300
            )
            # 单条样本打分失败（如裁判输出无法解析）不影响其他样本。
            for result in results:
                if isinstance(result, Exception):
                    print(f"judge failed: {type(result).__name__}: {result}", file=sys.stderr)
                else:
                    final_results.append(result)
            print(f"task_{idx} finished, processed {len(results)} samples.")
        return final_results


def summarize_scores(results: list[dict], n_bootstrap: int = 10000, seed: int = 42) -> dict:
    """汇总逐样本 AB 分数。prediction = 实验组，reference = 对照组。

    - win/tie/loss：实验组分数 >、=、< 对照组的样本数；
    - delta_ci95：配对 bootstrap（按样本重采样）得到的均值差 95% 置信区间。
    """
    import random

    n = len(results)
    if n == 0:
        return {"judged_samples": 0}
    pred = [float(r["prediction"]) for r in results]
    ref = [float(r["reference"]) for r in results]
    diffs = [p - r for p, r in zip(pred, ref)]
    pred_mean, ref_mean = sum(pred) / n, sum(ref) / n
    delta = pred_mean - ref_mean
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_bootstrap))
    lo, hi = boots[int(0.025 * n_bootstrap)], boots[int(0.975 * n_bootstrap) - 1]
    return {
        "judged_samples": n,
        "prediction_mean": round(pred_mean, 4),
        "reference_mean": round(ref_mean, 4),
        "delta": round(delta, 4),
        "relative_gain": round(delta / ref_mean, 4) if ref_mean else None,
        "win": sum(d > 0 for d in diffs),
        "tie": sum(d == 0 for d in diffs),
        "loss": sum(d < 0 for d in diffs),
        "delta_ci95": [round(lo, 4), round(hi, 4)],
    }


def write_results(path: str, results: list[dict], meta: dict) -> str:
    """写逐样本分数 jsonl 与 <stem>.summary.json，返回 summary 路径。"""
    from pathlib import Path

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fw:
        for r in results:
            fw.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {**meta, **summarize_scores(results)}
    summary_path = out.with_name(out.name.removesuffix(".jsonl") + ".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return str(summary_path)


def print_summary(summary: dict) -> None:
    if not summary.get("judged_samples"):
        print("no sample judged successfully")
        return
    print(f"judged samples: {summary['judged_samples']}")
    print(f"reference mean: {summary['reference_mean']}  prediction mean: {summary['prediction_mean']}")
    print(f"delta: {summary['delta']:+.4f} ({summary['relative_gain']:+.2%})  95% CI: {summary['delta_ci95']}")
    print(f"win/tie/loss: {summary['win']}/{summary['tie']}/{summary['loss']}")


def load_outputs(path: str) -> dict:
    """读取 run_react.py 的输出，按 query 建索引；跳过没有完整轨迹的行。"""
    rows = {}
    with open(path, encoding="utf-8") as fd:
        for line in fd:
            if not line.strip():
                continue
            info = json.loads(line)
            if info.get("query") and info.get("messages"):
                rows[info["query"]] = info
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Pairwise LLM-as-Judge between two run_react.py outputs.")
    parser.add_argument("--baseline", help="对照组输出 jsonl（run_react.py --save_full_messages）")
    parser.add_argument("--prediction", help="实验组输出 jsonl（run_react.py --save_full_messages）")
    parser.add_argument("--model", default=_MODEL, help="裁判模型（默认取 LLM_JUDGE_MODEL）")
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--output", default="", help="逐样本分数 jsonl；同目录生成 <stem>.summary.json")
    parser.add_argument("--summarize", default="", help="只根据已有逐样本分数 jsonl 重算 summary")
    args = parser.parse_args()

    if args.summarize:
        with open(args.summarize, encoding="utf-8") as fd:
            results = [json.loads(line) for line in fd if line.strip()]
        old = args.summarize.removesuffix(".jsonl") + ".summary.json"
        meta = {}
        if os.path.exists(old):
            with open(old, encoding="utf-8") as fd:
                meta = {k: v for k, v in json.load(fd).items() if k in ("judge_model", "baseline", "prediction", "note")}
        summary_path = write_results(args.summarize, results, meta)
        with open(summary_path, encoding="utf-8") as fd:
            print_summary(json.load(fd))
        return

    if not args.baseline or not args.prediction:
        parser.error("--baseline and --prediction are required unless --summarize is given")

    base = load_outputs(args.baseline)
    pred = load_outputs(args.prediction)
    common = [q for q in pred if q in base]
    print(f"baseline: {len(base)}, prediction: {len(pred)}, aligned by query: {len(common)}")

    predictions = [pred[q]["messages"] for q in common]
    references = [base[q]["messages"] for q in common]
    llm_judge = LLMJudge(model=args.model)
    result = asyncio.run(llm_judge.process_batch(predictions, references, common, args.concurrency))

    meta = {"judge_model": args.model, "baseline": args.baseline, "prediction": args.prediction}
    if args.output:
        summary_path = write_results(args.output, result, meta)
        print(f"wrote {args.output} and {summary_path}")
    print_summary({**meta, **summarize_scores(result)})


if __name__ == "__main__":
    main()
