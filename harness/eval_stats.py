r"""推理结果的过程指标统计（sft/eval_sft.sh 与 rl/eval_rl.sh 共用）。

LLM-as-Judge 只给出质量分；这里补充 Agent 行为层面的指标，输入为 harness/run_react.py 的输出：
- 闭环：status 分布、正常给出答案的比例、<answer> 标签闭合率；
- 工具：平均轮数 / 工具调用数、未调用工具直接回答的比例、各工具使用次数、工具返回失败率。

用法（在仓库根目录执行）：
    python harness/eval_stats.py \
        --input base=sft/results/predictions/base.jsonl sft=sft/results/predictions/sft.jsonl \
        --output sft/results/eval_stats.json
不写 --output 时只打印表格。
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import json_repair

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
TOOL_RESPONSE_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)

# 工具返回内容以这些前缀开头时视为失败（工具异常、无结果、接口报错）。
# 数据清洗用的是 data/format_filter.py 的 DEFAULT_FAIL_PATTERNS（子串匹配，更严格），用途不同。
TOOL_FAIL_PREFIXES = (
    "TOOL_ERROR",
    "No POI data available",
    "No results found",
    "No forecast data",
    "City not found",
    "API response error",
    "Google search Timeout or error",
    "Firecrawl search Timeout or error",
    "[visit] Failed",
)


def failure_kind(resp: str) -> str | None:
    """返回失败类别（命中的前缀；TOOL_ERROR 细分到异常类型），成功返回 None。

    评测（本文件）与 RL rollout 检查（rl/analysis/inspect_rollouts.py）共用这一判定。
    """
    text = resp.strip()
    if not text or text in ("[]", "{}"):
        return "<empty>"
    for prefix in TOOL_FAIL_PREFIXES:
        if text.startswith(prefix):
            if prefix == "TOOL_ERROR":
                return "TOOL_ERROR: " + text[len("TOOL_ERROR:"):].strip().split(":")[0][:40]
            return prefix
    return None


def _tool_names(content: str) -> list[str]:
    """解析 assistant 内容中 <tool_call> 块里的工具名，兼容 JSON / Python 字面量 / 列表。"""
    names = []
    for block in TOOL_CALL_RE.findall(content or ""):
        try:
            payload = json_repair.loads(block)
        except Exception:
            names.append("<unparsable>")
            continue
        calls = payload if isinstance(payload, list) else [payload]
        for call in calls:
            if not isinstance(call, dict):
                names.append("<unparsable>")
                continue
            name = call.get("name") or (call.get("function") or {}).get("name")
            names.append(name if isinstance(name, str) and name else "<unparsable>")
    return names


def _tool_responses(message: dict) -> list[str]:
    content = message.get("content") or ""
    if message.get("role") == "tool":
        return [content]
    if message.get("role") == "user" and "<tool_response>" in content:
        return TOOL_RESPONSE_RE.findall(content)
    return []


def compute_stats(rows: list[dict]) -> dict:
    n = len(rows)
    status = Counter(r.get("status", "unknown") for r in rows)
    tool_usage: Counter = Counter()
    tool_failures: Counter = Counter()
    total_responses = failed_responses = no_tool = 0
    for r in rows:
        names = []
        for m in r.get("messages") or []:
            if m.get("role") == "assistant":
                names.extend(_tool_names(m.get("content", "")))
            for resp in _tool_responses(m):
                total_responses += 1
                kind = failure_kind(resp)
                if kind:
                    failed_responses += 1
                    tool_failures[kind] += 1
        tool_usage.update(names)
        if not names:
            no_tool += 1

    def mean(key):
        vals = [float(r.get(key) or 0) for r in rows]
        return round(sum(vals) / n, 3) if n else 0.0

    return {
        "samples": n,
        "answer_rate": round(status.get("answer", 0) / n, 4) if n else 0.0,
        "answer_tag_rate": round(sum(bool(r.get("has_answer_tag")) for r in rows) / n, 4) if n else 0.0,
        "status": dict(status.most_common()),
        "avg_turns": mean("turns"),
        "avg_tool_calls": mean("tool_calls"),
        "no_tool_rate": round(no_tool / n, 4) if n else 0.0,
        "tool_response_fail_rate": round(failed_responses / total_responses, 4) if total_responses else 0.0,
        "tool_usage": dict(tool_usage.most_common()),
        "tool_failures": dict(tool_failures.most_common()),
    }


def load_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fd:
        return [json.loads(line) for line in fd if line.strip()]


def print_table(all_stats: dict) -> None:
    names = list(all_stats)
    metrics = [
        ("samples", "样本数"),
        ("answer_rate", "正常给出答案"),
        ("answer_tag_rate", "<answer> 闭合率"),
        ("avg_turns", "平均轮数"),
        ("avg_tool_calls", "平均工具调用"),
        ("no_tool_rate", "未调用工具"),
        ("tool_response_fail_rate", "工具返回失败率"),
    ]
    print("| 指标 | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for key, label in metrics:
        cells = []
        for name in names:
            v = all_stats[name][key]
            cells.append(f"{v:.1%}" if key.endswith("rate") else str(v))
        print(f"| {label} | " + " | ".join(cells) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description="Process metrics for run_react.py outputs.")
    parser.add_argument("--input", nargs="+", required=True, help="name=path，可传多个")
    parser.add_argument("--output", default="", help="可选，写出 json")
    args = parser.parse_args()

    all_stats = {}
    for item in args.input:
        name, sep, path = item.partition("=")
        if not sep:
            name, path = Path(item).stem, item
        all_stats[name] = compute_stats(load_rows(path))

    print_table(all_stats)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(all_stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
