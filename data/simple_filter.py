"""第一级清洗：规则过滤 + 轨迹展平。

读取 data_distill.py 保存的原始轨迹（saved/<phase>/<qid>.json），按规则过滤后，
把 OpenAI 格式的 messages 展平为 data/clean/{train,test}.jsonl，供 format_filter.py 继续处理。

过滤规则（命中任意一条即丢弃）：
1. 对话轮数 > --max-turns（默认 13，统计得到的 95 分位附近）或没有调用任何工具；
2. 最后一条消息是"超出调用次数 / 上下文长度"的提示（未正常给出答案）；
3. 答案中包含"没有找到"（问题本身信息不足或检索无果）；
4. 答案语言为英文；
5. 答案长度 < --min-answer-chars（默认 100）。

展平规则：
- system：把"最大可调用50轮工具"改为"最大可调用13轮工具"；
- assistant：reasoning_details 拼成 `<think>\\n...\\n</think>\\n\\n`；
  有 tool_calls 时输出 `<tool_call>\\n[OpenAI tool_calls 数组]\\n</tool_call>`，否则输出答案原文；
  既没有 tool_calls 也没有内容的 assistant 轮直接跳过；
- tool：`{"role": "user", "content": "<tool_response>\\n...\\n</tool_response>"}`。
  （后续由 format_filter.py 统一转换为 JSON <tool_call> 与 role=tool。）

用法（在仓库根目录执行）：
    python data/simple_filter.py --input-dir saved/train_expansion --output data/clean/train.jsonl
    python data/simple_filter.py --input-dir saved/test --output data/clean/test.jsonl
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException

# langdetect 默认带随机性，固定种子保证结果可复现。
DetectorFactory.seed = 0

# 旧版 tool_around_search.py 会把高德 key 写进 "No POI data available for {...}" 的返回里。
LEAKED_AMAP_KEY_RE = re.compile(r"'key': '[0-9a-f]{32}', ")


def drop_reason(info: dict[str, Any], max_turns: int, min_answer_chars: int) -> Optional[str]:
    msg = str(info["messages"][-1].get("content") or "")
    stats = dict(info.get("stats") or {})
    turns = stats.pop("turns", 0)
    num_calls = sum(stats.values())

    if turns > max_turns:
        return "too_many_turns"
    if num_calls == 0:
        return "no_tool_call"
    if "exceeds the limit" in msg or "reached the maximum" in msg:
        return "hit_call_or_context_limit"
    if "没有找到" in msg:
        return "answer_not_found"
    try:
        if detect(msg) == "en":
            return "english_answer"
    except LangDetectException:
        return "language_undetectable"
    if len(msg) < min_answer_chars:
        return "answer_too_short"
    return None


def flatten_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    conversations: list[dict[str, str]] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "system":
            conversations.append(
                {"role": "system", "content": content.replace("最大可调用50轮工具", "最大可调用13轮工具")}
            )
        elif role == "user":
            conversations.append({"role": "user", "content": content})
        elif role == "assistant":
            reasoning_body = message.get("reasoning_details") or []
            reasoning = "\n".join(item.get("text", "") for item in reasoning_body)
            think = f"<think>\n{reasoning}\n</think>\n\n" if reasoning.strip() else ""
            if message.get("tool_calls"):
                tool_calls = json.dumps(message["tool_calls"], ensure_ascii=False)
                conversations.append(
                    {"role": "assistant", "content": f"{think}<tool_call>\n{tool_calls}\n</tool_call>"}
                )
            elif content.strip():
                conversations.append({"role": "assistant", "content": f"{think}{content}"})
            # 既没有工具调用也没有内容的 assistant 轮直接跳过
            # （原 notebook 在这种情况下会把上一条消息重复追加一次）。
        elif role == "tool":
            conversations.append(
                {"role": "user", "content": f"<tool_response>\n{content}\n</tool_response>"}
            )
    return conversations


def main() -> None:
    parser = argparse.ArgumentParser(description="Rule-based filtering of distilled trajectories.")
    parser.add_argument("--input-dir", required=True, help="Directory of <qid>.json files from data_distill.py.")
    parser.add_argument("--output", required=True, help="Output jsonl path, e.g. data/clean/train.jsonl.")
    parser.add_argument("--report", default="", help="Report json path (default: <output>_report.json).")
    parser.add_argument("--max-turns", type=int, default=13)
    parser.add_argument("--min-answer-chars", type=int, default=100)
    args = parser.parse_args()

    files = sorted(Path(args.input_dir).glob("*.json"))
    reasons: Counter[str] = Counter()
    tool_usage: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    scrubbed_keys = 0

    for path in files:
        info = json.loads(path.read_text(encoding="utf-8"))
        reason = drop_reason(info, args.max_turns, args.min_answer_chars)
        if reason:
            reasons[reason] += 1
            continue
        for name, count in info.get("stats", {}).items():
            if name != "turns" and count:
                tool_usage[name] += 1  # 使用过该工具的样本数

        row = {"id": path.stem, "conversations": flatten_messages(info["messages"])}
        line = json.dumps(row, ensure_ascii=False)
        line, n = LEAKED_AMAP_KEY_RE.subn("", line)
        scrubbed_keys += n
        kept.append(json.loads(line))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "input_dir": args.input_dir,
        "output": str(output),
        "input_files": len(files),
        "kept": len(kept),
        "dropped": sum(reasons.values()),
        "drop_reasons": dict(reasons.most_common()),
        "samples_using_tool": dict(tool_usage.most_common()),
        "scrubbed_leaked_keys": scrubbed_keys,
    }
    report_path = Path(args.report) if args.report else output.with_name(output.stem + "_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
