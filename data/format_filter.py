r"""第二级：格式转换与规则过滤。

把蒸馏得到的原始轨迹（data/clean/{train,test}.jsonl）转换成训练用的统一格式：

- system：替换为 COLDSTART_SYSTEM_PROMPT（保留原日期与最大工具轮数）。
- assistant（工具阶段）：`<think>...</think>\n\n<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>`，
  每个工具调用一个 `<tool_call>` 块，块内为合法 JSON，arguments 为对象。
- tool：`{"role": "tool", "content": <工具原始返回>}`，不带 `<tool_response>` 标签，
  由 chat template（Qwen3 / ms-swift hermes）在渲染时统一包裹，与 harness/run_react.py 推理时一致。
- assistant（最终阶段）：`<think>...</think>\n\n<answer>\n...\n</answer>`。

用法（在仓库根目录执行）：
    python data/format_filter.py --input data/clean/train.jsonl \
        --output data/clean/train_clean_openai_toolcalls.jsonl \
        --report data/clean/train_clean_openai_toolcalls_report.json
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

import json_repair

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
from prompt import COLDSTART_SYSTEM_PROMPT  # noqa: E402


TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)

DEFAULT_FAIL_PATTERNS = [
    "Error fetching",
    "Failed to read page",
    "could not be accessed",
    "no information is available",
    "No results found for query",
    "Timeout or error",
    "Invalid request format",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract_date_and_max_calls(system_content: str) -> tuple[str, str]:
    date_match = re.search(r"当前日期：([^\n]+)", system_content)
    max_match = re.search(r"最大可调用\s*(\d+)\s*轮工具", system_content)
    cur_date = date_match.group(1).strip() if date_match else "__CURRENT_DATE__"
    max_calls = max_match.group(1).strip() if max_match else "13"
    return cur_date, max_calls


def normalize_system_prompt(system_content: str) -> str:
    cur_date, max_calls = extract_date_and_max_calls(system_content)
    return (
        COLDSTART_SYSTEM_PROMPT.replace("__CURRENT_DATE__", cur_date)
        .replace("__MAX_TOOL_CALL__", max_calls)
        .strip()
    )


def _loads_lenient(text: str) -> Any:
    try:
        return json.loads(text)
    except Exception:
        try:
            return json_repair.loads(text)
        except Exception:
            return None


def normalize_tool_call(call: dict[str, Any]) -> Optional[dict[str, Any]]:
    """兼容 OpenAI 格式 {"function": {"name", "arguments"}} 与 {"name", "arguments"}。

    返回 {"name": str, "arguments": dict}；无法得到合法的 name/arguments 时返回 None。
    """
    fn = call.get("function")
    if isinstance(fn, dict):
        name = fn.get("name")
        args = fn.get("arguments", {})
    else:
        name = call.get("name")
        args = call.get("arguments", call.get("parameters", {}))

    if not isinstance(name, str) or not name:
        return None

    # OpenAI 格式中 arguments 是 JSON 字符串，这里解析为对象。
    if isinstance(args, str):
        args = _loads_lenient(args) if args.strip() else {}
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None

    return {"name": name, "arguments": args}


def format_tool_call_block(call: dict[str, Any]) -> str:
    return "<tool_call>\n" + json.dumps(call, ensure_ascii=False) + "\n</tool_call>"


def parse_tag_tool_calls(content: str) -> tuple[list[dict[str, Any]], int]:
    """解析 content 中的 <tool_call> 块，块内可以是单个对象或对象数组。"""
    tool_calls: list[dict[str, Any]] = []
    parse_fail_blocks = 0

    for block in TOOL_CALL_BLOCK_RE.findall(content):
        parsed = _loads_lenient(block)
        if parsed is None:
            parse_fail_blocks += 1
            continue
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list):
            parse_fail_blocks += 1
            continue
        tool_calls.extend(c for c in parsed if isinstance(c, dict))

    return tool_calls, parse_fail_blocks


_TOOL_RESPONSE_OPEN = "<tool_response>"
_TOOL_RESPONSE_CLOSE = "</tool_response>"
# 旧版 data_distill.py 中 `tool_args["params"] = tool_args` 造成的循环引用残留。
_CIRCULAR_PARAMS_RE = re.compile(r", 'params': \{\.\.\.\}")


def clean_tool_content(content: str) -> str:
    """去掉（可能多层嵌套的）<tool_response> 包裹，得到工具原始返回。"""
    text = content.strip()
    while text.startswith(_TOOL_RESPONSE_OPEN) and text.endswith(_TOOL_RESPONSE_CLOSE):
        text = text[len(_TOOL_RESPONSE_OPEN) : -len(_TOOL_RESPONSE_CLOSE)].strip()
    return _CIRCULAR_PARAMS_RE.sub("", text)


def clean_answer_content(content: str) -> str:
    match = ANSWER_RE.search(content)
    if not match:
        return ""
    answer = match.group(1).strip()
    if not answer:
        return ""
    return f"<answer>\n{answer}\n</answer>"


def convert_and_clean_conversations(
    conversations: list[dict[str, Any]], normalize_system: bool
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    out: list[dict[str, Any]] = []
    pending_tool_calls: list[str] = []
    stats = {
        "assistant_tool_call_messages": 0,
        "tool_calls_total": 0,
        "tool_messages_total": 0,
        "deleted_assistant_chatter": 0,
        "dropped_invalid_tool_calls": 0,
        "tool_call_parse_fail_blocks": 0,
        "orphan_tool_responses": 0,
        "missing_tool_responses": 0,
        "system_normalized": 0,
    }

    for turn in conversations:
        role = turn.get("role")
        content = str(turn.get("content", "") or "")

        if role == "system":
            new_content = normalize_system_prompt(content) if normalize_system else content
            if new_content != content:
                stats["system_normalized"] += 1
            out.append({"role": "system", "content": new_content})
            continue

        if role == "assistant":
            match_think = THINK_RE.search(content)
            think_content = match_think.group(1).strip() if match_think else ""
            think_prefix = f"<think>{think_content}</think>\n\n" if think_content else ""

            existing_tool_calls = turn.get("tool_calls")
            if isinstance(existing_tool_calls, list) and existing_tool_calls:
                tool_calls = existing_tool_calls
            else:
                tool_calls, parse_fail = parse_tag_tool_calls(content)
                stats["tool_call_parse_fail_blocks"] += parse_fail

            if tool_calls:
                normalized_calls: list[dict[str, Any]] = []
                for raw_call in tool_calls:
                    normalized = normalize_tool_call(raw_call)
                    if normalized:
                        normalized_calls.append(normalized)
                    else:
                        stats["dropped_invalid_tool_calls"] += 1
                if not normalized_calls:
                    stats["deleted_assistant_chatter"] += 1
                    continue

                tool_call_content = "\n".join(format_tool_call_block(c) for c in normalized_calls)
                out.append({"role": "assistant", "content": f"{think_prefix}{tool_call_content}"})
                stats["assistant_tool_call_messages"] += 1
                stats["tool_calls_total"] += len(normalized_calls)
                pending_tool_calls.extend(c["name"] for c in normalized_calls)
                continue

            answer_content = clean_answer_content(content)
            if answer_content:
                out.append({"role": "assistant", "content": f"{think_prefix}{answer_content}"})
            else:
                # assistant 轮既没有 tool call 也没有 answer，删掉。
                stats["deleted_assistant_chatter"] += 1
            continue

        is_tag_response = role == "user" and "<tool_response>" in content
        if role == "tool" or is_tag_response:
            tool_content = clean_tool_content(content)
            if pending_tool_calls:
                pending_tool_calls.pop(0)
            else:
                stats["orphan_tool_responses"] += 1
            out.append({"role": "tool", "content": tool_content})
            stats["tool_messages_total"] += 1
            continue

        if role == "user":
            out.append({"role": "user", "content": content})
            continue

    stats["missing_tool_responses"] += len(pending_tool_calls)
    return out, stats


def has_invalid_final_answer(conversations: list[dict[str, Any]]) -> bool:
    for msg in reversed(conversations):
        if msg.get("role") != "assistant":
            continue
        match = ANSWER_RE.search(str(msg.get("content", "")))
        if match:
            return match.group(1).strip() == ""
    return True


def has_empty_tool_message(conversations: list[dict[str, Any]]) -> bool:
    return any(
        msg.get("role") == "tool" and str(msg.get("content", "")).strip() == ""
        for msg in conversations
    )


def has_failed_tool_message(
    conversations: list[dict[str, Any]], patterns: list[str]
) -> bool:
    lower_patterns = [pattern.lower() for pattern in patterns]
    for msg in conversations:
        if msg.get("role") != "tool":
            continue
        content = str(msg.get("content", "")).lower()
        if any(pattern in content for pattern in lower_patterns):
            return True
    return False


def should_filter_row(
    conversations: list[dict[str, Any]], mode: str, fail_patterns: list[str]
) -> tuple[bool, dict[str, int]]:
    empty_tool = has_empty_tool_message(conversations)
    failed_tool = has_failed_tool_message(conversations, fail_patterns)
    invalid_answer = has_invalid_final_answer(conversations)

    if mode == "empty_only":
        should_filter = empty_tool
    elif mode == "empty_and_invalid":
        should_filter = empty_tool or invalid_answer
    else:
        should_filter = empty_tool or failed_tool or invalid_answer

    reason = {
        "empty_tool_response": int(empty_tool),
        "failed_tool_response": int(failed_tool),
        "invalid_final_answer": int(invalid_answer),
    }
    return should_filter, reason


def validate_rows(rows: list[dict[str, Any]]) -> dict[str, int]:
    """校验输出格式，所有计数（rows 除外）应为 0。"""
    result = {
        "rows": len(rows),
        "system_missing": 0,
        "tool_call_blocks_invalid_json": 0,
        "tool_messages_with_tags": 0,
        "assistant_mixed_tool_call_and_answer": 0,
        "rows_call_tool_mismatch": 0,
        "rows_no_answer": 0,
    }

    for row in rows:
        conversations = row.get("conversations", [])
        if not conversations or conversations[0].get("role") != "system":
            result["system_missing"] += 1

        calls = 0
        tools = 0
        for msg in conversations:
            role = msg.get("role")
            content = str(msg.get("content", ""))
            if role == "assistant":
                blocks = TOOL_CALL_BLOCK_RE.findall(content)
                if blocks and "<answer>" in content:
                    result["assistant_mixed_tool_call_and_answer"] += 1
                for block in blocks:
                    calls += 1
                    try:
                        obj = json.loads(block)
                        assert isinstance(obj, dict) and isinstance(obj.get("name"), str)
                        assert isinstance(obj.get("arguments"), dict)
                    except Exception:
                        result["tool_call_blocks_invalid_json"] += 1
            elif role == "tool":
                tools += 1
                if "<tool_response>" in content:
                    result["tool_messages_with_tags"] += 1

        if calls != tools:
            result["rows_call_tool_mismatch"] += 1
        if has_invalid_final_answer(conversations):
            result["rows_no_answer"] += 1

    return result


def clean_dataset(
    rows: list[dict[str, Any]], normalize_system: bool, filter_mode: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    kept_rows: list[dict[str, Any]] = []
    stat_keys = [
        "assistant_tool_call_messages",
        "tool_calls_total",
        "tool_messages_total",
        "deleted_assistant_chatter",
        "dropped_invalid_tool_calls",
        "tool_call_parse_fail_blocks",
        "orphan_tool_responses",
        "missing_tool_responses",
        "system_normalized",
    ]
    aggregate: dict[str, int] = {
        "input_rows": len(rows),
        "converted_rows": 0,
        "filtered_rows": 0,
        "kept_rows": 0,
        **{key: 0 for key in stat_keys},
        "rows_with_empty_tool_response": 0,
        "rows_with_failed_tool_response": 0,
        "rows_with_invalid_final_answer": 0,
    }

    for row in rows:
        converted_conversations, stats = convert_and_clean_conversations(
            row.get("conversations", []), normalize_system=normalize_system
        )
        converted_row = {"id": row.get("id"), "conversations": converted_conversations}
        aggregate["converted_rows"] += 1
        for key in stat_keys:
            aggregate[key] += stats.get(key, 0)

        should_filter, reason = should_filter_row(
            converted_conversations, mode=filter_mode, fail_patterns=DEFAULT_FAIL_PATTERNS
        )
        aggregate["rows_with_empty_tool_response"] += reason["empty_tool_response"]
        aggregate["rows_with_failed_tool_response"] += reason["failed_tool_response"]
        aggregate["rows_with_invalid_final_answer"] += reason["invalid_final_answer"]

        if should_filter:
            aggregate["filtered_rows"] += 1
        else:
            kept_rows.append(converted_row)

    aggregate["kept_rows"] = len(kept_rows)
    return kept_rows, {"stats": aggregate, "validation": validate_rows(kept_rows)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Clean travel Agent data: convert raw trajectories into JSON <tool_call> blocks "
            "and role=tool responses, remove noisy assistant turns, normalize final answers, "
            "and filter bad tool outputs."
        )
    )
    parser.add_argument("--input", default="data/clean/test.jsonl", help="Input jsonl path.")
    parser.add_argument(
        "--output",
        default="data/clean/test_clean_openai_toolcalls.jsonl",
        help="Cleaned output jsonl path.",
    )
    parser.add_argument(
        "--report",
        default="data/clean/test_clean_openai_toolcalls_report.json",
        help="Cleaning report json path.",
    )
    parser.add_argument(
        "--filter-mode",
        default="empty_and_invalid",
        choices=["empty_only", "empty_and_invalid", "strict_practical"],
        help=(
            "Filtering mode: empty_only, empty_and_invalid, or strict_practical "
            "(empty/failed tool response or invalid final answer)."
        ),
    )
    parser.add_argument(
        "--keep-original-system",
        action="store_true",
        help="Do not normalize system prompts.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    report_path = Path(args.report)

    rows = load_jsonl(input_path)
    kept_rows, report = clean_dataset(
        rows=rows,
        normalize_system=not args.keep_original_system,
        filter_mode=args.filter_mode,
    )

    write_jsonl(output_path, kept_rows)
    full_report = {
        "input": str(input_path),
        "output": str(output_path),
        "filter_mode": args.filter_mode,
        "fail_patterns": DEFAULT_FAIL_PATTERNS,
        **report,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)

    print(json.dumps(full_report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
