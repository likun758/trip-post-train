r"""第三级：LLM-as-Judge 质量过滤。

对 format_filter.py 的输出逐条打分，按 verdict 过滤。

用法（在仓库根目录执行）：
    # 调用 Judge 模型打分并过滤
    python data/quality_filter.py --input data/clean/train_clean_openai_toolcalls.jsonl \
        --output data/clean/train_clean_judged_full.jsonl \
        --summary-output data/clean/train_clean_judged_summary.json \
        --filtered-output data/clean/train_clean_judged_filtered.jsonl

    # 复用已有打分结果，只重新导出过滤后的数据（不调用 LLM）
    python data/quality_filter.py --input data/clean/train_clean_openai_toolcalls.jsonl \
        --judged-input data/clean/train_clean_judged_full.jsonl \
        --summary-output data/clean/train_clean_judged_summary.json \
        --filtered-output data/clean/train_clean_judged_filtered.jsonl
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib import error, request

import json_repair
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness"))
from prompt import DATA_JUDGE_PROMPT  # noqa: E402

# 加载环境变量
load_dotenv(override=True)


DIMENSION_KEYS = [
    "task_relevance",
    "completeness",
    "factual_safety",
    "tool_use_reasonableness",
    "format_quality",
]

# 工具返回失败的标记（与 format_filter.DEFAULT_FAIL_PATTERNS 对齐）。
TOOL_FAIL_MARKERS = [
    "error fetching",
    "failed to read page",
    "could not be accessed",
    "no information is available",
    "no results found for query",
    "timeout or error",
    "invalid request format",
    "response failed",
    "tool_error",
]

TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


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


def get_sample_id(row: dict[str, Any]) -> str:
    value = row.get("id")
    if value is None:
        value = row.get("qid")
    return str(value) if value is not None else ""


def extract_question(row: dict[str, Any]) -> str:
    if isinstance(row.get("question"), str):
        return row["question"].strip()
    for msg in row.get("conversations", []):
        if msg.get("role") == "user":
            content = str(msg.get("content", "")).strip()
            if content:
                return content
    return ""


def extract_answer(conversations: list[dict[str, Any]]) -> str:
    for msg in reversed(conversations):
        if msg.get("role") != "assistant":
            continue
        content = str(msg.get("content", ""))
        if "<answer>" in content and "</answer>" in content:
            return content.split("<answer>", 1)[1].split("</answer>", 1)[0].strip()
    return ""


def _is_tool_response(msg: dict[str, Any]) -> bool:
    # 兼容旧格式（role=user + <tool_response>）与新格式（role=tool）。
    role = msg.get("role")
    return role == "tool" or (
        role == "user" and "<tool_response>" in str(msg.get("content", ""))
    )


def summarize_tool_trajectory(conversations: list[dict[str, Any]]) -> dict[str, Any]:
    tool_names: list[str] = []
    tools: list[str] = []
    failed_tool_messages = 0
    num_tool_response = 0

    for msg in conversations:
        content = str(msg.get("content", ""))
        if msg.get("role") == "assistant":
            raw_tools = TOOL_CALL_BLOCK_RE.findall(content)
            if not raw_tools:
                continue
            for raw in raw_tools:
                try:
                    call = json.loads(raw)
                except Exception:
                    call = json_repair.loads(raw)
                if isinstance(call, dict) and isinstance(call.get("name"), str):
                    tool_names.append(call["name"])
            tools.append(content)
        elif _is_tool_response(msg):
            num_tool_response += 1
            lowered = content.lower()
            if any(marker in lowered for marker in TOOL_FAIL_MARKERS):
                failed_tool_messages += 1

    return {
        "tool_call_path": tools,
        "num_tool_call": len(tools),
        "num_tool_response": num_tool_response,
        "unique_tool_count": len(set(tool_names)),
        "first_tools": tool_names[0] if tool_names else "",
        "failed_tool_messages": failed_tool_messages,
    }


def build_prompt(question: str, answer: str, trajectory: dict[str, Any]) -> str:
    trajectory_str = json.dumps(trajectory, ensure_ascii=False)
    return (
        DATA_JUDGE_PROMPT.replace("__QUESTION__", question)
        .replace("__ANSWER__", answer)
        .replace("__TRAJECTORY__", trajectory_str)
    )


def extract_json_object(text: str) -> str:
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    left = text.find("{")
    right = text.rfind("}")
    if left >= 0 and right >= left:
        return text[left : right + 1]
    return text


def chat_completions_url(base_url: str) -> str:
    """兼容 base_url 带或不带 /v1 两种写法。"""
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if not re.search(r"/v\d+[a-z]*$", base):
        base += "/v1"
    return base + "/chat/completions"


def call_chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    timeout: int,
    retries: int,
) -> dict[str, Any]:
    url = chat_completions_url(base_url)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a strict data quality judge."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_completion_tokens": 2048,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    req = request.Request(url=url, data=data, headers=headers, method="POST")

    last_error = ""
    for attempt in range(retries):
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                raw_body = resp.read().decode("utf-8", errors="replace")
            raw_json = json.loads(raw_body)
            content = (
                raw_json.get("choices", [{}])[0].get("message", {}).get("content", "") or ""
            )
            judge = json.loads(extract_json_object(content))
            if not isinstance(judge, dict):
                raise ValueError("judge output is not a JSON object")
            return {"ok": True, "judge": judge, "raw_content": content}
        except error.HTTPError as exc:
            last_error = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:500]}"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"

        if attempt < retries - 1:
            time.sleep(1 + attempt)

    return {"ok": False, "error": last_error}


def judge_one(
    row: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    timeout: int,
    retries: int,
) -> dict[str, Any]:
    conversations = row.get("conversations", [])
    question = extract_question(row)
    output: dict[str, Any] = {"id": get_sample_id(row), "question": question}
    try:
        answer = extract_answer(conversations)
        trajectory = summarize_tool_trajectory(conversations)
        output["tool_trajectory_summary"] = trajectory
        prompt = build_prompt(question=question, answer=answer, trajectory=trajectory)
        output.update(
            call_chat_completion(
                base_url=base_url,
                api_key=api_key,
                model=model,
                prompt=prompt,
                timeout=timeout,
                retries=retries,
            )
        )
    except Exception as exc:
        # 单条样本异常不应中断整批任务。
        output.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return output


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    ok_results = [item for item in results if item.get("ok")]
    summary: dict[str, Any] = {
        "total": len(results),
        "success": len(ok_results),
        "failed": len(results) - len(ok_results),
    }
    if not ok_results:
        return summary

    verdict_counts: dict[str, int] = {}
    overall_scores: list[float] = []
    dimension_sums = {key: 0.0 for key in DIMENSION_KEYS}

    for item in ok_results:
        judge = item.get("judge", {})
        verdict = str(judge.get("verdict", "unknown"))
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
        overall_scores.append(_to_float(judge.get("overall_score", 0)))
        dims = judge.get("dimension_scores", {}) or {}
        for key in DIMENSION_KEYS:
            dimension_sums[key] += _to_float(dims.get(key, 0))

    summary["overall_avg"] = round(sum(overall_scores) / len(overall_scores), 4)
    summary["verdict_distribution"] = verdict_counts
    summary["dimension_avg"] = {
        key: round(value / len(ok_results), 4) for key, value in dimension_sums.items()
    }
    return summary


def export_filtered(
    input_rows: list[dict[str, Any]],
    judged_results: list[dict[str, Any]],
    output_path: Path,
    keep_verdicts: set[str],
) -> int:
    """按输入数据的顺序导出 verdict 在 keep_verdicts 中的样本。"""
    keep_ids = {
        str(item.get("id"))
        for item in judged_results
        if item.get("ok") and str(item.get("judge", {}).get("verdict", "")) in keep_verdicts
    }
    kept_rows = [row for row in input_rows if get_sample_id(row) in keep_ids]
    write_jsonl(output_path, kept_rows)
    return len(kept_rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LLM-as-Judge for cleaned travel Agent training data."
    )
    parser.add_argument(
        "--input",
        default="data/clean/test_clean_openai_toolcalls.jsonl",
        help="Input cleaned jsonl path.",
    )
    parser.add_argument(
        "--output",
        default="data/clean/test_clean_judged_full.jsonl",
        help="Per-sample judged jsonl output.",
    )
    parser.add_argument(
        "--judged-input",
        default="",
        help="Reuse an existing per-sample judged jsonl instead of calling the judge model.",
    )
    parser.add_argument(
        "--summary-output",
        default="data/clean/test_clean_judged_summary.json",
        help="Summary json output.",
    )
    parser.add_argument(
        "--filtered-output",
        default="data/clean/test_clean_judged_filtered.jsonl",
        help="Filtered data output path.",
    )
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--model", default=os.getenv("JUDGE_MODEL_ID", ""))
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Judge first N samples only. 0 means all.",
    )
    parser.add_argument(
        "--keep-verdicts",
        default="pass,borderline",
        help="Comma-separated verdicts to keep in filtered output.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    rows = load_jsonl(input_path)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    if args.judged_input:
        results = load_jsonl(Path(args.judged_input))
        print(f"Reusing {len(results)} judged results from {args.judged_input}")
    else:
        if not args.base_url:
            raise ValueError("Missing --base-url or OPENAI_BASE_URL.")
        if not args.api_key:
            raise ValueError("Missing --api-key or OPENAI_API_KEY.")
        if not args.model:
            raise ValueError("Missing --model or JUDGE_MODEL_ID.")

        results = []
        with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as executor:
            futures = [
                executor.submit(
                    judge_one,
                    row,
                    args.base_url,
                    args.api_key,
                    args.model,
                    args.timeout,
                    args.retries,
                )
                for row in rows
            ]
            for idx, future in enumerate(as_completed(futures), start=1):
                results.append(future.result())
                if idx % 20 == 0 or idx == len(futures):
                    print(f"Progress: {idx}/{len(futures)}")
        write_jsonl(Path(args.output), results)

    filtered_path = Path(args.filtered_output)
    summary = summarize_results(results)
    keep_verdicts = {item.strip() for item in args.keep_verdicts.split(",") if item.strip()}
    summary["filtered_kept"] = export_filtered(rows, results, filtered_path, keep_verdicts)
    summary["filtered_output"] = str(filtered_path)

    summary_path = Path(args.summary_output)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
