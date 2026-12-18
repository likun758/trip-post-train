"""tool_call / answer 解析：推理（run_react）、数据清洗（format_filter）、评测统计（eval_stats）共用的格式约定。"""

import json

import eval_stats
import format_filter


def _call(name, **arguments):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n</tool_call>"


def test_parse_single_tool_call(run_react):
    text = "<think>先查天气</think>\n" + _call("weather_search", city="杭州")
    assert run_react.parse_tool_calls(text) == [{"name": "weather_search", "arguments": {"city": "杭州"}}]


def test_parse_multiple_tool_calls(run_react):
    text = _call("poi_search", keywords="西湖", city="杭州") + "\n" + _call("weather_search", city="杭州")
    names = [c["name"] for c in run_react.parse_tool_calls(text)]
    assert names == ["poi_search", "weather_search"]


def test_no_tool_call_in_plain_answer(run_react):
    text = "<think>信息足够</think>\n<answer>\n推荐乘坐高铁。\n</answer>"
    assert run_react.parse_tool_calls(text) == []
    assert run_react.has_final_answer(text)
    assert run_react.extract_answer_text(text).strip() == "推荐乘坐高铁。"


def test_format_filter_normalizes_openai_style_call():
    call = {"type": "function", "function": {"name": "search", "arguments": '{"query": ["成都 美食"]}'}}
    assert format_filter.normalize_tool_call(call) == {"name": "search", "arguments": {"query": ["成都 美食"]}}


def test_format_filter_rejects_call_without_name():
    assert format_filter.normalize_tool_call({"arguments": {"city": "北京"}}) is None


def test_format_filter_parses_list_block_and_counts_failures():
    content = (
        '<tool_call>[{"name": "a", "arguments": {}}, {"name": "b", "arguments": {}}]</tool_call>'
        "<tool_call>调用天气工具</tool_call>"
    )
    calls, failed = format_filter.parse_tag_tool_calls(content)
    assert [c["name"] for c in calls] == ["a", "b"]
    assert failed == 1


def test_format_filter_strips_nested_tool_response():
    wrapped = "<tool_response>\n<tool_response>晴，25℃</tool_response>\n</tool_response>"
    assert format_filter.clean_tool_content(wrapped) == "晴，25℃"


def test_format_filter_row_rules():
    good = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": _call("weather_search", city="杭州")},
        {"role": "tool", "content": "晴"},
        {"role": "assistant", "content": "<answer>\n晴天\n</answer>"},
    ]
    assert format_filter.should_filter_row(good, "all", format_filter.DEFAULT_FAIL_PATTERNS)[0] is False

    empty_answer = good[:-1] + [{"role": "assistant", "content": "<answer> </answer>"}]
    assert format_filter.has_invalid_final_answer(empty_answer)

    failed_tool = good[:2] + [{"role": "tool", "content": "Failed to read page."}] + good[3:]
    assert format_filter.should_filter_row(failed_tool, "all", format_filter.DEFAULT_FAIL_PATTERNS)[0]
    assert not format_filter.should_filter_row(failed_tool, "empty_only", format_filter.DEFAULT_FAIL_PATTERNS)[0]


def test_eval_stats_counts_tools_and_failures():
    rows = [
        {
            "status": "answer",
            "has_answer_tag": True,
            "turns": 2,
            "tool_calls": 1,
            "messages": [
                {"role": "assistant", "content": _call("weather_search", city="杭州")},
                {"role": "tool", "content": "TOOL_ERROR: TimeoutError: read timeout"},
                {"role": "assistant", "content": "<answer>x</answer>"},
            ],
        },
        {"status": "max_turns", "messages": [{"role": "assistant", "content": "没有调用工具"}]},
    ]
    stats = eval_stats.compute_stats(rows)
    assert stats["samples"] == 2
    assert stats["answer_rate"] == 0.5
    assert stats["no_tool_rate"] == 0.5
    assert stats["tool_usage"] == {"weather_search": 1}
    assert stats["tool_response_fail_rate"] == 1.0
    assert list(stats["tool_failures"]) == ["TOOL_ERROR: TimeoutError"]


def test_list_payload_keeps_call_without_arguments(run_react):
    text = '<tool_call>[{"name": "weather_search"}]</tool_call>'
    assert run_react.parse_tool_calls(text) == [{"name": "weather_search", "arguments": {}}]


def test_single_call_without_arguments_is_kept(run_react):
    assert run_react.parse_tool_calls('<tool_call>{"name": "weather_search"}</tool_call>') == [
        {"name": "weather_search", "arguments": {}}
    ]
