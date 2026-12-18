"""GRPO 规则奖励（rl/plugins/tooluse_reward_parser_aligned.py）：格式正确的轨迹得分应高于格式错误的轨迹。"""

import json

TOOLS = '<tools>\n{"type": "function", "function": {"name": "weather_search", "parameters": {}}}\n</tools>'


def _messages(*assistant_turns):
    msgs = [{"role": "system", "content": TOOLS}, {"role": "user", "content": "杭州明天天气怎么样？"}]
    for turn in assistant_turns:
        msgs.append({"role": "assistant", "content": turn})
        msgs.append({"role": "tool", "content": "晴，25℃"})
    return msgs[:-1]


CALL = "<tool_call>\n" + json.dumps({"name": "weather_search", "arguments": {"city": "杭州"}}, ensure_ascii=False) + "\n</tool_call>"
ANSWER = "<answer>\n杭州明天晴，最高 25℃，适合出行。\n</answer>"


def _score(cls, msgs):
    return cls()(completions=[msgs[-1]["content"]], messages=[msgs])[0]


def test_answer_tag_reward(reward_plugin):
    cls = reward_plugin.ParserAlignedAnswerTagReward
    assert _score(cls, _messages(CALL, ANSWER)) == 0.3
    assert _score(cls, _messages(CALL, "没有 answer 标签")) == -1.0
    assert _score(cls, _messages(CALL, CALL)) == -1.0
    assert _score(cls, _messages(CALL, ANSWER + "\n多余内容")) == -0.2


def test_process_reward_prefers_tool_use(reward_plugin):
    cls = reward_plugin.ParserAlignedProcessReward
    with_tool = _score(cls, _messages(CALL, ANSWER))
    without_tool = _score(cls, _messages(ANSWER))
    malformed = _score(cls, _messages('<tool_call>{"name": </tool_call>', ANSWER))
    assert with_tool > without_tool > malformed


def test_efficiency_reward_penalizes_duplicate_calls(reward_plugin):
    cls = reward_plugin.ParserAlignedToolEfficiencyReward
    assert _score(cls, _messages(CALL, ANSWER)) > _score(cls, _messages(CALL, CALL, CALL, ANSWER))


def test_allowed_tool_names_from_system_prompt(reward_plugin):
    assert reward_plugin._extract_allowed_tool_names(TOOLS) == {"weather_search"}


STRING_ARGS_CALL = "<tool_call>\n" + json.dumps(
    {"name": "weather_search", "arguments": json.dumps({"city": "杭州"}, ensure_ascii=False)}, ensure_ascii=False
) + "\n</tool_call>"


def test_canonical_check_uses_raw_json(reward_plugin):
    is_canonical = reward_plugin._is_canonical_tool_call_payload
    assert is_canonical(CALL)
    # arguments 为 JSON 字符串：parse_tool_calls 会解析成 dict，但不是训练数据的规范格式
    assert not is_canonical(STRING_ARGS_CALL)
    # 需要 json_repair 才能解析的 JSON
    assert not is_canonical('<tool_call>\n{"name": "weather_search", "arguments": {"city": "杭州",}}\n</tool_call>')
    # 多余字段
    assert not is_canonical('<tool_call>\n{"name": "weather_search", "arguments": {}, "type": "function"}\n</tool_call>')


def test_string_arguments_are_penalized(reward_plugin):
    for cls in (reward_plugin.ParserAlignedToolSchemaReward, reward_plugin.ParserAlignedProcessReward):
        assert _score(cls, _messages(CALL, ANSWER)) > _score(cls, _messages(STRING_ARGS_CALL, ANSWER))
