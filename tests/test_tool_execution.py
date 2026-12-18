"""harness/run_react.py 中推理与 RL 调度器共用的工具执行逻辑：用假工具目录测试，不调用任何外部 API。"""

import asyncio
import textwrap

import pytest

FAKE_TOOLS = {
    "tool_weather.py": """
        class WeatherSearch:
            async def call(self, params):
                return f"{params['city']}：晴"
    """,
    "tool_poi_search.py": """
        class POISearch:
            async def call(self, params):
                return "location: 116.397128,39.916527"
    """,
    "tool_route_planning.py": """
        class RoutePlanning:
            async def call(self, params):
                if "," not in params["origin"]:
                    return "INVALID_PARAMS"
                return f"route {params['origin']} -> {params['destination']}"
    """,
    "tool_around_search.py": """
        class AroundSearch:
            async def call(self, params):
                raise ValueError("boom")
    """,
}


@pytest.fixture()
def tools_dir(tmp_path):
    for name, code in FAKE_TOOLS.items():
        (tmp_path / name).write_text(textwrap.dedent(code), encoding="utf-8")
    return str(tmp_path)


def _run(run_react, tools_dir, fn, args, **kw):
    return asyncio.run(run_react.execute_tool_call(tools_dir, fn, args, **kw))


def test_successful_call(run_react, tools_dir):
    assert _run(run_react, tools_dir, "weather_search", {"city": "杭州"}) == "杭州：晴"


def test_errors_become_tool_error_text(run_react, tools_dir):
    assert _run(run_react, tools_dir, None, {}) == "TOOL_ERROR: missing function name"
    assert _run(run_react, tools_dir, "no_such_tool", {}) == "TOOL_ERROR: unsupported tool `no_such_tool`"
    assert _run(run_react, tools_dir, "around_search", {}) == "TOOL_ERROR: ValueError: boom"
    # 工具文件缺失（目录配置错误）
    assert _run(run_react, tools_dir, "visit", {}).startswith("TOOL_ERROR: failed to load tool `visit`")


def test_route_poi_retry_switch(run_react, tools_dir):
    args = {"origin": "天安门", "destination": "故宫"}
    assert _run(run_react, tools_dir, "route_planning", args) == "INVALID_PARAMS"
    retried = _run(run_react, tools_dir, "route_planning", args, route_poi_retry=True)
    assert retried == "route 116.397128,39.916527 -> 116.397128,39.916527"


def test_truncate_tool_result(run_react):
    assert run_react.truncate_tool_result("abc", 5) == "abc"
    assert run_react.truncate_tool_result("abcdefgh", 5) == "abcde\n...[truncated 3 chars]"


def test_scheduler_uses_shared_execution(scheduler_plugin, run_react, tools_dir, monkeypatch):
    monkeypatch.setenv("TOOL_LOOP_TOOLS_DIR", tools_dir)
    monkeypatch.setenv("TOOL_LOOP_TOOL_RESPONSE_MAX_CHARS", "10")
    scheduler = scheduler_plugin.TravelToolLoopScheduler(max_turns=13)
    assert scheduler.route_poi_retry is True  # RL rollout 默认开启，与发布结果的实验设置一致

    calls = [
        {"name": "route_planning", "arguments": {"origin": "天安门", "destination": "故宫"}},
        {"name": "around_search", "arguments": {}},
        {"arguments": {}},
    ]
    out = asyncio.run(scheduler._execute_tool_calls(calls, sample_idx="s0", turn=1))
    contents = [m["content"] for m in out["tool_messages"]]
    assert contents[0] == run_react.truncate_tool_result("route 116.397128,39.916527 -> 116.397128,39.916527", 10)
    assert contents[1] == run_react.truncate_tool_result("TOOL_ERROR: ValueError: boom", 10)
    assert contents[2] == run_react.truncate_tool_result("TOOL_ERROR: missing function name", 10)
    assert (out["valid_tool_calls"], out["total_tool_calls"]) == (2, 3)
    assert [m["tool_call_id"] for m in out["tool_messages"]] == ["call_s0_1_1", "call_s0_1_2", "call_s0_1_3"]
