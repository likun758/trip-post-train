"""测试公共配置：不需要 GPU、模型权重和任何 API key。

- 把 harness/ 与 data/ 加入 sys.path，与脚本在仓库根目录运行时的导入方式一致；
- 用桩模块代替 ms-swift 的 ``swift.rewards``，使 RL 奖励插件可以在未安装 ms-swift 时导入。
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for sub in ("harness", "data"):
    path = str(REPO_ROOT / sub)
    if path not in sys.path:
        sys.path.insert(0, path)


def _install_swift_stub() -> None:
    if "swift.rewards" in sys.modules:
        return
    swift = types.ModuleType("swift")
    rewards = types.ModuleType("swift.rewards")

    class ORM:  # 与 swift.rewards.ORM 的构造签名一致
        def __init__(self, args=None, **kwargs):
            self.args = args

    rewards.ORM = ORM
    rewards.orms = {}
    swift.rewards = rewards
    sys.modules["swift"] = swift
    sys.modules["swift.rewards"] = rewards


def load_module(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def run_react():
    return load_module("run_react_under_test", "harness/run_react.py")


def _install_swift_rollout_stub() -> None:
    _install_swift_stub()
    if "swift.rollout" in sys.modules:
        return
    rollout = types.ModuleType("swift.rollout")

    class MultiTurnScheduler:  # 只保留调度器用到的属性
        def __init__(self, *args, max_turns=None, **kwargs):
            self.max_turns = max_turns

    rollout.MultiTurnScheduler = MultiTurnScheduler
    rollout.multi_turns = {}
    sys.modules["swift"].rollout = rollout
    sys.modules["swift.rollout"] = rollout


@pytest.fixture()
def scheduler_plugin(monkeypatch, tmp_path):
    """加载 RL 多轮调度器；validate_tools 在测试中不检查真实工具。"""
    _install_swift_rollout_stub()
    module = load_module("scheduler_plugin_under_test", "rl/plugins/tooluse_multi_turn_scheduler.py")
    monkeypatch.setattr(module, "validate_tools", lambda tools_dir: None)
    return module


@pytest.fixture(scope="session")
def reward_plugin():
    _install_swift_stub()
    return load_module("reward_plugin_under_test", "rl/plugins/tooluse_reward_parser_aligned.py")
