"""第一级：轨迹蒸馏。

用 AGENT_MODEL_ID 指定的教师模型 + harness/tools 中的工具跑多轮 ReAct，
每个问题保存一条完整轨迹到 saved/<phase>/<qid>.json，供 data/simple_filter.py 清洗。

用法（在仓库根目录执行）：
    # 单条问题冒烟测试
    python data/data_distill.py --question "去重庆旅游预算有限，想规划一条经济路线，洪崖洞和长江索道都要包含，怎么安排？"
    # 批量生成（默认处理 data/seed/train_expansion.jsonl 与 data/seed/test.jsonl）
    python data/data_distill.py --inputs data/seed/train_expansion.jsonl data/seed/test.jsonl
"""

import argparse
import hashlib
import json
import os
import sys
import time
import asyncio
import datetime
from pathlib import Path

import json_repair
from dotenv import load_dotenv
from pydantic import BaseModel
from qwen_agent.agents.fncall_agent import FnCallAgent
from qwen_agent.llm.schema import Message

from transformers import AutoTokenizer
from transformers import PreTrainedTokenizerFast
from openai import AsyncOpenAI

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "harness"))

from utils import logging as agent_logging  # noqa: E402
from tools.tool_web_search import WebSearch
from tools.tool_visit import Visit
from tools.tool_weather import WeatherSearch
from tools.tool_transport import FlightsSearch 
from tools.tool_train_ticket import TrainTicketsSearch
from tools.tool_route_planning import RoutePlanning
from tools.tool_poi_search import POISearch
from tools.tool_around_search import AroundSearch
from prompt import AGENTIC_SYSTEM_PROMPT  # noqa: E402

DEFAULT_TOKENIZER_PATH = str(REPO_ROOT / "pretrained/Qwen/Qwen3-4B-Instruct-2507")


# 初始化logger
logger = agent_logging.get_logger(__name__)

# 加载环境变量
load_dotenv(override=True)


def today_date():
    return datetime.date.today().strftime("%Y-%m-%d")


class MultiTurnReactAgent(FnCallAgent):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerFast | str = None,
        max_tokens_per_turn: int = 10000,
        max_llm_calls_per_run: int = 50,
        max_total_tokens: int = 204800,
    ):

        if not tokenizer:
            self.tokenizer = AutoTokenizer.from_pretrained(DEFAULT_TOKENIZER_PATH)
        elif isinstance(tokenizer, str):
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer)
        else:
            self.tokenizer =  tokenizer

        self.max_tokens_per_turn = max_tokens_per_turn
        self.max_llm_calls_per_run = max_llm_calls_per_run
        self.max_total_tokens = max_total_tokens
        self.max_total_tokens_before_finishing = int(max_total_tokens * 0.8)
        self.tool_class = [
            Visit(),
            WebSearch(),
            WeatherSearch(),
            FlightsSearch(),
            TrainTicketsSearch(),
            RoutePlanning(),
            POISearch(),
            AroundSearch()
        ]
        self.tool_map = {tool.name: tool for tool in self.tool_class}
        self.tools = []
        for tool_name in self.tool_map:
            tool = self.tool_map[tool_name]
            self.tools.append({
                "type": "function",
                "function": tool.function
            })

    def count_tokens(self, messages):
        message_strs = []
        for msg in messages:
            if isinstance(msg, BaseModel):
                msg = msg.model_dump()
                assert "role" in msg and "content" in msg
            message_strs.append(
                f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
            )
        message_strs.append("<|im_start|>assistant\n")
        prompt_token_ids = self.tokenizer.encode("".join(message_strs))
        return len(prompt_token_ids)

    async def call_server(
        self, client: AsyncOpenAI, messages: list[dict], max_attempts: int = 2
    ) -> str:
        attempts = 0
        last_exc: Exception | None = None
        while attempts < max_attempts:
            attempts += 1
            try:
                completion = await client.chat.completions.create(
                    model=os.environ["AGENT_MODEL_ID"],
                    messages=messages,
                    tools=self.tools,
                    extra_body={
                        "reasoning_split": True,
                        "enable_thinking":True
                    },
                    max_completion_tokens=self.max_tokens_per_turn,
                )
                message = completion.choices[0].message
                assert message, "Error: LLM response is empty."
                return completion, message
            except Exception as e:
                last_exc = e
                logger.warning(
                    f"{type(e).__name__} during LLM call_server at attempt {attempts}/{max_attempts}: {e}"
                )
                await asyncio.sleep(1)
        raise RuntimeError(
            f"Failed to get response from LLM after {max_attempts} attempts: {last_exc}"
        )

    async def run_agent(
        self, data, client: AsyncOpenAI, save_path: str | None = None
    ) -> list[list[Message]]:
        start_time = time.time()

        question = data["question"]
        # 优先使用种子数据自带的 id（与 data/final、data/clean 中的 id 一致），兼容旧字段 qid；
        # 都没有时用问题文本的 md5 作为 id。
        qid = data.get("id") or data.get("qid") or hashlib.md5(question.encode("utf-8")).hexdigest()
        answer = data.get("answer", "")

        system_prompt = AGENTIC_SYSTEM_PROMPT 
        cur_date = today_date()
        system_prompt = system_prompt.replace("__CURRENT_DATE__", str(cur_date))
        system_prompt = system_prompt.replace("__MAX_TOOL_CALL__", str(self.max_llm_calls_per_run))
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        completions = []
        stats = dict(
            turns=0
        )

        round = 0
        num_llm_calls_available = self.max_llm_calls_per_run
        # 1. react 最大LLM调用次数，即交互轮数限制。
        while num_llm_calls_available > 0:
            # Check whether time is reached.
            # 2. 单次react Run的时间限制，样本直接丢掉（未save）。
            if time.time() - start_time > 10 * 60:  # 10 minutes in seconds.
                prediction = "No answer found after 10mins"
                termination = "No answer found after 10mins"
                result = {
                    "question": question,
                    "answer": answer,
                    "messages": messages,
                    "prediction": prediction,
                    "termination": termination,
                    "completions": completions,
                    "stats": stats,
                }
                return result

            round += 1
            num_llm_calls_available -= 1
            stats["turns"] += 1

            # LLM 调用。
            completion, message = await self.call_server(client, messages)
            messages.append(message)
            completions.append(completion)
            content = message.content or ""

            # 打印response
            if content:
                logger.info(f"[ASSISTANT] LLM response: {content}")

            if message.tool_calls:
                try:
                    tool_calls = [
                        {
                            "id": item.id,
                            "name": item.function.name,
                            "arguments": json.loads(item.function.arguments)
                        } for item in message.tool_calls
                    ]
                except Exception:
                    try:
                        tool_calls = [
                            {
                                "id": item.id,
                                "name": item.function.name,
                                "arguments": json_repair.loads(item.function.arguments)
                            } for item in message.tool_calls
                        ]
                    except Exception:
                        tool_calls = []
                        logger.warning(f"Parse tool_calls {message.tool_calls} failed")
                tasks = [self.custom_call_tool(tool_call) for tool_call in tool_calls]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                # 处理异常情况
                for tool_call, result in zip(tool_calls, results):
                    if isinstance(result, Exception):
                        # role=tool 的内容不加 <tool_response> 标签，由 chat template 负责包裹。
                        result = (
                            f"Fetch {tool_call} response failed: "
                            f"{type(result).__name__}: {result}"
                        )

                    logger.info(f"[Tool] execute function call: {tool_call}")
                    messages.append({"role": "tool", "tool_call_id": tool_call["id"], "content": result})

                    tool_name = tool_call["name"]
                    if tool_name not in stats:
                        stats[tool_name] = 0
                    stats[tool_name] += 1

            # 成功的样本。
            if content and "<answer>" in content and "</answer>" in content:
                termination = "answer"
                break

            if num_llm_calls_available <= 0 and "<answer>" not in content:
                messages.append(
                    {
                        "role": "user",
                        "content": "Sorry, the number of llm calls exceeds the limit. You should stop making tool calls and, "
                        "based on all the information above, think again and provide what you consider the most likely answer "
                        "in the following format:<think>your final thinking</think>\n<answer>your answer</answer>",
                    }
                )

            max_tokens = self.max_total_tokens_before_finishing
            token_count = self.count_tokens(messages)
            logger.debug(
                f"QID {qid} Round: {round}, token count: {token_count}"
            )

            # 3. 当前上下文超出限制，依旧无法成功完成，样本丢弃（未save）。
            if token_count > max_tokens:
                logger.debug(
                    f"QID {qid} Token quantity exceeds the limit: {token_count} > {max_tokens}"
                )
                messages.append(
                    {
                        "role": "user",
                        "content": "You have now reached the maximum context length you can handle. "
                        "You should stop making tool calls and, based on all the information above, "
                        "think again and provide what you consider the most likely answer in the following format:"
                        "<think>your final thinking</think>\n<answer>your answer</answer>",
                    }
                )
                completion, message = await self.call_server(client, messages)
                completions.append(completion)
                content = message.content or ""
                messages.append(message)
                if "<answer>" in content and "</answer>" in content:
                    prediction = content.split("<answer>")[1].split("</answer>")[0]
                    termination = "generate an answer as token limit reached"
                else:
                    prediction = content
                    termination = (
                        "format error: generate an answer as token limit reached"
                    )
                result = {
                    "question": question,
                    "answer": answer,
                    "messages": messages,
                    "prediction": prediction,
                    "termination": termination,
                    "completions": completions,
                    "stats": stats,
                }
                token_count = self.count_tokens(messages)
                if token_count > self.max_total_tokens:
                    logger.warning(
                        f"Warning: total token count {token_count} exceeds the hard limit {self.max_total_tokens}."
                    )
                return result

        # 保存成功的轨迹。
        if "<answer>" in content:
            prediction = content.split("<answer>")[1].split("</answer>")[0]
            termination = "answer"
        else:
            prediction = "No answer found."
            termination = "answer not found"
            if num_llm_calls_available == 0:
                termination = "exceed available llm calls"
        result = {
            "question": question,
            "answer": answer,
            "messages": [
                m.model_dump() if isinstance(m, BaseModel) else m for m in messages
            ],
            "prediction": prediction,
            "termination": termination,
            "completions": completions,  # final completion
            "stats": stats,
        }
        if save_path:
            to_dump = dict(**result)
            to_dump.pop("completions")
            os.makedirs(save_path, exist_ok=True)
            save_path = f"{save_path}/{qid}.json"
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(to_dump, f, ensure_ascii=False, indent=4)
            logger.debug(f"Result dumped to {save_path}")

        return result

    async def custom_call_tool(self, tool_call: dict, **kwargs):
        tool_name = tool_call["name"]
        tool_args = tool_call.get("arguments", {})
        if tool_name in self.tool_map:
            raw_result = await self.tool_map[tool_name].call(tool_args, **kwargs)
            result = raw_result
            return result
        else:
            return f"Error: Tool {tool_name} not found"


    async def make_trajectory(
        self,
        data: dict[str, str] | list[dict],
        client: AsyncOpenAI,
        save_path: str | None = None 
    ) -> dict:
        if isinstance(data, dict):
            return await self.run_agent(data, client, save_path=save_path)
        elif isinstance(data, list):
            for item in data:
                try:
                    await self.run_agent(item, client, save_path=save_path)
                except Exception as e:
                    logger.warning(
                        f"rollout question: {item['question']} failed: {type(e).__name__}: {e}"
                    )
        return None


async def arun_episode(data, save_path: str | None = None, tokenizer: str | None = None):
        agent = MultiTurnReactAgent(tokenizer=tokenizer)
        client = AsyncOpenAI(
            base_url=os.environ.get("AGENT_BASE_URL"),
            api_key=os.environ.get("AGENT_API_KEY")
        )
        # Collect single trajectory
        result = await agent.make_trajectory(
            data=data,
            client=client,
            save_path=save_path
        )
        return result

def main() -> None:
    parser = argparse.ArgumentParser(description="Distill travel-agent trajectories with a teacher model.")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=["data/seed/train_expansion.jsonl", "data/seed/test.jsonl"],
        help="Seed question jsonl files, each line contains `question` (and optional `qid`).",
    )
    parser.add_argument("--save-root", default="saved", help="Trajectories go to <save-root>/<input stem>/.")
    parser.add_argument("--question", default="", help="Run a single question for smoke testing.")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER_PATH, help="Tokenizer used for token counting.")
    args = parser.parse_args()

    if args.question:
        result = asyncio.run(
            arun_episode(
                {"question": args.question},
                str(Path(args.save_root) / "unit"),
                tokenizer=args.tokenizer,
            )
        )
        print(json.dumps({k: result[k] for k in ("termination", "prediction", "stats")}, ensure_ascii=False, indent=2))
        return

    for input_path in args.inputs:
        start = time.time()
        with open(input_path, encoding="utf-8") as fd:
            data = [json.loads(line) for line in fd if line.strip()]
        save_path = str(Path(args.save_root) / Path(input_path).stem)
        asyncio.run(arun_episode(data, save_path, tokenizer=args.tokenizer))
        print(f"{input_path} rollout cost: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
