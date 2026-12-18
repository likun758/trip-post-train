"""第四级：切分最终数据集。

输入：
- 训练池：quality_filter.py 过滤后的训练数据（默认 data/clean/train_clean_judged_filtered.jsonl）
- 测试池：format_filter.py 转换后的测试数据（默认 data/clean/test_clean_openai_toolcalls.jsonl）

输出（--output-dir，默认 data/final）：
- rl.jsonl          训练池中随机抽取 --rl-size 条，用于 RL。只保留 system + user 两条消息作为 prompt：
                    swift GRPO 只会去掉最后一条 assistant 消息，若保留完整轨迹，
                    中间的工具调用与工具结果会被当作 prompt 喂给模型，RL 就学不到工具调用。
- rl_gold.jsonl     与 rl.jsonl 同 id 同序的完整轨迹，供奖励函数读取参考答案
                    （ANSWER_JUDGE_GOLD_DATASET_PATH 指向它）。
- sft.jsonl         训练池其余样本，用于 SFT
- sft_train.jsonl   sft 中除验证集外的样本
- sft_val.jsonl     sft 中随机抽取 --val-size 条作为验证集
- test_final.jsonl  测试集
- split_report.json 切分统计

两种模式：
1. 随机切分（默认）：按 --seed 打乱训练池后切分，结果可复现。
2. 复用已有切分（--reuse-split DIR）：从 DIR 下已有的同名文件读取 id 列表，
   保持每个切分的样本成员与顺序不变，只用训练池 / 测试池中的新内容替换。
   适用于修改了格式转换逻辑、需要在不改变切分的前提下重新生成数据的场景。

用法（在仓库根目录执行）：
    python data/split_dataset.py --rl-size 200 --val-size 31 --seed 42
    python data/split_dataset.py --reuse-split /path/to/old/final
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any

SPLIT_FILES = {
    "sft_train": "sft_train.jsonl",
    "sft_val": "sft_val.jsonl",
    "rl": "rl.jsonl",
    "test_final": "test_final.jsonl",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def index_by_id(rows: list[dict[str, Any]], name: str) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = row.get("id")
        if sample_id is None:
            raise ValueError(f"{name}: found a row without `id`.")
        if sample_id in index:
            raise ValueError(f"{name}: duplicated id {sample_id}.")
        index[sample_id] = row
    return index


def to_prompt_only(row: dict[str, Any]) -> dict[str, Any]:
    """只保留开头的 system 与第一条 user 消息。"""
    prompt: list[dict[str, Any]] = []
    for msg in row.get("conversations", []):
        role = msg.get("role")
        if role == "system" and not prompt:
            prompt.append({"role": "system", "content": msg["content"]})
        elif role == "user":
            prompt.append({"role": "user", "content": msg["content"]})
            break
    if not prompt or prompt[-1]["role"] != "user":
        raise ValueError(f"row {row.get('id')}: no user message found")
    return {"id": row["id"], "conversations": prompt}


def random_split(
    train_pool: list[dict[str, Any]],
    test_pool: list[dict[str, Any]],
    rl_size: int,
    val_size: int,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    if rl_size + val_size > len(train_pool):
        raise ValueError(
            f"rl_size({rl_size}) + val_size({val_size}) > train pool size({len(train_pool)})"
        )
    rows = list(train_pool)
    random.Random(seed).shuffle(rows)
    rl = rows[:rl_size]
    sft = rows[rl_size:]
    return {
        "rl": rl,
        "sft_val": sft[:val_size],
        "sft_train": sft[val_size:],
        "test_final": list(test_pool),
    }


def reuse_split(
    train_index: dict[str, dict[str, Any]],
    test_index: dict[str, dict[str, Any]],
    reference_dir: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[str]]]:
    splits: dict[str, list[dict[str, Any]]] = {}
    missing: dict[str, list[str]] = {}
    for split, filename in SPLIT_FILES.items():
        ref_path = reference_dir / filename
        if not ref_path.exists():
            raise FileNotFoundError(f"Reference split not found: {ref_path}")
        pool = test_index if split == "test_final" else train_index
        ids = [row["id"] for row in load_jsonl(ref_path)]
        splits[split] = [pool[i] for i in ids if i in pool]
        missing[split] = [i for i in ids if i not in pool]
    return splits, missing


def main() -> None:
    parser = argparse.ArgumentParser(description="Split cleaned data into SFT / RL / test sets.")
    parser.add_argument("--train-input", default="data/clean/train_clean_judged_filtered.jsonl")
    parser.add_argument("--test-input", default="data/clean/test_clean_openai_toolcalls.jsonl")
    parser.add_argument("--output-dir", default="data/final")
    parser.add_argument("--rl-size", type=int, default=200)
    parser.add_argument("--val-size", type=int, default=31)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--reuse-split",
        default="",
        help="Directory containing existing split files whose ids (and order) should be reused.",
    )
    args = parser.parse_args()

    train_pool = load_jsonl(Path(args.train_input))
    test_pool = load_jsonl(Path(args.test_input))
    train_index = index_by_id(train_pool, "train pool")
    test_index = index_by_id(test_pool, "test pool")

    missing: dict[str, list[str]] = {}
    if args.reuse_split:
        splits, missing = reuse_split(train_index, test_index, Path(args.reuse_split))
    else:
        splits = random_split(train_pool, test_pool, args.rl_size, args.val_size, args.seed)
    splits["sft"] = splits["sft_train"] + splits["sft_val"]

    # 防止数据泄漏：各切分之间不应有重叠。
    id_sets = {name: {row["id"] for row in rows} for name, rows in splits.items()}
    overlaps = {
        f"{a}&{b}": len(id_sets[a] & id_sets[b])
        for a, b in [
            ("sft_train", "sft_val"),
            ("sft", "rl"),
            ("sft", "test_final"),
            ("rl", "test_final"),
        ]
    }
    if any(overlaps.values()):
        raise ValueError(f"Overlapping ids between splits: {overlaps}")

    output_dir = Path(args.output_dir)
    for name in ["sft", "sft_train", "sft_val", "test_final"]:
        write_jsonl(output_dir / f"{name}.jsonl", splits[name])
    write_jsonl(output_dir / "rl.jsonl", [to_prompt_only(row) for row in splits["rl"]])
    write_jsonl(output_dir / "rl_gold.jsonl", splits["rl"])

    used_train = id_sets["sft"] | id_sets["rl"]
    report = {
        "mode": "reuse" if args.reuse_split else "random",
        "seed": None if args.reuse_split else args.seed,
        "reuse_split": Path(args.reuse_split).name if args.reuse_split else None,
        "train_input": args.train_input,
        "test_input": args.test_input,
        "train_pool_size": len(train_pool),
        "test_pool_size": len(test_pool),
        "unused_train_pool": len(set(train_index) - used_train),
        "sizes": {name: len(rows) for name, rows in splits.items()},
        "missing_ids": {k: len(v) for k, v in missing.items()},
        "overlaps": overlaps,
    }
    with (output_dir / "split_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
