r"""SFT 训练曲线：读取 swift sft 的 logging.jsonl，画 loss / eval_loss / token_acc / lr / grad_norm。

用法（在仓库根目录执行）：
    python sft/analysis/plot_training.py \
        --log saved/output/qwen3_4b_sft/vX-xxx/logging.jsonl \
        --out-dir sft/results/training
输出：
    <out-dir>/sft_training.png     训练曲线（2x3）
    <out-dir>/logging.jsonl        去掉本地路径等字段后的日志副本（可提交）
    <out-dir>/training_summary.json 关键数值（最优 eval_loss、最终 loss 等）
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 含本地路径或冗余的字段，不写入可提交的日志副本
DROP_KEYS = {"log_history", "last_model_checkpoint", "best_model_checkpoint"}
ABS_PATH_RE = re.compile(r"(^|[\s'\"])(/root/|/home/|/Users/|/mnt/|/data/)")


def load_log(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fd:
        return [json.loads(line) for line in fd if line.strip()]


def sanitize(row: dict) -> dict:
    return {
        k: v for k, v in row.items()
        if k not in DROP_KEYS and not (isinstance(v, str) and ABS_PATH_RE.search(v))
    }


def step_of(row: dict) -> int | None:
    gs = row.get("global_step/max_steps")
    if isinstance(gs, str) and "/" in gs:
        return int(gs.split("/")[0])
    return None


def series(rows: list[dict], key: str) -> tuple[list[int], list[float]]:
    xs, ys = [], []
    for r in rows:
        step = step_of(r)
        if step is not None and isinstance(r.get(key), (int, float)):
            xs.append(step)
            ys.append(float(r[key]))
    return xs, ys


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot swift sft logging.jsonl")
    parser.add_argument("--log", required=True, help="swift sft 输出目录下的 logging.jsonl")
    parser.add_argument("--out-dir", default="sft/results/training")
    parser.add_argument("--title", default="SFT (LoRA) training")
    args = parser.parse_args()

    rows = load_log(args.log)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    panels = [
        ("loss", [("loss", "train"), ("eval_loss", "eval")]),
        ("token_acc", [("token_acc", "train"), ("eval_token_acc", "eval")]),
        ("learning_rate", [("learning_rate", None)]),
        ("grad_norm", [("grad_norm", None)]),
        ("memory(GiB)", [("memory(GiB)", None)]),
        ("train_speed(s/it)", [("train_speed(s/it)", None)]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (title, keys) in zip(axes.flat, panels):
        for key, label in keys:
            xs, ys = series(rows, key)
            if xs:
                ax.plot(xs, ys, marker="o" if key.startswith("eval") else None, markersize=3, label=label or key)
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
        if len(keys) > 1:
            ax.legend()
    fig.suptitle(args.title)
    fig.tight_layout()
    fig.savefig(out_dir / "sft_training.png", dpi=120)

    eval_x, eval_loss = series(rows, "eval_loss")
    train_x, train_loss = series(rows, "loss")
    _, eval_acc = series(rows, "eval_token_acc")
    summary = {
        "steps": max(train_x) if train_x else None,
        "first_train_loss": train_loss[0] if train_loss else None,
        "final_train_loss": train_loss[-1] if train_loss else None,
        "best_eval_loss": min(eval_loss) if eval_loss else None,
        "best_eval_step": eval_x[eval_loss.index(min(eval_loss))] if eval_loss else None,
        "final_eval_loss": eval_loss[-1] if eval_loss else None,
        "final_eval_token_acc": eval_acc[-1] if eval_acc else None,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with open(out_dir / "logging.jsonl", "w", encoding="utf-8") as fw:
        for r in rows:
            fw.write(json.dumps(sanitize(r), ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_dir}/sft_training.png, logging.jsonl, training_summary.json")


if __name__ == "__main__":
    main()
