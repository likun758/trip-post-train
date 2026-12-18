r"""GRPO 训练曲线：swift rlhf 的 logging.jsonl + 奖励插件的 parser_reward_rank*.jsonl。

用法（在仓库根目录执行）：
    python rl/analysis/plot_training.py \
        --run-dir saved/output/grpo_parser_aligned_run/vX-xxx \
        --out-dir rl/results/training
输出：
    <out-dir>/rl_training.png        reward / reward_std / loss / kl / num_turns / 长度 / 截断率 / 零方差组 / lr
    <out-dir>/rl_reward_components.png 课程式奖励各分项（所有 rank 平均）与各阶段权重
    <out-dir>/logging.jsonl, parser_reward_rank*.jsonl  去掉本地路径字段后的副本（可提交）
    <out-dir>/training_summary.json  首尾窗口均值、课程阶段切换步数
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# 与 rl/plugins/tooluse_reward_parser_aligned.py 中 ParserAlignedCurriculumReward 的权重顺序一致
COMPONENTS = ["process_step", "tool_schema", "answer_tag", "stage_aware", "tool_efficiency", "llm_judge"]
ABS_PATH_RE = re.compile(r"(^|[\s'\"])(/root/|/home/|/Users/|/mnt/|/data/)")


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fd:
        return [json.loads(line) for line in fd if line.strip()]


def sanitize(row: dict) -> dict:
    return {k: v for k, v in row.items() if not (isinstance(v, str) and ABS_PATH_RE.search(v))}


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


def smooth(ys: list[float], window: int) -> list[float]:
    out = []
    for i in range(len(ys)):
        chunk = ys[max(0, i - window + 1): i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def window_mean(ys: list[float], head: bool, n: int) -> float | None:
    part = ys[:n] if head else ys[-n:]
    return round(sum(part) / len(part), 4) if part else None


def plot_main(rows: list[dict], out: Path, window: int, phase_steps: list[int]) -> None:
    panels = [
        ("reward", "reward"),
        ("reward_std", "reward_std"),
        ("loss", "loss"),
        ("kl", "kl"),
        ("num_turns", "num_turns"),
        ("completions/mean_length", "completion mean length"),
        ("completions/clipped_ratio", "clipped ratio"),
        ("frac_reward_zero_std", "frac groups with zero reward std"),
        ("learning_rate", "learning_rate"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(16, 11))
    for ax, (key, title) in zip(axes.flat, panels):
        xs, ys = series(rows, key)
        if xs:
            ax.plot(xs, ys, alpha=0.35, label="raw")
            if window > 1:
                ax.plot(xs, smooth(ys, window), label=f"moving avg ({window})")
        for s in phase_steps:
            ax.axvline(s, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    axes.flat[0].legend()
    fig.suptitle("GRPO training (dashed: curriculum phase boundaries)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def load_reward_components(run_dir: Path) -> tuple[dict, dict, list[Path]]:
    """按 global_step 聚合所有 rank 的分项奖励均值；返回 (step->分项均值, step->权重, 文件列表)。"""
    files = sorted(run_dir.glob("parser_reward_rank*.jsonl"))
    acc: dict = defaultdict(lambda: defaultdict(list))
    weights: dict = {}
    for f in files:
        for r in load_jsonl(f):
            step = r.get("global_step")
            for name, val in (r.get("sub_reward_mean") or {}).items():
                acc[step][name].append(val)
            acc[step]["mixed"].append(r.get("mixed_reward_mean"))
            weights.setdefault(step, r.get("weights"))
    means = {s: {k: sum(v) / len(v) for k, v in d.items() if v and None not in v} for s, d in acc.items()}
    return means, weights, files


def phase_boundaries(weights: dict) -> list[int]:
    steps = sorted(weights)
    return [s for prev, s in zip(steps, steps[1:]) if weights[s] != weights[prev]]


def plot_components(means: dict, weights: dict, out: Path, window: int, phase_steps: list[int]) -> None:
    steps = sorted(means)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))
    for name in COMPONENTS + ["mixed"]:
        ys = [means[s].get(name) for s in steps]
        if any(y is not None for y in ys):
            pts = [(s, y) for s, y in zip(steps, ys) if y is not None]
            ax1.plot([p[0] for p in pts], smooth([p[1] for p in pts], window),
                     label=name, linewidth=2.5 if name == "mixed" else 1.5)
    ax1.set_title(f"reward components (mean over ranks, moving avg {window})")
    ax1.set_xlabel("step")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    wsteps = sorted(s for s in weights if weights[s])
    for i, name in enumerate(COMPONENTS):
        ax2.plot(wsteps, [weights[s][i] for s in wsteps], label=name, drawstyle="steps-post")
    ax2.set_title("curriculum weights")
    ax2.set_xlabel("step")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    for ax in (ax1, ax2):
        for s in phase_steps:
            ax.axvline(s, color="gray", linestyle="--", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot GRPO training logs")
    parser.add_argument("--run-dir", required=True, help="swift rlhf 的输出目录（含 logging.jsonl）")
    parser.add_argument("--out-dir", default="rl/results/training")
    parser.add_argument("--window", type=int, default=10, help="滑动平均窗口")
    args = parser.parse_args()

    run_dir, out_dir = Path(args.run_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(run_dir / "logging.jsonl")
    means, weights, reward_files = load_reward_components(run_dir)
    phase_steps = phase_boundaries(weights)

    plot_main(rows, out_dir / "rl_training.png", args.window, phase_steps)
    if means:
        plot_components(means, weights, out_dir / "rl_reward_components.png", args.window, phase_steps)

    n = args.window
    summary = {"steps": max((step_of(r) or 0) for r in rows), "curriculum_phase_steps": phase_steps}
    for key in ["reward", "reward_std", "num_turns", "completions/mean_length", "kl", "frac_reward_zero_std"]:
        _, ys = series(rows, key)
        summary[key] = {f"first_{n}_mean": window_mean(ys, True, n), f"last_{n}_mean": window_mean(ys, False, n)}
    if means:
        steps = sorted(means)
        summary["reward_components"] = {
            name: {
                f"first_{n}_mean": window_mean([means[s][name] for s in steps if name in means[s]], True, n),
                f"last_{n}_mean": window_mean([means[s][name] for s in steps if name in means[s]], False, n),
            }
            for name in COMPONENTS + ["mixed"]
        }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    with open(out_dir / "logging.jsonl", "w", encoding="utf-8") as fw:
        for r in rows:
            fw.write(json.dumps(sanitize(r), ensure_ascii=False) + "\n")
    for f in reward_files:
        with open(out_dir / f.name, "w", encoding="utf-8") as fw:
            for r in load_jsonl(f):
                fw.write(json.dumps(sanitize(r), ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"wrote plots and sanitized logs to {out_dir}")


if __name__ == "__main__":
    main()
