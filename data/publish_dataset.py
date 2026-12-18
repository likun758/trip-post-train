"""把 data/ 下的数据集打包并发布到 Hugging Face / ModelScope（数据集仓库）。

数据文件体积较大（约 170MB），不放进 GitHub 仓库；训练代码通过 data/download.sh 从 Hub 下载。

步骤：
1. build：按 MANIFEST 把文件复制到 --build-dir，写入数据集卡片（data/hub/README.md，替换仓库名占位符），
   并校验每个 jsonl 可解析、条数与预期一致、各切分 id 无重叠；
2. 上传：--hf-repo / --ms-repo 指定目标仓库（不存在时创建）；不传则只 build。

用法（在仓库根目录执行）：
    # 只打包校验
    python data/publish_dataset.py --hf-repo timek/trip-post-train --ms-repo likun758/trip-post-train
    # 上传（需要 HF_TOKEN / MODELSCOPE_API_TOKEN，或事先 hf auth login / modelscope login）
    python data/publish_dataset.py --hf-repo timek/trip-post-train --ms-repo likun758/trip-post-train --upload
    # 先以私有仓库上传检查，确认无误后再在网页上改为公开
    python data/publish_dataset.py ... --upload --private
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA_DIR.parent / "scripts"))
from hub_upload import upload_hf, upload_ms  # noqa: E402

CARD = DATA_DIR / "hub" / "README.md"

# 发布路径 -> 期望条数（None 表示非 jsonl 报告文件）
MANIFEST: dict[str, int | None] = {
    "final/sft_train.jsonl": 850,
    "final/sft_val.jsonl": 31,
    "final/rl.jsonl": 200,
    "final/rl_gold.jsonl": 200,
    "final/test_final.jsonl": 80,
    "final/split_report.json": None,
    "seed/train_seed.jsonl": 306,
    "seed/train_expansion.jsonl": 1831,
    "seed/test.jsonl": 100,
    "clean/train.jsonl": 1698,
    "clean/test.jsonl": 86,
    "clean/train_clean_openai_toolcalls.jsonl": 1143,
    "clean/test_clean_openai_toolcalls.jsonl": 85,
    "clean/train_clean_judged_full.jsonl": 1143,
    "clean/test_clean_judged_full.jsonl": 85,
    "clean/train_clean_judged_filtered.jsonl": 1081,
    "clean/test_clean_judged_filtered.jsonl": 63,
    "clean/train_report.json": None,
    "clean/test_report.json": None,
    "clean/train_clean_openai_toolcalls_report.json": None,
    "clean/test_clean_openai_toolcalls_report.json": None,
    "clean/train_clean_judged_summary.json": None,
    "clean/test_clean_judged_summary.json": None,
}
# final/ 下各切分之间不能有重叠 id（rl_gold 与 rl 同 id，单独校验一致）
DISJOINT = ["final/sft_train.jsonl", "final/sft_val.jsonl", "final/rl.jsonl", "final/test_final.jsonl"]


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fd:
        return [json.loads(line) for line in fd if line.strip()]


def build(build_dir: Path, hf_repo: str, ms_repo: str) -> None:
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)
    errors = []
    ids: dict[str, list[str]] = {}
    total = 0
    for rel, expected in MANIFEST.items():
        src = DATA_DIR / rel
        if not src.exists():
            errors.append(f"missing {src}")
            continue
        if expected is None:
            json.loads(src.read_text(encoding="utf-8"))
        else:
            rows = read_jsonl(src)
            if len(rows) != expected:
                errors.append(f"{rel}: {len(rows)} rows, expected {expected}")
            if rel.startswith("final/"):
                ids[rel] = [r["id"] for r in rows]
                bad = [r["id"] for r in rows if not isinstance(r.get("conversations"), list)]
                if bad:
                    errors.append(f"{rel}: {len(bad)} rows without conversations")
        dst = build_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        total += src.stat().st_size

    for i, a in enumerate(DISJOINT):
        for b in DISJOINT[i + 1:]:
            if a in ids and b in ids and set(ids[a]) & set(ids[b]):
                errors.append(f"id overlap between {a} and {b}")
    if ids.get("final/rl.jsonl") != ids.get("final/rl_gold.jsonl"):
        errors.append("final/rl.jsonl and final/rl_gold.jsonl ids differ")

    card = CARD.read_text(encoding="utf-8")
    card = card.replace("{{HF_REPO}}", hf_repo or "timek/trip-post-train")
    card = card.replace("{{MS_REPO}}", ms_repo or "likun758/trip-post-train")
    (build_dir / "README.md").write_text(card, encoding="utf-8")

    if errors:
        print("build failed:\n  " + "\n  ".join(errors), file=sys.stderr)
        sys.exit(1)
    print(f"built {len(MANIFEST)} files ({total / 1024 / 1024:.1f} MB) + README.md into {build_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and publish the dataset to Hugging Face / ModelScope")
    parser.add_argument("--hf-repo", default="", help="Hugging Face 数据集仓库，如 user/trip-post-train")
    parser.add_argument("--ms-repo", default="", help="ModelScope 数据集仓库，如 user/trip-post-train")
    parser.add_argument("--build-dir", default="build/dataset", help="打包目录（已在 .gitignore 中）")
    parser.add_argument("--upload", action="store_true", help="打包后上传；不加则只打包校验")
    parser.add_argument("--private", action="store_true", help="以私有仓库创建")
    parser.add_argument("--license", default="cc-by-nc-4.0", help="ModelScope 仓库的 license 字段")
    parser.add_argument("--message", default="Upload trip-post-train dataset")
    args = parser.parse_args()

    build_dir = Path(args.build_dir)
    build(build_dir, args.hf_repo, args.ms_repo)
    if not args.upload:
        return
    if not args.hf_repo and not args.ms_repo:
        parser.error("--upload needs --hf-repo and/or --ms-repo")
    if args.hf_repo:
        upload_hf(build_dir, args.hf_repo, "dataset", args.private, args.message)
    if args.ms_repo:
        upload_ms(build_dir, args.ms_repo, "dataset", args.private, args.message, args.license)


if __name__ == "__main__":
    main()
