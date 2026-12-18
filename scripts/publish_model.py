r"""把训练好的模型打包并发布到 Hugging Face / ModelScope（模型仓库）。

只发布推理需要的文件：
- 权重：<weights-dir> 下的 model-*.safetensors 与 model.safetensors.index.json（SFT 合并后的目录或 GRPO checkpoint）；
- 配置与 tokenizer：取自基座模型目录（Qwen3-4B-Instruct-2507 官方文件）。训练产物里的 config / tokenizer
  可能由不同版本的 transformers 写出（如 5.x 的 config.json 没有顶层 rope_theta，4.x 读取时会悄悄用错默认值），
  而本项目训练没有改动结构与词表，统一用基座文件兼容性最好；build 时会校验权重与基座配置一致；
- 模型卡：sft/hub/README.md 或 rl/hub/README.md（替换 {{HF_REPO}} / {{MS_REPO}}）；
- LICENSE-Qwen3：基座模型的 Apache-2.0 许可证（衍生作品需附带）。

不发布 optimizer / rng_state / scheduler / training_args / trainer_state / args.json（含本地路径）等训练状态。
权重以硬链接放入打包目录（同一文件系统时不额外占用磁盘），并写出 sha256 清单用于上传后核对。

用法（在仓库根目录执行）：
    # 只打包校验
    python scripts/publish_model.py --kind grpo \
        --weights-dir saved/output/grpo_parser_aligned_run/v8-xxx/checkpoint-150 \
        --hf-repo timek/trip-post-train-Qwen3-4B-GRPO --ms-repo likun758/trip-post-train-Qwen3-4B-GRPO
    # 上传；先以私有仓库上传检查，确认无误后再在网页上改为公开
    python scripts/publish_model.py --kind grpo ... --upload --private
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hub_upload import upload_hf, upload_ms  # noqa: E402

CARDS = {"sft": REPO_ROOT / "sft" / "hub" / "README.md", "grpo": REPO_ROOT / "rl" / "hub" / "README.md"}
BASE_FILES = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]
INDEX = "model.safetensors.index.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def safetensors_header(path: Path) -> dict:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def check_weights(weights_dir: Path, base_dir: Path) -> list[str]:
    """权重与基座配置一致：张量集合、数据类型、embedding 形状、层数。"""
    errors = []
    config = json.loads((base_dir / "config.json").read_text())
    index = json.loads((weights_dir / INDEX).read_text())
    shards = sorted(set(index["weight_map"].values()))
    tensors: dict[str, dict] = {}
    for shard in shards:
        if not (weights_dir / shard).exists():
            errors.append(f"missing shard {shard}")
            continue
        header = safetensors_header(weights_dir / shard)
        header.pop("__metadata__", None)
        tensors.update(header)
    if set(tensors) != set(index["weight_map"]):
        errors.append("tensor names in shards do not match the index")
    dtypes = {t["dtype"] for t in tensors.values()}
    if dtypes != {"BF16"}:
        errors.append(f"unexpected dtypes {dtypes}")
    emb = tensors.get("model.embed_tokens.weight", {}).get("shape")
    if emb != [config["vocab_size"], config["hidden_size"]]:
        errors.append(f"embed_tokens shape {emb} != [vocab_size, hidden_size] of base config")
    layers = {int(k.split(".")[2]) for k in tensors if k.startswith("model.layers.")}
    if len(layers) != config["num_hidden_layers"]:
        errors.append(f"{len(layers)} layers != num_hidden_layers {config['num_hidden_layers']}")
    if config.get("tie_word_embeddings") and any(k.startswith("lm_head") for k in tensors):
        errors.append("base config ties embeddings but weights contain lm_head")
    return errors


def build(kind: str, weights_dir: Path, base_dir: Path, build_dir: Path, hf_repo: str, ms_repo: str) -> dict[str, str]:
    errors = check_weights(weights_dir, base_dir)
    missing = [f for f in BASE_FILES if not (base_dir / f).exists()]
    if missing:
        errors.append(f"base dir {base_dir} lacks {missing}")
    if errors:
        sys.exit("build failed:\n  " + "\n  ".join(errors))

    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)
    index = json.loads((weights_dir / INDEX).read_text())
    for name in sorted(set(index["weight_map"].values())) + [INDEX]:
        link_or_copy(weights_dir / name, build_dir / name)
    for name in BASE_FILES:
        shutil.copy2(base_dir / name, build_dir / name)
    if (base_dir / "LICENSE").exists():
        shutil.copy2(base_dir / "LICENSE", build_dir / "LICENSE-Qwen3")

    card = CARDS[kind].read_text(encoding="utf-8")
    card = card.replace("{{HF_REPO}}", hf_repo or "<hf-repo>").replace("{{MS_REPO}}", ms_repo or "<ms-repo>")
    (build_dir / "README.md").write_text(card, encoding="utf-8")

    manifest = {p.name: sha256(p) for p in sorted(build_dir.iterdir()) if p.is_file()}
    manifest_path = build_dir.with_name(build_dir.name + ".sha256.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    size = sum(p.stat().st_size for p in build_dir.iterdir()) / 1024**3
    print(f"built {len(manifest)} files ({size:.2f} GB) into {build_dir}; sha256 manifest: {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and publish a trained model to Hugging Face / ModelScope")
    parser.add_argument("--kind", required=True, choices=sorted(CARDS), help="sft（合并后的 SFT 模型）或 grpo")
    parser.add_argument("--weights-dir", required=True, help="含 model-*.safetensors 的目录")
    parser.add_argument("--base-dir", default="pretrained/Qwen/Qwen3-4B-Instruct-2507", help="基座模型目录（取 config / tokenizer / LICENSE）")
    parser.add_argument("--hf-repo", default="", help="Hugging Face 模型仓库")
    parser.add_argument("--ms-repo", default="", help="ModelScope 模型仓库")
    parser.add_argument("--build-dir", default="", help="打包目录，默认 build/models/<kind>（已在 .gitignore 中）")
    parser.add_argument("--upload", action="store_true", help="打包后上传；不加则只打包校验")
    parser.add_argument("--private", action="store_true", help="以私有仓库创建")
    parser.add_argument("--license", default="cc-by-nc-4.0", help="ModelScope 仓库的 license 字段")
    parser.add_argument("--message", default="Upload model")
    args = parser.parse_args()

    build_dir = Path(args.build_dir or f"build/models/{args.kind}")
    build(args.kind, Path(args.weights_dir), Path(args.base_dir), build_dir, args.hf_repo, args.ms_repo)
    if not args.upload:
        return
    if not args.hf_repo and not args.ms_repo:
        parser.error("--upload needs --hf-repo and/or --ms-repo")
    if args.hf_repo:
        upload_hf(build_dir, args.hf_repo, "model", args.private, args.message)
    if args.ms_repo:
        upload_ms(build_dir, args.ms_repo, "model", args.private, args.message, args.license)


if __name__ == "__main__":
    main()
