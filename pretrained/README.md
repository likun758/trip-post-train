# trip-post-train 预训练模型

模型统一放在 `pretrained/Qwen/` 下，以下命令均在**项目根目录**执行。
`modelscope` 与 `hf` 命令行随项目依赖安装（`uv sync` 后 `source .venv/bin/activate`，或在命令前加 `uv run`）。

| 模型 | 本地路径 |
| --- | --- |
| Qwen3-4B-Instruct-2507 | `pretrained/Qwen/Qwen3-4B-Instruct-2507` |
| Qwen3-14B | `pretrained/Qwen/Qwen3-14B` |

## 方式一：ModelScope（国内推荐）

```bash
modelscope download --model Qwen/Qwen3-4B-Instruct-2507 --local_dir pretrained/Qwen/Qwen3-4B-Instruct-2507
modelscope download --model Qwen/Qwen3-14B --local_dir pretrained/Qwen/Qwen3-14B
```

## 方式二：Hugging Face

```bash
# 国内网络可使用镜像
export HF_ENDPOINT=https://hf-mirror.com

hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir pretrained/Qwen/Qwen3-4B-Instruct-2507
hf download Qwen/Qwen3-14B --local-dir pretrained/Qwen/Qwen3-14B
```

## 校验

```bash
ls -lh pretrained/Qwen/Qwen3-4B-Instruct-2507 pretrained/Qwen/Qwen3-14B
```

磁盘占用参考（BF16 权重）：Qwen3-4B-Instruct-2507 约 8 GB，Qwen3-14B 约 30 GB。
