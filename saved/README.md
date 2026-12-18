# saved/：运行产物目录

蒸馏轨迹、训练输出、单独推理结果都写在这里。真实产物体积大（单个 checkpoint 约 8 GB），**不提交到 Git**（见 `.gitignore`）。
仓库里只保留下面的目录结构，文件都是一行说明的占位文件（`.json` / `.jsonl` 为 `{"PLACEHOLDER": "…"}` 形式的合法 JSON），文件名与真实产物一致，方便对照脚本参数。

```text
saved/
├── train_expansion/                 # data/data_distill.py：训练问题的蒸馏轨迹，每题一个 <id>.json（约 1,831 个）
├── test/                            # data/data_distill.py：测试问题的蒸馏轨迹（约 100 个）
├── predictions/                     # harness/infer.sh 单独推理的默认输出（评测脚本的输出在 sft/results、rl/results）
├── models/                          # 从 Hugging Face / ModelScope 下载的已发布模型（见顶层 README），不预先创建
└── output/
    ├── qwen3_4b_sft/                # bash sft/train_sft.sh（LoRA）
    │   └── vX-xxx/                  # ms-swift 每次运行新建 v<N>-<时间戳>/，这里的 vX-xxx 是占位
    │       ├── args.json
    │       ├── logging.jsonl        # sft/analysis/plot_training.py 读取
    │       ├── images/              # ms-swift 自动画的训练曲线
    │       └── checkpoint-420/      # adapter_model.safetensors、adapter_config.json、optimizer.pt …
    ├── qwen3_4b_sft_merged/         # bash sft/merge_lora.sh 的输出，GRPO 的初始模型（不预先创建，见下文）
    └── grpo_parser_aligned_run/     # bash rl/train_rl.sh（全参数 GRPO）
        └── vX-xxx/
            ├── args.json
            ├── logging.jsonl        # rl/analysis/plot_training.py 读取
            ├── completions.jsonl    # 每步 rollout 明细，rl/analysis/inspect_rollouts.py 读取
            ├── parser_reward_rank{0..5}.jsonl   # 各 rank 的奖励分项明细
            └── checkpoint-150/      # model-0000{1,2}-of-00002.safetensors、tokenizer、trainer_state.json …
```

## 使用时注意

- **`vX-xxx` 要换成实际的运行目录**，例如 `saved/output/qwen3_4b_sft/v0-20260511-142452/checkpoint-420`。
  `sft/merge_lora.sh`、`harness/infer.sh`、`sft/eval_sft.sh`、`rl/eval_rl.sh` 收到含 `vX-xxx` 的路径会直接报错，避免加载占位文件。
  ms-swift 只把 `v<数字>` 开头的目录计入版本号，占位目录不影响新运行的编号。
- **`qwen3_4b_sft_merged/` 不能预先创建**：ms-swift 合并 LoRA 时，输出目录已存在就会跳过合并，只打印一行日志。
- **`train_expansion/`、`test/` 里不放占位 `.json`**：`data/simple_filter.py` 会把目录下所有 `*.json` 当作轨迹读取。
  目录里没有 `.json` 时，`data/run_pipeline.sh` 会跳过规则过滤，直接使用下载的 `data/clean/`。
- 日志文件默认写在项目根目录的 `logs/`，不在这里。

## 产物从哪里来

| 产物 | 生成方式 | 公开版本 |
|---|---|---|
| 蒸馏轨迹 `train_expansion/`、`test/` | `python data/data_distill.py`（需要教师模型和工具 API） | 清洗后的结果见数据集的 `clean/`、`final/`（`bash data/download.sh`） |
| SFT / GRPO 训练输出 | `sft/train_sft.sh`、`sft/merge_lora.sh`、`rl/rollout.sh` + `rl/train_rl.sh` | 发布结果的训练日志和曲线见 `sft/results/training/`、`rl/results/training/` |
