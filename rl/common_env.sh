# rollout.sh 与 train_rl.sh 共用的环境配置（被 source，不单独执行）。
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 加载项目 .env（与 Python 侧 load_dotenv(override=True) 一致：.env 优先）。
if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
  set +a
fi

# RL 初始模型：SFT 合并后的权重（见 sft/merge_lora.sh）。
MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/saved/output/qwen3_4b_sft_merged}"
SCHEDULER_PLUGIN="${SCHEDULER_PLUGIN:-${PROJECT_ROOT}/rl/plugins/tooluse_multi_turn_scheduler.py}"
REWARD_PLUGIN="${REWARD_PLUGIN:-${PROJECT_ROOT}/rl/plugins/tooluse_reward_parser_aligned.py}"

# 多轮调度器（运行在 rollout 进程中）执行工具时使用的配置。
export TOOL_LOOP_TOOLS_DIR="${TOOL_LOOP_TOOLS_DIR:-${PROJECT_ROOT}/harness/tools}"
export TOOL_LOOP_RUN_REACT_PATH="${TOOL_LOOP_RUN_REACT_PATH:-${PROJECT_ROOT}/harness/run_react.py}"
export TOOL_LOOP_SYSTEM_MAX_TOOL_CALLS="${TOOL_LOOP_SYSTEM_MAX_TOOL_CALLS:-13}"

MAX_TURNS="${MAX_TURNS:-13}"
MAX_LENGTH="${MAX_LENGTH:-50000}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.8}"

export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
