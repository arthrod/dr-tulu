#!/bin/bash
#SBATCH --job-name=mmdr-sft-qwen3-4b
#SBATCH --account=comem
#SBATCH --qos=h200_comem_high
#SBATCH --partition=h200
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=1600G
#SBATCH --time=24:00:00
#SBATCH --output=/checkpoint/comem/rulin/dr-tulu/mm-dr/logs/mmdr-sft-%j.out
#SBATCH --error=/checkpoint/comem/rulin/dr-tulu/mm-dr/logs/mmdr-sft-%j.err
# ──────────────────────────────────────────────────────────────────────────────
# Finetune Qwen3-4B-Instruct-2507 on mmdr-sft-trajectories (multi-turn format)
#
# Usage:
#   sbatch mm-dr/train.sh                          # default config
#   sbatch mm-dr/train.sh mm-dr/my_custom.yaml     # custom config
#
# Masking (automatic via multi-turn sharegpt format):
#   - system, human, observation → masked (not trained on)
#   - function_call, gpt         → trained on
# ──────────────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="/checkpoint/comem/rulin/dr-tulu/mm-dr"
LLAMA_FACTORY_DIR="${SCRIPT_DIR}/LLaMA-Factory"

# Create log directory
mkdir -p /checkpoint/comem/rulin/dr-tulu/mm-dr/logs

# Activate conda environment (dr-tulu has latest llamafactory installed)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate dr-tulu

# Load .env if present
if [ -f "${LLAMA_FACTORY_DIR}/.env" ]; then
    source "${LLAMA_FACTORY_DIR}/.env"
    export $(grep -v '^#' "${LLAMA_FACTORY_DIR}/.env" | xargs)
fi

export WANDB_PROJECT="${WANDB_PROJECT:-mmdr-sft}"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-3600}"

# Config file: use argument or default
CONFIG="${1:-${SCRIPT_DIR}/qwen3-4b-mmdr-sft.yaml}"

if [ ! -f "$CONFIG" ]; then
    echo "ERROR: Config file not found: $CONFIG"
    exit 1
fi

echo "============================================================"
echo "  LLaMA-Factory SFT  —  mmdr multi-turn tool calling"
echo "  Config: $CONFIG"
echo "  LLaMA-Factory dir: $LLAMA_FACTORY_DIR"
echo "  Job ID: ${SLURM_JOB_ID:-local}"
echo "  Node:   ${SLURM_NODELIST:-$(hostname)}"
echo "  GPUs:   ${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l)}"
echo "============================================================"

cd "${LLAMA_FACTORY_DIR}"
llamafactory-cli train "$CONFIG"
