#!/bin/bash
#SBATCH --job-name=debug-mcp
#SBATCH --output=/gpfs/scrubbed/rulins/slurm_logs/dr-tulu/shortform/slurm-debug-%j.out
#SBATCH --time=1:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --partition=gpu-h200

source /gpfs/projects/kohlab/rulins/dr-tulu/rl/open-instruct/.venv/bin/activate
cd /gpfs/projects/kohlab/rulins/dr-tulu/rl/open-instruct

# Run with unbuffered output
export PYTHONUNBUFFERED=1
stdbuf -oL -eL bash debug_mcp_shortform.sh 2>&1
