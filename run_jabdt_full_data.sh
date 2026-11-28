#!/bin/bash
#SBATCH --job-name=jabdt_full_data
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/jabdt_full_data_%A_%a.out
#SBATCH --error=logs/jabdt_full_data_%A_%a.err

set -euo pipefail
cd "$HOME/ttHH"
source .venv/bin/activate

python -u scripts/build_jabdt_full.py \
    --task-id "$SLURM_ARRAY_TASK_ID"
