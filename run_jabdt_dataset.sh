#!/bin/bash
#SBATCH --job-name=jabdt_data
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/jabdt_data_%j.out
#SBATCH --error=logs/jabdt_data_%j.err

set -euo pipefail

cd "$HOME/ttHH"
source .venv/bin/activate

python -u scripts/build_jabdt_dataset.py \
    --train-files 8 \
    --val-files 3 \
    --test-files 3 \
    --max-events 10000
