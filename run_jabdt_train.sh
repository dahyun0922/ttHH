#!/bin/bash
#SBATCH --job-name=jabdt_train
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=logs/jabdt_train_%j.out
#SBATCH --error=logs/jabdt_train_%j.err

set -euo pipefail

cd "$HOME/ttHH"
source .venv/bin/activate

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

python -u scripts/train_jabdt_official.py
