#!/bin/bash
#SBATCH --job-name=jabdt_oof
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/jabdt_oof_%j.out
#SBATCH --error=logs/jabdt_oof_%j.err

set -euo pipefail

cd "$HOME/ttHH"
source .venv/bin/activate

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

python -u scripts/train_jabdt_oof.py
