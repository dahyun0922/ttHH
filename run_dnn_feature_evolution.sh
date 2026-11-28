#!/bin/bash
#SBATCH --job-name=dnn_evolution
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/dnn_evolution_%j.out
#SBATCH --error=logs/dnn_evolution_%j.err

set -euo pipefail

cd "$HOME/ttHH"
source .venv/bin/activate

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export TF_CPP_MIN_LOG_LEVEL=2

python -u scripts/train_dnn_feature_evolution.py

python -u scripts/plot_feature_evolution_a0.py
