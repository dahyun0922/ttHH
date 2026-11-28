#!/bin/bash
#SBATCH --job-name=pairing_dnn
#SBATCH --partition=cpu
#SBATCH --output=logs/pairing_%j.out
#SBATCH --error=logs/pairing_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=04:00:00

cd "$HOME/ttHH"
source .venv/bin/activate

export OMP_NUM_THREADS=4
export TF_NUM_INTRAOP_THREADS=4
export TF_NUM_INTEROP_THREADS=2

python -u scripts/train_pairing_comparison.py
