#!/bin/bash
#SBATCH --job-name=pair_large
#SBATCH --partition=cpu
#SBATCH --output=logs/pair_large_%j.out
#SBATCH --error=logs/pair_large_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=04:00:00

cd "$HOME/ttHH"
source .venv/bin/activate

export OMP_NUM_THREADS=4
export TF_NUM_INTRAOP_THREADS=4
export TF_NUM_INTEROP_THREADS=2

python -u scripts/evaluate_pairing_large_test.py
