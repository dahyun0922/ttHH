#!/bin/bash
#SBATCH --job-name=event_bdt
#SBATCH --partition=cpu
#SBATCH --output=logs/event_bdt_%j.out
#SBATCH --error=logs/event_bdt_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=04:00:00

cd "$HOME/ttHH"
source .venv/bin/activate

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

python -u scripts/train_event_bdt.py
