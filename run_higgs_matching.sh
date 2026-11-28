#!/bin/bash
#SBATCH --job-name=higgs_match
#SBATCH --partition=cpu
#SBATCH --output=logs/higgs_match_%j.out
#SBATCH --error=logs/higgs_match_%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00

cd "$HOME/ttHH"
source .venv/bin/activate

python -u scripts/measure_higgs_matching.py \
    --outdir results/higgs_matching/full
