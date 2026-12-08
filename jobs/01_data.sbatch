#!/bin/bash
#SBATCH --job-name=data
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
python -m scripts.prepare_data --config configs/data/baseline.json --only fineweb
python -m scripts.prepare_data --config configs/data/nk_mc.json --num-workers 8
python -m scripts.tok_train
