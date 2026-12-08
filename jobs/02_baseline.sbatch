#!/bin/bash
#SBATCH --job-name=baseline
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR"
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat_baseline
NPROC=1 bash runs/baseline.sh
