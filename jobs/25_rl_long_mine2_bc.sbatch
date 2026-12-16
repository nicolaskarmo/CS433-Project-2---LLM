#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-1
set -e; cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/linked PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
R=(b c); T=long-mine2-${R[$SLURM_ARRAY_TASK_ID]}
python -m scripts.chat_rl --source=sft --model-tag=${T}_cm --model-step=1024 --output-tag=${T}_rl2 --math-tokens=0 --code-tokens=3e7
python -m scripts.evaluate --model rl:${T}_rl2 --output results/${T}_rl.json --save-outputs results/${T}_rl.jsonl
