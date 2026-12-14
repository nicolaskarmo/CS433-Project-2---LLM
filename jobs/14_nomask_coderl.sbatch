#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-2
set -e; cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/linked
R=(a b c); r=${R[$SLURM_ARRAY_TASK_ID]}
python -m scripts.chat_rl --source=sft --model-tag=no-mask-$r --model-step=1024 --output-tag=nm-rl-$r \
  --math-tokens=0 --code-tokens=3e7
python -m scripts.evaluate --model rl:nm-rl-$r --output results/nm-rl-$r.json --save-outputs results/nm-rl-$r.jsonl
