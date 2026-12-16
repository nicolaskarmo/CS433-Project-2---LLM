#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-2
set -e; cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/linked PYTHONUNBUFFERED=1
M=(e2e1-cm e2e2-cm long-mine_cm); m=${M[$SLURM_ARRAY_TASK_ID]}
python -m scripts.chat_rl --source=sft --model-tag=$m --model-step=1024 --output-tag=mixrl-$m \
  --math-tokens=1.5e7 --code-tokens=1.5e7
python -m scripts.evaluate --model rl:mixrl-$m --output results/mixrl-$m.json --save-outputs results/mixrl-$m.jsonl
