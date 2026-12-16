#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:30:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-2
set -e; cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/linked PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
R=(a b c); T=long-mine2-${R[$SLURM_ARRAY_TASK_ID]}
python -m scripts.chat_sft --model-tag=long --model-step=3072 --output-tag=${T}_p \
  --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3" --calc-mask=metamath120k,smoltalk \
  --device-batch-size=32 --batch-size=64 --num-iterations=1280 --val-every=-1
python -m scripts.chat_sft --source=sft --model-tag=${T}_p --output-tag=${T}_cm \
  --mixture="gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1" --calc-mask=metamath120k --init-lr-frac=0.3 \
  --device-batch-size=32 --batch-size=64 --num-iterations=1024 --val-every=-1
python -m scripts.evaluate --model sft:${T}_cm --output results/${T}_cm.json --save-outputs results/${T}_cm.jsonl
python -m scripts.chat_rl --source=sft --model-tag=${T}_cm --model-step=1024 --output-tag=${T}_rl --math-tokens=0 --code-tokens=3e7
python -m scripts.evaluate --model rl:${T}_rl --output results/${T}_rl.json --save-outputs results/${T}_rl.jsonl
