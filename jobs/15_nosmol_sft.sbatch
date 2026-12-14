#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-2
set -e; cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/linked
R=(a b c); r=${R[$SLURM_ARRAY_TASK_ID]}; T=nosmol-$r
python -m scripts.chat_sft --model-tag=long --model-step=3072 --output-tag=${T}_p \
  --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,metamath120k:2,magicoder:3" \
  --device-batch-size=32 --batch-size=64 --num-iterations=1280 --val-every=-1
python -m scripts.chat_sft --source=sft --model-tag=${T}_p --output-tag=$T \
  --mixture="gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1" --init-lr-frac=0.3 \
  --device-batch-size=32 --batch-size=64 --num-iterations=1024 --val-every=-1
python -m scripts.evaluate --model sft:$T --output results/$T.json --save-outputs results/$T.jsonl
