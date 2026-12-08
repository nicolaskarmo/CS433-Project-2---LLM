#!/bin/bash
#SBATCH --job-name=runA
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
TAG=nk_d12_mc_short
ITERS=2520
SAVE=500
SFT_MIX="gsm8k:4,mbpp:8,tinygsm_base:1,smoltalk_base:1"
python -m scripts.base_train --depth 12 --num-iterations $ITERS --batch-size 512 --device-batch-size 16 \
  --mixture configs/mixtures/example_math_code.json --model-tag $TAG --save-every $SAVE
python -m scripts.chat_sft --model-tag $TAG --mixture "$SFT_MIX" \
  --device-batch-size 32 --val-every 0 --save-every 25
for s in 25 50 75; do
  python -m scripts.evaluate --model sft:$TAG:$s --output results/${TAG}_s$s.json --save-outputs results/${TAG}_s$s.jsonl || true
done
python -m scripts.evaluate --model sft:$TAG --output results/${TAG}_final.json --save-outputs results/${TAG}_final.jsonl
