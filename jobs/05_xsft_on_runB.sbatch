#!/bin/bash
#SBATCH --job-name=xsft_runB
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
python -m scripts.prepare_data --config configs/data/nk_mc.json --num-workers 8
OUT=nk_full_xsft
python -m scripts.chat_sft --model-tag nk_d12_mc_full --output-tag $OUT \
  --mixture "gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk_base:4" \
  --num-iterations 1280 --batch-size 64 --device-batch-size 32 \
  --val-every -1 --save-every 640
python -m scripts.evaluate --model sft:$OUT:640 --output results/${OUT}_s640.json --save-outputs results/${OUT}_s640.jsonl || true
python -m scripts.evaluate --model sft:$OUT --output results/${OUT}_final.json --save-outputs results/${OUT}_final.jsonl
