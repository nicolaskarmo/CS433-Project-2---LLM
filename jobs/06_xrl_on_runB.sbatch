#!/bin/bash
#SBATCH --job-name=xrl_runB
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
python -m scripts.prepare_data --rl --only gsm8k --num-workers 8
python -m scripts.chat_rl --model-tag nk_full_xsft --model-step 1280 \
  --math-tokens 20000000 --code-tokens 0 --output-tag nk_full_xrl
python -m scripts.evaluate --model rl:nk_full_xrl --output results/nk_full_xrl.json --save-outputs results/nk_full_xrl.jsonl
