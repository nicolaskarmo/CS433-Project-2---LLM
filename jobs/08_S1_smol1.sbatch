#!/bin/bash
#SBATCH --job-name=S1_smol1
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
OUT=nk_full_S1
MIX="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk_base:1"
python -m scripts.chat_sft --model-tag nk_d12_mc_full --output-tag $OUT --mixture "$MIX" \
  --num-iterations 1280 --batch-size 64 --device-batch-size 32 --val-every -1 --save-every 640
python -m scripts.evaluate --model sft:$OUT --output results/${OUT}_final.json --save-outputs results/${OUT}_final.jsonl
for q in "What is 23 times 47?" "What is 98 plus 45?" "What is 512 minus 389?"; do
  echo "=== PROBE: $q"; python -m scripts.chat_cli -i sft -g $OUT -t 0 -p "$q" 2>/dev/null | tail -5
done
