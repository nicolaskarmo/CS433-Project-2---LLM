#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -e; cd "$SLURM_SUBMIT_DIR" && source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/linked
MASK="${MASK:-1}"; T="nk_cur95_$([ "$MASK" = 1 ] && echo cm || echo nm)"
M1=""; M2=""; [ "$MASK" = 1 ] && M1="--calc-mask=metamath120k,smoltalk" && M2="--calc-mask=metamath120k"
python -m scripts.chat_sft --model-tag=nk_cur95 --model-step=2031 --output-tag=${T}_p \
  --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3" $M1 \
  --device-batch-size=32 --batch-size=64 --num-iterations=1280 --val-every=-1
python -m scripts.chat_sft --source=sft --model-tag=${T}_p --output-tag=$T \
  --mixture="gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1" $M2 --init-lr-frac=0.3 \
  --device-batch-size=32 --batch-size=64 --num-iterations=1024 --val-every=-1
python -m scripts.evaluate --model sft:$T --output results/${T}.json --save-outputs results/${T}.jsonl
if [ "$MASK" = 1 ]; then
  python -m scripts.chat_rl --source=sft --model-tag=$T --model-step=1024 --output-tag=${T}_rl --math-tokens=0 --code-tokens=3e7
  python -m scripts.evaluate --model rl:${T}_rl --output results/${T}_rl.json --save-outputs results/${T}_rl.jsonl
fi
