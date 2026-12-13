#!/bin/bash
# =============================================================================
# Ladder step 4: + calculator mask.
#
# Changed from step 3: --calc-mask in both SFT stages, so the results that MetaMathQA and SmolTalk answers type after
# '=' get no loss weight (scripts/calc_mask.py). Data, updates and FLOPs are the same.
# Step 5 adds the code RL stage and is the full method: runs/experiment.sh.
#
#   bash runs/ablations/4-calculator-mask.sh
# =============================================================================
set -e
source runs/ablations/setup.sh

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=long --model-step=3072 --output-tag=step-4-parent \
    --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3" --calc-mask=metamath120k,smoltalk \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1280 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.chat_sft $SEP \
    --source=sft --model-tag=step-4-parent --output-tag=step-4 \
    --mixture="gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1" --calc-mask=metamath120k \
    --init-lr-frac=0.3 \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1024 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model sft:step-4 --output results/step-4.json
