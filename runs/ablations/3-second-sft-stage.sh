#!/bin/bash
# =============================================================================
# Ladder step 3: + second SFT stage.
#
# Changed from step 2: 1,024 more SFT updates at a lower learning rate, weighted towards GSM8K and MBPP and without
# SmolTalk.
#
#   bash runs/ablations/3-second-sft-stage.sh
# =============================================================================
set -e
source runs/ablations/setup.sh

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=long --model-step=3072 --output-tag=step-3-parent \
    --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3" \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1280 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.chat_sft $SEP \
    --source=sft --model-tag=step-3-parent --output-tag=step-3 \
    --mixture="gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1" \
    --init-lr-frac=0.3 \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1024 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model sft:step-3 --output results/step-3.json
