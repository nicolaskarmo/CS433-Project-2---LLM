#!/bin/bash
# =============================================================================
# Ladder step 2: + broad SFT.
#
# Changed from step 1: the SFT adds MetaMathQA and Magicoder, uses 84K instead of 21K TinyGSM problems, and takes
# 1,280 updates of 64 sequences instead of 85 updates of 512.
#
#   bash runs/ablations/2-broad-sft.sh
# =============================================================================
set -e
source runs/ablations/setup.sh

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=long --model-step=3072 --output-tag=step-2 \
    --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3" \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1280 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model sft:step-2 --output results/step-2.json
