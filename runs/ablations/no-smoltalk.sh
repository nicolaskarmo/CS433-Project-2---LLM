#!/bin/bash
# =============================================================================
# Remove SmolTalk from the first stage of the unmasked step 3 recipe.
#
#   bash runs/ablations/no-smoltalk.sh
# =============================================================================
set -e
source runs/ablations/setup.sh

$LAUNCH scripts.chat_sft $SEP \
    --model-tag=long --model-step=3072 --output-tag=no-smoltalk-parent \
    --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,metamath120k:2,magicoder:3" \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1280 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.chat_sft $SEP \
    --source=sft --model-tag=no-smoltalk-parent --output-tag=no-smoltalk \
    --mixture="gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1" \
    --init-lr-frac=0.3 \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1024 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model sft:no-smoltalk --output results/no-smoltalk.json
