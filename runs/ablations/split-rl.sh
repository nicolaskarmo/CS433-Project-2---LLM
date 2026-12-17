#!/bin/bash
# =============================================================================
# Split 30M RL tokens equally between math and code. Run after experiment.sh
# to reuse the exact SFT parent of its code-only policy.
#
#   bash runs/ablations/split-rl.sh
# =============================================================================
set -e
source runs/ablations/setup.sh

if [ -f "$NANOCHAT_BASE_DIR/chatsft_checkpoints/calc-mask/model_001024.pt" ]; then
    parent=calc-mask
else
    parent=step-4
    [ -f "$NANOCHAT_BASE_DIR/chatsft_checkpoints/step-4/model_001024.pt" ] || bash runs/ablations/4-calculator-mask.sh
fi
python -m scripts.prepare_data --rl

$LAUNCH scripts.chat_rl $SEP \
    --source=sft --model-tag="$parent" --model-step=1024 --output-tag=split-rl \
    --math-tokens=1.5e7 --code-tokens=1.5e7 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model rl:split-rl --output results/split-rl.json
