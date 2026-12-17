#!/bin/bash
# =============================================================================
# Ablation: RL on math problems instead of code problems.
#
# Changed from the full method (runs/experiment.sh): the fixed RL stage spends its 3e7 tokens on math problems (GSM8K)
# instead of code problems (TinyGSM and MBPP). It starts from the ladder step 4 model, as the full method's RL does,
# and trains it first if this directory does not have it yet.
#
#   bash runs/ablations/math-rl.sh
# =============================================================================
set -e
source runs/ablations/setup.sh

[ -f "$NANOCHAT_BASE_DIR/chatsft_checkpoints/step-4/model_001024.pt" ] || bash runs/ablations/4-calculator-mask.sh
python -m scripts.prepare_data --rl

$LAUNCH scripts.chat_rl $SEP \
    --source=sft --model-tag=step-4 --model-step=1024 --output-tag=math-rl \
    --math-tokens=3e7 --code-tokens=0 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model rl:math-rl --output results/math-rl.json
