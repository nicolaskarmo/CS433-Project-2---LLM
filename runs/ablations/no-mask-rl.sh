#!/bin/bash
# =============================================================================
# Apply the same code RL budget as the final recipe to the unmasked step 3 checkpoint.
#
#   bash runs/ablations/no-mask-rl.sh
# =============================================================================
set -e
source runs/ablations/setup.sh

[ -f "$NANOCHAT_BASE_DIR/chatsft_checkpoints/step-3/model_001024.pt" ] || bash runs/ablations/3-second-sft-stage.sh
python -m scripts.prepare_data --rl

$LAUNCH scripts.chat_rl $SEP \
    --source=sft --model-tag=step-3 --model-step=1024 --output-tag=no-mask-rl \
    --math-tokens=0 --code-tokens=3e7 \
    --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model rl:no-mask-rl --output results/no-mask-rl.json
