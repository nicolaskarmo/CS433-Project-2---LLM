#!/bin/bash
# =============================================================================
# CS-433 training ablation: Scaled course baseline.
#   bash runs/ablations/scaled-baseline.sh
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:?Set a private run directory}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG=web3672
SFT_TAG=scaled-baseline
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse an existing base checkpoint $TAG (data, tokenizer, pretraining skipped)
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra "${GPU_EXTRA:-gpu}"
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

mkdir -p "$NANOCHAT_BASE_DIR/base_checkpoints" "$NANOCHAT_BASE_DIR/results"
mkdir "$NANOCHAT_BASE_DIR/results/$SFT_TAG"

if [ -z "$SKIP_PRETRAIN" ] && [ -z "${SKIP_DATA:-}" ]; then
# -----------------------------------------------------------------------------
# Data and fixed FineWeb tokenizer
python -m scripts.prepare_data --config configs/data/baseline.json --num-workers="${SLURM_CPUS_PER_TASK:-8}"
python -m scripts.tok_train
fi

if [ -z "$SKIP_PRETRAIN" ]; then
mkdir "$NANOCHAT_BASE_DIR/base_checkpoints/$TAG"
# -----------------------------------------------------------------------------
# Pretraining: d12 on FineWeb, context 1024
$LAUNCH scripts.base_train $SEP \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/baseline.json \
    --num-iterations=3672 \
    --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN
fi

# -----------------------------------------------------------------------------
# SFT
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --model-step=3672 --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output "$NANOCHAT_BASE_DIR/results/$SFT_TAG/evaluation.json" \
    --save-outputs="$NANOCHAT_BASE_DIR/results/$SFT_TAG/outputs.jsonl"
python -m scripts.verify_ablation "$SFT_TAG"
