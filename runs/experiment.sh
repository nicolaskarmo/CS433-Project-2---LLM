#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: the cross-rl EXPERIMENT RUNNER.
#
#   tokenizer (FineWeb)  ->  pretrain d12 on FineWeb (~1.0e18 FLOPs)
#   ->  continue on FineMath + CodeParrot  ->  SFT  ->  math RL  ->  greedy decoding
#
# Total: 50.8% of the 3e18 FLOP budget. Validation score: 19.71% (one GPU).
#
#   bash runs/experiment.sh                       # 1 GPU
#   NPROC=4 bash runs/experiment.sh               # 4 GPUs on one node
#   WANDB_RUN=cross-rl bash runs/experiment.sh    # with wandb logging (run `wandb login` first)
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-web}"            # tag of the base checkpoint
SFT_TAG="${SFT_TAG:-adapted}"             # tag of the SFT checkpoint
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra "${GPU_EXTRA:-gpu}"
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

[[ $# == 0 ]] || { echo "Usage: bash runs/experiment.sh" >&2; exit 2; }
case "$NPROC" in 1|2|4|8|16) ;; *) echo "NPROC must divide 16" >&2; exit 2 ;; esac
[[ -z "$(ls -A "$NANOCHAT_BASE_DIR")" ]] || { echo "Use a fresh NANOCHAT_BASE_DIR" >&2; exit 1; }

# -----------------------------------------------------------------------------
# Data, built with the standard pipeline (dedup + decontamination + manifests), see configs/data/cross_rl.json:
# pretraining: FineWeb web text. d12 at a 12:1 data:param ratio trains on ~1.3B tokens; the packing crops ~35% of
# tokens, so we need ~2B tokens of documents ~ 4 shards (~0.7B tokens and ~2GB each).
# SFT: GSM8K-train, MBPP (non-test splits), 84K TinyGSM problems, 46K SmolTalk conversations.
python -m scripts.prepare_data --config configs/data/cross_rl.json --num-workers="${SLURM_CPUS_PER_TASK:-8}"
python -m scripts.prepare_data --rl --only gsm8k --num-workers="${SLURM_CPUS_PER_TASK:-8}"

# Tokenizer: the fixed one (BPE, 32K vocab, ~2B characters of fineweb), the same for every team (CPU, free)
python -m scripts.tok_train

# -----------------------------------------------------------------------------
# Pretraining: d12 (110M scaling params), context 1024, nanochat's compute-optimal 12 tokens/param
$LAUNCH scripts.base_train $SEP \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/baseline.json \
    --num-iterations=2520 \
    --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN

# Continue from the 2,520-step web checkpoint for 1,024 math/code updates.
$LAUNCH scripts.base_train $SEP \
    --init-from="$TAG:2520" --max-seq-len=1024 --window-pattern=L \
    --mixture="finemath:0.6,codeparrot:0.4" --num-iterations=1024 \
    --batch-size=512 --device-batch-size=32 \
    --model-tag=adapted --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# SFT: math (GSM8K train, with calculator tool calls), code (MBPP train, 84K TinyGSM Python solutions),
# and a bit of general chat
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=adapted --model-step=1024 --output-tag=$SFT_TAG \
    --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4" \
    --device-batch-size="$((32 / NPROC))" \
    --num-iterations=1280 --batch-size=64 --val-every=-1 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Fixed course math RL from the SFT checkpoint
$LAUNCH scripts.chat_rl $SEP \
    --model-tag=$SFT_TAG --model-step=1280 \
    --math-tokens=20000000 --code-tokens=0 --save-every=10000 \
    --output-tag=cross-rl --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
$LAUNCH scripts.evaluate $SEP --model rl:cross-rl --output "$NANOCHAT_BASE_DIR/evaluation.json" \
    --save-outputs="$NANOCHAT_BASE_DIR/outputs.jsonl"

# Package the model with the data card.
mkdir "$NANOCHAT_BASE_DIR/submission"
python -m scripts.make_submission --model rl:cross-rl --runner runs/experiment.sh \
    --data-card=configs/data/cross_rl_card.json --out "$NANOCHAT_BASE_DIR/submission"
