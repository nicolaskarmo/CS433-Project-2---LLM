#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: the calc-mask EXPERIMENT RUNNER.
#
#   tokenizer (FineWeb)  ->  pretrain d12 on FineWeb (~1.0e18 FLOPs)
#   ->  continue on FineMath + CodeParrot  ->  two SFT stages  ->  greedy decoding
#
# Both SFT stages give zero loss weight to the in-text equation results ("... = 45") of MetaMathQA (and SmolTalk in
# the first stage), so GSM8K's calculator calls are the only supervised continuation after an equation. The catalog
# text is unchanged (scripts/calc_mask.py). Measured on one L40S with reused web and domain checkpoints.
# The four-stage runner has been checked offline. Multiple GPUs change SFT packing.
# The data must match the measured fingerprints.
#
#   bash runs/experiment.sh                       # 1 GPU
#   NPROC=4 bash runs/experiment.sh               # 4 GPUs on one node
#   WANDB_RUN=calc-mask bash runs/experiment.sh    # with wandb logging (run `wandb login` first)
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="web"
mkdir -p "$NANOCHAT_BASE_DIR"

[[ $# == 0 ]] || { echo "Usage: bash runs/experiment.sh" >&2; exit 2; }
case "$NPROC" in 1|2|4|8|16) ;; *) echo "NPROC must divide 16" >&2; exit 2 ;; esac
[[ -z "$(ls -A "$NANOCHAT_BASE_DIR")" ]] || { echo "Use a fresh NANOCHAT_BASE_DIR" >&2; exit 1; }

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra "${GPU_EXTRA:-gpu}"
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

# -----------------------------------------------------------------------------
# Data, built with the standard pipeline (dedup + decontamination + manifests), see configs/data/calc_mask.json:
# pretraining: FineWeb web text. d12 at a 12:1 data:param ratio trains on ~1.3B tokens; the packing crops ~35% of
# tokens, so we need ~2B tokens of documents ~ 4 shards (~0.7B tokens and ~2GB each).
# Continued pretraining uses five FineMath shards and four CodeParrot shards.
# SFT: GSM8K-train, MBPP (non-test splits), 84K TinyGSM problems, 46K SmolTalk conversations, up to 120K MetaMathQA documents and Python Magicoder.
python -m scripts.prepare_data --config configs/data/calc_mask.json --num-workers="${SLURM_CPUS_PER_TASK:-8}"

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

# Continue from the 2,520-step web checkpoint for 3,072 math/code updates.
$LAUNCH scripts.base_train $SEP \
    --init-from="$TAG:2520" --max-seq-len=1024 --window-pattern=L \
    --mixture="finemath:0.6,codeparrot:0.4" --num-iterations=3072 --save-every=1536 \
    --batch-size=512 --device-batch-size=32 \
    --model-tag=long --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# SFT on broader catalog data, then shift the mixture towards math and code. Both stages mask in-text results.
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=long --model-step=3072 --output-tag=calc-parent \
    --mixture="gsm8k:16,mbpp:32,tinygsm_wide:4,smoltalk:4,metamath120k:2,magicoder:3" --calc-mask=metamath120k,smoltalk \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1280 --val-every=-1 \
    --run=$WANDB_RUN

$LAUNCH scripts.chat_sft $SEP \
    --source=sft --model-tag=calc-parent --output-tag=calc-mask \
    --mixture="gsm8k:64,mbpp:128,tinygsm_wide:3,metamath120k:1,magicoder:1" --calc-mask=metamath120k \
    --init-lr-frac=0.3 \
    --device-batch-size="$((32 / NPROC))" --batch-size=64 --num-iterations=1024 --val-every=-1 \
    --run=$WANDB_RUN

# Package the policy, then score the package with the course evaluator.
python -m scripts.make_submission --model sft:calc-mask:1024 --runner runs/experiment.sh \
    --data-card=configs/data/calc_mask_card.json --out "$NANOCHAT_BASE_DIR/submission"
python -m scripts.evaluate --submission "$NANOCHAT_BASE_DIR/submission" \
    --output "$NANOCHAT_BASE_DIR/evaluation.json" --save-outputs "$NANOCHAT_BASE_DIR/outputs.jsonl"
python -m scripts.check_calc_mask --submission "$NANOCHAT_BASE_DIR/submission" \
    --evaluation "$NANOCHAT_BASE_DIR/evaluation.json" --outputs "$NANOCHAT_BASE_DIR/outputs.jsonl"
