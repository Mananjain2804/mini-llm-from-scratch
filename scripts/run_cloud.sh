#!/usr/bin/env bash
# Train GPT-2 124M on a rented Linux GPU machine (Runpod / Vast.ai / Lambda). SAFE TO RE-RUN after preemption:
# data prep is skipped once finished, and training resumes from checkpoints/gpt2_124m/ckpt.pt.
#
# Usage (from the repo root, after copying/cloning the repo onto the machine):
#   bash scripts/run_cloud.sh                      # 10B tokens (19,073 steps). 8xA100: ~2-3 h. 1xA100: ~1 day
#   bash scripts/run_cloud.sh 2500000000           # cheaper 2.5B-token run (4,768 steps), ~1/4 the cost
#   bash scripts/run_cloud.sh 2500000000 --batch_size=8 --wandb=True   # extra --key=value overrides
#
# Money tips: data prep (~20 GB for 10B tokens) is CPU + network bound and leaves the GPU idle. If your provider
# has persistent volumes, run the prep on a cheap CPU instance into the volume first, then attach it here.
# Pick micro --batch_size by GPU memory: 80 GB -> 32, 40 GB -> 16 (default), 24 GB -> 8, 16 GB -> 4.
set -euo pipefail
cd "$(dirname "$0")/.."

NUM_TOKENS=${1:-10000000000}
shift || true

if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
pip install -q -r requirements.txt

if [ ! -f data/fineweb_edu/meta.json ]; then   # meta.json is written last, so its presence = prep finished
  python scripts/prepare_fineweb.py --num_tokens "$NUM_TOKENS" --threads "$(nproc)"
fi

NGPU=$(nvidia-smi -L | wc -l)
STEPS=$(( NUM_TOKENS / 524288 ))            # tokens per step in configs/gpt2_124m.yaml
WARMUP=$(( STEPS * 715 / 19073 ))           # keep GPT-3's warmup fraction (~3.7%)
echo "GPUs: $NGPU | tokens: $NUM_TOKENS | steps: $STEPS | warmup: $WARMUP"

torchrun --standalone --nproc_per_node="$NGPU" -m minillm.train configs/gpt2_124m.yaml \
  --max_iters="$STEPS" --lr_decay_iters="$STEPS" --warmup_iters="$WARMUP" --resume=True "$@"
