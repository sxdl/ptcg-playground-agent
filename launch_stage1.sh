#!/usr/bin/env bash
# Kingsoft Cloud (or any Linux GPU node) one-shot launch script.
# Assumes: repo cloned to $REPO_DIR, NVIDIA GPUs visible, internet access.
set -e
set -o pipefail

REPO_DIR="${REPO_DIR:-/workspace/ptcg-playground-agent}"
RUN_DIR="${RUN_DIR:-$REPO_DIR/runs/stage1-ppo-v2}"
mkdir -p "$RUN_DIR"
# persist ALL output (script + torchrun + workers + crash dumps) to the mounted disk;
# the platform console log is lost on job failure, this file is not.
exec > >(tee -a "$RUN_DIR/console.log") 2>&1
NPROC="${NPROC:-gpu}"                            # 'gpu' = auto-detect all GPUs
WORKERS="${WORKERS:-$(nproc)}"                   # CPU processes for self-play
SAMPLES="${SAMPLES:-131072}"
ITERS="${ITERS:-200000}"
SAVE_EVERY="${SAVE_EVERY:-10}"
EVAL_EVERY="${EVAL_EVERY:-50}"
DECK_SOURCES=()
if [[ -n "${META_SNAPSHOT:-}" ]]; then
  DECK_SOURCES+=(--deck-source "$META_SNAPSHOT")
fi
if [[ -n "${STAGE3_DECKS:-}" ]]; then
  DECK_SOURCES+=(--deck-source "$STAGE3_DECKS")
fi
EVAL_ARGS=()
if [[ -n "${EVAL_PANEL:-}" ]]; then
  EVAL_ARGS+=(--eval-panel "$EVAL_PANEL")
fi

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || pip install uv
# k8s pods usually cannot resolve their own hostname; force loopback rendezvous
export TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1
RDZV_PORT="${RDZV_PORT:-29517}"
# crash forensics: if rank0 SIGABRTs again, flight-recorder dump lands on persistent disk
export TORCH_NCCL_TRACE_BUFFER_SIZE=268435456
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE="$RUN_DIR/nccl_trace"


cd "$REPO_DIR"
uv venv --python 3.12 --allow-existing
uv pip install numpy
uv pip install torch --index-url https://download.pytorch.org/whl/cu124

# A compatible PPO checkpoint in RUN_DIR is resumed automatically.
uv run --no-sync python -m torch.distributed.run \
  --nnodes=1 --nproc-per-node="$NPROC" \
  --local-addr=127.0.0.1 \
  --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:$RDZV_PORT" \
  --max-restarts=10 \
  -m ptcg.scripts.train \
  --deck-mode "${DECK_MODE:-pool}" \
  "${DECK_SOURCES[@]}" \
  --workers "$WORKERS" \
  --samples-per-iter "$SAMPLES" \
  --iters "$ITERS" \
  --epochs "${EPOCHS:-2}" \
  --minibatch "${MINIBATCH:-2048}" \
  --lr "${LR:-1e-4}" \
  --eval-every "$EVAL_EVERY" \
  "${EVAL_ARGS[@]}" \
  --save-every "$SAVE_EVERY" \
  --run-dir "$RUN_DIR" \
  "$@"
