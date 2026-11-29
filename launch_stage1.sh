#!/usr/bin/env bash
# Kingsoft Cloud (or any Linux GPU node) one-shot launch script.
# Assumes: repo cloned to $REPO_DIR, NVIDIA GPUs visible, internet access.
set -e

REPO_DIR="${REPO_DIR:-/workspace/ptcg-playground-agent}"
RUN_DIR="${RUN_DIR:-$REPO_DIR/runs/stage1}"     # point to mounted persistent disk if available
NPROC="${NPROC:-gpu}"                            # 'gpu' = auto-detect all GPUs
WORKERS="${WORKERS:-$(nproc)}"                   # CPU processes for self-play
GAMES="${GAMES:-4096}"
SAMPLES="${SAMPLES:-131072}"
ITERS="${ITERS:-200000}"

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || pip install uv
# k8s pods usually cannot resolve their own hostname; force loopback rendezvous
export TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1
RDZV_PORT="${RDZV_PORT:-29517}"


cd "$REPO_DIR"
uv venv --python 3.12 --allow-existing
uv pip install numpy
uv pip install torch --index-url https://download.pytorch.org/whl/cu124

# resume: if runs/stage1/ckpt_latest.pt exists, training continues from it automatically
uv run --no-sync torchrun \
  --nnodes=1 --nproc-per-node="$NPROC" \
  --local-addr=127.0.0.1 \
  --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:$RDZV_PORT" \
  -m ptcg.scripts.train \
  --games "$GAMES" \
  --workers "$WORKERS" \
  --samples-per-iter "$SAMPLES" \
  --iters "$ITERS" \
  --epochs 2 \
  --minibatch 2048 \
  --lr 1e-4 \
  --arena-every 50 \
  --arena-games 200 \
  --save-every 50 \
  --run-dir "$RUN_DIR"
