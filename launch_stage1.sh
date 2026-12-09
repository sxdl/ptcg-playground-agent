#!/usr/bin/env bash
export PATH="/opt/conda/bin:$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  python -m pip install uv || exit $?
fi

uv run --directory "$(dirname -- "$0")" -m torch.distributed.run \
  --nnodes=1 --nproc-per-node=8 \
  --local-addr=127.0.0.1 \
  --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:29517 \
  --max-restarts=0 \
  -m ptcg.scripts.train \
  --device cuda \
  --profile \
  --deck-mode pool \
  --self-play historical \
  --workers 128 \
  --samples-per-iter 131072 \
  --iters 10000 \
  --epochs 2 \
  --minibatch 2048 \
  --max-decisions 1000 \
  --lr 1e-4 \
  --eval-every 50 \
  --save-every 10 \
  --run-dir runs/stage1 \
  "$@"
