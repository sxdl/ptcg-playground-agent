#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
repo_dir="$PWD"
git pull --ff-only 2>/dev/null || true
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1
runner_cap=()
if [[ -n "${MAX_RUNNERS:-}" ]]; then
  runner_cap=(--max-runners "$MAX_RUNNERS")
fi
python -m ptcg.scripts.train_league \
  --init-ckpt "${INIT_CKPT:-$repo_dir/runs/stage1/ckpt_latest.pt}" \
  --n-policies 30 \
  --games-per-matchup 8 \
  --runners "${RUNNERS:-auto}" \
  "${runner_cap[@]}" \
  --devices "${DEVICES:-auto}" \
  --rounds "${ROUNDS:-100}" \
  --epochs 2 \
  --minibatch 256 \
  --lr 1e-4 \
  --run-dir "${RUN_DIR:-$repo_dir/runs/league_stage2_parallel}"
