#!/usr/bin/env bash
set -e
cd /mnt/zengzicheng/project/ptcg-playground-agent
git pull --ff-only 2>/dev/null || true
export PYTHONPATH="/mnt/zengzicheng/project/ptcg-playground-agent"
export TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1
runner_cap=()
if [[ -n "${MAX_RUNNERS:-}" ]]; then
  runner_cap=(--max-runners "$MAX_RUNNERS")
fi
python -m ptcg.scripts.train_league \
  --init-ckpt /mnt/zengzicheng/project/ptcg-playground-agent/runs/stage1/ckpt_latest.pt \
  --n-policies 30 \
  --games-per-matchup 8 \
  --runners "${RUNNERS:-auto}" \
  "${runner_cap[@]}" \
  --devices "${DEVICES:-0,1,2,3,4,5,6,7}" \
  --rounds "${ROUNDS:-100}" \
  --epochs 2 \
  --minibatch 256 \
  --lr 1e-4 \
  --run-dir "${RUN_DIR:-/mnt/zengzicheng/project/ptcg-playground-agent/runs/league_stage2_parallel}"
