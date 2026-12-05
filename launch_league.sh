#!/usr/bin/env bash
set -e
cd /mnt/zengzicheng/project/ptcg-playground-agent
git pull --ff-only 2>/dev/null || true
export PYTHONPATH="/mnt/zengzicheng/project/ptcg-playground-agent"
export TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1
python -m ptcg.scripts.train_league \
  --init-ckpt /mnt/zengzicheng/project/ptcg-playground-agent/runs/stage1/ckpt_latest.pt \
  --n-policies 30 \
  --games-per-matchup 8 \
  --rounds 100 \
  --epochs 2 \
  --minibatch 256 \
  --lr 1e-4 \
  --run-dir /mnt/zengzicheng/project/ptcg-playground-agent/runs/league_stage2
