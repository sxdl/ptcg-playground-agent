#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PATH="/opt/conda/bin:$HOME/.local/bin:$PATH"
# All local ranks share a network namespace, even when the host NIC is hidden from the job.
export NCCL_SOCKET_IFNAME="${LEAGUE_NCCL_SOCKET_IFNAME:-=lo}"
if ! command -v uv >/dev/null 2>&1; then
  python -m pip install uv
fi

config=(--config "${LEAGUE_CONFIG:-configs/stage1-league.json}")
for argument in "$@"; do
  if [[ "$argument" == --resume ]]; then
    config=(--deck-sampling archetype)
  fi
done

exec uv run -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 --max-restarts=0 \
  -m ptcg.scripts.train_stage1_league train --device cuda \
  --opponent-cache-size "${LEAGUE_OPPONENT_CACHE_SIZE:-24}" \
  --run-dir "${LEAGUE_RUN_DIR:-runs/stage1-league}" --windows "${LEAGUE_WINDOWS:-500}" "${config[@]}" "$@"
