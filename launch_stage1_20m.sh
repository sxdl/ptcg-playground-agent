#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PATH="/opt/conda/bin:$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NCCL_SOCKET_IFNAME="${LEAGUE_NCCL_SOCKET_IFNAME:-=lo}"
if [[ -n "${V3_PYTHON:-}" ]]; then
  exec "$V3_PYTHON" -u -m ptcg.scripts.stage1_capacity "$@"
fi
if ! command -v uv >/dev/null 2>&1; then
  python -m pip install uv
fi
exec uv run python -u -m ptcg.scripts.stage1_capacity "$@"
