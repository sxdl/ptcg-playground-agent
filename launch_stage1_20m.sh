#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PATH="/opt/conda/bin:$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NCCL_SOCKET_IFNAME="${LEAGUE_NCCL_SOCKET_IFNAME:-=lo}"
module=ptcg.scripts.stage1_capacity
if [[ "${1:-}" == --evaluate-only ]]; then
  module=ptcg.scripts.stage1_capacity_eval
  shift
fi
if [[ -n "${V3_PYTHON:-}" ]]; then
  exec "$V3_PYTHON" -u -m "$module" "$@"
fi
if ! command -v uv >/dev/null 2>&1; then
  python -m pip install uv
fi
exec uv run python -u -m "$module" "$@"
