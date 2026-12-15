#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export LEAGUE_CONFIG="${LEAGUE_CONFIG:-configs/stage1-v3-8gpu.json}"
export LEAGUE_RUN_DIR="${LEAGUE_RUN_DIR:-runs/stage1-v3}"
export LEAGUE_WINDOWS="${LEAGUE_WINDOWS:-50}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec bash launch_stage1_league.sh "$@"
