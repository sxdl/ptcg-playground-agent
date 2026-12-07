#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
repo_dir="$PWD"
stage3_dir="${STAGE3_DIR:-$repo_dir/runs/stage3_search}"
run_dir="${RUN_DIR:-$repo_dir/runs/stage4}"
mkdir -p "$run_dir"
exec > >(tee -a "$run_dir/console.log") 2>&1
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
runner_args=()
if [[ -n "${RUNNERS:-}" && "$RUNNERS" != auto ]]; then
    runner_args=(--runners "$RUNNERS")
fi
exec "${PYTHON_BIN:-python}" -u -m ptcg.scripts.stage4_matchups \
    --stage3-dir "$stage3_dir" \
    --run-dir "$run_dir" \
    --devices "${DEVICES:-auto}" \
    "${runner_args[@]}" "$@"
