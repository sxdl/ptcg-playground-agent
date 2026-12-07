#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
repo_dir="$PWD"
progress_dir="${STAGE4_PROGRESS_DIR:-$repo_dir/runs/stage4-r100-progress}"
data_dir="$progress_dir"

has_progress() {
    [[ -d "$1/stage3/inputs" && -f "$1/stage4/config.json" ]]
}

if [[ -z "${STAGE3_DIR:-}" || -z "${RUN_DIR:-}" ]]; then
    source "$repo_dir/scripts/resolve_training_progress.sh"
    archive="${STAGE4_PROGRESS_ARCHIVE:-$progress_dir/stage4-r100-progress-20261207.tar.gz}"
    data_dir="$(resolve_training_progress "$progress_dir" stage4-r100-progress "$archive" has_progress)"
fi

stage3_dir="${STAGE3_DIR:-$data_dir/stage3}"
run_dir="${RUN_DIR:-$data_dir/stage4}"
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
