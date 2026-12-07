#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
repo_dir="$PWD"
progress_dir="${STAGE3_PROGRESS_DIR:-$repo_dir/runs/stage3-r100-progress}"
data_dir="${RUN_DIR:-$progress_dir}"

has_progress() {
    [[ -d "$1/inputs" && -f "$1/search.json" ]]
}

if [[ -z "${INPUT_DIR:-}" && -z "${RUN_DIR:-}" ]]; then
    source "$repo_dir/scripts/resolve_training_progress.sh"
    archive="${STAGE3_PROGRESS_ARCHIVE:-$progress_dir/stage3-r100-progress-20261207.tar.gz}"
    data_dir="$(resolve_training_progress "$progress_dir" stage3-r100-progress "$archive" has_progress)"
fi

run_dir="${RUN_DIR:-$data_dir}"
input_dir="${INPUT_DIR:-$data_dir/inputs}"
mkdir -p "$run_dir"
exec > >(tee -a "$run_dir/console.log") 2>&1
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
runner_args=()
if [[ -n "${RUNNERS:-}" && "$RUNNERS" != auto ]]; then
    runner_args=(--runners "$RUNNERS")
fi
exec "${PYTHON_BIN:-python}" -u -m ptcg.scripts.stage3_search \
    --input-dir "$input_dir" \
    --run-dir "$run_dir" \
    --devices "${DEVICES:-auto}" \
    "${runner_args[@]}" "$@"
