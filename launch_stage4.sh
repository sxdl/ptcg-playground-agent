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
    if ! has_progress "$data_dir"; then
        data_dir="$progress_dir/stage4-r100-progress"
        if ! has_progress "$data_dir"; then
            archive="${STAGE4_PROGRESS_ARCHIVE:-$progress_dir/stage4-r100-progress-20261207.tar.gz}"
            if [[ ! -f "$archive" ]]; then
                printf 'Stage 4 progress not found. Upload the archive to %s\n' "$archive" >&2
                exit 1
            fi
            mkdir -p "$progress_dir"
            (
                flock 9
                if has_progress "$data_dir"; then
                    exit 0
                fi
                if [[ -e "$data_dir" ]]; then
                    printf 'Incomplete Stage 4 directory already exists at %s\n' "$data_dir" >&2
                    exit 1
                fi
                tmp_dir="$(mktemp -d "$progress_dir/.unpack.XXXXXX")"
                trap 'rm -rf -- "$tmp_dir"' EXIT
                tar -xzf "$archive" --no-same-owner -C "$tmp_dir"
                if ! has_progress "$tmp_dir/stage4-r100-progress"; then
                    printf 'Stage 4 archive is missing inputs or the run configuration.\n' >&2
                    exit 1
                fi
                mv -T -- "$tmp_dir/stage4-r100-progress" "$data_dir"
            ) 9>"$progress_dir/.extract.lock"
        fi
    fi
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
