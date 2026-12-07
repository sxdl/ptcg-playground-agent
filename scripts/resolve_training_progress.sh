#!/usr/bin/env bash

resolve_training_progress() (
    root="$1"
    package="$2"
    archive="$3"
    valid="$4"

    if "$valid" "$root"; then
        printf '%s\n' "$root"
        exit 0
    fi
    destination="$root/$package"
    if "$valid" "$destination"; then
        printf '%s\n' "$destination"
        exit 0
    fi
    if [[ ! -f "$archive" ]]; then
        printf 'Training progress not found. Upload the archive to %s\n' "$archive" >&2
        exit 1
    fi
    mkdir -p -- "$root" || exit 1
    exec 9>"$root/.extract.lock"
    flock 9 || exit 1
    if ! "$valid" "$destination"; then
        if [[ -e "$destination" ]]; then
            printf 'Incomplete training directory already exists at %s\n' "$destination" >&2
            exit 1
        fi
        tmp_dir="$(mktemp -d "$root/.unpack.XXXXXX")" || exit 1
        trap 'rm -rf -- "$tmp_dir"' EXIT
        tar -xzf "$archive" --no-same-owner -C "$tmp_dir" || exit 1
        if ! "$valid" "$tmp_dir/$package"; then
            printf 'Training archive is missing inputs or the run configuration.\n' >&2
            exit 1
        fi
        mv -T -- "$tmp_dir/$package" "$destination" || exit 1
    fi
    printf '%s\n' "$destination"
)
