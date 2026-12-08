#!/usr/bin/env bash
# Kingsoft Cloud eight-GPU Stage One smoke test.
set -eo pipefail

# Job configuration. These defaults require no arguments or environment settings.
STAGE1_REPO_URL="${STAGE1_REPO_URL:-https://github.com/sxdl/ptcg-playground-agent.git}"
STAGE1_REPO_BRANCH=main
STAGE1_SOURCE_DIR="${STAGE1_SOURCE_DIR:-/workspace/ptcg-stage1-src}"
RUN_DIR="${RUN_DIR:-/workspace/ptcg-runs/stage1-launch-smoke}"

NPROC="${NPROC:-8}"
WORKERS="${WORKERS:-4}"
ITERS="${ITERS:-1}"
SAMPLES="${SAMPLES:-513}"
MINIBATCH="${MINIBATCH:-128}"
EPOCHS="${EPOCHS:-1}"
LR="${LR:-1e-4}"
DECK_MODE="${DECK_MODE:-pool}"
MAX_DECISIONS="${MAX_DECISIONS:-1000}"
SAVE_EVERY="${SAVE_EVERY:-1}"
EVAL_EVERY="${EVAL_EVERY:-50}"
RDZV_PORT="${RDZV_PORT:-29517}"
META_SNAPSHOT="${META_SNAPSHOT:-}"
STAGE3_DECKS="${STAGE3_DECKS:-}"
EVAL_PANEL="${EVAL_PANEL:-}"

is_stage1_checkout() {
  [[ -f "$1/pyproject.toml" && -f "$1/ptcg/scripts/train.py" && -f "$1/ptcg/stage1_model.py" ]]
}

has_uv_project() {
  is_stage1_checkout "$1" && grep -q '^\[tool\.uv\.sources\]' "$1/pyproject.toml"
}

mkdir -p -- "$RUN_DIR"
RUN_DIR="$(cd -- "$RUN_DIR" && pwd -P)"
# Persist the platform setup and torchrun output together.
exec > >(tee -a "$RUN_DIR/console.log") 2>&1

script_dir=""
if [[ -f "${BASH_SOURCE[0]:-}" ]]; then
  script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
fi
if [[ -z "${REPO_DIR:-}" ]]; then
  if [[ -n "$script_dir" ]] && has_uv_project "$script_dir"; then
    REPO_DIR="$script_dir"
  elif has_uv_project "$PWD"; then
    REPO_DIR="$PWD"
  else
    REPO_DIR="$STAGE1_SOURCE_DIR"
  fi
fi
if ! is_stage1_checkout "$REPO_DIR"; then
  mkdir -p -- "$(dirname -- "$REPO_DIR")"
  git clone --single-branch --branch "$STAGE1_REPO_BRANCH" -- "$STAGE1_REPO_URL" "$REPO_DIR"
elif [[ "$REPO_DIR" == "$STAGE1_SOURCE_DIR" && -d "$REPO_DIR/.git" ]] && ! has_uv_project "$REPO_DIR"; then
  git -C "$REPO_DIR" pull --ff-only origin "$STAGE1_REPO_BRANCH"
fi
if ! has_uv_project "$REPO_DIR"; then
  printf 'Stage One PPO checkout with uv project dependencies is missing from %s.\n' "$REPO_DIR" >&2
  exit 1
fi
REPO_DIR="$(cd -- "$REPO_DIR" && pwd -P)"
DECK_SOURCES=()
if [[ -n "$META_SNAPSHOT" ]]; then
  DECK_SOURCES+=(--deck-source "$META_SNAPSHOT")
fi
if [[ -n "$STAGE3_DECKS" ]]; then
  DECK_SOURCES+=(--deck-source "$STAGE3_DECKS")
fi
EVAL_ARGS=()
if [[ -n "$EVAL_PANEL" ]]; then
  EVAL_ARGS+=(--eval-panel "$EVAL_PANEL")
fi

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || pip install uv
# k8s pods usually cannot resolve their own hostname; force loopback rendezvous
export TORCH_DISABLE_SHARE_RDZV_TCP_STORE=1
# crash forensics: if rank0 SIGABRTs again, flight-recorder dump lands on persistent disk
export TORCH_NCCL_TRACE_BUFFER_SIZE=268435456
export TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_NCCL_DEBUG_INFO_TEMP_FILE="$RUN_DIR/nccl_trace"


cd -- "$REPO_DIR"

# Pass --resume to restore a compatible PPO checkpoint in RUN_DIR.
uv run -m torch.distributed.run \
  --nnodes=1 --nproc-per-node="$NPROC" \
  --local-addr=127.0.0.1 \
  --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:$RDZV_PORT" \
  --max-restarts=0 \
  -m ptcg.scripts.train \
  --device cuda \
  --profile \
  --deck-mode "$DECK_MODE" \
  "${DECK_SOURCES[@]}" \
  --workers "$WORKERS" \
  --samples-per-iter "$SAMPLES" \
  --iters "$ITERS" \
  --epochs "$EPOCHS" \
  --minibatch "$MINIBATCH" \
  --max-decisions "$MAX_DECISIONS" \
  --lr "$LR" \
  --eval-every "$EVAL_EVERY" \
  "${EVAL_ARGS[@]}" \
  --save-every "$SAVE_EVERY" \
  --run-dir "$RUN_DIR" \
  "$@"
