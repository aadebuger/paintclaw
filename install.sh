#!/usr/bin/env bash
# PaintClaw installer — run from inside the paintclaw/ directory after scp'ing it over.
# Target: Ubuntu/Debian, NVIDIA CUDA 12.x, tmux-backgrounded service.
#
# Usage:
#   cd ~/paintclaw
#   bash install.sh              # interactive, asks before big downloads
#   bash install.sh --yes        # non-interactive
#
set -euo pipefail

TMUX_SESSION="paintclaw"
PORT="${PAINTCLAW_PORT:-8787}"
ASSUME_YES=0
[[ "${1:-}" == "--yes" || "${1:-}" == "-y" ]] && ASSUME_YES=1

say()  { printf "\033[1;36m==> %s\033[0m\n" "$*"; }
warn() { printf "\033[1;33m!! %s\033[0m\n" "$*"; }
die()  { printf "\033[1;31mxx %s\033[0m\n" "$*" >&2; exit 1; }
ask()  {
  [[ $ASSUME_YES -eq 1 ]] && return 0
  read -r -p "$1 [Y/n] " a || true
  [[ -z "$a" || "$a" =~ ^[Yy] ]]
}

# sanity: we should be inside a paintclaw checkout
[[ -f pyproject.toml && -d paintclaw ]] || \
  die "run this from inside the paintclaw/ directory (pyproject.toml not found)"

# 1. prereqs ------------------------------------------------------------------
say "checking prerequisites"
command -v curl >/dev/null || die "curl missing — sudo apt install curl"
command -v tmux >/dev/null || {
  warn "tmux missing, installing"
  sudo apt-get update -y && sudo apt-get install -y tmux
}
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
else
  warn "nvidia-smi not found — Z-Image local backend will fail without a GPU"
fi

# 2. uv -----------------------------------------------------------------------
if ! command -v uv >/dev/null; then
  say "installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null || die "uv install failed"
uv --version

# 3. venv + torch (cu124 wheels — compatible with CUDA 12.6 driver) -----------
say "creating uv venv + installing torch (cu124 wheels)"
uv venv
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu124

# 4. paintclaw + diffusers from git -------------------------------------------
say "installing paintclaw + diffusers from source"
uv pip install -e .
uv pip install "git+https://github.com/huggingface/diffusers"

# 5. .env ---------------------------------------------------------------------
if [[ ! -f .env ]]; then
  cp .env.example .env
  sed -i "s|^PAINTCLAW_PORT=.*|PAINTCLAW_PORT=$PORT|" .env
  say "wrote .env"
fi

# 6. pre-download weights (~12GB) ---------------------------------------------
if ask "pre-download Z-Image-Turbo weights now (~12GB)?"; then
  uv pip install -U "huggingface_hub[cli]"
  HF_XET_HIGH_PERFORMANCE=1 hf download Tongyi-MAI/Z-Image-Turbo || \
    warn "weight download failed — server will retry on first request"
else
  warn "skipped — first request will trigger the download"
fi

# 7. tmux launch --------------------------------------------------------------
say "launching uvicorn in tmux session '$TMUX_SESSION'"
if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
  warn "killing existing tmux session '$TMUX_SESSION'"
  tmux kill-session -t "$TMUX_SESSION"
fi
tmux new-session -d -s "$TMUX_SESSION" -c "$PWD" \
  "source .venv/bin/activate && uvicorn paintclaw.main:app --host 0.0.0.0 --port $PORT 2>&1 | tee -a paintclaw.log"

sleep 2
tmux has-session -t "$TMUX_SESSION" 2>/dev/null || \
  die "tmux session failed to start — check $PWD/paintclaw.log"

# 8. done ---------------------------------------------------------------------
printf "\n\033[1;32m✓ PaintClaw running in tmux session '%s'\033[0m\n\n" "$TMUX_SESSION"
cat <<EOF
attach to logs:    tmux attach -t $TMUX_SESSION    (detach: Ctrl-b d)
tail log file:     tail -f $PWD/paintclaw.log
health check:      curl http://localhost:$PORT/healthz
list models:       curl http://localhost:$PORT/v1/models
smoke test:        uv run python scripts/smoke_test.py
stop the server:   tmux kill-session -t $TMUX_SESSION

first request will be slow: weights load + CUDA warmup.
EOF
