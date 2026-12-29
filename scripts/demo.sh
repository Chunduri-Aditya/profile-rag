#!/usr/bin/env bash
# Build the search index from the public corpus, then ask six sample questions.
# Needs uv (https://docs.astral.sh/uv/). No API key and no server.
# The first run downloads the Python packages and two small search models.
set -euo pipefail
cd "$(dirname "$0")/.."
export FASTEMBED_CACHE_PATH="${FASTEMBED_CACHE_PATH:-$HOME/.cache/fastembed}"

ask() {
  printf '\n=== %s\n\n' "$1"
  uv run --quiet profile-rag "$1"
}

uv run --quiet python -m profile_rag.build
ask "has he used PyTorch"
ask "where did he work"
ask "does traderbot trade with real money"
ask "why did racket-vision split the data by whole video"
ask "did the meta-learner actually speed up AutoML"

# Not on the site, so the right result is no answer (exit code 1).
if ask "what is his favorite banana bread recipe"; then
  echo "expected no answer for an off-topic question" >&2
  exit 1
fi

printf '\nTo ask your own questions on a web page, run:\n'
echo '  FASTEMBED_CACHE_PATH="$HOME/.cache/fastembed" uv run uvicorn profile_rag.api:app'
echo 'then open http://127.0.0.1:8000/ in a browser.'
