#!/usr/bin/env bash
# One-command deterministic mock demo: applies migrations (or auto-creates the
# schema), starts the API with the inline worker, and starts the Vite frontend.
# Requires no credentials, no GPUs, no cloud storage.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-.venv/bin/python}"
if [ ! -x "$PYTHON" ]; then
  echo "Python venv not found at $PYTHON. Create it with:" >&2
  echo "  python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'" >&2
  exit 1
fi

# Force the deterministic mock configuration for this script.
export VLM_PROVIDER=mock CANONICALIZER_PROVIDER=mock
export EMBEDDING_PROVIDER=mock REASONING_PROVIDER=mock
export INLINE_WORKER=true
export DATABASE_URL="${DATABASE_URL:-sqlite:///./data/sentinai_demo.db}"

mkdir -p data
echo "Applying database migrations ..."
"$PYTHON" -m alembic upgrade head || {
  echo "alembic failed; the API also auto-creates the schema on startup." >&2
}

echo "Generating sample videos (if missing) ..."
[ -f sample_data/scenario1_a.mp4 ] || bash scripts/make_sample_videos.sh

echo
echo "Starting API on http://127.0.0.1:${API_PORT:-8000} (inline worker) ..."
"$PYTHON" -m apps.api.main &
API_PID=$!
trap 'kill $API_PID 2>/dev/null || true' EXIT

sleep 2
echo "Starting frontend ..."
cd apps/web
[ -d node_modules ] || npm install
npm run dev
