#!/usr/bin/env bash

# SentinAI Demo — start script
# Launches the API server (port 8000) and the web dev server (port 5173).
# All providers run in mock mode — no API keys required.

cd "$(dirname "$0")"

# Activate venv
if [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
fi

export MODEL_MODE=mock
export DATABASE_URL="sqlite:////private/tmp/sentinai-demo-data/sentinai_demo.db"
export OBJECT_STORAGE_ROOT="/private/tmp/sentinai-demo-data/media"

mkdir -p /private/tmp/sentinai-demo-data

cleanup() {
  echo ""
  echo "Shutting down..."
  kill $API_PID $WEB_PID 2>/dev/null
  wait $API_PID $WEB_PID 2>/dev/null
  exit 0
}
trap cleanup INT TERM

echo "Starting SentinAI demo (mock mode)..."
echo "  API:  http://localhost:8000"
echo "  Web:  http://localhost:5173"
echo ""

# Start API in background
uvicorn apps.api.main:app --host 0.0.0.0 --port 8000 --reload &
API_PID=$!

# Start frontend in background
cd apps/web
npm run dev &
WEB_PID=$!
cd ../..

echo "Press Ctrl+C to stop both servers."
wait
