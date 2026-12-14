#!/usr/bin/env bash
set -euo pipefail
export NODE_ENV=production MEETING_AZURE_CHAT_ONLY=1
export API_PORT="${PORT:-8000}" WORKER_URL=http://127.0.0.1:8001
export PYTHONPATH="$PWD/backend:$PWD" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export MEETING_DATA_DIR=/home/meeting-intelligence/data
export MEETING_UPLOAD_DIR=/tmp/meeting-intelligence-uploads
export HF_HOME=/home/meeting-intelligence/model-cache
mkdir -p "$MEETING_DATA_DIR" "$MEETING_UPLOAD_DIR" "$HF_HOME"
if [ ! -f /home/meeting-intelligence/.data-initialized ]; then
  cp -a data/. "$MEETING_DATA_DIR/"
  touch /home/meeting-intelligence/.data-initialized
fi
python -m uvicorn backend.worker.api:app --host 127.0.0.1 --port 8001 &
worker=$!
./runtime/node backend/api/src/server.js &
api=$!
trap 'kill "$worker" "$api" 2>/dev/null || true' EXIT
wait -n "$worker" "$api"
