#!/usr/bin/env bash
set -euo pipefail
: "${SESSION_SECRET:?Set SESSION_SECRET in Azure environment variables}"
export NODE_ENV=production
export API_PORT="${PORT:-8000}"
export PYTHONPATH="$PWD/backend:$PWD"
export MEETING_DEMO_MODE=1
export MEETING_EPHEMERAL_AUDIO=1
export MEETING_DATA_DIR="${HOME}/meeting-data"
export MEETING_UPLOAD_DIR="/tmp/meeting-demo-uploads"
export HF_HOME="${HOME}/meeting-model-cache"
mkdir -p "$MEETING_DATA_DIR" "$MEETING_UPLOAD_DIR"
for directory in transcripts raw_transcripts summaries company_docs chroma_db; do
  if [[ ! -e "$MEETING_DATA_DIR/$directory" && -d "data/$directory" ]]; then
    cp -a "data/$directory" "$MEETING_DATA_DIR/"
  fi
done
python -m uvicorn backend.worker.api:app --host 127.0.0.1 --port 8001 --no-access-log &
worker=$!
export WORKER_URL=http://127.0.0.1:8001
./runtime/node backend/api/src/server.js &
api=$!
trap 'kill "$worker" "$api" 2>/dev/null || true' EXIT
wait -n "$worker" "$api"
exit 1
