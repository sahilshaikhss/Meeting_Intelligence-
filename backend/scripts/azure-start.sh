#!/usr/bin/env bash
set -euo pipefail
: "${SESSION_SECRET:?Configure SESSION_SECRET in App Service}"
mkdir -p "$(dirname "$MEETING_DATA_DIR")"
if [[ ! -d "$MEETING_DATA_DIR" ]]; then
  seed=$(mktemp -d "$(dirname "$MEETING_DATA_DIR")/seed.XXXXXX")
  cp -a /opt/meeting-seed/. "$seed/"
  mv -T "$seed" "$MEETING_DATA_DIR"
fi
# Only this container owns this directory. Clear uploads left by an abrupt stop.
export TMPDIR=/tmp/meeting-intelligence
install -d -m 700 "$TMPDIR"
find "$TMPDIR" -mindepth 1 -delete
export MEETING_UPLOAD_DIR="$TMPDIR/uploads"
export MEETING_DEMO_MODE=1
mkdir -p "$MEETING_UPLOAD_DIR"
python -m uvicorn backend.worker.api:app --host 127.0.0.1 --port 8000 --no-access-log &
worker=$!
node backend/api/src/server.js &
api=$!
trap 'kill "$worker" "$api" 2>/dev/null || true' EXIT
wait -n "$worker" "$api"
exit 1
