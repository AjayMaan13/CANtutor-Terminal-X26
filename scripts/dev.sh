#!/usr/bin/env bash
# Start the Cut! backend (FastAPI :8000) and web app (Next.js :3000).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

command -v ffmpeg >/dev/null || { echo "ffmpeg is required (brew install ffmpeg)"; exit 1; }
for port in 8000 3000; do
  if (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null; then
    echo "  Port $port is already in use. If that's an older Cut!, stop it and run this again."; exit 1
  fi
done

VENV="$ROOT/backend/.venv"
REQ="$ROOT/backend/requirements.txt"
[ -d "$VENV" ] || python3 -m venv "$VENV"
# Reinstall whenever requirements.txt changes (a fresh pull can add packages).
want="$(shasum -a 256 "$REQ" | cut -d' ' -f1)"
if [ "$(cat "$VENV/cut-requirements.sha256" 2>/dev/null)" != "$want" ]; then
  echo "  Installing backend packages (includes the local speech engine)..."
  "$VENV/bin/pip" install -q --disable-pip-version-check -r "$REQ" && echo "$want" > "$VENV/cut-requirements.sha256"
fi
# The speech model is downloaded once into backend/models and then works offline.
(cd "$ROOT/backend" && "$VENV/bin/python" -m cut.models) || true

# Web packages: reinstall whenever package.json or the lockfile changes.
web_want="$(cat "$ROOT/web/package.json" "$ROOT/web/package-lock.json" | shasum -a 256 | cut -d' ' -f1)"
if [ ! -d "$ROOT/web/node_modules" ] || [ "$(cat "$ROOT/web/node_modules/.cut-packages.sha256" 2>/dev/null)" != "$web_want" ]; then
  (cd "$ROOT/web" && npm install --no-fund) && echo "$web_want" > "$ROOT/web/node_modules/.cut-packages.sha256"
fi
[ -d "$ROOT/voiceos-integration/node_modules" ] || (cd "$ROOT/voiceos-integration" && bun install)

cleanup() { kill 0 2>/dev/null || true; }
trap cleanup EXIT INT TERM

(cd "$ROOT/backend" && "$VENV/bin/uvicorn" main:app --host 127.0.0.1 --port 8000 --ws-max-size 65536) &
(cd "$ROOT/web" && npm run dev) &

echo ""
echo "  Cut! backend  http://localhost:8000"
echo "  Cut! editor   http://localhost:3000/studio"
echo ""
wait
