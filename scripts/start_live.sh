#!/usr/bin/env bash
# 1-Click Live Demo Launcher (FastAPI + Cloudflare Quick Tunnel)
# Usage in Git Bash: bash scripts/start_live.sh

set -e
cd "$(dirname "$0")/.."

if [ ! -d ".venv" ]; then
  echo "[ERROR] .venv not found. Create it with: python -m venv .venv"
  exit 1
fi

source .venv/Scripts/activate

echo "Starting FastAPI backend on http://localhost:8000 ..."
uvicorn api.server:app --host 0.0.0.0 --port 8000 &
API_PID=$!
trap "kill $API_PID 2>/dev/null || true" EXIT

sleep 2
echo "Starting Cloudflare Quick Tunnel..."
cloudflared tunnel --url http://localhost:8000 2>&1 | while IFS= read -r line; do
  echo "$line"
  if [[ "$line" =~ (https://[a-zA-Z0-9.-]+\.trycloudflare\.com) ]]; then
    URL="${BASH_REMATCH[1]}/analyze"
    echo "$URL" | clip.exe 2>/dev/null || true
    echo ""
    echo "=========================================================="
    echo "  LIVE API URL (COPIED TO CLIPBOARD!):"
    echo "  $URL"
    echo "  Paste into Vercel -> Settings -> Backend URL"
    echo "=========================================================="
    echo ""
  fi
done
