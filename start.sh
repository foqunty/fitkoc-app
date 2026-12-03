#!/usr/bin/env bash
# One command to run FitCoach locally:  ./start.sh          (UI + API on http://localhost:8000)
#                                      ./start.sh --share  (also prints a public Cloudflare link)
set -e
cd "$(dirname "$0")"
MODEL="${FITKOC_MODEL:-hf.co/foqunty/fitkoc-qwen-v4-gguf:Q4_K_M}"

curl -s localhost:11434/api/version >/dev/null || { echo "Ollama is not running. Open the Ollama app first."; exit 1; }
ollama list | grep -q "${MODEL#hf.co/}" || ollama list | grep -q "$MODEL" || ollama pull "$MODEL"

[ -d backend/.venv ] || { python3 -m venv backend/.venv && backend/.venv/bin/pip install -q -r backend/requirements.txt; }
[ -d frontend/node_modules ] || (cd frontend && npm install --silent)
(cd frontend && npm run build --silent >/dev/null)

(cd backend && FITKOC_MODEL="$MODEL" .venv/bin/uvicorn app.main:app --port 8000) &
API=$!
trap 'kill $API 2>/dev/null' EXIT
sleep 2
echo "FitCoach is running: http://localhost:8000"
open http://localhost:8000 2>/dev/null || true

if [ "$1" = "--share" ]; then
  command -v cloudflared >/dev/null || { echo "Install cloudflared first: brew install cloudflared"; exit 1; }
  cloudflared tunnel --url http://localhost:8000
else
  wait $API
fi
