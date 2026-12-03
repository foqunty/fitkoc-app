#!/bin/bash
# Runs inside the Space: download the GGUF once, start llama-server, then the API + UI on :7860.
set -e
MODEL=/tmp/fitkoc.gguf
if [ ! -f "$MODEL" ]; then
  curl -sL -o "$MODEL.part" https://huggingface.co/foqunty/fitkoc-qwen-gguf/resolve/main/Qwen3-4B-Instruct-2507.Q4_K_M.gguf
  mv "$MODEL.part" "$MODEL"
fi
/app/llama-server -m "$MODEL" --host 127.0.0.1 --port 8080 -c 8192 -t 2 &
until curl -s 127.0.0.1:8080/health | grep -q ok; do sleep 2; done
cd /srv/fitkoc/backend
exec /venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 7860
