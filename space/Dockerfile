# Hugging Face Space (Docker, CPU basic): builds FitKoç from GitHub and runs the
# fine-tuned GGUF with llama.cpp's server. Copy this file and README.md into the Space.
FROM node:22-slim AS ui
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 https://github.com/foqunty/fitkoc-app /srv/fitkoc
WORKDIR /srv/fitkoc/frontend
RUN npm ci && npm run build

FROM ghcr.io/ggml-org/llama.cpp:server
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv curl ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=ui /srv/fitkoc /srv/fitkoc
RUN python3 -m venv /venv && /venv/bin/pip install --no-cache-dir fastapi "uvicorn[standard]" httpx
ENV FITKOC_LLM=llamacpp \
    LLAMA_URL=http://127.0.0.1:8080 \
    FITKOC_DB=/tmp/fitkoc.db \
    FITKOC_MODEL="fitkoc-qwen-gguf (llama.cpp, CPU)" \
    FITKOC_ORIGINS="https://foqunty.github.io"
EXPOSE 7860
ENTRYPOINT []
CMD ["bash", "/srv/fitkoc/space/start.sh"]
