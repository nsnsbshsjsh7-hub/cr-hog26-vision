FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch (~180 MB wheel) + ultra-lean FastAPI stack (no OpenCV/vision bloat on server!)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir fastapi uvicorn orjson numpy pydantic safetensors tqdm

# Official Apache-2.0 FirstLight_CR codebase + pretrained Hall-of-Fame Hog 2.6 & General 122-card checkpoints
RUN git clone --depth 1 https://github.com/Jaasssoooonnnnn/FirstLight_CR.git /app/FirstLight_CR \
    && rm -rf /app/FirstLight_CR/.git \
    && rm -rf "/app/FirstLight_CR/checkpoints/IL" \
              "/app/FirstLight_CR/checkpoints/active IL" \
              "/app/FirstLight_CR/checkpoints/2_6hog_expert/hog26-specialist2.pt"

COPY firstlight_server /app/firstlight_server

ENV FIRSTLIGHT_ROOT=/app/FirstLight_CR \
    TORCH_THREADS=1 \
    QUANTIZE_INT8=1 \
    SINGLE_MODEL_MODE=1 \
    GATE_THRESH=0.22 \
    MALLOC_ARENA_MAX=2 \
    MALLOC_TRIM_THRESHOLD_=65536 \
    MALLOC_MMAP_THRESHOLD_=65536 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1

EXPOSE 10000

CMD ["sh", "-c", "uvicorn firstlight_server.server:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
