FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch + ultra-lean FastAPI stack (no OpenCV/git bloat!)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir fastapi uvicorn orjson numpy pydantic safetensors tqdm

# Stream-extract ONLY native_runner/ + the 2 pretrained checkpoints (cached across code edits!)
COPY firstlight_server/fetch_firstlight.py /app/firstlight_server/fetch_firstlight.py
RUN python3 /app/firstlight_server/fetch_firstlight.py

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
