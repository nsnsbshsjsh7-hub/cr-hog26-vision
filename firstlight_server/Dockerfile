FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    git \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch (fast build, ~180 MB) + lightweight FastAPI stack
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir fastapi uvicorn orjson numpy pydantic safetensors tqdm

# Official Apache-2.0 FirstLight_CR codebase + pretrained Hall-of-Fame Hog 2.6 & General checkpoints
RUN git clone --depth 1 https://github.com/Jaasssoooonnnnn/FirstLight_CR.git /app/FirstLight_CR \
    && rm -rf /app/FirstLight_CR/.git

COPY firstlight_server /app/firstlight_server

ENV FIRSTLIGHT_ROOT=/app/FirstLight_CR \
    TORCH_THREADS=2 \
    GATE_THRESH=0.22 \
    PYTHONUNBUFFERED=1

EXPOSE 7860

CMD ["uvicorn", "firstlight_server.server:app", "--host", "0.0.0.0", "--port", "7860"]
