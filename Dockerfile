FROM public.ecr.aws/docker/library/python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch (~223 MB wheel) + ultra-lean FastAPI stack (no OpenCV/git bloat!)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir fastapi uvicorn orjson numpy pydantic safetensors tqdm

# Stream-extract ONLY native_runner/ + the 2 pretrained checkpoints (HOF26 + General) from official Apache-2.0 FirstLight_CR
RUN python3 - <<'PY'
import io, os, tarfile, urllib.request
from pathlib import Path

url = "https://github.com/Jaasssoooonnnnn/FirstLight_CR/archive/refs/heads/main.tar.gz"
out_root = Path("/app/FirstLight_CR")
keep_exact = {
    "checkpoints/2_6hog_expert/hog26-specialist1.pt",
    "checkpoints/General/checkpoint-step-00000460.pt",
}
print("Streaming FirstLight_CR archive...")
with urllib.request.urlopen(url, timeout=180) as resp:
    with tarfile.open(fileobj=resp, mode="r|gz") as tf:
        n = 0
        for m in tf:
            if not m.isfile():
                continue
            parts = m.name.split("/", 1)
            if len(parts) < 2:
                continue
            rel = parts[1]
            if rel.startswith("native_runner/") or rel in keep_exact:
                dest = out_root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(m) as src, open(dest, "wb") as dst:
                    while True:
                        buf = src.read(1 << 16)
                        if not buf:
                            break
                        dst.write(buf)
                n += 1
print(f"Extracted {n} FirstLight_CR files cleanly.")
assert (out_root / "checkpoints/2_6hog_expert/hog26-specialist1.pt").exists()
assert (out_root / "checkpoints/General/checkpoint-step-00000460.pt").exists()
PY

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
