FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir onnxruntime==1.20.1 huggingface_hub opencv-python-headless numpy fastapi uvicorn python-multipart
ENV MODEL_DIR=/app/models HF_HOME=/tmp/hf
RUN python3 -c "from huggingface_hub import hf_hub_download; [hf_hub_download('PBatch23888/clashroyale', f, local_dir='/app/models') for f in ('units_tiles.onnx','card_embedder.onnx','card_embeddings.npz','elixir_digits.onnx','tower_hp_digits.onnx')]"
COPY vision.py brain.py app.py ./
EXPOSE 10000
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-10000}"]
