from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi import FastAPI

from src.embedders import MODEL_ID, OnnxEmbedder
from src.schemas import EmbedRequest, EmbedResponse

DEFAULT_ONNX_PATH = Path("data/onnx/rubert-mini-frida.onnx")

app = FastAPI(title="ONNX Embedding Service", version="1.0.0")
embedder: OnnxEmbedder | None = None


@app.on_event("startup")
def startup() -> None:
    global embedder
    onnx_path = Path(os.getenv("ONNX_MODEL_PATH", DEFAULT_ONNX_PATH))
    embedder = OnnxEmbedder(onnx_path=onnx_path, model_id=MODEL_ID, num_threads=1)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "backend": "onnxruntime"}


@app.post("/embed", response_model=EmbedResponse)
def embed(request: EmbedRequest) -> EmbedResponse:
    assert embedder is not None
    started = time.perf_counter()
    embeddings = embedder.encode(request.texts, normalize=request.normalize)
    latency_ms = (time.perf_counter() - started) * 1000.0
    return EmbedResponse(
        model=MODEL_ID,
        backend="onnxruntime",
        batch_size=len(request.texts),
        latency_ms=latency_ms,
        embeddings=embeddings,
    )
