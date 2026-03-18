from __future__ import annotations

import time

from fastapi import FastAPI

from src.embedders import BaselineEmbedder, MODEL_ID
from src.schemas import EmbedRequest, EmbedResponse

app = FastAPI(title="Baseline Embedding Service", version="1.0.0")
embedder: BaselineEmbedder | None = None


@app.on_event("startup")
def startup() -> None:
    global embedder
    embedder = BaselineEmbedder(model_id=MODEL_ID, num_threads=1)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "backend": "transformers"}


@app.post("/embed", response_model=EmbedResponse)
def embed(request: EmbedRequest) -> EmbedResponse:
    assert embedder is not None
    started = time.perf_counter()
    embeddings = embedder.encode(request.texts, normalize=request.normalize)
    latency_ms = (time.perf_counter() - started) * 1000.0
    return EmbedResponse(
        model=MODEL_ID,
        backend="transformers",
        batch_size=len(request.texts),
        latency_ms=latency_ms,
        embeddings=embeddings,
    )
