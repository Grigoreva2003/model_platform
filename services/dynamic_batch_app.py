from __future__ import annotations

import asyncio
import contextlib
import os
import time
from pathlib import Path

from fastapi import FastAPI
import numpy as np

from src.embedders import MODEL_ID, OnnxEmbedder
from src.schemas import EmbedRequest, EmbedResponse

DEFAULT_ONNX_PATH = Path("data/onnx/rubert-mini-frida.onnx")


class DynamicBatcher:
    def __init__(
        self,
        embedder: OnnxEmbedder,
        max_batch_size: int = 64,
        batch_timeout_ms: int = 8,
    ) -> None:
        self.embedder = embedder
        self.max_batch_size = max_batch_size
        self.batch_timeout_ms = batch_timeout_ms
        self.queue: asyncio.Queue[tuple[list[str], bool, asyncio.Future[list[list[float]]]]] = asyncio.Queue()
        self.worker: asyncio.Task[None] | None = None

    async def start(self) -> None:
        self.worker = asyncio.create_task(self._run_worker(), name="dynamic-batch-worker")

    async def stop(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.worker

    async def submit(self, texts: list[str], normalize: bool = True) -> list[list[float]]:
        future: asyncio.Future[list[list[float]]] = asyncio.get_running_loop().create_future()
        await self.queue.put((texts, normalize, future))
        return await future

    @staticmethod
    def _normalize(part: list[list[float]]) -> list[list[float]]:
        arr = np.asarray(part, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-12, a_max=None)
        return (arr / norms).tolist()

    async def _run_worker(self) -> None:
        while True:
            first = await self.queue.get()
            tasks = [first]
            total_texts = len(first[0])
            deadline = asyncio.get_running_loop().time() + (self.batch_timeout_ms / 1000.0)

            while total_texts < self.max_batch_size:
                timeout = deadline - asyncio.get_running_loop().time()
                if timeout <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self.queue.get(), timeout=timeout)
                except asyncio.TimeoutError:
                    break
                tasks.append(nxt)
                total_texts += len(nxt[0])

            all_texts: list[str] = []
            sizes: list[int] = []
            for texts, _, _ in tasks:
                all_texts.extend(texts)
                sizes.append(len(texts))

            try:
                embeddings = self.embedder.encode(all_texts, normalize=False)
                cursor = 0
                for (_, need_norm, future), size in zip(tasks, sizes):
                    part = embeddings[cursor : cursor + size]
                    cursor += size
                    if need_norm:
                        part = self._normalize(part)
                    if not future.done():
                        future.set_result(part)
            except Exception as exc:  # noqa
                for _, _, future in tasks:
                    if not future.done():
                        future.set_exception(exc)
            finally:
                for _ in tasks:
                    self.queue.task_done()

app = FastAPI(title="Dynamic Batch Embedding Service", version="1.0.0")
embedder: OnnxEmbedder | None = None
batcher: DynamicBatcher | None = None


@app.on_event("startup")
async def startup() -> None:
    global embedder, batcher
    onnx_path = Path(os.getenv("ONNX_MODEL_PATH", DEFAULT_ONNX_PATH))
    max_batch = int(os.getenv("MAX_BATCH_SIZE", "64"))
    batch_timeout_ms = int(os.getenv("BATCH_TIMEOUT_MS", "8"))
    embedder = OnnxEmbedder(onnx_path=onnx_path, model_id=MODEL_ID, num_threads=1)
    batcher = DynamicBatcher(embedder=embedder, max_batch_size=max_batch, batch_timeout_ms=batch_timeout_ms)
    await batcher.start()


@app.on_event("shutdown")
async def shutdown() -> None:
    if batcher is not None:
        await batcher.stop()


@app.get("/health")
def health() -> dict[str, str | int]:
    return {
        "status": "ok",
        "backend": "onnxruntime+dynamic_batching",
        "queue_size": batcher.queue.qsize() if batcher is not None else -1,
    }


@app.post("/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest) -> EmbedResponse:
    assert batcher is not None
    started = time.perf_counter()
    embeddings = await batcher.submit(request.texts, normalize=request.normalize)
    latency_ms = (time.perf_counter() - started) * 1000.0
    return EmbedResponse(
        model=MODEL_ID,
        backend="onnxruntime+dynamic_batching",
        batch_size=len(request.texts),
        latency_ms=latency_ms,
        embeddings=embeddings,
    )
