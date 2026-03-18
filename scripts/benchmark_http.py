from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import psutil

DEFAULT_TEXTS = [
    "Привет, как дела?",
    "Сегодня отличная погода для прогулки.",
    "Модель должна быстро считать эмбеддинги.",
    "FastAPI удобен для прототипирования inference-сервисов.",
    "ONNX Runtime ускоряет CPU-инференс.",
    "Динамический батчинг повышает throughput при высокой нагрузке.",
    "Этот текст нужен для генерации запроса.",
    "Проверяем задержку и использование памяти.",
    "Семантическая близость зависит от качества эмбеддингов.",
    "В отчете важно обосновать выбор метрик.",
]


@dataclass
class ResourceStats:
    cpu_samples: list[float]
    rss_samples_mb: list[float]

    @classmethod
    def empty(cls) -> "ResourceStats":
        return cls(cpu_samples=[], rss_samples_mb=[])

    def as_dict(self) -> dict[str, float | None]:
        return {
            "cpu_avg_pct": statistics.fmean(self.cpu_samples) if self.cpu_samples else None,
            "cpu_max_pct": max(self.cpu_samples) if self.cpu_samples else None,
            "rss_avg_mb": statistics.fmean(self.rss_samples_mb) if self.rss_samples_mb else None,
            "rss_max_mb": max(self.rss_samples_mb) if self.rss_samples_mb else None,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark embedding HTTP service")
    parser.add_argument("--url", type=str, required=True, help="Example: http://127.0.0.1:8000/embed")
    parser.add_argument("--duration-s", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--request-batch-size", type=int, default=4)
    parser.add_argument("--warmup-requests", type=int, default=20)
    parser.add_argument("--pid", type=int, default=None, help="Service PID to sample CPU/RSS")
    parser.add_argument("--texts-file", type=Path, default=None, help="Text file with one input per line")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save JSON result")
    return parser.parse_args()


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    data = sorted(values)
    idx = (len(data) - 1) * q
    lower = int(idx)
    upper = min(lower + 1, len(data) - 1)
    weight = idx - lower
    return data[lower] * (1 - weight) + data[upper] * weight


def load_texts(path: Path | None) -> list[str]:
    if path is None:
        return DEFAULT_TEXTS
    raw = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    texts = [line for line in raw if line]
    if not texts:
        raise ValueError("texts-file is empty")
    return texts


async def monitor_resources(pid: int, stop_event: asyncio.Event) -> ResourceStats:
    process = psutil.Process(pid)
    process.cpu_percent(interval=None)
    cpu_samples: list[float] = []
    rss_samples: list[float] = []
    while not stop_event.is_set():
        try:
            cpu_samples.append(process.cpu_percent(interval=None))
            rss_samples.append(process.memory_info().rss / (1024 * 1024))
        except psutil.Error:
            break
        await asyncio.sleep(0.2)
    return ResourceStats(cpu_samples=cpu_samples, rss_samples_mb=rss_samples)


async def benchmark(args: argparse.Namespace) -> dict[str, float | int | None]:
    texts = load_texts(args.texts_file)
    latencies_ms: list[float] = []
    request_counter = 0
    text_counter = 0
    errors = 0
    lock = asyncio.Lock()
    stop_event = asyncio.Event()

    async def send_one(client: httpx.AsyncClient) -> None:
        nonlocal request_counter, text_counter, errors
        payload_texts = [random.choice(texts) for _ in range(args.request_batch_size)]
        payload = {"texts": payload_texts, "normalize": True}
        started = time.perf_counter()
        try:
            response = await client.post(args.url, json=payload)
            response.raise_for_status()
            _ = response.json()
            latency = (time.perf_counter() - started) * 1000.0
            async with lock:
                latencies_ms.append(latency)
                request_counter += 1
                text_counter += len(payload_texts)
        except Exception:  # noqa
            async with lock:
                errors += 1

    async with httpx.AsyncClient(timeout=30.0) as client:
        for _ in range(args.warmup_requests):
            await send_one(client)

        resource_task = None
        if args.pid is not None:
            resource_task = asyncio.create_task(monitor_resources(args.pid, stop_event))

        started = time.perf_counter()

        async def worker() -> None:
            while (time.perf_counter() - started) < args.duration_s:
                await send_one(client)

        workers = [asyncio.create_task(worker()) for _ in range(args.concurrency)]
        await asyncio.gather(*workers)
        elapsed = time.perf_counter() - started

        stop_event.set()
        resources = ResourceStats.empty()
        if resource_task is not None:
            resources = await resource_task

    result: dict[str, float | int | None] = {
        "duration_s": round(elapsed, 3),
        "concurrency": args.concurrency,
        "request_batch_size": args.request_batch_size,
        "requests_total": request_counter,
        "texts_total": text_counter,
        "errors_total": errors,
        "throughput_rps": request_counter / elapsed if elapsed > 0 else 0.0,
        "throughput_tps": text_counter / elapsed if elapsed > 0 else 0.0,
        "latency_p50_ms": percentile(latencies_ms, 0.50),
        "latency_p95_ms": percentile(latencies_ms, 0.95),
        "latency_p99_ms": percentile(latencies_ms, 0.99),
    }
    result.update(resources.as_dict())
    return result


def main() -> None:
    args = parse_args()
    result = asyncio.run(benchmark(args))
    output = json.dumps(result, ensure_ascii=False, indent=2)
    print(output)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
