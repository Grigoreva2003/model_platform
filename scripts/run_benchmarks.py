from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
EXPORT_SCRIPT = ROOT / "scripts" / "export_to_onnx.py"
BENCH_SCRIPT = ROOT / "scripts" / "benchmark_http.py"
REPORT_DIR = ROOT / "reports"
ONNX_PATH = ROOT / "data" / "onnx" / "rubert-mini-frida.onnx"
SCENARIOS = [
    ("baseline", "services.baseline_app:app", 8001, None),
    ("onnx", "services.onnx_app:app", 8002, {"ONNX_MODEL_PATH": str(ONNX_PATH)}),
    (
        "dynamic_batch",
        "services.dynamic_batch_app:app",
        8003,
        {"ONNX_MODEL_PATH": str(ONNX_PATH), "MAX_BATCH_SIZE": "64", "BATCH_TIMEOUT_MS": "8"},
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all benchmarks for homework")
    parser.add_argument("--duration-s", type=int, default=30)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--request-batch-size", type=int, default=4)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    return parser.parse_args()


def wait_health(url: str, timeout_s: int = 120) -> None:
    started = time.time()
    with httpx.Client(timeout=5.0) as client:
        while time.time() - started < timeout_s:
            try:
                response = client.get(url)
                if response.status_code == 200:
                    return
            except Exception:  # noqa
                pass
            time.sleep(0.5)
    raise TimeoutError(f"Service did not become healthy in {timeout_s}s: {url}")


def run_command(command: list[str], env: dict[str, str] | None = None) -> None:
    subprocess.run(command, check=True, cwd=ROOT, env=env)


def run_benchmark(url: str, pid: int, output_path: Path, args: argparse.Namespace) -> dict[str, Any]:
    command = [
        sys.executable,
        str(BENCH_SCRIPT),
        "--url",
        url,
        "--duration-s",
        str(args.duration_s),
        "--concurrency",
        str(args.concurrency),
        "--request-batch-size",
        str(args.request_batch_size),
        "--pid",
        str(pid),
        "--output",
        str(output_path),
    ]
    run_command(command)
    return json.loads(output_path.read_text(encoding="utf-8"))


def start_uvicorn(app_path: str, port: int, extra_env: dict[str, str] | None = None) -> subprocess.Popen[str]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        app_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        "1",
        "--log-level",
        "warning",
    ]
    return subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    args = parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not ONNX_PATH.exists():
        print("ONNX model not found, exporting...")
        run_command([sys.executable, str(EXPORT_SCRIPT), "--output", str(ONNX_PATH)])

    all_results: dict[str, dict[str, Any]] = {}

    for name, app_path, port, env in SCENARIOS:
        print(f"Running scenario: {name}")
        proc = start_uvicorn(app_path=app_path, port=port, extra_env=env)
        try:
            wait_health(f"http://{args.host}:{port}/health", timeout_s=180)
            output_path = REPORT_DIR / f"bench_{name}.json"
            result = run_benchmark(
                url=f"http://{args.host}:{port}/embed",
                pid=proc.pid,
                output_path=output_path,
                args=args,
            )
            all_results[name] = result
        finally:
            proc.terminate()
            proc.wait(timeout=20)

    aggregate_path = REPORT_DIR / "benchmarks_summary.json"
    aggregate_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\nFinal summary:")
    print(json.dumps(all_results, ensure_ascii=False, indent=2))
    print(f"Saved: {aggregate_path}")


if __name__ == "__main__":
    main()
