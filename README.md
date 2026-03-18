# Оптимизация Inference Pipeline

**Автор**: Григорьева Василиса

Проект — учебная реализация ДЗ по MLOps для модели эмбеддингов `sergeyzh/rubert-mini-frida` на CPU.

Цель: сравнить 3 уровня оптимизации:

1. базовый инференс через `transformers`;
2. инференс через `onnxruntime`;
3. инференс через `onnxruntime` + динамическое батчирование.

## Архитектура на верхнем уровне

- **API-слой** (`services/`): FastAPI-приложения с endpoint'ами `/health` и `/embed`.
- **Inference-слой** (`src/`): загрузка модели, токенизация, pooling, нормализация, ONNX-сессия.
- **Эксплуатационные скрипты** (`scripts/`): экспорт модели в ONNX и запуск бенчмарков.
- **Артефакты и отчеты** (`data/`, `reports/`): ONNX-файл, результаты замеров и итоговый отчет.

## Структура репозитория

```text
model_platform/
├── services/
│   ├── baseline_app.py        # Часть 1: FastAPI + transformers
│   ├── onnx_app.py            # Часть 2: FastAPI + onnxruntime
│   └── dynamic_batch_app.py   # Часть 3: FastAPI + очередь + worker
├── src/
│   ├── embedders.py           # BaselineEmbedder и OnnxEmbedder
│   └── schemas.py             # Pydantic-схемы запроса/ответа
├── scripts/
│   ├── load_model_transformers.py  # Базовая проверка загрузки модели
│   ├── export_to_onnx.py           # Конвертация HF -> ONNX
│   ├── benchmark_http.py           # Бенч одного сервиса
│   └── run_benchmarks.py           # Полный прогон всех сценариев
├── data/onnx/                 # ONNX-модель
├── reports/                   # JSON-результаты и отчет
├── requirements.txt
└── README.md
```

## Быстрый старт

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python3.13 -m pip install -r requirements.txt
```

Проверка загрузки модели:

```bash
python3.13 scripts/load_model_transformers.py
```

## Запуск сервисов

Часть 1 (baseline):

```bash
python3.13 -m uvicorn services.baseline_app:app --host 127.0.0.1 --port 8001
```

Часть 2 (onnx):

```bash
python3.13 scripts/export_to_onnx.py --output data/onnx/rubert-mini-frida.onnx
ONNX_MODEL_PATH=data/onnx/rubert-mini-frida.onnx \
python3.13 -m uvicorn services.onnx_app:app --host 127.0.0.1 --port 8002
```

Часть 3 (dynamic batching):

```bash
ONNX_MODEL_PATH=data/onnx/rubert-mini-frida.onnx \
MAX_BATCH_SIZE=64 \
BATCH_TIMEOUT_MS=8 \
python3.13 -m uvicorn services.dynamic_batch_app:app --host 127.0.0.1 --port 8003
```

## Бенчмарки и отчет

Один сервис:

```bash
python3.13 scripts/benchmark_http.py --url http://127.0.0.1:8002/embed
```

Полный прогон:

```bash
python3.13 scripts/run_benchmarks.py --duration-s 30 --concurrency 16 --request-batch-size 4
```

Основные результаты:

- `reports/benchmarks_summary.json`
- `reports/homework_report.md`
