from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "sergeyzh/rubert-mini-frida"
MAX_LENGTH = 512


def _mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = (last_hidden_state * mask).sum(dim=1)
    sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def _mean_pooling_np(last_hidden_state: np.ndarray, attention_mask: np.ndarray) -> np.ndarray:
    mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
    masked = last_hidden_state * mask
    sum_embeddings = np.sum(masked, axis=1)
    sum_mask = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
    return sum_embeddings / sum_mask


def _l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.clip(norms, a_min=1e-12, a_max=None)
    return embeddings / norms


@dataclass
class BaselineEmbedder:
    model_id: str = MODEL_ID
    max_length: int = MAX_LENGTH
    num_threads: int = 1

    def __post_init__(self) -> None:
        torch.set_num_threads(self.num_threads)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModel.from_pretrained(self.model_id)
        self.model.eval()
        self.model.to("cpu")

    def encode(self, texts: Sequence[str], normalize: bool = True) -> list[list[float]]:
        if not texts:
            return []

        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        with torch.inference_mode():
            outputs = self.model(**encoded)
            pooled = _mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])
            embeddings = pooled.cpu().numpy().astype(np.float32)

        if normalize:
            embeddings = _l2_normalize(embeddings)
        return embeddings.tolist()


@dataclass
class OnnxEmbedder:
    onnx_path: Path
    model_id: str = MODEL_ID
    max_length: int = MAX_LENGTH
    num_threads: int = 1

    def __post_init__(self) -> None:
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = self.num_threads
        options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = [i.name for i in self.session.get_inputs()]

    def _prepare_inputs(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        attention_mask = encoded["attention_mask"].astype(np.int64)
        token_type_ids = encoded.get("token_type_ids")
        if token_type_ids is None:
            token_type_ids = np.zeros_like(attention_mask, dtype=np.int64)
        else:
            token_type_ids = token_type_ids.astype(np.int64)

        full_inputs = {
            "input_ids": encoded["input_ids"].astype(np.int64),
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        }
        return {name: full_inputs[name] for name in self.input_names}

    def encode(self, texts: Sequence[str], normalize: bool = True) -> list[list[float]]:
        if not texts:
            return []

        inputs = self._prepare_inputs(texts)
        output = self.session.run(None, inputs)[0]
        pooled = _mean_pooling_np(output.astype(np.float32), inputs["attention_mask"])
        if normalize:
            pooled = _l2_normalize(pooled)
        return pooled.tolist()
