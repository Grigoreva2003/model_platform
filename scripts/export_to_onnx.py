from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


MODEL_ID = "sergeyzh/rubert-mini-frida"


class LastHiddenStateWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        return outputs.last_hidden_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export rubert-mini-frida to ONNX")
    parser.add_argument("--output", type=Path, default=Path("data/onnx/rubert-mini-frida.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--max-length", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).eval().to("cpu")
    wrapper = LastHiddenStateWrapper(model).eval()

    encoded = tokenizer(
        "Это пример текста для экспорта в ONNX.",
        truncation=True,
        max_length=args.max_length,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(torch.int64)
    attention_mask = encoded["attention_mask"].to(torch.int64)
    token_type_ids = encoded.get("token_type_ids")
    if token_type_ids is None:
        token_type_ids = torch.zeros_like(attention_mask, dtype=torch.int64)
    else:
        token_type_ids = token_type_ids.to(torch.int64)

    dynamic_axes = {
        "input_ids": {0: "batch_size", 1: "seq_len"},
        "attention_mask": {0: "batch_size", 1: "seq_len"},
        "token_type_ids": {0: "batch_size", 1: "seq_len"},
        "last_hidden_state": {0: "batch_size", 1: "seq_len"},
    }

    torch.onnx.export(
        wrapper,
        (input_ids, attention_mask, token_type_ids),
        str(args.output),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["last_hidden_state"],
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Saved ONNX model: {args.output}")


if __name__ == "__main__":
    main()
