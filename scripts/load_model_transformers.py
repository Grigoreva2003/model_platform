from transformers import AutoModel, AutoTokenizer

MODEL_ID = "sergeyzh/rubert-mini-frida"


def main() -> None:
    # Load model directly
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID)
    print("Tokenizer and model are loaded successfully.")
    print(f"Model hidden size: {model.config.hidden_size}")
    print(f"Vocab size: {tokenizer.vocab_size}")


if __name__ == "__main__":
    main()
