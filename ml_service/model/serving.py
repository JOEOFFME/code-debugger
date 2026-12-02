"""Lazy, optional DistilBERT + PEFT/LoRA classifier.

Does not import or download heavy dependencies until predict() is called.
This classifier requires the publicly available base model as well as the
adapter and tokenizer committed in this repository.
"""
import json
import os
from functools import lru_cache
from pathlib import Path

LABELS = ("Syntax Error", "Runtime Error", "Logic Bug", "Multiple Issues")
ADAPTER_DIR = Path(__file__).resolve().parent / "lora_weights"


@lru_cache(maxsize=1)
def load_classifier():
    try:
        import torch
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "ML dependencies are not installed. Install requirements-ml.txt."
        ) from exc

    config = PeftConfig.from_pretrained(str(ADAPTER_DIR))
    base_name = config.base_model_name_or_path
    if base_name != "distilbert-base-uncased":
        raise RuntimeError(f"Unexpected adapter base model: {base_name!r}")

    # Avoid silently using an untrained classification head. The saved adapter
    # must supply the sequence classification head via modules_to_save.
    model = AutoModelForSequenceClassification.from_pretrained(
        base_name,
        num_labels=len(LABELS),
        local_files_only=os.getenv("HF_LOCAL_FILES_ONLY") == "1",
    )
    model = PeftModel.from_pretrained(model, str(ADAPTER_DIR), is_trainable=False)
    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR), local_files_only=True)
    model.eval()
    return model, tokenizer


def predict(code):
    import torch

    model, tokenizer = load_classifier()
    inputs = tokenizer(code, return_tensors="pt", truncation=True, max_length=256)
    # The stored tokenizer may emit BERT-style segment IDs, which DistilBERT
    # does not accept as a forward() parameter.
    inputs.pop("token_type_ids", None)
    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1).squeeze(0).tolist()

    winner = max(range(len(probabilities)), key=probabilities.__getitem__)
    return {
        "label": LABELS[winner],
        "confidence": round(100 * probabilities[winner], 2),
        "all_scores": {
            name: round(100 * float(probabilities[i]), 2)
            for i, name in enumerate(LABELS)
        },
        "classification_method": "distilbert_lora",
    }
