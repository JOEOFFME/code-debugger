---
base_model: distilbert-base-uncased
library_name: peft
tags:
- distilbert
- lora
- code-classification
- peft
---

# DistilBERT LoRA — Python Bug Category Classification

This directory contains a saved **PEFT LoRA sequence-classification adapter** for the publicly available `distilbert-base-uncased` base model. It is one component of the Code Debugger research project.

## Files

- `adapter_config.json`: adapter configuration (rank 8, alpha 32, query/value projections)
- `adapter_model.safetensors`: saved adapter/head parameters
- `tokenizer.json` and `tokenizer_config.json`: tokenizer assets
- `checkpoint-*/`: historical training checkpoints

The adapter configuration records `peft_version: 0.18.1`, `task_type: SEQ_CLS` and `modules_to_save: ["classifier", "score"]`.

## Labels

| ID | Label |
| --- | --- |
| 0 | Syntax Error |
| 1 | Runtime Error |
| 2 | Logic Bug |
| 3 | Multiple Issues |

These labels come from the project's `ml_service/model/dataset.py` and inference code.

## Inference

From the repository root, with Python 3.11:

```bash
pip install -r requirements-ml.txt
python -m scripts.smoke_ml
```

To use the model through the Flask API set `CLASSIFIER_BACKEND=ml` and run `python app.py`. The base model may be downloaded from Hugging Face on first use, and network access/cache is required.

The loader is `ml_service/model/serving.py`. The original notebook-era `ml_service/model/inference.py` includes a Colab-specific path and is **not** the serving entrypoint.

## Evaluation status and limitations

The saved weights do not by themselves establish predictive quality. The repository includes a generated/training dataset, but no verified **held-out, independent** labeled benchmark. Model scores in the API are raw softmax percentages and **not calibrated confidence estimates**.

Evaluate on separately labeled samples:

```bash
python scripts/evaluate_classifier.py --input path/to/heldout.json
```

The script reports confusion matrix, accuracy, macro F1 and per-class precision/recall/F1. It refuses the checked-in generated/training dataset as an evaluation input.

Do not use this model as an automated guarantee that code is bug-free or safe to execute. Predictions should be reviewed alongside actual tests, linters and static analysis.
