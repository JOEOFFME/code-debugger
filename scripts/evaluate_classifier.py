"""Evaluate selected classifier on a separate labeled JSON file.

Input schema: list of {"code": "Python snippet", "label": integer 0..3}.
Never interpret scores on the repository's training/generated dataset as
independent test performance.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

# Support running this file directly from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LABELS = ("Syntax Error", "Runtime Error", "Logic Bug", "Multiple Issues")


def score_rows(rows, predict):
    cm = [[0] * 4 for _ in range(4)]
    for row in rows:
        code, truth = row["code"], row["label"]
        if not isinstance(code, str) or type(truth) is not int or truth not in range(4):
            raise ValueError("Each row needs string 'code' and integer 'label' in 0..3")
        result = predict(code)
        predicted = LABELS.index(result["label"])
        cm[truth][predicted] += 1

    count = sum(sum(row) for row in cm)
    if not count:
        raise ValueError("Evaluation dataset is empty")
    correct = sum(cm[i][i] for i in range(4))
    per_class = {}
    for i, name in enumerate(LABELS):
        tp = cm[i][i]
        support = sum(cm[i])
        predicted = sum(row[i] for row in cm)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
    return {
        "n": count,
        "accuracy": round(correct / count, 4),
        "macro_f1": round(sum(r["f1"] for r in per_class.values()) / 4, 4),
        "confusion_matrix": cm,
        "labels": LABELS,
        "per_class": per_class,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="Independent labeled JSON")
    parser.add_argument("--output", type=Path, default=Path("reports/ml_evaluation.json"))
    args = parser.parse_args()
    if args.input.resolve() == (
        Path(__file__).resolve().parents[1] / "ml_service/model/full_dataset.json"
    ).resolve():
        parser.error("The committed generated/training dataset is not an independent test set.")
    from ml_service.model.serving import predict
    rows = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        parser.error("Expected a JSON array of labeled rows.")
    result = score_rows(rows, predict)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
