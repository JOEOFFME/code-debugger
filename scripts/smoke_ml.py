"""Real-model smoke test; requires requirements-ml.txt and network/cache."""
import math
from ml_service.model.serving import predict, LABELS

sample = "def add(a, b):\n    return a + b"
result = predict(sample)
assert result["classification_method"] == "distilbert_lora"
assert result["label"] in LABELS
assert result["confidence"] is not None
assert all(math.isfinite(value) for value in result["all_scores"].values())
assert abs(sum(result["all_scores"].values()) - 100) < 0.1
print("Loaded saved LoRA adapter and successfully computed prediction.")
print("Predicted class:", result["label"])
print("Probabilities:", result["all_scores"])
print("Note: smoke test is not a model accuracy evaluation.")
