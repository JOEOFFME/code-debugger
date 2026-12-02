"""Inspect saved safetensors metadata with only the Python standard library."""
import json
import struct
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parents[1] / "ml_service/model/lora_weights/adapter_model.safetensors"


def inspect_weights(path=WEIGHTS):
    with open(path, "rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        if length < 2 or length > 10_000_000:
            raise ValueError("Invalid safetensors metadata header length")
        metadata = json.loads(f.read(length))
    names = [name for name in metadata if name != "__metadata__"]
    return {
        "tensor_count": len(names),
        "has_classifier": any("classifier" in name for name in names),
        "has_pre_classifier": any("pre_classifier" in name for name in names),
        "pre_classifier_keys": [name for name in names if "pre_classifier" in name],
        "head_keys": [name for name in names if "classifier" in name],
    }


if __name__ == "__main__":
    print(json.dumps(inspect_weights(), indent=2))
