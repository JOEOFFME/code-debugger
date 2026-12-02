"""Mock-based model integration tests; real weights are not downloaded in CI."""
import os
import unittest
from unittest.mock import patch
from app import app, classify_code
from ml_service.model import serving


class ModelIntegrationTests(unittest.TestCase):
    def test_model_selection(self):
        fake = {
            "label": "Runtime Error",
            "confidence": 77.25,
            "all_scores": {name: 25.0 for name in serving.LABELS},
            "classification_method": "distilbert_lora",
        }
        with patch.dict(os.environ, {"CLASSIFIER_BACKEND": "ml"}):
            with patch("ml_service.model.serving.predict", return_value=fake):
                res = app.test_client().post("/api/debug", json={"code": "x = 1"}).get_json()
        self.assertEqual(res["classification_method"], "distilbert_lora")
        self.assertEqual(res["confidence"], 77.25)
        self.assertIn("uncalibrated", res["explanation"])

    def test_failed_model_returns_503_not_fake_prediction(self):
        with patch.dict(os.environ, {"CLASSIFIER_BACKEND": "ml"}):
            with patch("ml_service.model.serving.predict", side_effect=RuntimeError("weights")):
                res = app.test_client().post("/api/debug", json={"code": "x=1"})
        self.assertEqual(res.status_code, 503)
        self.assertIn("classifier unavailable", res.get_json()["error"])

    def test_model_lazy_load_is_cached(self):
        self.assertTrue(callable(serving.load_classifier))
        self.assertTrue(hasattr(serving.load_classifier, "cache_info"))

    def test_default_is_heuristic(self):
        with patch.dict(os.environ, {"CLASSIFIER_BACKEND": "heuristic"}):
            self.assertEqual(classify_code("x = 1")["classification_method"], "heuristic")


if __name__ == "__main__":
    unittest.main()
