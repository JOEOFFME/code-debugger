"""Unit tests for evaluation metrics computed from labeled predictions."""
import unittest
from scripts.evaluate_classifier import score_rows


class MetricsTests(unittest.TestCase):
    def test_confusion_matrix_and_f1(self):
        rows = [{"code": "a", "label": 0}, {"code": "b", "label": 1}]
        preds = iter(["Syntax Error", "Logic Bug"])
        score = score_rows(rows, lambda code: {"label": next(preds)})
        self.assertEqual(score["n"], 2)
        self.assertEqual(score["accuracy"], 0.5)
        self.assertEqual(score["confusion_matrix"][0][0], 1)
        self.assertEqual(score["confusion_matrix"][1][2], 1)

    def test_rejects_unknown_label(self):
        with self.assertRaises(ValueError):
            score_rows([{"code": "x", "label": 12}], lambda _: {"label": "Logic Bug"})


if __name__ == "__main__":
    unittest.main()
