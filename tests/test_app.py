"""Offline Flask API smoke tests (no Groq key or model download required)."""
import os
import unittest
from unittest.mock import patch
from app import app, analyze, make_diff


class DebuggerTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_home(self):
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_health(self):
        data = self.client.get("/health").get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["classifier"], "heuristic")

    def test_missing_payload(self):
        self.assertEqual(self.client.post("/api/debug", json={}).status_code, 400)

    def test_empty_code(self):
        self.assertEqual(self.client.post("/api/debug", json={"code": " "}).status_code, 400)

    def test_no_code_execution(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            res = self.client.post("/api/debug", json={"code": "__import__('os').system('echo HACKED')"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["fixed_code"], "")

    def test_syntax_detection(self):
        label, explanation = analyze("def greet(name)\n    print(name)")
        self.assertEqual(label, "Syntax Error")
        self.assertIn("line 1", explanation)

    def test_response_contract(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            payload = self.client.post("/api/debug", json={"code": "x=1"}).get_json()
        self.assertEqual(payload["classification_method"], "heuristic")
        self.assertIsNone(payload["confidence"])
        for key in ("label", "all_scores", "badge_color", "explanation", "fixed_code", "similar", "diff", "attention"):
            self.assertIn(key, payload)

    def test_diff(self):
        self.assertIn("+x=2", make_diff("x=1\n", "x=2\n"))


if __name__ == "__main__":
    unittest.main()
