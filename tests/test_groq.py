"""Groq integration contract tests; never contact the external service."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from backend import groq_fixer


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    @property
    def chat(self):
        return self

    @property
    def completions(self):
        return self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content=self.reply))
        ])


class GroqContractTests(unittest.TestCase):
    def test_parser_extracts_fixed_code_and_explanation(self):
        reply = (
            "## Explanation\nLine 1 is missing a colon.\n\n"
            "## Fixed Code\n```python\ndef f():\n    return 1\n```"
        )
        fake = FakeClient(reply)
        with patch("backend.groq_fixer._make_client", return_value=fake):
            result = groq_fixer.fix_with_groq("def f()\n    return 1", "Syntax Error")
        self.assertEqual(result["fixed_code"], "def f():\n    return 1")
        self.assertIn("missing a colon", result["explanation"])
        self.assertEqual(len(fake.calls), 1)
        self.assertIn("Syntax Error", fake.calls[0]["messages"][1]["content"])

    def test_error_response_does_not_echo_secrets_or_original_as_fix(self):
        with patch("backend.groq_fixer._make_client", side_effect=RuntimeError("sensitive error")):
            result = groq_fixer.fix_with_groq("x=1", "Logic Bug")
        self.assertEqual(result["fixed_code"], "")
        self.assertNotIn("sensitive error", result["explanation"])

    def test_diff(self):
        diff = groq_fixer.generate_diff("x=1\n", "x=2\n")
        self.assertIn("-x=1", diff)
        self.assertIn("+x=2", diff)


if __name__ == "__main__":
    unittest.main()
