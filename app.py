"""Flask API for the existing templates/index.html debugger UI.

The default classifier is a transparent syntax/rule-based fallback, NOT CodeBERT.
An optional Groq key enables LLM suggestions; submitted source is then sent
to the configured external service. Code is never executed by this server.
"""
import ast
import difflib
import os
import re
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

LABELS = ("Syntax Error", "Runtime Error", "Logic Bug", "Multiple Issues")
COLORS = {
    "Syntax Error": "#ef4444",
    "Runtime Error": "#f97316",
    "Logic Bug": "#eab308",
    "Multiple Issues": "#8b5cf6",
}
# The indicators below are illustrative heuristics and are not calibrated probabilities.
RUNTIME_RULES = (
    (r"\/\s*0\b", "Possible division by zero"),
    (r"\[\s*-?\d+\s*\]", "Check fixed-index access against collection length"),
    (r"\b(?:raise|assert)\b", "Check whether execution raises an exception"),
)
LOGIC_RULES = (
    (r"\breturn\s+\w+\s*%\s*2\s*==\s*1\b", "Check whether the odd/even condition matches the function name"),
    (r"\breturn\s+\w+\s*[-+]\s*273\.15\b", "Verify the temperature conversion formula"),
)


def analyze(code):
    try:
        ast.parse(code)
    except SyntaxError as exc:
        msg = f"Python syntax error on line {exc.lineno}: {exc.msg}."
        return "Syntax Error", msg
    hits_runtime = [message for pattern, message in RUNTIME_RULES if re.search(pattern, code)]
    hits_logic = [message for pattern, message in LOGIC_RULES if re.search(pattern, code)]
    if hits_runtime and hits_logic:
        return "Multiple Issues", "; ".join(hits_runtime + hits_logic) + ". These are rule-based warnings, not verified errors."
    if hits_runtime:
        return "Runtime Error", "; ".join(hits_runtime) + ". This is a possible runtime issue, not a confirmed failure."
    if hits_logic:
        return "Logic Bug", "; ".join(hits_logic) + ". This is a possible logic issue, not a confirmed defect."
    return "Logic Bug", "Syntax parsing succeeded and no known warning pattern matched. No bug is confirmed by this heuristic analysis."


def classify_code(code):
    """Use the selected backend; never silently relabel ML failures as ML results."""
    backend = os.getenv("CLASSIFIER_BACKEND", "heuristic").strip().lower()
    if backend == "ml":
        from ml_service.model.serving import predict
        return predict(code)
    if backend != "heuristic":
        raise ValueError("CLASSIFIER_BACKEND must be 'heuristic' or 'ml'")

    label, explanation = analyze(code)
    return {
        "label": label,
        "confidence": None,
        "all_scores": {name: 100 if label == name else 0 for name in LABELS},
        "classification_method": "heuristic",
        "explanation": explanation,
    }


def make_diff(original, fixed):
    return "".join(difflib.unified_diff(
        original.splitlines(keepends=True),
        fixed.splitlines(keepends=True),
        fromfile="buggy.py", tofile="fixed.py",
    ))


def suggest_fix(code, label):
    """Return (explanation, proposed_code). No network call without an API key."""
    if not os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY") == "your_groq_api_key_here":
        return "Automated fixes are disabled until GROQ_API_KEY is configured. "             "The classification above is a non-ML heuristic; do not interpret it as a model prediction.", ""
    try:
        from backend.groq_fixer import fix_with_groq
        result = fix_with_groq(code, label)
        proposed = result.get("fixed_code") or ""
        explanation = result.get("explanation") or "No explanation returned."
        # Do not report the unchanged input as a corrected solution after API errors.
        if proposed == code:
            proposed = ""
        return explanation, proposed
    except Exception:
        app.logger.exception("Failed to generate code suggestion")
        return "The remote suggestion service failed. No code was executed or changed.", ""


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify(status="ok", classifier=os.getenv("CLASSIFIER_BACKEND", "heuristic"), llm_enabled=bool(
        os.getenv("GROQ_API_KEY") and os.getenv("GROQ_API_KEY") != "your_groq_api_key_here"
    ))


@app.post("/api/debug")
def debug():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("code"), str):
        return jsonify(error="Expected JSON with a string 'code' field."), 400
    code = data["code"]
    if not code.strip():
        return jsonify(error="Paste Python code before debugging."), 400
    if len(code) > 12000:
        return jsonify(error="Code exceeds the 12,000-character limit."), 413

    try:
        result = classify_code(code)
    except (RuntimeError, ValueError, ImportError, OSError) as exc:
        app.logger.error("Classifier unavailable: %s", type(exc).__name__)
        return jsonify(
            error="ML classifier unavailable. Check model dependencies, adapter files, "
                  "base-model download access, or set CLASSIFIER_BACKEND=heuristic."
        ), 503

    label = result["label"]
    initial_explanation = result.get("explanation", "")
    if result["classification_method"] == "distilbert_lora":
        initial_explanation = (
            "Experimental DistilBERT/LoRA classification. Model probabilities "
            "are uncalibrated and predictions have not been independently validated."
        )

    llm_explanation, fixed = suggest_fix(code, label)
    explanation = initial_explanation
    if fixed:
        explanation += " Suggestion from external LLM: " + llm_explanation
    elif os.getenv("GROQ_API_KEY") and llm_explanation:
        explanation += " " + llm_explanation

    return jsonify(
        label=label,
        confidence=result["confidence"],
        classification_method=result["classification_method"],
        badge_color=COLORS[label],
        explanation=explanation,
        all_scores=result["all_scores"],
        fixed_code=fixed,
        diff=make_diff(code, fixed) if fixed else "",
        similar=[],
        attention=None,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "8080")), debug=False)
