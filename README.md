# Debugger — AI Python Assistant

A Python-code debugging prototype with a **Flask API**, a tested lightweight heuristic mode, an optional experimental **DistilBERT + LoRA classifier**, and optional LLM-assisted code suggestions.

> **Implementation status:** The default Flask service uses a **heuristic classifier**. Set `CLASSIFIER_BACKEND=ml` to load the saved DistilBERT/PEFT adapter. This optional mode requires additional dependencies and access to the public base model, and its prediction quality has **not** been validated on an independent test set.

![Code Debugger runtime architecture](docs/runtime-architecture.svg)

## What works

- Browser interface at `/`, backed by `POST /api/debug`
- Deterministic Python AST syntax checking and a small set of transparently labeled warning rules
- Opt-in experimental LoRA inference using `ml_service/model/lora_weights`
- Optional remote Groq-generated fixes when `GROQ_API_KEY` is configured
- Unified diffs for suggested corrections
- `GET /health` endpoint
- Offline API smoke tests in `tests/test_app.py`
- GitHub Actions test workflow in `.github/workflows/ci.yml`

The UI's **similar-bug search** and **attention heatmap** are not yet wired to the Flask mode. The separate experimental notebook/Gradio code is not connected to this deployment.

## Run locally

Python 3.11 is recommended.

```bash
git clone https://github.com/JOEOFFME/code-debugger.git
cd code-debugger
python -m venv .venv
```

Activate the environment:

- **Windows PowerShell:** `.venv\Scripts\Activate.ps1`
- **Linux/macOS:** `source .venv/bin/activate`

Install dependencies and start:

```bash
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:8080/**. You can run the API without any Groq key; in that mode, no external code is transmitted and no LLM fix is generated.

### Optional machine-learning classifier

For the saved DistilBERT LoRA adapter, install the heavier dependency set:

```bash
pip install -r requirements-ml.txt
```

In **PowerShell**, enable it with `$env:CLASSIFIER_BACKEND="ml"`; in **bash/zsh**, use `export CLASSIFIER_BACKEND=ml`. Then start `python app.py`.

The adapter is stored in `ml_service/model/lora_weights/`, and the base model is `distilbert-base-uncased`. A real model-loading and prediction smoke test passed on GitHub Actions; inspection of the saved adapter confirmed both `classifier` and `pre_classifier` weights are present. This verifies loading and inference, **not accuracy or calibration**. On first use, the Transformers library downloads that public base model unless it is cached or `HF_LOCAL_FILES_ONLY=1` is set. If the base model, adapter, or dependencies are unavailable, the API returns HTTP **503** rather than pretending a heuristic prediction came from ML. The returned model probabilities are **uncalibrated**.

The lightweight Docker image intentionally excludes ML dependencies. To build an ML-capable image:

```bash
docker build --build-arg INSTALL_ML=true -t code-debugger-ml .
docker run --rm -p 8080:8080 -e CLASSIFIER_BACKEND=ml code-debugger-ml
```

The ML image is substantially larger. Allow for base-model download on first classification. Container execution in ML mode has not yet been validated; the lightweight container was successfully built and health-checked in CI.

### Evaluate the classifier

Use a **separate, independently labeled JSON array** with entries like `{"code": "print(1)", "label": 0}` (integer label IDs: 0 Syntax Error, 1 Runtime Error, 2 Logic Bug, 3 Multiple Issues). Then run:

```bash
python scripts/evaluate_classifier.py --input path/to/heldout.json --output reports/ml_evaluation.json
```

The script produces accuracy, macro F1, per-class scores, and a confusion matrix. Generate a visualization directly from those measured counts with:

```bash
python -m scripts.plot_evaluation --input reports/ml_evaluation.json --output reports/confusion-matrix.svg
```

Do not publish the resulting plot as evidence of generalization until the input dataset is independently held out. The committed `ml_service/model/full_dataset.json` is **not** accepted as a test set because it may contain examples used during training. No independent evaluation numbers are currently claimed. **Important:** the classifier was trained for four bug categories and has no explicit "No Bug" class, so it can assign a bug label even to valid code. The real inference smoke test classified a syntactically valid addition function as `Logic Bug`; this is a functional smoke test, not evidence of accuracy.

### Optional LLM fixes

Set the `GROQ_API_KEY` environment variable in your terminal before launching the service. Only provide source code that you are authorized to transmit to an external provider. The current Flask server does not automatically read `.env`; environment variables must be set in the shell or loaded by your deployment platform.

### API example

```bash
curl -X POST http://127.0.0.1:8080/api/debug -H "Content-Type: application/json" -d '{"code":"def f(x)\n    return x"}'
```

The response includes `label`, `classification_method`, `all_scores`, `explanation`, `fixed_code`, `diff`, `similar`, and `attention`. In heuristic mode, `confidence` is `null` and `all_scores` contains indicator values (0/100), **not trained-model probabilities**. With `CLASSIFIER_BACKEND=ml`, the response includes experimental, uncalibrated softmax percentages and identifies the backend in `classification_method`.

## Test

```bash
python -m unittest discover -s tests -v
```

The [GitHub Actions workflow](.github/workflows/ci.yml) runs syntax checks and API tests without accessing Groq or downloading ML models.

## Deployment

The root `Dockerfile` and `Procfile` now point to the restored `app:app` Flask application:

```bash
docker build -t code-debugger .
docker run --rm -p 8080:8080 code-debugger
```

This command is documented from repository configuration; the container itself has **not** been built or smoke-tested in this review. Configure secrets on the hosting platform and apply appropriate access controls for public deployment.

## Experimental research code

- `frontend/app.py`: standalone Gradio prototype with ML-oriented features; **not** the Flask entrypoint
- `ml_service/model/`: classifier and adapter-related research artifacts
- `backend/groq_fixer.py`: optional Groq suggestion integration
- `notebooks/`: modeling and prototype development work
- `templates/index.html`: deployed Flask interface

The Flask ML integration now uses a separate, lazy-loading serving module. Training notebooks and legacy inference scripts still contain environment-specific paths and are not the production entrypoint.

## Security and limitations

- Python snippets are analyzed as text; **submitted code is never executed** by the Flask service.
- The rule-based classifier can miss bugs or raise false alarms. Labels are **not reliable correctness judgments**.
- Optional Groq suggestions are generated by a remote model, may be wrong, and should be tested before use.
- Do not submit confidential, proprietary, or security-sensitive code to a third-party LLM.
- This demo lacks user authentication and rate limiting; put those controls in place before exposing it publicly.
