# Debugger — AI Python Assistant

An AI-assisted Python debugging project designed to classify code issues, explain errors, and suggest fixes.

## Features described in this project

- Bug classification (syntax, runtime, logic, and mixed issues) using CodeBERT-based modeling.
- LLM-assisted explanations and code fixes.
- Unified diffs, session-level semantic search, and attention visualization.

## Current repository layout

```text
code-debugger/
├── backend/
│   ├── groq_fixer.py
│   └── README.txt
├── frontend/
├── ml_service/
│   └── model/
├── templates/
├── notebooks/
├── 01_setup.ipynb
├── requirements.txt
├── Dockerfile
├── Procfile
├── ci.yml
└── .env.example
```

## Setup for development

```bash
git clone https://github.com/JOEOFFME/code-debugger.git
cd code-debugger
python -m venv .venv
```

Activate the virtual environment:

- **Windows PowerShell:** `.venv\Scripts\Activate.ps1`
- **macOS/Linux:** `source .venv/bin/activate`

Then install dependencies and configure local environment variables:

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and supply your own required API key(s). Do **not** commit the populated `.env` file.

### Application startup status

**Important:** The repository currently does **not** contain the root-level `app.py` referenced by its `Procfile`, `Dockerfile`, and former README. Therefore, commands such as `python app.py`, `gunicorn app:app`, and the current Docker image startup should **not** be presented as working.

The project can be inspected through its notebooks and component directories, but an application entrypoint must be restored or the deployment configuration updated before the full app can be launched.

## What needs completing

1. Restore a working Flask/FastAPI entrypoint, or update deployment files to point to the existing implementation.
2. Move `ci.yml` into `.github/workflows/ci.yml` and replace its root-level `app.py`/`groq_fixer.py` references with paths that actually exist.
3. Add a smoke test and verify the documented startup steps.
4. Add a screenshot or demo after a successful local run.

## Security and model limitations

Do not upload confidential source code to third-party LLM APIs without authorization. Automatically generated fixes should be reviewed and tested before use. Classification and code changes can be incorrect.
