# Contributing to Adaptive RAG

## How to contribute

1. Open an issue to discuss the change before writing code.
2. Fork the repo and create a branch from `main`.
3. Make your change, with tests.
4. Run the checks below.
5. Open a pull request against `main`.

## Development setup

```bash
git clone https://github.com/Aryan41211/Adaptive-rag.git
cd Adaptive-Rag
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
cp .env.example .env
# Edit .env: JWT_SECRET_KEY required (>= 32 chars), OPENAI_API_KEY if using OpenAI
```

## Checks

```bash
# Lint + format
ruff check .
ruff format --check .

# Lock file matches requirements
python scripts/check_lock.py

# Tests
pytest --cov=src --cov-report=term -q

# Docker smoke test
docker build -t adaptive-rag:ci .
docker run -d --name api -p 8000:8000 \
  -e OPENAI_API_KEY=... -e JWT_SECRET_KEY=... adaptive-rag:ci
curl -sf http://127.0.0.1:8000/healthz
```

## Commit style

Use Conventional Commits: `feat(area): description`, `fix(area): description`, `docs(area): description`, `chore(deps): description`.

## Before you submit

- No new LangChain/LangGraph version bumps without testing (the 0.3.x line is pinned for a reason).
- Keep the lock file in sync with `requirements.txt` (CI enforces this).
- No uncommitted secrets or `.env` files.