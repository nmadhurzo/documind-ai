# DocuMind AI

A bilingual (Bangla + English) document research assistant built on a Retrieval-Augmented Generation (RAG) pipeline: upload documents, ask questions, get answers grounded in the documents with page-level citations.

> **Status:** Phase 1 of 15: backend skeleton. A full README (architecture, evaluation results, screenshots) comes in Phase 15.

## Quick start (backend)

Requirements: Python 3.13, macOS/Linux.

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
uvicorn app.main:app --reload
```

Then open <http://127.0.0.1:8000/api/v1/health> or the interactive API docs at <http://127.0.0.1:8000/docs>.

Run the tests:

```bash
cd backend
pytest
```

## Project layout

```
backend/
  app/
    main.py          app factory, middleware, router registration
    core/            settings (.env) and logging
    api/routes/      HTTP endpoints
    schemas/         Pydantic request/response models
  tests/             pytest test suite
```
