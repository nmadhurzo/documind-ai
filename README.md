# DocuMind AI

A bilingual (Bangla + English) document research assistant built on a Retrieval-Augmented Generation (RAG) pipeline: upload documents, ask questions, get answers grounded in the documents with page-level citations.

> **Status:** Phase 2 of 15: backend skeleton + PostgreSQL/pgvector database. A full README (architecture, evaluation results, screenshots) comes in Phase 15.

## Quick start (backend, macOS)

Requirements: Python 3.13, Homebrew.

### 1. Database (PostgreSQL 18 + pgvector)

```bash
brew install postgresql@18 pgvector
brew services start postgresql@18
PG=/opt/homebrew/opt/postgresql@18/bin

# App role (not a superuser) + dev and test databases
$PG/psql -h localhost -d postgres -c "CREATE ROLE documind LOGIN PASSWORD 'choose-a-password';"
$PG/createdb -h localhost -O documind documind
$PG/createdb -h localhost -O documind documind_test

# pgvector must be enabled by a superuser (your macOS user), once per database
$PG/psql -h localhost -d documind -c "CREATE EXTENSION IF NOT EXISTS vector;"
$PG/psql -h localhost -d documind_test -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

### 2. Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # then set POSTGRES_PASSWORD to the password chosen above
alembic upgrade head          # create the tables
uvicorn app.main:app --reload
```

Then open <http://127.0.0.1:8000/api/v1/health> (expect `"database": "ok"`) or the interactive API docs at <http://127.0.0.1:8000/docs>.

### 3. Tests

```bash
cd backend
pytest
```

Tests run against `documind_test` only, inside transactions that are rolled back.

## Project layout

```
backend/
  app/
    main.py          app factory, middleware, router registration
    core/            settings (.env) and logging
    api/routes/      HTTP endpoints
    schemas/         Pydantic request/response models
    db/              SQLAlchemy Base, engine, sessions
    models/          database tables: users, documents, chunks
  alembic/           database migrations (versions/ = schema history)
  tests/             pytest test suite
```
