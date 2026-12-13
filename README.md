# DocuMind AI

[![CI](https://github.com/nmadhurzo/documind-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/nmadhurzo/documind-ai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)
![React 19](https://img.shields.io/badge/react-19-61DAFB)

A bilingual (Bangla and English) document question-answering system that runs
entirely on your own machine. Upload PDFs, Word or text files, ask a question in
either language, and get an answer that cites the document and page it came from,
or a clear refusal when the documents don't contain the answer.
No paid APIs, and no data leaves the computer.

![DocuMind answering a Bangla question from an English handbook and an English question from a Bangla report, with the cited Bangla source open on the right](docs/images/screenshot.png)

*A Bangla question answered from an English handbook, and an English question
answered from a Bangla report. The cited source is open on the right.*

## Features

- **Hybrid retrieval:** dense vectors (`bge-m3` in pgvector) and BM25 with a
  Bangla-aware tokenizer, fused with Reciprocal Rank Fusion and reranked by a
  cross-encoder
- **Cross-lingual search:** questions and documents can be in different languages
- **Document ingestion:** PDF, DOCX and TXT, with Tesseract OCR for scanned pages
  and for Bangla PDFs whose text layer is broken by legacy fonts
- **Grounded answers:** every claim is cited as `[n]` with file name and page;
  citation numbers are checked against the sources actually given to the model
- **Abstention:** below an evidence threshold the system says so instead of guessing
- **Conversations:** follow-up questions are rewritten into standalone queries
- **Multi-user:** Argon2 + JWT authentication, per-user isolation enforced in every
  SQL query, rate-limited login, validated uploads
- **Measured:** an evaluation suite comparing four retrieval configurations
  ([results](backend/evaluation/results/report-retrieval.md))

## Architecture

```mermaid
flowchart LR
    subgraph Browser
        UI["React + TypeScript + Tailwind<br/>upload · chat · citation viewer"]
    end

    subgraph API["FastAPI backend"]
        AUTH["Auth<br/>Argon2 + JWT"]
        UP["Upload + validation"]
        ING["Background ingestion<br/>extract → OCR → chunk → embed"]
        RAG["Chat pipeline"]
    end

    subgraph Retrieval
        VEC["Vector search<br/>bge-m3 + pgvector HNSW"]
        BM["BM25<br/>Bangla-aware tokenizer"]
        RRF["Reciprocal Rank Fusion"]
        RR["Cross-encoder rerank<br/>bge-reranker-v2-m3"]
    end

    DB[("PostgreSQL 18<br/>+ pgvector")]
    FS[("File storage")]
    LLM["Ollama<br/>gemma3:4b (local)"]
    TES["Tesseract OCR<br/>ben + eng"]

    UI -- "REST /api/v1" --> AUTH & UP & RAG
    UP --> FS
    UP --> ING
    ING --> TES
    ING --> DB
    RAG -- "rewrite follow-up" --> LLM
    RAG --> VEC & BM
    VEC --> DB
    BM --> DB
    VEC & BM --> RRF --> RR
    RR -- "top 5 above threshold" --> LLM
    LLM -- "answer with [n]" --> RAG
    RAG -- "verified citations" --> UI
```

**What happens when you ask a question**

1. *Follow-up?* With earlier messages, the LLM rewrites the question so it stands on its own.
2. *Retrieve:* vector search and BM25 each return 30 candidates from **your** documents only.
3. *Fuse:* Reciprocal Rank Fusion merges the two rankings.
4. *Rerank:* a cross-encoder re-scores the candidates; below the evidence threshold the
   app answers "insufficient evidence" without calling the LLM.
5. *Generate:* the top 5 passages go to the local LLM as numbered sources, with rules
   to use only them and cite `[n]`, answering in the question's language.
6. *Verify:* invalid citation numbers are stripped; uncited answers are flagged.

Each stage is explained in **[docs/how-rag-works.md](docs/how-rag-works.md)**.

## Tech stack

| Layer | Tools |
|---|---|
| Backend | Python 3.13, FastAPI, Pydantic, SQLAlchemy 2, Alembic |
| Database | PostgreSQL 18 + pgvector (HNSW, cosine) |
| Documents | PyMuPDF, python-docx, Tesseract OCR (Bangla + English) |
| Retrieval | sentence-transformers: `BAAI/bge-m3` embeddings, `BAAI/bge-reranker-v2-m3` reranker, BM25 (own implementation) |
| LLM | Ollama, `gemma3:4b` (any Ollama model works) |
| Frontend | React 19, TypeScript, Tailwind CSS 4, Vite |
| Quality | pytest (170+ tests), Vitest, oxlint, custom + RAGAS-style evaluation |
| Ops | Docker Compose, GitHub Actions CI, Git |

## Evaluation

Measured with `backend/evaluation/run_eval.py` on a small, original, **fictional**
bilingual corpus: 6 documents, including a Bangla PDF that needs OCR and two
distractor documents on the same topics with different facts. The questions are
28 answerable (English, Bangla and cross-lingual), 6 unanswerable, and 3
follow-ups. Facts are invented so the LLM can't answer from memory.

**Retrieval** (28 answerable questions, top-5):

| Config | Hit@1 | Hit@5 | MRR | p50 latency |
|---|---|---|---|---|
| Vector (bge-m3) | 89% | 100% | 0.946 | 27 ms |
| BM25 | 79% | 79% | 0.786 | 1 ms |
| Hybrid (RRF) | 82% | 100% | 0.884 | 25 ms |
| **Hybrid + rerank** | **100%** | **100%** | **1.000** | 500 ms |

BM25 alone misses the cross-lingual questions (no shared words). Plain RRF
*lowers* rank-1 accuracy versus vector search, because BM25 votes for the
keyword-similar distractor documents. The reranker corrects this, so it is enabled by default.

**Answers:** `run_eval.py` also measures answer correctness, refusal on
unanswerable questions, citation accuracy, RAGAS-style faithfulness and answer
relevance. A full run takes about an hour on the 8 GB development machine and
**hasn't been completed yet**, so no answer-quality numbers are claimed here.

Full retrieval report with per-language numbers, evidence-threshold analysis and
limitations: **[backend/evaluation/results/report-retrieval.md](backend/evaluation/results/report-retrieval.md)**.
This is a small test set: the numbers show how the pieces compare, not how
accurate the system is on your documents.

## Getting started (macOS, native)

Requirements: macOS on Apple Silicon (8 GB RAM minimum, 16 GB recommended),
[Homebrew](https://brew.sh), Python 3.13, Node 20.19+ / 22+, about 10 GB of free disk for models.

### 1. Install services

```bash
brew install postgresql@18 pgvector tesseract ollama
brew services start postgresql@18
brew services start ollama
ollama pull gemma3:4b
```

Bangla OCR data (15 MB, instead of `tesseract-lang`, which installs 130+ languages and ~650 MB):

```bash
mkdir -p backend/tessdata
cp /opt/homebrew/share/tessdata/{eng,osd}.traineddata backend/tessdata/
curl -L -o backend/tessdata/ben.traineddata https://github.com/tesseract-ocr/tessdata_fast/raw/4.1.0/ben.traineddata
```

### 2. Database

```bash
PG=/opt/homebrew/opt/postgresql@18/bin
$PG/psql -h localhost -d postgres -c "CREATE ROLE documind LOGIN PASSWORD 'choose-a-password';"
$PG/createdb -h localhost -O documind documind
$PG/createdb -h localhost -O documind documind_test
# pgvector must be enabled by a superuser (your macOS user), once per database:
$PG/psql -h localhost -d documind -c "CREATE EXTENSION IF NOT EXISTS vector;"
$PG/psql -h localhost -d documind_test -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

### 3. Backend

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
```

Edit `backend/.env`: set `POSTGRES_PASSWORD` to the password above and
`JWT_SECRET_KEY` to the output of `python3 -c "import secrets; print(secrets.token_urlsafe(48))"`.

```bash
alembic upgrade head
uvicorn app.main:app --reload
```

The first upload or question downloads the embedding and reranker models
(~4.6 GB) from Hugging Face. After that first download, set `MODELS_LOCAL_FILES_ONLY=true`
in `.env`: the app then never touches the network, and the `transformers`
library won't fetch an extra 2.3 GB safetensors copy of bge-m3 on later starts.

### 4. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>, create an account, upload a document and ask a question.

### Tests

```bash
cd backend && pytest              # ~165 tests, fake models, ~8 s
cd backend && pytest -m model     # real models: bge-m3, reranker, Ollama
cd frontend && npm test           # Vitest
```

Backend tests use the `documind_test` database; each test runs in a transaction
that is rolled back. API tests swap the AI models for small deterministic fakes,
so they test *our* logic quickly; `-m model` tests check the real models behave
as the design assumes (cross-lingual similarity, reranking, grounded Bangla
answers, prompt-injection resistance).

### Evaluation

```bash
cd backend
python evaluation/build_corpus.py         # creates the test documents
python evaluation/run_eval.py --retrieval-only   # ~1 min
python evaluation/run_eval.py                    # full, with the LLM (slow on 8 GB)
```

## Docker

`docker-compose.yml` runs PostgreSQL + pgvector, the backend (with Tesseract,
CPU-only PyTorch) and the frontend (nginx):

```bash
cp backend/.env.example backend/.env   # set POSTGRES_PASSWORD and JWT_SECRET_KEY
docker compose --env-file backend/.env up --build
```

Frontend: <http://localhost:8080> · API: <http://localhost:8000/docs>.

**The LLM.** By default the backend uses the Ollama running on your own machine
(through `host.docker.internal`). On a Mac, keep it that way: Docker can't use
the Apple GPU, so Ollama inside Docker would be CPU-only and much slower.

To run Ollama in a container instead:

1. Add `OLLAMA_URL=http://ollama:11434` to `backend/.env`. Without it the backend
   keeps talking to the Ollama on your machine.
2. Start with the profile: `docker compose --env-file backend/.env --profile ollama up --build`
3. Download the model once: `docker compose exec ollama ollama pull gemma3:4b`

This container runs on the **CPU**. On Linux with an NVIDIA GPU and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
add the GPU override file in step 2:
`docker compose --env-file backend/.env -f docker-compose.yml -f docker-compose.gpu.yml --profile ollama up --build`

> **What's verified:** on every push, [GitHub Actions](.github/workflows/ci.yml)
> builds the images, starts the database, backend and frontend, and checks that
> the API reaches the database and the UI is served. **Not yet verified in
> Docker:** uploading and asking (model download and OCR inside the container),
> the Ollama container and the GPU override. The native setup above is the path
> tested end to end.

## Hardware notes (8 GB Mac)

Measured on a MacBook Air M3 with 8 GB RAM:

- The two retrieval models take about 1.1 GB each (float16 on the Apple GPU),
  and gemma3:4b takes about 3.4 GB in Ollama. With all three loaded, macOS swaps
  heavily and answers slow down a lot.
- If the GPU runs out of memory, the embedder and reranker automatically
  reload on the CPU and retry (`app/retrieval/device.py`). They never store
  broken (NaN) vectors.
- To save memory, disable the reranker (`RERANKER_MODEL=` in `.env`; costs
  retrieval accuracy, see above) or choose a smaller Ollama model.

## API

Summary below; full reference in **[docs/api.md](docs/api.md)**, interactive at `/docs`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/auth/register` · `/auth/login` | create account · get token |
| POST | `/api/v1/documents` | upload (processed in background) |
| GET / DELETE | `/api/v1/documents[/{id}]` | list, inspect, delete |
| POST | `/api/v1/chat` | ask; returns answer, citations, timings |
| POST | `/api/v1/search` | retrieval only (vector / bm25 / hybrid) |
| GET / DELETE | `/api/v1/conversations[/{id}]` | history |
| GET | `/api/v1/health` | liveness + database check |

## Security

Argon2 password hashing, expiring JWTs, login rate limiting, per-user
isolation enforced in every SQL query (other users' IDs return 404), content
validation of uploads, size limits, security headers, no secrets in code, and
prompt-injection mitigations with a measured residual risk. Details and known
gaps: **[docs/security.md](docs/security.md)**.

## Project layout

```
backend/
  app/
    api/routes/     HTTP endpoints (auth, documents, chat, health)
    core/           settings, logging, errors, security, rate limiting
    db/, models/    SQLAlchemy engine and tables
    ingestion/      validation, extraction + OCR, cleaning, chunking
    retrieval/      embeddings, BM25, fusion, reranker, GPU fallback
    generation/     Ollama client, prompts, citation verification
    services/       search, ingestion, chat orchestration, file storage
  alembic/          database migrations
  evaluation/       corpus builder, gold dataset, evaluation runner, results
  tests/            pytest suite (+ fixtures and fake models)
frontend/src/       React app: api client, components, helpers
docs/               concept guide, API reference, security notes
```

## Limitations and future work

- Evaluated on a small, self-written test set; a larger, independently labelled
  Bangla benchmark would give real accuracy numbers.
- A 4B local model sometimes words things awkwardly in Bangla and can still be
  partly steered by instructions planted in documents.
- DOCX page numbers are approximate (Word doesn't store pages); TXT has none.
- Tables and images inside documents are read as plain text only.
- Possible next steps: streaming answers, highlighting the cited passage in a PDF viewer,
  per-document summaries, a Redis-backed rate limiter, httpOnly-cookie sessions,
  quantized (ONNX/int8) models for low-memory machines.

## License

[MIT](LICENSE)
