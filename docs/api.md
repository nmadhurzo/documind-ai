# API reference

Base URL: `http://localhost:8000/api/v1`. Interactive docs (try requests in the
browser): <http://localhost:8000/docs> (disabled when `APP_ENV=production`).

Every endpoint except `health`, `register` and `login` needs the header
`Authorization: Bearer <token>`.

Errors always look like:

```json
{"error": {"code": "not_found", "message": "Document not found."}}
```

## Auth

| Method | Path | Body | Result |
|---|---|---|---|
| POST | `/auth/register` | JSON `{"email", "password"}` (8–128 chars) | `201` user · `409` email taken |
| POST | `/auth/login` | form `username` (email), `password` | `200 {"access_token", "token_type"}` · `401` · `429` too many failures |
| GET | `/auth/me` | | current user |

## Documents

| Method | Path | Notes |
|---|---|---|
| POST | `/documents` | multipart field `file` (PDF/DOCX/TXT, ≤20 MB). Returns `202` immediately with `status: "pending"`; processing runs in the background. `409` duplicate, `413` too large, `415` unsupported, invalid, or a PDF over 500 pages. If the server restarts mid-processing, the document becomes `failed` with a message to upload again |
| GET | `/documents` | your documents, newest first, with `status` (`pending` → `processing` → `ready`/`failed`), `page_count`, `language`, `chunk_count`, `warnings` |
| GET | `/documents/{id}` | one document (`404` if not yours) |
| DELETE | `/documents/{id}` | `204`; removes the file, chunks and vectors |

## Ask

**POST `/chat`**: full RAG answer.

```json
{"question": "রিভারবেন্ডে ফিল্টার কবে বসানো হবে?", "conversation_id": null, "document_ids": null}
```

Response:

```json
{
  "conversation_id": "…",
  "message_id": "…",
  "answer": "নতুন ফিল্টারেশন ইউনিটটি ২০২৭ সালের মার্চে বসানো হবে [1]।",
  "language": "bn",
  "citations": [{"source_number": 1, "document_name": "riverbend_water_report_2025.pdf",
                 "page_start": 3, "page_end": 3, "page_numbering": "exact",
                 "text": "…the passage…", "score": 0.93, "chunk_id": "…", "document_id": "…"}],
  "insufficient_evidence": false,
  "grounded": true,
  "standalone_question": "…",
  "timings_ms": {"embed_query": 40, "vector_search": 9, "bm25_search": 2, "rerank": 480, "generate": 4100, "total": 4700}
}
```

- Send `conversation_id` from a previous answer to ask a follow-up.
- `document_ids` limits the search to some of your documents.
- `insufficient_evidence: true` means the documents don't contain the answer.
- `grounded: false` means the model answered without citing any source.
- `503` if the LLM (Ollama) isn't reachable; nothing is saved in that case.

**POST `/search`**: retrieval only, no LLM. Useful for debugging and comparing methods.

```json
{"query": "chlorine levels", "mode": "hybrid", "rerank": true, "top_k": 5, "document_ids": null}
```

`mode` is `vector`, `bm25` or `hybrid`. Each hit includes its vector rank, BM25
rank, fused score and rerank score.

## Conversations

| Method | Path | Notes |
|---|---|---|
| GET | `/conversations` | your conversations, most recently active first |
| GET | `/conversations/{id}` | with all messages and their citations |
| DELETE | `/conversations/{id}` | `204` |

## Health

`GET /health` returns `200` with `{"status": "ok", "database": "ok"}`, or `503` when the database is down.
