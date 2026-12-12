# How DocuMind answers a question

This explains the ideas behind each stage, using the actual settings in this
project. Code references point to `backend/app/`.

## 1. Ingestion: from file to text with page numbers

`ingestion/validation.py` checks the upload *before* anything else: the
extension, size (20 MB), and that the bytes really are what the extension
claims (PDF "magic bytes", a DOCX is a ZIP with `word/document.xml`, a TXT
decodes as text). A renamed `.exe` is rejected.

`ingestion/extractors.py` then extracts text **page by page**, because answers
must cite pages:

| Format | How | Page numbers |
|---|---|---|
| PDF | PyMuPDF text layer | exact |
| PDF, scanned or broken | Tesseract OCR (Bangla + English) | exact |
| DOCX | python-docx; pages split at page breaks Word saved | approximate (`~p.`) |
| TXT | form-feed characters split pages | none |

**Why "broken" PDFs?** Many Bangla PDFs (old Bijoy/SutonnyMJ fonts, or modern
fonts with complex ligatures) have a text layer that *looks* fine on screen but
extracts as garbage: conjuncts lose their Unicode mapping and vowel signs float
loose. The extractor detects this (legacy font names, orphaned vowel signs,
symbols glued to Bangla letters) and OCRs those pages instead.

**OCR detail.** With `ben+eng`, Tesseract sometimes reads Bangla words with the
English model (বন্ধ became "Is", ১০০ became "soo" in our tests). If the first
pass shows a page is ≥85% Bangla, it is re-read with Bangla only.

## 2. Chunking

`ingestion/chunking.py` splits text into ~1000-character chunks with 150
characters of overlap, cutting only at sentence ends (`.` `!` `?` and the
Bangla `।`). Each chunk remembers the page range it came from.

- *Why chunk at all?* The LLM's context is small (4096 tokens here) and
  retrieval is more precise on short passages than on whole documents.
- *Why overlap?* A fact split across a boundary still appears whole in one chunk.
- *Why characters, not tokens?* Simple, model-independent, and predictable for
  Bangla, where tokenizers split words into many pieces.

## 3. Embeddings (semantic search)

`retrieval/embeddings.py` turns each chunk into a 1024-number vector with
**BAAI/bge-m3**. Texts with similar *meaning* get vectors pointing in similar
directions, and bge-m3 is *cross-lingual*: a Bangla question lands near the
English passage that answers it. Measured in `tests/test_models_real.py`: a
Bangla question scored 0.69 with the English answer passage vs 0.44 with an
unrelated passage.

Vectors are stored in PostgreSQL with **pgvector** and searched with an
**HNSW index** (an approximate nearest-neighbour graph) using cosine distance.
Every search is filtered to the current user's documents.

## 4. BM25 (keyword search)

Embeddings are weak at exact tokens: IDs, rare names, numbers. **BM25**
(`retrieval/bm25.py`, written from scratch) scores chunks by shared words,
rewarding rare words (IDF) and dampening repeated ones (term saturation).

The tokenizer (`utils/text.py`) is Bangla-aware: it keeps vowel signs attached
(Python's `\w` doesn't), maps Bangla digits to ASCII (২০২৪ → 2024), removes
stopwords, and strips common suffixes (ঢাকার → ঢাকা, levels → level).

## 5. Hybrid search with Reciprocal Rank Fusion

Vector and BM25 scores aren't comparable (cosine vs unbounded sums), so we
combine **ranks**, not scores:

```
RRF(chunk) = Σ over methods  1 / (60 + rank_in_that_method)
```

A chunk ranked high by both methods wins; a chunk found by only one still
counts. 30 candidates come from each method.

## 6. Reranking

The embedding model reads question and chunk *separately*. A **cross-encoder**
(**BAAI/bge-reranker-v2-m3**) reads them *together* and outputs a relevance
score from 0 to 1. It's far more accurate but too slow to run on every chunk,
so it re-scores only the fused candidates. The top 5 go to the LLM.

In our evaluation, reranking moved the right passage to rank 1 for every
question (Hit@1 82% → 100%); see `backend/evaluation/results/report.md`.

## 7. Refusing without evidence

Chunks with a rerank score below `RERANK_MIN_SCORE` (0.05) are dropped. If none
remain, DocuMind replies "insufficient evidence" **without calling the LLM**.
That's faster, and nothing gets made up.

## 8. Grounded generation and citations

`generation/prompts.py` sends the LLM (gemma3:4b via Ollama, running locally)
the numbered sources and strict rules: use only the sources, cite each fact as
`[n]`, and reply `INSUFFICIENT_EVIDENCE` if the answer isn't there. The answer
language follows the question's language, even when the sources are in another.

`generation/citations.py` then **verifies** the reply: citation numbers that
don't exist are removed, Bangla digits in citations are handled, and an answer
with no valid citation is flagged `grounded: false` in the API and UI.

## 9. Follow-up questions

"When will **it** be installed?" can't be searched: "it" matches nothing.
With conversation history, the LLM first rewrites the question into a
standalone one ("When will the filtration unit at Kestrel Point be
installed?"), which is used for retrieval. The last 3 exchanges are used.
