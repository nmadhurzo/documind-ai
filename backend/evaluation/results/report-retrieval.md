# DocuMind AI – Evaluation Report

Generated 2026-12-12 22:01 UTC by `backend/evaluation/run_eval.py`. **These numbers describe this small test set only**; see *Limitations*.

## Setup

- Corpus: 6 original, fictional documents (English PDF, English DOCX, Bangla DOCX, Bangla PDF that needs OCR, plus two *distractor* files on the same topics with different facts).
- Questions: 28 answerable (en->en: 12, bn->bn: 10, bn->en: 3, en->bn: 3), 6 unanswerable, 3 follow-ups.
- Models: embeddings `BAAI/bge-m3`, reranker `BAAI/bge-reranker-v2-m3`, LLM `gemma3:4b` (Ollama). Machine: arm64 Darwin 27.0.0.
- Retrieval: 30 candidates per method, top-5 returned, RRF k=60.

## 1. Retrieval: comparing configurations

A retrieved chunk is *relevant* if it comes from the gold document and contains the gold evidence phrase. Hit@5 = a relevant chunk is somewhere in the top 5.

| Config | Hit@1 | Hit@5 | MRR | Precision@5 | Recall@5 | Latency p50 (ms) |
|---|---|---|---|---|---|---|
| vector | 89% | 100% | 0.946 | 21% | 100% | 24 |
| bm25 | 79% | 79% | 0.786 | 16% | 79% | 1 |
| hybrid | 82% | 100% | 0.884 | 21% | 100% | 24 |
| hybrid+rerank | 100% | 100% | 1.000 | 21% | 100% | 499 |

Precision@5 looks low by design: most questions have exactly one relevant chunk, so the best possible Precision@5 is about 20%.

**MRR by question language (question → document)**

| Type | n | vector | bm25 | hybrid | hybrid+rerank |
|---|---|---|---|---|---|
| en->en | 12 | 0.958 | 1.000 | 0.958 | 1.000 |
| bn->bn | 10 | 1.000 | 1.000 | 1.000 | 1.000 |
| bn->en | 3 | 0.667 | 0.000 | 0.306 | 1.000 |
| en->bn | 3 | 1.000 | 0.000 | 0.778 | 1.000 |

## 2. Evidence threshold

Before calling the LLM, chunks whose reranker score is below `RERANK_MIN_SCORE` are dropped; if none survive, DocuMind answers *insufficient evidence* without generating. Current setting: **0.05**.

| Threshold | Answerable blocked (of 28) | Unanswerable blocked (of 6) |
|---|---|---|
| 0.01 | 1 | 1 |
| 0.02 | 1 | 1 |
| 0.05 | 1 | 1 |
| 0.1 | 1 | 2 |
| 0.2 | 1 | 3 |
| 0.3 | 1 | 3 |
| 0.5 | 1 | 4 |

Unanswerable questions that pass the threshold are still caught later if the LLM replies with the insufficient-evidence marker (section 3).

## Ingestion

| Document | Seconds |
|---|---|
| hillcrest_water_bulletin.txt | 12.4 |
| meghna_library_report_bn.pdf | 1.64 |
| nodi_tech_employee_handbook.docx | 0.13 |
| padma_library_notice_bn.txt | 0.04 |
| riverbend_water_report_2025.pdf | 0.24 |
| sobujpur_health_report_bn.docx | 0.08 |

Questions whose evidence was lost during text extraction/OCR (counted as misses): none.

Peak memory of the evaluation process (embedder + reranker, excluding Ollama): 983 MB.

## Limitations

- The test set is small (tens of questions over six short documents) and was written by the developers, so results have wide error bars and can't be generalized.
- Correctness uses string matching of key facts: a correct paraphrase with a different number format can count as wrong, and a lucky number match can count as right.
- Faithfulness and answer relevance follow the RAGAS definitions but are implemented here (the `ragas` package wasn't used, to avoid its heavy dependencies on an 8 GB laptop). The judge is the same small local LLM that writes the answers, which is weaker and more biased than a large judge model.
- Latency was measured on one MacBook Air (M3, 8 GB) with all models local. The first query after start-up is slower (model loading) and isn't representative.
