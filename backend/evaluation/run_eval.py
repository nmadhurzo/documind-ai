"""DocuMind evaluation: retrieval quality, answer quality, and latency.

What it does
------------
1. Creates (or resets) a dedicated evaluation user in the dev database and
   ingests every file in evaluation/corpus/ with the REAL pipeline
   (extraction/OCR -> chunking -> bge-m3 embeddings).
2. Retrieval: for every answerable question, compares four configurations
     vector | bm25 | hybrid (RRF) | hybrid + cross-encoder rerank
   with Hit@1, Hit@K, Precision@K, Recall@K and MRR.
3. Generation (skip with --retrieval-only): runs the full chat pipeline with
   the local LLM and measures
     - answer correctness   key facts present (deterministic string check)
     - abstention           unanswerable questions -> "insufficient evidence"
     - citation accuracy    at least one cited source is a relevant passage
     - faithfulness         RAGAS-style: share of answer sentences an LLM judge
                            finds supported by the cited sources (an answer
                            that cites nothing scores 0)
     - answer relevance     RAGAS-style: the LLM writes questions the answer
                            would answer; mean bge-m3 cosine similarity to the
                            real question
     - latency              per pipeline stage, mean / p50 / p95
4. Writes evaluation/results/results.json (every question, every number) and
   evaluation/results/report.md.

Run from backend/ (Postgres + Ollama running, models downloaded):
    python evaluation/build_corpus.py      # once
    python evaluation/run_eval.py          # ~10 min on an 8 GB M3
    python evaluation/run_eval.py --retrieval-only   # ~1 min
"""

import argparse
import json
import logging
import platform
import re
import resource
import statistics
import sys
import tempfile
import time
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

import numpy as np  # noqa: E402
from sqlalchemy import delete, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.core.security import hash_password  # noqa: E402
from app.db.session import get_session_factory  # noqa: E402
from app.generation.llm import ChatMessage, get_llm  # noqa: E402
from app.models import Chunk, Document, DocumentStatus, User  # noqa: E402
from app.retrieval.embeddings import get_embedder  # noqa: E402
from app.retrieval.reranker import get_reranker  # noqa: E402
from app.services.chat import answer_question  # noqa: E402
from app.services.ingestion import ingest_document  # noqa: E402
from app.services.search import bm25_cache, search  # noqa: E402
from app.services.storage import FileStorage  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
CORPUS = EVAL_DIR / "corpus"
RESULTS = EVAL_DIR / "results"
EVAL_EMAIL = "evaluation-user@example.com"
CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
}
RETRIEVAL_CONFIGS = {
    "vector": {"mode": "vector", "use_reranker": False},
    "bm25": {"mode": "bm25", "use_reranker": False},
    "hybrid": {"mode": "hybrid", "use_reranker": False},
    "hybrid+rerank": {"mode": "hybrid", "use_reranker": True},
}
BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

log = logging.getLogger("evaluation")


# ---------------------------------------------------------------- text helpers


def normalize(text: str) -> str:
    """Make string matching robust to Unicode forms, spacing, case and digit script."""
    text = unicodedata.normalize("NFC", text).replace("‌", "").replace("‍", "")
    text = re.sub(r"\s+", " ", text).lower()
    return text.translate(BANGLA_DIGITS)


def contains_any(text: str, phrases: list[str]) -> bool:
    haystack = normalize(text)
    return any(normalize(p) in haystack for p in phrases)


def facts_present(answer: str, fact_groups: list[list[str]]) -> bool:
    return all(contains_any(answer, group) for group in fact_groups)


CITATION_MARKER = re.compile(r"\[\d+\]")


def split_sentences(answer: str) -> list[str]:
    plain = CITATION_MARKER.sub("", answer)
    parts = re.split(r"(?<=[.!?।])\s+|\n+", plain)
    return [p.strip() for p in parts if len(p.strip()) > 3]


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    p95 = ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]
    return {
        "mean": round(statistics.fmean(values), 1),
        "p50": round(statistics.median(values), 1),
        "p95": round(p95, 1),
    }


def mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 3) if values else None


# ---------------------------------------------------------------- setup


@dataclass
class Corpus:
    owner_id: uuid.UUID
    doc_ids: dict[str, uuid.UUID]  # filename -> document id
    relevant: dict[str, set[uuid.UUID]]  # question id -> relevant chunk ids
    ingest_seconds: dict[str, float]


def reset_eval_user(db: Session) -> uuid.UUID:
    db.execute(delete(User).where(User.email == EVAL_EMAIL))  # cascades to documents/chunks/chats
    user = User(email=EVAL_EMAIL, hashed_password=hash_password(uuid.uuid4().hex))
    db.add(user)
    db.commit()
    return user.id


def ingest_corpus(db: Session, owner_id: uuid.UUID, settings, embedder, storage) -> tuple[dict, dict]:
    doc_ids, seconds = {}, {}
    for path in sorted(CORPUS.iterdir()):
        if path.suffix not in CONTENT_TYPES:
            continue
        data = path.read_bytes()
        document = Document(
            owner_id=owner_id,
            filename=path.name,
            content_type=CONTENT_TYPES[path.suffix],
            size_bytes=len(data),
            sha256=uuid.uuid4().hex,
        )
        db.add(document)
        db.flush()
        document.storage_path = storage.relative_path(owner_id, document.id, path.suffix)
        storage.save(document.storage_path, data)
        db.commit()
        started = time.perf_counter()
        ingest_document(db, document.id, settings=settings, storage=storage, embedder=embedder)
        seconds[path.name] = round(time.perf_counter() - started, 2)
        db.refresh(document)
        if document.status != DocumentStatus.READY:
            raise SystemExit(f"Ingestion failed for {path.name}: {document.error_message}")
        doc_ids[path.name] = document.id
        log.info("ingested %-38s %5.1fs  pages=%s", path.name, seconds[path.name], document.page_count)
    return doc_ids, seconds


def label_relevant_chunks(db: Session, doc_ids: dict[str, uuid.UUID], items: list[dict]) -> tuple[dict, list]:
    """A chunk is relevant if it belongs to the gold document and contains an evidence phrase.

    If extraction/OCR garbled the evidence, no chunk is relevant: that question
    then counts as a retrieval miss (the system really can't find it), and is
    listed in the report.
    """
    relevant: dict[str, set] = {}
    lost: list[str] = []
    for item in items:
        chunks = db.execute(
            select(Chunk.id, Chunk.text).where(Chunk.document_id == doc_ids[item["document"]])
        ).all()
        relevant[item["id"]] = {cid for cid, text in chunks if contains_any(text, item["evidence"])}
        if not relevant[item["id"]]:
            log.warning("%s: no chunk of %s contains %s (lost in extraction/OCR?)",
                        item["id"], item["document"], item["evidence"])
            lost.append(item["id"])
    return relevant, lost


# ---------------------------------------------------------------- retrieval


def evaluate_retrieval(db, corpus: Corpus, questions, embedder, reranker, k: int, candidates: int):
    per_config: dict[str, dict] = {}
    details: dict[str, dict] = {}
    for name, config in RETRIEVAL_CONFIGS.items():
        hits1, hitsk, precisions, recalls, rrs, latencies = [], [], [], [], [], []
        for q in questions:
            started = time.perf_counter()
            result = search(
                db, corpus.owner_id, q["question"], embedder=embedder, reranker=reranker,
                candidates=candidates, top_k=k, **config,
            )
            latencies.append((time.perf_counter() - started) * 1000)
            ranked = [c.chunk_id for c in result.chunks]
            relevant = corpus.relevant[q["id"]]
            flags = [cid in relevant for cid in ranked]
            first = next((i for i, f in enumerate(flags, start=1) if f), None)
            hits1.append(1.0 if flags[:1] == [True] else 0.0)
            hitsk.append(1.0 if any(flags) else 0.0)
            precisions.append(sum(flags) / k)
            recalls.append(sum(flags) / len(relevant) if relevant else 0.0)
            rrs.append(1 / first if first else 0.0)
            details.setdefault(q["id"], {})[name] = {
                "first_relevant_rank": first,
                "top_documents": [c.document_name for c in result.chunks],
            }
        per_config[name] = {
            "hit@1": mean(hits1),
            f"hit@{k}": mean(hitsk),
            f"precision@{k}": mean(precisions),
            f"recall@{k}": mean(recalls),
            "mrr": mean(rrs),
            "latency_ms": summarize(latencies),
        }
        log.info("retrieval %-14s %s", name, per_config[name])
    return per_config, details


def by_question_type(questions, details, config: str) -> dict[str, dict]:
    groups: dict[str, list[float]] = {}
    for q in questions:
        rank = details[q["id"]][config]["first_relevant_rank"]
        groups.setdefault(q["type"], []).append(1 / rank if rank else 0.0)
    return {t: {"n": len(v), "mrr": mean(v)} for t, v in groups.items()}


def threshold_analysis(db, corpus, questions, unanswerable, embedder, reranker, candidates):
    """Top reranker score per question: how well does a score cut-off separate
    answerable from unanswerable questions *before* calling the LLM?"""
    def top_score(text: str) -> float:
        result = search(db, corpus.owner_id, text, embedder=embedder, reranker=reranker,
                        candidates=candidates, top_k=1)
        return result.chunks[0].rerank_score if result.chunks else 0.0

    answerable_scores = {q["id"]: top_score(q["question"]) for q in questions}
    unanswerable_scores = {q["id"]: top_score(q["question"]) for q in unanswerable}
    table = []
    for t in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        table.append({
            "threshold": t,
            "answerable_blocked": sum(s < t for s in answerable_scores.values()),
            "unanswerable_blocked": sum(s < t for s in unanswerable_scores.values()),
        })
    return {"answerable": answerable_scores, "unanswerable": unanswerable_scores, "table": table}


# ---------------------------------------------------------------- generation


JUDGE_PROMPT = (
    "You check facts. Reply with exactly one word: YES if the STATEMENT is fully supported "
    "by the CONTEXT, otherwise NO. The statement and context may be in different languages; "
    "translation is fine. Numbers must match."
)
QUESTION_GEN_PROMPT = (
    "Write {n} different questions, one per line, that the given ANSWER would answer. "
    "Write them in the same language as the answer. Output only the questions."
)


def judge_faithfulness(llm, answer: str, contexts: list[str]) -> float | None:
    sentences = split_sentences(answer)
    if not sentences:
        return None
    if not contexts:  # nothing cited: no sentence is supported by a cited source
        return 0.0
    context = "\n\n".join(contexts)
    verdicts = []
    for sentence in sentences:
        reply = llm.chat(
            [ChatMessage("system", JUDGE_PROMPT),
             ChatMessage("user", f"CONTEXT:\n{context}\n\nSTATEMENT: {sentence}\n\nYES or NO?")],
            temperature=0.0,
        )
        verdicts.append(1.0 if reply.strip().upper().startswith("YES") else 0.0)
    return statistics.fmean(verdicts)


def answer_relevance(llm, embedder, question: str, answer: str, n: int = 3) -> float | None:
    reply = llm.chat(
        [ChatMessage("system", QUESTION_GEN_PROMPT.format(n=n)),
         ChatMessage("user", "ANSWER: " + CITATION_MARKER.sub("", answer))],
        temperature=0.0,
    )
    generated = [re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip() for line in reply.splitlines()]
    generated = [g for g in generated if len(g) > 5][:n]
    if not generated:
        return None
    vectors = np.array(embedder.embed_documents(generated))
    target = np.array(embedder.embed_query(question))
    return float(np.mean(vectors @ target))  # vectors are normalized -> dot = cosine


def evaluate_generation(db, corpus, dataset, settings, embedder, reranker, llm):
    rows = []

    def run(question, conversation_id=None):
        return answer_question(
            db, corpus.owner_id, question, settings=settings, embedder=embedder,
            reranker=reranker, llm=llm, conversation_id=conversation_id,
        )

    items = [(q, None) for q in dataset["questions"]] + [(f, "followup") for f in dataset["followups"]]
    for item, kind in items:
        if kind == "followup":
            first = run(item["first"])
            result = run(item["second"], first.conversation_id)
            question, qtype = item["second"], "follow-up"
        else:
            result = run(item["question"])
            question, qtype = item["question"], item["type"]
        answerable = item.get("answerable", True)
        row = {
            "id": item["id"],
            "type": qtype,
            "question": question,
            "standalone_question": result.standalone_question,
            "answer": result.answer,
            "insufficient_evidence": result.insufficient_evidence,
            "cited": [f"{c['document_name']} p.{c['page_start']}" for c in result.citations],
            "timings_ms": result.timings_ms,
        }
        if answerable:
            relevant = corpus.relevant[item["id"]]
            row["correct"] = (not result.insufficient_evidence) and facts_present(result.answer, item["facts"])
            row["citation_hit"] = any(uuid.UUID(c["chunk_id"]) in relevant for c in result.citations)
            if not result.insufficient_evidence:
                row["faithfulness"] = judge_faithfulness(llm, result.answer, [c["text"] for c in result.citations])
                row["answer_relevance"] = answer_relevance(llm, embedder, question, result.answer)
        else:
            row["correct"] = result.insufficient_evidence  # correct = honest abstention
        rows.append(row)
        log.info("%s %-12s correct=%s  %s", row["id"], qtype, row["correct"], result.answer[:90].replace("\n", " "))
    return rows


def generation_summary(rows):
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]
    by_type: dict[str, list[bool]] = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(bool(r["correct"]))
    stages: dict[str, list[float]] = {}
    for r in rows:
        for stage, ms in r["timings_ms"].items():
            stages.setdefault(stage, []).append(ms)
    return {
        "answer_correctness": mean([float(r["correct"]) for r in answerable]),
        "false_abstention_rate": mean([float(r["insufficient_evidence"]) for r in answerable]),
        "abstention_accuracy": mean([float(r["correct"]) for r in unanswerable]),
        "citation_accuracy": mean([float(r["citation_hit"]) for r in answerable if not r["insufficient_evidence"]]),
        "faithfulness": mean([r["faithfulness"] for r in answerable if r.get("faithfulness") is not None]),
        "answer_relevance": mean([r["answer_relevance"] for r in answerable if r.get("answer_relevance") is not None]),
        "correct_by_type": {t: f"{sum(v)}/{len(v)}" for t, v in by_type.items()},
        "latency_ms": {stage: summarize(v) for stage, v in stages.items()},
    }


# ---------------------------------------------------------------- report


def pct(value) -> str:
    return "–" if value is None else f"{value * 100:.0f}%"


def write_report(results: dict) -> str:
    env, k = results["environment"], results["k"]
    lines = [
        "# DocuMind AI – Evaluation Report",
        "",
        f"Generated {results['generated_at']} by `backend/evaluation/run_eval.py`. "
        "**These numbers describe this small test set only**; see *Limitations*.",
        "",
        "## Setup",
        "",
        f"- Corpus: {len(results['ingest_seconds'])} original, fictional documents "
        "(English PDF, English DOCX, Bangla DOCX, Bangla PDF that needs OCR, plus two "
        "*distractor* files on the same topics with different facts).",
        f"- Questions: {results['counts']['answerable']} answerable "
        f"({', '.join(f'{t}: {n}' for t, n in results['counts']['by_type'].items())}), "
        f"{results['counts']['unanswerable']} unanswerable, {results['counts']['followups']} follow-ups.",
        f"- Models: embeddings `{env['embedding_model']}`, reranker `{env['reranker_model']}`, "
        f"LLM `{env['llm_model']}` (Ollama). Machine: {env['machine']}.",
        f"- Retrieval: {results['candidates']} candidates per method, top-{k} returned, RRF k={env['rrf_k']}.",
        "",
        "## 1. Retrieval: comparing configurations",
        "",
        f"A retrieved chunk is *relevant* if it comes from the gold document and contains the gold "
        f"evidence phrase. Hit@{k} = a relevant chunk is somewhere in the top {k}.",
        "",
        f"| Config | Hit@1 | Hit@{k} | MRR | Precision@{k} | Recall@{k} | Latency p50 (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in results["retrieval"].items():
        lines.append(
            f"| {name} | {pct(m['hit@1'])} | {pct(m[f'hit@{k}'])} | {m['mrr']:.3f} | "
            f"{pct(m[f'precision@{k}'])} | {pct(m[f'recall@{k}'])} | {m['latency_ms']['p50']:.0f} |"
        )
    lines += [
        "",
        f"Precision@{k} looks low by design: most questions have exactly one relevant chunk, "
        f"so the best possible Precision@{k} is about {100 / k:.0f}%.",
        "",
        "**MRR by question language (question → document)**",
        "",
        "| Type | n | " + " | ".join(results["retrieval"]) + " |",
        "|---|---|" + "---|" * len(results["retrieval"]),
    ]
    types = results["retrieval_by_type"]["hybrid+rerank"]
    for t in types:
        cells = [f"{results['retrieval_by_type'][c][t]['mrr']:.3f}" for c in results["retrieval"]]
        lines.append(f"| {t} | {types[t]['n']} | " + " | ".join(cells) + " |")

    th = results.get("thresholds")
    if th:
        lines += [
            "",
            "## 2. Evidence threshold",
            "",
            "Before calling the LLM, chunks whose reranker score is below `RERANK_MIN_SCORE` are dropped; "
            "if none survive, DocuMind answers *insufficient evidence* without generating. "
            f"Current setting: **{env['rerank_min_score']}**.",
            "",
            f"| Threshold | Answerable blocked (of {len(th['answerable'])}) | "
            f"Unanswerable blocked (of {len(th['unanswerable'])}) |",
            "|---|---|---|",
        ]
        lines += [f"| {r['threshold']} | {r['answerable_blocked']} | {r['unanswerable_blocked']} |" for r in th["table"]]
        lines += [
            "",
            "Unanswerable questions that pass the threshold are still caught later if the LLM replies "
            "with the insufficient-evidence marker (section 3).",
        ]

    g = results.get("generation")
    if g:
        lines += [
            "",
            "## 3. End-to-end answers (hybrid + rerank + LLM)",
            "",
            "| Metric | Value | How it is measured |",
            "|---|---|---|",
            f"| Answer correctness | {pct(g['answer_correctness'])} | all key facts appear in the answer (string match) |",
            f"| Abstention accuracy | {pct(g['abstention_accuracy'])} | unanswerable questions answered with *insufficient evidence* |",
            f"| False abstention rate | {pct(g['false_abstention_rate'])} | answerable questions wrongly refused |",
            f"| Citation accuracy | {pct(g['citation_accuracy'])} | at least one cited source is a relevant chunk |",
            f"| Faithfulness | {pct(g['faithfulness'])} | RAGAS-style; LLM judge checks each sentence against cited sources |",
            f"| Answer relevance | {'–' if g['answer_relevance'] is None else f'{g['answer_relevance']:.2f}'} | RAGAS-style; cosine(question, questions generated from the answer) |",
            "",
            "**Correct by question type:** "
            + ", ".join(f"{t} {v}" for t, v in g["correct_by_type"].items()),
            "",
            "**Latency per stage (ms)**",
            "",
            "| Stage | mean | p50 | p95 |",
            "|---|---|---|---|",
        ]
        lines += [f"| {s} | {v['mean']:.0f} | {v['p50']:.0f} | {v['p95']:.0f} |" for s, v in g["latency_ms"].items()]
        failures = [r for r in results["answers"] if not r["correct"]]
        if failures:
            lines += ["", "**Incorrect or failed cases**", ""]
            for r in failures:
                lines.append(f"- `{r['id']}` ({r['type']}) *{r['question']}* → {r['answer'][:160]!r}")

    lines += [
        "",
        "## Ingestion",
        "",
        "| Document | Seconds |",
        "|---|---|",
        *[f"| {name} | {s} |" for name, s in results["ingest_seconds"].items()],
        "",
        "Questions whose evidence was lost during text extraction/OCR (counted as misses): "
        + (", ".join(results["evidence_lost_in_extraction"]) or "none") + ".",
        "",
        f"Peak memory of the evaluation process (embedder + reranker, excluding Ollama): "
        f"{results['peak_rss_mb']:.0f} MB.",
        "",
        "## Limitations",
        "",
        "- The test set is small (tens of questions over six short documents) and was written by "
        "the developers, so results have wide error bars and can't be generalized.",
        "- Correctness uses string matching of key facts: a correct paraphrase with a different number "
        "format can count as wrong, and a lucky number match can count as right.",
        "- Faithfulness and answer relevance follow the RAGAS definitions but are implemented here "
        "(the `ragas` package wasn't used, to avoid its heavy dependencies on an 8 GB laptop). "
        "The judge is the same small local LLM that writes the answers, which is weaker and more "
        "biased than a large judge model.",
        "- Latency was measured on one MacBook Air (M3, 8 GB) with all models local. The first query "
        "after start-up is slower (model loading) and isn't representative.",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM (fast)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--keep", action="store_true", help="keep the evaluation user's data afterwards")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "sentence_transformers", "app"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = get_settings()
    dataset = json.loads((EVAL_DIR / "dataset.json").read_text(encoding="utf-8"))
    answerable = [q for q in dataset["questions"] if q.get("answerable", True)]
    unanswerable = [q for q in dataset["questions"] if not q.get("answerable", True)]
    embedder, reranker = get_embedder(), get_reranker()
    if reranker is None:
        raise SystemExit("Evaluation needs the reranker (RERANKER_MODEL is empty).")

    session_factory = get_session_factory()
    with tempfile.TemporaryDirectory() as tmp, session_factory() as db:
        storage = FileStorage(Path(tmp))
        owner_id = reset_eval_user(db)
        bm25_cache.clear()
        doc_ids, ingest_seconds = ingest_corpus(db, owner_id, settings, embedder, storage)
        relevant, lost = label_relevant_chunks(db, doc_ids, answerable + dataset["followups"])
        corpus = Corpus(owner_id, doc_ids, relevant, ingest_seconds)

        retrieval, details = evaluate_retrieval(
            db, corpus, answerable, embedder, reranker, args.k, settings.retrieval_candidates
        )
        results = {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "k": args.k,
            "candidates": settings.retrieval_candidates,
            "environment": {
                "embedding_model": settings.embedding_model,
                "reranker_model": settings.reranker_model,
                "llm_model": settings.llm_model,
                "rrf_k": settings.rrf_k,
                "rerank_min_score": settings.rerank_min_score,
                "machine": f"{platform.machine()} {platform.system()} {platform.release()}",
                "python": platform.python_version(),
            },
            "counts": {
                "answerable": len(answerable),
                "unanswerable": len(unanswerable),
                "followups": len(dataset["followups"]),
                "by_type": {t: sum(q["type"] == t for q in answerable) for t in dict.fromkeys(q["type"] for q in answerable)},
            },
            "ingest_seconds": ingest_seconds,
            "evidence_lost_in_extraction": lost,
            "retrieval": retrieval,
            "retrieval_by_type": {c: by_question_type(answerable, details, c) for c in RETRIEVAL_CONFIGS},
            "retrieval_details": details,
            "thresholds": threshold_analysis(
                db, corpus, answerable, unanswerable, embedder, reranker, settings.retrieval_candidates
            ),
        }
        if not args.retrieval_only:
            rows = evaluate_generation(db, corpus, dataset, settings, embedder, reranker, get_llm())
            results["generation"] = generation_summary(rows)
            results["answers"] = rows

        # macOS reports bytes, Linux kilobytes.
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        results["peak_rss_mb"] = rss / (1024 * 1024) if sys.platform == "darwin" else rss / 1024

        if not args.keep:
            db.execute(delete(User).where(User.id == owner_id))
            db.commit()

    RESULTS.mkdir(exist_ok=True)
    suffix = "-retrieval" if args.retrieval_only else ""
    (RESULTS / f"results{suffix}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    (RESULTS / f"report{suffix}.md").write_text(write_report(results), encoding="utf-8")
    print(f"\nWrote {RESULTS / f'report{suffix}.md'}")


if __name__ == "__main__":
    main()
