"""BM25 keyword search, implemented from scratch (about 40 lines of real logic).

BM25 scores a chunk for a query by summing, over each query word:

    idf(word) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * chunk_len / avg_len))

- tf: how often the word appears in the chunk (more = better, with diminishing
  returns controlled by k1: the 5th occurrence adds much less than the 1st).
- idf: rare words matter more. "pgvector" in a query is far more telling than
  "the". idf = log(1 + (N - df + 0.5) / (df + 0.5)), N = number of chunks,
  df = chunks containing the word (this "+1" form never goes negative).
- b: length normalization. A word appearing once in a short chunk counts more
  than once in a very long chunk.

Why keyword search when we have embeddings? Embeddings capture meaning but are
fuzzy about exact strings: names, IDs, numbers, rare technical terms. BM25 is
exact. Hybrid search combines both strengths.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable


class BM25Index:
    def __init__(
        self,
        doc_ids: list[Hashable],
        tokenized_docs: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if len(doc_ids) != len(tokenized_docs):
            raise ValueError("doc_ids and tokenized_docs must have the same length")
        self.doc_ids = doc_ids
        self.k1 = k1
        self.b = b
        self.doc_lengths = [len(tokens) for tokens in tokenized_docs]
        self.avg_length = (sum(self.doc_lengths) / len(tokenized_docs)) if tokenized_docs else 0.0

        # Inverted index: word -> [(doc position, term frequency), ...]
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for position, tokens in enumerate(tokenized_docs):
            for term, frequency in Counter(tokens).items():
                self.postings[term].append((position, frequency))

        n = len(tokenized_docs)
        self.idf = {
            term: math.log(1 + (n - len(posting) + 0.5) / (len(posting) + 0.5))
            for term, posting in self.postings.items()
        }

    def __len__(self) -> int:
        return len(self.doc_ids)

    def search(
        self,
        query_tokens: Iterable[str],
        top_k: int,
        allowed_ids: set[Hashable] | None = None,
    ) -> list[tuple[Hashable, float]]:
        """Best `top_k` (doc_id, score) pairs; only docs in `allowed_ids` if given."""
        scores: dict[int, float] = defaultdict(float)
        for term in set(query_tokens):
            idf = self.idf.get(term)
            if idf is None:
                continue  # word appears in no chunk
            for position, tf in self.postings[term]:
                if allowed_ids is not None and self.doc_ids[position] not in allowed_ids:
                    continue
                length_norm = 1 - self.b + self.b * self.doc_lengths[position] / self.avg_length
                scores[position] += idf * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)

        best = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [(self.doc_ids[position], score) for position, score in best]
