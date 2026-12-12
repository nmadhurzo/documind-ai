"""Unit tests for the retrieval building blocks (no database, no models)."""

import math

import pytest

from app.retrieval.bm25 import BM25Index
from app.retrieval.fusion import reciprocal_rank_fusion
from app.utils.language import detect_language, question_language
from app.utils.text import tokenize

# ---------------------------------------------------------------- tokenizer


def test_tokenizer_keeps_bangla_words_whole() -> None:
    # \w+ would wrongly split at vowel signs like া; we must not.
    assert tokenize("ঢাকা রাজধানী") == ["ঢাকা", "রাজধানী"]


def test_tokenizer_strips_bangla_inflections() -> None:
    assert tokenize("ঢাকার") == tokenize("ঢাকা") == ["ঢাকা"]
    assert tokenize("বাংলাদেশের") == ["বাংলাদেশ"]
    assert tokenize("পরীক্ষায়") == ["পরীক্ষা"]


def test_tokenizer_maps_bangla_digits_and_drops_stopwords() -> None:
    assert tokenize("২০২৪ সালের বাজেট কত?") == ["2024", "সাল", "বাজেট"]


def test_tokenizer_english_lowercase_stopwords_plurals() -> None:
    assert tokenize("What are the Chlorine Levels?") == ["chlorine", "level"]
    assert tokenize("libraries") == ["library"]


def test_tokenizer_ignores_invisible_joiners() -> None:
    assert tokenize("র‍্যাব") == tokenize("র্যাব")


# ---------------------------------------------------------------- language


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ঢাকা বাংলাদেশের রাজধানী", "bn"),
        ("Dhaka is the capital", "en"),
        ("ঢাকা শহর is the capital of বাংলাদেশ", "mixed"),  # 3 Bangla vs 4 English words
        ("12345 !!!", "unknown"),
    ],
)
def test_detect_language(text: str, expected: str) -> None:
    assert detect_language(text) == expected


def test_question_language_follows_majority_of_words() -> None:
    assert question_language("পদ্মা সেতুর length কত?") == "bn"
    assert question_language("How long is পদ্মা সেতু?") == "en"


# ---------------------------------------------------------------- BM25


def make_index() -> BM25Index:
    docs = {
        "water": "chlorine levels in water samples were low",
        "budget": "the budget for the water project is 500 taka",
        "dhaka": "ঢাকা বাংলাদেশের রাজধানী এবং বড় শহর",
    }
    return BM25Index(list(docs), [tokenize(t) for t in docs.values()])


def test_bm25_ranks_matching_document_first() -> None:
    results = make_index().search(tokenize("chlorine levels"), top_k=3)

    assert results[0][0] == "water"
    assert all(doc != "dhaka" for doc, _ in results)  # no shared words, no score


def test_bm25_rare_words_weigh_more_than_common_ones() -> None:
    index = make_index()
    # "water" is in 2 of 3 docs, "budget" in 1: budget must have the higher idf.
    assert index.idf["budget"] > index.idf["water"] > 0


def test_bm25_bangla_query_with_inflection_matches() -> None:
    results = make_index().search(tokenize("ঢাকার জনসংখ্যা"), top_k=1)

    assert results[0][0] == "dhaka"


def test_bm25_allowed_ids_filter() -> None:
    results = make_index().search(tokenize("water"), top_k=5, allowed_ids={"budget"})

    assert [doc for doc, _ in results] == ["budget"]


def test_bm25_score_matches_formula() -> None:
    index = BM25Index(["a", "b"], [["cat"], ["dog", "dog"]], k1=1.5, b=0.75)
    (doc, score), = index.search(["cat"], top_k=1)
    idf = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    length_norm = 1 - 0.75 + 0.75 * 1 / 1.5
    assert doc == "a"
    assert score == pytest.approx(idf * 1 * 2.5 / (1 + 1.5 * length_norm))


def test_bm25_empty_index_returns_nothing() -> None:
    assert BM25Index([], []).search(["x"], top_k=5) == []


# ---------------------------------------------------------------- RRF


def test_rrf_rewards_items_ranked_by_both_lists() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a", "d"]], k=60)
    ranking = [item for item, _ in fused]

    assert ranking[0] == "a"  # rank 1 + rank 2
    assert ranking.index("c") < ranking.index("b")  # rank 3 + rank 1 beats rank 2 alone
    assert set(ranking) == {"a", "b", "c", "d"}


def test_rrf_score_formula() -> None:
    fused = dict(reciprocal_rank_fusion([["x"], ["y", "x"]], k=60))

    assert fused["x"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["y"] == pytest.approx(1 / 61)


# ---------------------------------------------------------------- GPU fallback


class _FlakyGpuModel:
    """Fails like an out-of-memory GPU (or returns NaN) unless it runs on the CPU."""

    def __init__(self, device: str, failure: str) -> None:
        self.device, self.failure = device, failure

    def predict(self) -> list[float]:
        if self.device != "cpu":
            if self.failure == "oom":
                raise RuntimeError("MPS backend out of memory")
            return [float("nan"), 1.0]
        return [0.5, 1.0]


@pytest.mark.parametrize("failure", ["oom", "nan"])
def test_gpu_failure_falls_back_to_cpu(failure: str) -> None:
    from app.retrieval.device import GpuFallbackModel

    created: list[str] = []

    def factory(device: str) -> _FlakyGpuModel:
        created.append(device)
        return _FlakyGpuModel(device, failure)

    runner = GpuFallbackModel("test model", "mps", factory)
    assert runner.run(lambda m: m.predict()) == [0.5, 1.0]
    assert created == ["mps", "cpu"] and runner.device == "cpu"
    assert runner.run(lambda m: m.predict()) == [0.5, 1.0]  # stays on CPU, no reload
    assert created == ["mps", "cpu"]


def test_non_memory_errors_are_not_hidden_by_fallback() -> None:
    from app.retrieval.device import GpuFallbackModel

    def broken(_):
        raise ValueError("bad input")

    runner = GpuFallbackModel("test model", "mps", lambda device: object())
    with pytest.raises(ValueError):
        runner.run(broken)


def test_nan_on_cpu_is_an_error_not_stored() -> None:
    from app.retrieval.device import GpuFallbackModel, NonFiniteOutputError

    runner = GpuFallbackModel("test model", "cpu", lambda device: object())
    with pytest.raises(NonFiniteOutputError):
        runner.run(lambda _: [float("nan")])
