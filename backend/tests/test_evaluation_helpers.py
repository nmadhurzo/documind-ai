"""Unit tests for the evaluation script's helpers (no models, no database)."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "run_eval", Path(__file__).resolve().parents[1] / "evaluation" / "run_eval.py"
)
run_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_eval)


class RecordingLLM:
    def __init__(self, reply: str) -> None:
        self.reply, self.prompts = reply, []

    def chat(self, messages, temperature=None) -> str:
        self.prompts.append(messages[-1].content)
        return self.reply


class UnitEmbedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def test_citation_markers_are_removed_before_generating_questions() -> None:
    llm = RecordingLLM("What is the budget?")
    run_eval.answer_relevance(llm, UnitEmbedder(), "Budget?", "The budget is 5 million taka [1][2].")
    assert "[1]" not in llm.prompts[0] and "5 million taka" in llm.prompts[0]


def test_answer_citing_nothing_has_zero_faithfulness() -> None:
    """Uncited answers must count as unsupported, not drop out of the average."""
    assert run_eval.judge_faithfulness(RecordingLLM("YES"), "The budget is 5 million.", []) == 0.0
    assert run_eval.judge_faithfulness(RecordingLLM("YES"), "", ["context"]) is None


@pytest.mark.parametrize(
    ("answer", "facts", "expected"),
    [
        ("রিভারবেন্ড ৪.২ মিলিয়ন লিটার [1]।", [["4.2"]], True),  # Bangla digits normalized
        ("It opens at 9 am and closes at 8 pm.", [["9 am"], ["8 pm"]], True),
        ("It opens at 9 am.", [["9 am"], ["8 pm"]], False),  # every fact group needed
    ],
)
def test_facts_present(answer, facts, expected) -> None:
    assert run_eval.facts_present(answer, facts) is expected
