from app.generation.citations import parse_answer
from app.generation.prompts import Source, build_answer_messages, build_rewrite_messages, format_location


def test_parse_valid_citations_in_order_of_first_use() -> None:
    parsed = parse_answer("B is true [2]. A too [1][2].", source_count=3)

    assert parsed.cited_numbers == [2, 1]
    assert parsed.text == "B is true [2]. A too [1][2]."
    assert not parsed.insufficient


def test_parse_drops_out_of_range_and_splits_grouped_citations() -> None:
    parsed = parse_answer("Fact [1, 4]. Other [0]. More [৩].", source_count=3)

    assert parsed.text == "Fact [1]. Other. More [3]."
    assert parsed.cited_numbers == [1, 3]


def test_parse_detects_insufficient_marker() -> None:
    assert parse_answer("INSUFFICIENT_EVIDENCE", 3).insufficient
    assert parse_answer(" insufficient evidence ", 3).insufficient
    long_answer = parse_answer("The plant is big [1]. INSUFFICIENT_EVIDENCE for the rest.", 3)
    assert not long_answer.insufficient
    assert "INSUFFICIENT" not in long_answer.text


def test_empty_answer_counts_as_insufficient() -> None:
    assert parse_answer("   ", 3).insufficient


def test_answer_prompt_numbers_sources_and_sets_language() -> None:
    sources = [
        Source(1, "report.pdf", 2, 2, "exact", "Chlorine was low."),
        Source(2, "notes.docx", 1, 2, "approximate", "পানি পরিষ্কার।"),
    ]
    system, user = build_answer_messages("Was the water safe?", sources, "bn")

    assert "ONLY" in system.content and "INSUFFICIENT_EVIDENCE" in system.content
    assert '<source id="1" location="report.pdf, page 2">\nChlorine was low.\n</source>' in user.content
    assert '<source id="2" location="notes.docx, ~pages 1-2">' in user.content
    assert "Answer in Bangla" in user.content


def test_location_formatting() -> None:
    assert format_location(Source(1, "a.txt", 1, 1, "none", "")) == "a.txt"
    assert format_location(Source(1, "a.pdf", 3, 4, "exact", "")) == "a.pdf, pages 3-4"


def test_rewrite_prompt_contains_history() -> None:
    _, user = build_rewrite_messages("How big is it?", [("What is Riverbend?", "A water plant [1].")])

    assert "User: What is Riverbend?" in user.content
    assert "Follow-up question: How big is it?" in user.content


def test_garbled_ollama_reply_is_reported_as_unavailable(monkeypatch) -> None:
    """A proxy error page or truncated body must become LLMUnavailableError
    (shown to the user as 503), not an unhandled 500."""
    import io

    import pytest

    from app.generation import llm as llm_module

    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(llm_module.urllib.request, "urlopen", lambda *a, **k: FakeResponse(b"<html>Bad Gateway</html>"))
    client = llm_module.OllamaLLM("http://localhost:11434", "any-model")
    with pytest.raises(llm_module.LLMUnavailableError):
        client.chat([llm_module.ChatMessage("user", "hi")])
