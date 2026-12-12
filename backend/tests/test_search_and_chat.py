"""Search modes, the full RAG pipeline (with fakes), conversations, isolation."""

from fastapi.testclient import TestClient

from app.generation.prompts import INSUFFICIENT_EVIDENCE_REPLY

SEARCH = "/api/v1/search"
CHAT = "/api/v1/chat"

WATER = (
    "The Riverbend plant treats 4.2 million litres of water per day. "
    "Chlorine levels stayed below 0.5 mg/L in every sample."
)
LIBRARY = "The city library opens at nine in the morning and closes at six."
DHAKA = "ঢাকা বাংলাদেশের রাজধানী। পদ্মা সেতু দেশের দীর্ঘতম সেতু।"


def setup_docs(register_user, upload, email: str = "reader@example.com") -> dict[str, str]:
    headers = register_user(email)
    upload(headers, "water.txt", WATER.encode())
    upload(headers, "library.txt", LIBRARY.encode())
    upload(headers, "dhaka.txt", DHAKA.encode())
    return headers


# ---------------------------------------------------------------- search


def test_all_search_modes_find_the_relevant_document(client: TestClient, register_user, upload) -> None:
    headers = setup_docs(register_user, upload)

    for mode in ["vector", "bm25", "hybrid"]:
        response = client.post(SEARCH, headers=headers, json={"query": "chlorine levels", "mode": mode})
        hits = response.json()["hits"]
        assert hits and hits[0]["document_name"] == "water.txt", mode


def test_hybrid_search_reports_both_ranks_and_timings(client: TestClient, register_user, upload) -> None:
    headers = setup_docs(register_user, upload)

    body = client.post(SEARCH, headers=headers, json={"query": "library opens"}).json()

    top = body["hits"][0]
    assert top["document_name"] == "library.txt"
    assert top["vector_rank"] == 1 and top["bm25_rank"] == 1
    assert top["rerank_score"] is not None
    assert {"embed_query", "vector_search", "bm25_search", "rerank"} <= set(body["timings_ms"])


def test_bangla_search_with_inflected_query(client: TestClient, register_user, upload) -> None:
    headers = setup_docs(register_user, upload)

    hits = client.post(SEARCH, headers=headers, json={"query": "ঢাকার রাজধানী", "mode": "bm25"}).json()["hits"]

    assert hits[0]["document_name"] == "dhaka.txt"


def test_search_can_be_limited_to_selected_documents(client: TestClient, register_user, upload) -> None:
    headers = setup_docs(register_user, upload)
    library_id = next(d["id"] for d in client.get("/api/v1/documents", headers=headers).json()
                      if d["filename"] == "library.txt")

    hits = client.post(SEARCH, headers=headers, json={"query": "chlorine", "document_ids": [library_id]}).json()["hits"]

    assert all(h["document_name"] == "library.txt" for h in hits)


def test_search_never_returns_other_users_chunks(client: TestClient, register_user, upload) -> None:
    setup_docs(register_user, upload, "alice@example.com")
    bob = register_user("bob@example.com")
    upload(bob, "bob.txt", b"Bob's notes about gardening and tomatoes.")

    for mode in ["vector", "bm25", "hybrid"]:
        hits = client.post(SEARCH, headers=bob, json={"query": "chlorine water library", "mode": mode}).json()["hits"]
        assert {h["document_name"] for h in hits} <= {"bob.txt"}, mode


def test_search_with_other_users_document_id_returns_nothing(client: TestClient, register_user, upload) -> None:
    alice = setup_docs(register_user, upload, "alice@example.com")
    alice_doc = client.get("/api/v1/documents", headers=alice).json()[0]["id"]
    bob = register_user("bob@example.com")

    hits = client.post(SEARCH, headers=bob, json={"query": "water", "document_ids": [alice_doc]}).json()["hits"]

    assert hits == []


# ---------------------------------------------------------------- chat


def test_chat_answers_with_verified_citations(client: TestClient, register_user, upload, fake_llm) -> None:
    headers = setup_docs(register_user, upload)

    body = client.post(CHAT, headers=headers, json={"question": "What were the chlorine levels?"}).json()

    assert body["insufficient_evidence"] is False
    assert body["grounded"] is True
    assert body["citations"][0]["document_name"] == "water.txt"
    assert body["citations"][0]["page_start"] == 1
    assert "[1]" in body["answer"]
    assert body["language"] == "en"
    # The LLM saw only the retrieved sources, numbered.
    prompt = fake_llm.calls[-1][-1].content
    assert "<source id=\"1\" location=\"water.txt" in prompt and "Gardening" not in prompt


def test_no_documents_means_honest_refusal_without_calling_llm(client: TestClient, register_user, fake_llm) -> None:
    headers = register_user()

    body = client.post(CHAT, headers=headers, json={"question": "What is the budget?"}).json()

    assert body["insufficient_evidence"] is True
    assert body["answer"] == INSUFFICIENT_EVIDENCE_REPLY["en"]
    assert body["citations"] == []
    assert fake_llm.calls == []


def test_irrelevant_question_is_refused_before_generation(client: TestClient, register_user, upload, fake_llm) -> None:
    headers = setup_docs(register_user, upload)

    body = client.post(CHAT, headers=headers, json={"question": "Who won the football world cup?"}).json()

    assert body["insufficient_evidence"] is True
    assert fake_llm.calls == []  # rerank scores too low: no evidence, no LLM call


def test_llm_insufficient_marker_becomes_refusal(client: TestClient, register_user, upload, fake_llm) -> None:
    headers = setup_docs(register_user, upload)
    fake_llm.responder = lambda messages: "INSUFFICIENT_EVIDENCE"

    body = client.post(CHAT, headers=headers, json={"question": "What were chlorine levels last decade?"}).json()

    assert body["insufficient_evidence"] is True
    assert body["citations"] == []


def test_invalid_citations_are_removed(client: TestClient, register_user, upload, fake_llm) -> None:
    headers = setup_docs(register_user, upload)
    fake_llm.responder = lambda messages: "Chlorine stayed low [1][7]. Source nine says more [9]."

    body = client.post(CHAT, headers=headers, json={"question": "chlorine levels?"}).json()

    assert "[7]" not in body["answer"] and "[9]" not in body["answer"]
    assert [c["source_number"] for c in body["citations"]] == [1]


def test_uncited_answer_is_flagged_as_not_grounded(client: TestClient, register_user, upload, fake_llm) -> None:
    headers = setup_docs(register_user, upload)
    fake_llm.responder = lambda messages: "Chlorine was low."

    body = client.post(CHAT, headers=headers, json={"question": "chlorine levels?"}).json()

    assert body["grounded"] is False
    assert body["citations"] == []


def test_bangla_question_gets_bangla_instructions_and_refusal(client: TestClient, register_user, upload, fake_llm) -> None:
    headers = setup_docs(register_user, upload)

    answered = client.post(CHAT, headers=headers, json={"question": "ঢাকা কোন দেশের রাজধানী?"}).json()
    refused = client.post(CHAT, headers=register_user("x@example.com"), json={"question": "বাজেট কত?"}).json()

    assert answered["language"] == "bn"
    assert "Answer in Bangla" in fake_llm.calls[-1][-1].content
    assert answered["citations"][0]["document_name"] == "dhaka.txt"
    assert refused["answer"] == INSUFFICIENT_EVIDENCE_REPLY["bn"]


def test_follow_up_question_is_rewritten_with_history(client: TestClient, register_user, upload, fake_llm) -> None:
    headers = setup_docs(register_user, upload)
    first = client.post(CHAT, headers=headers, json={"question": "When does the library open?"}).json()

    second = client.post(
        CHAT, headers=headers,
        json={"question": "And when does it close?", "conversation_id": first["conversation_id"]},
    ).json()

    assert second["conversation_id"] == first["conversation_id"]
    assert "library" in second["standalone_question"]  # context carried over
    assert second["citations"][0]["document_name"] == "library.txt"


def test_conversation_history_endpoints(client: TestClient, register_user, upload) -> None:
    headers = setup_docs(register_user, upload)
    conversation_id = client.post(CHAT, headers=headers, json={"question": "chlorine levels?"}).json()["conversation_id"]

    listed = client.get("/api/v1/conversations", headers=headers).json()
    detail = client.get(f"/api/v1/conversations/{conversation_id}", headers=headers).json()

    assert [c["id"] for c in listed] == [conversation_id]
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant"]
    assert detail["messages"][1]["citations"][0]["document_name"] == "water.txt"
    assert client.delete(f"/api/v1/conversations/{conversation_id}", headers=headers).status_code == 204
    assert client.get("/api/v1/conversations", headers=headers).json() == []


def test_conversations_are_private(client: TestClient, register_user, upload) -> None:
    alice = setup_docs(register_user, upload, "alice@example.com")
    conversation_id = client.post(CHAT, headers=alice, json={"question": "chlorine?"}).json()["conversation_id"]
    bob = register_user("bob@example.com")

    assert client.get(f"/api/v1/conversations/{conversation_id}", headers=bob).status_code == 404
    assert client.delete(f"/api/v1/conversations/{conversation_id}", headers=bob).status_code == 404
    hijack = client.post(CHAT, headers=bob, json={"question": "hi", "conversation_id": conversation_id})
    assert hijack.status_code == 404
    assert client.get("/api/v1/conversations", headers=bob).json() == []


def test_llm_down_returns_503_and_saves_nothing(client: TestClient, register_user, upload, fake_llm) -> None:
    headers = setup_docs(register_user, upload)
    fake_llm.available = False

    response = client.post(CHAT, headers=headers, json={"question": "chlorine levels?"})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"
    assert client.get("/api/v1/conversations", headers=headers).json() == []


def test_question_length_is_validated(client: TestClient, register_user) -> None:
    headers = register_user()

    assert client.post(CHAT, headers=headers, json={"question": ""}).status_code == 422
    assert client.post(CHAT, headers=headers, json={"question": "x" * 2001}).status_code == 422


def test_bm25_cache_notices_delete_plus_upload_with_same_chunk_count(
    client: TestClient, register_user, upload
) -> None:
    """Deleting one document while another with the same number of chunks
    becomes ready must not leave the keyword index stale. (Inside a test
    transaction all rows share one timestamp, which reproduces that case.)"""
    headers = register_user()
    upload(headers, "alpha.txt", b"Alpha report about turbines.")
    upload(headers, "beta.txt", b"Beta report about bridges.")
    bm25 = {"mode": "bm25", "rerank": False}
    assert client.post(SEARCH, headers=headers, json={"query": "turbines", **bm25}).json()["hits"]

    alpha_id = next(d["id"] for d in client.get("/api/v1/documents", headers=headers).json()
                    if d["filename"] == "alpha.txt")
    assert client.delete(f"/api/v1/documents/{alpha_id}", headers=headers).status_code == 204
    upload(headers, "gamma.txt", b"Gamma report about harbours.")

    deleted = client.post(SEARCH, headers=headers, json={"query": "turbines", **bm25})
    assert deleted.status_code == 200 and deleted.json()["hits"] == []
    added = client.post(SEARCH, headers=headers, json={"query": "harbours", **bm25}).json()["hits"]
    assert [h["document_name"] for h in added] == ["gamma.txt"]
