from datetime import datetime, timezone

import pytest
from app.core.config import Settings
from app.main import app
from app.services.knowledge import answer_from_sources, retrieve
from app.services.rag import generation, ingestion
from app.services.rag.schemas import RetrievedChunk, SourceRecord
from fastapi.testclient import TestClient
from pydantic import ValidationError

client = TestClient(app)


def _token(email: str) -> str:
    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "full_name": "RAG Test User",
            "password": "A-long-secure-password-123",
        },
    )
    assert response.status_code == 201
    return response.json()["access_token"]


def test_retrieval_returns_source_metadata_and_citations_are_retrieved():
    chunks = retrieve("How long does an acute cough usually last?")
    assert chunks
    assert chunks[0]["source_id"] == "medlineplus-cough"
    assert chunks[0]["source_url"] == "https://medlineplus.gov/cough.html"
    assert chunks[0]["retrieved_at"]
    answer = answer_from_sources("How long does an acute cough usually last?")
    assert answer["sources"]
    assert {item["id"] for item in answer["sources"]}.issubset({item["source_id"] for item in chunks})


def test_unmatched_and_urgent_questions_do_not_use_rag_sources():
    unmatched = answer_from_sources("What is the capital of France?")
    assert unmatched["retrieval_status"] == "no_relevant_source"
    assert unmatched["sources"] == []
    urgent = answer_from_sources("I have crushing chest pain and cannot breathe")
    assert urgent["retrieval_status"] == "emergency-safety"
    assert urgent["sources"] == []
    assert "now" in urgent["answer"].lower()
    general = answer_from_sources("What urgent warning signs with chest pain need medical help?")
    assert general["retrieval_status"] == "sources_retrieved"
    assert general["sources"][0]["id"] == "medlineplus-chest-pain"
    personal = answer_from_sources("Should I stop taking my prescribed medicine?")
    assert personal["generation"] == "safety_boundary"
    assert personal["sources"] == []
    diagnosis = answer_from_sources("I have a headache. What do I have?")
    assert diagnosis["generation"] == "safety_boundary"
    assert diagnosis["sources"] == []


def test_head_injury_with_confusion_bypasses_retrieval_and_uses_emergency_guidance():
    response = answer_from_sources("I have a headache after hitting my head and now I am confused.")
    assert response["retrieval_status"] == "emergency-safety"
    assert response["sources"] == []
    assert "112" in response["answer"]


def test_symptom_statement_without_a_question_gets_a_brief_clarification():
    response = answer_from_sources("I have a mild headache since this morning.")
    assert response["generation"] == "clarification"
    assert "possible causes" in response["answer"]
    assert "general self-care" in response["answer"]
    assert response["sources"] == []
    assert response["retrieval_status"] == "no_relevant_source"


def test_general_wellness_does_not_retrieve_unrelated_condition_documents():
    result = answer_from_sources("How can I improve my health?")
    assert result["retrieval_status"] == "no_relevant_source"
    assert result["sources"] == []
    assert retrieve("How can I improve my health?") == []


def test_follow_up_resolves_only_from_explicit_context_question():
    response = answer_from_sources(
        "What about children?", context_question="How long does an acute cough usually last?"
    )
    assert response["follow_up_resolved"] is True
    assert response["sources"][0]["id"] == "medlineplus-cough"

    unrelated = answer_from_sources("What about children?")
    assert unrelated["follow_up_resolved"] is False
    assert unrelated["sources"] == []

    topic_change = answer_from_sources(
        "What about exercise?", context_question="How long does an acute cough usually last?"
    )
    assert topic_change["follow_up_resolved"] is False
    assert topic_change["sources"] == []

    emergency_follow_up = answer_from_sources(
        "What should I do now?",
        context_question="I have crushing chest pain and cannot breathe",
        context_is_emergency=True,
    )
    assert emergency_follow_up["retrieval_status"] == "emergency-safety"
    assert "112" in emergency_follow_up["answer"]


def test_source_permissions_duplicate_detection_and_document_versioning(tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "REGISTRY_PATH", tmp_path / "registry.json")
    monkeypatch.setattr(ingestion, "DOCUMENTS_PATH", tmp_path / "documents.json")
    monkeypatch.setattr(ingestion, "INDEX_PATH", tmp_path / "index.json")
    denied = SourceRecord(
        id="unverified",
        title="Test source",
        source_name="Test publisher",
        source_url="https://example.test/health",
        publisher="Test publisher",
        category="Test",
        permissions_verified=False,
    )
    ingestion.register_source(denied)
    with pytest.raises(ValueError, match="permissions"):
        ingestion.ingest_document("unverified", "Long enough text " * 8)

    approved = denied.model_copy(
        update={
            "id": "approved",
            "permissions_verified": True,
            "permission_basis": "Written permission recorded for this test fixture.",
            "allowed_url_prefixes": ["https://example.test/health"],
        }
    )
    ingestion.register_source(approved)
    with pytest.raises(ValueError, match="approved URL prefixes"):
        ingestion.ingest_document(
            "approved",
            "This text is intentionally long enough for an otherwise valid fixture upload.",
            source_url="https://example.test/health.evil",
        )
    first = ingestion.ingest_document("approved", "First source text is long enough to create a valid fixture. " * 2)
    duplicate = ingestion.ingest_document(
        "approved", "First source text is long enough to create a valid fixture. " * 2
    )
    second = ingestion.ingest_document("approved", "Revised source text is long enough to make a second version. " * 2)
    assert first["status"] == "ingested" and first["version"] == 1
    assert duplicate["status"] == "duplicate" and duplicate["version"] == 1
    assert second["status"] == "ingested" and second["version"] == 2


def test_supported_loaders_clean_html_and_extract_markdown_metadata():
    assert ingestion.load_document_bytes("note.txt", b"Readable text") == "Readable text"
    html = b"<nav>skip</nav><main><h1>Health</h1><p>Trusted content</p></main>"
    assert "skip" not in ingestion.load_document_bytes("page.html", html)
    markdown = b"---\ntitle: Safe title\nupdated_date: 2026-11-20\n---\n# Body\nReadable text"
    assert ingestion.extract_document_metadata("page.md", markdown) == {
        "title": "Safe title",
        "updated_date": "2026-11-20",
    }
    assert "Body" in ingestion.load_document_bytes("page.md", markdown)
    with pytest.raises(ValueError, match="Unsupported"):
        ingestion.load_document_bytes("page.docx", b"x")
    with pytest.raises(ValueError, match="UTF-8"):
        ingestion.load_document_bytes("page.txt", b"\xff")


def test_local_extractive_provider_uses_sources_without_external_calls():
    source = RetrievedChunk(
        chunk_id="s:1:0",
        text="Approved source information about general health education.",
        source_id="s",
        title="Source",
        source_name="Publisher",
        source_url="https://example.test/",
        publisher="Publisher",
        category="Health",
        retrieved_at=datetime.now(timezone.utc),
        content_hash="hash",
        document_version=1,
        score=0.9,
    )
    answer, mode = generation.generate_grounded_answer("question", [source])
    assert mode == "local_evidence_template"
    assert "Approved source information" in answer.answer
    assert answer.citation_ids == ["s"]


def test_external_or_paid_provider_configuration_is_rejected():
    with pytest.raises(ValidationError):
        Settings(app_env="test", rag_llm_provider="openai_compatible")
    with pytest.raises(ValidationError, match="External inference is disabled"):
        Settings(app_env="test", healthwise_allow_external_free_api=True)
    with pytest.raises(ValidationError, match="Paid inference is forbidden"):
        Settings(app_env="test", healthwise_allow_paid_apis=True)


def test_conversation_history_feedback_deletion_and_user_scoping():
    owner = _token("rag-owner@example.com")
    other = _token("rag-other@example.com")
    owner_headers = {"Authorization": f"Bearer {owner}"}
    other_headers = {"Authorization": f"Bearer {other}"}
    assert client.get("/api/v1/knowledge/admin/sources", headers=owner_headers).status_code == 403
    response = client.post(
        "/api/v1/assistant", headers=owner_headers, json={"question": "How long does an acute cough usually last?"}
    )
    assert response.status_code == 200
    conversation_id = response.json()["conversation_id"]
    assert response.json()["sources"][0]["id"] == "medlineplus-cough"
    follow_up = client.post(
        "/api/v1/assistant",
        headers=owner_headers,
        json={"question": "What about children?", "context_conversation_id": conversation_id},
    )
    assert follow_up.status_code == 200
    assert follow_up.json()["follow_up_resolved"] is True
    assert follow_up.json()["conversation_id"] == conversation_id
    assert follow_up.json()["sources"][0]["id"] == "medlineplus-cough"
    denied_context = client.post(
        "/api/v1/assistant",
        headers=other_headers,
        json={"question": "What about children?", "context_conversation_id": conversation_id},
    )
    assert denied_context.status_code == 404
    history = client.get("/api/v1/assistant/history", headers=owner_headers).json()
    assert conversation_id in {item["id"] for item in history["items"]}
    detail = client.get(f"/api/v1/assistant/history/{conversation_id}", headers=owner_headers)
    assert detail.status_code == 200
    assert [(item["role"], item["turn_index"]) for item in detail.json()["messages"]] == [
        ("user", 1),
        ("assistant", 1),
        ("user", 2),
        ("assistant", 2),
    ]
    assert client.get(f"/api/v1/assistant/history/{conversation_id}", headers=other_headers).status_code == 404
    feedback = client.post(
        "/api/v1/assistant/feedback", headers=owner_headers, json={"conversation_id": conversation_id, "helpful": True}
    )
    assert feedback.status_code == 201
    assert client.delete(f"/api/v1/assistant/history/{conversation_id}", headers=owner_headers).status_code == 204
    assert (
        client.get(
            f"/api/v1/assistant/history/{follow_up.json()['conversation_id']}", headers=owner_headers
        ).status_code
        == 404
    )
    assert client.get("/api/v1/assistant/history", headers=owner_headers).json()["total"] == 0


def test_multi_turn_context_topic_changes_additional_symptoms_and_emergency_reassessment():
    headers = {"Authorization": f"Bearer {_token('multi-turn@example.com')}"}

    def ask(question, conversation_id=None):
        response = client.post(
            "/api/v1/assistant",
            headers=headers,
            json={"question": question, "context_conversation_id": conversation_id},
        )
        assert response.status_code == 200, response.text
        return response.json()

    first = ask("I have a mild headache since this morning. What could be the cause?")
    thread_id = first["conversation_id"]
    recovery = ask("What can I do to recover from it?", thread_id)
    doctor = ask("When should I see a doctor?", thread_id)
    fever = ask("What if I also have a fever?", thread_id)
    assert recovery["follow_up_resolved"] and doctor["follow_up_resolved"] and fever["follow_up_resolved"]
    assert fever["conversation_resolution"]["classification"] == "additional_symptom"
    assert {"headache", "fever"}.issubset(fever["conversation_resolution"]["topics"])

    breathing = ask("What if I also have difficulty breathing?", thread_id)
    assert breathing["retrieval_status"] == "emergency-safety"
    assert breathing["generation"] == "deterministic-safety"
    assert breathing["conversation_id"] == thread_id

    changed = ask("What is asthma?", thread_id)
    assert changed["conversation_resolution"]["classification"] == "topic_change"
    assert changed["conversation_resolution"]["topic"] == "asthma"
    symptoms = ask("What are its symptoms?", thread_id)
    assert symptoms["follow_up_resolved"] is True
    assert symptoms["conversation_resolution"]["topic"] == "asthma"

    diabetes = ask("I have diabetes. How can I improve my health?")
    diabetes_id = diabetes["conversation_id"]
    for prompt in (
        "What food should I eat?",
        "What complications should I know about?",
        "What questions should I ask my doctor?",
    ):
        turn = ask(prompt, diabetes_id)
        assert turn["follow_up_resolved"] is True
        assert turn["conversation_resolution"]["topic"] == "diabetes"

    abdominal = ask("I have stomach pain since this morning.")
    abdominal_id = abdominal["conversation_id"]
    for prompt in (
        "What could cause it?",
        "What symptoms would make it urgent?",
        "What information should I give a doctor?",
    ):
        turn = ask(prompt, abdominal_id)
        assert turn["follow_up_resolved"] is True
        assert turn["conversation_resolution"]["topic"] == "abdominal_pain"

    cough = ask("I have a cough and fever.")
    breathing = ask("What if I also have difficulty breathing?", cough["conversation_id"])
    assert breathing["retrieval_status"] == "emergency-safety"

    new_thread = ask("What can I do to recover from it?")
    assert new_thread["conversation_resolution"]["classification"] != "continuation"
    assert new_thread["conversation_id"] != thread_id
