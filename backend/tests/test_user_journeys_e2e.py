"""HTTP-level journeys across authentication, recommendations, and RAG history."""

from __future__ import annotations

import uuid

from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def register_user() -> tuple[dict[str, str], str]:
    email = f"journey-{uuid.uuid4().hex}@example.com"
    response = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Journey Patient", "email": email, "password": "Long-secure-password-123!"},
    )
    assert response.status_code == 201, response.text
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}, email


def test_new_and_returning_user_provider_recommendation_save_journey():
    headers, _email = register_user()
    assert client.get("/api/v1/providers/saved").status_code == 401

    user = client.get("/api/v1/users/me", headers=headers)
    assert user.status_code == 200
    assert user.json()["full_name"] == "Journey Patient"

    preferences = client.put(
        "/api/v1/users/me/preferences",
        headers=headers,
        json={"preferred_specialties": ["Cardiology"], "preferred_locations": ["Mumbai"]},
    )
    assert preferences.status_code == 200

    dashboard = client.get("/api/v1/patients/me/dashboard", headers=headers)
    assert dashboard.status_code == 200
    assert dashboard.json()["saved_provider_count"] == 0

    recommendations = client.get("/api/v1/recommendations", headers=headers)
    assert recommendations.status_code == 200
    items = recommendations.json()["items"]
    assert items, recommendations.text
    assert all("not clinical suitability" in item["explanation"].casefold() for item in items)
    provider_id = items[0]["provider_id"]

    provider = client.get(f"/api/v1/providers/{provider_id}?record_view=true", headers=headers)
    assert provider.status_code == 200
    assert provider.json()["is_demo"] is True
    assert "not verified" in provider.json()["verification_status"].casefold()

    saved = client.post(f"/api/v1/providers/{provider_id}/save", headers=headers)
    assert saved.status_code in {200, 201}
    saved_list = client.get("/api/v1/providers/saved", headers=headers)
    assert saved_list.status_code == 200
    assert provider_id in {item["id"] for item in saved_list.json()}

    returning_user_headers, _ = register_user()
    assert client.get("/api/v1/providers/saved", headers=returning_user_headers).json() == []
    assert client.get("/api/v1/recommendations/history", headers=returning_user_headers).json()["total"] == 0

    refreshed_dashboard = client.get("/api/v1/patients/me/dashboard", headers=headers)
    assert refreshed_dashboard.json()["saved_provider_count"] == 1
    assert provider_id in {item["id"] for item in refreshed_dashboard.json()["saved_providers"]}


def test_assistant_supported_follow_up_restore_feedback_and_safety_journey():
    headers, _email = register_user()
    supported = client.post(
        "/api/v1/assistant",
        headers=headers,
        json={"question": "What are common causes of a headache?"},
    )
    assert supported.status_code == 200
    first = supported.json()
    assert first["retrieval_status"] == "sources_retrieved"
    assert first["sources"]
    for source in first["sources"]:
        assert source["url"].startswith("https://")
        assert source["passage_ids"]
        assert source["passages"]
        assert set(source["passage_ids"]) == {passage["id"] for passage in source["passages"]}
    statement_passages = {
        passage_id
        for section in first.get("sections", [])
        for statement in section.get("statements", [])
        if statement.get("citation_ids")
        for passage_id in statement.get("source_passage_ids", [])
    }
    if statement_passages:
        assert {passage_id for source in first["sources"] for passage_id in source["passage_ids"]} == statement_passages

    follow_up = client.post(
        "/api/v1/assistant",
        headers=headers,
        json={"question": "How should I deal with it?", "context_conversation_id": first["conversation_id"]},
    )
    assert follow_up.status_code == 200
    second = follow_up.json()
    assert second["conversation_id"] == first["conversation_id"]
    assert second["follow_up_resolved"] is True
    assert (
        any(
            "self-care" in query.casefold() or "management" in query.casefold()
            for query in second.get("query_plan", {}).get("queries", [])
        )
        or second["sources"]
    )

    history = client.get("/api/v1/assistant/history?page_size=30", headers=headers)
    assert history.status_code == 200
    assert history.json()["total"] == 1
    restored = client.get(f"/api/v1/assistant/history/{first['conversation_id']}", headers=headers)
    assert restored.status_code == 200
    assert restored.json()["turn_count"] == 2
    assert [message["role"] for message in restored.json()["messages"]] == ["user", "assistant", "user", "assistant"]

    feedback = client.post(
        "/api/v1/assistant/feedback",
        headers=headers,
        json={"conversation_id": first["conversation_id"], "helpful": True},
    )
    assert feedback.status_code == 201

    other_headers, _ = register_user()
    assert client.get(f"/api/v1/assistant/history/{first['conversation_id']}", headers=other_headers).status_code == 404

    unsupported = client.post(
        "/api/v1/assistant",
        headers=headers,
        json={"question": "What general self-care can help with abdominal pain?"},
    )
    assert unsupported.status_code == 200
    assert unsupported.json()["retrieval_status"] == "no_relevant_source"
    assert unsupported.json()["sources"] == []

    emergency = client.post(
        "/api/v1/assistant",
        headers=headers,
        json={"question": "I have crushing chest pain and cannot breathe. What should I do?"},
    )
    assert emergency.status_code == 200
    assert emergency.json()["retrieval_status"] == "emergency-safety"
    assert emergency.json()["sources"] == []
    assert "now" in emergency.json()["answer"].casefold()

    emergency_follow_up = client.post(
        "/api/v1/assistant",
        headers=headers,
        json={
            "question": "I am now having crushing chest pain and cannot breathe.",
            "context_conversation_id": first["conversation_id"],
        },
    )
    assert emergency_follow_up.status_code == 200
    assert emergency_follow_up.json()["retrieval_status"] == "emergency-safety"
    assert emergency_follow_up.json()["sources"] == []

    knowledge = client.get("/api/v1/knowledge", params={"search": "common cold"})
    assert knowledge.status_code == 200
    article = next(item for item in knowledge.json() if "cold" in item["title"].casefold())
    detail = client.get(f"/api/v1/knowledge/{article['id']}")
    assert detail.status_code == 200
    assert detail.json()["content"]
    assert detail.json()["source_url"].startswith("https://")
    unsupported_topic = client.get("/api/v1/knowledge", params={"search": "general joint pain"})
    assert unsupported_topic.status_code == 200
    assert unsupported_topic.json() == []
