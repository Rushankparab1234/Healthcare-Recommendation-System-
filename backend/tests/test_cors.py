import uuid

import pytest
from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


@pytest.mark.parametrize(
    "origin",
    ["http://localhost:5173", "http://127.0.0.1:5173"],
)
def test_auth_registration_preflight_allows_development_frontend(origin: str):
    response = client.options(
        "/api/v1/auth/register",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
    assert "POST" in response.headers["access-control-allow-methods"]
    allowed_headers = response.headers["access-control-allow-headers"].lower()
    assert "authorization" in allowed_headers
    assert "content-type" in allowed_headers
    # The frontend uses bearer tokens, not cross-origin cookies.
    assert "access-control-allow-credentials" not in response.headers


def test_registration_endpoint_returns_token_and_cors_headers():
    origin = "http://127.0.0.1:5173"
    response = client.post(
        "/api/v1/auth/register",
        headers={"Origin": origin},
        json={
            "email": f"cors.{uuid.uuid4()}@example.com",
            "full_name": "CORS Regression",
            "password": "A-long-secure-password-123",
        },
    )

    assert response.status_code == 201
    assert response.headers["access-control-allow-origin"] == origin
    assert response.json()["token_type"] == "bearer"
    assert response.json()["access_token"]


@pytest.mark.parametrize(
    "origin",
    ["http://localhost:5173", "http://127.0.0.1:5173"],
)
def test_assistant_preflight_and_authenticated_post_allow_development_origin(origin: str):
    preflight = client.options(
        "/api/v1/assistant",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        },
    )

    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == origin
    assert "POST" in preflight.headers["access-control-allow-methods"]
    allowed_headers = preflight.headers["access-control-allow-headers"].lower()
    assert "authorization" in allowed_headers
    assert "content-type" in allowed_headers
    assert "access-control-allow-credentials" not in preflight.headers

    registration = client.post(
        "/api/v1/auth/register",
        headers={"Origin": origin},
        json={
            "email": f"assistant-cors.{uuid.uuid4()}@example.com",
            "full_name": "Assistant CORS Regression",
            "password": "A-long-secure-password-123",
        },
    )
    assert registration.status_code == 201

    assistant_response = client.post(
        "/api/v1/assistant",
        headers={
            "Origin": origin,
            "Authorization": f"Bearer {registration.json()['access_token']}",
        },
        json={"question": "What can cause a cough?"},
    )
    assert assistant_response.status_code == 200, assistant_response.text
    assert assistant_response.headers["access-control-allow-origin"] == origin
    assert assistant_response.json()["answer"]
