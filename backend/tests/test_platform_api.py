import uuid

from app.core.config import Settings
from app.core.exceptions import RateLimitExceededError
from app.core.logging import redact_sensitive_text
from app.core.rate_limit import SlidingWindowRateLimiter
from app.core.security import create_access_token, hash_password
from app.database.session import SessionLocal
from app.main import app
from app.models import Provider, User
from fastapi.testclient import TestClient

client = TestClient(app)


def _register_user(role: str = "patient") -> tuple[str, dict[str, str], str]:
    email = f"platform.{uuid.uuid4()}@example.com"
    password = "A-long-secure-password-123"
    if role == "admin":
        with SessionLocal() as db:
            admin = User(
                email=email,
                full_name="Platform Admin",
                hashed_password=hash_password(password),
                role="admin",
            )
            db.add(admin)
            db.commit()
            db.refresh(admin)
            user_id = admin.id
        token = create_access_token(user_id, "admin")
    else:
        res = client.post(
            "/api/v1/auth/register",
            json={"email": email, "full_name": "Platform User", "password": password},
        )
        assert res.status_code == 201
        token = res.json()["access_token"]
        me = client.get("/api/v1/users/me", headers={"Authorization": f"Bearer {token}"})
        user_id = me.json()["id"]
    return user_id, {"Authorization": f"Bearer {token}"}, email


def test_root_health_and_logout_token_revocation():
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/health").status_code == 200

    _, headers, _ = _register_user()
    assert client.get("/api/v1/users/me", headers=headers).status_code == 200

    logout = client.post("/api/v1/auth/logout", headers=headers)
    assert logout.status_code == 200
    assert logout.json()["status"] == "logged_out"

    # Revoked token must no longer be accepted
    after_logout = client.get("/api/v1/users/me", headers=headers)
    assert after_logout.status_code == 401
    assert after_logout.json()["detail"] == "Token has been revoked"


def test_user_profile_and_preferences_crud():
    _, headers, _ = _register_user()

    update_me = client.put(
        "/api/v1/users/me",
        headers=headers,
        json={"full_name": "Updated Patient", "age": 34, "location": "Pune"},
    )
    assert update_me.status_code == 200
    assert update_me.json()["full_name"] == "Updated Patient"
    assert update_me.json()["profile"]["location"] == "Pune"

    prefs_put = client.put(
        "/api/v1/users/me/preferences",
        headers=headers,
        json={
            "preferred_specialties": ["Cardiology", "Pulmonology"],
            "preferred_locations": ["Mumbai", "Pune"],
            "preferred_consultation_types": ["video", "in-person"],
            "preferred_languages": ["English", "Marathi"],
            "max_budget_inr": 1000,
            "min_experience_years": 5,
            "preferred_availability": "Weekday mornings",
        },
    )
    assert prefs_put.status_code == 200
    prefs = prefs_put.json()
    assert prefs["preferred_specialties"] == ["Cardiology", "Pulmonology"]
    assert prefs["preferred_languages"] == ["English", "Marathi"]
    assert prefs["max_budget_inr"] == 1000

    prefs_get = client.get("/api/v1/users/me/preferences", headers=headers)
    assert prefs_get.status_code == 200
    assert prefs_get.json()["preferred_locations"] == ["Mumbai", "Pune"]

    # Invalid consultation type & negative budget rejected with structured error
    invalid = client.put(
        "/api/v1/users/me/preferences",
        headers=headers,
        json={"preferred_consultation_types": ["telepathy"], "max_budget_inr": -50},
    )
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "validation_error"


def test_admin_provider_crud_and_filtering_pagination_sorting():
    _, user_headers, _ = _register_user("patient")
    _, admin_headers, _ = _register_user("admin")
    pid = f"custom-{uuid.uuid4().hex[:8]}"

    # Non-admin cannot create, update, or deactivate providers
    forbidden = client.post(
        "/api/v1/providers",
        headers=user_headers,
        json={
            "id": pid,
            "name": "Unauthorized Clinic",
            "specialty": "Cardiology",
            "location": "Mumbai",
            "consultation_type": "video",
        },
    )
    assert forbidden.status_code == 403

    created = client.post(
        "/api/v1/providers",
        headers=admin_headers,
        json={
            "id": pid,
            "name": "Aardvark Heart Care",
            "specialty": "Cardiology",
            "location": "Hyderabad",
            "consultation_type": "hybrid",
            "languages": ["English", "Telugu"],
            "experience_years": 15,
            "consultation_fee_inr": 750,
            "availability_pattern": "Weekends",
            "availability_score": 0.91,
            "is_demo": True,
        },
    )
    assert created.status_code == 201
    body = created.json()
    assert body["id"] == pid
    assert "not verified" in body["verification_status"]
    assert body["availability"]["is_bookable"] is False

    # Filter by language, budget, specialty, location, consultation_type, and envelope pagination
    filtered = client.get(
        "/api/v1/providers",
        params={
            "specialty": "Cardiology",
            "location": "Hyderabad",
            "consultation_type": "video",
            "language": "Telugu",
            "max_budget": 800,
            "min_experience": 10,
            "sort_by": "consultation_fee_inr",
            "sort_order": "asc",
            "page": 1,
            "page_size": 5,
            "envelope": True,
        },
    )
    assert filtered.status_code == 200
    assert filtered.headers["X-Total-Count"] == "1"
    assert filtered.json()["total"] == 1
    assert filtered.json()["items"][0]["id"] == pid

    # Admin update
    updated = client.patch(
        f"/api/v1/providers/{pid}",
        headers=admin_headers,
        json={"consultation_fee_inr": 650, "location": "Mumbai"},
    )
    assert updated.status_code == 200
    assert updated.json()["consultation_fee_inr"] == 650
    assert updated.json()["location"] == "Mumbai"

    # Admin deactivate hides provider from active listing & detail
    deactivated = client.delete(f"/api/v1/providers/{pid}", headers=admin_headers)
    assert deactivated.status_code == 200
    assert deactivated.json()["is_active"] is False
    assert client.get(f"/api/v1/providers/{pid}").status_code == 404


def test_interactions_views_not_negative_and_saved_providers_listing():
    _, headers, _ = _register_user()

    # Record view interaction via POST /interactions and detail?record_view=true
    view_res = client.post(
        "/api/v1/interactions",
        headers=headers,
        json={"provider_id": "demo-cardio-1", "interaction_type": "view", "context": {"source": "directory"}},
    )
    assert view_res.status_code == 201
    assert view_res.json()["interaction_type"] == "view"

    detail_view = client.get("/api/v1/providers/demo-pulmo-1?record_view=true", headers=headers)
    assert detail_view.status_code == 200

    # Save via /interactions and check /providers/saved
    save_res = client.post(
        "/api/v1/interactions",
        headers=headers,
        json={"provider_id": "demo-cardio-1", "interaction_type": "save"},
    )
    assert save_res.status_code == 201

    saved_list = client.get("/api/v1/providers/saved", headers=headers)
    assert saved_list.status_code == 200
    assert [item["id"] for item in saved_list.json()] == ["demo-cardio-1"]

    history = client.get("/api/v1/interactions", headers=headers, params={"interaction_type": "view"})
    assert history.status_code == 200
    assert history.json()["total"] == 2

    # Viewing a provider must NOT exclude it or penalize it in recommendations
    rec = client.post(
        "/api/v1/recommendations",
        headers=headers,
        json={
            "requested_specialty": "Pulmonology",
            "location": "Mumbai",
            "consultation_type": "in-person",
        },
    )
    assert rec.status_code == 200
    rec_ids = [item["provider_id"] for item in rec.json()["items"]]
    assert "demo-pulmo-1" in rec_ids


def test_recommendation_history_get_endpoint_and_cross_user_isolation():
    _, owner_headers, _ = _register_user()
    _, other_headers, _ = _register_user()

    client.put(
        "/api/v1/users/me/preferences",
        headers=owner_headers,
        json={
            "preferred_specialties": ["Cardiology"],
            "preferred_locations": ["Mumbai"],
            "preferred_consultation_types": ["video"],
            "preferred_languages": ["English"],
        },
    )

    rec = client.get("/api/v1/recommendations", headers=owner_headers)
    assert rec.status_code == 200
    data = rec.json()
    assert data["recommendation_id"]
    assert data["items"]
    assert data["strategy_metadata"]["strategy_used"] == "cold_start_content"
    for item in data["items"]:
        assert "not clinical suitability" in item["explanation"].lower()

    hist = client.get("/api/v1/recommendations/history", headers=owner_headers)
    assert hist.status_code == 200
    assert hist.json()["total"] == 1
    rec_id = hist.json()["items"][0]["id"]

    assert client.get(f"/api/v1/recommendations/{rec_id}", headers=owner_headers).status_code == 200
    assert client.get(f"/api/v1/recommendations/{rec_id}", headers=other_headers).status_code == 404


def test_rate_limiter_and_log_redaction_and_invalid_inputs():
    limiter = SlidingWindowRateLimiter()
    limiter.check("auth:127.0.0.1", max_requests=2, window_seconds=60)
    limiter.check("auth:127.0.0.1", max_requests=2, window_seconds=60)
    try:
        limiter.check("auth:127.0.0.1", max_requests=2, window_seconds=60)
        raise AssertionError("Expected RateLimitExceededError")
    except RateLimitExceededError as exc:
        assert exc.status_code == 429
        assert exc.retry_after >= 1

    redacted = redact_sensitive_text(
        "Authorization: Bearer abc.def.ghi email=patient@example.com password='my-secret-password'"
    )
    assert "abc.def.ghi" not in redacted
    assert "patient@example.com" not in redacted
    assert "my-secret-password" not in redacted

    # Config validation checks recommendation weights
    cfg = Settings(app_env="test", database_url="sqlite://")
    assert cfg.rec_cf_weight == 0.60
    assert cfg.rec_content_weight == 0.40
    assert cfg.rate_limit_enabled is False

    # Synthetic catalog is seeded and non-empty
    with SessionLocal() as db:
        assert db.query(Provider).count() >= 7
