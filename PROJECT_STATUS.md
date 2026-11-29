# HealthWise AI Project Status

## Current status

Integrated backend platform milestone implemented on top of the existing prototype. The FastAPI backend now provides a modular layered architecture (configuration, logging with PII/secret redaction, custom exception handling, rate limiting, SQLAlchemy 2.x repositories, business services, JWT authentication with logout revocation, RBAC, full provider management, structured user preferences, interaction tracking, and an adaptive production recommendation service). This remains an educational healthcare-navigation prototype using synthetic provider/interaction records—not a diagnostic, treatment, clinical-triage, booking, or production patient-data system.

## Implemented and verified

- **Modular backend architecture**: Separated into `core/` (`config.py`, `security.py`, `logging.py`, `exceptions.py`, `rate_limit.py`), `database/` (`session.py`), `repositories/` (`user_repository.py`, `profile_repository.py`, `provider_repository.py`, `interaction_repository.py`, `recommendation_repository.py`), `services/` (`auth_service.py`, `profile_service.py`, `provider_service.py`, `interaction_service.py`, `recommendation_service.py`, `knowledge.py`), `dependencies/auth.py`, `models.py`, `schemas.py`, and thin FastAPI routers (`api/v1/routes.py`, `main.py` with `lifespan`).
- **Database & Alembic migrations**: Added complete baseline `0000_baseline_tables` (for clean greenfield upgrades) and `0003_backend_platform_expansion`, extending `users`, `patient_profiles`, `providers`, `recommendations`, and `feedback` and creating `user_preferences`, `provider_interactions`, and `revoked_tokens`. Verified `alembic upgrade head` on both the canonical root `healthwise.db` (from `0002` to `0003`) and a fresh SQLite database (`0000` to `0003`).
- **Authentication & authorization**: Argon2id password hashing, JWT tokens with `jti` claims, `/api/v1/auth/logout` token revocation persisted in `revoked_tokens`, active-user validation, and role-based access control (`patient` vs `admin`).
- **Provider management**: Search, multi-attribute filtering (`specialty`, `location`, `consultation_type`, `language`, `max_budget`, `min_experience`), sorting, pagination (`X-Total-Count` headers + optional `envelope=true`), and admin-only create, update, and soft-deactivation (`is_active=false`). Synthetic/unverified provider and availability disclosures are preserved.
- **Preferences & interactions**: `/api/v1/users/me`, `/api/v1/users/me/preferences`, `/api/v1/interactions`, `/api/v1/providers/saved`, and `/api/v1/providers/{provider_id}/save`. Views are recorded neutrally and never treated as negative feedback.
- **Production recommendation service**: Integrates `ContentBasedRecommender`, `CollaborativeFilteringRecommender`, `HybridRecommender`, and `diversity_metrics` (`intra_list_diversity`) behind an adaptive strategy selector configurable via environment settings:
  - Cold-start users with 0 saves: uses onboarding/query preferences (`cold_start_content`) or transparent diversity/availability fallback (`cold_start_diverse_fallback`).
  - Limited-history users: prioritizes content-based matching and blends collaborative signals only when evidence exists (`limited_history_hybrid` / `limited_history_content_priority`).
  - Established users: uses Reciprocal Rank Fusion (`hybrid_rrf`) when collaborative candidate coverage meets `REC_MIN_CF_CANDIDATES`, or normalized weighted hybrid (`hybrid_weighted`) / content fallback (`content_fallback_no_cf`).
  - New providers and missing CF scores: never penalized or discarded; new providers (`0` catalog saves) preserve full normalized content rank fairness.
  - Explanations list matched specialty, location, consultation type, language, budget, availability, and experience without implying clinical suitability or verified quality.
  - Recommendation history is persisted and queryable via `/api/v1/recommendations/history` and `/api/v1/recommendations/{recommendation_id}`.

## Verification results

- **Backend pytest suite (`backend/tests`)**: **87 passed** (1 warning about `httpx` in Starlette TestClient) covering API integration, auth/logout revocation, RBAC, provider CRUD/filtering/pagination, preferences, interactions, database migrations (`0000`–`0003`), PostgreSQL DDL compilation, cold-start users, limited history, new providers, missing CF scores, safety/NLP, knowledge retrieval, and existing ML model tests.
- **Ruff**: Passed (`All checks passed!`) on `backend/app`, `backend/migrations`, `backend/tests/test_platform_api.py`, `backend/tests/test_production_recommender.py`, and `backend/tests/test_database_migrations.py`.
- **Alembic**: Applied `0003_backend_platform_expansion` cleanly to repository-root `healthwise.db` and verified clean greenfield `alembic upgrade head` in tests.
- **PostgreSQL**: DDL compilation verified for all tables (including `user_preferences`, `provider_interactions`, and `revoked_tokens`); live PostgreSQL server connectivity and migrations remain unverified until run against a PostgreSQL instance.

## Known limitations and risks

- Local verification uses SQLite (`healthwise.db`); live PostgreSQL server connectivity, concurrency, and migrations have not been tested against a running PostgreSQL instance.
- Rate limiting uses an in-memory sliding-window store per process; multi-worker production deployments should swap in a Redis-backed limiter.
- All seeded providers (`demo-*` and `data/synthetic/providers_v2.csv`) and collaborative signals remain synthetic and unverified; no real credential verification, booking, email verification, or password recovery is implemented.
- Emergency rules and symptom phrase extraction are deterministic baselines and are not clinically validated.
