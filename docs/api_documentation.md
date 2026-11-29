# HealthWise AI API Documentation

Base URL: `http://localhost:8000`
Interactive OpenAPI docs: `http://localhost:8000/docs` (Swagger UI) and `http://localhost:8000/redoc`.

All provider, qualification, availability, and interaction records in the seeded catalog are **synthetic and unverified**. HealthWise AI does not infer diagnoses, prescribe treatments, or claim clinical suitability.

## Error Format

All errors return JSON with both FastAPI's `detail` field and a structured `error` envelope:

```json
{
  "detail": "Provider not found",
  "error": {
    "code": "not_found",
    "message": "Provider not found",
    "details": null,
    "request_id": "2c8d3f..."
  }
}
```

## Health

- `GET /health`
- `GET /api/v1/health`

Verifies database connectivity (`SELECT 1`) and returns `{ "status": "healthy", "database": "connected", ... }`.

## Authentication (`/api/v1/auth`)

- `POST /api/v1/auth/register` (201) — Register a `patient` account (`email`, `full_name`, `password` min 12 chars). Duplicate email returns HTTP `409`. Rate-limited.
- `POST /api/v1/auth/login` (200) — Authenticate and receive a JWT bearer token (`jti`, `sub`, `role`, `exp`). Rate-limited.
- `POST /api/v1/auth/logout` (200, Bearer auth) — Revokes the current token's `jti` in `revoked_tokens`. Subsequent calls with the revoked token return `401`.

## Users, Profiles, and Preferences (`/api/v1/users`, `/api/v1/patients`)

- `GET /api/v1/users/me` (Bearer auth) — Returns authenticated user metadata and patient profile summary.
- `PUT /api/v1/users/me`, `PATCH /api/v1/users/me` (Bearer auth) — Update `full_name` and/or profile fields (`age`, `sex`, `location`, `medical_history`, `allergies`, `preferences`, `consent_research`).
- `GET /api/v1/users/me/preferences` (Bearer auth) — Retrieve structured preferences (`preferred_specialties`, `preferred_locations`, `preferred_consultation_types`, `preferred_languages`, `max_budget_inr`, `min_experience_years`, `preferred_availability`).
- `PUT /api/v1/users/me/preferences`, `PATCH /api/v1/users/me/preferences` (Bearer auth) — Create or update structured preferences.
- `GET /api/v1/patients/me`, `PUT /api/v1/patients/me` (Bearer auth) — Legacy-compatible patient profile endpoints.
- `GET /api/v1/patients/me/dashboard` (Bearer auth) — Scoped dashboard totals, recent assessments, recent recommendations, saved providers, and activity feed.

## Providers (`/api/v1/providers`)

- `GET /api/v1/providers` — List active providers with search & filters:
  - Query params: `search`, `specialty`, `location`, `consultation_type` (`in-person`, `video`, `hybrid`), `language`, `max_budget`, `min_experience`, `sort_by` (`name`, `specialty`, `location`, `experience_years`, `consultation_fee_inr`, `availability_score`, `created_at`), `sort_order` (`asc`, `desc`), `page`, `page_size` (1–100), `envelope` (`false` returns array; `true` returns paginated envelope `{items, total, page, page_size, total_pages}`).
  - Response headers: `X-Total-Count`, `X-Page`, `X-Page-Size`, `X-Total-Pages`.
- `GET /api/v1/specialties` — Distinct active specialties from the provider catalog.
- `GET /api/v1/providers/saved` (Bearer auth) — List providers saved by the authenticated user.
- `GET /api/v1/providers/{provider_id}` — Provider details (pass `record_view=true` when authenticated to record a `"view"` interaction).
- `POST /api/v1/providers/{provider_id}/save` (201, Bearer auth) — Save provider and record a `"save"` interaction.
- `DELETE /api/v1/providers/{provider_id}/save` (204, Bearer auth) — Unsave provider and record an `"unsave"` interaction.
- `POST /api/v1/providers` (201, Admin only) — Create a provider record.
- `PUT /api/v1/providers/{provider_id}`, `PATCH /api/v1/providers/{provider_id}` (Admin only) — Update provider attributes.
- `DELETE /api/v1/providers/{provider_id}`, `POST /api/v1/providers/{provider_id}/deactivate` (Admin only) — Soft-deactivate provider (`is_active=false`).

## Interactions (`/api/v1/interactions`)

- `POST /api/v1/interactions` (201, Bearer auth) — Record an interaction (`"view"`, `"save"`, `"unsave"`, `"click"`) with optional `context` JSON. Views are never treated as negative feedback.
- `GET /api/v1/interactions` (Bearer auth) — Paginated interaction history scoped to the authenticated user (`interaction_type`, `page`, `page_size`).

## Recommendations & Assessments

- `POST /api/v1/symptoms/assess` (Bearer auth) — Deterministic emergency check + phrase/negation extraction (does not infer diagnoses or specialties).
- `POST /api/v1/recommendations` (Bearer auth) — Generate adaptive recommendations (`ContentBasedRecommender` + `CollaborativeFilteringRecommender` + `HybridRecommender`/RRF + MMR diversity + explanations) and persist to `recommendations`.
- `GET /api/v1/recommendations` (Bearer auth) — Query-parameter recommendation lookup using explicit `specialty` or user's saved `preferred_specialties`.
- `GET /api/v1/recommendations/history` (Bearer auth) — Paginated recommendation history scoped to the current user (`specialty`, `page`, `page_size`).
- `GET /api/v1/recommendations/{recommendation_id}` (Bearer auth) — Single persisted recommendation scoped to the current user.
- `POST /api/v1/feedback` (Bearer auth) — Submit `useful` feedback on a user-owned recommendation.

## Knowledge, Assistant & Analytics

- `POST /api/v1/assistant` (Bearer auth, rate limited) — Safety check before retrieval, source-grounded structured response, and user-scoped conversation persistence.
- `GET /api/v1/assistant/history?page=1&page_size=20` (Bearer auth) — Current user's conversation history.
- `GET /api/v1/assistant/history/{conversation_id}` and `DELETE /api/v1/assistant/history/{conversation_id}` (Bearer auth) — Read or delete a conversation owned by the current user.
- `POST /api/v1/assistant/feedback` (Bearer auth) — Record helpful/not-helpful feedback for a conversation owned by the current user.
- `GET /api/v1/knowledge/sources` — Active sources with verified permission metadata.
- `GET /api/v1/knowledge`, `GET /api/v1/knowledge/categories`, `GET /api/v1/knowledge/{article_id}` — Approved educational references and source details.
- `GET /api/v1/knowledge/admin/sources` and `POST /api/v1/knowledge/admin/sources` (admin Bearer auth) — View or register source/permission records.
- `POST /api/v1/knowledge/admin/ingest/{source_id}` (admin Bearer auth, multipart) — Ingest PDF, TXT, Markdown, or HTML for a registered source; a source URL must satisfy the registry allowlist.
- `POST /api/v1/knowledge/admin/reindex` (admin Bearer auth) — Rebuild the configured lexical or vector index from active, permission-verified source documents.

Assistant response fields include `answer`, `explanation`, `common_causes`, `self_care`, `warning_signs`, `follow_up_questions`, `limitations`, `professional_care`, `sources`, `retrieval_status`, `generation`, `retrieval_mode`, `live_search_status`, `intent`, `follow_up_resolved`, `conversation_id`, and `caution`. An optional `context_conversation_id` resolves short follow-ups against a previous question owned by the same user. MedlinePlus source cards include an original URL, retrieved date, cached/fresh state, and service snippet; publication/update dates are omitted when unavailable. An empty source list means the system abstained or returned deterministic emergency guidance.

The answerer is local-only. `HEALTHWISE_AI_PROVIDER` accepts only `local`; setting `HEALTHWISE_ALLOW_EXTERNAL_FREE_API=true`, `HEALTHWISE_ALLOW_PAID_APIS=true`, or a non-extractive `RAG_LLM_PROVIDER` prevents startup. `HEALTHWISE_WEB_SEARCH_ENABLED` controls the free, official MedlinePlus search provider. Local lexical retrieval remains the fallback. `RAG_VECTOR_BACKEND=chroma` opts into local embeddings and reciprocal-rank fusion, but may download the configured Sentence Transformers model. Chroma, Sentence Transformers, and PDF extraction dependencies are optional in `requirements-rag.txt`.

- `GET /api/v1/analytics` (Admin only) — Platform counts (users, active providers, assessments, recommendations, feedback).
