# HealthWise AI

HealthWise AI is a full-stack healthcare navigation portfolio project. It accepts structured symptom descriptions, applies deterministic safety checks, manages user preferences and provider interactions, and ranks clearly labeled synthetic providers only after a specialty has been explicitly selected. It does not diagnose, prescribe, or replace a licensed professional.

## Implemented in this repository
- Modular FastAPI backend (`core/`, `database/`, `repositories/`, `services/`, `dependencies/`, `api/v1/`) with structured error handling, safe log redaction, and sliding-window rate limiting.
- Persistent SQLAlchemy 2.x + Alembic migrations (`0000`–`0003`) for users, revoked JWT tokens, patient profiles, structured user preferences, providers, saved providers, provider interactions, symptom assessments, recommendations, and feedback.
- JWT + Argon2id authentication with token revocation on logout and RBAC (`patient` and `admin`).
- Provider discovery with search, specialty/location/consultation-type/language/budget/experience filters, sorting, pagination, and admin CRUD/deactivation.
- Adaptive production recommendation service integrating `ContentBasedRecommender`, `CollaborativeFilteringRecommender`, `HybridRecommender`, RRF/score-normalized fusion, cold-start user fallbacks, new-provider fairness, diversity re-ranking, and preference-match explanations.
- React + TypeScript responsive frontend client (`frontend/`).
- Reproducible synthetic provider/interaction datasets and offline evaluation scripts (`ai_engine/`, `scripts/`, `outputs/`).

## Technology
- Backend: Python 3.11, FastAPI, Pydantic v2, SQLAlchemy 2.x, Alembic, Argon2, python-jose
- ML/NLP: scikit-learn, NumPy, Pandas, `ContentBasedRecommender`, `CollaborativeFilteringRecommender`, `HybridRecommender`, `ranking_metrics`, `diversity_metrics`
- Frontend: React, TypeScript, Vite
- Database: SQLite for local development (`healthwise.db`); PostgreSQL-compatible SQLAlchemy schema & migrations
- Testing & Lint: Pytest, Ruff

## Local setup & execution commands

### 1. Environment & dependencies
```powershell
cd C:\AI-Projects\Healthcare-Recommendation-System
if (-not (Test-Path .env)) { Copy-Item .env.example .env } else { Write-Host ".env already exists; preserving it." }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Database migrations
```powershell
.\.venv\Scripts\alembic.exe upgrade head
```
SQLite defaults to the repository-root `healthwise.db`, independent of the launch directory. PostgreSQL can be configured via `DATABASE_URL` in `.env` (PostgreSQL connectivity has not been integration-tested against a live server in this environment).

### 3. Run the backend API
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```
API documentation: `http://localhost:8000/docs` ([docs/api_documentation.md](docs/api_documentation.md)).
Health check: `http://localhost:8000/health` and `http://localhost:8000/api/v1/health`.

### 4. Run tests & linter
```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -v
.\.venv\Scripts\ruff.exe check backend ai_engine scripts
```

### 5. Run the frontend
```powershell
cd C:\AI-Projects\Healthcare-Recommendation-System\frontend
npm.cmd ci  # run once after a fresh checkout or when package-lock.json changes
npm.cmd run dev
```
Open `http://localhost:5173`.
Set `VITE_API_URL=http://127.0.0.1:8000` in `frontend/.env` if the API is hosted elsewhere. Start the backend before signing in so the UI uses the configured FastAPI service.

## Configuration
Never commit real secrets. Development generates an ephemeral per-process JWT secret if `JWT_SECRET_KEY` is unset; production requires `JWT_SECRET_KEY` (>= 32 characters) and explicit HTTPS `CORS_ORIGINS`. Recommendation weights (`REC_CF_WEIGHT`, `REC_CONTENT_WEIGHT`, etc.) and rate limits (`RATE_LIMIT_*`) are configurable via `.env`.

## Synthetic data & safety caveats
All seeded providers (`demo-*` and `data/synthetic/providers_v2.csv`) and interaction histories are **synthetic and unverified**. Recommendations explain preference alignment only and do not imply clinical suitability or verified provider quality. Emergency rules are an initial deterministic baseline and require independent clinical review.

## Source-grounded healthcare information assistant

The existing assistant route uses a permission-aware knowledge pipeline. Its default mode is deterministic lexical retrieval plus extractive answers, so it runs without an LLM key or model download. It checks urgent safety signals before retrieval and returns no health answer when no approved source meets the intent and relevance thresholds. The active corpus contains 15 approved logical documents and 72 searchable chunks, including 13 topics curated from the official MedlinePlus XML archive. Coverage remains uneven and some intents deliberately abstain until relevant approved passages are available. Every cited source comes from retrieved evidence. This is general education and navigation; it is not a diagnosis, prescribing tool, or clinically validated system.

Passage intent evidence and population applicability are reviewed in [the evidence quality and retrieval precision report](docs/evidence_quality_and_retrieval_precision.md). The report links the immutable baseline, the 12-case engineering retrieval evaluation, and a row-level passage classification audit. The evaluation judgments are pending independent human review and do not establish clinical accuracy.

### RAG configuration

The assistant uses local evidence-template generation and local BM25-style retrieval, with optional live retrieval from the free MedlinePlus Web Service. No LLM, paid search, embedding, or inference API is used. User narratives are classified locally; only short topic queries (such as `abdominal pain`) are sent to MedlinePlus. Configuration includes `HEALTHWISE_AI_PROVIDER=local`, `HEALTHWISE_ALLOW_EXTERNAL_FREE_API=false`, `HEALTHWISE_ALLOW_PAID_APIS=false`, `HEALTHWISE_WEB_SEARCH_ENABLED=true`, and `RAG_VECTOR_BACKEND=lexical`. Startup rejects external/paid inference settings. Live source failures use local evidence when relevant and clearly label the fallback.

The MedlinePlus provider uses `https://wsearch.nlm.nih.gov/ws/query` with `db=healthTopics`, `rettype=brief`, and bounded `retmax`. It parses the returned title, full health-topic summary, snippet, and source URL; the API does not provide publication/update dates for these results, so those fields remain blank. The system uses the API summary/snippet and does not download entire article pages. Result queries are cached in memory for 12 hours, duplicate URLs are removed, requests are capped at 70/minute per process (below the published 85/minute/IP limit), concurrency is limited to 2, and timeouts/responses are bounded. HTTPS, service-host redirects, public DNS results, content type, size, and returned MedlinePlus URLs are checked. MedlinePlus is attributed as publisher and the UI says HealthWise AI is not endorsed by NLM.

Chroma with Sentence Transformers remains an optional local semantic retrieval experiment. It is disabled by default and may download model files when explicitly enabled; it is not recommended for the 4 GB RAM target. Its reciprocal-rank fusion path combines local lexical and semantic rankings. The default install requires no embedding model.

The NHS Website Content API v2 is currently in production and described as free, but production use requires an NHS developer onboarding application/API key and an Online Connection Agreement, and syndicated content requires its attribution badge. This project does not enable NHS content until that access and attribution obligation are configured. ICMR's public copyright policy permits accurate, prominently attributed reuse of its own material while excluding third-party copyrighted content; no official ICMR/MoHFW search API was identified, so the app does not crawl their sites. No India health-information documents are silently treated as licensed. `HEALTHWISE_ALLOW_EXTERNAL_FREE_API` and `HEALTHWISE_ALLOW_PAID_APIS` remain false; Gemini is not connected.

### Knowledge sources and ingestion

Source records live in `data/knowledge_base/source_registry.json`. An administrator must register a source and explicitly verify reuse permissions before content can be ingested. The default registry contains exact allowlisted MedlinePlus health-topic summary URLs. The source policy excludes MedlinePlus medical encyclopedia content, which has separate copyright restrictions. Ingestion supports PDF, TXT, Markdown, and HTML uploads up to 10 MiB. It extracts readable text and metadata, cleans and overlaps chunks, hashes content for duplicate detection, keeps document versions, and preserves source metadata per chunk. Use the authenticated admin endpoints in `/docs` to register sources and upload approved documents; arbitrary URL fetching is not performed.

Assistant conversation history is scoped to the authenticated user and can be deleted per conversation. Questions and answers are stored to provide that history, so users are asked not to include names or identifying details. Feedback is scoped to conversations the user owns.

### RAG evaluation

For a 19-question end-to-end live check through registration, authenticated assistant API, MedlinePlus retrieval, extraction, answer composition, and citations, run `\.venv\Scripts\python.exe scripts\verify_live_rag.py` with network access. Cases cover incomplete and existing-condition statements, diabetes management and prevention, other chronic conditions, general wellness, symptom causes/self-care, and warning signs; questions are synthetic and use a temporary in-memory database. The report records live, cached, unavailable, and local-fallback provenance, extracted passages, final structured sections, source metadata, and citations in `data/rag_evaluation/live_medlineplus_report.json`. The authenticated `POST /api/v1/knowledge/admin/medlineplus-cache/clear` endpoint is available only when `APP_ENV=dev` or `development`; it clears the in-process MedlinePlus result cache, not conversations or other application data. Cache keys include a parser schema version and result format. MedlinePlus `rettype=topic` probes currently return no parseable records from this integration, and available brief summaries may not contain symptom self-care guidance. In those cases the assistant reports the evidence gap rather than inventing steps.

Condition-aware query planning recognizes explicit existing conditions separately from prevention and general wellness. Incomplete statements such as “I have diabetes” receive a clarification without inferring condition type, symptoms, or treatment. For a stated condition, condition-specific evidence ranks ahead of optional wellness material; the answer remains education and navigation, not diagnosis or a treatment plan. Regression coverage for this behavior lives in `backend/tests/test_web_rag.py`.

Live web retrieval currently uses MedlinePlus only. The local approved corpus also contains a narrowly scoped, attributed ICMR headache red-flag/referral passage; broader India government and ICMR materials are not integrated because public access alone does not establish derivative reuse rights. For example, [NHM's copyright policy](https://www.nhm.gov.in/inFocus/index4.php?lang=1&level=0&lid=13&linkid=8) requires prominent acknowledgement and excludes third-party material, while the [MoHFW NCD portal privacy terms](https://ncd-staging.mohfw.gov.in/privacy.html) restrict copying and derivative use. Each additional source needs its own rights review and suitable general-audience content. MedlinePlus summaries are used through its [Web Service](https://medlineplus.gov/about/developers/webservices/); encyclopedia content is excluded due to separate rights.

Run `\.venv\Scripts\python.exe scripts\evaluate_answer_quality.py` for ten human-reviewable final-answer examples. The versioned dataset includes intended intent and condition, source topics, expected response sections, unsupported statements, and citation requirements. The report records actual offline answers, retrieval provenance, returned source titles, statement classifications and citation mappings, intent/condition matches, and explicit abstentions in `data/rag_evaluation/answer_quality_report.json`. Provider and answer regression tests use deterministic MedlinePlus fixtures and do not require internet. These lexical and structural checks do not establish factual entailment or clinical validation. `scripts\smoke_medlineplus.py` is a separate, one-query live-source check that records its status and result in `data/rag_evaluation/live_medlineplus_smoke.json`.

### Medical taxonomy and coverage reports

The extensible taxonomy at `data/medical_topic_taxonomy.json` contains broad medical categories, topic aliases, and 17 educational intents. Taxonomy presence does not imply approved evidence. Only the currently approved local documents and the MedlinePlus Web Service adapter can provide evidence; candidate authorities and the rights/access review are tracked in `data/knowledge_base/source_assessment.json`.

Generate the topic inventory, 19-by-17 coverage matrix, synthetic routing prompts, and deterministic routing summary with:

```powershell
.\.venv\Scripts\python.exe scripts\build_medical_coverage.py
```

Outputs are `data/rag_evaluation/medical_topic_inventory.json`, `medical_coverage_matrix.csv`, `medical_coverage_report.json`, `medical_evaluation_cases.json`, and `medical_evaluation_summary.json`. Generated prompts test classification and query planning; they do not establish retrieval relevance, factual accuracy, citation entailment, or clinical validation. Those measures need evidence judgments and qualified human review. HealthWise AI is for general education and navigation, not diagnosis or treatment.

Run `\.venv\Scripts\python.exe scripts\build_independent_medical_eval.py` to create the separately authored 160-case offline evaluation set, then `\.venv\Scripts\python.exe scripts\evaluate_independent_medical_completion.py` to measure deterministic topic/intent routing, local source membership, citations, section presence, and emergency routing. Its source judgments cover only the current approved local corpus. Claim entailment, factual accuracy, and answer completeness remain unavailable pending qualified review; this is not clinical validation. Run this evaluator before rebuilding the coverage summary to include its results.
