# Architecture

HealthWise AI uses a modular monolith: the React client communicates with versioned FastAPI routers, the service and AI modules remain independent, and SQLAlchemy isolates persistence behind repositories in a later production phase.

```mermaid
flowchart LR
  User[User] --> UI[React TypeScript UI]
  UI --> API[FastAPI /api/v1]
  API --> Auth[JWT and RBAC]
  API --> Patient[Patient service]
  API --> Safety[Deterministic safety]
  API --> NLP[Symptom processor]
  API --> Rank[Hybrid provider ranker]
  API --> DB[(SQLite or PostgreSQL)]
  Rank --> Providers[Demo provider catalog]
  Safety --> Emergency[Urgent-care guidance]
  UI --> KnowledgeAPI[Authenticated education assistant]
  KnowledgeAPI --> Urgency[Safety check before retrieval]
  Urgency --> Retrieval[Permission-filtered retrieval]
  Retrieval --> Lexical[Lexical baseline]
  Retrieval --> Chroma[Optional Chroma + Sentence Transformers]
  Lexical --> Grounding[Structured, source-grounded response]
  Chroma --> Grounding
  Grounding --> LLM[Optional OpenAI-compatible provider]
  Grounding --> History[(User-scoped assistant history)]
  Admin[Admin] --> Ingestion[Approved document ingestion]
  Ingestion --> Registry[Source and permission registry]
  Ingestion --> Retrieval
```

The healthcare assistant uses local intent-routed BM25-style retrieval, optional MedlinePlus Web Service search, and a local evidence-template answerer. The only live query target is the fixed official NLM endpoint; narrative text is reduced to a compact topic query before transmission. Search metadata/snippets are cached for 12 hours in bounded process memory, and if the service is unavailable the system uses relevant local sources or abstains. No LLM provider can be configured. External/paid inference flags fail application startup, so quota exhaustion and retries cannot cause paid inference. RAG chunk metadata remains scalar and backend-neutral for future pgvector migration. Conversations persist response sections and retrieval status; follow-up context is accepted only from a conversation owned by the authenticated user.

Condition intent routing separates an explicitly existing condition from prevention and broad wellness. A short incomplete condition statement receives a minimal clarification without retrieval. For diabetes management, the planner requests condition-specific material first and adds general wellness only as supplemental context. Relevance gates exclude mismatched disease pages (for example, pulmonary hypertension for systemic high blood pressure), unrelated pediatric content, and prevention-only material in existing-condition answers. The live retrieval test set is synthetic; live source availability and citation integrity are checked, but the project has no clinical validation.

Symptom cause and self-care questions for abdominal pain require broad MedlinePlus abdominal/stomach-pain pages; a disease-specific result that merely mentions abdominal pain is not treated as a likely cause. Cause answers retain only source-explicit cause statements, do not rank them, and state that general evidence cannot determine an individual's cause. Similar activity pages are deduplicated when returned as diabetes supplements, and near-identical answer passages are removed before composition. If broad self-care evidence is absent, the answer continues to abstain while retaining relevant warning information.

## Medical taxonomy and coverage reporting

### Multi-source evidence and safety notes

The `HealthSourceProvider` protocol, `EvidenceProviderRegistry`, and `WebSearchService` form the source-adapter seam. Live registration requires a provider to document verified reuse rights and attribution. MedlinePlus remains the only live provider. A manually reviewed ICMR headache workflow excerpt is in the local corpus for red-flag/referral intent only; medication, diagnostic, and clinician-management tables are excluded. Its October 2019 date and ICMR attribution travel with the evidence. WHO, CDC, and NHS remain disabled under the qualifications in `data/knowledge_base/source_assessment.json` and `docs/source_feasibility_report.md`.

Local and live retrieval rank topic, intent, population, source quality, and freshness separately, reject unsupported intents, retain an audit reason, and allow up to two distinct passages per source. The answer composer deduplicates across sections and keeps warning-list statements conditional so a general source description is not displayed as a confirmed user symptom. A symptom report with no question is routed to a short clarification after deterministic emergency screening. Passage support is still a lexical/metadata check, not semantic entailment.

The active independently authored evaluation has 190 synthetic cases and is versioned at 1.2.0. Dataset judgments exclude source labels from cases expected to abstain or route through emergency safety. Retrieval metrics use only explicitly judged source cases, a small subset that is not an estimate of general medical accuracy. These checks do not establish citation entailment or clinical correctness.

`data/medical_topic_taxonomy.json` is the editable taxonomy inventory. It defines broad medical domains, condition and symptom aliases, and 17 educational intents. It is a language-routing aid only: a topic appearing there does not mean the corpus has evidence or that the assistant can answer it. `backend/app/services/rag/medical_domain.py` analyzes topic, category, related entities, intent cues, existing-condition wording, management/prevention framing, possible urgent language, and vague or incomplete requests. It creates bounded topic-plus-intent query variants without sending the user's full narrative to MedlinePlus. Optional taxonomy changes are loaded at startup; an invalid file leaves the built-in inventory available.

The existing `HealthSourceProvider` protocol and `WebSearchService` remain the adapter seam. Only MedlinePlus is registered for live retrieval; one manually reviewed ICMR headache warning-sign passage is curated locally, with no live ICMR adapter. The source assessment records why CDC, WHO, NHS, and other India MoHFW/ICMR material is not currently integrated, including access, reuse, population, and content-scope qualifications. MedlinePlus returns query-selected health-topic summaries/snippets and requires attribution. The adapter uses bounded request volume and a 12-hour cache. Page-specific third-party/copyrighted content remains excluded.

Run `\.venv\Scripts\python.exe scripts\build_medical_coverage.py` to generate `data/rag_evaluation/medical_topic_inventory.json`, `medical_evaluation_cases.json`, `medical_coverage_matrix.csv`, `medical_coverage_report.json`, and `medical_evaluation_summary.json`. The synthetic dataset covers each taxonomy topic with multiple intent prompts and includes separate ambiguous/emergency routing cases. These are classification prompts without answer facts, not a human-reviewed medical QA benchmark. The summary reports deterministic routing results only. Retrieval relevance metrics need human relevance judgments; claim entailment, factual correctness, and clinical performance remain unavailable until reviewed against approved evidence.

The additional independently authored 160-case offline corpus evaluation is generated by `scripts/build_independent_medical_eval.py` and run with `scripts/evaluate_independent_medical_completion.py`. It checks deterministic routing and source membership against the approved local seed corpus. These checks do not establish semantic citation entailment or clinical correctness. Human review fields remain pending, and live MedlinePlus retrieval is evaluated separately because the service may be unavailable.
