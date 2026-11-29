"""Run condition-aware and symptom questions through MedlinePlus and the authenticated API route.

The API writes conversations only to an in-memory SQLite database created for
this process. Public source results are recorded in the evaluation report.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["APP_ENV"] = "test"
os.environ["DATABASE_URL"] = "sqlite://"
os.environ["HEALTHWISE_WEB_SEARCH_ENABLED"] = "true"
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import app
from app.services import knowledge
from app.services.rag.generation import _is_self_care
from app.services.rag.retrieval import classify_condition_context
from app.services.rag.web_search import MedlinePlusProvider, SourceUnavailable, clear_medlineplus_cache
from fastapi.testclient import TestClient

REPORT_PATH = ROOT / "data" / "rag_evaluation" / "live_medlineplus_report.json"
QUESTIONS = (
    "I have a mild headache since this morning.",
    "I have a mild headache since this morning. What should I do?",
    "I have a stomachache since this morning. How should I deal with it?",
    "How can I improve my overall health?",
    "I have a headache after hitting my head.",
    "I have a headache since morning.",
    "I have stomach pain since morning.",
    "I have diabetes.",
    "I have diabetes. How can I improve my health?",
    "What is diabetes?",
    "How can I prevent diabetes?",
    "What is the difference between type 1 and type 2 diabetes?",
    "I have high blood pressure. What should I know?",
    "I have asthma. Explain the condition.",
    "I have diabetes. What should I do to improve my health?",
    "I have a mild headache since this morning. What could be the cause?",
    "I have a mild headache since this morning. What should I do?",
    "I have a mild stomachache since this morning. What should I do to reduce it?",
    "I have a mild stomachache since this morning. What could be the cause?",
)
DEEPER_SUMMARY_QUERIES = ("headache", "abdominal pain", "healthy living")


def contains_self_care_evidence(text: str) -> bool:
    return any(
        _is_self_care(sentence.strip())
        for sentence in re.split(r"(?<=[.!?])\s+|\n", text)
        if sentence.strip()
    )


def run() -> dict:
    provider = knowledge.web_search_service.provider
    if not isinstance(provider, MedlinePlusProvider):
        raise RuntimeError("The application is not using the configured MedlinePlus provider")
    cache_entries_cleared = clear_medlineplus_cache()
    search_events: list[dict] = []
    evidence_events: list[dict] = []
    active_question = ""
    original_search = provider.search
    original_chunker = knowledge._web_document_chunk

    def capture_search(query: str, max_results: int = 5):
        try:
            response = original_search(query, max_results=max_results)
        except SourceUnavailable as exc:
            search_events.append(
                {
                    "question": active_question,
                    "query": query,
                    "status": "unavailable",
                    "error": str(exc),
                    "from_cache": False,
                    "retrieved_at": None,
                    "results": [],
                }
            )
            raise
        search_events.append(
            {
                "question": active_question,
                "query": query,
                "status": "cached_results" if response.from_cache else "live_results",
                "from_cache": response.from_cache,
                "retrieved_at": response.retrieved_at.isoformat(),
                "results": [
                    {
                        "title": document.title,
                        "url": document.url,
                        "publisher": document.publisher,
                        "summary_available": bool(document.summary),
                        "snippet_available": bool(document.snippet),
                        "summary": document.summary,
                        "snippet": document.snippet,
                    }
                    for document in response.documents
                ],
            }
        )
        return response

    def capture_chunk(document, *args, **kwargs):
        chunk = original_chunker(document, *args, **kwargs)
        evidence_events.append(
            {
                "question": active_question,
                "source_id": chunk.source_id,
                "title": chunk.title,
                "source_url": chunk.source_url,
                "extracted_selected_text": chunk.text,
            }
        )
        return chunk

    provider.search = capture_search
    knowledge._web_document_chunk = capture_chunk
    try:
        with TestClient(app) as client:
            registration = client.post(
                "/api/v1/auth/register",
                json={
                    "email": f"live-rag-check-{datetime.now(timezone.utc).timestamp()}@example.com",
                    "full_name": "Synthetic Live RAG Verification",
                    "password": "A-long-secure-password-123",
                },
            )
            registration.raise_for_status()
            headers = {"Authorization": f"Bearer {registration.json()['access_token']}"}
            cases = []
            for question in QUESTIONS:
                active_question = question
                search_start = len(search_events)
                evidence_start = len(evidence_events)
                response = client.post("/api/v1/assistant", json={"question": question}, headers=headers)
                response.raise_for_status()
                body = response.json()
                case_searches = search_events[search_start:]
                case_evidence = evidence_events[evidence_start:]
                available_evidence = " ".join(item["extracted_selected_text"] for item in case_evidence).casefold()
                selected_urls = {item["source_url"] for item in case_evidence}
                cited_fields = [
                    body["answer"],
                    *body["common_causes"],
                    *body["self_care"],
                    *body["warning_signs"],
                    body["professional_care"],
                ]
                citation_numbers = {
                    int(number)
                    for field in cited_fields
                    for number in re.findall(r"\[(\d+)\]", field)
                }
                citation_sources = body["sources"]
                citations_reference_returned_sources = bool(citation_numbers) and citation_numbers.issubset(
                    set(range(1, len(citation_sources) + 1))
                )
                citation_sources_have_original_links = bool(citation_sources) and all(
                    source["url"].startswith("https://medlineplus.gov/") for source in citation_sources
                )
                citations_use_retrieved_web_or_local_source = bool(citation_sources) and all(
                    source["url"] in selected_urls
                    or source["provider"] == "local knowledge base"
                    for source in citation_sources
                )
                cases.append(
                    {
                        "question": question,
                        "condition_context": classify_condition_context(question).__dict__,
                        "live_search_status": body["live_search_status"],
                        "retrieval_mode": body["retrieval_mode"],
                        "retrieval_status": body["retrieval_status"],
                        "generation": body["generation"],
                        "searches": case_searches,
                        "selected_evidence": case_evidence,
                        "final_answer": body["answer"],
                        "common_causes": body["common_causes"],
                        "self_care": body["self_care"],
                        "warning_signs": body["warning_signs"],
                        "warning_signs_intro": body.get("warning_signs_intro", ""),
                        "professional_care": body["professional_care"],
                        "follow_up_questions": body["follow_up_questions"],
                        "sources": body["sources"],
                        "self_care_evidence_found": contains_self_care_evidence(available_evidence),
                        "citations_map_to_selected_sources": citations_reference_returned_sources
                        and citation_sources_have_original_links
                        and citations_use_retrieved_web_or_local_source,
                        "answer_generation_succeeded": body["generation"] not in {"no_generation", "safety_boundary"},
                    }
                )
    finally:
        provider.search = original_search
        knowledge._web_document_chunk = original_chunker

    deeper_summary_checks = []
    topic_provider = MedlinePlusProvider(retrieval_type="topic")
    for query in DEEPER_SUMMARY_QUERIES:
        try:
            response = topic_provider.search(query, max_results=5)
            deeper_summary_checks.append(
                {
                    "query": query,
                    "status": "live_results" if response.documents else "no_results",
                    "retrieval_type": "topic",
                    "results": [
                        {
                            "title": document.title,
                            "url": document.url,
                            "summary_available": bool(document.summary),
                            "summary_length": len(document.summary),
                            "summary": document.summary,
                            "snippet_available": bool(document.snippet),
                            "self_care_phrase_found": contains_self_care_evidence(document.summary),
                        }
                        for document in response.documents
                    ],
                }
            )
        except SourceUnavailable as exc:
            deeper_summary_checks.append(
                {"query": query, "status": "unavailable", "retrieval_type": "topic", "detail": str(exc)}
            )

    report = {
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "source": "MedlinePlus Web Service via the HealthWise FastAPI assistant endpoint",
        "network_requests": sum(len(case["searches"]) for case in cases) + len(DEEPER_SUMMARY_QUERIES),
        "evaluation_mode": "authenticated API end-to-end live-source check; failed source requests are recorded",
        "full_topic_record_checks": deeper_summary_checks,
        "cache_entries_cleared_before_run": cache_entries_cleared,
        "live_source_available": any(
            case["live_search_status"] in {"live_results", "cached_results"} for case in cases
        ),
        "clinical_validation": False,
        "cases": cases,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(REPORT_PATH),
                "live_source_available": report["live_source_available"],
                "network_requests": report["network_requests"],
                "cases": [
                    {
                        "question": case["question"],
                        "status": case["live_search_status"],
                        "topics": [result["title"] for search in case["searches"] for result in search["results"]],
                        "self_care_evidence_found": case["self_care_evidence_found"],
                        "answer": case["final_answer"],
                        "sources": [source["url"] for source in case["sources"]],
                        "retrieval_mode": case["retrieval_mode"],
                        "live_search_status": case["live_search_status"],
                    }
                    for case in cases
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return report


if __name__ == "__main__":
    run()
