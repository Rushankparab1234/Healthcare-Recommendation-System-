"""Run deterministic, local-only smoke evaluation for the curated corpus."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ["HEALTHWISE_WEB_SEARCH_ENABLED"] = "false"

from app.services.knowledge import answer_from_sources  # noqa: E402
from app.services.rag.retrieval import retrieve_chunks  # noqa: E402

CASES = [
    (
        "headache_causes",
        "What could cause a headache?",
        "possible causes",
        "Prior audit observed one narrow tension-headache explanation from a live summary.",
    ),
    (
        "headache_self_care",
        "How should I deal with my headache?",
        "general self-care",
        "Prior audit observed one broad lifestyle/relaxation sentence without concrete measures.",
    ),
    (
        "abdominal_pain_causes",
        "What could cause abdominal pain?",
        "possible causes",
        "Prior audit found no useful cause list; exact-topic snapshot only described possible organ origins.",
    ),
    (
        "abdominal_pain_self_care",
        "What can help with abdominal pain?",
        "general self-care",
        "Prior audit found no approved self-care passage.",
    ),
    ("fever_causes", "What can cause a fever?", "possible causes", "Prior persisted corpus had no fever document."),
    (
        "cough_self_care",
        "What can help with a cough?",
        "general self-care",
        "Prior local cough passage did not contain self-care guidance.",
    ),
]


def evaluate() -> dict:
    results = []
    for case_id, question, expected_section, baseline in CASES:
        audit: list[dict] = []
        chunks = retrieve_chunks(question, top_k=8, audit=audit)
        answer = answer_from_sources(question)
        relevant_audit = [
            item
            for item in audit
            if item.get("source_id", "").startswith("medlineplus")
            or item.get("source_id") in {"icmr-headache-warning-signs", "medlineplus-chest-pain"}
        ]
        results.append(
            {
                "case_id": case_id,
                "question": question,
                "expected_section": expected_section,
                "baseline_observation": baseline,
                "retrieved_passages": [
                    {
                        "source_id": chunk.source_id,
                        "title": chunk.title,
                        "url": chunk.source_url,
                        "text": chunk.text,
                        "score": chunk.score,
                        "accepted": True,
                        "relevance": chunk.metadata.get("relevance_decision", {}),
                    }
                    for chunk in chunks
                ],
                "rejected_evidence": [
                    {
                        "source_id": item.get("source_id"),
                        "title": item.get("title"),
                        "reason": item.get("reasons") or item.get("intent_gate", {}).get("reason"),
                        "intent_gate": item.get("intent_gate"),
                    }
                    for item in relevant_audit
                    if not item.get("accepted", False)
                ],
                "answer": answer.get("answer", ""),
                "answer_sections": answer.get("sections", []),
                "sources": answer.get("sources", []),
                "retrieval_status": answer.get("retrieval_status"),
                "abstention_appropriate": not chunks and answer.get("retrieval_status") == "no_relevant_source",
                "unsupported_sections": (
                    [expected_section]
                    if not chunks
                    else [
                        "additional common causes beyond the narrow tension-headache explanation"
                        if case_id == "headache_causes"
                        else "concrete non-medication self-care steps beyond broad lifestyle/relaxation wording"
                        if case_id == "headache_self_care"
                        else "additional detail beyond the retrieved source passage"
                        if case_id in {"fever_causes", "cough_self_care"}
                        else ""
                    ]
                ),
                "note": (
                    "The report records source-grounded output and abstention status; it is an "
                    "engineering smoke evaluation, not clinical validation. Unsupported sections require manual "
                    "review of the cited passage."
                ),
            }
        )
    return {
        "report_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "local_only_no_external_inference",
        "source_dataset": "data/knowledge_base/processed/medlineplus_topics_curated_2026-11-28_v14.json",
        "clinical_validation": False,
        "baseline_source": "2026-11-29 medical_knowledge_coverage_audit.md and medical_knowledge_coverage_matrix.csv",
        "cases": results,
    }


if __name__ == "__main__":
    report = evaluate()
    output = ROOT / "data" / "rag_evaluation" / "medlineplus_xml_before_after_evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(output),
                "cases": len(report["cases"]),
                "retrieved": {case["case_id"]: len(case["retrieved_passages"]) for case in report["cases"]},
                "abstained": [case["case_id"] for case in report["cases"] if case["abstention_appropriate"]],
            },
            indent=2,
        )
    )
