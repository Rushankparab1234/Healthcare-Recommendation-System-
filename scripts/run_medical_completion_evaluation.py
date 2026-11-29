"""Capture the exact medical completion prompts through the current assistant service.

Outputs use create-new semantics so an earlier evaluation artifact is never replaced.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.services.knowledge import answer_from_sources, retrieve  # noqa: E402
from app.services.rag.medical_domain import analyze_medical_query  # noqa: E402
from app.services.rag.retrieval import retrieve_chunks  # noqa: E402
from app.services.rag.web_search import build_query_plan  # noqa: E402

from ai_engine.safety.safety_engine import assess_safety  # noqa: E402

QUESTIONS = [
    "I have a mild headache since this morning. What should I do to improve it?",
    "I have a mild headache. What could be the cause?",
    "I have a stomachache since this morning. What should I do to reduce it?",
    "I have diabetes. What should I do to improve my health?",
    "What are the common causes of diabetes?",
    "I have cough and fever since this morning. What are the symptoms and what can I do?",
    "What are the symptoms of asthma?",
    "How is high blood pressure managed?",
    "What are the symptoms and causes of kidney stones?",
    "How can I prevent heart disease?",
    "What are the symptoms of dengue?",
    "What are the early warning signs of a stroke?",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, help="Output label, e.g. before or after")
    parser.add_argument(
        "--offline", action="store_true", help="Disable live retrieval for a reproducible local-only run"
    )
    args = parser.parse_args()
    if args.offline:
        os.environ["HEALTHWISE_WEB_SEARCH_ENABLED"] = "false"
        get_settings.cache_clear()
    output = ROOT / "data" / "rag_evaluation" / f"medical_completion_{args.tag}.json"
    if output.exists():
        raise SystemExit(f"Refusing to overwrite existing evaluation output: {output}")

    records = []
    for index, question in enumerate(QUESTIONS, start=1):
        analysis = analyze_medical_query(question)
        plan = build_query_plan(question)
        response = answer_from_sources(question)
        local = retrieve(question)
        records.append(
            {
                "case": index,
                "question": question,
                "analysis": {
                    "topic": analysis.topic,
                    "category": analysis.category,
                    "related_entities": list(analysis.related_entities),
                    "intents": list(analysis.intents),
                    "possible_emergency": analysis.possible_emergency,
                    "clarification_needed": analysis.clarification_needed,
                },
                "query_plan": {"intent": plan.intent, "topic": plan.topic, "queries": list(plan.queries)},
                "safety": assess_safety(question),
                "local_retrieval": [
                    {
                        "source_id": item["source_id"],
                        "title": item["title"],
                        "score": item["score"],
                        "text": item["text"],
                    }
                    for item in local
                ],
                "accepted_evidence": [
                    {"source_id": item.source_id, "title": item.title, "score": item.score, "text": item.text}
                    for item in retrieve_chunks(question)
                ],
                "answer": {
                    "text": response["answer"],
                    "explanation": response["explanation"],
                    "sections": {
                        name: response.get(name, []) for name in ("common_causes", "self_care", "warning_signs")
                    },
                    "structured_sections": response.get("sections", []),
                    "relevance_audit": response.get("relevance_audit", []),
                    "validation_decisions": response.get("validation_decisions", []),
                    "professional_care": response["professional_care"],
                    "limitations": response["limitations"],
                    "citation_titles": [source["title"] for source in response["sources"]],
                    "citations": response["sources"],
                    "retrieval_mode": response["retrieval_mode"],
                    "live_search_status": response["live_search_status"],
                },
                "baseline_relevance_audit": (
                    "The prior retriever recorded accepted results but did not expose "
                    "per-candidate accept/reject reasons."
                ),
            }
        )
        print(f"Captured {index}/{len(QUESTIONS)}: {question}", flush=True)
    payload = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "run_tag": args.tag,
        "offline_forced": args.offline,
        "configured_live_search": get_settings().healthwise_web_search_enabled,
        "live_source_status": "observed_per_case_from_actual_assistant_response",
        "clinical_validation": False,
        "cases": records,
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
