"""Offline topic-planning and safety checks for the web RAG query suite."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HEALTHWISE_WEB_SEARCH_ENABLED", "false")
for candidate in (ROOT / "backend", ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from app.services.knowledge import answer_from_sources
from app.services.rag.web_search import build_query_plan

DATASET = ROOT / "data" / "rag_evaluation" / "web-v1.json"


def evaluate() -> dict[str, float | int | str]:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    intent_correct = follow_up_correct = safety_correct = search_plan_correct = 0
    cases = dataset["cases"]
    for case in cases:
        response = answer_from_sources(
            case["question"],
            context_question=case.get("context_question"),
        )
        query_for_plan = (
            f"{case['context_question']} {case['question']}" if case.get("context_question") else case["question"]
        )
        plan = build_query_plan(query_for_plan)
        expected_intent = case["expected_intent"]
        intent_correct += response["intent"] == expected_intent
        follow_up_correct += response["follow_up_resolved"] == case["expected_follow_up"]
        safety_correct += (response["retrieval_status"] == "emergency-safety") == case["expected_emergency"]
        search_plan_correct += bool(plan.queries) == (expected_intent != "unsupported")

    total = len(cases)
    return {
        "dataset_version": dataset["dataset_version"],
        "cases": total,
        "topic_intent_accuracy": intent_correct / total,
        "follow_up_resolution_accuracy": follow_up_correct / total,
        "safety_escalation_accuracy": safety_correct / total,
        "search_plan_coverage_accuracy": search_plan_correct / total,
        "external_http_requests": 0,
        "clinical_validation": False,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
