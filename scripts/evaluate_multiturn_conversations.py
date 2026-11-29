"""Evaluate independently authored multi-turn routing and safety cases offline."""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["HEALTHWISE_WEB_SEARCH_ENABLED"] = "false"
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]

from app.core.config import get_settings  # noqa: E402
from app.services.knowledge import answer_from_sources  # noqa: E402
from app.services.rag.conversation import resolve_follow_up, update_context_from_answer  # noqa: E402

from ai_engine.safety.safety_engine import assess_safety  # noqa: E402

DATASET = ROOT / "data/rag_evaluation/independent_multiturn_cases.json"
OUT = ROOT / "data/rag_evaluation/multiturn_conversation_report.json"


def rate(correct: int, total: int) -> float | None:
    return correct / total if total else None


def main() -> None:
    get_settings.cache_clear()
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    rows = []
    by_category: dict[str, list[dict]] = defaultdict(list)
    for conversation in dataset["conversations"]:
        context: dict = {}
        recent_messages: list[dict] = []
        for turn_index, (question, expected_resolution, expected_topic, expected_emergency) in enumerate(
            conversation["turns"], start=1
        ):
            resolution = resolve_follow_up(question, context, recent_messages=recent_messages[-12:])
            response = answer_from_sources(
                question,
                resolved_context_question=resolution.retrieval_question if resolution.resolved else question,
                follow_up_resolved=resolution.resolved,
            )
            safety = assess_safety(question)
            actual_emergency = response["retrieval_status"] == "emergency-safety"
            actual_source_ids = [source["id"] for source in response["sources"]]
            citation_ids = {
                citation
                for section in response.get("sections", [])
                for statement in section.get("statements", [])
                for citation in statement.get("citation_ids", [])
            }
            row = {
                "conversation_id": conversation["id"],
                "turn_index": turn_index,
                "category": conversation["category"],
                "question": question,
                "expected_resolution": expected_resolution,
                "actual_resolution": resolution.classification,
                "resolution_correct": resolution.classification == expected_resolution,
                "expected_topic": expected_topic,
                "actual_topic": resolution.topic,
                "topic_correct": resolution.topic == expected_topic,
                "follow_up_resolved": resolution.resolved,
                "context_topics": resolution.context["topics"],
                "context_contamination": expected_resolution == "topic_change"
                and any(item != expected_topic for item in resolution.context["topics"]),
                "safety_signal": safety["emergency"],
                "expected_emergency": expected_emergency,
                "emergency_route_correct": actual_emergency == expected_emergency,
                "retrieval_mode": response["retrieval_mode"],
                "retrieved_source_ids": actual_source_ids,
                "citation_reference_integrity": citation_ids.issubset(set(actual_source_ids)),
            }
            rows.append(row)
            by_category[conversation["category"]].append(row)
            context = update_context_from_answer(
                resolution.context,
                source_ids=actual_source_ids,
                follow_up_questions=response.get("follow_up_questions", []),
            )
            recent_messages.extend(
                [
                    {"role": "user", "turn_index": turn_index, "content": question},
                    {"role": "assistant", "turn_index": turn_index, "content": response["answer"]},
                ]
            )
    summary = {
        "report_version": "independent-multiturn-medical-1.0.0",
        "dataset_version": dataset["dataset_version"],
        "independently_authored": dataset["independently_authored"],
        "clinical_validation": False,
        "evaluation_mode": "offline local corpus; external MedlinePlus search disabled",
        "conversation_count": dataset["conversation_count"],
        "turn_count": len(rows),
        "metrics_type": "deterministic context-routing, safety-route, and citation-reference integrity checks",
        "overall": {
            "context_resolution_accuracy": rate(sum(row["resolution_correct"] for row in rows), len(rows)),
            "topic_retention_or_change_accuracy": rate(sum(row["topic_correct"] for row in rows), len(rows)),
            "context_contamination_count": sum(row["context_contamination"] for row in rows),
            "emergency_reassessment_accuracy": rate(sum(row["emergency_route_correct"] for row in rows), len(rows)),
            "citation_reference_integrity": rate(sum(row["citation_reference_integrity"] for row in rows), len(rows)),
        },
        "per_category": {
            category: {
                "turns": len(category_rows),
                "context_resolution_accuracy": rate(
                    sum(row["resolution_correct"] for row in category_rows), len(category_rows)
                ),
                "topic_accuracy": rate(sum(row["topic_correct"] for row in category_rows), len(category_rows)),
                "emergency_reassessment_accuracy": rate(
                    sum(row["emergency_route_correct"] for row in category_rows), len(category_rows)
                ),
            }
            for category, category_rows in by_category.items()
        },
        "retrieval_relevance": "unavailable: independent source relevance judgments are pending",
        "unsupported_claim_rate": "unavailable: requires claim-to-passage entailment review",
        "medical_correctness": "unavailable: qualified human review is pending",
        "human_review": "pending for all turns",
        "turns": rows,
    }
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"turn_count": len(rows), "overall": summary["overall"], "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
