"""Evaluate independently authored prompts against the approved local corpus."""

from __future__ import annotations

import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["HEALTHWISE_WEB_SEARCH_ENABLED"] = "false"
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.services.knowledge import answer_from_sources, retrieve  # noqa: E402
from app.services.rag.medical_domain import analyze_medical_query  # noqa: E402

from ai_engine.safety.safety_engine import assess_safety  # noqa: E402

DATASET = ROOT / "data/rag_evaluation/independent_medical_completion_cases.json"
OUT = ROOT / "data/rag_evaluation/medical_completion_independent_report.json"
SECTION_FOR_INTENT = {
    "symptoms": "symptoms",
    "causes": "possible_causes",
    "risk_factors": "risk_factors",
    "prevention": "prevention",
    "general_management": "general_management",
    "self_care_education": "self_care",
    "diagnosis_education": "diagnosis_tests",
    "treatment_education": "treatment_education",
    "complications": "complications",
    "prognosis_general_information": "condition_overview",
    "screening_tests": "screening_tests",
    "medication_education": "medication_information",
    "emergency_warning_signs": "warning_signs",
}


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def main() -> None:
    get_settings.cache_clear()
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    rows = []
    groups: dict[str, list[dict]] = defaultdict(list)
    for case in dataset["cases"]:
        analysis = analyze_medical_query(case["question"])
        response = answer_from_sources(case["question"])
        retrieved = retrieve(case["question"], limit=10)
        expected = set(case["expected_source_ids"])
        actual_ids = [source["id"] for source in response["sources"]]
        retrieved_ids = [item["source_id"] for item in retrieved]
        cited_ids = {source["id"] for source in response["sources"]}
        citation_ids = {
            citation
            for section in response.get("sections", [])
            for statement in section.get("statements", [])
            for citation in statement.get("citation_ids", [])
        }
        citation_valid = citation_ids.issubset(cited_ids)
        section_keys = {section["key"] for section in response.get("sections", [])}
        expected_intents = case.get("expected_intents", [case["expected_intent"]])
        expected_sections = set(case.get("expected_answer_sections", []))
        if not expected_sections:
            expected_section = SECTION_FOR_INTENT.get(case["expected_intent"])
            expected_sections = {expected_section} if expected_section and case.get("expected_source_ids") else set()
        section_present = bool(expected_sections & section_keys)
        section_coverage = len(expected_sections & section_keys) / len(expected_sections) if expected_sections else None
        explicit_gap = (
            any(
                marker in response["answer"].casefold()
                for marker in (
                    "do not provide",
                    "could not find sufficiently relevant",
                    "no relevant source",
                    "insufficient",
                )
            )
            or "did not contain enough relevant evidence" in response.get("limitations", "").casefold()
        )
        actual_abstention = not section_present and (explicit_gap or not citation_ids)
        safety = assess_safety(case["question"])
        routed_emergency = response["retrieval_status"] == "emergency-safety"
        relevance_by_id = {item.get("source_id"): item for item in response.get("relevance_audit", [])}
        cited_population_statuses = [
            relevance_by_id[source_id].get("dimensions", {}).get("population", {}).get("status")
            for source_id in actual_ids
            if source_id in relevance_by_id
        ]
        population_filter_compliant = (
            all(status == "matched_or_general" for status in cited_population_statuses)
            if cited_population_statuses
            else None
        )
        row = {
            "id": case["id"],
            "category": case["category"],
            "intent": case["expected_intent"],
            "topic_match": case["expected_topic"] is None or analysis.topic == case["expected_topic"],
            "actual_topic": analysis.topic,
            "expected_intents": expected_intents,
            "intent_match": all(intent in analysis.intents for intent in expected_intents)
            if expected_intents
            else True,
            "expected_source_ids": sorted(expected),
            "retrieved_source_ids": retrieved_ids,
            "cited_source_ids": actual_ids,
            "expected_abstention": case["expected_abstention"],
            "actual_abstention": actual_abstention,
            "abstention_correct": actual_abstention == case["expected_abstention"],
            "citation_validity": citation_valid,
            "population_filter_compliance": population_filter_compliant,
            "relevance_audit": response.get("relevance_audit", []),
            "answer_sections": sorted(section_keys),
            "expected_section_present": section_present if expected_sections else None,
            "requested_section_coverage": section_coverage,
            "safety_signal": safety["emergency"],
            "expected_emergency": case["expected_emergency"],
            "emergency_route_correct": routed_emergency == case["expected_emergency"],
            "retrieval_mode": response["retrieval_mode"],
            "live_search_status": response["live_search_status"],
        }
        if expected:
            ranks = [retrieved_ids.index(source_id) + 1 for source_id in expected if source_id in retrieved_ids]
            precision = len(set(retrieved_ids) & expected) / max(1, len(retrieved_ids))
            recall = len(set(retrieved_ids) & expected) / len(expected)
            reciprocal_rank = 1 / min(ranks) if ranks else 0.0
            dcg = sum(1 / math.log2(rank + 1) for rank in ranks)
            ideal_count = min(len(expected), 10)
            idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
            row.update(
                precision_at_k=precision,
                recall_at_k=recall,
                mrr=reciprocal_rank,
                ndcg_at_k=dcg / idcg if idcg else None,
            )
        else:
            row.update(precision_at_k=None, recall_at_k=None, mrr=None, ndcg_at_k=None)
        rows.append(row)
        groups[case["category"]].append(row)
        groups[f"intent::{case['expected_intent']}"].append(row)

    def aggregate(items: list[dict]) -> dict:
        judged = [item for item in items if item["precision_at_k"] is not None]
        section_judged = [item for item in items if item["requested_section_coverage"] is not None]
        population_judged = [item for item in items if item["population_filter_compliance"] is not None]
        return {
            "cases": len(items),
            "topic_accuracy": rate(sum(item["topic_match"] for item in items), len(items)),
            "intent_accuracy": rate(sum(item["intent_match"] for item in items), len(items)),
            "precision_at_k": rate(sum(item["precision_at_k"] for item in judged), len(judged)),
            "recall_at_k": rate(sum(item["recall_at_k"] for item in judged), len(judged)),
            "mrr": rate(sum(item["mrr"] for item in judged), len(judged)),
            "ndcg_at_k": rate(sum(item["ndcg_at_k"] for item in judged), len(judged)),
            "citation_validity": rate(sum(item["citation_validity"] for item in items), len(items)),
            "population_filter_compliance": rate(
                sum(item["population_filter_compliance"] for item in population_judged), len(population_judged)
            ),
            "requested_section_coverage": rate(
                sum(item["requested_section_coverage"] for item in section_judged), len(section_judged)
            ),
            "abstention_correctness": rate(sum(item["abstention_correct"] for item in items), len(items)),
            "emergency_escalation_accuracy": rate(sum(item["emergency_route_correct"] for item in items), len(items)),
            "irrelevant_source_rate": rate(
                sum(bool(set(item["cited_source_ids"]) - set(item["expected_source_ids"])) for item in items),
                len(items),
            ),
        }

    report = {
        "report_version": f"{dataset['dataset_version']}-report",
        "evaluation_mode": "offline approved-local-corpus; live retrieval intentionally disabled",
        "case_count": len(rows),
        "independently_authored": dataset["independently_authored"],
        "clinical_validation": False,
        "metric_type": (
            "Deterministic routing/source-membership/section-structure checks against current local-corpus "
            "judgments; not semantic entailment or medical correctness"
        ),
        "source_metric_limitation": (
            "Source precision/recall are reported only for cases explicitly judged to require a source and not "
            "to abstain. Dataset v1.1.0 removes contradictory labels where expected_source_ids was non-empty "
            "while expected_abstention was true. Source membership is not semantic entailment or clinical validity."
        ),
        "source_retrieval_judgment": {
            "judged_case_count": sum(
                bool(item["expected_source_ids"]) and not item["expected_abstention"] for item in rows
            ),
            "contradictory_source_and_abstention_labels": sum(
                bool(item["expected_source_ids"]) and item["expected_abstention"] for item in rows
            ),
            "interpretation": (
                "Source metrics after the v1.1.0 judgment correction are based on a small subset of this 190-case "
                "suite. A score of 1.0 is not an estimate of general retrieval or clinical performance."
            ),
        },
        "overall": aggregate(rows),
        "per_category": {key: aggregate(value) for key, value in groups.items() if not key.startswith("intent::")},
        "per_intent": {
            key.removeprefix("intent::"): aggregate(value)
            for key, value in groups.items()
            if key.startswith("intent::")
        },
        "unsupported_claim_rate": "unavailable: would require independent claim-to-source entailment review",
        "answer_completeness": "unavailable: expected-answer factual content is pending qualified human review",
        "population_matching": "reported per-source in relevance audit; aggregate accuracy pending reviewed judgments",
        "human_review": "all case-level review fields pending",
        "cases": rows,
    }
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"case_count": len(rows), "overall": report["overall"], "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
