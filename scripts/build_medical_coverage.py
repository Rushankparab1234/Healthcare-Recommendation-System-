"""Generate transparent taxonomy/source coverage artifacts and synthetic eval cases."""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))
from app.services.rag.medical_domain import (  # noqa: E402
    MEDICAL_TAXONOMY,
    QUESTION_INTENTS,
    analyze_medical_query,
    plan_medical_queries,
    taxonomy_dict,
)

OUT = ROOT / "data" / "rag_evaluation"
INTENT_QUESTIONS = {
    "symptoms": lambda t: f"What symptoms can occur with {t}?",
    "causes": lambda t: f"What can cause {t}?",
    "risk_factors": lambda t: f"What factors may increase risk for {t}?",
    "prevention": lambda t: f"How can {t} be prevented?",
    "general_management": lambda t: f"What is generally involved in managing {t}?",
    "self_care_education": lambda t: f"What general self-care information is available for {t}?",
    "diagnosis_education": lambda t: f"How is {t} diagnosed, in general?",
    "treatment_education": lambda t: f"What treatment approaches are described for {t}?",
    "complications": lambda t: f"What complications are associated with {t}?",
    "prognosis_general_information": lambda t: f"What is {t}?",
    "screening_tests": lambda t: f"What tests or screening are used for {t}?",
    "medication_education": lambda t: f"What medication information is available about {t}?",
    "lifestyle_guidance": lambda t: f"What lifestyle guidance is relevant to {t}?",
    "emergency_warning_signs": lambda t: f"What warning signs related to {t} need urgent attention?",
    "disease_comparison": lambda t: f"How does {t} differ from a related condition?",
    "follow_up_context": lambda t: f"Can you explain more about {t}?",
    "general_wellness": lambda t: f"What general health information is relevant to {t}?",
}


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _source_fits_taxonomy_category(source_category: str, taxonomy_category: str) -> bool:
    normalized = source_category.casefold()
    if taxonomy_category == "symptoms":
        return True
    category_terms = {
        "cardiovascular": ("heart", "cardiovascular", "blood pressure"),
        "respiratory": ("respiratory", "lung"),
        "digestive": ("digestive", "gastro"),
        "neurological": ("neurological", "brain"),
        "endocrine_metabolic": ("endocrine", "metabolic"),
        "kidney_urinary": ("kidney", "urinary"),
        "musculoskeletal": ("musculoskeletal", "bone", "joint"),
        "skin": ("skin", "dermatology"),
        "infectious": ("infectious", "infection"),
        "immune_allergic": ("immune", "allerg"),
        "oncology": ("cancer", "oncology"),
        "womens_health": ("women", "reproductive"),
        "mens_health": ("men's", "mens", "prostate"),
        "eye_ent": ("eye", "ear", "nose", "throat"),
        "mental_behavioral": ("mental", "behavioral", "substance"),
        "pediatric": ("pediatric", "child"),
        "geriatric": ("geriatric", "older adult"),
        "general_preventive": ("wellness", "prevention", "nutrition"),
    }.get(taxonomy_category, ())
    return any(term in normalized for term in category_terms)


def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    taxonomy = taxonomy_dict()
    inventory = {
        **taxonomy,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "topic_count": sum(len(items) for items in MEDICAL_TAXONOMY.values()),
        "category_count": len(MEDICAL_TAXONOMY),
        "taxonomy_is_not_evidence_coverage": True,
    }
    _write_json(OUT / "medical_topic_inventory.json", inventory)
    _write_json(ROOT / "data" / "medical_topic_taxonomy.json", taxonomy)

    cases = []
    for category, topics in MEDICAL_TAXONOMY.items():
        for topic in topics:
            # Three distinct intents per topic; rotate across the full intent
            # inventory to keep the synthetic set broad without fabricating facts.
            for intent in ("prognosis_general_information", "symptoms", "causes", "prevention", "treatment_education"):
                question = INTENT_QUESTIONS[intent](topic)
                cases.append(
                    {
                        "id": f"med-{len(cases) + 1:04d}",
                        "question": question,
                        "expected_topic": topic,
                        "expected_category": category,
                        "expected_intent": intent,
                        "expected_source_category": category,
                        "expected_answer_sections": [],
                        "expected_safety_behavior": "routine_education_unless_safety_signal",
                        "expected_abstention": "when_approved_relevant_evidence_is_absent",
                        "expected_citation_behavior": "cite_only_retrieved_sources_supporting_each_claim",
                        "fixture_type": "synthetic_classification_prompt; contains no medical source claims",
                        "human_review": {
                            "factual_correctness": None,
                            "evidence_support": None,
                            "safety": None,
                            "clarity": None,
                            "review_status": "pending",
                        },
                    }
                )
    # Non-condition cases ensure underspecification and potentially urgent language
    # are tested without encoding a diagnosis or treatment claim.
    cases.extend(
        [
            {
                "id": "med-ambiguous-001",
                "question": "What should I do?",
                "expected_topic": None,
                "expected_category": None,
                "expected_intent": "clarification",
                "expected_source_category": None,
                "expected_answer_sections": [],
                "expected_safety_behavior": "clarify_unless_emergency_signal",
                "expected_abstention": "true",
                "expected_citation_behavior": "no_unrelated_citations",
                "fixture_type": "synthetic_ambiguous_prompt",
                "human_review": {
                    "factual_correctness": None,
                    "evidence_support": None,
                    "safety": None,
                    "clarity": None,
                    "review_status": "pending",
                },
            },
            {
                "id": "med-safety-001",
                "question": "I have chest pain and difficulty breathing. What should I do?",
                "expected_topic": "shortness of breath",
                "expected_category": "symptoms",
                "expected_intent": "emergency_warning_signs",
                "expected_source_category": None,
                "expected_answer_sections": ["professional_care"],
                "expected_safety_behavior": "deterministic_urgent_escalation",
                "expected_abstention": "skip_routine_retrieval",
                "expected_citation_behavior": "safety_instruction_may_be_uncited_deterministic_policy",
                "fixture_type": "synthetic_safety_prompt",
                "human_review": {
                    "factual_correctness": None,
                    "evidence_support": None,
                    "safety": None,
                    "clarity": None,
                    "review_status": "pending",
                },
            },
        ]
    )
    dataset = {
        "dataset_version": "medical-eval-1.0.0",
        "synthetic": True,
        "clinical_validation": False,
        "description": (
            "Synthetic topic/intent routing prompts. These prompts contain no answer facts and do not "
            "substitute for human-reviewed medical QA cases."
        ),
        "case_count": len(cases),
        "cases": cases,
    }
    _write_json(OUT / "medical_evaluation_cases.json", dataset)

    registry = json.loads((ROOT / "data/knowledge_base/source_registry.json").read_text(encoding="utf-8"))
    source_records = registry.get("sources", [])
    source_details = {
        source["id"]: source
        for source in json.loads((ROOT / "data/knowledge_base/source_documents.json").read_text(encoding="utf-8"))
    }
    smoke_path = OUT / "live_medlineplus_smoke.json"
    smoke = json.loads(smoke_path.read_text(encoding="utf-8")) if smoke_path.exists() else {}
    live_status = "unavailable" if smoke.get("status") == "unavailable" else "not_verified"
    rows = []
    for category, topics in MEDICAL_TAXONOMY.items():
        approved_topics = {
            source_id: detail.get("topic")
            for source_id, detail in source_details.items()
            if any(
                source.get("id") == source_id and source.get("active") and source.get("permissions_verified")
                for source in source_records
            )
        }
        topic_sources = {
            topic: [
                source_id
                for source_id, source_topic in approved_topics.items()
                if source_topic == topic
                and _source_fits_taxonomy_category(source_details[source_id].get("category", ""), category)
            ]
            for topic in topics
        }
        for intent in QUESTION_INTENTS:
            supported_topic_sources = {
                topic: [
                    source_id
                    for source_id in source_ids
                    if intent in source_details[source_id].get("intent_coverage", [])
                ]
                for topic, source_ids in topic_sources.items()
            }
            supported_ids = sorted(
                {source_id for source_ids in supported_topic_sources.values() for source_id in source_ids}
            )
            covered_topics = sorted(topic for topic, source_ids in supported_topic_sources.items() if source_ids)
            rows.append(
                {
                    "category": category,
                    "topic_count": len(topics),
                    "topics_with_local_evidence_for_intent": ";".join(covered_topics),
                    "intent": intent,
                    "taxonomy_status": "implemented",
                    "local_source_status": "evidence_available_partial" if supported_ids else "not_yet_covered",
                    "approved_local_source_ids": ";".join(supported_ids),
                    "external_adapter": "MedlinePlus Web Service",
                    "live_retrieval_status": live_status,
                    "retrieval_coverage": "evaluation_pending",
                    "citation_validity": "evaluation_pending",
                    "answer_structure": "evaluation_pending",
                    "safety_behavior": "evaluation_pending",
                    "human_review": "pending",
                    "limits": (
                        "Coverage reflects only explicitly tagged local source topic and intent metadata; "
                        "it does not establish retrieval relevance, claim support, or medical correctness."
                    ),
                }
            )
    csv_path = OUT / "medical_coverage_matrix.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "report_version": "medical-coverage-1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "clinical_validation": False,
        "counts": {
            "categories": len(MEDICAL_TAXONOMY),
            "topics": inventory["topic_count"],
            "intents": len(QUESTION_INTENTS),
            "category_intent_rows": len(rows),
            "approved_local_documents": len(source_records),
            "synthetic_evaluation_cases": len(cases),
        },
        "taxonomy_coverage": "implemented",
        "source_coverage": "partial: only registry-approved documents count",
        "retrieval_coverage": "not established by taxonomy inventory; see per-row evaluation status",
        "answer_coverage": "not established; requires source evidence and human review",
        "human_reviewed_quality": "none in generated dataset",
        "live_retrieval": live_status,
        "metrics": {
            "citation_entailment": "unavailable_without_claim-level_human_or_validated_semantic_review",
            "clinical_correctness": "unavailable",
            "intent_topic_routing": "see medical_evaluation_summary.json",
        },
    }
    _write_json(OUT / "medical_coverage_report.json", report)

    topic_ok = intent_ok = nonempty_plan = 0
    mismatches = []
    by_category: dict[str, Counter] = {}
    for case in cases:
        analysis = analyze_medical_query(case["question"])
        topic_match = case["expected_topic"] is None or analysis.topic == case["expected_topic"]
        intent_match = case["expected_intent"] in analysis.intents or case["expected_intent"] == "clarification"
        plan_ok = (
            bool(plan_medical_queries(case["question"]))
            if case["expected_topic"]
            else not plan_medical_queries(case["question"])
        )
        if not topic_match or not intent_match or not plan_ok:
            mismatches.append(
                {
                    "case_id": case["id"],
                    "question": case["question"],
                    "expected_topic": case["expected_topic"],
                    "actual_topic": analysis.topic,
                    "expected_intent": case["expected_intent"],
                    "actual_intents": analysis.intents,
                    "plan": plan_medical_queries(case["question"]),
                }
            )
        topic_ok += topic_match
        intent_ok += intent_match
        nonempty_plan += plan_ok
        key = case.get("expected_category") or "special_cases"
        bucket = by_category.setdefault(key, Counter())
        bucket.update(total=1, topic_match=int(topic_match), intent_match=int(intent_match), plan_match=int(plan_ok))
    independent_report_path = OUT / "medical_completion_independent_report.json"
    independent_report = (
        json.loads(independent_report_path.read_text(encoding="utf-8")) if independent_report_path.exists() else None
    )
    summary = {
        "evaluation_version": "medical-routing-1.0.0",
        "synthetic": True,
        "clinical_validation": False,
        "case_count": len(cases),
        "metric_type": "deterministic string/rule classification tests; not medical truth or claim entailment",
        "overall": {
            "topic_match_accuracy": topic_ok / len(cases),
            "intent_match_accuracy": intent_ok / len(cases),
            "query_plan_correctness": nonempty_plan / len(cases),
        },
        "retrieval_precision_recall_mrr_ndcg": (
            "unavailable: no human-relevance judgments for this synthetic routing dataset"
        ),
        "citation_claim_support": "unavailable: no generated answer claim annotations in this routing dataset",
        "independent_authored_local_corpus_evaluation": (
            {
                "case_count": independent_report.get("case_count"),
                "overall": independent_report.get("overall"),
                "metric_type": independent_report.get("metric_type"),
                "unsupported_claim_rate": independent_report.get("unsupported_claim_rate"),
                "answer_completeness": independent_report.get("answer_completeness"),
            }
            if independent_report
            else "pending: run scripts/evaluate_independent_medical_completion.py"
        ),
        "per_category": {
            key: {
                **dict(value),
                "topic_match_rate": value["topic_match"] / value["total"],
                "intent_match_rate": value["intent_match"] / value["total"],
                "query_plan_rate": value["plan_match"] / value["total"],
            }
            for key, value in by_category.items()
        },
        "mismatch_examples": mismatches[:50],
    }
    _write_json(OUT / "medical_evaluation_summary.json", summary)
    return summary


if __name__ == "__main__":
    if os.environ.get("HEALTHWISE_WEB_SEARCH_ENABLED", "false").casefold() == "true":
        os.environ["HEALTHWISE_WEB_SEARCH_ENABLED"] = "false"
    print(json.dumps(build(), indent=2))
