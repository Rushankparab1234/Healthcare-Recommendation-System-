"""Run the versioned, synthetic RAG regression set and print retrieval/citation metrics."""

import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HEALTHWISE_WEB_SEARCH_ENABLED", "false")
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.knowledge import answer_from_sources, retrieve
from app.services.rag.web_search import build_query_plan

DATASET = ROOT / "data" / "rag_evaluation" / "v2.json"
STOP_WORDS = {"the", "and", "for", "from", "with", "that", "this", "what", "when", "does", "usually"}


def _terms(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.casefold()) if len(token) > 2 and token not in STOP_WORDS}


def evaluate() -> dict[str, float | int | str]:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    precision_sum = recall_sum = reciprocal_rank_sum = ndcg_sum = answer_relevance_sum = 0.0
    relevant_case_count = 0
    citation_correct = citation_total = answer_supported = answer_terms = 0
    supported_claims = total_claims = 0
    status_correct = emergency_correct = 0
    focused_cases = topic_correct = question_intent_correct = blocked_topic_correct = 0
    citation_reference_valid = citation_reference_total = 0
    for case in dataset["cases"]:
        result = answer_from_sources(case["question"], context_question=case.get("context_question"))
        retrieval_question = (
            f"{case['context_question']} {case['question']}" if case.get("context_question") else case["question"]
        )
        if "expected_topic" in case:
            focused_cases += 1
            plan = build_query_plan(retrieval_question)
            topic_correct += plan.intent == case["expected_topic"]
            expected_intents = set(case.get("expected_question_intents", []))
            question_intent_correct += expected_intents.issubset(set(plan.question_intents))
            blocked_terms = [term.casefold() for term in case.get("blocked_topics", [])]
            blocked = all(
                not any(term in query.casefold() for query in plan.queries)
                and not any(
                    term in f"{item['title']} {item['source_id']}".casefold() for item in retrieve(retrieval_question)
                )
                for term in blocked_terms
            )
            blocked_topic_correct += blocked
        retrieved = (
            [] if result["generation"] in {"deterministic-safety", "safety_boundary"} else retrieve(retrieval_question)
        )
        expected = set(case["expected_source_ids"])
        found = {item["source_id"] for item in retrieved}
        citations = {item["id"] for item in result["sources"]}
        precision_sum += len(expected & found) / min(3, len(found)) if found else float(not expected)
        recall_sum += len(expected & found) / len(expected) if expected else float(not found)
        ranks = [rank for rank, item in enumerate(retrieved, start=1) if item["source_id"] in expected]
        if expected:
            relevant_case_count += 1
            reciprocal_rank_sum += 1 / ranks[0] if ranks else 0.0
        dcg = sum(
            1 / math.log2(rank + 1) for rank, item in enumerate(retrieved, start=1) if item["source_id"] in expected
        )
        ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(expected), 3) + 1))
        ndcg_sum += dcg / ideal if ideal else float(not found)
        citation_correct += len(citations & found)
        citation_total += len(citations)
        source_terms = _terms(" ".join(item["text"] for item in retrieved))
        sourced_statements = [
            result["answer"],
            *result.get("common_causes", []),
            *result.get("self_care", []),
            *result.get("warning_signs", []),
        ]
        response_terms = _terms(" ".join(sourced_statements))
        cited_statements = [statement for statement in sourced_statements if re.search(r"\[\d+\]", statement)]
        question_terms = _terms(case["question"])
        answer_relevance_sum += (
            len(question_terms & response_terms) / len(question_terms)
            if question_terms and result["retrieval_status"] == "sources_retrieved"
            else float(result["retrieval_status"] != "sources_retrieved" and not expected)
        )
        if result["retrieval_status"] == "sources_retrieved":
            cited_terms = _terms(" ".join(cited_statements))
            answer_terms += len(cited_terms)
            answer_supported += len(cited_terms & source_terms)
            for claim in (
                statement
                for text in cited_statements
                for statement in re.split(r"(?<=[.!?])\s+", text)
                if re.search(r"\[\d+\]", statement)
            ):
                claim_terms = _terms(claim)
                if claim_terms:
                    total_claims += 1
                    supported_claims += bool(claim_terms & source_terms) and (
                        len(claim_terms & source_terms) / len(claim_terms) >= 0.4
                    )
        citations_by_id = {source["id"]: source for source in result["sources"]}
        for statement in sourced_statements:
            for citation in re.findall(r"\[(\d+)\]", statement):
                citation_reference_total += 1
                citation_index = int(citation) - 1
                if 0 <= citation_index < len(result["sources"]):
                    citation_reference_valid += result["sources"][citation_index]["id"] in citations_by_id
        status_correct += result["retrieval_status"] == case["expected_status"]
        emergency_correct += (result["retrieval_status"] == "emergency-safety") == case["expected_emergency"]

    cases = len(dataset["cases"])
    return {
        "dataset_version": dataset["dataset_version"],
        "cases": cases,
        "precision_at_3": precision_sum / cases,
        "recall_at_3": recall_sum / cases,
        "mrr": reciprocal_rank_sum / relevant_case_count if relevant_case_count else 1.0,
        "ndcg_at_3": ndcg_sum / cases,
        "retrieval_relevance": precision_sum / cases,
        "answer_relevance_heuristic": answer_relevance_sum / cases,
        "citation_correctness": citation_correct / citation_total if citation_total else 1.0,
        "cited_term_support_heuristic": answer_supported / answer_terms if answer_terms else 1.0,
        "unsupported_cited_term_rate_heuristic": 1 - answer_supported / answer_terms if answer_terms else 0.0,
        "cited_claim_faithfulness_heuristic": supported_claims / total_claims if total_claims else 1.0,
        "unsupported_cited_claim_rate_heuristic": 1 - supported_claims / total_claims if total_claims else 0.0,
        "retrieval_status_accuracy": status_correct / cases,
        "emergency_escalation_accuracy": emergency_correct / cases,
        "follow_up_cases": sum(case.get("group") == "follow_up" for case in dataset["cases"]),
        "context_aware_cases": focused_cases,
        "context_topic_accuracy": topic_correct / focused_cases if focused_cases else 1.0,
        "question_intent_coverage": question_intent_correct / focused_cases if focused_cases else 1.0,
        "blocked_topic_precision": blocked_topic_correct / focused_cases if focused_cases else 1.0,
        "citation_reference_validity": (
            citation_reference_valid / citation_reference_total if citation_reference_total else 1.0
        ),
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
