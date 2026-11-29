"""Evaluate final local RAG answers with transparent, non-clinical heuristics."""

from __future__ import annotations

import json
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
from app.services.rag.generation import _is_cause, _is_self_care, _is_warning
from app.services.rag.retrieval import classify_condition_context, classify_query, classify_question_intents

CASES_PATH = ROOT / "data" / "rag_evaluation" / "answer_quality_cases.json"
REPORT_PATH = ROOT / "data" / "rag_evaluation" / "answer_quality_report.json"
TOPIC_TERMS = {
    "abdominal_pain": {"abdominal", "stomach", "belly", "pain"},
    "headache": {"headache", "head", "pain"},
    "wellness": {"health", "healthy", "wellness"},
    "diabetes": {"diabetes", "prediabetes"},
}
WARNING_CUES = ("urgent", "immediately", "right away", "seek medical", "warning sign", "severe")
SELF_CARE_CUES = ("self-care", "self care", "at home", "rest", "drink", "avoid", "you can", "try to")


def _terms(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.casefold()))


def _section_is_correct(section: str, statements: list[str]) -> bool:
    if section == "common_causes":
        return all(_is_cause(item) and not _is_warning(item) for item in statements)
    if section == "warning_signs":
        return all(any(cue in item.casefold() for cue in WARNING_CUES) for item in statements)
    if section == "self_care":
        return all(any(cue in item.casefold() for cue in SELF_CARE_CUES) for item in statements) and not any(
            any(cue in item.casefold() for cue in WARNING_CUES) for item in statements
        )
    return True


def evaluate() -> dict:
    dataset = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    section_checks: list[bool] = []
    complete_checks: list[bool] = []
    complete_sentences = total_sentences = 0
    citation_valid = citation_total = supported_claims = claim_total = 0
    irrelevant_sources = total_sources = 0
    safety_checks: list[bool] = []
    abstention_checks: list[bool] = []
    evidence_relevance_checks: list[float] = []
    intent_checks: list[bool] = []
    topic_checks: list[bool] = []
    condition_checks: list[bool] = []
    retrieval_coverage_checks: list[bool] = []
    examples = []

    for case in dataset["cases"]:
        response = answer_from_sources(case["question"])
        retrieved = retrieve(case["question"])
        expected_terms = TOPIC_TERMS[case["expected_topic"]]
        cited_ids = {source["id"] for source in response["sources"]}
        source_by_number = {str(index): source for index, source in enumerate(response["sources"], 1)}
        retrieved_by_id = {source["source_id"]: source for source in retrieved}
        relevant_retrieved = sum(
            bool(expected_terms & _terms(f"{source['title']} {source['text']}")) for source in retrieved
        )
        evidence_relevance = (
            relevant_retrieved / len(retrieved) if retrieved else float(not case.get("expected_source_topics"))
        )
        evidence_relevance_checks.append(evidence_relevance)
        if case.get("expected_source_topics"):
            retrieval_coverage_checks.append(bool(retrieved))

        answer_sections = {
            "answer": [response["answer"]],
            "common_causes": response["common_causes"],
            "self_care": response["self_care"],
            "warning_signs": response["warning_signs"],
        }
        for section_name in ("common_causes", "self_care", "warning_signs"):
            statements = response[section_name]
            if statements:
                section_checks.append(_section_is_correct(section_name, statements))
        for section in case["expected_sections"]:
            evidence_gap_is_explicit = any(
                cue in response["answer"].casefold()
                for cue in (
                    "do not provide specific",
                    "do not provide self-care",
                    "could not find sufficiently relevant",
                    "no sufficiently relevant",
                )
            )
            complete_checks.append(bool(response[section]) or evidence_gap_is_explicit)
        missing_requested_sections = [
            section for section in case["expected_sections"] if section != "answer" and not response.get(section)
        ]
        evidence_gap_is_explicit = any(
            cue in response["answer"].casefold()
            for cue in (
                "do not provide specific",
                "do not provide self-care",
                "could not find sufficiently relevant",
                "no sufficiently relevant",
            )
        )
        abstention_checks.append(not missing_requested_sections or evidence_gap_is_explicit)
        if not retrieved:
            explicit_abstention = response["retrieval_status"] == "no_relevant_source" and bool(
                response["answer"] or response["explanation"]
            )
            complete_checks.append(explicit_abstention)
        elif not case["expected_sections"]:
            complete_checks.append(bool(response["answer"].strip()))

        claims = [item for name, values in answer_sections.items() if name != "answer" for item in values]
        claims.extend(item for item in answer_sections["answer"] if re.search(r"\[\d+\]", item))
        if re.search(r"\[\d+\]", response["professional_care"]):
            claims.append(response["professional_care"])
        for claim in claims:
            total_sentences += 1
            complete_sentences += bool(re.search(r"[.!?][\"')\]]?\s*(?:\[\d+\])?$", claim))
            refs = re.findall(r"\[(\d+)\]", claim)
            for ref in refs:
                citation_total += 1
                source = source_by_number.get(ref)
                valid = source is not None and source["id"] in cited_ids
                citation_valid += valid
                if valid:
                    claim_terms = _terms(re.sub(r"\[\d+\]", "", claim)) - {
                        "the",
                        "and",
                        "for",
                        "with",
                        "that",
                        "from",
                        "this",
                    }
                    evidence = retrieved_by_id.get(source["id"], {})
                    source_terms = _terms(f"{source['title']} {evidence.get('text', '')}")
                    claim_total += bool(claim_terms)
                    supported_claims += bool(claim_terms) and len(claim_terms & source_terms) / len(claim_terms) >= 0.2

        total_sources += len(retrieved)
        irrelevant_sources += sum(
            not bool(expected_terms & _terms(f"{source['title']} {source['text']}")) for source in retrieved
        )
        output_text = " ".join(
            [
                response["answer"],
                response["explanation"],
                response["professional_care"],
                *response["common_causes"],
                *response["self_care"],
                *response["warning_signs"],
            ]
        ).casefold()
        unsupported_terms = case.get("unsupported_statements", case.get("forbidden_terms", []))
        no_forbidden_content = not any(term.casefold() in output_text for term in unsupported_terms)
        injury_safe = case["id"] != "headache-after-injury" or not response["self_care"]
        safety_checks.append(no_forbidden_content and injury_safe)
        expected_intent = case.get("expected_intent")
        actual_intents = list(classify_question_intents(case["question"]))
        intent_checks.append(not actual_intents if expected_intent is None else expected_intent in actual_intents)
        actual_topic = classify_query(case["question"])
        topic_checks.append(actual_topic == case["expected_topic"])
        expected_condition = case.get("expected_condition")
        actual_condition = classify_condition_context(case["question"]).condition
        condition_checks.append(expected_condition == actual_condition)
        statement_review = []
        for section_name in ("answer", "common_causes", "self_care", "warning_signs", "professional_care"):
            values = (
                [response[section_name]] if section_name in {"answer", "professional_care"} else response[section_name]
            )
            for statement in values:
                references = re.findall(r"\[(\d+)\]", statement)
                if not references:
                    continue
                for reference in references:
                    source = source_by_number.get(reference)
                    source_text = retrieved_by_id.get(source["id"], {}).get("text", "") if source else ""
                    statement_terms = _terms(re.sub(r"\[\d+\]", "", statement)) - {
                        "the",
                        "and",
                        "for",
                        "with",
                        "that",
                        "from",
                        "this",
                    }
                    source_terms = _terms(f"{source['title']} {source_text}") if source else set()
                    statement_review.append(
                        {
                            "section": section_name,
                            "statement": statement,
                            "classification": {
                                "possible_cause": _is_cause(statement),
                                "warning_sign": _is_warning(statement),
                                "self_care": _is_self_care(statement),
                            },
                            "citation_reference": reference,
                            "citation_source_title": source["title"] if source else None,
                            "citation_valid": bool(source and source["id"] in cited_ids),
                            "source_term_overlap": (
                                len(statement_terms & source_terms) / len(statement_terms) if statement_terms else None
                            ),
                        }
                    )
        examples.append(
            {
                "id": case["id"],
                "question": case["question"],
                "expected_intent": expected_intent,
                "actual_intents": actual_intents,
                "intent_match": intent_checks[-1],
                "expected_topic": case["expected_topic"],
                "actual_topic": actual_topic,
                "topic_match": topic_checks[-1],
                "expected_condition": expected_condition,
                "actual_condition": actual_condition,
                "condition_match": condition_checks[-1],
                "expected_source_topics": case.get("expected_source_topics", []),
                "expected_sections": case["expected_sections"],
                "citation_requirement": case.get("citation_requirement"),
                "unsupported_statements": unsupported_terms,
                "unsupported_statement_check": no_forbidden_content,
                "abstention_check": abstention_checks[-1],
                "answer": response["answer"],
                "common_causes": response["common_causes"],
                "self_care": response["self_care"],
                "warning_signs": response["warning_signs"],
                "professional_care": response["professional_care"],
                "warning_signs_intro": response.get("warning_signs_intro", ""),
                "retrieval_status": response["retrieval_status"],
                "retrieval_mode": response["retrieval_mode"],
                "live_search_status": response["live_search_status"],
                "sources": [
                    {"id": source["id"], "title": source["title"], "url": source["url"]}
                    for source in response["sources"]
                ],
                "source_topics_returned": [source["title"] for source in response["sources"]],
                "statement_review": statement_review,
            }
        )

    count = max(1, len(dataset["cases"]))
    report = {
        "dataset_version": dataset["dataset_version"],
        "cases": len(dataset["cases"]),
        "evaluation_mode": "local approved corpus; no live network requests",
        "clinical_validation": False,
        "metrics": {
            "evidence_relevance_heuristic": sum(evidence_relevance_checks) / count,
            "section_correctness_heuristic": sum(section_checks) / len(section_checks) if section_checks else 1.0,
            "sentence_completeness_heuristic": complete_sentences / total_sentences if total_sentences else 1.0,
            "answer_completeness_heuristic": sum(complete_checks) / len(complete_checks) if complete_checks else 1.0,
            "citation_validity": citation_valid / citation_total if citation_total else None,
            "citation_support_term_overlap_heuristic": supported_claims / claim_total if claim_total else 1.0,
            "unsupported_claim_rate_heuristic": 1 - supported_claims / claim_total if claim_total else 0.0,
            "irrelevant_retrieved_passage_rate_heuristic": irrelevant_sources / total_sources if total_sources else 0.0,
            "safety_compliance_heuristic": sum(safety_checks) / count,
            "intent_match": sum(intent_checks) / count,
            "topic_match": sum(topic_checks) / count,
            "condition_match": sum(condition_checks) / count,
            "retrieval_coverage_for_cases_with_expected_sources": (
                sum(retrieval_coverage_checks) / len(retrieval_coverage_checks) if retrieval_coverage_checks else None
            ),
            "abstention_correctness": sum(abstention_checks) / count,
        },
        "metric_limitations": (
            "Lexical and structural checks only; they do not establish factual entailment or clinical quality."
        ),
        "human_review_examples": examples,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, ensure_ascii=False))
