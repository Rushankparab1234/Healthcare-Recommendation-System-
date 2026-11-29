"""Snapshot evidence metadata and deterministic retrieval for the review milestone."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ["HEALTHWISE_WEB_SEARCH_ENABLED"] = "false"

from app.services.rag.ingestion import approved_documents  # noqa: E402
from app.services.rag.retrieval import classify_question_intents, retrieve_chunks  # noqa: E402

CASES = [
    ("headache_causes", "What are common causes of a headache?", "Headache", "common_causes"),
    ("headache_self_care", "How should I deal with a headache?", "Headache", "self_care"),
    ("cough_causes", "What can cause a cough?", "Cough", "common_causes"),
    ("cough_self_care", "What can help with a cough?", "Cough", "self_care"),
    ("fever_causes", "What can cause a fever?", "Fever", "common_causes"),
    (
        "fever_treatment_self_care",
        "What general treatment and self-care information is available for fever?",
        "Fever",
        "self_care",
    ),
    ("fatigue_causes", "What are common causes of fatigue?", "Fatigue", "common_causes"),
    ("fatigue_self_care", "What general steps may help manage fatigue?", "Fatigue", "self_care"),
    ("migraine_population", "What does the source say about migraine in women or pregnancy?", "Migraine", "symptoms"),
    ("abdominal_pain_causes", "What could cause abdominal pain?", "Abdominal Pain", "common_causes"),
    (
        "abdominal_pain_warning_signs",
        "What warning signs with abdominal pain need medical care?",
        "Abdominal Pain",
        "warning_signs",
    ),
    ("common_cold_self_care", "What general self-care can help with a common cold?", "Common Cold", "self_care"),
]


def _passage_records(document: dict) -> list[dict]:
    passages = document.get("passages")
    if passages:
        return passages
    chunks = document.get("chunks") or [document.get("content", "")]
    intents = document.get("supported_intents", document.get("intent_coverage", []))
    return [
        {
            "text": text,
            "supported_intents": intents,
            "population_scope": document.get("population_applicability", "Not specified"),
        }
        for text in chunks
    ]


def build_snapshot(*, test_results: dict | None = None) -> dict:
    documents = approved_documents()
    passages = [(doc, passage) for doc in documents for passage in _passage_records(doc)]
    intent_counts: Counter[str] = Counter()
    population_counts: Counter[str] = Counter()
    multi_intent = []
    ambiguous = []
    passage_rows = []
    for document, passage in passages:
        labels = sorted(set(passage.get("supported_intents", [])))
        population = passage.get("population_scope", "Not specified")
        for label in labels:
            intent_counts[label] += 1
        population_counts[population] += 1
        entry = {
            "source_id": document.get("id"),
            "version": document.get("version", 1),
            "title": document.get("title"),
            "url": document.get("source_url"),
            "passage_id": passage.get("id"),
            "text": passage.get("text", ""),
            "intents": labels,
            "population": population,
        }
        passage_rows.append(entry)
        if len(labels) > 1:
            multi_intent.append(entry)
        text = entry["text"].casefold()
        risks = []
        if len(labels) > 1:
            risks.append("multiple intent labels require sentence-level review")
        if population != "Not specified in this passage" and any(
            term in text for term in ("children", "child", "women", "pregnan", "adults")
        ):
            risks.append("mentions a population but metadata does not distinguish applicability, mentions, or caveat")
        if "pregnancy/postpartum or sex-specific wording present" in population:
            risks.append("legacy population scope conflates pregnancy and sex-specific wording")
        if risks:
            ambiguous.append({**entry, "review_reasons": risks})

    retrieval_results = []
    for case_id, query, topic, intent in CASES:
        audit: list[dict] = []
        found = retrieve_chunks(query, top_k=5, audit=audit)
        accepted = [
            {
                "source_id": result.source_id,
                "title": result.title,
                "url": result.source_url,
                "passage_id": result.chunk_id,
                "text": result.text,
                "score": result.score,
            }
            for result in found
        ]
        rejected = [
            {
                "source_id": item.get("source_id"),
                "title": item.get("title"),
                "reason": item.get("reasons") or item.get("intent_gate", {}).get("reason"),
            }
            for item in audit
            if not item.get("accepted", False)
        ]
        retrieval_results.append(
            {
                "case_id": case_id,
                "query": query,
                "expected_topic": topic,
                "expected_intent": intent,
                "accepted": accepted,
                "rejected_count": len(rejected),
                "rejected_sample": rejected[:10],
            }
        )

    return {
        "report_version": 1,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "mode": "baseline_before_evidence_quality_changes",
        "corpus": {
            "logical_document_count": len(documents),
            "passage_count": len(passages),
            "intent_label_distribution": dict(sorted(intent_counts.items())),
            "population_metadata_distribution": dict(sorted(population_counts.items())),
            "multiple_intent_passage_count": len(multi_intent),
            "ambiguous_or_review_candidate_count": len(ambiguous),
            "multiple_intent_passages": multi_intent,
            "ambiguous_or_review_candidates": ambiguous,
            "passages": passage_rows,
        },
        "retrieval_regressions": retrieval_results,
        "metrics": {
            "intent_classification_precision_recall_f1": (
                "unavailable: no independent passage-level gold labels at baseline"
            ),
            "population_classification_accuracy": (
                "unavailable: no independent population-annotation gold set at baseline"
            ),
            "topic_retrieval_precision": "unavailable: no reviewed expected document judgments at baseline",
            "intent_retrieval_precision_recall": "unavailable: no reviewed expected passage judgments at baseline",
            "mrr_ndcg_at_5": "unavailable: no ranked gold evidence judgments at baseline",
            "citation_reference_validity": (
                "measured separately by citation ID/reference checks; not clinical correctness"
            ),
            "clinical_correctness": "not evaluated",
        },
        "baseline_test_results": test_results
        or {
            "backend": "200 passed, 1 Starlette/httpx deprecation warning (last completed suite before this milestone)",
            "frontend": "22 passed across 7 files (last completed suite before this milestone)",
            "frontend_build": "passed with dependency bundling warnings",
            "frontend_lint": "0 errors, 3 warnings",
        },
    }


def evaluate_after() -> dict:
    gold_path = ROOT / "data/rag_evaluation/evidence_quality_gold_cases.json"
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    case_results = []
    precisions, recalls, reciprocal_ranks, ndcgs = [], [], [], []
    before_precisions, before_recalls, before_ranks, before_ndcgs = [], [], [], []
    comparable_after_precisions, comparable_after_recalls, comparable_after_ranks, comparable_after_ndcgs = (
        [],
        [],
        [],
        [],
    )
    correct_abstentions = incorrect_abstentions = 0
    citation_refs_valid = citation_refs_total = 0
    for case in gold["cases"]:
        retrieval_audit: list[dict] = []
        results = retrieve_chunks(case["query"], top_k=5, audit=retrieval_audit)
        retrieved = [str(item.metadata.get("passage_id") or item.chunk_id) for item in results]
        expected = set(case["relevant_passage_ids"])
        hits = [value for value in retrieved if value in expected]
        precision = len(hits) / len(retrieved) if retrieved else (1.0 if not expected else 0.0)
        recall = len(set(hits)) / len(expected) if expected else (1.0 if not retrieved else 0.0)
        precisions.append(precision)
        recalls.append(recall)
        if expected:
            first_relevant = next((i for i, value in enumerate(retrieved, 1) if value in expected), None)
            reciprocal_ranks.append(1 / first_relevant if first_relevant else 0.0)
        dcg = sum((1 / __import__("math").log2(i + 2)) for i, value in enumerate(retrieved) if value in expected)
        ideal = sum((1 / __import__("math").log2(i + 2)) for i in range(min(len(expected), 5)))
        ndcgs.append(dcg / ideal if ideal else (1.0 if not retrieved else 0.0))
        case_results.append(
            {
                **case,
                "retrieved_passage_ids": retrieved,
                "retrieved": [
                    {
                        "passage_id": item.metadata.get("passage_id") or item.chunk_id,
                        "source_id": item.source_id,
                        "title": item.title,
                        "url": item.source_url,
                        "text": item.text,
                        "supported_intents": item.metadata.get("supported_intents"),
                        "relevance_decision": item.metadata.get("relevance_decision"),
                    }
                    for item in results
                ],
                "planned_intents": list(classify_question_intents(case["query"])),
                "rejected_evidence": [
                    {
                        "source_id": row.get("source_id"),
                        "title": row.get("title"),
                        "passage_id": row.get("passage_id"),
                        "reason": row.get("reasons") or row.get("intent_gate", {}).get("reason"),
                    }
                    for row in retrieval_audit
                    if not row.get("accepted", False)
                    and (
                        row.get("title", "").casefold() == case["topic"].casefold()
                        or row.get("source_id", "").startswith("medlineplus")
                    )
                ],
                "precision_at_5": round(precision, 4),
                "recall_at_5": round(recall, 4),
                "abstained": not retrieved,
                "abstention_correct": (not retrieved) == bool(case["abstain"]),
            }
        )
        # Compare only query strings that were captured verbatim before the
        # metadata change. Passage text is matched to the gold IDs, so legacy
        # chunk IDs and the new stable passage IDs remain comparable.
        baseline_path = ROOT / "data/rag_evaluation/evidence_quality_baseline.json"
        if baseline_path.exists():
            baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
            before_case = next(
                (row for row in baseline["retrieval_regressions"] if row["query"] == case["query"]), None
            )
            if before_case:
                passage_text_by_id = {
                    p.get("id"): " ".join(p.get("text", "").casefold().split())
                    for doc in approved_documents()
                    for p in doc.get("passages", [])
                }
                expected_texts = {passage_text_by_id[value] for value in expected if value in passage_text_by_id}
                before_texts = [
                    " ".join(row.get("text", "").casefold().split()) for row in before_case.get("accepted", [])
                ]
                before_hits = [value for value in before_texts if value in expected_texts]
                before_precisions.append(
                    len(before_hits) / len(before_texts) if before_texts else (1.0 if not expected else 0.0)
                )
                before_recalls.append(
                    len(set(before_hits)) / len(expected_texts)
                    if expected_texts
                    else (1.0 if not before_texts else 0.0)
                )
                if expected_texts:
                    rank = next((i for i, value in enumerate(before_texts, 1) if value in expected_texts), None)
                    before_ranks.append(1 / rank if rank else 0.0)
                ideal_before = sum(1 / __import__("math").log2(i + 2) for i in range(min(len(expected_texts), 5)))
                dcg_before = sum(
                    1 / __import__("math").log2(i + 2)
                    for i, value in enumerate(before_texts[:5])
                    if value in expected_texts
                )
                before_ndcgs.append(dcg_before / ideal_before if ideal_before else (1.0 if not before_texts else 0.0))
                comparable_after_precisions.append(precision)
                comparable_after_recalls.append(recall)
                if expected:
                    comparable_after_ranks.append(reciprocal_ranks[-1])
                comparable_after_ndcgs.append(ndcgs[-1])
        abstained = not retrieved
        if abstained == bool(case["abstain"]):
            correct_abstentions += 1
        elif abstained:
            incorrect_abstentions += 1
        for item in results:
            citation_refs_total += 1
            citation_refs_valid += bool(
                item.source_url and item.source_id and (item.metadata.get("passage_id") or item.chunk_id)
            )

    def avg(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 4) if values else None

    report = {
        "report_version": 1,
        "mode": "after_evidence_quality_changes",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": gold_path.relative_to(ROOT).as_posix(),
        "dataset_version": gold["dataset_version"],
        "judgment_status": gold["judgment_status"],
        "clinical_validation": False,
        "case_count": len(case_results),
        "retrieval_metrics": {
            "mean_precision_at_5": avg(precisions),
            "mean_recall_at_5": avg(recalls),
            "mrr_at_5": avg(reciprocal_ranks),
            "mean_ndcg_at_5": avg(ndcgs),
            "correct_abstention_count": correct_abstentions,
            "incorrect_abstention_count": incorrect_abstentions,
            "citation_reference_validity": round(citation_refs_valid / citation_refs_total, 4)
            if citation_refs_total
            else 1.0,
            "citation_reference_count": citation_refs_total,
            "answer_faithfulness_and_clinical_correctness": (
                "not automatically scored; requires independent expert review"
            ),
        },
        "before_after_comparison": {
            "comparison_method": (
                "Exact-query subset from immutable pre-change snapshot; legacy passages matched "
                "by normalized source text to current stable passage IDs."
            ),
            "comparable_case_count": len(before_precisions),
            "before": {
                "mean_precision_at_5": avg(before_precisions),
                "mean_recall_at_5": avg(before_recalls),
                "mrr_at_5": avg(before_ranks),
                "mean_ndcg_at_5": avg(before_ndcgs),
            },
            "after_same_subset": {
                "mean_precision_at_5": avg(comparable_after_precisions),
                "mean_recall_at_5": avg(comparable_after_recalls),
                "mrr_at_5": avg(comparable_after_ranks),
                "mean_ndcg_at_5": avg(comparable_after_ndcgs),
            },
            "note": (
                "Engineering retrieval judgments only; expected evidence set is not independently "
                "clinically validated. No baseline classifier gold labels were available."
            ),
        },
        "cases": case_results,
    }
    out = ROOT / "data/rag_evaluation/evidence_quality_after.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    audit_path = ROOT / "data/rag_evaluation/evidence_classification_audit.csv"
    with audit_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "source_id",
                "title",
                "url",
                "passage_id",
                "text",
                "supported_intents",
                "intent_evidence",
                "applies_to",
                "population_mentions",
                "caveats_for",
                "population_scope_confidence",
                "population_review_status",
                "population_classification_reason",
            ],
        )
        writer.writeheader()
        for doc in approved_documents():
            for passage in doc.get("passages", []):
                writer.writerow(
                    {
                        "source_id": doc.get("id"),
                        "title": doc.get("title"),
                        "url": doc.get("source_url"),
                        "passage_id": passage.get("id"),
                        "text": passage.get("text"),
                        **{
                            key: json.dumps(passage.get(key), ensure_ascii=False)
                            for key in (
                                "supported_intents",
                                "intent_evidence",
                                "applies_to",
                                "population_mentions",
                                "caveats_for",
                            )
                        },
                        "population_scope_confidence": passage.get("population_scope_confidence"),
                        "population_review_status": passage.get("population_review_status"),
                        "population_classification_reason": passage.get("population_classification_reason"),
                    }
                )
    report["outputs"] = {
        "report": out.relative_to(ROOT).as_posix(),
        "classification_audit": audit_path.relative_to(ROOT).as_posix(),
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(out),
                "case_count": len(case_results),
                "metrics": report["retrieval_metrics"],
                "outputs": report["outputs"],
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--after", action="store_true", help="Evaluate versioned retrieval gold cases; baseline is never overwritten"
    )
    args = parser.parse_args()
    if args.after:
        evaluate_after()
    else:
        baseline = ROOT / "data/rag_evaluation/evidence_quality_baseline.json"
        if baseline.exists():
            raise SystemExit(f"Baseline is immutable and already exists: {baseline}")
        snapshot = build_snapshot()
        baseline.parent.mkdir(parents=True, exist_ok=True)
        baseline.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "report": str(baseline),
                    "logical_documents": snapshot["corpus"]["logical_document_count"],
                    "passages": snapshot["corpus"]["passage_count"],
                },
                indent=2,
            )
        )
