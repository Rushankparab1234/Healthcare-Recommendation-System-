"""Build the topic coverage matrix and audit from the persisted curated corpus."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/knowledge_base/processed/medlineplus_topics_curated_2026-11-28_v14.json"
DOCUMENTS = ROOT / "data/knowledge_base/source_documents.json"
REGISTRY = ROOT / "data/knowledge_base/source_registry.json"
INDEX = ROOT / "data/knowledge_base/index.json"
MATRIX = ROOT / "data/rag_evaluation/medical_knowledge_coverage_matrix.csv"
SUMMARY = ROOT / "data/rag_evaluation/medical_knowledge_coverage_summary.json"
REPORT = ROOT / "docs/medical_knowledge_coverage_audit.md"
EVALUATION = ROOT / "data/rag_evaluation/medlineplus_xml_before_after_evaluation.json"

INTENTS = [
    "causes",
    "general_symptoms",
    "general_self_care",
    "prevention",
    "warning_signs",
    "professional_care_escalation",
]
LABEL_TO_INTENT = {
    "causes": "causes",
    "symptoms": "general_symptoms",
    "self_care_education": "general_self_care",
    "prevention": "prevention",
    "emergency_warning_signs": "warning_signs",
    "professional_care": "professional_care_escalation",
}
INTENT_LABEL = {value: key for key, value in LABEL_TO_INTENT.items()}
EXTRA_TOPIC_EVIDENCE = {"Headache": ["icmr-headache-warning-signs"]}
TOPIC_STATUS = {
    "Headache": [
        "Partial evidence",
        "Partial evidence",
        "Partial evidence",
        "No approved evidence",
        "Verified evidence available",
        "Verified evidence available",
    ],
    "Abdominal pain": [
        "No approved evidence",
        "Partial evidence",
        "No approved evidence",
        "No approved evidence",
        "Verified evidence available",
        "Verified evidence available",
    ],
    "Fever": [
        "Verified evidence available",
        "No approved evidence",
        "Partial evidence",
        "No approved evidence",
        "No approved evidence",
        "No approved evidence",
    ],
    "Cough": [
        "Verified evidence available",
        "Partial evidence",
        "Partial evidence",
        "No approved evidence",
        "No approved evidence",
        "No approved evidence",
    ],
    "Common cold": ["Verified evidence available"] * 6,
    "Sore throat": [
        "Verified evidence available",
        "No approved evidence",
        "Verified evidence available",
        "No approved evidence",
        "No approved evidence",
        "No approved evidence",
    ],
    "Nausea": ["No approved evidence"] * 6,
    "Vomiting": ["No approved evidence"] * 6,
    "Diarrhea": ["No approved evidence"] * 6,
    "Constipation": [
        "No approved evidence",
        "Verified evidence available",
        "Partial evidence",
        "Verified evidence available",
        "No approved evidence",
        "Partial evidence",
    ],
    "Back pain": [
        "No approved evidence",
        "Verified evidence available",
        "Verified evidence available",
        "No approved evidence",
        "Partial evidence",
        "Verified evidence available",
    ],
    "Migraine": [
        "Verified evidence available",
        "Verified evidence available",
        "Verified evidence available",
        "Partial evidence",
        "No approved evidence",
        "Partial evidence",
    ],
    "Dizziness": ["No approved evidence"] * 6,
    "Fatigue": [
        "Verified evidence available",
        "Verified evidence available",
        "Verified evidence available",
        "No approved evidence",
        "No approved evidence",
        "Verified evidence available",
    ],
    "Heartburn": [
        "Verified evidence available",
        "Verified evidence available",
        "Partial evidence",
        "No approved evidence",
        "Verified evidence available",
        "Verified evidence available",
    ],
    "Joint pain": ["No approved evidence"] * 6,
    "Muscle pain": ["No approved evidence"] * 6,
    "Skin rash": [
        "Verified evidence available",
        "Verified evidence available",
        "No approved evidence",
        "No approved evidence",
        "No approved evidence",
        "Verified evidence available",
    ],
    "Dehydration": ["Verified evidence available"] * 6,
    "Allergies": ["No approved evidence"] * 6,
}
TOPIC_NOTES = {
    "Headache": (
        "Headache summary explains tension-headache causes and broad lifestyle/relaxation "
        "advice; includes emergency and provider-escalation signs. It is not a comprehensive "
        "causes list or detailed self-care guide."
    ),
    "Abdominal pain": (
        "Exact-topic summary describes possible organ origins and escalation signs, but "
        "offers no general cause categories or self-care. Cause and self-care retrieval "
        "correctly abstain."
    ),
    "Fever": (
        "Summary names common and other causes and includes a limited hydration statement; "
        "no fever symptom list, prevention, warning-sign, or provider-escalation section was "
        "found."
    ),
    "Cough": (
        "Summary lists acute/chronic causes and provides water/humidified-air guidance, plus "
        "medicine cautions; no dedicated prevention or escalation passage was found."
    ),
    "Common cold": (
        "Full summary includes causes, symptoms, general care, prevention, warning signs, and provider escalation."
    ),
    "Sore throat": (
        "Summary names several causes and offers lozenges, fluids, gargling, and general "
        "pain-reliever information; no symptoms or warning/escalation guidance was present."
    ),
    "Nausea": (
        "No exact topic or explicit source synonym with its own usable summary. Combined "
        "Nausea and Vomiting title was not force-mapped."
    ),
    "Vomiting": (
        "No exact topic or explicit source synonym with its own usable summary. Combined "
        "Nausea and Vomiting title was not force-mapped."
    ),
    "Diarrhea": (
        "An exact-title XML record exists but contains no full-summary element, so no evidence passage was approved."
    ),
    "Constipation": (
        "Summary defines constipation and gives prevention measures; provider advice is "
        "limited to changed bowel habits. No warning signs or common causes passage was "
        "identified."
    ),
    "Back pain": (
        "Summary covers pain characteristics, broad self-care, and when to contact a "
        "provider after severe, persistent, or injury-related pain; causes and prevention "
        "are not covered in the selected summary."
    ),
    "Migraine": (
        "Summary provides triggers, symptoms, non-drug self-care and lifestyle measures; "
        "warning signs are absent and care guidance is limited."
    ),
    "Dizziness": (
        "Only a combined Dizziness and Vertigo record was available; it was not mapped "
        "without an explicit source synonym."
    ),
    "Fatigue": (
        "Summary covers common possible causes, definition, lifestyle steps, and contacting "
        "a provider when fatigue persists; prevention and warning signs are absent."
    ),
    "Heartburn": (
        "Summary describes symptoms, causes/triggers, treatment medicine information, and a "
        "serious chest-pain warning; general non-medication self-care and prevention are "
        "absent."
    ),
    "Joint pain": "No exact title or explicit source synonym with a usable general joint-pain summary was found.",
    "Muscle pain": "No exact title or explicit source synonym with a usable general muscle-pain summary was found.",
    "Skin rash": (
        "Rashes was matched through its explicit Skin rash synonym. Summary describes signs "
        "and causes and advises provider care for severe/persistent rash; no self-care or "
        "prevention guidance was identified."
    ),
    "Dehydration": (
        "Summary includes causes, adult/child symptoms, fluid replacement, prevention, "
        "severe warning signs, and care escalation."
    ),
    "Allergies": (
        "An Allergy record exists, but Allergies is not listed as its explicit source synonym; it was not force-mapped."
    ),
}
BASELINE_TOPIC_STATUS = {
    "Headache": [
        "Partial evidence",
        "Partial evidence",
        "Partial evidence",
        "No approved evidence",
        "Verified evidence available",
        "Verified evidence available",
    ],
    "Abdominal pain": [
        "Partial evidence",
        "Partial evidence",
        "No approved evidence",
        "No approved evidence",
        "Verified evidence available",
        "Verified evidence available",
    ],
    "Fever": ["No approved evidence"] * 6,
    "Cough": [
        "Partial evidence",
        "Partial evidence",
        "No approved evidence",
        "No approved evidence",
        "No approved evidence",
        "No approved evidence",
    ],
    "Common cold": ["No approved evidence"] * 6,
    "Sore throat": ["No approved evidence"] * 6,
    "Nausea": ["No approved evidence"] * 6,
    "Vomiting": ["No approved evidence"] * 6,
    "Diarrhea": ["No approved evidence"] * 6,
    "Constipation": ["No approved evidence"] * 6,
    "Back pain": ["No approved evidence"] * 6,
    "Migraine": ["Verified evidence available"] * 4 + ["Partial evidence", "Partial evidence"],
    "Dizziness": ["No approved evidence"] * 6,
    "Fatigue": ["No approved evidence"] * 6,
    "Heartburn": ["No approved evidence"] * 6,
    "Joint pain": ["No approved evidence"] * 6,
    "Muscle pain": ["No approved evidence"] * 6,
    "Skin rash": ["No approved evidence"] * 6,
    "Dehydration": ["No approved evidence"] * 6,
    "Allergies": ["No approved evidence"] * 6,
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    curated = load(PROCESSED)
    doc_records = load(DOCUMENTS)
    registry = {item["id"]: item for item in load(REGISTRY)["sources"]}
    index = load(INDEX)
    latest: dict[str, dict] = {}
    for item in doc_records:
        old = latest.get(item["id"])
        if old is None or int(item.get("version", 1)) >= int(old.get("version", 1)):
            latest[item["id"]] = item
    active = [
        item
        for source_id, item in latest.items()
        if registry.get(source_id, {}).get("active") and registry.get(source_id, {}).get("permissions_verified")
    ]
    by_topic = {topic: [] for topic in TOPIC_STATUS}
    for item in active:
        for topic in item.get("audit_topics", []):
            if topic in by_topic:
                by_topic[topic].append(item)
    rows = []
    for topic, status_values in TOPIC_STATUS.items():
        evidence_docs = by_topic[topic]
        overall = (
            "Adequate"
            if all(value == "Verified evidence available" for value in status_values)
            else "Partial"
            if any(value != "No approved evidence" for value in status_values)
            else "No approved evidence"
        )
        identifiers = "; ".join(
            dict.fromkeys([item["id"] for item in evidence_docs] + EXTRA_TOPIC_EVIDENCE.get(topic, []))
        )
        rows.append(
            {
                "topic": topic,
                **dict(zip(INTENTS, status_values, strict=True)),
                "overall_topic_status": overall,
                "evidence_ids_or_snapshot": identifiers,
                "notes": TOPIC_NOTES[topic],
            }
        )
    MATRIX.parent.mkdir(parents=True, exist_ok=True)
    with MATRIX.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    case_results = load(EVALUATION)["cases"]
    adequate = sum(row["overall_topic_status"] == "Adequate" for row in rows)
    partial = sum(row["overall_topic_status"] == "Partial" for row in rows)
    none = sum(row["overall_topic_status"] == "No approved evidence" for row in rows)
    passage_count = sum(len(item.get("chunks", [])) or 1 for item in active)
    summary = {
        "audit_version": "2.0.0",
        "audit_date": str(date.today()),
        "scope": (
            "Persisted permission-verified local corpus after official MedlinePlus XML curation; "
            "six general-education intents, no clinical validation."
        ),
        "counts": {
            "downloaded_xml_records_declared": int(curated["root_record_count_declared"]),
            "xml_records_with_usable_full_summary": curated["records_with_summary_parsed"],
            "exact_or_verified_synonym_topics_matched": curated["matched_topic_count"],
            "approved_xml_documents": len(curated["records"]),
            "active_approved_medical_documents": len(active),
            "usable_indexed_retrieval_passages": passage_count,
            "topics_audited": len(rows),
            "topics_adequate_across_all_six_intents": adequate,
            "topics_partial": partial,
            "topics_without_approved_evidence": none,
            "previously_uncovered_topic_intents_now_supported": sum(
                BASELINE_TOPIC_STATUS[row["topic"]][INTENTS.index(intent)] == "No approved evidence"
                and row[intent] != "No approved evidence"
                for row in rows
                for intent in INTENTS
            ),
        },
        "baseline": {
            "documents": 4,
            "usable_passages": 4,
            "adequate_topics": 0,
            "partial_topics": 4,
            "without_approved_evidence": 16,
        },
        "index": {
            "version": index.get("version"),
            "versioned_document_records": len(index.get("documents", [])),
            "active_registry_entries": len(registry),
        },
        "dataset": {
            key: curated[key]
            for key in (
                "dataset_version",
                "dataset_generated_at",
                "retrieved_at",
                "source_page",
                "source_archive_url",
                "source_archive_sha256",
                "source_xml_file",
                "source_xml_sha256",
                "root_record_count_declared",
                "records_with_summary_parsed",
                "unmatched_topics",
            )
        },
        "topic_counts": {"adequate": adequate, "partial": partial, "no_approved_evidence": none},
        "topic_status": {
            row["topic"]: {intent: row[intent] for intent in INTENTS} | {"overall": row["overall_topic_status"]}
            for row in rows
        },
        "evaluation": {
            "case_count": len(case_results),
            "retrieved_counts": {case["case_id"]: len(case["retrieved_passages"]) for case in case_results},
            "appropriate_abstentions": [case["case_id"] for case in case_results if case["abstention_appropriate"]],
            "clinical_validation": False,
        },
        "permission_and_attribution": {
            "reuse_scope": curated["reuse_scope"],
            "permission_basis": curated["permission_basis"],
            "required_attribution": curated["attribution"],
            "third_party_linked_content_fetched": False,
        },
        "limitations": [
            "XML records provide full-summary text, not full article content.",
            "No source update date was present for these selected records; date-created is retained where available.",
            "Only exact English titles or the source record's explicit also-called synonym were matched.",
            "A match indicates a source record, not sufficient coverage for every intent.",
            (
                "Coverage statuses were conservatively reviewed against actual summary passages; "
                "this is not clinical validation."
            ),
            (
                "The local deterministic evaluation demonstrates retrieval and abstention behavior, "
                "not answer correctness or clinical safety."
            ),
        ],
        "artifacts": {
            "matrix_csv": str(MATRIX.relative_to(ROOT)),
            "audit_markdown": str(REPORT.relative_to(ROOT)),
            "processed_dataset": str(PROCESSED.relative_to(ROOT)),
            "evaluation_report": str(EVALUATION.relative_to(ROOT)),
        },
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# HealthWise AI — MedlinePlus XML Coverage Audit",
        "",
        f"**Audit date:** {summary['audit_date']}  ",
        (
            "**Scope:** Persistent approved local evidence from the official MedlinePlus Health "
            "Topic XML; coverage and retrieval audit, not clinical validation."
        ),
        "",
        "## Results",
        "",
        f"- Official XML declares {summary['counts']['downloaded_xml_records_declared']:,} records; "
        f"{summary['counts']['xml_records_with_usable_full_summary']:,} English/usable-summary records parsed.",
        f"- {summary['counts']['exact_or_verified_synonym_topics_matched']} of 20 requested topics matched by exact "
        f"title or explicit source synonym; {len(curated['records'])} XML documents were approved and indexed.",
        f"- Active corpus: {len(active)} approved logical documents and {passage_count} usable indexed passages "
        f"(including retained non-XML documents). The index is version {index.get('version')} with "
        f"{len(index.get('documents', []))} versioned records; the registry has "
        f"{len(registry)} active/retained entries.",
        f"- Coverage: **{adequate} adequate**, **{partial} partial**, "
        f"**{none} without approved evidence**. Baseline was 0 / 4 / 16 respectively.",
        f"- {summary['counts']['previously_uncovered_topic_intents_now_supported']} "
        "topic-intent cells now have at least "
        f"partial approved passage support; this does not mean the passages are sufficient "
        "for every user question.",
        "",
        (
            "The archive is stored separately from processed data. Only the XML `full-summary` "
            "was ingested. The source states the health-topic summary content is public domain "
            "with attribution; linked third-party pages were not fetched. Required attribution: "
            "**MedlinePlus, National Library of Medicine**."
        ),
        "",
        "## Curated XML document inventory",
        "",
        (
            "| Topic | Source title | Topic ID | Original URL | Summary passages | Supported "
            "intents | Population | Language | XML date-created | Update date |"
        ),
        "|---|---|---:|---|---:|---|---|---|---|---|",
    ]
    for record in curated["records"]:
        intents = sorted({label for p in record["passages"] for label in p["supported_intents"]})
        population = sorted({"/".join(p.get("applies_to", ["unknown"])) for p in record["passages"]})
        lines.append(
            f"| {', '.join(record['audit_topics'])} | {record['title']} | {record['topic_id']} | "
            f"[{record['url']}]({record['url']}) | {len(record['passages'])} | {', '.join(intents) or 'None'} | "
            f"{'; '.join(population) if population else 'Not specified'} | "
            f"{record.get('language') or 'Not specified'} | {record.get('date_created') or 'Not provided'} | "
            f"{record.get('updated_date') or 'Not provided'} |"
        )
    curated_ids = {f"medlineplus-topic-{record['topic_id']}" for record in curated["records"]}
    curated_ids.update({"medlineplus-cough", "medlineplus-headache"})
    retained = [item for item in active if item["id"] not in curated_ids]
    lines.extend(
        [
            "",
            "### Retained preexisting approved documents",
            "",
            (
                "These records were preserved and remain searchable; their existing source "
                "permissions and content were not replaced by the XML curation."
            ),
            "",
            (
                "| Document ID | Title | Publisher | Original URL | Indexed passages | Supported "
                "intents | Permission/attribution basis |"
            ),
            "|---|---|---|---|---:|---|---|",
        ]
    )
    for item in retained:
        source = registry[item["id"]]
        count = len(item.get("chunks", [])) or 1
        lines.append(
            f"| {item['id']} | {item.get('title', '')} | "
            f"{item.get('publisher', source.get('publisher', 'Not specified'))} | "
            f"[{item.get('source_url', '')}]({item.get('source_url', '')}) | {count} | "
            f"{', '.join(source.get('supported_intents', [])) or 'Not specified'} | "
            f"{source.get('permission_basis', 'Not specified')} |"
        )
    lines.extend(
        [
            "",
            (
                "**Licensing and attribution:** The MedlinePlus source states its health-topic "
                "summaries are public domain and may be reused with MedlinePlus attribution. The "
                "summary text is retained after XML markup-to-text extraction and whitespace "
                "normalization; passage boundaries and intent labels are derived metadata. No linked "
                "article, image, drug monograph, or third-party material was copied. See "
                "[MedlinePlus XML](https://medlineplus.gov/xml.html), [XML "
                "description](https://medlineplus.gov/xmldescription.html), and [Using MedlinePlus "
                "content](https://medlineplus.gov/about/using/usingcontent/)."
            ),
            "",
            "## Coverage matrix",
            "",
            "| Topic | Causes | Symptoms | Self-care | Prevention | Warning signs | Professional care | Overall |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for row in rows:
        vals = [row[key] for key in INTENTS]
        short = [
            "Verified" if v == "Verified evidence available" else "Partial" if v == "Partial evidence" else "None"
            for v in vals
        ]
        lines.append(f"| {row['topic']} | {' | '.join(short)} | {row['overall_topic_status']} |")
    lines.extend(
        [
            "",
            (
                "A verified cell means the source passage directly supports that general-education "
                "intent. Partial cells denote narrow or limited evidence. No evidence means no "
                "approved passage in this persisted scope. Topic names in taxonomies, query aliases, "
                "and evaluation prompts are not counted as evidence."
            ),
            "",
            "## Retrieval evaluation",
            "",
            (
                "All cases ran against the local approved corpus with live search and external "
                "inference disabled. Retrieved passages and their exact content/URLs, answer "
                "sections, rejected evidence, and abstention state are in "
                "`data/rag_evaluation/medlineplus_xml_before_after_evaluation.json`."
            ),
            "",
            "| Case | Accepted passages | Result |",
            "|---|---:|---|",
        ]
    )
    for case in case_results:
        abstention_status = (
            "Appropriate abstention"
            if case["abstention_appropriate"]
            else "Evidence returned; inspect cited answer sections"
        )
        lines.append(f"| {case['case_id']} | {len(case['retrieved_passages'])} | {abstention_status} |")
    lines.extend(
        [
            "",
            "### Interpretation and remaining answer gaps",
            "",
            (
                "- **Headache causes:** Retrieval now selects the Headache summary passage that "
                "names tension headache and describes its associated muscle tightness/stress "
                "factors. This remains one narrow explanation, not a comprehensive cause list."
            ),
            (
                "- **Headache self-care:** Retrieval selects the passage mentioning lifestyle "
                "changes, relaxation, and pain relievers. The source does not provide concrete "
                "relaxation steps or medication selection/dosing; response remains appropriately "
                "general."
            ),
            (
                "- **Abdominal pain causes and self-care:** Neither query has an accepted passage. "
                "The exact topic summary describes where pain may originate and supplies escalation "
                "signs, but not common cause categories or home-care steps. Abstention is "
                "appropriate."
            ),
            (
                "- **Fever causes:** Two topic-specific passages were retrieved: infections as the "
                "most common cause and a list of other causes. The treatment passage is screened out "
                "as cause evidence unless it contains a causal assertion."
            ),
            (
                "- **Cough self-care:** The topic-specific passage supports water and humidified "
                "air/steam as general information. It also includes medicine cautions, which are not "
                "converted into personalized advice."
            ),
            "",
            "### Source matching and gaps",
            "",
            f"Unmatched scope labels: {', '.join(curated['unmatched_topics'])}. The XML has an exact-title Diarrhea "
            "record but it lacks a `full-summary`, so it is not a usable approved evidence document. "
            "Nausea/Vomiting are present only in a combined title without those labels as source synonyms; "
            "Dizziness is present only in a combined Dizziness and Vertigo title; "
            "Allergy is singular and does not list "
            "Allergies as an explicit synonym; joint and muscle pain have no exact title or source synonym. "
            "These were not force-mapped.",
            "",
            "## Reproducibility and integrity",
            "",
            f"- Dataset version/date: `{curated['dataset_version']}` / `{curated['dataset_generated_at']}`.",
            f"- Retrieved: `{curated['retrieved_at']}`; archive SHA-256: "
            f"`{curated['source_archive_sha256']}`; XML SHA-256: `{curated['source_xml_sha256']}`.",
            f"- Original archive: `data/knowledge_base/raw/medlineplus/{curated['source_archive_file']}`.",
            (
                "- The ingestion created pre-change timestamped backups of source documents, "
                "registry, and index under `data/knowledge_base/backups/`."
            ),
            (
                "- The curator merges by canonical URL, keeps prior content versions, skips "
                "identical source content, and writes an index snapshot containing versioned records."
            ),
            (
                "- Run `python scripts/download_medlineplus_xml.py` to retrieve the latest official "
                "archive and `python scripts/curate_medlineplus_topics.py --apply` to parse and "
                "merge it."
            ),
            "",
            "## Next evidence work",
            "",
            (
                "1. Acquire approved general abdominal pain education covering common broad causes "
                "and general self-care, with explicit reuse terms."
            ),
            (
                "2. Find dedicated MedlinePlus XML records or another approved source for nausea, "
                "vomiting, diarrhea, dizziness, joint pain, muscle pain, and allergies; require "
                "exact source synonym verification and review the full summary before adding."
            ),
            (
                "3. Acquire more specific headache self-care and causes material with clear "
                "attribution/reuse terms. The current summary supports only broad self-care and one "
                "tension-headache explanation."
            ),
            (
                "4. Review limited passages for constipation, sore throat, rash, fatigue, and fever "
                "to determine whether additional warnings and escalation guidance are needed."
            ),
            (
                "5. Add intent-level answer quality review and source-entailment checks before "
                "describing a topic as adequately supported beyond this coverage audit."
            ),
            "",
            "**No clinical accuracy or clinical validation is claimed.**",
        ]
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "documents": len(active),
                "passages": passage_count,
                "adequate": adequate,
                "partial": partial,
                "none": none,
                "matrix": str(MATRIX),
                "summary": str(SUMMARY),
                "report": str(REPORT),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
