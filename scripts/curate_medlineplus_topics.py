"""Parse, match, passage-tag, and optionally ingest MedlinePlus XML summaries.

No linked site records are fetched. Only full-summary text from the official
MedlinePlus Health Topic XML archive is admitted. Passage intent labels are
lexical evidence flags, not generated medical advice.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "knowledge_base" / "raw" / "medlineplus"
PROCESSED_DIR = ROOT / "data" / "knowledge_base" / "processed"
DOCUMENTS_PATH = ROOT / "data" / "knowledge_base" / "source_documents.json"
REGISTRY_PATH = ROOT / "data" / "knowledge_base" / "source_registry.json"
INDEX_PATH = ROOT / "data" / "knowledge_base" / "index.json"
OVERRIDES_PATH = ROOT / "data" / "knowledge_base" / "metadata_overrides.json"
AUDIT_MATRIX = ROOT / "data" / "rag_evaluation" / "medical_knowledge_coverage_matrix.csv"
XML_PAGE = "https://medlineplus.gov/xml.html"
REUSE_URL = "https://medlineplus.gov/about/using/usingcontent/"
ATTRIBUTION = "Source: MedlinePlus, National Library of Medicine"
PERMISSION_BASIS = (
    "MedlinePlus identifies summaries on health-topic pages as public domain and permits use of its XML data "
    "with MedlinePlus attribution. Only full-summary text is ingested. Linked site records and their contents "
    f"are not fetched or copied. See {REUSE_URL} and {XML_PAGE}."
)
CURATOR_VERSION = 14
PUBLISHER = "U.S. National Library of Medicine"
SOURCE_NAME = "MedlinePlus, U.S. National Library of Medicine"
TOPIC_OVERRIDES = {
    # These are intentionally exact scope labels, not broad keyword expansions.
    "abdominal pain": ("abdominal pain",),
    "common cold": ("common cold",),
    "sore throat": ("sore throat",),
    "back pain": ("back pain",),
    "joint pain": ("joint pain",),
    "muscle pain": ("muscle pain",),
    "skin rash": ("skin rash",),
}
EXISTING_IDS_BY_URL = {
    "https://medlineplus.gov/cough.html": "medlineplus-cough",
    "https://medlineplus.gov/headache.html": "medlineplus-headache",
    "https://medlineplus.gov/chestpain.html": "medlineplus-chest-pain",
}

_INTENT_RULES: dict[str, tuple[str, ...]] = {
    "causes": (
        "what causes",
        "causes include",
        "caused by",
        "can be caused",
        "may be caused",
        "caused when",
        "can cause",
        "causes most",
        "cause most",
        "causes of",
        "causes can include",
        "due to",
        "results from",
        "result from",
        "triggered by",
        "risk factors include",
        "common causes are",
        "common causes include",
        "other causes can include",
        "most common cause",
        "main cause",
        "bring on heartburn",
    ),
    "symptoms": (
        "symptoms include",
        "symptoms may include",
        "symptoms can include",
        "common symptoms include",
        "signs may include",
        "signs can include",
        "signs include",
        "signs and symptoms",
        "you may experience",
        "symptoms are",
        "symptoms of this condition include",
        "what are the symptoms",
        "symptoms usually include",
        "symptoms usually start",
        "symptoms of a common cold usually include",
        "symptoms of the condition",
        "burning feeling",
        "dull, constant ache",
        "sudden, sharp pain",
        "other symptoms include",
        "means having fewer than",
        "stool can be hard and dry",
        "painful to pass",
        "itchy, red, painful",
        "area of irritated or swollen skin",
    ),
    "self_care_education": (
        "self-care",
        "self care",
        "home care",
        "at home",
        "to help relieve",
        "you can help",
        "resting",
        "drink fluids",
        "drinking fluids",
        "drink enough water",
        "drink plenty of fluids",
        "drink enough liquids",
        "small sips of water",
        "sucking on ice chips",
        "use a humidifier",
        "salt water gargle",
        "gargling with warm salt water",
        "warm salt water",
        "warm compress",
        "cool compress",
        "avoid triggers",
        "lifestyle changes",
        "help ease your cough",
        "can help ease your cough",
        "sucking on lozenges",
        "drinking lots of liquids",
        "gargling",
        "drink enough liquids",
        "drink lots of water",
    ),
    "prevention": (
        "prevent",
        "prevention",
        "reduce the risk",
        "lower the risk",
        "avoid getting",
        "to prevent",
    ),
    "emergency_warning_signs": (
        "warning signs",
        "danger signs",
        "red flags",
        "get medical help immediately",
        "get medical help right away",
        "get help immediately",
        "seek emergency",
        "emergency services",
        "life-threatening",
        "trouble breathing",
        "fast breathing",
        "call 911",
    ),
    "professional_care": (
        "call your health care provider",
        "contact your health care provider",
        "talk to your health care provider",
        "see your health care provider",
        "talk with your doctor",
        "see your doctor",
        "get medical help",
        "get help immediately",
        "seek medical care",
        "medical attention",
        "health care provider if",
        "contact your provider if",
        "call your provider if",
        "see your provider if",
        "should call your health care provider",
        "should get medical attention",
    ),
}

sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]
from app.services.rag.evidence_metadata import (  # noqa: E402
    classify_passage_evidence,
    classify_population_metadata,
    passage_metadata,
)


def normalize_label(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1].casefold()


def _text_content(element: ET.Element) -> str:
    return " ".join(" ".join(element.itertext()).split())


class _SummaryHTML(HTMLParser):
    BLOCK_TAGS = {"p", "div", "h1", "h2", "h3", "h4", "blockquote"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[dict[str, str]] = []
        self._kind: str | None = None
        self._parts: list[str] = []
        self._join_following_list = False

    def _flush(self) -> None:
        text = " ".join(" ".join(self._parts).split())
        if text:
            self.blocks.append({"kind": self._kind or "text", "text": text})
        self._kind = None
        self._parts = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.BLOCK_TAGS:
            self._flush()
            self._kind = "heading" if tag.startswith("h") else "paragraph"
        elif tag == "li":
            self._flush()
            self._kind = "list_item"
        elif tag == "br" and self._parts:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.BLOCK_TAGS or tag == "li":
            self._flush()

    def handle_data(self, data: str) -> None:
        value = data.replace("\ufffd", " ").strip()
        if value:
            self._parts.append(value)


def extract_summary(summary_element: ET.Element) -> tuple[str, list[str]]:
    """Return visible summary text and semantic paragraph/list passages."""
    serialized = ET.tostring(summary_element, encoding="unicode", method="html")
    parser = _SummaryHTML()
    parser.feed(html.unescape(serialized))
    parser.close()
    blocks = [block for block in parser.blocks if block["text"]]
    if not blocks:
        text = html.unescape(_text_content(summary_element))
        blocks = [{"kind": "paragraph", "text": " ".join(text.split())}] if text.strip() else []

    summary_parts: list[str] = []
    for block in blocks:
        prefix = "• " if block["kind"] == "list_item" else ""
        summary_parts.append(prefix + block["text"])

    passages: list[str] = []
    pending: list[str] = []
    append_list_to_intro = False
    pending_is_heading = False
    for block in blocks:
        text = block["text"]
        if block["kind"] == "list_item":
            if pending and append_list_to_intro:
                pending.append(f"• {text}")
            else:
                if pending:
                    passages.append(" ".join(pending))
                pending = [f"• {text}"]
            continue

        if block["kind"] == "heading":
            if pending:
                passages.append(" ".join(pending))
            pending = [text]
            pending_is_heading = True
            append_list_to_intro = True
            continue
        if pending_is_heading:
            pending.append(text)
            pending_is_heading = False
            append_list_to_intro = bool(
                re.search(
                    r"\b(?:include|includes|including|such as|may include|can include|symptoms are|causes are)\s*:?$",
                    text.casefold(),
                )
                or text.rstrip().endswith(":")
            )
            continue
        if pending:
            passages.append(" ".join(pending))
        pending = [text]
        append_list_to_intro = block["kind"] == "heading" or bool(
            re.search(
                r"\b(?:include|includes|including|such as|may include|can include|symptoms are|causes are)\s*:?$",
                text.casefold(),
            )
            or text.rstrip().endswith(":")
        )
    if pending:
        passages.append(" ".join(pending))

    # If the HTML representation has no structural blocks, preserve the full summary.
    if not passages and summary_parts:
        passages = [" ".join(summary_parts)]
    unique_passages: list[str] = []
    seen_passages: set[str] = set()
    for item in passages:
        cleaned = item.strip()
        key = " ".join(cleaned.casefold().split())
        if cleaned and key not in seen_passages:
            seen_passages.add(key)
            unique_passages.append(cleaned)
    return "\n\n".join(summary_parts).strip(), unique_passages


def classify_passage_intents(text: str, topic_title: str = "") -> list[str]:
    return classify_passage_evidence(text, topic_title)["supported_intents"]


def population_scope(text: str) -> str:
    metadata = classify_population_metadata(text)
    return "; ".join(metadata["applies_to"])


def _read_topics_xml(archive: Path) -> tuple[ET.Element, bytes, str]:
    with zipfile.ZipFile(archive) as source:
        candidates = [
            name for name in source.namelist() if re.fullmatch(r"mplus_topics_\d{4}-\d{2}-\d{2}\.xml", Path(name).name)
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected one official health topic XML file in archive; found {candidates}")
        xml_name = candidates[0]
        payload = source.read(xml_name)
    return ET.fromstring(payload), payload, xml_name


def _records(root: ET.Element, overrides: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    overrides = overrides or {}
    output = []
    for element in root.iter():
        if _tag(element) != "health-topic":
            continue
        title = element.attrib.get("title", "").strip()
        url = element.attrib.get("url", "").strip()
        identifier = element.attrib.get("id", "").strip()
        language = element.attrib.get("language", "").strip()
        parsed_url = urlparse(url)
        if not title or not identifier or parsed_url.scheme != "https" or parsed_url.hostname != "medlineplus.gov":
            continue
        summaries = [child for child in element if _tag(child) == "full-summary"]
        summary, passages = extract_summary(summaries[0]) if summaries else ("", [])
        if not summary:
            continue
        output.append(
            {
                "topic_id": identifier,
                "title": title,
                "url": url,
                "language": language or None,
                "date_created": element.attrib.get("date-created"),
                "updated_date": element.attrib.get("date-updated") or element.attrib.get("updated-date"),
                "meta_description": element.attrib.get("meta-desc"),
                "also_called": [_text_content(child) for child in element if _tag(child) == "also-called"],
                "see_references": [_text_content(child) for child in element if _tag(child) == "see-reference"],
                "groups": [
                    {"title": _text_content(child), "id": child.attrib.get("id"), "url": child.attrib.get("url")}
                    for child in element
                    if _tag(child) == "group"
                ],
                "related_topics": [
                    {"title": _text_content(child), "id": child.attrib.get("id"), "url": child.attrib.get("url")}
                    for child in element
                    if _tag(child) == "related-topic"
                ],
                "primary_institutes": [
                    {"name": _text_content(child), "url": child.attrib.get("url")}
                    for child in element
                    if _tag(child) == "primary-institute"
                ],
                "summary_text": summary,
                "passages": [
                    {
                        "id": stable_passage_id(identifier, passage),
                        "text": passage,
                        **_apply_passage_override(
                            stable_passage_id(identifier, passage),
                            passage_metadata(passage, title),
                            overrides,
                        ),
                    }
                    for passage in passages
                    if normalize_label(passage)
                    not in {
                        "centers for disease control and prevention",
                        "national institutes of health",
                        "national institutes of health national institute",
                    }
                    and not re.match(
                        r"^(?:nih|cdc|u\.s\. department of health|medlineplus|national institute of)\s*:",
                        passage.strip(),
                        re.IGNORECASE,
                    )
                ],
            }
        )
    return output


def _requested_topics() -> list[str]:
    import csv

    with AUDIT_MATRIX.open(encoding="utf-8", newline="") as stream:
        return [row["topic"].strip() for row in csv.DictReader(stream)]


def match_topics(records: list[dict[str, Any]], requested: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    exact: dict[str, list[dict[str, Any]]] = {}
    synonyms: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if record.get("language", "").casefold() != "english":
            continue
        exact.setdefault(normalize_label(record["title"]), []).append(record)
        for synonym in record.get("also_called", []):
            synonyms.setdefault(normalize_label(synonym), []).append(record)

    matched: dict[str, dict[str, Any]] = {}
    mapping: dict[str, dict[str, str]] = {}
    unmatched: list[str] = []
    for topic in requested:
        key = normalize_label(topic)
        candidates = exact.get(key, [])
        match_method = "exact_title"
        if not candidates:
            candidates = synonyms.get(key, [])
            match_method = "verified_also_called_synonym"
        if len(candidates) != 1:
            unmatched.append(topic)
            continue
        record = candidates[0]
        record_key = record["topic_id"]
        matched.setdefault(record_key, dict(record))
        mapping[topic] = {"topic_id": record_key, "match_method": match_method}

    for record_key, record in matched.items():
        record["audit_topics"] = [topic for topic, match in mapping.items() if match["topic_id"] == record_key]
        record["topic_match_methods"] = {topic: mapping[topic]["match_method"] for topic in record["audit_topics"]}
    return list(matched.values()), unmatched


def _sha256(text: bytes) -> str:
    return hashlib.sha256(text).hexdigest()


def stable_passage_id(topic_id: str, text: str) -> str:
    """ID remains stable across metadata-rule versions while passage text is unchanged."""
    return f"medlineplus:{topic_id}:passage:{_sha256(text.encode('utf-8'))[:16]}"


def _overrides() -> dict[str, dict[str, Any]]:
    if not OVERRIDES_PATH.exists():
        return {}
    payload = json.loads(OVERRIDES_PATH.read_text(encoding="utf-8"))
    overrides: dict[str, dict[str, Any]] = {}
    for item in payload.get("overrides", []):
        if item.get("passage_id"):
            overrides[item["passage_id"]] = item
    return overrides


def _apply_passage_override(
    passage_id: str, metadata: dict[str, Any], overrides: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    override = overrides.get(passage_id)
    if not override:
        return metadata
    if (
        override.get("review_status") != "human_approved"
        or not override.get("reviewer")
        or not override.get("reviewed_at")
        or not override.get("rationale")
    ):
        return {
            **metadata,
            "applies_to": ["unknown"],
            "population_scope_confidence": "low",
            "population_review_status": "needs_human_review",
            "population_classification_reason": (
                "A pending override exists; it is not applied until a human reviewer approves and records it."
            ),
        }
    controlled = {
        "general",
        "infants",
        "young_children",
        "children_adolescents",
        "adults",
        "older_adults",
        "pregnancy_postpartum",
        "sex_specific",
        "unknown",
    }
    replacement = override.get("population", {})
    applies_to = replacement.get("applies_to", [])
    mentions = replacement.get("population_mentions", [])
    caveats = replacement.get("caveats_for", [])
    if any(value not in controlled for value in (*applies_to, *mentions, *caveats)):
        return {
            **metadata,
            "population_review_status": "needs_human_review",
            "population_classification_reason": "Approved override contains an unknown controlled population value.",
        }
    return {
        **metadata,
        **replacement,
        "population_review_status": "human_approved",
        "population_scope_confidence": "high",
        "population_classification_reason": override["rationale"],
        "population_override": {
            "reviewer": override["reviewer"],
            "reviewed_at": override["reviewed_at"],
            "provenance": override.get("provenance", ""),
        },
    }


def curate(archive: Path, *, apply: bool = False) -> dict[str, Any]:
    root, xml_bytes, xml_name = _read_topics_xml(archive)
    manifest_path = archive.parent / f"manifest_{archive.stem.rsplit('_', 1)[-1]}.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Archive manifest not found: {manifest_path}; download through the official downloader"
        )
    download_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    retrieval_time = download_manifest["retrieved_at"]
    overrides = _overrides()
    all_records = _records(root, overrides)
    matched, unmatched = match_topics(all_records, _requested_topics())
    root_total = root.attrib.get("total")
    dataset_generated = root.attrib.get("date-generated") or root.attrib.get("dategenerated")
    archive_bytes = archive.read_bytes()
    archive_hash = _sha256(archive_bytes)
    xml_hash = _sha256(xml_bytes)

    processed = {
        "processed_format_version": CURATOR_VERSION,
        "dataset_version": dataset_generated or archive.stem.rsplit("_", 1)[-1],
        "dataset_generated_at": dataset_generated,
        "retrieved_at": retrieval_time,
        "source_page": XML_PAGE,
        "source_archive_url": f"https://medlineplus.gov/xml/{archive.name}",
        "source_archive_file": archive.name,
        "source_archive_sha256": archive_hash,
        "source_xml_file": xml_name,
        "source_xml_sha256": xml_hash,
        "root_record_count_declared": root_total,
        "records_with_summary_parsed": len(all_records),
        "initial_scope_topics": _requested_topics(),
        "matched_topic_count": len({topic for record in matched for topic in record["audit_topics"]}),
        "unmatched_topics": unmatched,
        "population_overrides": {
            "manifest": str(OVERRIDES_PATH.relative_to(ROOT)),
            "approved_override_ids_applied": sorted(
                passage["id"]
                for record in matched
                for passage in record["passages"]
                if passage.get("population_override")
            ),
            "approved_override_ids_unmatched": sorted(
                {key for key, value in overrides.items() if value.get("review_status") == "human_approved"}
                - {passage["id"] for record in matched for passage in record["passages"]}
            ),
            "automatic_review_queue_ids": sorted(
                passage["id"]
                for record in matched
                for passage in record["passages"]
                if passage.get("population_review_status") == "needs_human_review"
            ),
        },
        "publisher": PUBLISHER,
        "source_name": SOURCE_NAME,
        "attribution": ATTRIBUTION,
        "permission_basis": PERMISSION_BASIS,
        "reuse_scope": (
            "Full-summary text only. Linked site records are retained as source metadata where "
            "present but are not fetched or ingested."
        ),
        "records": matched,
    }
    processed_name = f"medlineplus_topics_curated_{archive.stem.rsplit('_', 1)[-1]}_v{CURATOR_VERSION}.json"
    processed_path = PROCESSED_DIR / processed_name
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if processed_path.exists():
        existing = json.loads(processed_path.read_text(encoding="utf-8"))
        if existing.get("source_archive_sha256") != archive_hash:
            raise FileExistsError(f"Refusing to overwrite processed dataset: {processed_path}")
        if existing.get("records") != processed.get("records"):
            raise FileExistsError(
                f"Processed records differ for the same source archive. "
                f"Bump the processed dataset version: {processed_path}"
            )
    else:
        processed_path.write_text(json.dumps(processed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    apply_result = apply_dataset(matched, retrieval_time, dataset_generated, archive_hash) if apply else None
    result = {
        "processed_dataset": str(processed_path),
        "xml_records_with_summary": len(all_records),
        "declared_xml_record_count": root_total,
        "exact_or_verified_synonym_topics_matched": processed["matched_topic_count"],
        "unmatched_topics": unmatched,
        "curated_documents": len(matched),
        "curated_passages": sum(len(record["passages"]) for record in matched),
        "apply": apply_result,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def _document_id(record: dict[str, Any], current_registry: dict[str, dict[str, Any]]) -> str:
    existing = next(
        (item["id"] for item in current_registry.values() if item.get("source_url") == record["url"]),
        None,
    )
    return existing or f"medlineplus-topic-{record['topic_id']}"


def apply_dataset(
    records: list[dict[str, Any]],
    retrieved_at: str,
    dataset_generated: str | None,
    archive_hash: str,
) -> dict[str, Any]:
    source_documents: list[dict[str, Any]] = json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8"))
    registry_payload: dict[str, Any] = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    registry_items = list(registry_payload.get("sources", []))
    registry = {item["id"]: item for item in registry_items}
    next_docs = list(source_documents)
    added = updated = skipped = refreshed = 0

    for record in records:
        source_id = _document_id(record, registry)
        registry_entry = {
            "id": source_id,
            "title": record["title"],
            "source_name": SOURCE_NAME,
            "source_url": record["url"],
            "publisher": PUBLISHER,
            "category": record["groups"][0]["title"] if record["groups"] else "Health information",
            "publication_date": None,
            "updated_date": record.get("updated_date"),
            "permissions_verified": True,
            "permission_basis": PERMISSION_BASIS,
            "allowed_url_prefixes": [record["url"]],
            "supported_intents": sorted(
                {intent for passage in record["passages"] for intent in passage["supported_intents"]}
            ),
            "population_applicability": "Passage-level structured metadata is authoritative.",
            "population_metadata_schema": "passage_population_v1",
            "extraction_method": "official_medlineplus_xml_full_summary",
            "attribution": ATTRIBUTION,
            "active": True,
            "medlineplus_topic_id": record["topic_id"],
            "language": record["language"],
        }
        if record.get("updated_date"):
            registry_entry["updated_date"] = record["updated_date"]
        if record.get("groups"):
            registry_entry["topic_groups"] = record["groups"]
        registry[source_id] = registry_entry

        content_hash = _sha256(record["summary_text"].encode("utf-8"))
        same_version_index = next(
            (
                index
                for index, doc in enumerate(next_docs)
                if doc.get("id") == source_id and doc.get("content_hash") == content_hash
            ),
            None,
        )
        same_version = next_docs[same_version_index] if same_version_index is not None else None
        if same_version and same_version.get("curator_version") == CURATOR_VERSION:
            skipped += 1
            continue

        current_versions = [
            int(doc.get("version", doc.get("content_version", 1))) for doc in next_docs if doc.get("id") == source_id
        ]
        version = (
            int(same_version.get("version", same_version.get("content_version", 1)))
            if same_version
            else max(current_versions, default=0) + 1
        )
        passages = []
        for passage in record["passages"]:
            text = passage["text"].strip()
            if not text:
                continue
            passages.append(
                {
                    "id": passage["id"],
                    "text": text,
                    "supported_intents": passage["supported_intents"],
                    "intent_evidence": passage["intent_evidence"],
                    "classification_status": passage["classification_status"],
                    "classification_note": passage["classification_note"],
                    "applies_to": passage["applies_to"],
                    "population_mentions": passage["population_mentions"],
                    "caveats_for": passage["caveats_for"],
                    "population_scope_confidence": passage["population_scope_confidence"],
                    "population_review_status": passage["population_review_status"],
                    "population_classification_reason": passage["population_classification_reason"],
                    **(
                        {"population_override": passage["population_override"]}
                        if passage.get("population_override")
                        else {}
                    ),
                    "passage_hash": _sha256(text.encode("utf-8")),
                }
            )
        document = {
            "id": source_id,
            "title": record["title"],
            "category": registry_entry["category"],
            "source_name": SOURCE_NAME,
            "publisher": PUBLISHER,
            "source_url": record["url"],
            "topic": record["title"],
            "audit_topics": record["audit_topics"],
            "topic_match_methods": record["topic_match_methods"],
            "medlineplus_topic_id": record["topic_id"],
            "language": record["language"],
            "date_created": record.get("date_created"),
            "publication_date": None,
            "updated_date": record.get("updated_date"),
            "dataset_generated_at": dataset_generated,
            "source_archive_sha256": archive_hash,
            "retrieved_at": retrieved_at,
            "retrieval_date": retrieved_at[:10],
            "reviewed_at": retrieved_at,
            "content_hash": content_hash,
            "content_version": version,
            "version": version,
            "related_topics": record["related_topics"],
            "topic_groups": record["groups"],
            "primary_institutes": record["primary_institutes"],
            "see_references": record["see_references"],
            "also_called": record["also_called"],
            "supported_intents": registry_entry["supported_intents"],
            "intent_coverage": registry_entry["supported_intents"],
            "population_applicability": registry_entry["population_applicability"],
            "population_metadata_schema": "passage_population_v1",
            "permission_basis": PERMISSION_BASIS,
            "permissions_verified": True,
            "reuse_status": "public-domain MedlinePlus health-topic full summary; attribution required",
            "attribution": ATTRIBUTION,
            "extraction_method": "official_medlineplus_xml_full_summary",
            "curator_version": CURATOR_VERSION,
            "cache_status": "curated_from_versioned_official_xml",
            "content": record["summary_text"],
            "passages": passages,
            "chunks": [passage["text"] for passage in passages],
        }
        if same_version_index is not None:
            next_docs[same_version_index] = document
            refreshed += 1
        else:
            next_docs.append(document)
        if same_version_index is not None:
            continue
        if current_versions:
            updated += 1
        else:
            added += 1

    # Include all active source documents in the v2 index and retain version history.
    next_registry_items = list(registry.values())
    index_payload = {"version": 2, "documents": next_docs}
    changed = added + updated + refreshed > 0 or json.loads(INDEX_PATH.read_text(encoding="utf-8")).get("version") != 2
    if changed:
        backup_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_dir = ROOT / "data" / "knowledge_base" / "backups" / f"medlineplus_ingestion_{backup_stamp}"
        backup_dir.mkdir(parents=True, exist_ok=False)
        for source in (DOCUMENTS_PATH, REGISTRY_PATH, INDEX_PATH):
            shutil.copy2(source, backup_dir / source.name)
        _atomic_json(DOCUMENTS_PATH, next_docs)
        _atomic_json(
            REGISTRY_PATH, {"version": int(registry_payload.get("version", 1)), "sources": next_registry_items}
        )
        _atomic_json(INDEX_PATH, index_payload)
        backup_location = str(backup_dir)
    else:
        backup_location = None

    return {
        "added_documents": added,
        "new_versions": updated,
        "metadata_refreshed_without_source_version_change": refreshed,
        "unchanged_documents": skipped,
        "total_versioned_document_records": len(next_docs),
        "active_source_registry_entries": len(next_registry_items),
        "index_version": 2 if changed else json.loads(INDEX_PATH.read_text(encoding="utf-8")).get("version"),
        "backup": backup_location,
    }


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Official MedlinePlus compressed XML ZIP archive")
    parser.add_argument(
        "--apply", action="store_true", help="Back up and merge into source documents, registry, and index"
    )
    args = parser.parse_args()
    archives = sorted(RAW_DIR.glob("mplus_topics_compressed_*.zip"))
    archive = args.archive or (archives[-1] if archives else None)
    if archive is None or not archive.exists():
        print("No MedlinePlus XML archive found. Run scripts/download_medlineplus_xml.py first.", file=sys.stderr)
        return 2
    curate(archive.resolve(), apply=args.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
