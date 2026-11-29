from __future__ import annotations

import hashlib
import html
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.services.rag.schemas import SourceRecord

ROOT = Path(__file__).resolve().parents[4]
KNOWLEDGE_DIR = ROOT / "data" / "knowledge_base"
REGISTRY_PATH = KNOWLEDGE_DIR / "source_registry.json"
DOCUMENTS_PATH = KNOWLEDGE_DIR / "source_documents.json"
INDEX_PATH = KNOWLEDGE_DIR / "index.json"
CHUNK_WORDS = 180
CHUNK_OVERLAP = 35


def _write_json_atomically(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2)
        os.replace(temporary_path, path)
    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()


def clean_text(text: str) -> str:
    text = html.unescape(text).replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def extract_html_text(raw: str) -> str:
    from html.parser import HTMLParser

    class Extractor(HTMLParser):
        BLOCK_TAGS = {
            "address",
            "article",
            "blockquote",
            "br",
            "dd",
            "div",
            "dl",
            "dt",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "li",
            "ol",
            "p",
            "section",
            "ul",
        }
        SKIP_TAGS = {"script", "style", "nav", "footer", "header", "noscript", "svg", "form", "button"}

        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.parts: list[str] = []
            self.skip_depth = 0

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag in self.SKIP_TAGS:
                self.skip_depth += 1
            if not self.skip_depth and tag in self.BLOCK_TAGS:
                self.parts.append("\n")
            if not self.skip_depth and tag == "li":
                self.parts.append("• ")

        def handle_endtag(self, tag: str) -> None:
            if tag in self.SKIP_TAGS and self.skip_depth:
                self.skip_depth -= 1
            if not self.skip_depth and tag in self.BLOCK_TAGS:
                self.parts.append("\n")

        def handle_data(self, data: str) -> None:
            if not self.skip_depth and data.strip():
                self.parts.append(" ".join(data.split()))

    parser = Extractor()
    parser.feed(raw)
    blocks = []
    seen = set()
    for raw_block in re.split(r"\n+", "".join(parser.parts)):
        block = " ".join(raw_block.split())
        key = re.sub(r"\W+", " ", block.casefold()).strip()
        if block and key not in seen:
            seen.add(key)
            blocks.append(block)
    return clean_text("\n\n".join(blocks))


def _decode_text(payload: bytes) -> str:
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Text and HTML documents must be UTF-8 encoded") from exc


def load_document_bytes(filename: str, payload: bytes) -> str:
    suffix = Path(filename).suffix.casefold()
    if suffix in {".txt", ".md", ".markdown"}:
        text = _decode_text(payload)
        if suffix in {".md", ".markdown"}:
            text = re.sub(r"(?m)^---\s*\n.*?\n---\s*\n", "", text, flags=re.S)
            text = re.sub(r"```.*?```", " ", text, flags=re.S)
            text = re.sub(r"!?(\[([^\]]*)\])\([^)]*\)", r"\2", text)
            text = re.sub(r"[#>*_`~]", "", text)
        return clean_text(text)
    if suffix in {".html", ".htm"}:
        return extract_html_text(_decode_text(payload))
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF ingestion requires the RAG dependencies in requirements-rag.txt") from exc
        from io import BytesIO

        try:
            reader = PdfReader(BytesIO(payload))
            return clean_text("\n\n".join(page.extract_text() or "" for page in reader.pages))
        except Exception as exc:
            raise ValueError("PDF could not be read or contains no extractable text") from exc
    raise ValueError("Unsupported document format. Upload PDF, TXT, Markdown, or HTML.")


def extract_document_metadata(filename: str, payload: bytes) -> dict[str, str]:
    """Read only descriptive metadata; registry fields remain authoritative."""
    suffix = Path(filename).suffix.casefold()
    if suffix in {".md", ".markdown"}:
        text = _decode_text(payload)
        match = re.match(r"\A---\s*\n(.*?)\n---\s*\n", text, flags=re.S)
        if not match:
            return {}
        metadata: dict[str, str] = {}
        for line in match.group(1).splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip().casefold() in {
                "title",
                "category",
                "publication_date",
                "updated_date",
                "date",
            }:
                normalized_key = key.strip().casefold()
                if normalized_key == "date":
                    normalized_key = "publication_date"
                metadata[normalized_key] = value.strip().strip("\"'")
        return metadata
    if suffix in {".html", ".htm"}:
        from html.parser import HTMLParser

        class MetadataParser(HTMLParser):
            def __init__(self) -> None:
                super().__init__()
                self.metadata: dict[str, str] = {}
                self.in_title = False

            def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
                values = dict(attrs)
                if tag == "title":
                    self.in_title = True
                if tag == "meta":
                    key = (values.get("property") or values.get("name") or "").casefold()
                    value = values.get("content") or ""
                    if key in {"article:published_time", "date", "dcterms.created"} and value:
                        self.metadata["publication_date"] = value[:40]
                    elif key in {"article:modified_time", "last-modified", "dcterms.modified"} and value:
                        self.metadata["updated_date"] = value[:40]

            def handle_endtag(self, tag: str) -> None:
                if tag == "title":
                    self.in_title = False

            def handle_data(self, data: str) -> None:
                if self.in_title and data.strip():
                    self.metadata["title"] = data.strip()[:300]

        parser = MetadataParser()
        parser.feed(_decode_text(payload))
        return parser.metadata
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            return {}
        from io import BytesIO

        metadata = PdfReader(BytesIO(payload)).metadata
        if not metadata:
            return {}
        result = {}
        if metadata.title:
            result["title"] = str(metadata.title)[:300]
        for key, target in (("/CreationDate", "publication_date"), ("/ModDate", "updated_date")):
            value = metadata.get(key)
            match = re.match(r"D:(\d{4})(\d{2})?(\d{2})?", str(value or ""))
            if match:
                year, month, day = match.groups()
                result[target] = "-".join(part for part in (year, month, day) if part)
        return result
    return {}


def chunk_text(text: str, chunk_words: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = clean_text(text).split()
    if chunk_words < 1 or overlap < 0 or overlap >= chunk_words:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size")
    chunks: list[str] = []
    step = chunk_words - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_words])
        if chunk:
            chunks.append(chunk)
        if start + chunk_words >= len(words):
            break
    return chunks


def read_registry() -> dict[str, dict[str, Any]]:
    if not REGISTRY_PATH.exists():
        return {}
    data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    records = data.get("sources", []) if isinstance(data, dict) else []
    return {record["id"]: record for record in records}


def save_registry(records: dict[str, dict[str, Any]]) -> None:
    _write_json_atomically(REGISTRY_PATH, {"version": 1, "sources": list(records.values())})


def register_source(source: SourceRecord) -> dict[str, Any]:
    registry = read_registry()
    registry[source.id] = source.model_dump(mode="json")
    save_registry(registry)
    return registry[source.id]


def _validate_source_url(source: dict[str, Any], url: str | None) -> None:
    if not source.get("permissions_verified") or not source.get("active"):
        raise ValueError("This source is inactive or its reuse permissions have not been verified")
    if not url:
        return
    prefixes = source.get("allowed_url_prefixes", [])
    if not any(url == prefix.rstrip("/") or (prefix.endswith("/") and url.startswith(prefix)) for prefix in prefixes):
        raise ValueError("Document URL is outside the source registry's approved URL prefixes")


def ingest_document(
    source_id: str,
    content: str,
    *,
    source_url: str | None = None,
    title: str | None = None,
    publication_date: str | None = None,
    updated_date: str | None = None,
    category: str | None = None,
) -> dict[str, Any]:
    registry = read_registry()
    source = registry.get(source_id)
    if source is None:
        raise ValueError("Register this source before ingesting its documents")
    _validate_source_url(source, source_url)
    text = clean_text(content)
    if len(text) < 40:
        raise ValueError("Document contains too little readable text")

    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    documents = json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8")) if DOCUMENTS_PATH.exists() else []
    duplicate = next((doc for doc in documents if doc.get("content_hash") == digest), None)
    if duplicate:
        result = {
            "status": "duplicate",
            "id": duplicate.get("id", source_id),
            "version": duplicate.get("version", 1),
            "content_hash": digest,
        }
        if duplicate.get("id") == source_id:
            result.update(_index_source(source_id))
        return result
    versions = [int(doc.get("version", 1)) for doc in documents if doc.get("id") == source_id]

    retrieved_at = datetime.now(timezone.utc).isoformat()
    document = {
        "id": source_id,
        "title": title or source["title"],
        "category": category or source["category"],
        "source_name": source["source_name"],
        "publisher": source["publisher"],
        "source_url": source_url or source["source_url"],
        "publication_date": publication_date or source.get("publication_date"),
        "updated_date": updated_date or source.get("updated_date"),
        "reviewed_at": retrieved_at,
        "retrieved_at": retrieved_at,
        "permission_basis": source["permission_basis"],
        "supported_intents": source.get("supported_intents", []),
        "population_applicability": source.get("population_applicability", "general; not age-specific"),
        "extraction_method": source.get("extraction_method", "curated_document"),
        "attribution": source.get("attribution", ""),
        "permissions_verified": True,
        "content": text,
        "content_hash": digest,
        "version": max(versions, default=0) + 1,
    }
    documents.append(document)
    _save_document_index(documents)
    result = {
        "status": "ingested",
        "id": source_id,
        "version": document["version"],
        "content_hash": digest,
    }
    result.update(_index_source(source_id))
    return result


def _index_source(source_id: str) -> dict[str, Any]:
    try:
        from app.services.rag.retrieval import index_source

        result = index_source(source_id)
        return {"vector_index_status": "indexed", **result}
    except (ImportError, RuntimeError, ValueError) as exc:
        # Keep the text index durable and expose that a configured vector backend needs attention.
        return {"vector_index_status": "pending", "vector_index_error": str(exc)}


def _save_document_index(documents: list[dict[str, Any]]) -> None:
    _write_json_atomically(INDEX_PATH, {"version": 2, "documents": documents})
    # Retain source_documents.json as the human editable seed registry.
    temporary_path = DOCUMENTS_PATH.with_suffix(DOCUMENTS_PATH.suffix + ".tmp")
    temporary_path.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary_path, DOCUMENTS_PATH)


def approved_documents() -> list[dict[str, Any]]:
    docs = json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8")) if DOCUMENTS_PATH.exists() else []
    registry = read_registry()
    # The initial reviewed catalogue predates the versioned document store. Continue to
    # admit only exact registry URL matches while migrating it into managed versions.
    if INDEX_PATH.exists():
        indexed = json.loads(INDEX_PATH.read_text(encoding="utf-8")).get("documents", [])
        present_ids = {doc.get("id") for doc in docs if doc.get("permissions_verified")}
        for document in indexed:
            source = registry.get(document.get("id"), {})
            if (
                document.get("id") not in present_ids
                and source.get("active")
                and source.get("permissions_verified")
                and document.get("source_url") == source.get("source_url")
            ):
                docs.append({**source, **document, "permissions_verified": True})
    latest: dict[str, dict[str, Any]] = {}
    for document in docs:
        source = registry.get(document.get("id"), {})
        if document.get("permissions_verified") and source.get("active"):
            current = latest.get(document["id"])
            if current is None or int(document.get("version", 1)) > int(current.get("version", 1)):
                latest[document["id"]] = document
    return list(latest.values())


def seed_registry_from_sources() -> None:
    if REGISTRY_PATH.exists():
        return
    # MedlinePlus health topic summaries are documented as public domain; exclude its licensed encyclopedia.
    public_domain_note = (
        "MedlinePlus identifies health topic summaries as public domain. This exact allowlisted URL is a "
        "health topic summary, not a licensed medical encyclopedia article. "
        "See https://medlineplus.gov/about/using/usingcontent/."
    )
    seed = [
        SourceRecord(
            id="medlineplus-cough",
            title="Cough",
            source_name="MedlinePlus, U.S. National Library of Medicine",
            source_url="https://medlineplus.gov/cough.html",
            publisher="U.S. National Library of Medicine",
            category="Respiratory health",
            updated_date="2026-11-21",
            permissions_verified=True,
            permission_basis=public_domain_note,
            allowed_url_prefixes=["https://medlineplus.gov/cough.html"],
            supported_intents=["prognosis_general_information"],
            attribution="Source: MedlinePlus, National Library of Medicine",
        ),
        SourceRecord(
            id="medlineplus-headache",
            title="Headache",
            source_name="MedlinePlus, U.S. National Library of Medicine",
            source_url="https://medlineplus.gov/headache.html",
            publisher="U.S. National Library of Medicine",
            category="Neurological health",
            updated_date="2026-11-21",
            permissions_verified=True,
            permission_basis=public_domain_note,
            allowed_url_prefixes=["https://medlineplus.gov/headache.html"],
            supported_intents=["prognosis_general_information", "emergency_warning_signs"],
            attribution="Source: MedlinePlus, National Library of Medicine",
        ),
        SourceRecord(
            id="medlineplus-chest-pain",
            title="Chest Pain",
            source_name="MedlinePlus, U.S. National Library of Medicine",
            source_url="https://medlineplus.gov/chestpain.html",
            publisher="U.S. National Library of Medicine",
            category="Heart and urgent care",
            updated_date="2026-11-21",
            permissions_verified=True,
            permission_basis=public_domain_note,
            allowed_url_prefixes=["https://medlineplus.gov/chestpain.html"],
            supported_intents=["causes", "emergency_warning_signs"],
            attribution="Source: MedlinePlus, National Library of Medicine",
        ),
        SourceRecord(
            id="icmr-headache-warning-signs",
            title="Headache red flag signs and referral",
            source_name=(
                "ICMR / Department of Health Research, Ministry of Health and Family Welfare, "
                "Government of India"
            ),
            source_url="https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952344_neurology_headache.pdf",
            publisher="Indian Council of Medical Research",
            category="Neurological health",
            publication_date="2019-10",
            permissions_verified=True,
            permission_basis=(
                "ICMR website copyright policy permits free, accurate reproduction with prominent source "
                "acknowledgment and excludes third-party material. Only the clearly labeled red-flag/referral "
                "section was manually reviewed and transcribed; medication and treatment tables are excluded. "
                "See https://www.icmr.gov.in/copyright-policy."
            ),
            allowed_url_prefixes=["https://www.icmr.gov.in/icmrobject/uploads/STWs/1725952344_neurology_headache.pdf"],
            supported_intents=["emergency_warning_signs"],
            population_applicability="general headache warning signs; workflow originally prepared for health workers",
            extraction_method="manually reviewed red-flag/referral section of official PDF",
            attribution=(
                "Source: ICMR and Department of Health Research, Ministry of Health and Family Welfare, "
                "Government of India (2019)"
            ),
        ),
    ]
    save_registry({item.id: item.model_dump(mode="json") for item in seed})
