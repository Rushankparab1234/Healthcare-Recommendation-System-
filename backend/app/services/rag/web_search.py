"""Free, source-restricted MedlinePlus Web Service integration.

Only compact topic queries (never raw user narratives) are sent to the official
search endpoint. The service returns public-domain health-topic summaries and
snippets; full article pages are not downloaded or copied.
"""

from __future__ import annotations

import hashlib
import html
import ipaddress
import logging
import re
import socket
import threading
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from typing import Literal, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from app.core.config import get_settings
from app.services.rag.medical_domain import analyze_medical_query, plan_medical_queries
from app.services.rag.relevance import assess_source_relevance
from app.services.rag.retrieval import (
    classify_condition_context,
    classify_question_intents,
    has_head_injury_context,
    has_migraine_context,
)

logger = logging.getLogger(__name__)

MEDLINEPLUS_ENDPOINT = "https://wsearch.nlm.nih.gov/ws/query"
MEDLINEPLUS_HOST = "wsearch.nlm.nih.gov"
MEDLINEPLUS_PAGE_HOST = "medlineplus.gov"
MEDLINEPLUS_TTL = timedelta(hours=12)
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_CACHE_ENTRIES = 128
MEDLINEPLUS_CACHE_SCHEMA_VERSION = 4


class SourceUnavailable(RuntimeError):
    """Raised when the public source cannot be used safely or reliably."""


class _ApprovedRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlparse(newurl)
        if parsed.scheme != "https" or parsed.hostname != MEDLINEPLUS_HOST or parsed.port is not None:
            raise SourceUnavailable("MedlinePlus redirected outside its approved service host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _TextExtractor(HTMLParser):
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
        self.pending_space = False

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
        if not self.skip_depth and tag in self.BLOCK_TAGS:
            self.parts.append("\n")
        if not self.skip_depth and tag == "li":
            self.parts.append("* ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1
        if not self.skip_depth and tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        if "\n" in data or "\r" in data:
            lines = re.split(r"\r?\n", data)
            for index, line in enumerate(lines):
                if line.strip():
                    self.handle_data(line)
                if index < len(lines) - 1:
                    self.parts.append("\n")
                    self.pending_space = False
            return
        cleaned = " ".join(data.split())
        if cleaned:
            if cleaned.startswith("\ufffd") and self.parts and self.parts[-1].endswith("* "):
                cleaned = cleaned[1:].lstrip()
            previous = next((part[-1] for part in reversed(self.parts) if part), "")
            needs_source_space = self.pending_space or bool(data[:1].isspace())
            if needs_source_space and previous and previous.isalnum() and cleaned[0].isalnum():
                self.parts.append(" ")
            self.parts.append(cleaned)
        self.pending_space = bool(data[-1:].isspace())


def html_to_text(value: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(html.unescape(value))
        parser.close()
        return _clean_extracted_text("".join(parser.parts))
    except Exception:
        return _clean_extracted_text(re.sub(r"<[^>]*>", "", html.unescape(value)))


def _clean_extracted_text(value: str) -> str:
    blocks = []
    seen = set()
    for raw in re.split(r"\n+", html.unescape(value)):
        text = " ".join(raw.split())
        text = re.sub(r"^\ufffd\s*", "* ", text)
        # A malformed inline boundary can put a capitalized new sentence right
        # after terminal punctuation. Repair only this punctuation boundary;
        # preserve compounds and inline medical notation such as H2O.
        text = re.sub(r"(?<=[a-z])([.!?])(?=[A-Z])", r"\1 ", text)
        if not text:
            continue
        key = re.sub(r"\W+", " ", text.casefold()).strip()
        if key in seen:
            continue
        seen.add(key)
        blocks.append(text)
    return "\n\n".join(blocks)


@dataclass(frozen=True)
class WebDocument:
    source_id: str
    title: str
    organization: str
    publisher: str
    url: str
    summary: str
    snippet: str
    publication_date: str | None
    updated_date: str | None
    rank: int
    rights_basis: str = ""
    attribution: str = ""
    extraction_method: str = "official_api_summary"
    population_applicability: str = "general; not age-specific unless stated in passage"
    provider_id: str = ""


@dataclass(frozen=True)
class WebSearchResponse:
    documents: list[WebDocument]
    retrieved_at: datetime
    from_cache: bool


class HealthSourceProvider(Protocol):
    """Adapter contract for approved sources; returned passages retain provenance."""

    provider_id: str
    rights_verified: bool
    rights_basis: str
    attribution: str

    def search(self, query: str, max_results: int = 5) -> WebSearchResponse: ...


class EvidenceProviderRegistry:
    """Register explicitly reviewed evidence adapters without changing retrieval."""

    def __init__(self, providers: list[HealthSourceProvider] | None = None) -> None:
        self._providers: list[HealthSourceProvider] = []
        for provider in providers or []:
            self.register(provider)

    @property
    def providers(self) -> tuple[HealthSourceProvider, ...]:
        return tuple(self._providers)

    def register(self, provider: HealthSourceProvider) -> None:
        provider_id = str(getattr(provider, "provider_id", provider.__class__.__name__)).strip()
        if not provider_id:
            raise ValueError("Evidence providers must declare a stable provider_id")
        if not getattr(provider, "rights_verified", False) or not str(getattr(provider, "rights_basis", "")).strip():
            raise ValueError("Evidence providers require verified reuse rights and a documented rights_basis")
        if not str(getattr(provider, "attribution", "")).strip():
            raise ValueError("Evidence providers require a documented attribution string")
        if any(item.provider_id == provider_id for item in self._providers):
            raise ValueError(f"Evidence provider is already registered: {provider_id}")
        self._providers.append(provider)

    def search(self, query: str, max_results: int = 5) -> WebSearchResponse:
        documents: list[WebDocument] = []
        retrieved_at: list[datetime] = []
        cache_flags: list[bool] = []
        errors = 0
        for provider in self._providers:
            try:
                response = provider.search(query, max_results=max_results)
            except SourceUnavailable:
                errors += 1
                continue
            provider_id = str(getattr(provider, "provider_id", provider.__class__.__name__))
            retrieved_at.append(response.retrieved_at)
            cache_flags.append(response.from_cache)
            documents.extend(
                replace(document, provider_id=document.provider_id or provider_id) for document in response.documents
            )
        if errors == len(self._providers):
            raise SourceUnavailable("All approved evidence providers are unavailable")
        return WebSearchResponse(
            documents=documents[: max_results * max(1, len(self._providers))],
            retrieved_at=max(retrieved_at, default=datetime.now(timezone.utc)),
            from_cache=bool(cache_flags) and all(cache_flags),
        )


def _allowed_medlineplus_url(value: str) -> bool:
    parsed = urlparse(value)
    return (
        parsed.scheme == "https"
        and parsed.hostname == MEDLINEPLUS_PAGE_HOST
        and parsed.port is None
        and not parsed.username
        and not parsed.password
    )


def _parse_response(payload: bytes, max_results: int) -> list[WebDocument]:
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise SourceUnavailable("MedlinePlus returned malformed XML") from exc

    documents: list[WebDocument] = []
    for node in root.findall(".//document")[:max_results]:
        url = node.attrib.get("url", "")
        if not _allowed_medlineplus_url(url):
            continue
        fields: dict[str, list[str]] = {}
        for child in node.findall("content"):
            name = child.attrib.get("name", "").casefold()
            serialized = ET.tostring(child, encoding="unicode", method="html")
            inner = re.sub(r"^<content(?:\s[^>]*)?>|</content>$", "", serialized, flags=re.I)
            value = html_to_text(inner)
            if name and value:
                fields.setdefault(name, []).append(value)
        title = (fields.get("title") or [""])[0].strip()
        summary = "\n\n".join(fields.get("fullsummary", []))[:6000]
        snippet = " ".join(fields.get("snippet", []))[:600]
        if not title or not (summary or snippet):
            continue
        rank_raw = node.attrib.get("rank", str(len(documents)))
        try:
            rank = max(0, int(rank_raw))
        except ValueError:
            rank = len(documents)
        stable_id = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        documents.append(
            WebDocument(
                source_id=f"medlineplus-{stable_id}",
                title=title[:300],
                organization=(fields.get("organizationname") or ["National Library of Medicine"])[0],
                publisher="National Library of Medicine",
                url=url,
                summary=summary,
                snippet=snippet,
                publication_date=None,
                updated_date=None,
                rank=rank,
                rights_basis=(
                    "MedlinePlus health-topic summaries are public domain; "
                    "linked third-party material is excluded."
                ),
                attribution="Source: MedlinePlus, National Library of Medicine",
                extraction_method="MedlinePlus Web Service XML fullsummary/snippet",
            )
        )
    return documents


class MedlinePlusProvider:
    """Rate-limited and TTL-cached client for the official NLM search service."""

    provider_id = "medlineplus-web-service"
    rights_verified = True
    RIGHTS_BASIS = "MedlinePlus health-topic summaries are public domain; linked third-party material is excluded."
    ATTRIBUTION = "Source: MedlinePlus, National Library of Medicine"
    rights_basis = RIGHTS_BASIS
    attribution = ATTRIBUTION

    def __init__(
        self,
        *,
        timeout_seconds: float = 4.0,
        requests_per_minute: int = 70,
        retrieval_type: Literal["brief", "topic", "all"] = "brief",
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.requests_per_minute = min(max(requests_per_minute, 1), 80)
        self.retrieval_type = retrieval_type
        self._cache: OrderedDict[str, tuple[float, WebSearchResponse]] = OrderedDict()
        self._request_times: deque[float] = deque()
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(2)
        self._opener = build_opener(_ApprovedRedirectHandler())

    def clear_cache(self) -> int:
        """Clear only parsed MedlinePlus search results; retain rate-limit history."""
        with self._lock:
            removed = len(self._cache)
            self._cache.clear()
        return removed

    def search(self, query: str, max_results: int = 5) -> WebSearchResponse:
        normalized = " ".join(query.split())[:180]
        if not normalized:
            return WebSearchResponse([], datetime.now(timezone.utc), False)
        cache_key = (
            f"schema-{MEDLINEPLUS_CACHE_SCHEMA_VERSION}:{self.retrieval_type}:"
            f"{normalized.casefold()}:{min(max_results, 10)}"
        )
        now = time.monotonic()
        with self._lock:
            entry = self._cache.get(cache_key)
            if entry and now - entry[0] < MEDLINEPLUS_TTL.total_seconds():
                self._cache.move_to_end(cache_key)
                cached = entry[1]
                return WebSearchResponse(cached.documents, cached.retrieved_at, True)
            if entry:
                self._cache.pop(cache_key, None)
            while self._request_times and now - self._request_times[0] >= 60:
                self._request_times.popleft()
            if len(self._request_times) >= self.requests_per_minute:
                raise SourceUnavailable("MedlinePlus request rate limit reached; retry after the current minute")
            self._request_times.append(now)

        if not self._slots.acquire(timeout=self.timeout_seconds):
            raise SourceUnavailable("MedlinePlus is busy; local knowledge will be used")
        try:
            params = urlencode(
                {
                    "db": "healthTopics",
                    "term": normalized,
                    "retmax": str(min(max_results, 10)),
                    "rettype": self.retrieval_type,
                    "tool": "healthwiseai",
                }
            )
            request = Request(
                f"{MEDLINEPLUS_ENDPOINT}?{params}",
                headers={"Accept": "application/xml", "User-Agent": "HealthWiseAI/1.0 (health education)"},
            )
            query_fingerprint = hashlib.sha256(normalized.casefold().encode("utf-8")).hexdigest()[:10]
            for attempt in range(2):
                try:
                    _ensure_public_host()
                    with self._opener.open(request, timeout=self.timeout_seconds) as response:
                        final_url = urlparse(response.geturl())
                        content_type = response.headers.get("Content-Type", "").casefold()
                        if final_url.scheme != "https" or final_url.hostname != MEDLINEPLUS_HOST:
                            raise SourceUnavailable("MedlinePlus redirected outside its approved service host")
                        if "xml" not in content_type and "text/plain" not in content_type:
                            raise SourceUnavailable("MedlinePlus returned an unexpected content type")
                        payload = response.read(MAX_RESPONSE_BYTES + 1)
                        if len(payload) > MAX_RESPONSE_BYTES:
                            raise SourceUnavailable("MedlinePlus response exceeded the configured size limit")
                    break
                except HTTPError as exc:
                    retryable = exc.code == 429 or 500 <= exc.code < 600
                    logger.warning(
                        "medlineplus_request_failed status=%s retryable=%s query_fingerprint=%s attempt=%s",
                        exc.code,
                        retryable,
                        query_fingerprint,
                        attempt + 1,
                    )
                    if retryable and attempt == 0:
                        time.sleep(0.15)
                        continue
                    raise SourceUnavailable(f"MedlinePlus returned HTTP {exc.code}") from exc
                except (URLError, TimeoutError, OSError) as exc:
                    logger.warning(
                        "medlineplus_transport_failed error_type=%s query_fingerprint=%s attempt=%s",
                        type(exc).__name__,
                        query_fingerprint,
                        attempt + 1,
                    )
                    if attempt == 0:
                        time.sleep(0.15)
                        continue
                    raise SourceUnavailable("MedlinePlus search is temporarily unavailable") from exc
                except SourceUnavailable as exc:
                    if "could not be resolved" in str(exc).casefold() and attempt == 0:
                        logger.warning(
                            "medlineplus_dns_failed query_fingerprint=%s attempt=%s", query_fingerprint, attempt + 1
                        )
                        time.sleep(0.15)
                        continue
                    raise
            else:
                raise SourceUnavailable("MedlinePlus search failed after one bounded retry")
            docs = _parse_response(payload, min(max_results, 10))
        finally:
            self._slots.release()

        result = WebSearchResponse(docs, datetime.now(timezone.utc), False)
        with self._lock:
            self._cache[cache_key] = (time.monotonic(), result)
            self._cache.move_to_end(cache_key)
            while len(self._cache) > MAX_CACHE_ENTRIES:
                self._cache.popitem(last=False)
        return result


@dataclass(frozen=True)
class QueryPlan:
    intent: str
    topic: str
    queries: tuple[str, ...]
    question_intents: tuple[str, ...] = ()
    head_injury_context: bool = False
    migraine_context: bool = False
    condition: str | None = None
    condition_intent: str | None = None
    supplement_wellness: bool = False
    condition_query_count: int = 0


@dataclass(frozen=True)
class WebSearchOutcome:
    documents: list[tuple[WebDocument, float]]
    retrieved_at: datetime | None
    from_cache: bool
    status: str
    relevance_audit: list[dict[str, object]] = field(default_factory=list)


_TOPIC_MAP: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "abdominal_pain",
        (
            "stomachache",
            "stomach ache",
            "stomach pain",
            "abdominal pain",
            "belly pain",
            "nausea",
            "vomiting",
            "diarrhea",
            "constipation",
            "indigestion",
        ),
        ('"abdominal pain" OR "stomach pain" OR stomachache',),
    ),
    ("chest_pain", ("chest pain", "heart attack", "angina"), ('"chest pain" OR angina',)),
    ("cough", ("cough", "coughing"), ("cough OR coughing",)),
    ("headache", ("headache", "migraine", "head pain"), ("headache",)),
    ("fever", ("fever", "high temperature"), ('fever OR "high temperature"',)),
    ("sore_throat", ("sore throat", "throat pain"), ('"sore throat" OR "throat pain"',)),
    ("back_pain", ("back pain", "backache"), ('"back pain" OR backache',)),
    (
        "nutrition",
        ("nutrition", "diet", "food", "eating", "vitamin", "hydration"),
        ('"healthy eating" OR nutrition OR diet',),
    ),
    (
        "exercise",
        ("exercise", "physical activity", "workout", "fitness"),
        ('"physical activity" OR exercise OR fitness',),
    ),
    ("sleep", ("sleep", "insomnia", "rest", "sleeping"), ('sleep OR insomnia OR "healthy sleep"',)),
    (
        "prevention",
        ("prevention", "prevent", "screening", "vaccination", "vaccine"),
        ("prevention OR screening OR vaccination",),
    ),
    (
        "medication",
        ("medicine", "medication", "drug", "dose", "prescription"),
        ('"medicines and supplements" OR medication',),
    ),
    (
        "diagnostic_tests",
        ("diagnostic test", "medical test", "procedure", "scan", "test results"),
        ('"medical tests" OR "tests and treatments"',),
    ),
    (
        "emergency_warning_signs",
        (
            "emergency warning signs",
            "warning signs",
            "urgent care",
            "urgent medical",
            "seek urgent",
            "when to seek medical help",
        ),
        ('"when to seek medical help" OR "emergency warning signs"',),
    ),
    (
        "wellness",
        ("health", "healthy", "wellness", "wellbeing", "well-being"),
        (
            '"healthy living"',
            '"physical activity"',
            '"healthy eating" OR nutrition',
            '"healthy sleep"',
            "tobacco",
            "alcohol",
            '"preventive care" OR screening',
        ),
    ),
)

_TOPIC_PHRASES = {
    "abdominal_pain": "abdominal pain",
    "chest_pain": "chest pain",
    "cough": "cough",
    "headache": "headache",
    "fever": "fever",
    "sore_throat": "sore throat",
    "back_pain": "back pain",
    "nutrition": "healthy eating",
    "exercise": "physical activity",
    "sleep": "sleep",
    "prevention": "prevention",
    "medication": "medicines",
    "diagnostic_tests": "medical tests",
    "emergency_warning_signs": "when to seek medical help",
    "wellness": "healthy living",
}
_INTENT_QUERY_SUFFIX = {
    "common_causes": "causes",
    "general_management": "management",
    "self_care": "self-care",
    "prevention": "prevention",
    "symptoms": "symptoms",
    "warning_signs": "when to seek medical help",
    "diagnosis_education": "diagnosis",
    "treatment_education": "treatment",
    "medication_education": "medicines",
}
_SYMPTOM_TOPICS = {"abdominal_pain", "chest_pain", "cough", "headache", "fever", "sore_throat", "back_pain"}


def build_query_plan(question: str) -> QueryPlan:
    normalized = " ".join(question.casefold().replace("’", "'").split())
    condition_context = classify_condition_context(question)
    analysis = analyze_medical_query(question)
    evidence_intents = {
        "symptoms",
        "causes",
        "risk_factors",
        "general_management",
        "self_care_education",
        "diagnosis_education",
        "treatment_education",
        "complications",
        "screening_tests",
        "medication_education",
        "emergency_warning_signs",
        "prevention",
    }
    if (
        analysis.topic
        and not analysis.possible_emergency
        and evidence_intents.intersection(analysis.intents)
        and condition_context.intent not in {"prevention", "management"}
    ):
        return QueryPlan(
            intent=analysis.topic.replace(" ", "_"),
            topic=analysis.topic,
            queries=plan_medical_queries(question, max_queries=5),
            question_intents=classify_question_intents(question),
            condition=analysis.topic if condition_context.condition else None,
            condition_intent=condition_context.intent if condition_context.condition else None,
        )
    if condition_context.condition:
        condition = condition_context.condition
        if condition_context.incomplete:
            return QueryPlan(
                intent=condition,
                topic=condition,
                queries=(),
                condition=condition,
                condition_intent="incomplete",
            )
        condition_queries = {
            "diabetes": {
                "prevention": ('"prevent diabetes"', '"type 2 diabetes prevention"', "prediabetes"),
                "education": ("diabetes", '"type 1 diabetes"', '"type 2 diabetes"', '"diabetes effects on the body"'),
                "management": (
                    "diabetes",
                    '"living with diabetes"',
                    '"diabetes management"',
                    '"diabetes nutrition"',
                    '"diabetes physical activity"',
                    '"diabetes blood glucose monitoring"',
                    '"diabetes routine care complications"',
                ),
            },
            "hypertension": {
                "prevention": ('"prevent high blood pressure"', "hypertension prevention"),
                "education": ('"high blood pressure"', "hypertension", '"blood pressure effects on the body"'),
                "management": ('"high blood pressure"', "hypertension", '"high blood pressure monitoring"'),
            },
            "asthma": {
                "prevention": ("asthma prevention", '"prevent asthma attacks"'),
                "education": ("asthma", '"what is asthma"'),
                "management": ("asthma", '"living with asthma"', '"asthma triggers"'),
            },
        }
        planned_queries = list(condition_queries[condition][condition_context.intent])
        condition_query_count = len(planned_queries)
        if condition_context.supplement_wellness:
            planned_queries.extend(('"healthy living"', '"healthy eating" OR nutrition', '"physical activity"'))
        return QueryPlan(
            intent=condition,
            topic=condition,
            queries=tuple(dict.fromkeys(planned_queries)),
            question_intents=classify_question_intents(question),
            condition=condition,
            condition_intent=condition_context.intent,
            supplement_wellness=condition_context.supplement_wellness,
            condition_query_count=condition_query_count,
        )
    for intent, terms, queries in _TOPIC_MAP:
        if any(term in normalized for term in terms):
            question_intents = classify_question_intents(question)
            head_injury = intent == "headache" and has_head_injury_context(question)
            migraine = intent == "headache" and has_migraine_context(question)
            topic_phrase = _TOPIC_PHRASES.get(intent, terms[0].replace("_", " "))
            if intent == "wellness":
                planned_queries = list(queries)
            elif intent == "headache":
                planned_queries = ["headache"]
            else:
                planned_queries = list(queries[:1])
            query_intents = [name for name in _INTENT_QUERY_SUFFIX if name in question_intents]
            if intent != "wellness":
                for query_intent in query_intents[:2]:
                    planned_queries.append(f'"{topic_phrase}" {_INTENT_QUERY_SUFFIX[query_intent]}')
            if intent in _SYMPTOM_TOPICS and set(query_intents) & {
                "general_management",
                "treatment_education",
            }:
                planned_queries.append(f'"{topic_phrase}" self-care')
            if (
                set(question_intents) & {"self_care", "general_management", "treatment_education"}
                and intent in _SYMPTOM_TOPICS
            ):
                planned_queries.append(f'"{topic_phrase}" when to seek medical help')
            if migraine:
                planned_queries.append("migraine")
            if head_injury:
                planned_queries.extend((f'"{topic_phrase}" after head injury', "concussion"))
            # Keep request volume bounded even when several intents appear in one
            # query; every resulting phrase is a compact topic, never a narrative.
            planned_queries = planned_queries[: 7 if intent == "wellness" else 5]
            return QueryPlan(
                intent=intent,
                topic=terms[0],
                queries=tuple(dict.fromkeys(planned_queries)),
                question_intents=question_intents,
                head_injury_context=head_injury,
                migraine_context=migraine,
            )
    # General fallback: taxonomy-backed topic detection and intent expansion for
    # topics not represented by the legacy high-frequency routing shortcuts.
    analysis = analyze_medical_query(question)
    if analysis.topic:
        return QueryPlan(
            intent=analysis.topic.replace(" ", "_"),
            topic=analysis.topic,
            queries=plan_medical_queries(question, max_queries=4),
            question_intents=classify_question_intents(question),
        )
    return QueryPlan(intent="unsupported", topic="", queries=(), question_intents=classify_question_intents(question))


class WebSearchService:
    def __init__(
        self,
        provider: HealthSourceProvider | None = None,
        *,
        providers: list[HealthSourceProvider] | None = None,
    ) -> None:
        if provider is not None and providers is not None:
            raise ValueError("Pass either provider or providers, not both")
        configured_providers = providers or [provider or MedlinePlusProvider()]
        self.registry = EvidenceProviderRegistry(configured_providers)
        # Keep the historical single-provider attribute for API/test compatibility.
        self.provider = configured_providers[0]

    def search(self, question: str, *, limit: int = 5) -> WebSearchOutcome:
        plan = build_query_plan(question)
        if not plan.queries:
            return WebSearchOutcome([], None, False, "no_results")
        fused: dict[str, tuple[WebDocument, float]] = {}
        relevance_audit: list[dict[str, object]] = []
        retrieval_dates: list[datetime] = []
        all_cached = True
        any_success = False
        returned_documents = False
        for query_index, query in enumerate(plan.queries):
            try:
                response = self.registry.search(query, max_results=limit)
            except SourceUnavailable:
                continue
            any_success = True
            returned_documents = returned_documents or bool(response.documents)
            retrieval_dates.append(response.retrieved_at)
            all_cached = all_cached and response.from_cache
            for rank, document in enumerate(response.documents, start=1):
                relevance_question = question
                if plan.intent == "wellness":
                    relevance_question = "general wellness healthy living nutrition exercise physical activity sleep"
                elif plan.head_injury_context:
                    relevance_question = f"head injury concussion {question}"
                elif plan.condition and plan.supplement_wellness and query_index >= plan.condition_query_count:
                    relevance_question = "general wellness nutrition exercise physical activity healthy eating"
                decision = assess_source_relevance(
                    relevance_question,
                    title=document.title,
                    text=f"{document.snippet}\n{document.summary}",
                    source_name=document.organization,
                    publisher=document.publisher,
                    source_url=document.url,
                    updated_date=document.updated_date,
                )
                decision_audit = {
                    "source_id": document.source_id,
                    "title": document.title,
                    "query": query,
                    "search_stage": "topic" if query_index == 0 else "intent_targeted",
                    **decision.as_dict(),
                }
                if not decision.accepted:
                    relevance_audit.append(decision_audit)
                    continue
                if plan.condition and plan.supplement_wellness and query_index >= plan.condition_query_count:
                    if not _is_wellness_support_document(document):
                        decision_audit["accepted"] = False
                        decision_audit["reasons"] = [
                            *decision_audit["reasons"],
                            "Rejected because the result is not a general wellness support page.",
                        ]
                        relevance_audit.append(decision_audit)
                        continue
                    topic_score = 1.0
                else:
                    topic_score = _topic_relevance(plan, document)
                if topic_score == 0:
                    decision_audit["accepted"] = False
                    decision_audit["reasons"] = [
                        *decision_audit["reasons"],
                        "Rejected by topic and approved-source evidence gates.",
                    ]
                    relevance_audit.append(decision_audit)
                    continue
                dimensions = decision.dimensions
                intent_dimension = dimensions.get("intent_support", {})
                requested_intents = intent_dimension.get("requested", [])
                supported_intents = intent_dimension.get("supported", [])
                intent_coverage = len(supported_intents) / max(1, len(requested_intents))
                intent_sensitive = plan.intent in _SYMPTOM_TOPICS and bool(
                    set(requested_intents)
                    & {
                        "causes",
                        "general_management",
                        "self_care_education",
                        "prevention",
                        "treatment_education",
                        "medication_education",
                        "emergency_warning_signs",
                    }
                )
                if intent_sensitive and not supported_intents:
                    decision_audit["accepted"] = False
                    decision_audit["intent_evidence_gate"] = {
                        "accepted": False,
                        "reason": "The passage does not support a requested answer intent.",
                    }
                    relevance_audit.append(decision_audit)
                    continue
                population_dimension = dimensions.get("population", {})
                population_score = float(population_dimension.get("status") == "matched_or_general")
                quality_score = float(dimensions.get("source_quality", {}).get("score", 0.0))
                topic_score_component = min(1.0, topic_score / 1.5)
                evidence_score = (
                    0.40 * topic_score_component
                    + 0.35 * intent_coverage
                    + 0.15 * population_score
                    + 0.10 * quality_score
                )
                decision_audit["ranking"] = {
                    "topic_relevance": round(topic_score_component, 4),
                    "intent_relevance": round(intent_coverage, 4),
                    "population_relevance": population_score,
                    "evidence_quality": quality_score,
                    "combined": round(evidence_score, 4),
                }
                relevance_audit.append(decision_audit)
                # RRF combines ranks from focused intent searches. Reward sources
                # that actually contain cues for the requested intents while
                # retaining topic relevance and source rank as the main gates.
                intent_weight = 1.25 if query_index else 1.0
                intent_weight *= 0.8 + 0.4 * intent_coverage if requested_intents else 1.0
                ranking_score = topic_score if plan.condition else evidence_score
                rrf = intent_weight * ranking_score / (60 + rank + query_index)
                existing = fused.get(document.url)
                fused[document.url] = (document, rrf + (existing[1] if existing else 0.0))
        ordered = sorted(fused.values(), key=lambda pair: (-pair[1], pair[0].rank, pair[0].title.casefold()))
        normalized_scores = [score for _doc, score in ordered]
        best = normalized_scores[0] if normalized_scores else 0.0
        relevance_floor = 0.15 if plan.condition and plan.supplement_wellness else 0.35
        eligible = [
            (doc, min(1.0, score / best))
            for doc, score in ordered
            if best
            and (
                score / best >= relevance_floor
                or (plan.condition and plan.supplement_wellness and _is_wellness_support_document(doc))
            )
        ]
        if plan.condition:
            condition_documents = [
                (doc, score) for doc, score in eligible if _is_condition_specific_document(plan, doc)
            ]
            supplementary = [(doc, score) for doc, score in eligible if not _is_condition_specific_document(plan, doc)]
            if plan.condition == "diabetes" and plan.condition_intent == "management":
                condition_documents.sort(
                    key=lambda pair: (
                        -_condition_management_document_priority(pair[0]),
                        -pair[1],
                        pair[0].title.casefold(),
                    )
                )
            condition_limit = min(len(condition_documents), max(1, limit - 3)) if plan.supplement_wellness else limit
            ranked = condition_documents[:condition_limit]
            if plan.supplement_wellness:
                selected_buckets: set[str] = set()
                for doc, score in supplementary:
                    bucket = _wellness_bucket(doc.title)
                    if bucket in selected_buckets:
                        continue
                    ranked.append((doc, score))
                    selected_buckets.add(bucket)
                    if len(ranked) >= limit:
                        break
        elif plan.intent == "wellness":
            priority = ("healthy_living", "activity", "nutrition", "sleep", "tobacco", "alcohol", "prevention")
            ranked = []
            selected_urls: set[str] = set()
            for bucket in priority:
                match = next(
                    (
                        (doc, score)
                        for doc, score in eligible
                        if doc.url not in selected_urls and _wellness_bucket(doc.title) == bucket
                    ),
                    None,
                )
                if match:
                    ranked.append(match)
                    selected_urls.add(match[0].url)
            for doc, score in eligible:
                if len(ranked) >= limit:
                    break
                if doc.url not in selected_urls:
                    ranked.append((doc, score))
                    selected_urls.add(doc.url)
            ranked = ranked[:limit]
        else:
            ranked = eligible[:limit]
        retrieved_at = max(retrieval_dates) if retrieval_dates else None
        status = (
            "unavailable"
            if not any_success
            else "no_results"
            if not returned_documents
            else "filtered_results"
            if not ranked
            else "cached_results"
            if all_cached
            else "live_results"
        )
        return WebSearchOutcome(ranked, retrieved_at, all_cached and bool(ranked), status, relevance_audit)


_TOPIC_EVIDENCE_TERMS: dict[str, tuple[str, ...]] = {
    "abdominal_pain": ("abdominal", "stomach", "belly", "digest", "indigestion", "constipation", "gastroenteritis"),
    "chest_pain": ("chest pain", "heart", "angina"),
    "cough": ("cough", "respiratory", "bronchitis"),
    "headache": ("headache", "migraine", "head pain"),
    "fever": ("fever", "temperature", "febrile"),
    "sore_throat": ("sore throat", "throat", "tonsil"),
    "back_pain": ("back pain", "backache", "spine"),
    "nutrition": ("nutrition", "diet", "food", "eating", "healthy eating"),
    "exercise": ("exercise", "physical activity", "fitness", "movement"),
    "sleep": ("sleep", "insomnia", "sleeping"),
    "prevention": ("prevention", "prevent", "screening", "vaccine", "vaccination"),
    "medication": ("medicine", "medication", "drug", "supplement", "prescription"),
    "diagnostic_tests": ("test", "scan", "procedure", "diagnostic"),
    "emergency_warning_signs": ("emergency", "warning sign", "urgent", "medical help"),
    "wellness": ("healthy", "wellness", "wellbeing", "nutrition", "exercise", "sleep", "prevent"),
    "diabetes": ("diabetes", "prediabetes"),
    "hypertension": ("blood pressure", "hypertension"),
    "asthma": ("asthma",),
}


def _topic_relevance(plan: QueryPlan, document: WebDocument) -> float:
    assessment_question = " ".join((plan.topic, *plan.queries))
    if plan.head_injury_context and any(term in document.title.casefold() for term in ("concussion", "head injury")):
        assessment_question = "head injury concussion"
    decision = assess_source_relevance(
        assessment_question,
        title=document.title,
        text=f"{document.snippet}\n{document.summary}",
        source_name=document.organization,
        publisher=document.publisher,
        source_url=document.url,
        updated_date=document.updated_date,
    )
    if not decision.accepted:
        return 0.0
    terms = _TOPIC_EVIDENCE_TERMS.get(plan.intent)
    if not _allowed_medlineplus_url(document.url):
        return 0.0
    source_quality = 1.0 if "national library of medicine" in document.publisher.casefold() else 0.0
    if source_quality == 0.0:
        return 0.0
    title = document.title.casefold()
    text = f"{title} {document.snippet} {document.summary[:1800]}".casefold()
    if not terms:
        # Unknown-to-the-legacy-router topics are matched against the canonical
        # taxonomy topic. A passing keyword in a body is insufficient by itself.
        topic = plan.topic.casefold()
        if not topic or topic not in title:
            return 0.0
        if any(term in title for term in ("prevention", "screening", "treatment", "medicine")) and not any(
            intent in plan.question_intents
            for intent in ("prevention", "screening_tests", "treatment_education", "medication_education")
        ):
            return 0.0
        return source_quality * 1.5
    if plan.condition:
        aliases = {
            "diabetes": ("diabetes", "prediabetes"),
            "hypertension": ("blood pressure", "hypertension"),
            "asthma": ("asthma",),
        }[plan.condition]
        condition_match = any(term in title for term in aliases)
        if plan.condition == "diabetes" and "insipidus" in title:
            return 0.0
        if plan.condition == "hypertension" and "pulmonary hypertension" in title:
            return 0.0
        if any(term in title for term in ("pregnancy", "children", "child health", "infant")) and not any(
            term in plan.topic.casefold() for term in ("pregnancy", "children", "infant")
        ):
            return 0.0
        if plan.condition_intent == "prevention":
            prevention_evidence = any(
                cue in text
                for cue in ("prevent diabetes", "preventing diabetes", "prevent type 2 diabetes", "prediabetes")
            )
            if condition_match and (any(term in title for term in ("prevent", "prediabetes")) or prevention_evidence):
                return source_quality * 2.0
            return 0.0
        if condition_match:
            if any(term in title for term in ("prevent", "prediabetes")):
                return 0.0
            if plan.condition == "diabetes" and any(term in title for term in ("medicine", "medication")):
                if "medication_education" not in plan.question_intents:
                    return 0.0
            return source_quality * (2.0 if plan.condition_intent == "management" else 1.5)
        if plan.supplement_wellness and any(
            term in title for term in ("healthy living", "physical activity", "exercise", "nutrition", "healthy eating")
        ):
            return source_quality * 0.55
        return 0.0
    if plan.intent == "wellness":
        wellness_titles = (
            "healthy living",
            "physical activity",
            "exercise",
            "healthy eating",
            "nutrition",
            "sleep",
            "tobacco",
            "smoking",
            "alcohol",
            "preventive care",
            "screening",
        )
        excluded_context = ("disorder", "child", "children", "older adult", "pregnancy")
        return source_quality * (
            1.0
            if any(term in title for term in wellness_titles) and not any(term in title for term in excluded_context)
            else 0.0
        )
    if plan.intent == "headache":
        if "concussion" in title or "head injury" in title:
            return source_quality * (1.4 if plan.head_injury_context else 0.0)
        if "migraine" in title:
            return source_quality * (1.3 if plan.migraine_context else 0.0)
        if "headache" in title or "head pain" in title:
            return source_quality * 1.5
        # A neurological page that mentions headache is not, by itself,
        # evidence about the likely cause of an ordinary mild headache.
        return 0.0
    if plan.intent == "abdominal_pain" and (
        "common_causes" in plan.question_intents or "self_care" in plan.question_intents
    ):
        # A symptom mention in a disease page does not establish that disease
        # as a likely cause of this user's pain. These intents need a broad,
        # symptom-focused source page.
        broad_pain_titles = {"abdominal pain", "stomach pain", "stomach ache", "stomachache"}
        return source_quality * (1.5 if title in broad_pain_titles else 0.0)
    if not any(term in text for term in terms):
        return 0.0
    return source_quality


def _is_condition_specific_document(plan: QueryPlan, document: WebDocument) -> bool:
    aliases = {
        "diabetes": ("diabetes", "prediabetes"),
        "hypertension": ("blood pressure", "hypertension"),
        "asthma": ("asthma",),
    }.get(plan.condition, ())
    return any(term in document.title.casefold() for term in aliases)


def _condition_management_document_priority(document: WebDocument) -> int:
    title = document.title.casefold()
    if any(term in title for term in ("prevent", "prediabetes", "type 1", "type 2")):
        return 0
    if any(
        term in title
        for term in ("living", "management", "monitor", "nutrition", "exercise", "activity", "complication", "checkup")
    ):
        return 3
    return 2 if title == "diabetes" else 1


def _is_wellness_support_document(document: WebDocument) -> bool:
    title = document.title.casefold()
    if any(term in title for term in ("disorder", "child", "infant", "older adult", "pregnancy")):
        return False
    return any(
        term in title for term in ("healthy living", "physical activity", "exercise", "nutrition", "healthy eating")
    )


def _wellness_bucket(title: str) -> str:
    normalized = title.casefold()
    if "healthy living" in normalized:
        return "healthy_living"
    if any(term in normalized for term in ("exercise", "physical activity")):
        return "activity"
    if any(term in normalized for term in ("nutrition", "healthy eating", "diet")):
        return "nutrition"
    if "sleep" in normalized:
        return "sleep"
    if any(term in normalized for term in ("tobacco", "smoking")):
        return "tobacco"
    if "alcohol" in normalized:
        return "alcohol"
    if any(term in normalized for term in ("preventive", "screening")):
        return "prevention"
    return "other"


web_search_service = WebSearchService(MedlinePlusProvider(timeout_seconds=get_settings().medlineplus_timeout_seconds))


def clear_medlineplus_cache() -> int:
    """Clear this process's MedlinePlus result cache without touching application data."""
    clear = getattr(web_search_service.provider, "clear_cache", None)
    return clear() if callable(clear) else 0


def _ensure_public_host() -> None:
    try:
        addresses = socket.getaddrinfo(MEDLINEPLUS_HOST, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise SourceUnavailable("MedlinePlus hostname could not be resolved") from exc
    if not addresses or any(not ipaddress.ip_address(address[4][0]).is_global for address in addresses):
        raise SourceUnavailable("MedlinePlus resolved to a non-public network address")
