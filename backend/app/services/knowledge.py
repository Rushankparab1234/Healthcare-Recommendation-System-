"""Compatibility facade for the public knowledge catalogue and RAG assistant."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from ai_engine.safety.safety_engine import assess_safety
from app.core.config import get_settings
from app.services.rag.generation import generate_grounded_answer
from app.services.rag.ingestion import (
    INDEX_PATH,
    chunk_text,
    extract_document_metadata,
    extract_html_text,
    ingest_document,
    load_document_bytes,
    read_registry,
    register_source,
    seed_registry_from_sources,
)
from app.services.rag.medical_domain import analyze_medical_query
from app.services.rag.retrieval import classify_condition_context, classify_query, retrieve_chunks, tokens
from app.services.rag.schemas import AssistantAnswer, SourceRecord
from app.services.rag.web_search import SourceUnavailable, WebDocument, web_search_service


def _format_answer(
    *,
    answer: str,
    explanation: str,
    limitations: str,
    professional_care: str,
    sources: list[dict[str, Any]],
    retrieval_status: str,
    generation: str,
    caution: str,
    intent: str = "unsupported",
    follow_up_resolved: bool = False,
    retrieval_mode: str = "local_only",
    live_search_status: str = "disabled",
    common_causes: list[str] | None = None,
    self_care: list[str] | None = None,
    warning_signs: list[str] | None = None,
    warning_signs_intro: str = "",
    follow_up_questions: list[str] | None = None,
    sections: list[dict[str, Any]] | None = None,
    relevance_audit: list[dict[str, Any]] | None = None,
    validation_decisions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    formatted = AssistantAnswer(
        answer=answer,
        explanation=explanation,
        common_causes=common_causes or [],
        self_care=self_care or [],
        warning_signs=warning_signs or [],
        warning_signs_intro=warning_signs_intro,
        follow_up_questions=follow_up_questions or [],
        limitations=limitations,
        professional_care=professional_care,
        citations=sources,
        sections=sections or [],
        relevance_audit=relevance_audit or [],
        validation_decisions=validation_decisions or [],
        retrieval_status=retrieval_status,
        generation=generation,
        intent=intent,
        follow_up_resolved=follow_up_resolved,
        retrieval_mode=retrieval_mode,
        live_search_status=live_search_status,
        caution=caution,
    ).model_dump()
    formatted["sources"] = formatted.pop("citations")
    return formatted


def build_index(documents: list[dict[str, Any]]) -> dict[str, Any]:
    indexed = []
    for document in documents:
        content = str(document.get("content", "")).strip()
        if not content:
            raise ValueError(f"Knowledge document {document.get('id')} has no content")
        indexed.append({**document, "chunks": chunk_text(content)})
    return {"version": 2, "documents": indexed}


def ingest_html_document(document: dict[str, Any], raw_html: str) -> dict[str, Any]:
    extracted = extract_html_text(raw_html)
    if len(extracted) < 40:
        raise ValueError(f"Source page {document.get('source_url')} yielded too little readable text")
    return {**document, "content": extracted}


def load_index() -> dict[str, Any]:
    seed_registry_from_sources()
    if not INDEX_PATH.exists():
        raise ValueError("Knowledge index is not present. An administrator must ingest approved source documents.")
    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    if not isinstance(index.get("documents"), list):
        raise ValueError("Knowledge index has an invalid document collection")
    registry = read_registry()
    allowed_by_id: dict[str, dict[str, Any]] = {}
    for document in index["documents"]:
        source = registry.get(document.get("id"), {})
        if (
            source.get("active")
            and source.get("permissions_verified")
            and document.get("source_url") == source.get("source_url")
        ):
            current = allowed_by_id.get(document["id"])
            if current is None or int(document.get("version", 1)) > int(current.get("version", 1)):
                allowed_by_id[document["id"]] = {**source, **document, "permissions_verified": True}
    return {**index, "documents": list(allowed_by_id.values())}


def ingest_local_sources() -> dict[str, Any]:
    """Index only already curated sources whose registry entry verifies reuse permission."""
    seed_registry_from_sources()
    from app.services.rag.ingestion import DOCUMENTS_PATH, _save_document_index

    documents = json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8")) if DOCUMENTS_PATH.exists() else []
    registry = read_registry()
    approved = [
        {**registry[doc["id"]], **doc, "permissions_verified": True}
        for doc in documents
        if doc.get("id") in registry
        and registry[doc["id"]].get("active")
        and registry[doc["id"]].get("permissions_verified")
        and doc.get("source_url") == registry[doc["id"]].get("source_url")
    ]
    if not approved:
        raise ValueError("No local documents are registered with verified reuse permissions")
    _save_document_index(approved)
    return load_index()


def list_sources() -> list[dict[str, Any]]:
    seed_registry_from_sources()
    return list(read_registry().values())


def list_articles(search: str | None = None, category: str | None = None) -> list[dict[str, Any]]:
    documents = load_index()["documents"]
    results = []
    scores: dict[str, float] = {}
    if search:
        scores = {item.source_id: item.score for item in retrieve_chunks(search, top_k=20, category=category)}
    for document in documents:
        if category and document["category"].casefold() != category.casefold():
            continue
        if search and document["id"] not in scores:
            continue
        results.append(
            {
                key: document.get(key)
                for key in (
                    "id",
                    "title",
                    "category",
                    "source_name",
                    "publisher",
                    "source_url",
                    "content",
                    "reviewed_at",
                    "retrieved_at",
                    "publication_date",
                    "updated_date",
                    "version",
                    "content_hash",
                )
            }
            | {"relevance": round(scores.get(document["id"], 0.0), 4)}
        )
    results.sort(key=lambda item: (-item["relevance"], item["title"]) if search else (item["title"],))
    return results


def get_article(article_id: str) -> dict[str, Any] | None:
    return next((article for article in list_articles() if article["id"] == article_id), None)


def retrieve(
    question: str, limit: int = 3, *, category: str | None = None, source_id: str | None = None
) -> list[dict[str, Any]]:
    return [
        item.model_dump(mode="json")
        for item in retrieve_chunks(question, top_k=limit, category=category, source_id=source_id)
    ]


FOLLOW_UP_PATTERN = re.compile(
    r"^(?:and\b|what about\b|how about\b|what if\b|why\??$|explain more\b|tell me more\b|"
    r"can you explain\b|does that\b|is that\b|what does that\b|what causes (?:it|that)\b|"
    r"how (?:can|do) i (?:prevent|avoid) (?:it|that)\b|what should i do now\b)",
    re.IGNORECASE,
)


def answer_from_sources(
    question: str,
    *,
    category: str | None = None,
    source_id: str | None = None,
    context_question: str | None = None,
    context_is_emergency: bool = False,
    resolved_context_question: str | None = None,
    follow_up_resolved: bool = False,
) -> dict[str, Any]:
    safety = assess_safety(question)
    if context_is_emergency and FOLLOW_UP_PATTERN.search(question.strip()):
        safety["emergency"] = True
    educational_question = re.match(
        r"^(?:what|how|why|when|can|does|explain|describe|tell me about)\b", question.strip().casefold()
    ) and not re.search(
        r"\b(?:i have|i also have|i feel|i am experiencing|i am having|i'm having|i'm experiencing|"
        r"my symptoms|my chest|my breathing|my head|my friend|my child)\b",
        question.casefold(),
    )
    if context_is_emergency:
        educational_question = False
    if safety["emergency"] and not educational_question:
        country = get_settings().healthwise_country.strip().upper()
        emergency_instruction = (
            "Call 112 now. Do not wait for an online response."
            if country == "IN"
            else "Call your local emergency number or go to the nearest emergency department now. "
            "Do not wait for an online response."
        )
        return _format_answer(
            answer=f"This may be an emergency. {emergency_instruction}",
            explanation="A safety signal was detected. No retrieval or generation was performed.",
            limitations="Automated safety checks can miss emergencies and cannot assess your condition.",
            professional_care=emergency_instruction,
            sources=[],
            retrieval_status="emergency-safety",
            generation="deterministic-safety",
            intent=classify_query(question),
            caution="This is not a clinical assessment.",
        )
    personal_decision = re.search(
        r"\b(?:should|can|could|may)\s+i\s+(?:take|start|stop|skip|change|increase|decrease|double)\b"
        r"|\b(?:do i have|could i have|am i having|could this be)\b"
        r"|\b(?:what do i have|what is wrong with me|what could (?:this|it) be)\b"
        r"|\bis it safe for me to\s+(?:take|start|stop|skip|change)\b",
        question.casefold(),
    )
    if personal_decision:
        return _format_answer(
            answer="I can’t determine a diagnosis or decide which medicine is right for you in a chat.",
            explanation="This request needs an individualized clinical assessment.",
            limitations="The assistant provides general education only and cannot review your full health situation.",
            professional_care=(
                "Discuss your symptoms and medicines with a qualified healthcare professional. "
                "Do not change a prescribed medicine based on this chat."
            ),
            sources=[],
            retrieval_status="no_relevant_source",
            generation="safety_boundary",
            caution="This is not a diagnosis or medication recommendation.",
        )
    symptom_topics = {"abdominal_pain", "cough", "headache", "chest_pain", "fever", "sore_throat", "back_pain"}
    has_symptom_statement = bool(
        re.search(r"\b(?:i have|i feel|my pain|i'm having|i am having)\b", question.casefold())
    )
    asks_specific_question = bool(
        re.search(r"\b(?:what|how|why|when|which|can|could|should|explain|describe|tell me)\b", question.casefold())
    )
    medical_analysis = analyze_medical_query(question)
    explicit_intents = set(medical_analysis.intents) - {"prognosis_general_information", "follow_up_context"}
    if (
        has_symptom_statement
        and classify_query(question) in symptom_topics
        and not asks_specific_question
        and not explicit_intents
        and not context_question
    ):
        display_topic = {
            "abdominal_pain": "stomach or abdominal pain",
            "cough": "a cough",
            "headache": "a headache",
            "chest_pain": "chest pain",
            "fever": "a fever",
            "sore_throat": "a sore throat",
            "back_pain": "back pain",
        }[classify_query(question)]
        return _format_answer(
            answer=(
                f"You mentioned {display_topic}. What would you like to know: possible causes, "
                "general self-care information, or warning signs?"
            ),
            explanation="I have not assumed a cause, severity, or treatment goal.",
            limitations="No medical evidence was retrieved because no specific question was asked.",
            professional_care="",
            sources=[],
            retrieval_status="no_relevant_source",
            generation="clarification",
            intent="incomplete_symptom_question",
            caution="General health education only; not a diagnosis or treatment recommendation.",
        )
    condition_context = classify_condition_context(question)
    if condition_context.incomplete and not context_question:
        display_condition = {
            "diabetes": "diabetes",
            "hypertension": "high blood pressure",
            "asthma": "asthma",
        }[condition_context.condition]
        return _format_answer(
            answer=(
                f"What would you like to know about {display_condition}: general information, nutrition, "
                "physical activity, monitoring, or everyday management?"
            ),
            explanation="I recognized the condition you mentioned, but I do not know what information you want yet.",
            limitations="I have not assumed a condition type, symptoms, severity, or treatment.",
            professional_care="",
            sources=[],
            retrieval_status="no_relevant_source",
            generation="clarification",
            intent="incomplete_condition_question",
            caution="General health education only; not a diagnosis or treatment recommendation.",
        )
    current_intent = classify_query(question)
    context_intent = classify_query(context_question or "")
    refers_to_context = bool(re.search(r"\b(?:it|that|them|those|this)\b", question.casefold()))
    context_topics = {
        "abdominal_pain",
        "cough",
        "headache",
        "chest_pain",
        "fever",
        "diabetes",
        "hypertension",
        "asthma",
    }
    legacy_follow_up = bool(
        context_question
        and FOLLOW_UP_PATTERN.search(question.strip())
        and (
            current_intent in {"unsupported", "wellness"}
            or (current_intent == "prevention" and refers_to_context and context_intent in context_topics)
        )
    )
    is_follow_up = follow_up_resolved or legacy_follow_up
    retrieval_question = (
        resolved_context_question
        if resolved_context_question is not None
        else f"{context_question} {question}"
        if legacy_follow_up
        else question
    )
    intent = classify_query(retrieval_question)
    local_audit: list[dict[str, Any]] = []
    local_chunks = []
    settings = get_settings()
    live_search_status = "disabled"
    retrieval_mode = "local_only"
    web_chunks = []
    web_audit: list[dict[str, Any]] = []
    retrieval_limit = (
        max(settings.rag_top_k, 10)
        if condition_context.condition and condition_context.supplement_wellness
        else max(settings.rag_top_k, 7)
        if intent == "wellness"
        else settings.rag_top_k
    )
    if settings.healthwise_web_search_enabled and not source_id:
        try:
            outcome = web_search_service.search(retrieval_question, limit=retrieval_limit)
            live_search_status = outcome.status
            web_audit = list(outcome.relevance_audit)
            web_decisions = {
                str(item.get("source_id")): item for item in web_audit if item.get("accepted") and item.get("source_id")
            }
            for document, score in outcome.documents:
                if category and document_category_for_intent(intent).casefold() != category.casefold():
                    continue
                chunk = _web_document_chunk(
                    document,
                    score,
                    intent,
                    outcome.retrieved_at,
                    outcome.from_cache,
                    question=retrieval_question,
                    relevance_decision=web_decisions.get(document.source_id),
                )
                if chunk.text.strip():
                    web_chunks.append(chunk)
        except SourceUnavailable:
            live_search_status = "unavailable"
        except Exception:
            # A source outage must never break the local assistant path.
            live_search_status = "unavailable"

    # Stage three is the approved local corpus. Only try it when live evidence
    # is absent or fails to cover a requested intent; do not reuse prior-turn
    # passages as a substitute for retrieval on this turn.
    if not source_id and _intent_coverage_is_incomplete(retrieval_question, web_chunks):
        local_chunks = retrieve_chunks(retrieval_question, category=category, source_id=source_id, audit=local_audit)

    web_urls = {chunk.source_url for chunk in web_chunks}
    local_fallback_chunks = [chunk for chunk in local_chunks if chunk.source_url not in web_urls]
    chunks = web_chunks + local_fallback_chunks
    chunks = chunks[: max(1, retrieval_limit)]
    if local_fallback_chunks and live_search_status != "disabled":
        retrieval_mode = "local_fallback"
    elif web_chunks:
        retrieval_mode = "cached" if live_search_status == "cached_results" else "live"
    elif local_chunks:
        retrieval_mode = (
            "local_fallback"
            if live_search_status in {"unavailable", "no_results", "filtered_results"}
            else "local_only"
        )
    elif live_search_status == "unavailable":
        retrieval_mode = "unavailable"
    elif live_search_status == "no_results":
        retrieval_mode = "no_results"
    elif live_search_status == "filtered_results":
        retrieval_mode = "no_results"

    answer, generation = generate_grounded_answer(retrieval_question, chunks)
    if live_search_status == "unavailable":
        answer.explanation = (
            "Live MedlinePlus retrieval was unavailable. This response uses only the local approved knowledge base."
            if local_chunks
            else "Live MedlinePlus retrieval was unavailable, and the local knowledge base had no relevant evidence."
        )
    elif live_search_status == "cached_results":
        answer.explanation = (
            "Cached MedlinePlus results are shown with their original retrieval time; they were not freshly retrieved."
        )
    elif live_search_status == "filtered_results":
        answer.explanation = (
            "MedlinePlus returned candidate pages, but relevance and population screening rejected them for this "
            "question. Only separately approved local evidence, if any, is used in the answer."
        )
    elif live_search_status == "live_results":
        answer.explanation = answer.explanation + " Retrieved from the MedlinePlus Web Service during this request."
    follow_up_questions = answer.follow_up_questions
    citations_by_id: dict[str, dict[str, Any]] = {}
    cited_passage_ids = {
        passage_id
        for section in answer.sections
        for statement in section.statements
        if statement.citation_ids
        for passage_id in statement.source_passage_ids
    }
    for chunk in chunks:
        passage_id = str(chunk.metadata.get("passage_id") or chunk.chunk_id)
        if cited_passage_ids and passage_id not in cited_passage_ids:
            continue
        citation = citations_by_id.setdefault(
            chunk.source_id,
            {
                "id": chunk.source_id,
                "title": chunk.title,
                "source": chunk.source_name,
                "publisher": chunk.publisher,
                "url": chunk.source_url,
                "category": chunk.category,
                "publication_date": chunk.publication_date,
                "updated_date": chunk.updated_date,
                "retrieved_at": chunk.retrieved_at.isoformat(),
                "relevance": chunk.score,
                "version": chunk.document_version,
                "description": chunk.metadata.get("snippet", ""),
                "provider": chunk.metadata.get("web_provider", "local knowledge base"),
                "from_cache": bool(chunk.metadata.get("from_cache", False)),
                "attribution": chunk.metadata.get("attribution", ""),
                "rights_basis": chunk.metadata.get("rights_basis", ""),
                "extraction_method": chunk.metadata.get("extraction_method", ""),
                "population_applicability": chunk.metadata.get("population_applicability", ""),
                "passage_ids": [],
                "passages": [],
            },
        )
        if passage_id not in citation["passage_ids"]:
            citation["passage_ids"].append(passage_id)
            citation["passages"].append({"id": passage_id, "excerpt": chunk.text[:700]})
    cited_ids = dict.fromkeys(answer.citation_ids)
    sources = [citations_by_id[source_id] for source_id in cited_ids if source_id in citations_by_id]
    return _format_answer(
        answer=answer.answer,
        explanation=answer.explanation,
        limitations=answer.limitations,
        professional_care=answer.professional_care,
        sources=sources,
        retrieval_status="sources_retrieved" if sources else "no_relevant_source",
        generation=generation,
        caution="General health education only; not a diagnosis or treatment recommendation.",
        intent=intent,
        follow_up_resolved=is_follow_up,
        retrieval_mode=retrieval_mode,
        live_search_status=live_search_status,
        common_causes=answer.common_causes,
        self_care=answer.self_care,
        warning_signs=answer.warning_signs,
        warning_signs_intro=answer.warning_signs_intro,
        follow_up_questions=follow_up_questions,
        sections=[section.model_dump() for section in answer.sections],
        relevance_audit=web_audit + local_audit,
        validation_decisions=answer.validation_decisions,
    )


def document_category_for_intent(intent: str) -> str:
    return {
        "abdominal_pain": "Digestive health",
        "chest_pain": "Heart and urgent care",
        "cough": "Respiratory health",
        "headache": "Neurological health",
        "sore_throat": "Ear, nose, and throat health",
        "back_pain": "Musculoskeletal health",
        "fever": "Infectious disease",
        "nutrition": "Nutrition and wellness",
        "exercise": "Physical activity",
        "sleep": "Sleep health",
        "prevention": "Prevention",
        "medication": "Medication education",
        "diagnostic_tests": "Diagnostic tests and procedures",
        "emergency_warning_signs": "Emergency warning signs",
        "wellness": "Wellness",
        "diabetes": "Endocrine and metabolic health",
        "hypertension": "Heart and blood pressure health",
        "asthma": "Respiratory health",
    }.get(intent, "General health education")


def _web_document_chunk(
    document: WebDocument,
    score: float,
    intent: str,
    retrieved_at,
    from_cache: bool,
    *,
    question: str = "",
    relevance_decision: dict[str, Any] | None = None,
):
    from app.services.rag.retrieval import classify_question_intents, has_head_injury_context, has_migraine_context
    from app.services.rag.schemas import RetrievedChunk

    text = document.summary or document.snippet
    topic_terms = set(tokens(intent.replace("_", " ")))
    requested_intents = set(classify_question_intents(question))
    paragraphs = [item.strip() for item in re.split(r"\n\s*\n", text) if item.strip()]
    sentences: list[str] = []
    list_lead_in = ""
    warning_signs_intro = ""
    warning_signs_items: list[str] = []
    for paragraph in paragraphs:
        # Keep sentence boundaries and reject headings/fragments instead of
        # allowing flattened HTML text to join unrelated statements.
        if paragraph.rstrip().endswith(":"):
            lead_in = paragraph.strip()
            if ". " in lead_in:
                introduction, lead_in = lead_in.rsplit(". ", 1)
                for intro_sentence in re.split(r"(?<=[.!?])\s+", introduction + "."):
                    if len(intro_sentence) >= 20 and re.search(r"[.!?][\"')\]]?$", intro_sentence):
                        sentences.append(intro_sentence.strip())
            list_lead_in = (
                lead_in
                if len(lead_in) <= 120
                and re.search(
                    r"\b(?:get medical help|seek medical care|call your health care provider)\b",
                    lead_in,
                    re.I,
                )
                else ""
            )
            if list_lead_in:
                warning_signs_intro = list_lead_in
            continue
        is_list_item = bool(re.match(r"^\s*[\u2022*\ufffd]\s*", paragraph))
        for raw_sentence in re.split(r"(?<=[.!?])\s+|\n", paragraph):
            sentence = re.sub(r"^\s*[\u2022*\ufffd]\s*", "", raw_sentence).strip()
            if not is_list_item:
                list_lead_in = ""
            if is_list_item and sentence and not re.search(r"[.!?][\"')\]]?$", sentence):
                sentence += "."
            if len(sentence) < 20 or not re.search(r"[.!?][\"')\]]?$", sentence):
                continue
            sentences.append(sentence)
            if is_list_item and list_lead_in:
                warning_signs_items.append(sentence)
    if intent == "headache":
        if not has_migraine_context(question):
            sentences = [item for item in sentences if "migraine" not in item.casefold()]
        if not has_head_injury_context(question):
            sentences = [item for item in sentences if "concussion" not in item.casefold()]

    warning_signs_item_set = {" ".join(item.casefold().split()) for item in warning_signs_items}

    def evidence_score(sentence: str) -> tuple[int, int, int]:
        normalized_sentence = sentence.casefold()
        sentence_terms = set(tokens(sentence))
        topic_overlap = len(topic_terms & sentence_terms)
        self_care_match = any(
            cue in normalized_sentence
            for cue in (
                "self-care",
                "self care",
                "at home",
                "rest",
                "avoid",
                "try to",
                "drink fluids",
                "hydrated",
                "cold compress",
                "lifestyle changes",
                "ways to relax",
                "learning ways to relax",
                "feel much better",
                "pain relievers",
            )
        )
        warning_match = (
            any(
                cue in normalized_sentence
                for cue in ("urgent", "immediately", "seek medical", "get medical help", "warning sign")
            )
            or " ".join(normalized_sentence.split()) in warning_signs_item_set
        )
        intent_match = (
            ("self_care" in requested_intents and self_care_match)
            or (
                "general_management" in requested_intents
                and any(
                    cue in normalized_sentence
                    for cue in (
                        "manage",
                        "management",
                        "living with",
                        "day-to-day",
                        "lifestyle changes",
                        "ways to relax",
                    )
                )
            )
            or (
                "treatment_education" in requested_intents
                and any(cue in normalized_sentence for cue in ("treatment", "treated", "therapy", "pain relievers"))
            )
            or ("warning_signs" in requested_intents and warning_match)
            or ("common_causes" in requested_intents and "cause" in normalized_sentence)
        )
        if intent == "abdominal_pain":
            direct_abdominal_match = bool(re.search(r"\b(?:abdominal|stomach|belly)\b", normalized_sentence))
            source_is_abdominal_topic = document.title.casefold() in {"abdominal pain", "stomach pain"}
            if not direct_abdominal_match and not source_is_abdominal_topic:
                return -1, 0, -len(sentence)
            if not topic_overlap and not (self_care_match or warning_match):
                return -1, 0, -len(sentence)
        if intent == "headache" and not topic_overlap and not (self_care_match or warning_match):
            return -1, 0, -len(sentence)
        return int(intent_match), topic_overlap, -len(sentence)

    sentences = [sentence for sentence in sentences if evidence_score(sentence)[0] >= 0]
    # Keep separate paragraphs in the chunk. This allows the answer composer to
    # classify every statement, instead of losing structure in one concatenated run.
    selected = "\n\n".join(sentences[:14])[:5000]
    return RetrievedChunk(
        chunk_id=f"{document.source_id}:web",
        text=selected,
        source_id=document.source_id,
        title=document.title,
        source_name=document.organization,
        source_url=document.url,
        publisher=document.publisher,
        category=document_category_for_intent(intent),
        publication_date=document.publication_date,
        updated_date=document.updated_date,
        retrieved_at=retrieved_at,
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        document_version=1,
        score=round(score, 6),
        metadata={
            "snippet": document.snippet,
            "web_provider": "MedlinePlus Web Service",
            "from_cache": from_cache,
            "organization": document.organization,
            "provider_id": document.provider_id or "medlineplus-web-service",
            "rights_basis": document.rights_basis,
            "attribution": document.attribution,
            "extraction_method": document.extraction_method,
            "population_applicability": document.population_applicability,
            "warning_signs_intro": warning_signs_intro,
            "warning_signs_items": json.dumps(warning_signs_items, ensure_ascii=False),
            "relevance_decision": relevance_decision or {},
        },
    )


def _intent_coverage_is_incomplete(question: str, chunks: list[Any]) -> bool:
    """Decide whether the approved local corpus must be tried as stage three."""
    from app.services.rag.medical_domain import analyze_medical_query
    from app.services.rag.retrieval import classify_question_intents

    requested = set(analyze_medical_query(question).intents)
    legacy = set(classify_question_intents(question))
    intent_groups = []
    if "causes" in requested or "common_causes" in legacy:
        intent_groups.append({"causes"})
    if requested & {"general_management", "self_care_education"} or legacy & {
        "general_management",
        "self_care",
    }:
        intent_groups.append({"general_management", "self_care_education"})
    for intent in (
        "treatment_education",
        "prevention",
        "medication_education",
        "emergency_warning_signs",
        "symptoms",
        "diagnosis_education",
    ):
        if intent in requested or intent in legacy:
            intent_groups.append({intent})
    if not intent_groups:
        return not chunks
    supported = {
        str(intent)
        for chunk in chunks
        for intent in (
            chunk.metadata.get("relevance_decision", {})
            .get("dimensions", {})
            .get("intent_support", {})
            .get("supported", [])
        )
    }
    return any(not (group & supported) for group in intent_groups)


def related_articles(article_id: str, limit: int = 3) -> list[dict[str, Any]]:
    article = get_article(article_id)
    if article is None:
        return []
    return [
        item for item in list_articles(search=f"{article['title']} {article['content']}") if item["id"] != article_id
    ][:limit]


__all__ = [
    "AssistantAnswer",
    "SourceRecord",
    "answer_from_sources",
    "build_index",
    "extract_document_metadata",
    "extract_html_text",
    "get_article",
    "ingest_document",
    "ingest_html_document",
    "ingest_local_sources",
    "list_articles",
    "list_sources",
    "load_document_bytes",
    "read_registry",
    "register_source",
    "related_articles",
    "retrieve",
]
