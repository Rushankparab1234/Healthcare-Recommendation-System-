from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from app.core.config import get_settings
from app.services.rag.evidence_metadata import classify_passage_evidence, classify_population_metadata
from app.services.rag.ingestion import approved_documents, chunk_text, read_registry, seed_registry_from_sources
from app.services.rag.medical_domain import analyze_medical_query
from app.services.rag.relevance import assess_source_relevance
from app.services.rag.schemas import RetrievedChunk

STOP_WORDS = {
    "about",
    "after",
    "and",
    "are",
    "can",
    "does",
    "for",
    "from",
    "have",
    "help",
    "how",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "what",
    "when",
    "with",
    "you",
    "medlineplus",
    "says",
    "say",
    "urgent",
    "medical",
    "signs",
    "warning",
    "need",
}

# Lightweight intent routing prevents the small, topic-specific collection from
# treating any shared health vocabulary as evidence for an unrelated topic.
INTENT_TERMS: dict[str, tuple[str, ...]] = {
    "common_cold": ("common cold", "cold virus", "common cold virus"),
    "dehydration": ("dehydration", "dehydrated"),
    "abdominal_pain": (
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
    "cough": ("cough", "coughing", "respiratory"),
    "headache": ("headache", "migraine", "head pain"),
    "chest_pain": ("chest pain", "heart attack", "angina"),
    "sore_throat": ("sore throat", "throat pain"),
    "back_pain": ("back pain", "backache"),
    "fever": ("fever", "high temperature"),
    "diagnostic_tests": ("test", "scan", "procedure", "diagnostic"),
    "emergency_warning_signs": (
        "emergency warning signs",
        "warning signs",
        "urgent care",
        "urgent medical",
        "seek urgent",
        "when to seek medical help",
    ),
    "nutrition": ("nutrition", "diet", "food", "eating", "vitamin", "hydration"),
    "exercise": ("exercise", "physical activity", "workout", "fitness", "movement"),
    "sleep": ("sleep", "insomnia", "rest", "sleeping"),
    "prevention": ("prevention", "prevent", "screening", "vaccination", "vaccine"),
    "medication": ("medicine", "medication", "drug", "dose", "prescription"),
    "wellness": ("health", "healthy", "wellness", "wellbeing", "well-being", "improve my health"),
}

INTENT_CATEGORY_TERMS: dict[str, tuple[str, ...]] = {
    "common_cold": ("common cold", "respiratory"),
    "dehydration": ("dehydration", "hydration", "digestive"),
    "abdominal_pain": ("digestive", "abdominal", "stomach", "gastro"),
    "cough": ("respiratory", "cough"),
    "headache": ("neurological", "headache"),
    "chest_pain": ("heart", "chest", "urgent"),
    "sore_throat": ("throat", "respiratory", "ear nose"),
    "back_pain": ("back", "musculoskeletal", "spine"),
    "fever": ("fever", "infectious", "infection"),
    "nutrition": ("nutrition", "diet", "food", "wellness"),
    "exercise": ("exercise", "physical activity", "wellness"),
    "sleep": ("sleep", "wellness"),
    "prevention": ("prevention", "screening", "wellness"),
    "medication": ("medication", "medicine", "drug"),
    "diagnostic_tests": ("test", "procedure", "diagnostic"),
    "emergency_warning_signs": ("emergency", "urgent", "warning signs"),
    "wellness": ("wellness", "healthy living", "nutrition", "physical activity", "sleep", "prevention"),
    "diabetes": ("diabetes", "endocrine", "metabolic"),
    "hypertension": ("blood pressure", "hypertension", "cardiovascular"),
    "asthma": ("asthma", "respiratory"),
}

CONDITION_ALIASES: dict[str, tuple[str, ...]] = {
    "diabetes": ("type 1 diabetes", "type 2 diabetes", "diabetes mellitus", "diabetes"),
    "hypertension": ("high blood pressure", "hypertension"),
    "asthma": ("asthma",),
}


@dataclass(frozen=True)
class ConditionContext:
    condition: str | None
    intent: str
    explicitly_existing: bool = False
    incomplete: bool = False
    supplement_wellness: bool = False


def classify_condition_context(query: str) -> ConditionContext:
    """Recognize named conditions while distinguishing existing conditions from prevention."""
    normalized = " ".join(query.casefold().replace("’", "'").split())
    condition = next(
        (
            name
            for name, aliases in CONDITION_ALIASES.items()
            if any(re.search(rf"\b{re.escape(alias)}\b", normalized) for alias in aliases)
        ),
        None,
    )
    if condition is None:
        return ConditionContext(None, "none")

    prevention = bool(re.search(r"\b(?:prevent|prevention|avoid getting|reduce (?:my )?risk of)\b", normalized))
    if prevention:
        return ConditionContext(condition, "prevention")

    display_terms = "|".join(re.escape(alias) for alias in CONDITION_ALIASES[condition])
    explicit_existing = bool(
        re.search(
            rf"\b(?:i have(?: been diagnosed with)?|i was diagnosed with|my|living with|i live with)\s+"
            rf"(?:a\s+|an\s+)?(?:{display_terms})\b",
            normalized,
        )
    )
    has_request = bool(
        re.search(
            r"\b(?:what|how|why|when|explain|describe|tell me|manage|management|improve|health|"
            r"difference|differ|type 1|type 2|affect|symptom|monitor|monitoring|nutrition|exercise|"
            r"medicine|medication|treatment|care|checkup|complication)\b",
            normalized,
        )
    )
    if explicit_existing and not has_request:
        return ConditionContext(condition, "incomplete", explicitly_existing=True, incomplete=True)
    if re.search(
        r"\b(?:manage|management|living with|day to day|improve (?:my )?(?:health|wellbeing)|"
        r"what can i do|how can i improve)\b",
        normalized,
    ):
        return ConditionContext(
            condition,
            "management",
            explicitly_existing=explicit_existing,
            supplement_wellness=bool(re.search(r"\b(?:overall health|improve (?:my )?health|wellbeing)\b", normalized)),
        )
    return ConditionContext(condition, "education", explicitly_existing=explicit_existing)


QUESTION_INTENT_CUES: dict[str, tuple[str, ...]] = {
    "common_causes": (
        "cause",
        "causes",
        "caused by",
        "why does",
        "why do",
        "what could be the problem",
        "what might be wrong",
        "what could explain",
    ),
    "self_care": (
        "what should i do",
        "what can i do",
        "what can help",
        "what may help",
        "how can i improve",
        "how can i deal",
        "how do i deal",
        "how should i deal",
        "deal with my",
        "deal with it",
        "cope with it",
        "what can i do to treat",
        "what should i do to treat",
        "treat it",
        "treat my",
        "ways to ease",
        "feel better",
        "how can i manage",
        "deal with it",
        "what can help",
        "how to relieve",
        "how can i reduce",
        "what can i do to reduce",
        "reduce it",
        "relieve it",
        "self-care",
        "self care",
        "at home",
        "manage it",
        "what general steps",
        "what steps could help",
        "general steps could help",
        "general steps can support",
        "recover from",
        "what food should i eat",
        "what should i eat",
        "what can i eat",
    ),
    "prevention": ("prevent", "prevention", "avoid getting", "reduce the risk"),
    "symptoms": ("symptom", "signs of", "how does it feel", "what does it feel"),
    "warning_signs": (
        "warning sign",
        "when to seek",
        "when should i seek medical care",
        "when do i need medical care",
        "when should i get help",
        "urgent help",
        "seek help",
        "seek care",
        "need care",
        "should someone seek",
        "danger sign",
        "when should i see a doctor",
        "when should i seek care",
        "when to see a doctor",
        "dangerous",
        "is it serious",
        "should i worry",
        "is it dangerous",
    ),
    "diagnosis_education": ("diagnos", "tests for", "how is it confirmed", "how do doctors identify"),
    "treatment_education": ("treatment", "treated", "treating", "treat it", "treat my", "therapy", "care options"),
    "medication_education": ("medicine", "medication", "drug", "dose", "prescription", "side effect"),
    "risk_factors": ("risk factor", "risk factors", "increase my risk", "raise the risk"),
    "general_management": ("management", "manage", "day to day", "living with", "deal with", "cope with", "handle it"),
    "complications": ("complication", "complications", "long-term effects"),
    "screening_tests": ("screening", "screen for", "screening test"),
    "follow_up_context": ("what should i ask", "what information should i give", "what should i tell"),
}


def classify_question_intents(query: str) -> tuple[str, ...]:
    """Return the question's explicit educational goals in stable display order."""
    normalized = " ".join(query.casefold().replace("â€™", "'").split())
    intents = [intent for intent, cues in QUESTION_INTENT_CUES.items() if any(cue in normalized for cue in cues)]
    if (
        has_head_injury_context(normalized)
        and classify_query(normalized) == "headache"
        and "warning_signs" not in intents
    ):
        intents.insert(0, "warning_signs")
    return tuple(intents)


def has_head_injury_context(query: str) -> bool:
    normalized = " ".join(query.casefold().replace("â€™", "'").split())
    return bool(
        re.search(
            r"\b(?:head injury|head trauma|hit(?:ting)? (?:my|their|his|her|the) head|"
            r"bumped (?:my|their|his|her|the) head|injury to (?:my|their|his|her|the) head|"
            r"head was hit|blow to (?:the )?head|fell and hit|concussion|after (?:a )?head injury)\b",
            normalized,
        )
    )


def has_migraine_context(query: str) -> bool:
    normalized = " ".join(query.casefold().replace("â€™", "'").split())
    return bool(re.search(r"\b(?:migraine|aura|photophobia|light sensitivity|sound sensitivity)\b", normalized))


def classify_query(query: str) -> str:
    normalized = " ".join(query.casefold().replace("’", "'").split())
    # Most specific symptom and condition intents win over broad wellness terms.
    for intent in (
        "abdominal_pain",
        "common_cold",
        "dehydration",
        "cough",
        "headache",
        "chest_pain",
        "fever",
        "sore_throat",
        "back_pain",
    ):
        if any(term in normalized for term in INTENT_TERMS[intent]):
            return intent
    condition = classify_condition_context(query).condition
    if condition:
        return condition
    for intent in (
        "nutrition",
        "exercise",
        "sleep",
        "prevention",
        "medication",
        "diagnostic_tests",
        "emergency_warning_signs",
    ):
        if any(term in normalized for term in INTENT_TERMS[intent]):
            return intent
    if any(term in normalized for term in INTENT_TERMS["wellness"]):
        return "wellness"
    analysis = analyze_medical_query(query)
    if analysis.topic:
        return analysis.topic.replace(" ", "_")
    return "unsupported"


def _intent_allows_document(intent: str, document: dict[str, Any], query: str = "") -> bool:
    allowed_terms = INTENT_CATEGORY_TERMS.get(intent)
    category = str(document.get("category", "")).casefold()
    title = str(document.get("title", "")).casefold()
    normalized_query = " ".join(re.findall(r"[a-z0-9]+", query.casefold()))
    normalized_title = " ".join(re.findall(r"[a-z0-9]+", title))
    if normalized_title and re.search(rf"\b{re.escape(normalized_title)}\b", normalized_query):
        if intent == "headache" and ("concussion" in title or "head injury" in title):
            return has_head_injury_context(query)
        if intent == "headache" and "migraine" in title:
            return has_migraine_context(query)
        return True
    if not allowed_terms:
        topic = analyze_medical_query(query).topic
        if topic and topic.casefold() in title:
            return True
        return bool(normalized_title and re.search(rf"\b{re.escape(normalized_title)}\b", normalized_query))
    if intent == "abdominal_pain" and "common_causes" in classify_question_intents(query):
        return title in {"abdominal pain", "stomach pain", "stomach ache", "stomachache"}
    if intent == "headache":
        if "concussion" in title or "head injury" in title:
            return has_head_injury_context(query)
        if "migraine" in title:
            return has_migraine_context(query)
        if "headache" in title or "head pain" in title:
            return True
        return False
    return any(term in category or term in title for term in allowed_terms)


def _supports_question_intent(
    query_intents: tuple[str, ...], chunk_text: str, passage_metadata: dict[str, Any] | None = None
) -> bool:
    if not query_intents:
        return True
    if passage_metadata is not None and "supported_intents" in passage_metadata:
        route_to_evidence = {
            "common_causes": {"causes"},
            "self_care": {"self_care_education"},
            "general_management": {"self_care_education", "treatment_education"},
            "prevention": {"prevention"},
            "symptoms": {"symptoms"},
            "warning_signs": {"warning_signs", "emergency_warning_signs", "professional_care"},
            "diagnosis_education": {"diagnosis_education"},
            "treatment_education": {"treatment_education"},
            "medication_education": {"medication_education"},
            "risk_factors": {"risk_factors", "causes"},
        }
        requested = set().union(*(route_to_evidence.get(intent, set()) for intent in query_intents))
        supported = set(passage_metadata.get("supported_intents", []))
        if requested:
            return bool(requested & supported)
        return passage_metadata.get("classification_status") != "unclassified_no_direct_intent_evidence"
    text = chunk_text.casefold()
    evidence_cues = {
        # A bare occurrence of "cause" (e.g. "treatment depends on the cause")
        # is not evidence explaining causes. Require a causal assertion/list cue.
        "common_causes": (
            "causes include",
            "cause include",
            "cause most",
            "causes most",
            "caused by",
            "due to",
            "result from",
            "because of",
            "can cause",
            "may cause",
            "risk factors include",
            "common causes",
            "other causes",
        ),
        "self_care": (
            "self-care",
            "self care",
            "home care",
            "at home",
            "rest",
            "drink fluids",
            "hydrated",
            "lifestyle changes",
            "ways to relax",
            "learning ways to relax",
            "feel much better",
            "pain relievers",
            "avoid",
            "try to",
            "quiet room",
            "cold compress",
            "help ease",
            "help relieve",
        ),
        "general_management": (
            "manage",
            "management",
            "monitor",
            "day to day",
            "living with",
            "home care",
            "lifestyle changes",
            "ways to relax",
            "feel much better",
        ),
        "prevention": ("prevent", "prevention", "reduce the risk", "avoid triggers"),
        "symptoms": ("symptom", "symptoms", "signs include", "can include", "experience"),
        "warning_signs": (
            "warning sign",
            "red flag",
            "danger sign",
            "urgent",
            "immediately",
            "immediate",
            "seek medical",
            "medical care",
            "right away",
            "immediately referred",
        ),
        "diagnosis_education": ("diagnos", "test for", "examination", "exam"),
        "treatment_education": ("treatment", "treated", "therapy", "care options"),
        "medication_education": ("medicine", "medication", "drug", "dose", "prescription", "side effect"),
    }
    matched_intents = [
        intent
        for intent in query_intents
        if evidence_cues.get(intent) is None
        or any(cue in text for cue in evidence_cues[intent])
        or (intent == "common_causes" and re.search(r"\bcauses? of [^.!?]{1,80}\binclude\b", text))
    ]
    if matched_intents:
        return True
    return False


def tokens(text: str) -> list[str]:
    result = []
    for word in re.findall(r"[a-z0-9]+", text.casefold()):
        if len(word) <= 1 or word in STOP_WORDS:
            continue
        if len(word) > 4 and word.endswith("ies"):
            word = f"{word[:-3]}y"
        elif len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        result.append(word)
    return result


def _lexical_score(query: str, chunk: str, title: str, category: str, count: int) -> float:
    query_terms = tokens(query)
    words = tokens(f"{title} {category} {chunk}")
    if not query_terms or not words:
        return 0.0
    frequencies = Counter(words)
    q_unique = set(query_terms)
    # BM25-style saturation + inverse document frequency approximation. Title and
    # category terms are repeated in the searchable field to give them more weight.
    average_length = max(1.0, len(words))
    score = 0.0
    for term in q_unique:
        frequency = frequencies.get(term, 0)
        if not frequency:
            continue
        idf = math.log(1 + (count + 0.5) / (1.0 + min(frequency, count)))
        tf = frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * len(words) / average_length))
        boost = 2.0 if term in tokens(title) else (1.5 if term in tokens(category) else 1.0)
        score += idf * tf * boost
    return score / max(1.0, len(q_unique))


def _documents() -> list[dict[str, Any]]:
    seed_registry_from_sources()
    docs = approved_documents()
    if docs:
        return docs
    # Existing seed documents predate permission fields. They are admitted only when a
    # matching active registry entry approves their exact source URL.
    import json

    from app.services.rag.ingestion import DOCUMENTS_PATH, INDEX_PATH

    registry = read_registry()
    seed_documents = json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8")) if DOCUMENTS_PATH.exists() else []
    seed_by_id = {str(document.get("id")): document for document in seed_documents}
    if not INDEX_PATH.exists():
        return []
    payload = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    result = []
    for doc in payload.get("documents", []):
        source = registry.get(doc.get("id"), {})
        if (
            source.get("active")
            and source.get("permissions_verified")
            and doc.get("source_url") == source.get("source_url")
        ):
            result.append({**seed_by_id.get(str(doc.get("id")), {}), **source, **doc, "permissions_verified": True})
    return result


def _chunks() -> list[dict[str, Any]]:
    result = []
    registry = read_registry()
    for document in _documents():
        chunks = document.get("chunks") or chunk_text(document.get("content", ""))
        passage_records = document.get("passages") or []
        for index, text in enumerate(chunks):
            passage = (
                passage_records[index]
                if index < len(passage_records) and passage_records[index].get("text") == text
                else {}
            )
            passage_evidence = (
                {
                    key: passage.get(key)
                    for key in (
                        "supported_intents",
                        "intent_evidence",
                        "classification_status",
                        "classification_note",
                    )
                    if key in passage
                }
                if passage
                else classify_passage_evidence(text, document.get("title", ""))
            )
            passage_population = (
                {
                    key: passage[key]
                    for key in (
                        "applies_to",
                        "population_mentions",
                        "caveats_for",
                        "population_scope_confidence",
                        "population_review_status",
                        "population_classification_reason",
                        "population_override",
                    )
                    if key in passage
                }
                if passage and "applies_to" in passage
                else classify_population_metadata(text)
            )
            if passage and "supported_intents" not in passage_evidence:
                passage_evidence["supported_intents"] = document.get("supported_intents", [])
            result.append(
                {
                    "chunk_id": f"{document['id']}:{document.get('version', 1)}:{index}",
                    "text": text,
                    "document": document,
                    "index": index,
                    "registry": registry.get(document["id"], {}),
                    "passage_evidence": passage_evidence,
                    "passage_population": passage_population,
                    "passage_id": passage.get("id"),
                }
            )
    return result


def _as_result(item: dict[str, Any], score: float, relevance: dict[str, Any] | None = None) -> RetrievedChunk:
    document, registry = item["document"], item["registry"]
    return RetrievedChunk(
        chunk_id=item["chunk_id"],
        text=item["text"],
        source_id=document["id"],
        title=document["title"],
        source_name=document["source_name"],
        source_url=document["source_url"],
        publisher=registry.get("publisher", document.get("publisher", document["source_name"])),
        category=document["category"],
        publication_date=document.get("publication_date"),
        updated_date=document.get("updated_date"),
        retrieved_at=datetime.now(timezone.utc),
        content_hash=document.get("content_hash")
        or hashlib.sha256(document.get("content", "").encode("utf-8")).hexdigest(),
        document_version=int(document.get("version", 1)),
        score=round(score, 6),
        metadata={
            "passage_id": item.get("passage_id"),
            "chunk_index": item["index"],
            "permission_basis": registry.get("permission_basis"),
            "extraction_method": registry.get(
                "extraction_method", document.get("extraction_method", "curated_document")
            ),
            "rights_basis": registry.get("permission_basis", document.get("permission_basis", "")),
            "relevance_decision": relevance or {},
            "reviewed_at": document.get("reviewed_at"),
            "reuse_status": document.get("reuse_status"),
            "attribution": document.get("attribution"),
            "population_applicability": document.get("population_applicability"),
            "population": item.get("passage_population", {}),
            "population_metadata_schema": document.get("population_metadata_schema"),
            "intent_evidence": item.get("passage_evidence", {}).get("intent_evidence", {}),
            "supported_intents": item.get("passage_evidence", {}).get("supported_intents", []),
            "intent_coverage": document.get("intent_coverage"),
            "cache_status": document.get("cache_status"),
            "retrieval_date": document.get("retrieval_date"),
        },
    )


def retrieve_chunks(
    query: str,
    *,
    top_k: int | None = None,
    threshold: float | None = None,
    category: str | None = None,
    source_id: str | None = None,
    audit: list[dict[str, Any]] | None = None,
) -> list[RetrievedChunk]:
    settings = get_settings()
    top_k = top_k or settings.rag_top_k
    threshold = settings.rag_similarity_threshold if threshold is None else threshold
    items = [
        item
        for item in _chunks()
        if (category is None or item["document"]["category"].casefold() == category.casefold())
        and (source_id is None or item["document"]["id"] == source_id)
    ]
    intent = classify_query(query)
    relevant_items = []
    for item in items:
        document = item["document"]
        decision = assess_source_relevance(
            query,
            title=document.get("title", ""),
            text=item["text"],
            category=document.get("category", ""),
            source_name=document.get("source_name", ""),
            publisher=document.get("publisher", ""),
            source_url=document.get("source_url", ""),
            updated_date=document.get("updated_date"),
            metadata={**document, **item.get("passage_population", {})},
        ).as_dict()
        if not _intent_allows_document(intent, document, query):
            decision["accepted"] = False
            decision["score"] = 0.0
            decision["reasons"] = [*decision["reasons"], "Rejected by existing topic/category gate."]
        if audit is not None:
            audit.append({"source_id": document.get("id"), "title": document.get("title"), **decision})
        if decision["accepted"]:
            item["relevance_decision"] = decision
            relevant_items.append(item)
    question_intents = classify_question_intents(query)
    if (
        re.search(r"\b(?:i have|i feel|my pain|i'm having|i am having)\b", query.casefold())
        and classify_query(query)
        in {"abdominal_pain", "cough", "headache", "chest_pain", "fever", "sore_throat", "back_pain"}
        and "warning_signs" not in question_intents
    ):
        question_intents = (*question_intents, "warning_signs")
    intent_eligible = []
    for item in relevant_items:
        document = item["document"]
        decision = item["relevance_decision"]
        if not _supports_question_intent(question_intents, item["text"], item.get("passage_evidence")):
            if audit is not None:
                audit.append(
                    {
                        "source_id": document.get("id"),
                        "title": document.get("title"),
                        "accepted": False,
                        "intent_gate": {
                            "requested": list(question_intents),
                            "supported": [],
                            "reason": "Passage contains no evidence cue for the requested intent.",
                        },
                    }
                )
            continue
        dimensions = decision.get("dimensions", {})
        intent_dimensions = dimensions.get("intent_support", {})
        requested = intent_dimensions.get("requested", [])
        supported = intent_dimensions.get("supported", [])
        intent_score = len(supported) / max(1, len(requested)) if requested else 1.0
        quality_score = float(dimensions.get("source_quality", {}).get("score", 0.0))
        freshness = dimensions.get("freshness", {}).get("status")
        freshness_score = 1.0 if freshness == "fresh" else 0.45 if freshness == "older_than_3_years" else 0.7
        ranking = {
            "topic_relevance": float(bool(dimensions.get("topic_match"))),
            "intent_relevance": round(intent_score, 4),
            "population_relevance": float(
                dimensions.get("population", {}).get("status") == "matched_population_or_general"
            ),
            "evidence_quality": quality_score,
            "freshness": freshness_score,
        }
        ranking["combined"] = round(
            0.40 * ranking["topic_relevance"]
            + 0.35 * ranking["intent_relevance"]
            + 0.15 * ranking["population_relevance"]
            + 0.07 * quality_score
            + 0.03 * freshness_score,
            4,
        )
        decision["ranking"] = ranking
        intent_eligible.append(item)
    items = intent_eligible
    if not items or not tokens(query):
        return []

    if settings.rag_vector_backend == "chroma":
        lexical = [
            (
                item,
                _lexical_score(
                    query, item["text"], item["document"]["title"], item["document"]["category"], len(items)
                ),
            )
            for item in items
        ]
        lexical = [(item, score) for item, score in lexical if score >= threshold]
        if not lexical:
            return []
        semantic = _chroma_search(query, items, top_k * 3)
        scored = _reciprocal_rank_fusion(lexical, semantic)
    else:
        scored = [
            (
                item,
                _lexical_score(query, item["text"], item["document"]["title"], item["document"]["category"], len(items))
                + float(item["relevance_decision"].get("ranking", {}).get("combined", 0.0)) * 0.15,
            )
            for item in items
        ]
    scored = [(item, score) for item, score in scored if score >= threshold]
    scored.sort(key=lambda pair: (-pair[1], pair[0]["document"]["title"], pair[0]["index"]))
    deduplicated: list[RetrievedChunk] = []
    passages_seen: set[str] = set()
    passages_per_source: dict[str, int] = {}
    for item, score in scored:
        source = item["document"]["id"]
        normalized_passage = " ".join(item["text"].casefold().split())
        if normalized_passage in passages_seen or passages_per_source.get(source, 0) >= 2:
            continue
        passages_seen.add(normalized_passage)
        passages_per_source[source] = passages_per_source.get(source, 0) + 1
        deduplicated.append(_as_result(item, score, item.get("relevance_decision")))
        if len(deduplicated) == top_k:
            break
    return deduplicated


def _reciprocal_rank_fusion(
    lexical: list[tuple[dict[str, Any], float]], semantic: list[tuple[dict[str, Any], float]], *, k: int = 60
) -> list[tuple[dict[str, Any], float]]:
    """Fuse lexical and semantic lists while keeping the score bounded to [0, 1]."""
    lexical_rank = {
        item["chunk_id"]: rank
        for rank, (item, _score) in enumerate(sorted(lexical, key=lambda pair: -pair[1]), start=1)
    }
    semantic_rank = {
        item["chunk_id"]: rank
        for rank, (item, _score) in enumerate(sorted(semantic, key=lambda pair: -pair[1]), start=1)
    }
    lexical_by_id = {item["chunk_id"]: item for item, _score in lexical}
    fused = []
    for chunk_id, item in lexical_by_id.items():
        rank_sum = sum(
            1.0 / (k + rank) for rank in (lexical_rank.get(chunk_id), semantic_rank.get(chunk_id)) if rank is not None
        )
        fused.append((item, min(1.0, (k / 2.0) * rank_sum)))
    return fused


def _chroma_search(query: str, items: list[dict[str, Any]], top_k: int) -> list[tuple[dict[str, Any], float]]:
    by_id = {item["chunk_id"]: item for item in items}
    ids = list(by_id)
    _chroma_index_items(items)
    collection = _chroma_collection()
    where = {"source_id": {"$in": list({item["document"]["id"] for item in items})}}
    result = collection.query(
        query_texts=[query],
        n_results=min(max(top_k * 4, top_k), len(ids)),
        where=where,
        include=["distances"],
    )
    scored = []
    for item_id, distance in zip(result["ids"][0], result["distances"][0], strict=True):
        # Chroma's default distance is squared L2. Convert to a bounded similarity for a configurable threshold.
        scored.append((by_id[item_id], max(0.0, 1.0 - float(distance) / 2.0)))
    return scored


def index_source(source_id: str) -> dict[str, int | str]:
    """Embed and index the current approved version of one source when Chroma is enabled."""
    settings = get_settings()
    items = [item for item in _chunks() if item["document"]["id"] == source_id]
    if settings.rag_vector_backend == "lexical":
        return {"backend": "lexical", "chunks": len(items)}
    if not items:
        raise ValueError("No approved chunks are available for this source")
    _chroma_index_items(items)
    return {"backend": "chroma", "chunks": len(items)}


@lru_cache(maxsize=1)
def _chroma_collection():
    settings = get_settings()
    try:
        import chromadb
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
    except ImportError as exc:
        raise RuntimeError("RAG_VECTOR_BACKEND=chroma requires requirements-rag.txt") from exc
    embedding = SentenceTransformerEmbeddingFunction(model_name=settings.rag_embedding_model)
    client = chromadb.PersistentClient(path=str(settings.rag_chroma_path))
    return client.get_or_create_collection("healthwise_knowledge_v1", embedding_function=embedding)


def _chroma_index_items(items: list[dict[str, Any]]) -> None:
    collection = _chroma_collection()
    source_ids = list({item["document"]["id"] for item in items})
    collection.delete(where={"source_id": {"$in": source_ids}})
    collection.upsert(
        ids=[item["chunk_id"] for item in items],
        documents=[item["text"] for item in items],
        metadatas=[_chroma_metadata(item) for item in items],
    )


def _chroma_metadata(item: dict[str, Any]) -> dict[str, str | int | bool]:
    document, registry = item["document"], item["registry"]
    return {
        "source_id": document["id"],
        "title": document["title"],
        "source_name": document["source_name"],
        "publisher": registry.get("publisher", document.get("publisher", document["source_name"])),
        "source_url": document["source_url"],
        "category": document["category"],
        "publication_date": document.get("publication_date") or "",
        "updated_date": document.get("updated_date") or document.get("reviewed_at") or "",
        "retrieved_at": document.get("retrieved_at") or "",
        "content_hash": document.get("content_hash") or "",
        "document_version": int(document.get("version", 1)),
        "permissions_verified": True,
        "permission_basis": registry.get("permission_basis", ""),
        "chunk_index": int(item["index"]),
    }
