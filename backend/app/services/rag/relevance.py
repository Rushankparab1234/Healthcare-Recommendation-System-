"""Deterministic source-level relevance and claim-intent screening.

This is a conservative routing heuristic, not a semantic entailment model.
The detailed dimensions are returned for auditability rather than hidden as one
opaque score.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any
from urllib.parse import urlparse

from app.services.rag.medical_domain import MEDICAL_TAXONOMY, analyze_medical_query

POPULATION_TERMS = {
    "infants": ("infant", "infants", "newborn", "newborns", "baby", "babies", "neonate"),
    "young_children": ("young children", "toddler", "under four", "under 4"),
    "children_adolescents": ("child", "children", "pediatric", "paediatric", "teen", "adolescent"),
    "adults": ("adult", "adults", "grown-up"),
    "older_adults": ("older adult", "elderly", "geriatric", "aged 65"),
    "pregnancy_postpartum": ("pregnan", "pregnancy", "prenatal", "postpartum"),
    "sex_specific": ("woman", "women", "menstrual", "menstruation"),
}
INTENT_CUES = {
    "symptoms": ("symptom", "signs include", "can include", "may include", "experience"),
    "causes": ("cause", "caused by", "due to", "result from", "because of", "may lead to"),
    "risk_factors": ("risk factor", "more likely", "increases the risk", "risk of developing"),
    "prevention": ("prevent", "prevention", "reduce the risk", "lower the risk", "avoid developing"),
    "general_management": (
        "manage",
        "management",
        "monitoring",
        "living with",
        "day-to-day",
        "home care",
        "self-care",
        "deal with",
        "cope with",
        "lifestyle changes",
        "feel much better",
        "ways to relax",
    ),
    "self_care_education": (
        "self-care",
        "self care",
        "at home",
        "home care",
        "rest",
        "drink fluids",
        "avoid triggers",
        "help ease",
        "help relieve",
        "try to",
        "lifestyle changes",
        "ways to relax",
        "learning ways to relax",
        "feel much better",
        "pain relievers",
    ),
    "diagnosis_education": ("diagnos", "test for", "examination", "blood test", "imaging", "screening test"),
    "treatment_education": ("treatment", "treated", "therapy", "treatment options", "care options"),
    "complications": ("complication", "complications", "long-term effect"),
    "prognosis_general_information": ("is a condition", "is a disease", "refers to", "means that", "overview"),
    "screening_tests": ("screening", "test", "scan", "diagnostic procedure"),
    "medication_education": ("medication", "medicine", "drug", "side effect", "dosage"),
    "lifestyle_guidance": ("nutrition", "diet", "exercise", "physical activity", "sleep", "hydration"),
    "emergency_warning_signs": (
        "emergency",
        "red flag",
        "danger sign",
        "warning sign",
        "urgent",
        "right away",
        "immediately",
        "seek medical",
        "needs urgent medical care",
        "medical help right away",
    ),
    "disease_comparison": ("difference", "compared with", "whereas", "unlike"),
    "follow_up_context": (),
    "general_wellness": ("healthy living", "wellness", "healthy eating", "physical activity"),
}


def classify_statement_intents(statement: str) -> tuple[str, ...]:
    text = statement.casefold()
    return tuple(name for name, cues in INTENT_CUES.items() if any(cue in text for cue in cues))


def _known_topic_aliases(topic: str | None) -> set[str]:
    if not topic:
        return set()
    aliases = {topic.casefold()}
    for topics in MEDICAL_TAXONOMY.values():
        if topic in topics:
            aliases.update(alias.casefold() for alias in topics[topic])
    return aliases


def _population(question: str, title: str, text: str, metadata: dict[str, Any]) -> tuple[bool, str, str]:
    query_populations = {
        name
        for name, terms in POPULATION_TERMS.items()
        if any(re.search(rf"\b{re.escape(term)}\b", question.casefold()) for term in terms)
    }
    applies = set(metadata.get("applies_to", []))
    mentions = set(metadata.get("population_mentions", []))
    caveats = set(metadata.get("caveats_for", []))
    confidence = str(metadata.get("population_scope_confidence", ""))
    review_status = str(metadata.get("population_review_status", ""))
    if not applies:
        # Compatibility for pre-structured approved documents. Do not interpret
        # population words inside their record-level scope as a restriction.
        declared = str(metadata.get("population_applicability", "")).casefold()
        legacy_groups = {name for name in POPULATION_TERMS if name in declared}
        if legacy_groups:
            applies = legacy_groups
            confidence = "medium"
        else:
            title_groups = {
                name
                for name, terms in POPULATION_TERMS.items()
                if any(re.search(rf"\b{re.escape(term)}\b", title.casefold()) for term in terms)
            }
            applies = title_groups or {"general"}
            confidence = "medium"
    if "unknown" in applies or confidence == "low" or review_status == "needs_human_review":
        return False, "population_uncertain", "Passage population applicability is unresolved; excluded pending review."
    specific_applies = applies - {"general"}
    if not query_populations and specific_applies:
        return (
            False,
            "unspecified_general_population",
            f"Passage is scoped to {sorted(specific_applies)} and the query did not specify that population.",
        )
    if query_populations and specific_applies and not (query_populations & specific_applies):
        return (
            False,
            "population_mismatch",
            f"Query population {sorted(query_populations)} does not match passage "
            f"applicability {sorted(specific_applies)}.",
        )
    # A population-specific question needs wording that actually addresses that
    # population. Generic advice can still be used, but cannot stand in for
    # pregnancy or sex-specific evidence.
    specialized_query = query_populations & {"pregnancy_postpartum", "sex_specific"}
    addressed = mentions | caveats | specific_applies
    missing_specialized = specialized_query - addressed
    if missing_specialized:
        return (
            False,
            "population_not_addressed",
            f"Passage does not address requested population detail {sorted(missing_specialized)}.",
        )
    return (
        True,
        "matched_population_or_general",
        "Passage applicability matches; mentions and caveats remain separately recorded.",
    )


@dataclass(frozen=True)
class RelevanceDecision:
    accepted: bool
    score: float
    dimensions: dict[str, Any]
    reasons: tuple[str, ...]
    supported_intents: tuple[str, ...]
    rejected_intents: tuple[str, ...]
    validation_limit: str = "Lexical and metadata screening only; not semantic entailment or clinical validation."

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_source_relevance(
    question: str,
    *,
    title: str,
    text: str,
    category: str = "",
    source_name: str = "",
    publisher: str = "",
    source_url: str = "",
    updated_date: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> RelevanceDecision:
    metadata = metadata or {}
    analysis = analyze_medical_query(question)
    title_norm = " ".join(title.casefold().split())
    body = f"{title} {text}".casefold()
    query_norm = " ".join(re.findall(r"[a-z0-9]+", question.casefold()))
    normalized_title = " ".join(re.findall(r"[a-z0-9]+", title_norm))
    exact_title_in_query = bool(normalized_title and re.search(rf"\b{re.escape(normalized_title)}\b", query_norm))
    aliases = _known_topic_aliases(analysis.topic)
    alias_match = sorted(alias for alias in aliases if alias and alias in title_norm)
    related_aliases = (
        set().union(*(_known_topic_aliases(item) for item in analysis.related_entities))
        if analysis.related_entities
        else set()
    )
    related_match = sorted(alias for alias in related_aliases if alias and alias in title_norm)
    general_question = (
        analysis.category == "general_preventive"
        or "general_wellness" in analysis.intents
        or any(term in question.casefold() for term in ("general wellness", "healthy living", "overall health"))
    )
    wellness_title_match = general_question and any(
        term in title_norm
        for term in (
            "healthy living",
            "physical activity",
            "exercise",
            "healthy eating",
            "nutrition",
            "sleep",
            "tobacco",
            "smoking",
            "alcohol",
            "preventive",
            "screening",
        )
    )
    topic_match = bool(
        alias_match
        or exact_title_in_query
        or related_match
        or wellness_title_match
        or (general_question and category.casefold() in {"wellness", "nutrition and wellness", "prevention"})
    )
    head_injury_match = any(
        term in question.casefold()
        for term in ("head injury", "head trauma", "hit my head", "blow to the head", "concussion")
    ) and any(term in title_norm for term in ("head injury", "concussion"))
    topic_match = topic_match or head_injury_match

    population_ok, population_status, population_reason = _population(question, title, text, metadata)
    requested = tuple(i for i in analysis.intents if i != "follow_up_context")
    supported = tuple(i for i in requested if any(cue in body for cue in INTENT_CUES.get(i, ())))
    unsupported = tuple(i for i in requested if i not in supported)
    topic_context_terms = {
        word for word in re.findall(r"[a-z0-9]+", (analysis.topic or "").casefold()) if len(word) > 3
    }
    context_matches = sorted(term for term in topic_context_terms if term in body)
    context_match = bool(context_matches or alias_match or related_match or exact_title_in_query)
    parsed = urlparse(source_url)
    url_ok = parsed.scheme == "https" and bool(parsed.hostname)
    publisher_norm = f"{source_name} {publisher}".casefold()
    quality = (
        1.0
        if any(
            term in publisher_norm
            for term in (
                "national library of medicine",
                "medlineplus",
                "cdc",
                "world health organization",
                "nhs",
                "national cancer institute",
                "nih",
                "indian council of medical research",
                "icmr",
            )
        )
        else 0.7
    )
    freshness_state = "date_unavailable"
    freshness_score = 0.7
    if updated_date:
        try:
            updated = date.fromisoformat(updated_date[:10])
            age_days = max(0, (date.today() - updated).days)
            freshness_state = "fresh" if age_days <= 1095 else "older_than_3_years"
            freshness_score = 1.0 if age_days <= 1095 else 0.45
        except ValueError:
            freshness_state = "unparsed_date"
    score = round(
        0.36 * float(topic_match)
        + 0.22 * float(population_ok)
        + 0.18 * (len(supported) / max(1, len(requested)))
        + 0.12 * float(context_match)
        + 0.07 * quality
        + 0.05 * freshness_score,
        4,
    )
    reasons = []
    topic_reason = (
        f"matched title via "
        f"{', '.join(alias_match or related_match) if alias_match or related_match else 'exact source title in query'}"
        if topic_match
        else "did not match the source title"
    )
    reasons.append(f"Topic {topic_reason}.")
    reasons.append(population_reason)
    supported_summary = ", ".join(supported) if supported else "no requested intent found in retrieved text"
    reasons.append(f"Intent support in source: {supported_summary}.")
    reasons.append(f"Source quality heuristic: {quality:.2f}; freshness: {freshness_state}.")
    accepted = bool(topic_match and population_ok and url_ok and quality >= 0.7)
    return RelevanceDecision(
        accepted=accepted,
        score=score if accepted else 0.0,
        dimensions={
            "topic_match": topic_match,
            "topic_title_matches": alias_match or related_match,
            "intent_support": {"requested": requested, "supported": supported, "unsupported": unsupported},
            "population": {
                "status": population_status,
                "query": sorted({n for n, ts in POPULATION_TERMS.items() if any(t in question.casefold() for t in ts)}),
                "source": sorted(metadata.get("applies_to", [])),
                "mentions": sorted(metadata.get("population_mentions", [])),
                "caveats_for": sorted(metadata.get("caveats_for", [])),
                "confidence": metadata.get("population_scope_confidence", "legacy_or_unspecified"),
                "review_status": metadata.get("population_review_status", "legacy_or_unspecified"),
            },
            "context_match": {"matched_terms": context_matches},
            "source_quality": {"score": quality, "https": url_ok},
            "freshness": {"status": freshness_state, "updated_date": updated_date},
        },
        reasons=tuple(reasons),
        supported_intents=supported,
        rejected_intents=unsupported,
    )
