"""Bounded, deterministic context resolution for assistant follow-up turns."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from app.services.rag.medical_domain import MEDICAL_TAXONOMY, analyze_medical_query
from app.services.rag.retrieval import classify_query

FOLLOW_UP_CUES = re.compile(
    r"\b(?:it|its|that|those|them|this|these|also|too|as well|food|eat|complications?|symptoms?|"
    r"recover|doctor|clinician|care|urgent|manage\w*|explain|elaborate|source|reference|citation|"
    r"what about|when should|what if|how about|tell me more|say more)\b",
    re.I,
)
ADDITION_CUES = re.compile(r"\b(?:also|too|as well|what if i have|what if i also|along with)\b", re.I)
CORRECTION_CUES = re.compile(r"\b(?:actually|correction|i meant|i don't have|i do not have|that was wrong)\b", re.I)
POPULATION_CUES = {
    "infant": re.compile(r"\b(?:infant|newborn|baby|neonate)\b", re.I),
    "child": re.compile(r"\b(?:child|children|pediatric|paediatric|toddler)\b", re.I),
    "pregnancy": re.compile(r"\b(?:pregnan\w*|prenatal|postpartum)\b", re.I),
    "older_adult": re.compile(r"\b(?:older adult|elderly|geriatric)\b", re.I),
    "adult": re.compile(r"\b(?:adult|adults)\b", re.I),
}


@dataclass(frozen=True)
class ContextResolution:
    retrieval_question: str
    resolved: bool
    classification: str
    topic: str | None
    topics: tuple[str, ...]
    intents: tuple[str, ...]
    context: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_follow_up(
    question: str,
    context: dict[str, Any] | None,
    *,
    recent_messages: list[dict[str, Any]] | None = None,
) -> ContextResolution:
    """Resolve a short turn against structured context without carrying old claims forward."""
    context = context or {}
    recent_messages = recent_messages or []
    analysis = analyze_medical_query(question)
    classified_topic = classify_query(question)
    current_topic = (
        classified_topic
        if classified_topic not in {"unsupported", "wellness", "nutrition", "exercise", "sleep", "prevention"}
        else analysis.topic
    )
    if current_topic in {"unsupported", "wellness", "nutrition", "exercise", "sleep", "prevention"}:
        current_topic = None
    prior_topic = context.get("topic")
    prior_topics = [str(item) for item in context.get("topics", []) if isinstance(item, str)]
    if isinstance(prior_topic, str):
        prior_topic = prior_topic.replace(" ", "_")
    prior_topics = [item.replace(" ", "_") for item in prior_topics]
    if not prior_topic:
        for message in reversed(recent_messages):
            if message.get("role") != "user" or not message.get("content"):
                continue
            previous_analysis = analyze_medical_query(str(message["content"]))
            if previous_analysis.topic:
                prior_topic = previous_analysis.topic.replace(" ", "_")
                prior_topics = list(
                    dict.fromkeys(
                        [
                            item.replace(" ", "_")
                            for item in (previous_analysis.topic, *previous_analysis.related_entities)
                        ]
                    )
                )
                break
    if prior_topic and prior_topic not in prior_topics:
        prior_topics.insert(0, str(prior_topic))
    mentioned_topics = list(
        dict.fromkeys([item.replace(" ", "_") for item in (analysis.topic, *analysis.related_entities) if item])
    )
    topic_categories = {
        topic.replace(" ", "_"): category
        for category, topics_by_name in MEDICAL_TAXONOMY.items()
        for topic in topics_by_name
    }

    explicit_change = bool(current_topic and prior_topic and current_topic != prior_topic)
    additional = bool(explicit_change and ADDITION_CUES.search(question))
    follow_up = bool(prior_topic and FOLLOW_UP_CUES.search(question))
    prior_intents = set(context.get("current_intent", []))
    current_intents = set(analysis.intents)
    repeats_prior_intent = bool(current_intents and current_intents.issubset(prior_intents))
    if explicit_change and not additional:
        classification = "topic_change"
        resolved = False
        topic = current_topic
        topics = mentioned_topics or [current_topic]
        retrieval_question = question
    elif prior_topic and current_topic == prior_topic and repeats_prior_intent and not CORRECTION_CUES.search(question):
        classification = "rephrased_question"
        resolved = True
        topic = str(prior_topic)
        topics = list(dict.fromkeys([*prior_topics, *mentioned_topics]))[:8]
        retrieval_question = question
    elif prior_topic and current_topic == prior_topic and not CORRECTION_CUES.search(question):
        classification = "same_topic_new_question"
        resolved = False
        topic = str(prior_topic)
        topics = prior_topics[:8]
        retrieval_question = question
    elif prior_topic and (follow_up or additional) and not CORRECTION_CUES.search(question):
        classification = (
            "additional_symptom"
            if additional
            else "rephrased_question"
            if repeats_prior_intent
            else "continuation"
        )
        resolved = True
        topic = str(prior_topic)
        new_topics = list(
            dict.fromkeys(
                [*prior_topics, *(mentioned_topics if additional else ([current_topic] if current_topic else []))]
            )
        )
        topics = new_topics[:8]
        if additional and current_topic:
            display_topic = str(prior_topic).replace("_", " ")
            display_new_topic = str(current_topic).replace("_", " ")
            retrieval_question = (
                f"{question} Existing context: {display_topic}; additionally reported: {display_new_topic}."
            )
        else:
            if current_topic == prior_topic:
                retrieval_question = question
            else:
                display_topic = str(prior_topic).replace("_", " ")
                retrieval_question = f"{question} The earlier topic is {display_topic}."
    elif prior_topic and not current_topic and not analysis.clarification_needed:
        classification = "ambiguous"
        resolved = False
        topic = str(prior_topic)
        topics = prior_topics[:8]
        retrieval_question = question
    else:
        classification = "new_topic" if current_topic else "unresolved"
        resolved = False
        topic = current_topic
        topics = [current_topic] if current_topic else []
        retrieval_question = question

    population = context.get("population")
    for name, pattern in POPULATION_CUES.items():
        if pattern.search(question):
            population = name
            break
    if CORRECTION_CUES.search(question):
        # Corrections replace prior context signals; they never imply a new diagnosis.
        negated_topic = bool(
            current_topic
            and re.search(
                rf"\b(?:don't|do not|didn't|did not|no|without)\s+(?:have\s+)?(?:a\s+)?{re.escape(current_topic)}\b",
                question,
                re.I,
            )
        )
        topics = (
            [item for item in prior_topics if item != current_topic]
            if negated_topic
            else (mentioned_topics or ([current_topic] if current_topic else []))
        )
        topic = current_topic
        if negated_topic and prior_topic:
            topic = str(prior_topic)
        resolved = bool(current_topic or prior_topic)
        classification = "correction"
        retrieval_question = question

    updated = {
        "topic": topic,
        "topics": list(dict.fromkeys(topics))[:8],
        "mentioned_conditions": list(context.get("mentioned_conditions", []))[:8],
        "mentioned_symptoms": list(context.get("mentioned_symptoms", []))[:12],
        "population": population,
        "relevant_user_context": list(context.get("relevant_user_context", []))[-8:],
        "previous_source_ids": list(context.get("previous_source_ids", []))[-12:],
        "current_intent": list(analysis.intents),
        "unresolved_questions": list(context.get("unresolved_questions", []))[:5],
        "resolution": classification,
        "recent_message_refs": [
            {"turn_index": item.get("turn_index"), "role": item.get("role")} for item in recent_messages[-12:]
        ],
    }
    all_topics = mentioned_topics or ([current_topic] if current_topic else [])
    for entity in all_topics:
        if topic_categories.get(entity) not in {"symptoms", "general_preventive"}:
            conditions = list(updated["mentioned_conditions"])
            if entity not in conditions:
                conditions.append(entity)
            updated["mentioned_conditions"] = conditions[-8:]
        if topic_categories.get(entity) == "symptoms":
            symptoms = list(updated["mentioned_symptoms"])
            if entity not in symptoms:
                symptoms.append(entity)
            updated["mentioned_symptoms"] = symptoms[-12:]
    if current_topic and analysis.category not in {"symptoms", "general_preventive"}:
        conditions = list(updated["mentioned_conditions"])
        if current_topic not in conditions:
            conditions.append(current_topic)
        updated["mentioned_conditions"] = conditions[-8:]
    if current_topic and analysis.category == "symptoms":
        symptoms = list(updated["mentioned_symptoms"])
        if current_topic not in symptoms:
            symptoms.append(current_topic)
        updated["mentioned_symptoms"] = symptoms[-12:]
    context_details = list(updated["relevant_user_context"])
    duration = re.search(
        r"\b(?:since|for)\s+(?:this\s+)?(?:morning|afternoon|evening|night|\d+\s+(?:day|week|month)s?)\b",
        question,
        re.I,
    )
    severity = re.search(r"\b(?:mild|moderate|severe|worsening|getting worse)\b", question, re.I)
    for label, match in (("duration", duration), ("severity", severity)):
        if match:
            detail = f"{label}: {match.group(0).casefold()}"
            context_details = [item for item in context_details if not str(item).startswith(f"{label}:")]
            context_details.append(detail)
    updated["relevant_user_context"] = context_details[-8:]
    return ContextResolution(
        retrieval_question=retrieval_question,
        resolved=resolved,
        classification=classification,
        topic=topic,
        topics=tuple(updated["topics"]),
        intents=tuple(analysis.intents),
        context=updated,
    )


def update_context_from_answer(
    context: dict[str, Any], *, source_ids: list[str], follow_up_questions: list[str]
) -> dict[str, Any]:
    updated = dict(context)
    previous_sources = list(updated.get("previous_source_ids", []))
    updated["previous_source_ids"] = list(dict.fromkeys([*previous_sources, *source_ids]))[-12:]
    updated["unresolved_questions"] = follow_up_questions[:5]
    return updated
