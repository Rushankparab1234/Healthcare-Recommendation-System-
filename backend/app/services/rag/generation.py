from __future__ import annotations

import json
import re
from difflib import SequenceMatcher

from app.services.rag.medical_domain import analyze_medical_query
from app.services.rag.relevance import classify_statement_intents
from app.services.rag.retrieval import (
    classify_condition_context,
    classify_query,
    classify_question_intents,
    has_head_injury_context,
    has_migraine_context,
    tokens,
)
from app.services.rag.schemas import AnswerSection, EvidenceStatement, GroundedAnswer, RetrievedChunk

CAUSE_CUES = ("cause", "caused by", "due to", "result from", "reason for")
SYMPTOM_TOPICS = {"abdominal_pain", "cough", "headache", "chest_pain", "fever", "sore_throat", "back_pain"}
SELF_CARE_CUES = (
    "self-care",
    "self care",
    "home care",
    "lifestyle changes",
    "ways to relax",
    "learning ways to relax",
    "feel much better",
    "to help ease",
    "help ease",
    "ease the pain",
    "try to",
    "at home",
    "home treatment",
    "drink water",
    "rest",
    "avoid",
    "quiet room",
    "dark room",
    "cold compress",
    "physical activity",
    "regular exercise",
    "balanced diet",
    "healthy eating",
    "good sleep",
    "enough sleep",
    "avoid tobacco",
    "quit smoking",
    "limit alcohol",
    "preventive care",
    "regular checkups",
    "relax",
    "hydration",
    "hydrated",
    "drink fluids",
    "lie down",
    "avoid bright",
    "take breaks",
    "compress",
    "healthy foods",
    "vaccines",
    "screening tests",
    "quit date",
    "quitting plan",
    "drinking less",
    "in moderation",
    "manage your diabetes",
    "steps to manage your diabetes",
)
WARNING_CUES = (
    "emergency",
    "red flag",
    "danger sign",
    "urgent",
    "immediately",
    "immediate",
    "seek medical",
    "medical care",
    "care right away",
    "right away",
    "get medical help",
    "warning sign",
)
PROFESSIONAL_CARE_CUES = (
    "call your health care provider",
    "call your healthcare provider",
    "let your health care provider know",
    "let your healthcare provider know",
    "call your doctor",
    "contact your doctor",
    "see your doctor",
)

SECTION_LABELS = {
    "prognosis_general_information": ("condition_overview", "Condition overview"),
    "symptoms": ("symptoms", "Symptoms"),
    "causes": ("possible_causes", "Possible causes described by sources"),
    "risk_factors": ("risk_factors", "Risk factors"),
    "prevention": ("prevention", "Prevention"),
    "general_management": ("general_management", "General management information"),
    "self_care_education": ("self_care", "General self-care information"),
    "diagnosis_education": ("diagnosis_tests", "Diagnosis and tests"),
    "treatment_education": ("treatment_education", "Treatment information"),
    "medication_education": ("medication_information", "Medication information"),
    "complications": ("complications", "Complications"),
    "emergency_warning_signs": ("warning_signs", "Warning signs"),
    "screening_tests": ("screening_tests", "Screening and tests"),
    "disease_comparison": ("comparison", "Comparison"),
    "general_wellness": ("general_wellness", "General wellness"),
}


def _sentences(source: RetrievedChunk) -> list[str]:
    result = []
    for paragraph in re.split(r"\n\s*\n", source.text):
        for raw in re.split(r"(?<=[.!?])\s+|\n", paragraph):
            sentence = re.sub(r"^\s*[\u2022*]\s*", "", raw).strip()
            if len(sentence) >= 20 and not sentence.endswith("?") and re.search(r"[.!?][\"')\]]?$", sentence):
                result.append(sentence)
    return result


def _is_warning(sentence: str) -> bool:
    normalized = sentence.casefold()
    return (
        any(cue in normalized for cue in WARNING_CUES)
        or bool(re.search(r"\b(?:sudden(?:ly)? (?:and )?severe|severe(?:ly)? sudden) headache\b", normalized))
        or bool(
            re.search(
                r"\b(?:call|contact|see|seek|go to) (?:your|a|the) "
                r"(?:doctor|health ?care provider|health professional|medical care|emergency services)",
                normalized,
            )
        )
    )


def _is_self_care(sentence: str) -> bool:
    normalized = sentence.casefold()
    if any(cue in normalized for cue in ("you are more likely", "more likely to", "risk factor")):
        return False
    return any(cue in normalized for cue in SELF_CARE_CUES)


def _is_professional_care(sentence: str) -> bool:
    normalized = sentence.casefold()
    return any(cue in normalized for cue in PROFESSIONAL_CARE_CUES)


def _is_cause(sentence: str) -> bool:
    normalized = sentence.casefold()
    if _is_warning(sentence) or re.search(
        r"\b(?:sudden|severe|emergency|stroke|hemorrhag(?:e|ic)|brain bleed)\b", normalized
    ):
        return False
    if re.search(r"\b(?:many|several|different|various) (?:possible )?causes\b", normalized) and not re.search(
        r"\b(?:include|including|such as|for example)\b", normalized
    ):
        return False
    return any(cue in normalized for cue in CAUSE_CUES) or bool(
        re.search(r"\b(?:causes include|may cause|can cause|possible causes include)\b", normalized)
    )


def _near_duplicate(left: str, right: str) -> bool:
    if left == right:
        return True
    left_terms = set(tokens(left))
    right_terms = set(tokens(right))
    if min(len(left_terms), len(right_terms)) >= 6:
        overlap = len(left_terms & right_terms) / max(1, len(left_terms | right_terms))
        if overlap >= 0.82:
            return True
    return min(len(left), len(right)) >= 55 and SequenceMatcher(None, left, right).ratio() >= 0.9


def _without_citation(text: str) -> str:
    return re.sub(r"\s*\[\d+\]\s*$", "", text).strip()


def _dedupe_across_sections(items: list[str], already_present: list[str]) -> list[str]:
    result = []
    for item in items:
        plain = _without_citation(item).casefold()
        if any(_near_duplicate(plain, _without_citation(existing).casefold()) for existing in already_present):
            continue
        result.append(item)
        already_present.append(item)
    return result


def _make_warning_conditional(text: str) -> str:
    """Retain list framing without turning a source's generic sign into a user's symptom."""
    replacements = (
        (r"^(?:you have|you also have|you experience|you develop|you notice)\s+", "If you have "),
        (r"^(?:your|you are)\s+", "If you have "),
    )
    for pattern, replacement in replacements:
        if re.match(pattern, text, flags=re.I):
            return re.sub(pattern, replacement, text, count=1, flags=re.I)
    return text


def _conditionalize_cited_warning(text: str) -> str:
    match = re.search(r"\s*(\[\d+\])$", text)
    if not match:
        return _make_warning_conditional(text)
    return f"{_make_warning_conditional(text[: match.start()].strip())} {match.group(1)}"


def _source_warning_items(source: RetrievedChunk) -> set[str]:
    raw_items = source.metadata.get("warning_signs_items", "[]")
    try:
        items = json.loads(str(raw_items))
    except (TypeError, ValueError):
        return set()
    return {" ".join(str(item).casefold().split()) for item in items if isinstance(item, str)}


def _select_sentences(question: str, sources: list[RetrievedChunk], *, limit: int = 6) -> list[tuple[int, str]]:
    topic = classify_query(question)
    condition_context = classify_condition_context(question)
    result_limit = max(limit, 8) if topic == "wellness" or condition_context.supplement_wellness else limit
    topic_terms = set() if topic == "unsupported" else set(tokens(topic.replace("_", " ")))
    condition_title_terms = {
        "diabetes": set(tokens("diabetes prediabetes")),
        "hypertension": {"hypertension", "high", "blood", "pressure"},
        "asthma": {"asthma"},
    }.get(condition_context.condition, set())
    query_intents = set(classify_question_intents(question))
    personal_symptom = bool(
        re.search(r"\b(?:i have|i feel|my symptoms|my pain|i'm having|i am having)\b", question.casefold())
    )
    query_terms = set(tokens(question))
    medication_query = "medication_education" in query_intents or bool(
        query_terms & {"medicine", "medication", "drug", "dose", "prescription"}
    )
    candidates: list[tuple[float, int, int, str]] = []
    seen: list[str] = []
    for source_index, source in enumerate(sources):
        source_warning_items = _source_warning_items(source)
        source_title_terms = set(tokens(source.title))
        broad_symptom_source = bool(topic_terms & source_title_terms)
        explicitly_requested_source = bool(set(tokens(question)) & source_title_terms)
        for sentence in _sentences(source):
            normalized_sentence = sentence.casefold()
            if "common_causes" in query_intents:
                sentence_intents = set(classify_statement_intents(sentence))
                requested_kinds = {
                    "symptoms": "symptoms",
                    "self_care": "self_care_education",
                    "general_management": "general_management",
                    "warning_signs": "emergency_warning_signs",
                    "prevention": "prevention",
                    "diagnosis_education": "diagnosis_education",
                    "treatment_education": "treatment_education",
                    "medication_education": "medication_education",
                    "risk_factors": "risk_factors",
                    "complications": "complications",
                    "screening_tests": "screening_tests",
                }
                another_requested_intent_matches = any(
                    intent in query_intents and evidence_intent in sentence_intents
                    for intent, evidence_intent in requested_kinds.items()
                )
                warning_evidence_requested = _is_warning(sentence) and (
                    "warning_signs" in query_intents
                    or (topic in SYMPTOM_TOPICS and bool(query_intents & {"common_causes", "self_care", "symptoms"}))
                )
                if not _is_cause(sentence) and not another_requested_intent_matches and not warning_evidence_requested:
                    continue
                # For broad personal symptom questions, prefer the authoritative
                # topic page over disease pages that happen to mention the symptom.
                # Keep condition pages eligible when the user explicitly asks
                # about that condition (for example, "can gluten cause pain?").
                if (
                    topic in SYMPTOM_TOPICS
                    and "common_causes" in query_intents
                    and _is_cause(sentence)
                    and not broad_symptom_source
                    and not explicitly_requested_source
                ):
                    continue
            requested_answer_intents = query_intents & {
                "common_causes",
                "self_care",
                "general_management",
                "treatment_education",
                "prevention",
                "medication_education",
                "symptoms",
                "diagnosis_education",
            }
            sentence_answers_requested_intent = (
                ("common_causes" in query_intents and _is_cause(sentence))
                or ("self_care" in query_intents and _is_self_care(sentence))
                or (
                    "general_management" in query_intents
                    and "general_management" in classify_statement_intents(sentence)
                )
                or (
                    "treatment_education" in query_intents
                    and any(cue in normalized_sentence for cue in ("treatment", "treated", "therapy"))
                )
                or (
                    "prevention" in query_intents
                    and any(cue in normalized_sentence for cue in ("prevent", "prevention", "reduce the risk"))
                )
                or (
                    "medication_education" in query_intents
                    and any(cue in normalized_sentence for cue in ("medicine", "medication", "drug", "side effect"))
                )
                or (
                    "symptoms" in query_intents
                    and any(cue in normalized_sentence for cue in ("symptom", "sign of", "feel like"))
                )
                or (
                    "diagnosis_education" in query_intents
                    and any(cue in normalized_sentence for cue in ("diagnos", "test for", "exam"))
                )
            )
            if requested_answer_intents and not sentence_answers_requested_intent:
                is_source_warning_item = normalized_sentence in source_warning_items
                if not (personal_symptom and (_is_warning(sentence) or is_source_warning_item)):
                    continue
            if condition_context.intent == "prevention" and not any(
                cue in normalized_sentence for cue in ("prevent", "prevention", "prediabetes", "reduce the risk")
            ):
                continue
            if condition_context.intent == "management" and any(
                cue in normalized_sentence
                for cue in (
                    "prevent diabetes",
                    "preventing diabetes",
                    "prevent type 2 diabetes",
                    "reduce the risk of diabetes",
                )
            ):
                continue
            if re.search(r"\bwithout (?:a )?headache\b", question.casefold()) and not re.search(
                r"\bwithout (?:a )?headache\b", normalized_sentence
            ):
                continue
            if topic == "headache":
                if "migraine" in normalized_sentence and not has_migraine_context(question):
                    continue
                if "concussion" in normalized_sentence and not has_head_injury_context(question):
                    continue
                if (
                    "common_causes" in query_intents
                    and not re.search(r"\b(?:stroke|hemorrhag(?:e|ic)|brain bleed)\b", question.casefold())
                    and re.search(r"\b(?:stroke|hemorrhag(?:e|ic)|brain bleed)\b", normalized_sentence)
                ):
                    continue
            if medication_query and re.search(
                r"\b(?:take|start|stop|change|increase|decrease|dose|dosage|tablet|capsule|mg|milligram|prescri(?:be|bed|ption))\b",
                sentence.casefold(),
            ):
                continue
            normalized = " ".join(sentence.casefold().split())
            if any(_near_duplicate(normalized, previous) for previous in seen):
                continue
            seen.append(normalized)
            sentence_terms = set(tokens(sentence))
            topic_overlap = len(topic_terms & sentence_terms)
            source_matches_topic = bool(topic_terms & source_title_terms)
            if topic == "wellness":
                wellness_terms = {
                    "exercise",
                    "activity",
                    "nutrition",
                    "diet",
                    "eating",
                    "sleep",
                    "tobacco",
                    "smoking",
                    "alcohol",
                    "drinking",
                    "drink",
                    "quit",
                    "quitting",
                    "preventive",
                    "screening",
                    "vaccine",
                    "vaccination",
                }
                source_matches_topic = bool(wellness_terms & source_title_terms)
                if not (wellness_terms & sentence_terms):
                    continue
            elif condition_context.condition:
                condition_source = bool(condition_title_terms & source_title_terms)
                supplemental_terms = {
                    "healthy",
                    "nutrition",
                    "diet",
                    "eating",
                    "exercise",
                    "activity",
                    "tobacco",
                    "smoking",
                    "alcohol",
                    "drinking",
                    "vaccine",
                    "quit",
                    "quitting",
                }
                supplemental_source = bool(supplemental_terms & source_title_terms)
                supplemental_sentence = bool(supplemental_terms & sentence_terms)
                if condition_context.supplement_wellness:
                    if not condition_source and not (supplemental_source and supplemental_sentence):
                        continue
                    source_matches_topic = condition_source or (supplemental_source and supplemental_sentence)
                elif not condition_source:
                    continue
                else:
                    source_matches_topic = True
            if (
                topic_terms
                and topic_overlap == 0
                and not source_matches_topic
                and not any(cue in normalized_sentence for cue in WARNING_CUES)
            ):
                continue
            requested_intent_match = ("self_care" in query_intents and _is_self_care(sentence)) or any(
                cue in normalized_sentence
                for name, cues in (
                    ("common_causes", CAUSE_CUES),
                    ("general_management", ("manage", "management", "monitor", "day to day", "living with")),
                    ("prevention", ("prevent", "prevention", "reduce the risk")),
                    ("symptoms", ("symptom", "sign of", "feel like")),
                    ("warning_signs", WARNING_CUES),
                    ("diagnosis_education", ("diagnos", "test for", "exam")),
                    ("treatment_education", ("treatment", "treated", "therapy")),
                    ("medication_education", ("medicine", "medication", "drug", "side effect")),
                )
                if name in query_intents
                for cue in cues
            )
            warning_match = _is_warning(sentence) or normalized_sentence in source_warning_items
            warning_intro = str(source.metadata.get("warning_signs_intro", ""))
            warning_match = warning_match or bool(warning_intro)
            overlap = len(query_terms & sentence_terms) / max(1, len(query_terms))
            # Explicit question intent and topic-specific evidence dominate broad
            # lexical overlap. Source rank and approved provenance are tie-breakers.
            intent_score = float(requested_intent_match)
            if "self_care" in query_intents and warning_match:
                intent_score = max(intent_score, 0.5)
            score = topic_overlap * 0.2 + intent_score * 0.6 + overlap * 0.1
            if condition_title_terms & source_title_terms:
                score += 0.5
            if condition_context.supplement_wellness:
                if condition_title_terms & source_title_terms:
                    score += 0.8
                else:
                    score -= 0.35
            if condition_context.intent == "education" and re.search(
                r"\b(?:is (?:a|an) .{0,45}\b(?:disease|condition)|is a long-term condition)\b",
                normalized_sentence,
            ):
                score += 0.75
            if condition_context.condition == "diabetes" and condition_context.intent == "education":
                title = source.title.casefold()
                type_specific_question = bool(re.search(r"\btype [12]\b", question.casefold()))
                if not type_specific_question and title == "diabetes":
                    score += 0.75
                elif type_specific_question and any(term in title for term in ("type 1", "type 2")):
                    score += 0.5
            if query_intents and not requested_intent_match and not warning_match:
                score -= 0.2
            score += min(0.05, max(0.0, source.score) * 0.05)
            candidates.append((score, topic_overlap, source_index, sentence[:900]))
    candidates.sort(key=lambda candidate: (-candidate[0], -candidate[1], candidate[2], candidate[3]))
    chosen: list[tuple[int, str]] = []
    per_source: dict[int, int] = {}
    condition_specific_count = 0
    for _score, _topic_overlap, source_index, sentence in candidates:
        # Keep safety-relevant passages from the same source available to their
        # structured sections even when they rank below general topic sentences.
        condition_specific = bool(condition_title_terms & set(tokens(sources[source_index].title)))
        if condition_context.supplement_wellness and condition_specific and condition_specific_count >= 4:
            continue
        per_source_limit = 1 if topic == "wellness" or condition_context.supplement_wellness else 6
        if per_source.get(source_index, 0) >= per_source_limit:
            continue
        chosen.append((source_index, sentence))
        per_source[source_index] = per_source.get(source_index, 0) + 1
        if condition_context.supplement_wellness and condition_specific:
            condition_specific_count += 1
        if len(chosen) >= result_limit:
            break
    return chosen


def _section(
    sentences: list[tuple[int, str]],
    citation_number: dict[int, int],
    cues: tuple[str, ...],
    *,
    limit: int = 4,
    excluded: set[str] | None = None,
    predicate=None,
) -> list[str]:
    result = []
    seen: set[str] = set()
    for source_index, sentence in sentences:
        if sentence.casefold() in (excluded or set()):
            continue
        if predicate and not predicate(sentence):
            continue
        if cues and not any(cue in sentence.casefold() for cue in cues):
            continue
        key = sentence.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(f"{sentence} [{citation_number[source_index]}]")
        if len(result) == limit:
            break
    return result


class LocalAnswerProvider:
    """Local evidence selector and template; no model or network access."""

    name = "local_evidence_template"

    def generate(self, question: str, sources: list[RetrievedChunk]) -> GroundedAnswer:
        selected = _select_sentences(question, sources)
        if not selected:
            raise ValueError("Retrieved sources did not contain extractable evidence")
        citation_indices = list(dict.fromkeys(index for index, _sentence in selected))
        citation_number = {source_index: position for position, source_index in enumerate(citation_indices, start=1)}
        citation_ids = [sources[index].source_id for index in citation_indices]
        topic = classify_query(question)
        condition_context = classify_condition_context(question)
        intents = set(classify_question_intents(question))
        personal_symptom = bool(
            re.search(r"\b(?:i have|i feel|my symptoms|my pain|i'm having|i am having)\b", question.casefold())
        )
        show_causes = "common_causes" in intents
        head_injury = topic == "headache" and has_head_injury_context(question)
        show_self_care = bool(intents & {"self_care", "treatment_education"}) and not head_injury
        show_warnings = bool(
            topic in {"abdominal_pain", "cough", "headache", "chest_pain", "fever", "sore_throat", "back_pain"}
            and (personal_symptom or "warning_signs" in intents)
        )
        ordered_intents = classify_question_intents(question)
        primary_intent = ordered_intents[0] if ordered_intents else None
        primary_predicates = {
            "self_care": _is_self_care,
            "treatment_education": lambda sentence: (
                _is_self_care(sentence)
                or any(cue in sentence.casefold() for cue in ("treatment", "treated", "therapy"))
            ),
            "common_causes": _is_cause,
            "general_management": lambda sentence: "general_management" in classify_statement_intents(sentence),
            "warning_signs": _is_warning,
            "prevention": lambda sentence: any(
                cue in sentence.casefold() for cue in ("prevent", "prevention", "reduce the risk")
            ),
            "symptoms": lambda sentence: any(cue in sentence.casefold() for cue in ("symptom", "sign of", "feel like")),
            "diagnosis_education": lambda sentence: any(
                cue in sentence.casefold() for cue in ("diagnos", "test for", "exam")
            ),
            "medication_education": lambda sentence: any(
                cue in sentence.casefold() for cue in ("medicine", "medication", "drug", "side effect")
            ),
        }
        primary_predicate = primary_predicates.get(primary_intent)
        primary_match = next(
            ((index, sentence) for index, sentence in selected if primary_predicate and primary_predicate(sentence)),
            None,
        )
        comparison_matches = []
        if condition_context.condition == "diabetes" and re.search(r"\bdifference\b", question.casefold()):
            for diabetes_type in ("type 1", "type 2"):
                match = next(
                    (
                        (index, sentence)
                        for index, sentence in selected
                        if diabetes_type in sources[index].title.casefold() and diabetes_type in sentence.casefold()
                    ),
                    None,
                )
                if match:
                    comparison_matches.append(match)
        if primary_intent == "self_care" and primary_match is None:
            condition_evidence = next(
                (
                    (index, sentence)
                    for index, sentence in selected
                    if condition_context.condition and condition_context.condition in sources[index].title.casefold()
                ),
                None,
            )
            if condition_evidence and not condition_context.supplement_wellness:
                primary_match = condition_evidence
            answer_has_source = bool(condition_evidence and not condition_context.supplement_wellness)
        elif primary_intent == "warning_signs" and primary_match:
            answer_has_source = True
        elif primary_intent and primary_predicate:
            answer_has_source = primary_match is not None
        else:
            answer_has_source = True
        section_intent = primary_intent in {
            "self_care",
            "general_management",
            "warning_signs",
            "common_causes",
        }
        answer_source_indices: list[int] = []
        answer_sentence = ""
        if len(comparison_matches) == 2:
            answer_source_indices = list(dict.fromkeys(index for index, _sentence in comparison_matches))
            answer_sentence = " ".join(sentence for _index, sentence in comparison_matches)
            answer_text = " ".join(
                f"{label}: {sentence} [{citation_number[index]}]"
                for label, (index, sentence) in zip(
                    ("Type 1 diabetes", "Type 2 diabetes"), comparison_matches, strict=True
                )
            )
            answer_has_source = True
        elif section_intent and answer_has_source:
            if primary_match:
                # Keep the source that supports the requested lead intent first
                # when later supplementary sections also cite other sources.
                answer_source_indices = [primary_match[0]]
            lead_ins = {
                "self_care": (
                    "For general health, the sources describe these habits:"
                    if topic == "wellness"
                    else (
                        "For day-to-day diabetes management, the sources describe these general measures:"
                        if condition_context.condition == "diabetes"
                        else "The sources describe these general self-care measures:"
                    )
                ),
                "general_management": "The sources describe these general management measures:",
                "warning_signs": "The source identifies these warning signs:",
                "common_causes": "The source describes these possible causes (not ranked):",
            }
            answer_text = lead_ins[primary_intent]
            answer_has_source = False
        elif answer_has_source:
            answer_source_index, answer_sentence = primary_match or selected[0]
            answer_source_indices = [answer_source_index]
            answer_text = f"{answer_sentence} [{citation_number[answer_source_index]}]"
        else:
            missing_detail = {
                "self_care": "self-care steps",
                "general_management": "general management information",
                "treatment_education": "treatment details",
                "common_causes": "specific possible causes",
                "warning_signs": "specific warning-sign details",
                "prevention": "prevention information",
                "symptoms": "symptom details",
                "diagnosis_education": "diagnosis information",
                "medication_education": "medication information",
            }.get(primary_intent, "specific details")
            answer_text = f"The retrieved sources do not provide {missing_detail} for this question."
        excluded = {answer_sentence.casefold()} if answer_has_source and answer_sentence else set()
        common_causes = (
            _section(selected, citation_number, CAUSE_CUES, excluded=excluded, predicate=_is_cause)
            if show_causes
            else []
        )
        already_present = [answer_sentence] if answer_has_source and answer_sentence else []
        common_causes = _dedupe_across_sections(common_causes, already_present)
        self_care = (
            _section(
                selected,
                citation_number,
                SELF_CARE_CUES,
                limit=8 if topic == "wellness" or condition_context.supplement_wellness else 4,
                excluded=excluded,
                predicate=_is_self_care,
            )
            if show_self_care
            else []
        )
        self_care = _dedupe_across_sections(self_care, already_present)
        warning_signs = []
        if show_warnings:
            warning_candidates = [
                (index, sentence)
                for index, sentence in selected
                if sentence.casefold() in _source_warning_items(sources[index])
                or (_is_warning(sentence) and not _is_professional_care(sentence))
            ]
            warning_signs = _section(warning_candidates, citation_number, (), excluded=excluded)
            warning_signs = [_conditionalize_cited_warning(item) for item in warning_signs]
            warning_signs = _dedupe_across_sections(warning_signs, already_present)
        warning_signs_intro = next(
            (
                str(sources[index].metadata.get("warning_signs_intro", ""))
                for index, sentence in selected
                if sources[index].metadata.get("warning_signs_intro")
                and sentence.casefold() in _source_warning_items(sources[index])
            ),
            "The source identifies these warning signs:" if warning_signs else "",
        )
        medical_analysis = analyze_medical_query(question)
        requested_intents = set(medical_analysis.intents)
        legacy_intent_map = {
            "common_causes": "causes",
            "self_care": "self_care_education",
            "warning_signs": "emergency_warning_signs",
        }
        requested_intents.update(
            legacy_intent_map.get(intent, intent) for intent in classify_question_intents(question)
        )
        if personal_symptom and topic in {
            "abdominal_pain",
            "cough",
            "headache",
            "chest_pain",
            "fever",
            "sore_throat",
            "back_pain",
        }:
            requested_intents.add("emergency_warning_signs")
        statement_intents = {
            (source_index, sentence): (
                set(classify_statement_intents(sentence))
                | (
                    {"emergency_warning_signs"}
                    if sentence.casefold() in _source_warning_items(sources[source_index])
                    else set()
                )
            )
            for source_index, sentence in selected
        }
        injury_care = next(
            (
                (source_index, sentence)
                for source_index, sentence in selected
                if head_injury
                and _is_warning(sentence)
                and any(term in sentence.casefold() for term in ("blow to the head", "head injury", "hit the head"))
            ),
            None,
        )
        source_care = next(
            ((source_index, sentence) for source_index, sentence in selected if _is_professional_care(sentence)),
            None,
        )
        old_number_to_index = {number: index for index, number in citation_number.items()}
        used_indices = list(answer_source_indices)
        generic_section_candidates = []
        for source_index, sentence in selected:
            matched = statement_intents[(source_index, sentence)] & requested_intents
            if matched:
                generic_section_candidates.append((source_index, sentence, matched))
                if source_index not in used_indices:
                    used_indices.append(source_index)
        for item in (*common_causes, *self_care, *warning_signs):
            for number in re.findall(r"\[(\d+)\]", item):
                source_index = old_number_to_index.get(int(number))
                if source_index is not None and source_index not in used_indices:
                    used_indices.append(source_index)
        if injury_care and injury_care[0] not in used_indices:
            used_indices.append(injury_care[0])
        if source_care and source_care[0] not in used_indices:
            used_indices.append(source_care[0])
        compact_numbers = {index: number for number, index in enumerate(used_indices, start=1)}

        def renumber(text: str) -> str:
            return re.sub(
                r"\[(\d+)\]",
                lambda match: f"[{compact_numbers[old_number_to_index[int(match.group(1))]]}]",
                text,
            )

        answer_text = renumber(answer_text)
        common_causes = [renumber(item) for item in common_causes]
        self_care = [renumber(item) for item in self_care]
        warning_signs = [renumber(item) for item in warning_signs]
        if primary_intent == "warning_signs":
            answer_text = warning_signs_intro or answer_text
            warning_signs_intro = ""
        injury_warning_is_listed = bool(
            injury_care
            and any(
                _near_duplicate(injury_care[1].casefold(), re.sub(r"\s*\[\d+\]$", "", item).casefold())
                for item in warning_signs
            )
        )
        care_evidence = source_care or (injury_care if not injury_warning_is_listed else None)
        if care_evidence:
            professional_care = f"{care_evidence[1]} [{compact_numbers[care_evidence[0]]}]"
        else:
            professional_care = ""
        citation_ids = [sources[index].source_id for index in used_indices]
        follow_up_questions = _follow_up_questions(question, topic) if personal_symptom else []
        sections_by_key: dict[str, AnswerSection] = {}
        validation_decisions: list[dict[str, object]] = []
        section_evidence_seen: list[str] = []

        def add_section_statement(intent_name: str, source_index: int, text: str) -> None:
            config = SECTION_LABELS.get(intent_name)
            if config is None or source_index not in compact_numbers:
                return
            if any(_near_duplicate(text.casefold(), previous.casefold()) for previous in section_evidence_seen):
                return
            key, title = config
            section = sections_by_key.setdefault(key, AnswerSection(key=key, title=title))
            citation_id = sources[source_index].source_id
            passage_id = str(sources[source_index].metadata.get("passage_id") or sources[source_index].chunk_id)
            statement_id = f"{passage_id}:{len(section.statements) + 1}"
            statement_text = _make_warning_conditional(text) if intent_name == "emergency_warning_signs" else text
            cited_text = f"{statement_text} [{compact_numbers[source_index]}]"
            section_evidence_seen.append(statement_text)
            section.statements.append(
                EvidenceStatement(
                    id=statement_id,
                    text=cited_text,
                    citation_ids=[citation_id],
                    source_passage_ids=[passage_id],
                    support_status="source_linked_extractive",
                    validation_note=(
                        "Exact source sentence linked to its retrieved passage. This deterministic check "
                        "does not establish semantic entailment."
                    ),
                )
            )
            validation_decisions.append(
                {
                    "statement_id": statement_id,
                    "decision": "accepted_source_linked_extract",
                    "source_id": citation_id,
                    "source_passage_id": passage_id,
                    "intent_match": intent_name,
                    "semantic_entailment": "not_evaluated",
                }
            )

        for source_index, sentence, matched_intents in generic_section_candidates:
            source_assessment = sources[source_index].metadata.get("relevance_decision", {})
            supported = (
                set(source_assessment.get("supported_intents", [])) if isinstance(source_assessment, dict) else set()
            )
            requested = (
                set(source_assessment.get("dimensions", {}).get("intent_support", {}).get("requested", []))
                if isinstance(source_assessment, dict)
                else set()
            )
            for intent_name in matched_intents:
                if intent_name in requested and intent_name not in supported:
                    validation_decisions.append(
                        {
                            "statement_id": (
                                f"{sources[source_index].metadata.get('passage_id') or sources[source_index].chunk_id}"
                                ":rejected"
                            ),
                            "decision": "rejected_intent_support_not_confirmed",
                            "source_id": sources[source_index].source_id,
                            "source_passage_id": sources[source_index].metadata.get("passage_id")
                            or sources[source_index].chunk_id,
                            "intent_match": intent_name,
                            "semantic_entailment": "not_evaluated",
                        }
                    )
                    continue
                add_section_statement(intent_name, source_index, sentence)
        if follow_up_questions:
            sections_by_key["questions_for_clinician"] = AnswerSection(
                key="questions_for_clinician",
                title="Questions that may help a clinician",
                evidence_status="navigation_prompt",
                statements=[
                    EvidenceStatement(
                        id=f"follow-up:{index}",
                        text=prompt,
                        support_status="assistant_prompt",
                        validation_note="A contextual follow-up prompt, not a medical claim.",
                    )
                    for index, prompt in enumerate(follow_up_questions, start=1)
                ],
            )
        limitations = (
            "General sources cannot determine what is causing an individual's symptoms; "
            "the causes shown are not ranked."
            if personal_symptom and show_causes
            else "General information cannot determine the cause of an individual's symptoms."
            if personal_symptom
            else "The available sources may not cover every aspect of this topic."
        )
        missing_requested_evidence = []
        if show_causes and not any(_is_cause(sentence) for _index, sentence in selected):
            missing_requested_evidence.append("possible causes")
        management_requested = bool(
            intents & {"self_care", "general_management", "treatment_education"}
            or set(medical_analysis.intents) & {"self_care_education", "general_management"}
        )
        management_supported = bool(
            self_care or sections_by_key.get("general_management") or sections_by_key.get("self_care")
        )
        if management_requested and not management_supported:
            missing_requested_evidence.append("self-care or general management guidance")
        if "treatment_education" in medical_analysis.intents and not any(
            any(cue in sentence.casefold() for cue in ("treatment", "treated", "therapy"))
            for _index, sentence in selected
        ):
            missing_requested_evidence.append("specific treatment details")
        if missing_requested_evidence:
            limitations += (
                " The retrieved sources did not contain enough relevant evidence for "
                + " and ".join(missing_requested_evidence)
                + "; that part of the question is left unanswered rather than inferred."
            )
        return GroundedAnswer(
            answer=answer_text,
            explanation=(
                "Diabetes-specific information is prioritized; general wellness sources are supplementary. "
                "Reference numbers identify the source for each statement."
                if condition_context.condition == "diabetes" and condition_context.intent == "management"
                else "Reference numbers identify the source for each statement."
            ),
            common_causes=common_causes,
            self_care=self_care,
            warning_signs=warning_signs,
            warning_signs_intro=warning_signs_intro,
            follow_up_questions=follow_up_questions,
            limitations=limitations,
            professional_care=professional_care,
            citation_ids=citation_ids,
            sections=list(sections_by_key.values()),
            validation_decisions=validation_decisions,
        )


def _follow_up_questions(question: str, topic: str) -> list[str]:
    normalized = question.casefold()
    if topic == "headache":
        if has_head_injury_context(question):
            return []
        questions = []
        if not re.search(r"\b(?:forehead|temple|temples|one side|both sides|back of (?:the )?head)\b", normalized):
            questions.append("Where is the pain?")
        details_are_present = any(
            term in normalized
            for term in (
                "getting worse",
                "worsening",
                "nausea",
                "vomit",
                "vision",
                "stiff neck",
                "fever",
                "confusion",
                "head injury",
                "hit my head",
                "blow to the head",
            )
        )
        if not details_are_present:
            questions.append("Is it getting worse, accompanied by other symptoms, or following a head injury?")
        if not re.search(r"\b(?:mild|moderate|severe|intense|worst)\b", normalized):
            questions.append("How severe is it?")
        return questions[:3]
    if topic == "abdominal_pain":
        questions = []
        if not re.search(r"\b(?:upper|lower|left|right|stomach|abdomen|belly)\b", normalized):
            questions.append("Where is the discomfort?")
        if not re.search(r"\b(?:today|yesterday|since|for \d+|hours?|days?|weeks?)\b", normalized):
            questions.append("When did it start, and is it getting worse?")
        if len(questions) < 3:
            questions.append("Are there other symptoms, such as fever, repeated vomiting, or blood?")
        return questions[:3]
    if topic in {"cough", "fever", "chest_pain", "back_pain", "sore_throat"}:
        questions = []
        if not re.search(r"\b(?:since|for \d+|hours?|days?|weeks?)\b", normalized):
            questions.append("When did this begin?")
        if not re.search(r"\b(?:worse|worsening|better|improving|severe|mild)\b", normalized):
            questions.append("Is it getting worse or affecting your usual activities?")
        return questions[:2]
    return []


def generate_grounded_answer(question: str, sources: list[RetrievedChunk]) -> tuple[GroundedAnswer, str]:
    if not sources:
        return GroundedAnswer(
            answer=(
                "I could not find sufficiently relevant information in approved online or local sources. "
                "Try a more specific health topic or speak with a qualified healthcare professional."
            ),
            explanation="No retrieved passage met the topic and relevance requirements.",
            limitations=(
                "The knowledge sources are limited. This answer does not diagnose or determine "
                "an appropriate treatment."
            ),
            professional_care=(
                "For personal health concerns, contact a qualified healthcare professional. "
                "If you may be experiencing an emergency, seek emergency help now."
                if re.search(r"\b(?:i have|i feel|my symptoms|my pain|i'm having|i am having)\b", question.casefold())
                else ""
            ),
        ), "no_generation"
    try:
        answer = LocalAnswerProvider().generate(question, sources)
    except ValueError:
        return GroundedAnswer(
            answer="I found potentially related pages, but no sufficiently clear passage to support an answer.",
            explanation="Retrieved results did not contain a clear extractable health education statement.",
            limitations="The available evidence is insufficient for a reliable response.",
            professional_care="Ask a qualified healthcare professional about personal symptoms or treatment decisions.",
        ), "no_generation"
    return answer, LocalAnswerProvider.name
