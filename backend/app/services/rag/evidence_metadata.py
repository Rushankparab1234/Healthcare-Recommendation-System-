"""Deterministic, auditable passage intent and population metadata rules.

These rules classify source wording only. They do not establish clinical
validity, individual applicability, or semantic entailment.
"""

from __future__ import annotations

import re
from typing import Any

INTENT_PATTERNS: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    "causes": (
        (
            "causal_relation",
            re.compile(r"\b(?:is|are|was|were)?\s*(?:caused by|due to|results? from|resulting from|triggered by)\b"),
        ),
        (
            "cause_list",
            re.compile(
                r"\b(?:common|other|main|most common|many(?: different)?)?\s*"
                r"causes?(?:\s+of\s+[^.!?]{1,90})?\s*,?\s*"
                r"(?:include|including|are|can include)\b"
            ),
        ),
        (
            "causal_assertion",
            re.compile(
                (
                    r"\b(?:\w+\s+)?(?:cause|causes)\s+(?:most|many|some|the|a|an)\b|\b(?:can|may) "
                    r"cause\b|\bhas a genetic cause\b"
                )
            ),
        ),
        (
            "causal_factor",
            re.compile(
                r"\b(?:risk factors? include|risk of developing|can trigger|may trigger|triggered by|bring on)\b"
            ),
        ),
        ("caused_by", re.compile(r"\b(?:can|may) be caused\b")),
    ),
    "risk_factors": (
        (
            "risk_group_heading",
            re.compile(
                (
                    r"\bwho is at risk\b|\b(?:who is|people who are|those at) (?:more likely|at higher "
                    r"risk)\b|\bmore likely to develop\b"
                )
            ),
        ),
    ),
    "symptoms": (
        (
            "symptom_list",
            re.compile(r"\b(?:symptoms?|signs)(?: and symptoms)?\s+(?:may |can )?(?:usually )?(?:include|are|start)\b"),
        ),
        (
            "symptom_experience",
            re.compile(r"\b(?:you may experience|you may have symptoms|symptoms of .{1,50} include)\b"),
        ),
        (
            "direct_description",
            re.compile(
                (
                    r"\b(?:is a feeling of|is an area of irritated|painful burning feeling|dull, constant "
                    r"ache|sudden, sharp pain|stool can be hard and dry|painful to pass|itchy, red, "
                    r"painful)\b"
                )
            ),
        ),
        ("condition_definition", re.compile(r"\b(?:means having|symptom of many|symptoms usually)\b")),
    ),
    "self_care_education": (
        (
            "explicit_self_care",
            re.compile(
                (
                    r"\b(?:self[- ]care|home care|at home|lifestyle changes|ways to relax|learning ways "
                    r"to relax|stress management strategies|keep a .{0,20} diary|make a log)\b"
                )
            ),
        ),
        (
            "non_medical_action",
            re.compile(
                (
                    r"\b(?:drink(?:ing)? (?:enough |plenty of |lots of "
                    r")?(?:water|fluids|liquids)|rest(?:ing)?|use a humidifier|using a "
                    r"humidifier|gargl(?:e|ing)|suck(?:ing)? on lozenges|suck(?:ing)? on ice|wash your "
                    r"hands|cover(?:ing)? coughs|stay(?:ing)? home|place a cool cloth|use saline|improve "
                    r"your sleep|eat a healthy diet|manage stress|stop smoking|avoid triggers|regular "
                    r"physical activity|getting enough exercise)\b"
                )
            ),
        ),
        (
            "non_drug_relief",
            re.compile(
                (
                    r"\b(?:can help ease|may ease|help relieve|may help you feel better|feel much better "
                    r"by|cool cloth or ice pack|warm compress)\b"
                )
            ),
        ),
    ),
    "prevention": (
        (
            "explicit_prevention",
            re.compile(
                (
                    r"\b(?:to prevent|prevention of|prevent(?:ing)? (?:the |a |an "
                    r")?(?:risk|spread|attack|illness|infection|dehydration|constipation)|reduce the risk "
                    r"of|lower the risk of|avoid getting|can .{0,25} be prevented)\b"
                )
            ),
        ),
    ),
    "warning_signs": (
        (
            "urgent_signal",
            re.compile(
                (
                    r"\b(?:get medical help (?:immediately|right away)|seek emergency (?:care|help)|call "
                    r"emergency services|advis(?:e|es|ed) immediate medical care|life[- ]threatening|red "
                    r"flag signs?)\b"
                )
            ),
        ),
        (
            "conditional_urgent_sign",
            re.compile(
                (
                    r"\b(?:if|when)\b.{0,90}\b(?:trouble breathing|fast breathing|confusion|fainting|loss "
                    r"of consciousness|sudden, severe|sudden and sharp|stiff neck|crushing chest pain)\b"
                )
            ),
        ),
    ),
    "professional_care": (
        (
            "provider_escalation",
            re.compile(
                (
                    r"\b(?:call|contact|talk to|see) your (?:health care "
                    r")?(?:provider|doctor)\b|\b(?:seek|needs|advis(?:e|es|ed) immediate) medical "
                    r"(?:care|attention)\b|\bget medical help\b"
                )
            ),
        ),
    ),
    "diagnosis_education": (
        (
            "diagnosis_process",
            re.compile(
                (
                    r"\b(?:to diagnose|diagnosed by|diagnostic tests?|physical exam|blood tests? to "
                    r"check|imaging to identify|how is .{1,50} diagnosed)\b"
                )
            ),
        ),
    ),
    "treatment_education": (
        (
            "treatment_description",
            re.compile(
                (
                    r"\b(?:treatment depends|treatment focuses|treatment is to|treatments? (?:include|can "
                    r"include|may include|that can)|may be treated|there is no cure|treatment for .{1,70} "
                    r"is)\b"
                )
            ),
        ),
    ),
    "medication_education": (
        (
            "medication_information",
            re.compile(
                (
                    r"\b(?:medicines? (?:may|can) help|medicines? to (?:relieve|treat|prevent)|over[- "
                    r"]the[- ]counter (?:medicines?|drugs?)|types of medicines?|dosage|dose|pain "
                    r"relievers?|aspirin|acetaminophen|ibuprofen|supplements?)\b"
                )
            ),
        ),
    ),
}

POPULATION_TERMS: dict[str, tuple[str, ...]] = {
    "infants": ("infant", "infants", "newborn", "newborns", "baby", "babies"),
    "young_children": ("young children", "toddler", "toddlers", "under four", "under 4", "under age 4"),
    "children_adolescents": ("child", "children", "teen", "teens", "adolescent", "adolescents", "childhood"),
    "adults": ("adult", "adults", "grown-up", "grown ups"),
    "older_adults": ("older adult", "older adults", "elderly", "geriatric"),
    "pregnancy_postpartum": ("pregnancy", "pregnant", "postpartum", "prenatal"),
    "sex_specific": ("woman", "women", "menstrual", "menstruation", "hormonal changes in women"),
}
CAUTION = re.compile(
    (
        r"\b(?:should not|shouldn't|must not|not recommended|use caution|be careful|ask your "
        r"provider before|check with your provider before)\b"
    ),
    re.I,
)


def _sentences(text: str) -> list[str]:
    result = []
    for part in re.split(r"\s*[•\u2022]\s*|(?<=[.!?])\s+|\n+", text):
        sentence = " ".join(part.split()).strip(" \t:;-")
        if sentence:
            result.append(sentence)
    return result


def classify_passage_evidence(text: str, topic_title: str = "") -> dict[str, Any]:
    """Return labels with the exact source sentence and rule that supports each."""
    statements = _sentences(text)
    evidence: dict[str, list[dict[str, str]]] = {}
    active_heading: str | None = None
    for statement in statements:
        folded = statement.casefold()
        heading = re.match(
            (
                r"^what (causes|are the symptoms|are symptoms|is the treatment|are the treatments|can "
                r"i do|is the diagnosis|are the warning signs|can .{1,50} be prevented)\b"
            ),
            folded,
        )
        if heading:
            verb = heading.group(1)
            active_heading = (
                "causes"
                if "cause" in verb
                else "symptoms"
                if "symptom" in verb
                else "diagnosis_education"
                if "diagnosis" in verb
                else "warning_signs"
                if "warning" in verb
                else "prevention"
                if "prevented" in verb
                else "treatment_education"
            )
            # Questions label the following source statement/list but are not themselves evidence.
            continue
        assigned_here: set[str] = set()
        for intent, rules in INTENT_PATTERNS.items():
            for rule_id, pattern in rules:
                if pattern.search(folded):
                    assigned_here.add(intent)
                    evidence.setdefault(intent, []).append({"rule_id": rule_id, "text": statement})
                    break
        if active_heading and active_heading in assigned_here:
            active_heading = None
        elif active_heading:
            heading_cue = {
                "causes": r"\b(?:cause|causes|caused|trigger|risk factor)\b",
                "symptoms": r"\b(?:symptom|signs?|pain|ache|feeling)\b",
                "diagnosis_education": r"\b(?:diagnos|test|exam)\b",
                "warning_signs": r"\b(?:warning|urgent|emergency|immediately)\b",
                "treatment_education": r"\b(?:treat|treatment|therapy|care)\b",
                "prevention": r"\b(?:prevent|prevention|wash|avoid|cover|clean|vaccin)\b",
            }.get(active_heading)
            if heading_cue and re.search(heading_cue, folded) and len(statement) > 15:
                evidence.setdefault(active_heading, []).append(
                    {"rule_id": "explicit_section_heading_context", "text": statement}
                )
                if active_heading != "prevention":
                    active_heading = None
            elif (
                active_heading == "prevention"
                and len(statement) > 15
                and re.match(r"^(?:wash|avoid|cover|clean|stay|keep|do not|don't|use)\b", folded)
            ):
                evidence.setdefault(active_heading, []).append(
                    {"rule_id": "explicit_prevention_section_context", "text": statement}
                )

    # Prevention of a different condition is not evidence of prevention for this topic.
    topic = " ".join(re.findall(r"[a-z0-9]+", topic_title.casefold()))
    for item in list(evidence.get("prevention", [])):
        targets = re.search(
            r"\b(?:prevent|preventing|prevention of|reduce the risk of)\s+(?:the\s+)?([a-z][a-z -]{1,40})",
            item["text"].casefold(),
        )
        if (
            targets
            and topic
            and not any(token in targets.group(1) for token in topic.split())
            and not any(token in topic for token in targets.group(1).split())
        ):
            evidence["prevention"].remove(item)
    evidence = {intent: values for intent, values in evidence.items() if values}
    advice_lead = re.compile(
        r"^\s*(?:you can (?:try|drink|use|do|manage|help)|you should|try to|drink|rest|use|apply|gargle|"
        r"suck|wash|cover|stay|stop|avoid|improve|manage|make|keep|place|taking a break)\b",
        re.I,
    )
    advice_context = re.compile(
        (
            r"\b(?:can help|may help|should|important to|to help|to relieve|to ease|ways "
            r"to|lifestyle changes|self[- ]care)\b"
        ),
        re.I,
    )
    if "self_care_education" in evidence:
        evidence["self_care_education"] = [
            item
            for item in evidence["self_care_education"]
            if not (
                re.search(
                    (
                        r"\b(?:not|without|too little|too much|lack "
                        r"of)\s+(?:drinking|sleep|rest|exercise|physical activity)\b"
                    ),
                    item["text"],
                    re.I,
                )
                and not advice_lead.search(item["text"])
                and not advice_context.search(item["text"])
            )
        ]
        if "risk_factors" in evidence:
            evidence["self_care_education"] = [
                item
                for item in evidence["self_care_education"]
                if advice_context.search(item["text"])
                or re.search(r"\b(?:self[- ]care|treatment|to relieve|may help)\b", item["text"], re.I)
            ]
        if not evidence["self_care_education"]:
            del evidence["self_care_education"]
    # Mentioning medicines as one item in an etiologic list is cause evidence,
    # not standalone medication-use education. Separate guidance/cautions remain.
    causes_text = {item["text"] for item in evidence.get("causes", [])}
    medication_guidance_cues = re.compile(
        (
            r"\b(?:should not|shouldn't|side effect|interact|dosage|dose|how to take|may "
            r"recommend|ask your provider|medicines? to (?:relieve|treat|prevent)|over[- ]the[- "
            r"]counter|types of medicines?|pain relievers?)\b"
        ),
        re.I,
    )
    if "medication_education" in evidence:
        evidence["medication_education"] = [
            item
            for item in evidence["medication_education"]
            if item["text"] not in causes_text
            and (not evidence.get("causes") or medication_guidance_cues.search(item["text"]))
        ]
        if not evidence["medication_education"]:
            del evidence["medication_education"]
    labels = sorted(evidence)
    return {
        "supported_intents": labels,
        "intent_evidence": evidence,
        "classification_status": "classified" if labels else "unclassified_no_direct_intent_evidence",
        "classification_note": "Deterministic sentence-level lexical rules; source text remains authoritative."
        if labels
        else "No configured direct intent cue; do not infer an intent.",
    }


def classify_population_metadata(text: str) -> dict[str, Any]:
    """Separate applicability, mere mentions, and explicit caveats."""
    statements = _sentences(text)
    folded = " ".join(text.casefold().split())
    mentions = sorted(
        {
            population
            for population, terms in POPULATION_TERMS.items()
            if any(re.search(rf"\b{re.escape(term)}\b", folded) for term in terms)
        }
    )
    caveat_clauses = [
        clause
        for statement in statements
        for clause in re.split(r"\b(?:but|however|except)\b|;", statement, flags=re.I)
        if CAUTION.search(clause)
    ]
    caveats = sorted(
        {
            population
            for clause in caveat_clauses
            for population, terms in POPULATION_TERMS.items()
            if any(re.search(rf"\b{re.escape(term)}\b", clause.casefold()) for term in terms)
        }
    )
    explicitly_sectioned: set[str] = set()
    # Only an opening population heading scopes an entire mixed passage. Later
    # mentions (especially medication caveats) remain mentions/caveats.
    scope_statements = statements[:1]
    if statements and re.match(r"^what (?:are|is) the (?:symptoms|treatment|causes|diagnosis)", statements[0], re.I):
        scope_statements = statements[:2]
    for statement in scope_statements:
        scope_prefix = re.match(r"^(?:in|for|among)\s+[^,:;]{1,70}", statement, re.I)
        if scope_prefix:
            scoped_text = scope_prefix.group(0).casefold()
            for population, terms in POPULATION_TERMS.items():
                if any(re.search(rf"\b{re.escape(term)}\b", scoped_text) for term in terms):
                    explicitly_sectioned.add(population)
    risk_section = bool(
        re.search(
            (
                r"\bwho is at risk\b|\b(?:who is|people who are|those at) (?:more likely|at higher "
                r"risk)\b|\bmore likely to develop\b"
            ),
            folded,
        )
    )
    any_everyone = bool(re.search(r"\b(?:anyone|everyone|people of all ages|all ages)\b", folded))

    if explicitly_sectioned and not risk_section:
        applies = sorted(explicitly_sectioned)
        confidence = "high"
        status = "auto_classified"
        reason = "Passage explicitly scopes its statements to the named population segment."
    elif risk_section and mentions:
        applies = ["general"]
        confidence = "high"
        status = "auto_classified"
        reason = "Passage describes groups with elevated risk; mentions do not restrict applicability to those groups."
    elif any_everyone or not mentions or (mentions and caveats):
        applies = ["general"]
        confidence = "medium" if mentions else "high"
        status = "auto_classified"
        reason = "General-topic passage; population references are recorded separately as mentions or caveats."
    elif mentions and (
        any(
            cue in folded
            for cue in (
                "anyone",
                "everyone",
                "most people",
                "many people",
                "each person",
                "your body",
                "different causes",
                "your throat",
                "you can",
                "you may",
                "many causes",
                "can affect anyone",
                "lifestyle habits",
                "other causes",
                "causes include",
                "certain foods",
                "some medications",
                "alcohol, and",
                "some people",
                "person to person",
                "factors vary",
                "lifestyle changes",
                "stress management",
                "may trigger migraine",
                "can trigger migraine",
                "red flag sign",
                "danger signs",
            )
        )
        or ({"adults", "children_adolescents"} <= set(mentions))
    ):
        applies = ["general"]
        confidence = "medium"
        status = "auto_classified"
        reason = (
            "Population mention is not treated as an applicability restriction; pregnancy is "
            "never inferred from sex-specific wording."
        )
    elif mentions == ["sex_specific"]:
        applies = ["sex_specific"]
        confidence = "medium"
        status = "auto_classified"
        reason = "The statement specifically concerns sex-related wording; it does not imply pregnancy."
    else:
        applies = ["unknown"]
        confidence = "low"
        status = "needs_human_review"
        reason = "Population wording exists but its applicability cannot be established from this passage alone."
    return {
        "applies_to": applies,
        "population_mentions": mentions,
        "caveats_for": caveats,
        "population_scope_confidence": confidence,
        "population_review_status": status,
        "population_classification_reason": reason,
    }


def passage_metadata(text: str, topic_title: str = "") -> dict[str, Any]:
    return {**classify_passage_evidence(text, topic_title), **classify_population_metadata(text)}
