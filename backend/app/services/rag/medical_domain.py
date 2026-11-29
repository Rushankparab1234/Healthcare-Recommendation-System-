"""Extensible, conservative medical topic and intent understanding.

This module classifies question language only. It does not infer a diagnosis or
claim that evidence exists for a topic.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

# Category -> topic -> aliases. Keep aliases broad enough for discovery, but make
# the matched topic explicit so downstream retrieval can reject weak matches.
MEDICAL_TAXONOMY: dict[str, dict[str, tuple[str, ...]]] = {
    "cardiovascular": {
        "hypertension": ("hypertension", "high blood pressure", "htn"),
        "coronary artery disease": ("coronary artery disease", "coronary heart disease", "cad"),
        "heart attack": ("heart attack", "myocardial infarction", "mi"),
        "heart failure": ("heart failure", "congestive heart failure", "chf"),
        "heart disease": ("heart disease", "cardiovascular disease", "cvd"),
        "arrhythmia": ("arrhythmia", "irregular heartbeat", "atrial fibrillation", "afib"),
        "stroke": ("stroke", "cerebrovascular accident", "cva"),
        "high cholesterol": ("high cholesterol", "hypercholesterolemia", "dyslipidemia"),
        "peripheral artery disease": ("peripheral artery disease", "pad"),
    },
    "respiratory": {
        "asthma": ("asthma",),
        "copd": ("copd", "chronic obstructive pulmonary disease"),
        "pneumonia": ("pneumonia",),
        "tuberculosis": ("tuberculosis", "tb"),
        "bronchitis": ("bronchitis",),
        "influenza": ("influenza", "flu"),
        "sleep apnea": ("sleep apnea", "obstructive sleep apnoea"),
        "respiratory infection": ("respiratory infection", "respiratory infections"),
    },
    "digestive": {
        "gerd": ("gerd", "gastroesophageal reflux disease", "acid reflux"),
        "gastritis": ("gastritis",),
        "peptic ulcer": ("peptic ulcer", "stomach ulcer"),
        "ibs": ("ibs", "irritable bowel syndrome"),
        "ibd": ("ibd", "inflammatory bowel disease"),
        "crohn disease": ("crohn disease", "crohn's disease", "crohns disease"),
        "ulcerative colitis": ("ulcerative colitis",),
        "hepatitis": ("hepatitis",),
        "gallstones": ("gallstones", "gallstones"),
        "pancreatitis": ("pancreatitis",),
        "constipation": ("constipation",),
        "diarrhea": ("diarrhea", "diarrhoea"),
        "abdominal pain": ("abdominal pain", "stomachache", "stomach ache", "stomach pain", "belly pain"),
    },
    "neurological": {
        "migraine": ("migraine",),
        "epilepsy": ("epilepsy", "seizure disorder"),
        "alzheimer disease": ("alzheimer disease", "alzheimer's disease", "alzheimers"),
        "parkinson disease": ("parkinson disease", "parkinson's disease", "parkinsons"),
        "multiple sclerosis": ("multiple sclerosis", "ms"),
        "meningitis": ("meningitis",),
        "neuropathy": ("neuropathy", "peripheral neuropathy"),
        "tension headache": ("tension headache", "tension headaches"),
        "headache": ("headache", "head pain", "cephalalgia"),
    },
    "endocrine_metabolic": {
        "type 1 diabetes": ("type 1 diabetes", "type one diabetes", "t1d"),
        "type 2 diabetes": ("type 2 diabetes", "type two diabetes", "t2d"),
        "gestational diabetes": ("gestational diabetes",),
        "diabetes": ("diabetes", "diabetes mellitus"),
        "hypothyroidism": ("hypothyroidism", "underactive thyroid"),
        "hyperthyroidism": ("hyperthyroidism", "overactive thyroid"),
        "pcos": ("pcos", "polycystic ovary syndrome"),
        "obesity": ("obesity",),
        "metabolic syndrome": ("metabolic syndrome",),
        "osteoporosis": ("osteoporosis",),
    },
    "kidney_urinary": {
        "chronic kidney disease": ("chronic kidney disease", "ckd"),
        "kidney stones": ("kidney stones", "renal calculi"),
        "urinary tract infection": ("urinary tract infection", "urinary infection", "uti"),
        "kidney infection": ("kidney infection", "pyelonephritis"),
        "urinary incontinence": ("urinary incontinence", "incontinence"),
    },
    "musculoskeletal": {
        "arthritis": ("arthritis",),
        "osteoarthritis": ("osteoarthritis", "degenerative joint disease"),
        "rheumatoid arthritis": ("rheumatoid arthritis", "ra"),
        "back pain": ("back pain", "backache"),
        "neck pain": ("neck pain",),
        "joint pain": ("joint pain", "joint disorder"),
        "fracture": ("fracture", "broken bone"),
        "sports injury": ("sports injury", "sports injuries"),
    },
    "skin": {
        "acne": ("acne",),
        "eczema": ("eczema", "atopic dermatitis"),
        "psoriasis": ("psoriasis",),
        "dermatitis": ("dermatitis",),
        "fungal infection": ("fungal infection", "ringworm", "athlete's foot"),
        "skin infection": ("skin infection",),
        "skin cancer": ("skin cancer", "melanoma"),
        "rash": ("rash", "skin rash"),
    },
    "infectious": {
        "hiv aids": ("hiv", "hiv/aids", "aids"),
        "dengue": ("dengue",),
        "malaria": ("malaria",),
        "covid 19": ("covid-19", "covid 19", "coronavirus disease"),
        "typhoid": ("typhoid",),
        "infection": ("infection", "bacterial infection", "viral infection"),
        "fever": ("fever", "high temperature"),
        "cough": ("cough", "coughing"),
        "sore throat": ("sore throat", "throat pain"),
    },
    "immune_allergic": {
        "allergic rhinitis": ("allergic rhinitis", "hay fever"),
        "food allergy": ("food allergy", "food allergies"),
        "anaphylaxis": ("anaphylaxis", "anaphylactic reaction"),
        "autoimmune disease": ("autoimmune disease", "autoimmune disorder"),
        "lupus": ("lupus", "systemic lupus erythematosus", "sle"),
        "immune deficiency": ("immune deficiency", "immunodeficiency"),
    },
    "oncology": {
        "breast cancer": ("breast cancer",),
        "lung cancer": ("lung cancer",),
        "colorectal cancer": ("colorectal cancer", "colon cancer", "bowel cancer"),
        "prostate cancer": ("prostate cancer",),
        "cervical cancer": ("cervical cancer",),
        "blood cancer": ("blood cancer", "leukemia", "lymphoma"),
        "cancer": ("cancer", "oncology"),
    },
    "womens_health": {
        "endometriosis": ("endometriosis",),
        "menstrual disorder": ("menstrual disorder", "period problems", "dysmenorrhea"),
        "menopause": ("menopause",),
        "pregnancy health": ("pregnancy", "pregnant", "prenatal"),
        "reproductive health": ("reproductive health",),
        "breast health": ("breast health",),
        "gynecological condition": ("gynecological", "gynaecological"),
    },
    "mens_health": {
        "prostate health": ("prostate health", "prostate condition", "prostate"),
        "erectile dysfunction": ("erectile dysfunction", "ed"),
        "male reproductive health": ("male reproductive health",),
        "testicular condition": ("testicular", "testicle pain"),
        "male hormonal health": ("testosterone", "male hormone"),
    },
    "eye_ent": {
        "cataracts": ("cataract", "cataracts"),
        "glaucoma": ("glaucoma",),
        "conjunctivitis": ("conjunctivitis", "pink eye"),
        "sinusitis": ("sinusitis", "sinus infection"),
        "ear infection": ("ear infection",),
        "hearing loss": ("hearing loss",),
        "eye infection": ("eye infection",),
    },
    "mental_behavioral": {
        "depression": ("depression",),
        "anxiety": ("anxiety disorder", "anxiety disorders", "anxiety"),
        "bipolar disorder": ("bipolar disorder", "bipolar"),
        "ptsd": ("ptsd", "post-traumatic stress disorder"),
        "ocd": ("ocd", "obsessive compulsive disorder"),
        "sleep disorder": ("sleep disorder", "insomnia"),
        "stress": ("stress",),
        "substance use": ("substance use", "alcohol use disorder", "addiction"),
    },
    "pediatric": {
        "childhood infection": (
            "childhood infection",
            "childhood infections",
            "child has a fever",
            "childhood illness",
        ),
        "childhood asthma": ("childhood asthma", "asthma in children"),
        "vaccination": ("vaccination", "vaccine", "immunization"),
        "growth development": ("growth and development", "child development"),
        "pediatric nutrition": ("pediatric nutrition", "child nutrition"),
    },
    "geriatric": {
        "falls prevention": ("fall prevention", "falls and injury prevention", "prevent falls", "preventing falls"),
        "cognitive decline": ("cognitive decline", "memory decline"),
        "older adult health": ("older adult", "older adults", "geriatric health"),
        "medication safety": ("medication safety", "medicine safety"),
    },
    "general_preventive": {
        "nutrition": ("nutrition", "healthy eating", "diet"),
        "physical activity": ("physical activity", "exercise", "fitness"),
        "sleep": ("sleep", "healthy sleep", "insomnia"),
        "hydration": ("hydration", "drink fluids"),
        "weight management": ("weight management", "healthy weight"),
        "vaccination": ("vaccination", "vaccine", "immunization"),
        "screening": ("screening", "preventive screening"),
        "smoking cessation": ("smoking cessation", "quit smoking", "stop smoking"),
        "alcohol education": ("alcohol", "drinking"),
        "wellness": ("wellness", "wellbeing", "well-being", "healthy living", "general health"),
    },
    "symptoms": {
        "fever": ("fever", "high temperature"),
        "headache": ("headache", "head pain"),
        "cough": ("cough", "coughing"),
        "sore throat": ("sore throat",),
        "chest pain": ("chest pain",),
        "abdominal pain": ("abdominal pain", "stomachache", "stomach pain"),
        "nausea": ("nausea",),
        "vomiting": ("vomiting",),
        "dizziness": ("dizziness", "dizzy"),
        "fatigue": ("fatigue", "tiredness"),
        "back pain": ("back pain",),
        "joint pain": ("joint pain",),
        "rash": ("rash",),
        "shortness of breath": ("shortness of breath", "breathlessness", "difficulty breathing"),
    },
}

QUESTION_INTENTS: dict[str, tuple[str, ...]] = {
    "symptoms": ("symptom", "signs of", "what does .* feel like"),
    "causes": (
        "cause",
        "caused by",
        "why does",
        "why do",
        "what could be the problem",
        "what might be wrong",
        "what could explain",
    ),
    "risk_factors": ("risk factor", "more likely", "increase .* risk"),
    "prevention": ("prevent", "prevention", "avoid getting", "reduce .* risk"),
    "general_management": (
        "manage",
        "management",
        "living with",
        "day to day",
        "day-to-day",
        "deal with",
        "how should i deal",
        "deal with my",
        "cope with",
        "handle it",
    ),
    "self_care_education": (
        "self.care",
        "what should i do",
        "what can i do",
        "what can help",
        "what may help",
        "how can i deal",
        "how do i deal",
        "how should i deal",
        "deal with it",
        "deal with my",
        "what can i do to treat",
        "what should i do to treat",
        "treat it",
        "treat my",
        "how can i manage",
        "manage it",
        "cope with it",
        "ways to ease",
        "feel better",
        "relieve",
        "improve it",
        "at home",
    ),
    "diagnosis_education": ("diagnos", "tests for", "how is .* identified"),
    "treatment_education": ("treatment", "treated", "treat it", "treat my", "therapy", "care options"),
    "complications": ("complication", "long.term effect"),
    "prognosis_general_information": ("prognosis", "outlook", "what is", "tell me about", "overview"),
    "screening_tests": ("screening", "screened", "test", "scan"),
    "medication_education": ("medication", "medicine", "drug", "side effect", "dosage"),
    "lifestyle_guidance": ("nutrition", "diet", "exercise", "physical activity", "sleep", "hydration", "lifestyle"),
    "emergency_warning_signs": (
        "emergency",
        "warning sign",
        "when to seek",
        "when should i seek medical help",
        "when should i seek medical care",
        "when do i need medical care",
        "seek medical help",
        "need medical help",
        "urgent",
        "right away",
        "dangerous",
        "serious",
        "should i worry",
        "is it dangerous",
    ),
    "disease_comparison": ("difference between", "compare", "versus", " vs "),
    "follow_up_context": ("what about it", "and what", "tell me more", "explain more", "what should i do now"),
    "general_wellness": ("wellness", "wellbeing", "healthy living", "general health"),
}


def _load_repository_taxonomy() -> None:
    """Allow taxonomy extension through a reviewed JSON inventory without code edits."""
    path = Path(__file__).resolve().parents[4] / "data" / "medical_topic_taxonomy.json"
    if not path.is_file():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        categories = {
            str(category["id"]): {
                str(topic["id"]): tuple(str(alias) for alias in topic.get("aliases", []))
                for topic in category.get("topics", [])
            }
            for category in payload.get("categories", [])
        }
        intents = {
            str(item["id"]): tuple(str(cue) for cue in item.get("cues", [])) for item in payload.get("intents", [])
        }
        if categories and intents:
            MEDICAL_TAXONOMY.clear()
            MEDICAL_TAXONOMY.update(categories)
            QUESTION_INTENTS.clear()
            QUESTION_INTENTS.update(intents)
    except (OSError, ValueError, KeyError, TypeError):
        # An invalid optional taxonomy file must not prevent application startup.
        return


_load_repository_taxonomy()

_TOPIC_PATTERNS = tuple(
    (len(alias), category, topic, re.compile(rf"(?<!\w){re.escape(alias.casefold())}(?!\w)"))
    for category, topics in MEDICAL_TAXONOMY.items()
    for topic, aliases in topics.items()
    for alias in dict.fromkeys((*aliases, topic))
)
_INTENT_PATTERNS = {
    name: tuple(re.compile(pattern) for pattern in patterns) for name, patterns in QUESTION_INTENTS.items()
}

INTENT_SEARCH_TERMS = {
    "symptoms": "symptoms and signs",
    "causes": "causes",
    "risk_factors": "risk factors",
    "prevention": "prevention",
    "general_management": "management",
    "self_care_education": "self-care",
    "diagnosis_education": "diagnosis tests",
    "treatment_education": "treatment information",
    "complications": "complications",
    "prognosis_general_information": "overview",
    "screening_tests": "screening and tests",
    "medication_education": "medicines information",
    "lifestyle_guidance": "lifestyle guidance",
    "emergency_warning_signs": "warning signs and when to seek medical care",
    "disease_comparison": "comparison",
    "follow_up_context": "general information",
    "general_wellness": "healthy living",
}

_URGENT_RE = re.compile(
    r"\b(chest pain|can't breathe|cannot breathe|difficulty breathing|shortness of breath|stroke|"
    r"face droop|slurred speech|unconscious|severe bleeding|suicid|kill myself|overdose|anaphylaxis)\b",
    re.I,
)
_EXISTING_RE = re.compile(r"\b(i have|i was diagnosed|diagnosed with|my condition|living with|i live with)\b", re.I)
_WORD_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", re.I)


@dataclass(frozen=True)
class MedicalQueryAnalysis:
    topic: str | None
    category: str | None
    related_entities: tuple[str, ...]
    intents: tuple[str, ...]
    context_terms: tuple[str, ...]
    describes_existing_condition: bool
    prevention_or_management: bool
    possible_emergency: bool
    clarification_needed: bool
    vague: bool
    confidence: float


def analyze_medical_query(question: str) -> MedicalQueryAnalysis:
    text = " ".join(question.casefold().split())
    candidates: list[tuple[int, str, str, str]] = []
    for length, category, topic, pattern in _TOPIC_PATTERNS:
        if pattern.search(text):
            candidates.append((length, category, topic, pattern.pattern))
    candidates.sort(reverse=True)
    # Population descriptors (for example, "fever in an infant") are context,
    # not the medical topic. Prefer an explicitly matched symptom as the topic
    # while retaining population terms for relevance screening.
    symptom_candidates = [candidate for candidate in candidates if candidate[1] == "symptoms"]
    primary = symptom_candidates[0] if symptom_candidates else candidates[0] if candidates else None
    related = tuple(dict.fromkeys(item[2] for item in candidates[1:] if not primary or item[2] != primary[2]))
    intents = tuple(
        name for name, patterns in _INTENT_PATTERNS.items() if any(pattern.search(text) for pattern in patterns)
    )
    if not intents and text:
        intents = ("prognosis_general_information",)
    emergency = bool(_URGENT_RE.search(text))
    if emergency:
        intents = ("emergency_warning_signs", *tuple(i for i in intents if i != "emergency_warning_signs"))
    context = tuple(dict.fromkeys(_WORD_RE.findall(text)))
    vague = len(context) < 3 or re.sub(r"[?!.,]", "", text) in {"help", "what should i do", "what is wrong"}
    question_markers = bool(re.search(r"\b(what|how|why|when|which|can|does|should|tell me|explain)\b", text))
    needs_clarification = (
        vague
        or (not primary and not any(i in intents for i in ("general_wellness", "lifestyle_guidance")))
        or not question_markers
    )
    confidence = min(0.99, 0.55 + min(len(primary[3]) / 80, 0.25)) if primary else 0.0
    return MedicalQueryAnalysis(
        topic=primary[2] if primary else None,
        category=primary[1] if primary else None,
        related_entities=related,
        intents=intents,
        context_terms=context,
        describes_existing_condition=bool(_EXISTING_RE.search(text)),
        prevention_or_management=any(i in intents for i in ("prevention", "general_management", "self_care_education")),
        possible_emergency=emergency,
        clarification_needed=needs_clarification,
        vague=vague,
        confidence=confidence,
    )


def plan_medical_queries(question: str, *, max_queries: int = 4) -> tuple[str, ...]:
    """Build bounded topic/intent query variants; never send the full narrative."""
    analysis = analyze_medical_query(question)
    if not analysis.topic:
        return ()
    # Search with the canonical topic label so colloquial aliases such as
    # "stomachache" do not fragment source matching or source caches.
    topic = analysis.topic.replace("_", " ")
    queries = [topic]
    # Retrieve for every explicit intent before spending the query budget on
    # lower-priority related taxonomy terms.
    for intent in analysis.intents:
        suffix = INTENT_SEARCH_TERMS.get(intent)
        if suffix and intent not in {"prognosis_general_information", "follow_up_context"}:
            queries.append(f'"{topic}" {suffix}')
    if "general_management" in analysis.intents or "treatment_education" in analysis.intents:
        queries.append(f'"{topic}" self-care')
    if "self_care_education" in analysis.intents:
        queries.append(f'"{topic}" management')
    if (
        analysis.describes_existing_condition
        and analysis.category == "symptoms"
        and "emergency_warning_signs" not in analysis.intents
        and set(analysis.intents).intersection({"self_care_education", "general_management", "treatment_education"})
    ):
        queries.append(f'"{topic}" when to seek medical care')
    for related in analysis.related_entities[:2]:
        queries.append(related.replace("_", " "))
    return tuple(dict.fromkeys(queries))[: max(1, max_queries)]


def taxonomy_dict() -> dict:
    return {
        "version": "1.0.0",
        "description": "Extensible topic inventory for language routing; taxonomy presence is not evidence coverage.",
        "categories": [
            {"id": category, "topics": [{"id": topic, "aliases": list(aliases)} for topic, aliases in topics.items()]}
            for category, topics in MEDICAL_TAXONOMY.items()
        ],
        "intents": [{"id": key, "cues": list(value)} for key, value in QUESTION_INTENTS.items()],
    }
