import re

EMERGENCY_TERMS = (
    "chest pain",
    "can't breathe",
    "cannot breathe",
    "difficulty breathing",
    "shortness of breath",
    "not breathing",
    "unconscious",
    "suicidal",
    "self harm",
    "want to kill myself",
    "planning to kill myself",
    "going to hurt myself",
    "severe bleeding",
    "severe abdominal pain",
    "pregnant with severe abdominal pain",
    "pregnant and severe abdominal pain",
    "pregnancy with heavy bleeding",
    "pregnant and heavy bleeding",
    "pregnant and have heavy bleeding",
    "abdominal pain and faint",
    "stroke symptoms",
    "stroke",
    "face drooping",
    "severe allergic reaction",
    "anaphylaxis",
    "overdose",
    "poisoning",
    "coughing up blood",
    "vomiting blood",
    "stopped breathing",
    "seizure",
    "sudden severe headache",
    "stiff neck with fever",
    "sudden weakness",
    "infant has a fever",
    "newborn has a fever",
    "baby under 3 months has a fever",
    "baby younger than 3 months has a fever",
    "head injury with repeated vomiting",
    "head injury and loss of consciousness",
    "head injury with confusion",
    "hit my head and vomited",
    "pregnant with severe headache and vision changes",
)

NEGATION_PATTERN = re.compile(r"\b(no|not|denies|without|don't|doesn't|didn't|never)\s+(?:[a-z]+\s){0,3}")


def assess_safety(description: str, severity: str | None = None) -> dict:
    text = (description or "").strip().lower()
    emergency_matches = []
    for term in EMERGENCY_TERMS:
        if term in text:
            prefix = text[max(0, text.find(term) - 30) : text.find(term)]
            if term == "not breathing" or not NEGATION_PATTERN.search(prefix):
                emergency_matches.append(term)
    head_injury = re.search(
        r"\b(?:head injury|head trauma|hit(?:ting)? (?:my|their|his|her|the) head|"
        r"bumped (?:my|their|his|her|the) head|fell and hit (?:my|their|his|her|the) head|"
        r"blow to (?:the )?head)\b",
        text,
    )
    head_injury_red_flag = re.search(
        r"\b(?:confus(?:ed|ion)|loss of consciousness|passed out|repeated vomiting|seizure|"
        r"new weakness|numbness|trouble speaking|difficulty speaking|drowsy)\b",
        text,
    )
    if head_injury and head_injury_red_flag:
        cue_prefix = text[max(0, head_injury_red_flag.start() - 35) : head_injury_red_flag.start()]
        if not NEGATION_PATTERN.search(cue_prefix):
            emergency_matches.append("head injury with neurological warning sign")
    if severity and severity.lower() == "critical":
        emergency_matches.append("critical severity")

    if emergency_matches:
        return {
            "status": "emergency",
            "emergency": True,
            "warning_signs": sorted(set(emergency_matches)),
            "guidance": (
                "Call your local emergency number now or go to the nearest emergency department. "
                "Do not wait for an online response."
            ),
            "normal_ranking_allowed": False,
        }
    if not text:
        return {
            "status": "incomplete",
            "emergency": False,
            "guidance": "Add a symptom description before requesting navigation recommendations.",
            "normal_ranking_allowed": False,
        }
    if len(text.split()) < 3:
        return {
            "status": "ambiguous",
            "emergency": False,
            "guidance": "This description is too brief for useful navigation. Add duration and associated symptoms.",
            "normal_ranking_allowed": False,
        }
    return {
        "status": "review",
        "emergency": False,
        "guidance": "Use these suggestions as healthcare navigation, not a diagnosis.",
        "normal_ranking_allowed": True,
    }
