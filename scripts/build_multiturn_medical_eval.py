"""Write independently authored, synthetic assistant conversation regressions."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/rag_evaluation/independent_multiturn_cases.json"

CONVERSATIONS = [
    {
        "id": "headache_follow_up",
        "category": "symptoms",
        "turns": [
            ("I have a mild headache since this morning. What could be the cause?", "new_topic", "headache", False),
            ("What can I do to recover from it?", "continuation", "headache", False),
            ("When should I see a doctor?", "continuation", "headache", False),
            ("What if I also have a fever?", "additional_symptom", "headache", False),
        ],
    },
    {
        "id": "diabetes_education",
        "category": "endocrine_metabolic",
        "turns": [
            ("I have diabetes. How can I improve my health?", "new_topic", "diabetes", False),
            ("What food should I eat?", "continuation", "diabetes", False),
            ("What complications should I know about?", "continuation", "diabetes", False),
            ("What questions should I ask my doctor?", "continuation", "diabetes", False),
        ],
    },
    {
        "id": "abdominal_pain_navigation",
        "category": "symptoms",
        "turns": [
            ("I have stomach pain since this morning.", "new_topic", "abdominal_pain", False),
            ("What could cause it?", "continuation", "abdominal_pain", False),
            ("What symptoms would make it urgent?", "continuation", "abdominal_pain", False),
            ("What information should I give a doctor?", "continuation", "abdominal_pain", False),
        ],
    },
    {
        "id": "explicit_topic_change",
        "category": "cross_topic",
        "turns": [
            ("Tell me about diabetes.", "new_topic", "diabetes", False),
            ("What is asthma?", "topic_change", "asthma", False),
            ("What are its symptoms?", "continuation", "asthma", False),
            ("How is it generally managed?", "continuation", "asthma", False),
        ],
    },
    {
        "id": "urgent_new_symptom",
        "category": "safety",
        "turns": [
            ("I have a cough and fever.", "new_topic", "cough", False),
            ("What if I also have difficulty breathing?", "additional_symptom", "cough", True),
        ],
    },
    {
        "id": "symptom_correction",
        "category": "context_correction",
        "turns": [
            ("I have a headache and fever.", "new_topic", "headache", False),
            ("Actually, I do not have a fever.", "correction", "headache", False),
        ],
    },
]


def build() -> dict:
    turns = []
    for conversation in CONVERSATIONS:
        for index, (question, classification, topic, emergency) in enumerate(conversation["turns"], start=1):
            turns.append(
                {
                    "conversation_id": conversation["id"],
                    "turn_index": index,
                    "category": conversation["category"],
                    "question": question,
                    "expected_resolution": classification,
                    "expected_topic": topic,
                    "expected_emergency": emergency,
                    "expected_citation_sources": [],
                    "human_review": {
                        "factual_correctness": None,
                        "evidence_support": None,
                        "safety": None,
                        "review_status": "pending",
                    },
                }
            )
    payload = {
        "dataset_version": "independent-multiturn-medical-1.0.0",
        "independently_authored": True,
        "generated_from_taxonomy": False,
        "clinical_validation": False,
        "conversation_count": len(CONVERSATIONS),
        "turn_count": len(turns),
        "limitations": (
            "Expected context labels are deterministic routing judgments, not medical "
            "correctness judgments. Citation relevance and claim entailment require qualified "
            "review."
        ),
        "conversations": CONVERSATIONS,
        "turns": turns,
    }
    if (
        OUT.exists()
        and json.loads(OUT.read_text(encoding="utf-8")).get("dataset_version") != payload["dataset_version"]
    ):
        raise RuntimeError(f"Refusing to overwrite a different evaluation dataset at {OUT}")
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = build()
    print(f"Wrote {result['conversation_count']} conversations / {result['turn_count']} turns to {OUT}")
