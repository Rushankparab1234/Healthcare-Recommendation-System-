"""Regression coverage for conservative MedlinePlus XML curation."""

import xml.etree.ElementTree as ET

from app.services.knowledge import answer_from_sources
from app.services.rag.evidence_metadata import classify_passage_evidence, classify_population_metadata
from app.services.rag.retrieval import retrieve_chunks

from scripts.curate_medlineplus_topics import (
    _apply_passage_override,
    classify_passage_intents,
    extract_summary,
    match_topics,
    population_scope,
)


def test_summary_html_preserves_paragraphs_and_associated_list():
    element = ET.fromstring(
        "<full-summary><p>Common causes include:</p><ul><li>Viruses</li><li>Bacteria</li></ul>"
        "<p>Drink water to help ease symptoms.</p></full-summary>"
    )
    summary, passages = extract_summary(element)

    assert "Common causes include" in summary
    assert len(passages) == 2
    assert "Viruses" in passages[0] and "Bacteria" in passages[0]
    assert "Drink water" in passages[1]


def test_summary_passages_are_deduplicated():
    element = ET.fromstring("<full-summary><p>Rest and drink fluids.</p><p>Rest and drink fluids.</p></full-summary>")
    _summary, passages = extract_summary(element)
    assert passages == ["Rest and drink fluids."]


def test_topic_matching_uses_only_exact_title_or_source_synonym():
    records = [
        {
            "topic_id": "1",
            "title": "Rashes",
            "url": "https://medlineplus.gov/rashes.html",
            "language": "English",
            "also_called": ["Skin rash"],
        },
        {
            "topic_id": "2",
            "title": "Nausea and Vomiting",
            "url": "https://medlineplus.gov/nauseaandvomiting.html",
            "language": "English",
            "also_called": [],
        },
        {
            "topic_id": "3",
            "title": "Allergy",
            "url": "https://medlineplus.gov/allergy.html",
            "language": "English",
            "also_called": ["Hypersensitivity"],
        },
    ]

    matched, unmatched = match_topics(records, ["Skin rash", "Nausea", "Vomiting", "Allergies"])

    assert [record["title"] for record in matched] == ["Rashes"]
    assert matched[0]["topic_match_methods"] == {"Skin rash": "verified_also_called_synonym"}
    assert unmatched == ["Nausea", "Vomiting", "Allergies"]


def test_intent_labels_require_passage_evidence_and_topic_relevance():
    assert classify_passage_intents("Infections cause most fevers.", "Fever") == ["causes"]
    assert classify_passage_intents("Drink enough liquids to prevent dehydration.", "Fever") == ["self_care_education"]
    assert classify_passage_intents(
        "Common causes of abdominal pain include infection and inflammation.", "Abdominal Pain"
    ) == ["causes"]
    assert "self_care_education" not in classify_passage_intents("Some medicines may help symptoms.", "Headache")
    assert classify_passage_intents("A rash may develop right away.", "Rashes") == []
    assert "symptoms" in classify_passage_intents(
        "Constipation means having fewer than three bowel movements a week. The stool can be hard and dry.",
        "Constipation",
    )
    assert "symptoms" in classify_passage_intents(
        "A rash is an area of irritated or swollen skin. Many rashes are itchy, red, painful, and irritated.",
        "Rashes",
    )


def test_population_scope_is_retained_per_passage():
    metadata = classify_population_metadata("In infants and young children, symptoms may include dry mouth.")
    assert set(metadata["applies_to"]) == {"infants", "young_children", "children_adolescents"}
    assert set(metadata["population_mentions"]) == {"children_adolescents", "infants", "young_children"}
    assert population_scope("In adults, symptoms may include thirst.") == "adults"


def test_cough_examples_and_child_caveats_do_not_restrict_general_passages():
    cough_cause = classify_population_metadata(
        "Coughing is a reflex. Chronic cough causes include asthma and croup in young children."
    )
    cough_care = classify_population_metadata(
        "Water can help ease your cough. Children under four should not have cough medicine."
    )

    assert cough_cause["applies_to"] == ["general"]
    assert "young_children" in cough_cause["population_mentions"]
    assert cough_cause["caveats_for"] == []
    assert cough_care["applies_to"] == ["general"]
    assert "children_adolescents" in cough_care["caveats_for"]


def test_women_mention_does_not_infer_pregnancy():
    metadata = classify_population_metadata("Hormonal changes in women may trigger migraine.")

    assert metadata["population_mentions"] == ["sex_specific"]
    assert "pregnancy_postpartum" not in metadata["population_mentions"]
    assert metadata["applies_to"] == ["general"]


def test_cause_mentions_do_not_create_self_care_labels_and_medication_is_separate():
    fatigue_causes = classify_passage_evidence(
        "Fatigue can have many causes, including disease and medicines that may cause tiredness.", "Fatigue"
    )
    medication_only = classify_passage_evidence("Some medicines may help symptoms.", "Headache")

    assert "causes" in fatigue_causes["supported_intents"]
    assert "self_care_education" not in fatigue_causes["supported_intents"]
    assert "medication_education" in medication_only["supported_intents"]
    assert "self_care_education" not in medication_only["supported_intents"]


def test_risk_groups_are_not_misclassified_as_self_care_or_applicability_restrictions():
    metadata = classify_passage_evidence(
        (
            "Who is more likely to develop dehydration? Older adults may not feel thirsty. "
            "Children can become ill quickly."
        ),
        "Dehydration",
    )
    population = classify_population_metadata(
        "Who is more likely to develop dehydration? Older adults may not feel thirsty. Children can become ill quickly."
    )

    assert "risk_factors" in metadata["supported_intents"]
    assert "self_care_education" not in metadata["supported_intents"]
    assert population["applies_to"] == ["general"]
    assert {"older_adults", "children_adolescents"} <= set(population["population_mentions"])


def test_pending_override_is_not_applied_without_human_approval():
    original = {"applies_to": ["general"], "population_review_status": "auto_classified"}
    pending = {"demo:passage:1": {"review_status": "pending_human_review", "population": {"applies_to": ["adults"]}}}
    approved = {
        "demo:passage:1": {
            "review_status": "human_approved",
            "reviewer": "maintainer",
            "reviewed_at": "2026-11-29",
            "rationale": "The source explicitly states this section is for adults.",
            "population": {"applies_to": ["adults"]},
        }
    }

    assert (
        _apply_passage_override("demo:passage:1", original, pending)["population_review_status"] == "needs_human_review"
    )
    assert _apply_passage_override("demo:passage:1", original, approved)["applies_to"] == ["adults"]


def test_persisted_xml_passages_support_relevant_intents_and_abstain_on_gaps():
    causes = retrieve_chunks("What could cause a headache?", top_k=8)
    care = retrieve_chunks("How should I deal with my headache?", top_k=8)
    abdominal_causes = retrieve_chunks("What could cause abdominal pain?", top_k=8)
    abdominal_care = retrieve_chunks("What can help with abdominal pain?", top_k=8)
    fever_causes = retrieve_chunks("What can cause a fever?", top_k=8)
    cough_care = retrieve_chunks("What can help with a cough?", top_k=8)
    headache_warning = retrieve_chunks("What warning signs with a headache need medical care?", top_k=8)
    cold_child_care = retrieve_chunks("What self-care can help a child with the common cold?", top_k=8)
    cold_prevention = retrieve_chunks("Can the common cold be prevented?", top_k=8)
    infant_dehydration = retrieve_chunks("What are symptoms of dehydration in an infant?", top_k=8)
    pregnancy_migraine = retrieve_chunks(
        "What pregnancy-specific information does the source give about migraine?", top_k=8
    )

    assert any("Tension headaches are due" in item.text for item in causes)
    assert any("lifestyle changes" in item.text and item.title == "Headache" for item in care)
    assert not any("Migraine" in item.title for item in causes)
    assert abdominal_causes == []
    assert abdominal_care == []
    assert any("Infections cause most fevers" in item.text for item in fever_causes)
    assert not any("Treatment depends on the cause" in item.text for item in fever_causes)
    assert any("Water can help ease your cough" in item.text for item in cough_care)
    assert any("headache" in item.text.casefold() and item.title == "Headache" for item in headache_warning)
    assert any("children" in item.text.casefold() for item in cold_child_care)
    assert any("reduce your risk" in item.text.casefold() for item in cold_prevention)
    assert len(infant_dehydration) == 1 and "infants and young children" in infant_dehydration[0].text.casefold()
    assert pregnancy_migraine == []


def test_answer_citations_are_source_deduplicated():
    result = answer_from_sources("What can cause a fever?")

    source_ids = [item["id"] for item in result["sources"]]
    assert len(source_ids) == len(set(source_ids))
