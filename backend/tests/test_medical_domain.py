from app.services.rag.medical_domain import analyze_medical_query, plan_medical_queries
from app.services.rag.relevance import assess_source_relevance
from app.services.rag.web_search import WebDocument, _topic_relevance, build_query_plan


def test_taxonomy_understands_conditions_across_domains():
    examples = {
        "What symptoms occur with atrial fibrillation?": ("arrhythmia", "cardiovascular"),
        "How is COPD generally managed?": ("copd", "respiratory"),
        "What causes Crohn's disease?": ("crohn disease", "digestive"),
        "What are common symptoms of multiple sclerosis?": ("multiple sclerosis", "neurological"),
        "How is hypothyroidism diagnosed?": ("hypothyroidism", "endocrine_metabolic"),
        "What is pyelonephritis?": ("kidney infection", "kidney_urinary"),
        "What can help prevent osteoarthritis?": ("osteoarthritis", "musculoskeletal"),
        "What symptoms can occur with psoriasis?": ("psoriasis", "skin"),
        "What are dengue warning signs?": ("dengue", "infectious"),
        "What is anaphylaxis?": ("anaphylaxis", "immune_allergic"),
        "What is colorectal cancer?": ("colorectal cancer", "oncology"),
        "What is endometriosis?": ("endometriosis", "womens_health"),
        "What is erectile dysfunction?": ("erectile dysfunction", "mens_health"),
        "What is glaucoma?": ("glaucoma", "eye_ent"),
        "What are symptoms of PTSD?": ("ptsd", "mental_behavioral"),
        "How are childhood infections prevented?": ("childhood infection", "pediatric"),
        "How can older adults prevent falls?": ("falls prevention", "geriatric"),
        "How can I quit smoking?": ("smoking cessation", "general_preventive"),
        "What can cause shortness of breath?": ("shortness of breath", "symptoms"),
        "How can male hormonal health be supported?": ("male hormonal health", "mens_health"),
        "What is growth development?": ("growth development", "pediatric"),
        "What is falls prevention?": ("falls prevention", "geriatric"),
    }
    for question, (topic, category) in examples.items():
        analysis = analyze_medical_query(question)
        assert analysis.topic == topic
        assert analysis.category == category


def test_intents_change_dynamic_topic_independent_query_plan():
    overview = plan_medical_queries("What is lupus?")
    causes = plan_medical_queries("What can cause lupus?")
    symptoms = plan_medical_queries("What symptoms are associated with lupus?")
    assert overview[0] == causes[0] == symptoms[0] == "lupus"
    assert any("causes" in query for query in causes)
    assert any("symptoms" in query for query in symptoms)
    assert build_query_plan("How is glaucoma diagnosed?").topic == "glaucoma"


def test_cause_and_management_intents_get_separate_bounded_topic_queries():
    question = "I have a stomachache since this morning. What could be the problem and how can I deal with it?"
    analysis = analyze_medical_query(question)
    plan = build_query_plan(question)
    assert {"causes", "general_management", "self_care_education"}.issubset(analysis.intents)
    assert "common_causes" in plan.question_intents
    assert "self_care" in plan.question_intents
    assert len(plan.queries) <= 5
    assert any('"abdominal pain" causes' == query for query in plan.queries)
    assert any('"abdominal pain" management' == query for query in plan.queries)
    assert any('"abdominal pain" self-care' == query for query in plan.queries)


def test_danger_question_is_routed_to_warning_and_care_information():
    question = "Is stomach pain dangerous?"
    analysis = analyze_medical_query(question)
    plan = build_query_plan(question)
    assert analysis.topic == "abdominal pain"
    assert "emergency_warning_signs" in analysis.intents
    assert "warning_signs" in plan.question_intents
    assert any("warning signs" in query or "when to seek" in query for query in plan.queries)


def test_query_analysis_preserves_uncertainty_emergency_and_context_flags():
    vague = analyze_medical_query("What should I do?")
    assert vague.topic is None and vague.clarification_needed and vague.vague
    urgent = analyze_medical_query("I have chest pain and difficulty breathing. What should I do?")
    assert urgent.possible_emergency
    assert urgent.describes_existing_condition
    assert urgent.intents[0] == "emergency_warning_signs"


def test_generic_source_filter_requires_topic_in_source_title():
    question = "What is glaucoma?"
    plan = build_query_plan(question)
    matching = WebDocument(
        "m",
        "Glaucoma",
        "NLM",
        "National Library of Medicine",
        "https://medlineplus.gov/glaucoma.html",
        "Glaucoma information",
        "",
        None,
        None,
        1,
    )
    unrelated = WebDocument(
        "u",
        "Eye Health",
        "NLM",
        "National Library of Medicine",
        "https://medlineplus.gov/eyehealth.html",
        "Mentions glaucoma",
        "",
        None,
        None,
        1,
    )
    assert _topic_relevance(plan, matching) > 0
    assert _topic_relevance(plan, unrelated) == 0


def test_population_specific_infant_page_is_rejected_for_unspecified_adult_symptom_query():
    infant_fever = analyze_medical_query("What can cause fever in an infant?")
    assert infant_fever.topic == "fever"
    assert infant_fever.category == "symptoms"
    decision = assess_source_relevance(
        "What can cause a fever?",
        title="Fever in Infants",
        text="Fever in infants can have several causes.",
        source_name="MedlinePlus",
        publisher="National Library of Medicine",
        source_url="https://medlineplus.gov/infantfever.html",
    )
    assert not decision.accepted
    assert decision.dimensions["population"]["status"] == "unspecified_general_population"
