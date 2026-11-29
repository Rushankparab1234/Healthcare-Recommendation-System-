from app.services.rag.conversation import resolve_follow_up


def test_pronouns_and_follow_up_intents_resolve_to_existing_topic():
    diabetes = resolve_follow_up("I have diabetes. How can I manage it?", {})
    food = resolve_follow_up("What food should I eat?", diabetes.context)
    complications = resolve_follow_up("What complications should I know about?", food.context)
    doctor = resolve_follow_up("What questions should I ask my doctor?", complications.context)
    assert food.resolved and complications.resolved and doctor.resolved
    assert all("diabetes" in result.retrieval_question for result in (food, complications, doctor))


def test_explicit_new_condition_changes_topic_instead_of_contaminating_context():
    diabetes = resolve_follow_up("Tell me about diabetes.", {})
    asthma = resolve_follow_up("What is asthma?", diabetes.context)
    symptoms = resolve_follow_up("What are its symptoms?", asthma.context)
    management = resolve_follow_up("How is it generally managed?", symptoms.context)
    assert asthma.classification == "topic_change"
    assert asthma.topic == "asthma"
    assert symptoms.resolved and management.resolved
    assert "diabetes" not in symptoms.retrieval_question


def test_additional_symptoms_are_retained_and_context_does_not_fill_unknown_population():
    headache = resolve_follow_up("I have a headache.", {})
    fever = resolve_follow_up("What if I also have a fever?", headache.context)
    assert fever.classification == "additional_symptom"
    assert {"headache", "fever"}.issubset(fever.context["topics"])
    assert fever.context["population"] is None


def test_correction_replaces_only_the_negated_symptom_context():
    mixed = resolve_follow_up("I have a headache and fever.", {})
    correction = resolve_follow_up("Actually, I do not have a fever.", mixed.context)
    assert correction.classification == "correction"
    assert "fever" not in correction.context["topics"]
    assert "headache" in correction.context["topics"]


def test_recent_bounded_messages_can_recover_context_without_a_summary():
    result = resolve_follow_up(
        "What can I do to recover from it?",
        {},
        recent_messages=[{"role": "user", "turn_index": 1, "content": "I have a cough."}],
    )
    assert result.resolved
    assert "cough" in result.retrieval_question


def test_rephrased_question_and_same_topic_new_intent_are_distinguished():
    first = resolve_follow_up(
        "I have a stomachache. What could be the problem and how can I deal with it?",
        {},
    )
    rephrased = resolve_follow_up(
        "I have a stomachache. What could be the cause of it?",
        first.context,
    )
    same_topic_new_intent = resolve_follow_up(
        "What warning signs mean stomach pain needs medical care?",
        rephrased.context,
    )
    pronoun_follow_up = resolve_follow_up("How can I deal with it?", first.context)

    assert rephrased.classification == "rephrased_question"
    assert rephrased.resolved
    assert "stomachache" in rephrased.retrieval_question
    assert same_topic_new_intent.classification == "same_topic_new_question"
    assert not same_topic_new_intent.resolved
    assert same_topic_new_intent.topic == "abdominal_pain"
    assert pronoun_follow_up.resolved
    assert "abdominal pain" in pronoun_follow_up.retrieval_question
