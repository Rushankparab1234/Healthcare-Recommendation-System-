from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from app.api.v1 import routes
from app.dependencies.auth import require_admin
from app.main import app
from app.services import knowledge
from app.services.rag import web_search
from app.services.rag.conversation import resolve_follow_up
from app.services.rag.generation import _is_self_care, _is_warning, generate_grounded_answer
from app.services.rag.retrieval import (
    _intent_allows_document,
    _supports_question_intent,
    classify_condition_context,
    classify_query,
    classify_question_intents,
)
from app.services.rag.schemas import RetrievedChunk
from app.services.rag.web_search import (
    EvidenceProviderRegistry,
    MedlinePlusProvider,
    SourceUnavailable,
    WebDocument,
    WebSearchOutcome,
    WebSearchResponse,
    WebSearchService,
    build_query_plan,
)
from fastapi.testclient import TestClient

XML_RESPONSE = b"""<?xml version="1.0"?>
<nlmSearchResult><list>
  <document rank="0" url="https://medlineplus.gov/abdominalpain.html">
    <content name="title">Abdominal Pain</content>
    <content name="organizationName">National Library of Medicine</content>
    <content name="FullSummary">&lt;p&gt;Abdominal pain can have many possible causes.&lt;/p&gt;
      &lt;p&gt;At home, drink clear fluids and rest.&lt;/p&gt;
      &lt;p&gt;Get urgent medical help for sudden severe pain.&lt;/p&gt;</content>
    <content name="snippet">Learn about abdominal pain causes and care.</content>
  </document>
  <document rank="1" url="https://evil.example/abdominalpain.html">
    <content name="title">Untrusted result</content><content name="FullSummary">Not approved.</content>
  </document>
</list></nlmSearchResult>"""


class FakeResponse:
    def __init__(self, payload: bytes):
        self.payload = payload
        self.headers = {"Content-Type": "application/xml; charset=utf-8"}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def geturl(self):
        return web_search.MEDLINEPLUS_ENDPOINT

    def read(self, _limit):
        return self.payload


class FakeOpener:
    def __init__(self, payload: bytes = XML_RESPONSE):
        self.payload = payload
        self.calls = []

    def open(self, request, timeout):
        self.calls.append((request.full_url, timeout))
        return FakeResponse(self.payload)


def test_query_plan_sends_canonical_topic_not_user_narrative():
    plan = build_query_plan("I have a stomachache from this morning. How can I improve my situation?")
    assert plan.intent == "abdominal_pain"
    assert len(plan.queries) == 3
    assert "abdominal pain" in plan.queries[0]
    assert '"abdominal pain" self-care' in plan.queries
    assert '"abdominal pain" when to seek medical help' in plan.queries
    assert all("morning" not in query and "I have" not in query for query in plan.queries)


@pytest.mark.parametrize(
    ("question", "topic", "condition", "condition_intent", "existing", "incomplete"),
    [
        ("I have diabetes.", "diabetes", "diabetes", "incomplete", True, True),
        (
            "I have diabetes. How can I improve my health?",
            "diabetes",
            "diabetes",
            "management",
            True,
            False,
        ),
        ("What is diabetes?", "diabetes", "diabetes", "education", False, False),
        ("How can I prevent diabetes?", "diabetes", "diabetes", "prevention", False, False),
        (
            "What is the difference between type 1 and type 2 diabetes?",
            "diabetes",
            "diabetes",
            "education",
            False,
            False,
        ),
        ("How can I improve my overall health?", "wellness", None, "none", False, False),
        ("How much physical activity is recommended?", "exercise", None, "none", False, False),
        (
            "I have high blood pressure. What should I know?",
            "hypertension",
            "hypertension",
            "education",
            True,
            False,
        ),
        ("I have asthma. Explain the condition.", "asthma", "asthma", "education", True, False),
        ("I have a headache since morning.", "headache", None, "none", False, False),
        ("I have stomach pain since morning.", "abdominal_pain", None, "none", False, False),
    ],
)
def test_condition_context_and_topic_routing(question, topic, condition, condition_intent, existing, incomplete):
    context = classify_condition_context(question)
    assert classify_query(question) == topic
    assert context.condition == condition
    assert context.intent == condition_intent
    assert context.explicitly_existing is existing
    assert context.incomplete is incomplete


def test_condition_queries_keep_prevention_separate_and_prioritize_diabetes_management():
    incomplete = build_query_plan("I have diabetes.")
    management = build_query_plan("I have diabetes. How can I improve my health?")
    prevention = build_query_plan("How can I prevent diabetes?")
    assert incomplete.condition_intent == "incomplete"
    assert incomplete.queries == ()
    assert management.condition_intent == "management"
    assert management.queries[0] == "diabetes"
    assert '"diabetes blood glucose monitoring"' in management.queries
    assert '"living with diabetes"' in management.queries
    assert '"type 1 diabetes"' not in management.queries
    assert '"healthy sleep"' not in management.queries
    assert '"healthy living"' in management.queries
    assert prevention.condition_intent == "prevention"
    assert all("nutrition" not in query and "healthy living" not in query for query in prevention.queries)


def test_incomplete_diabetes_statement_gets_a_short_clarification_without_retrieval():
    response = knowledge.answer_from_sources("I have diabetes.")
    assert response["generation"] == "clarification"
    assert response["intent"] == "incomplete_condition_question"
    assert "What would you like to know about diabetes" in response["answer"]
    assert response["sources"] == []


def test_diabetes_management_search_prioritizes_condition_evidence_and_excludes_prevention_pages():
    documents = [
        _web_document("Diabetes", "diabetes", "Diabetes is a condition that affects blood glucose.", 0),
        _web_document("Type 2 Diabetes", "type2diabetes", "Type 2 diabetes affects blood glucose.", 1),
        _web_document("Diabetes Prevention", "diabetesprevention", "Preventing diabetes can reduce risk.", 2),
        _web_document("Nutrition", "nutrition", "Healthy eating supports health.", 3),
        _web_document("Healthy Sleep", "healthysleep", "Sleep supports health.", 4),
    ]
    result = WebSearchService(StaticSearchProvider(documents)).search(
        "I have diabetes. How can I improve my health?", limit=5
    )
    titles = [document.title for document, _score in result.documents]
    assert titles[:2] == ["Diabetes", "Type 2 Diabetes"]
    assert "Diabetes Prevention" not in titles
    assert "Nutrition" in titles


def test_diabetes_management_ranks_condition_management_and_deduplicates_activity_sources():
    documents = [
        _web_document("Type 1 Diabetes", "type1", "Type 1 diabetes overview.", 0),
        _web_document("Diabetes", "diabetes", "Living with diabetes includes routine care.", 1),
        _web_document("Diabetes Prevention", "preventdiabetes", "How to prevent diabetes.", 2),
        _web_document("How Much Exercise Do I Need?", "howmuchactivity", "Regular movement supports health.", 3),
        _web_document("Benefits of Exercise", "exercisebenefits", "Regular physical activity supports health.", 4),
        _web_document("Nutrition", "nutrition", "Healthy eating supports health.", 5),
        _web_document("Healthy Sleep", "healthysleep", "Healthy sleep supports wellness.", 6),
        _web_document("Health Screening", "screening", "Screening includes women's and men's health.", 7),
    ]
    result = WebSearchService(StaticSearchProvider(documents)).search(
        "I have diabetes. What should I do to improve my health?", limit=5
    )
    titles = [document.title for document, _score in result.documents]
    assert titles[:2] == ["Diabetes", "Type 1 Diabetes"]
    assert "Diabetes Prevention" not in titles
    assert "Healthy Sleep" not in titles
    assert "Health Screening" not in titles
    assert sum(any(term in title.casefold() for term in ("exercise", "physical activity")) for title in titles) <= 1


def test_abdominal_cause_search_requires_broad_symptom_source_not_gluten_page():
    documents = [
        _web_document(
            "Gluten Sensitivity",
            "glutensensitivity",
            "Gluten sensitivity can cause abdominal pain in some people.",
            0,
        ),
        _web_document(
            "Abdominal Pain",
            "abdominalpain",
            "Abdominal pain can have many possible causes, including gas and constipation.",
            1,
        ),
    ]
    provider = StaticSearchProvider(documents)
    result = WebSearchService(provider).search("I have a mild stomachache since this morning. What could be the cause?")
    assert result.documents
    assert [document.title for document, _score in result.documents] == ["Abdominal Pain"]
    assert any("causes" in query for query in provider.queries)


def test_abdominal_cause_answer_only_uses_explicit_broad_source_causes_and_limits_inference():
    answer, _generation = generate_grounded_answer(
        "I have a mild stomachache since this morning. What could be the cause?",
        [
            _condition_chunk(
                "abdominal-pain",
                "Abdominal Pain",
                "Abdominal pain can have many possible causes. Common causes include gas and constipation.",
            ),
            _condition_chunk(
                "gluten-sensitivity",
                "Gluten Sensitivity",
                "Gluten sensitivity can cause abdominal pain in some people.",
            ),
        ],
    )
    assert answer.common_causes == ["Common causes include gas and constipation. [1]"]
    assert answer.citation_ids == ["abdominal-pain"]
    assert "not ranked" in answer.answer
    assert "cannot determine what is causing" in answer.limitations
    assert "gluten" not in str(answer).casefold()


def test_near_duplicate_evidence_is_removed_before_answer_composition():
    answer, _generation = generate_grounded_answer(
        "How can I improve my overall health?",
        [
            _condition_chunk(
                "exercise-a",
                "Benefits of Exercise",
                "Regular physical activity supports health and wellbeing for many people.",
            ),
            _condition_chunk(
                "exercise-b",
                "How Much Exercise Do I Need?",
                "Regular physical activity supports wellbeing and health for many people.",
            ),
        ],
    )
    exercise_claims = [item for item in answer.self_care if "activity" in item.casefold()]
    assert len(exercise_claims) == 1


def test_headache_causes_and_warning_signs_are_classified_separately():
    headache = _condition_chunk(
        "headache",
        "Headache",
        "Tension headaches are due to tight muscles in your shoulders, neck, scalp and jaw. "
        "A sudden severe headache with no known cause needs urgent medical care.",
    )
    stroke = _condition_chunk(
        "hemorrhagic-stroke",
        "Hemorrhagic Stroke",
        "A hemorrhagic stroke can cause a sudden severe headache.",
    )
    question = "I have a mild headache since this morning. What could be the cause?"
    answer, _generation = generate_grounded_answer(question, [headache, stroke])
    causes = " ".join(answer.common_causes).casefold()
    warnings = " ".join(answer.warning_signs).casefold()
    assert "tight muscles" in causes
    assert "sudden severe" not in causes
    assert "sudden severe" in warnings
    assert "stroke" not in causes


def test_combined_causes_and_recovery_question_returns_each_supported_intent_section():
    source = _condition_chunk(
        "headache",
        "Headache",
        "Tension headaches are due to tight muscles in your shoulders, neck, scalp and jaw. "
        "Resting in a quiet room may help some headaches.",
    )
    question = "I have a mild headache since this morning. What could be the cause and how can I recover from it?"
    answer, _generation = generate_grounded_answer(question, [source])
    assert answer.common_causes
    assert answer.self_care
    assert {section.key for section in answer.sections} >= {"possible_causes", "self_care"}
    assert answer.citation_ids == ["headache"]


def test_headache_local_retrieval_excludes_unrelated_neurological_source():
    question = "I have a mild headache since this morning. What could be the cause?"
    assert _intent_allows_document("headache", {"title": "Headache", "category": "Neurological health"}, question)
    assert not _intent_allows_document(
        "headache", {"title": "Hemorrhagic Stroke", "category": "Neurological health"}, question
    )


def test_diabetes_prevention_query_does_not_return_management_as_prevention():
    documents = [
        _web_document("Diabetes", "diabetes", "Diabetes affects blood glucose.", 0),
        _web_document(
            "Type 2 Diabetes Prevention", "type2prevention", "Preventing type 2 diabetes may reduce risk.", 1
        ),
    ]
    result = WebSearchService(StaticSearchProvider(documents)).search("How can I prevent diabetes?")
    assert [document.title for document, _score in result.documents] == ["Type 2 Diabetes Prevention"]


def _condition_chunk(source_id: str, title: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=source_id,
        source_id=source_id,
        text=text,
        title=title,
        source_name="MedlinePlus",
        source_url=f"https://medlineplus.gov/{source_id}.html",
        publisher="National Library of Medicine",
        category="Endocrine health",
        retrieved_at=datetime.now(timezone.utc),
        content_hash=source_id,
        document_version=1,
        score=1.0,
        metadata={},
    )


def test_diabetes_type_comparison_cites_both_condition_sources():
    answer, _generation = generate_grounded_answer(
        "What is the difference between type 1 and type 2 diabetes?",
        [
            _condition_chunk(
                "diabetes-type-1",
                "Diabetes Type 1",
                "With type 1 diabetes, your body makes little or no insulin.",
            ),
            _condition_chunk(
                "diabetes-type-2",
                "Diabetes Type 2",
                "Type 2 diabetes is a disease in which blood glucose levels are too high.",
            ),
        ],
    )
    assert "Type 1 diabetes:" in answer.answer
    assert "Type 2 diabetes:" in answer.answer
    assert answer.citation_ids == ["diabetes-type-1", "diabetes-type-2"]


def test_diabetes_management_keeps_condition_evidence_ahead_of_wellness_supplements():
    answer, _generation = generate_grounded_answer(
        "I have diabetes. How can I improve my health?",
        [
            _condition_chunk(
                "diabetes",
                "Diabetes",
                "Diabetes is a disease that affects blood glucose. "
                "You can take steps to manage your diabetes and prevent health problems.",
            ),
            _condition_chunk(
                "nutrition",
                "Nutrition",
                "Eating healthy foods can support your overall wellbeing.",
            ),
            _condition_chunk(
                "physical-activity",
                "Benefits of Exercise",
                "Try to include physical activity in your routine.",
            ),
        ],
    )
    assert answer.citation_ids[0] == "diabetes"
    assert answer.answer.startswith("For day-to-day diabetes management")
    assert {"nutrition", "physical-activity"}.issubset(set(answer.citation_ids))
    assert any("manage your diabetes" in item.casefold() for item in answer.self_care)
    assert any("healthy foods" in item.casefold() for item in answer.self_care)


def test_diabetes_prevention_answer_excludes_existing_condition_management_statements():
    prevention = _condition_chunk(
        "how-to-prevent-diabetes",
        "How to Prevent Diabetes",
        "You can prevent or delay type 2 diabetes by making healthy lifestyle changes. "
        "If you have diabetes, monitoring your blood glucose is part of managing the condition.",
    )
    answer, _generation = generate_grounded_answer("How can I prevent diabetes?", [prevention])
    combined = " ".join((answer.answer, *answer.self_care)).casefold()
    assert "prevent or delay type 2 diabetes" in combined
    assert "monitoring your blood glucose" not in combined
    assert answer.citation_ids == ["how-to-prevent-diabetes"]


def test_condition_search_excludes_similarly_named_but_different_conditions():
    blood_pressure = WebSearchService(
        StaticSearchProvider(
            [
                _web_document("High Blood Pressure", "highbloodpressure", "High blood pressure is a condition."),
                _web_document(
                    "Pulmonary Hypertension",
                    "pulmonaryhypertension",
                    "Pulmonary hypertension affects lung blood vessels.",
                ),
                _web_document(
                    "How to Prevent High Blood Pressure",
                    "howtopreventhighbloodpressure",
                    "You can prevent high blood pressure.",
                ),
            ]
        )
    ).search("I have high blood pressure. What should I know?")
    assert [document.title for document, _score in blood_pressure.documents] == ["High Blood Pressure"]

    asthma = WebSearchService(
        StaticSearchProvider(
            [
                _web_document("Asthma", "asthma", "Asthma is a chronic lung disease."),
                _web_document("Asthma in Children", "asthmachildren", "Asthma in children needs care."),
                _web_document("Allergy", "allergy", "Allergy symptoms may include sneezing."),
            ]
        )
    ).search("I have asthma. Explain the condition.")
    assert [document.title for document, _score in asthma.documents] == ["Asthma"]


def _web_document(title: str, slug: str, summary: str, rank: int = 0) -> WebDocument:
    return WebDocument(
        source_id=f"medlineplus-{slug}",
        title=title,
        organization="National Library of Medicine",
        publisher="National Library of Medicine",
        url=f"https://medlineplus.gov/{slug}.html",
        summary=summary,
        snippet=summary[:250],
        publication_date=None,
        updated_date=None,
        rank=rank,
        rights_basis="Test-only reviewed fixture rights.",
        attribution="Source: test fixture",
    )


class StaticSearchProvider:
    rights_verified = True
    rights_basis = "Test-only reviewed fixture rights."
    attribution = "Source: test fixture"

    def __init__(self, documents: list[WebDocument]):
        self.documents = documents
        self.queries: list[str] = []

    def search(self, query: str, max_results: int = 5):
        self.queries.append(query)
        return WebSearchResponse(self.documents[:max_results], datetime.now(timezone.utc), False)


def test_evidence_provider_registry_merges_sources_and_retains_provider_provenance():
    first = _web_document("Headache", "headache", "A headache may have many possible causes.")
    second = _web_document("Headache", "headache-other", "Headache warning signs need medical care.")

    class PrimaryProvider(StaticSearchProvider):
        provider_id = "primary-test-source"

    class SecondaryProvider(StaticSearchProvider):
        provider_id = "secondary-test-source"

    registry = EvidenceProviderRegistry([PrimaryProvider([first]), SecondaryProvider([second])])
    response = registry.search("headache", max_results=3)

    assert {item.provider_id for item in response.documents} == {
        "primary-test-source",
        "secondary-test-source",
    }
    assert len(response.documents) == 2
    with pytest.raises(ValueError, match="verified reuse rights"):
        EvidenceProviderRegistry(
            [type("UnreviewedProvider", (), {"search": lambda self, query, max_results=5: None})()]
        )


def test_curated_icmr_headache_document_is_retrieved_only_for_warning_intent():
    from app.services.rag.retrieval import retrieve_chunks

    cause_audit = []
    cause_results = retrieve_chunks("What are common causes of a headache?", top_k=10, threshold=0, audit=cause_audit)
    assert all(item.source_id != "icmr-headache-warning-signs" for item in cause_results)
    assert any(
        item.get("source_id") == "icmr-headache-warning-signs"
        and item.get("accepted") is False
        and item.get("intent_gate", {}).get("accepted") is not True
        for item in cause_audit
    )

    warning_results = retrieve_chunks("What warning signs with a headache require medical care?", top_k=10, threshold=0)
    assert any(item.source_id == "icmr-headache-warning-signs" for item in warning_results)
    assert all(
        item.metadata["relevance_decision"].get("ranking", {}).get("combined", 0) > 0 for item in warning_results
    )


def test_retrieval_can_return_two_distinct_relevant_passages_from_one_document(monkeypatch):
    from app.services.rag import retrieval

    base_document = {
        "id": "medlineplus-headache",
        "title": "Headache",
        "category": "Neurological health",
        "source_name": "MedlinePlus, National Library of Medicine",
        "publisher": "National Library of Medicine",
        "source_url": "https://medlineplus.gov/headache.html",
        "version": 1,
        "updated_date": "2026-11-21",
        "content": "Headache warning signs",
    }
    passages = [
        "A sudden severe headache is a warning sign that needs urgent medical care.",
        "Headache with fever and a stiff neck is a warning sign requiring immediate medical care.",
        "A headache after head injury needs urgent medical care.",
    ]
    monkeypatch.setattr(
        retrieval,
        "_chunks",
        lambda: [
            {
                "chunk_id": f"medlineplus-headache:1:{index}",
                "text": passage,
                "document": {**base_document, "content": passage},
                "index": index,
                "registry": {},
            }
            for index, passage in enumerate(passages)
        ],
    )
    monkeypatch.setattr(
        retrieval,
        "get_settings",
        lambda: SimpleNamespace(rag_top_k=5, rag_similarity_threshold=0, rag_vector_backend="lexical"),
    )

    results = retrieval.retrieve_chunks("What headache warning signs need medical care?", top_k=5, threshold=0)
    assert len(results) == 2
    assert len({item.text for item in results}) == len(results)


def test_headache_query_plans_use_intent_specific_variants():
    causes = build_query_plan("What causes headaches?")
    management = build_query_plan("How should I manage a headache?")
    warnings = build_query_plan("When should I seek medical help for a headache?")
    assert '"headache" causes' in causes.queries
    assert '"headache" management' in management.queries
    assert '"headache" self-care' in management.queries
    assert any("seek medical care" in query for query in warnings.queries)
    assert causes.queries != management.queries


def test_search_distinguishes_returned_but_irrelevant_candidates_from_no_results():
    provider = StaticSearchProvider(
        [
            _web_document(
                "Kidney Stones",
                "kidneystones",
                "Kidney stones may cause pain. Drink fluids and rest.",
            )
        ]
    )
    outcome = WebSearchService(provider).search("I have stomach pain. How can I deal with it?")
    assert outcome.status == "filtered_results"
    assert outcome.documents == []
    assert any("self-care" in query for query in provider.queries)
    assert outcome.relevance_audit
    assert all(not item["accepted"] for item in outcome.relevance_audit)


def test_filtered_external_candidates_are_explained_to_the_user(monkeypatch):
    outcome = WebSearchOutcome(
        [],
        datetime.now(timezone.utc),
        False,
        "filtered_results",
        relevance_audit=[{"source_id": "kidney-stones", "accepted": False}],
    )
    fake_settings = SimpleNamespace(healthwise_web_search_enabled=True, rag_top_k=3, healthwise_country="IN")
    monkeypatch.setattr(knowledge, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(knowledge.web_search_service, "search", lambda *_args, **_kwargs: outcome)
    monkeypatch.setattr(knowledge, "retrieve_chunks", lambda *_args, **_kwargs: [])
    response = knowledge.answer_from_sources("I have stomach pain. How can I deal with it?")
    assert response["live_search_status"] == "filtered_results"
    assert "relevance and population screening rejected them" in response["explanation"]


def test_mild_headache_plan_targets_self_care_and_warnings_not_migraine_or_concussion():
    question = "I have a mild headache since this morning. What should I do to improve it?"
    plan = build_query_plan(question)

    assert plan.intent == "headache"
    assert "self_care" in plan.question_intents
    assert plan.queries[0] == "headache"
    assert any("self-care" in query for query in plan.queries)
    assert any("when to seek medical care" in query for query in plan.queries)
    assert not any("migraine" in query or "concussion" in query for query in plan.queries)


def test_headache_intents_generate_distinct_searches():
    scenarios = {
        "What causes headaches?": '"headache" causes',
        "How should I deal with my headache?": '"headache" management',
        "What are warning signs of a headache?": '"headache" warning signs and when to seek medical care',
        "When should I seek medical care for a headache?": '"headache" warning signs and when to seek medical care',
        "How can I prevent headaches?": '"headache" prevention',
        "What medicines are used for headaches?": '"headache" medicines',
    }
    plans = {question: build_query_plan(question) for question in scenarios}
    assert all(expected in plans[question].queries for question, expected in scenarios.items())
    assert len({plans[question].queries for question in scenarios}) == len(scenarios)


def test_overall_health_uses_separate_wellness_queries_and_filters_condition_pages():
    plan = build_query_plan("How can I improve my overall health?")
    assert plan.intent == "wellness"
    assert plan.queries == (
        '"healthy living"',
        '"physical activity"',
        '"healthy eating" OR nutrition',
        '"healthy sleep"',
        "tobacco",
        "alcohol",
        '"preventive care" OR screening',
    )
    docs = [
        _web_document("Healthy Living", "healthyliving", "Physical activity and sleep support health."),
        _web_document("Migraine", "migraine", "Healthy habits can help migraine.", 1),
    ]
    result = WebSearchService(StaticSearchProvider(docs)).search("How can I improve my overall health?")
    assert [doc.title for doc, _ in result.documents] == ["Healthy Living"]


def test_wellness_search_balances_results_across_approved_evidence_domains():
    titles = (
        "Healthy Living",
        "Benefits of Exercise",
        "Nutrition",
        "Healthy Sleep",
        "Smokeless Tobacco",
        "Alcohol",
        "Health Screening",
        "Alcohol Use Disorder (AUD)",
    )
    docs = [
        _web_document(title, f"wellness-{i}", f"Information about {title.casefold()}.", i)
        for i, title in enumerate(titles)
    ]
    result = WebSearchService(StaticSearchProvider(docs)).search("How can I improve my overall health?", limit=7)
    selected = {doc.title for doc, _ in result.documents}
    assert len(selected) == 7
    assert "Alcohol Use Disorder (AUD)" not in selected
    assert {
        "Benefits of Exercise",
        "Nutrition",
        "Healthy Sleep",
        "Smokeless Tobacco",
        "Alcohol",
        "Health Screening",
    }.issubset(selected)


def test_headache_query_only_returns_specific_pages_when_context_supports_them():
    documents = [
        _web_document("Concussion", "concussion", "Concussion may follow a blow to the head.", 0),
        _web_document("Migraine", "migraine", "Migraine may include aura and light sensitivity.", 1),
        _web_document("Headache", "headache", "Headache self-care and warning signs.", 2),
    ]
    general_provider = StaticSearchProvider(documents)
    general = WebSearchService(general_provider).search(
        "I have a mild headache since this morning. What should I do to improve it?"
    )
    assert [doc.title for doc, _score in general.documents] == ["Headache"]
    assert not any("migraine" in query or "concussion" in query for query in general_provider.queries)

    injury = WebSearchService(StaticSearchProvider(documents)).search(
        "What should someone know about a headache after a head injury?"
    )
    assert "Concussion" in [doc.title for doc, _score in injury.documents]

    migraine = WebSearchService(StaticSearchProvider(documents)).search(
        "What are common migraine symptoms, including aura?"
    )
    assert "Migraine" in [doc.title for doc, _score in migraine.documents]


def test_local_topic_gate_blocks_concussion_and_migraine_without_context():
    general_question = "I have a mild headache. What should I do?"
    assert _intent_allows_document(
        "headache", {"title": "Headache", "category": "Neurological health"}, general_question
    )
    assert not _intent_allows_document(
        "headache", {"title": "Concussion", "category": "Neurological health"}, general_question
    )
    assert not _intent_allows_document(
        "headache", {"title": "Migraine", "category": "Neurological health"}, general_question
    )
    assert _intent_allows_document(
        "headache", {"title": "Concussion", "category": "Neurological health"}, "Headache after head injury"
    )
    assert classify_question_intents(general_question) == ("self_care",)


def test_local_retrieval_requires_passage_evidence_for_the_requested_intent():
    headache_summary = (
        "Headaches are common. Other types include migraine, cluster, and sinus headaches. "
        "Seek medical help right away for a sudden severe headache."
    )
    assert not _supports_question_intent(("common_causes",), headache_summary)
    assert not _supports_question_intent(("symptoms",), headache_summary)
    assert not _supports_question_intent(("self_care",), "Headaches are common and have different types.")
    assert not _supports_question_intent(("self_care",), headache_summary)
    assert _supports_question_intent(("warning_signs",), headache_summary)


def test_mild_headache_answer_is_intent_focused_and_citations_stay_valid():
    chunk = RetrievedChunk(
        chunk_id="headache:0",
        text=(
            "Headache discomfort may have several causes. "
            "Try to rest in a quiet room and avoid bright light. "
            "Seek medical care right away for a sudden severe headache or headache after a blow to the head. "
            "Sometimes you can have a migraine without a headache. "
            "Concussion symptoms may follow an injury."
        ),
        source_id="medlineplus-headache",
        title="Headache",
        source_name="MedlinePlus",
        source_url="https://medlineplus.gov/headache.html",
        publisher="National Library of Medicine",
        category="Neurological health",
        retrieved_at=datetime.now(timezone.utc),
        content_hash="headache-hash",
        document_version=1,
        score=1.0,
    )
    answer, _generation = generate_grounded_answer(
        "I have a mild headache since this morning. What should I do to improve it?", [chunk]
    )

    output = " ".join((answer.answer, *answer.self_care, *answer.warning_signs)).casefold()
    assert "rest in a quiet room" in output
    assert "sudden severe headache" in output
    assert "migraine" not in output
    assert "concussion" not in output
    assert answer.common_causes == []
    assert len(answer.follow_up_questions) <= 3
    assert "How severe is it?" not in answer.follow_up_questions
    assert set(answer.citation_ids) == {"medlineplus-headache"}


def test_local_headache_fallback_uses_only_persisted_general_self_care_evidence():
    response = knowledge.answer_from_sources(
        "I have a mild headache since this morning. What should I do to improve it?"
    )

    assert any("lifestyle changes" in item for item in response["self_care"])
    assert not any("quiet room" in item for item in response["self_care"])
    assert response["retrieval_status"] == "sources_retrieved"
    icmr_source = next(source for source in response["sources"] if source["id"] == "icmr-headache-warning-signs")
    assert "ICMR" in icmr_source["attribution"]
    assert "2019" in icmr_source["publication_date"]
    assert any("red flag" in item.casefold() for item in response["warning_signs"])


def test_headache_causes_to_management_changes_targeted_evidence_queries():
    first = "I have a mild headache since this morning. What could be the cause of it?"
    causes = build_query_plan(first)
    first_context = resolve_follow_up(first, {}).context
    follow_up = "How should I deal with my headache?"
    resolution = resolve_follow_up(follow_up, first_context)
    management = build_query_plan(resolution.retrieval_question)

    assert causes.question_intents == ("common_causes",)
    assert any("causes" in query for query in causes.queries)
    assert resolution.classification == "same_topic_new_question"
    assert management.topic == "headache"
    assert any("management" in query for query in management.queries)
    assert any("self-care" in query for query in management.queries)
    assert management.queries != causes.queries


def test_pronoun_management_follow_up_resolves_and_searches_headache():
    prior = resolve_follow_up("I have a mild headache since this morning. What could be the cause of it?", {})
    resolved = resolve_follow_up("How should I deal with it?", prior.context)
    plan = build_query_plan(resolved.retrieval_question)

    assert resolved.resolved and resolved.topic == "headache"
    assert "headache" in resolved.retrieval_question
    assert plan.topic == "headache"
    assert any("management" in query for query in plan.queries)


def test_treat_it_follow_up_keeps_headache_and_requests_treatment_search():
    prior = resolve_follow_up("How should I deal with my headache?", {})
    resolved = resolve_follow_up("What can I do to treat it?", prior.context)
    plan = build_query_plan(resolved.retrieval_question)

    assert resolved.topic == "headache"
    assert resolved.classification in {"continuation", "rephrased_question"}
    assert "treatment_education" in resolved.intents
    assert any("treatment" in query for query in plan.queries)
    assert any("self-care" in query for query in plan.queries)


def test_headache_to_stomachache_is_a_new_topic():
    headache = resolve_follow_up("I have a headache. What could cause it?", {})
    stomachache = resolve_follow_up("What can cause a stomachache?", headache.context)

    assert stomachache.classification == "topic_change"
    assert stomachache.topic == "abdominal_pain"
    assert "headache" not in stomachache.retrieval_question


def test_generic_headache_overview_is_rejected_for_management_intent():
    generic = _web_document(
        "Headache",
        "headache",
        "Almost everyone has had a headache. Headache is a common form of pain. "
        "Get medical help right away for a sudden severe headache.",
    )
    provider = StaticSearchProvider([generic])
    outcome = WebSearchService(provider).search("How should I deal with my headache?")
    answer, _ = generate_grounded_answer("How should I deal with my headache?", [])

    assert any("management" in query or "self-care" in query for query in provider.queries)
    assert outcome.documents == []
    assert outcome.status == "filtered_results"
    assert any(item.get("intent_evidence_gate", {}).get("accepted") is False for item in outcome.relevance_audit)
    assert "could not find sufficiently relevant information" in answer.answer
    assert "Almost everyone" not in answer.answer

    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(
            knowledge,
            "get_settings",
            lambda: SimpleNamespace(healthwise_web_search_enabled=True, rag_top_k=3, healthwise_country="IN"),
        )
        monkeypatch.setattr(knowledge.web_search_service, "search", lambda *_args, **_kwargs: outcome)
        local_calls = []
        monkeypatch.setattr(knowledge, "retrieve_chunks", lambda *args, **kwargs: local_calls.append(args[0]) or [])
        response = knowledge.answer_from_sources("How should I deal with my headache?")
        assert local_calls == ["How should I deal with my headache?"]
        assert response["retrieval_status"] == "no_relevant_source"
        assert "Almost everyone" not in response["answer"]
    finally:
        monkeypatch.undo()


def test_medlineplus_headache_management_passage_is_used_and_cited(monkeypatch):
    summary = (
        "Almost everyone has had a headache. Headache is the most common form of pain. "
        "The most common type of headache is a tension headache. Tension headaches are due to tight muscles. "
        "Most people can feel much better by making lifestyle changes, learning ways to relax "
        "and taking pain relievers. "
        "Get medical help right away for a sudden severe headache."
    )
    provider = StaticSearchProvider(
        [
            _web_document("Headache", "headache", summary),
            _web_document(
                "Migraine",
                "migraine",
                "Migraine self-care includes regular sleep and stress management.",
                1,
            ),
            _web_document("Concussion", "concussion", "Concussion care depends on a head injury.", 2),
        ]
    )
    outcome = WebSearchService(provider).search("How should I deal with my headache?")
    assert [document.title for document, _ in outcome.documents] == ["Headache"]
    assert any("management" in query for query in provider.queries)
    headache_audit = next(item for item in outcome.relevance_audit if item["title"] == "Headache")
    assert set(headache_audit["ranking"]) == {
        "topic_relevance",
        "intent_relevance",
        "population_relevance",
        "evidence_quality",
        "combined",
    }
    assert any(item["title"] == "Migraine" and item["accepted"] is False for item in outcome.relevance_audit)

    monkeypatch.setattr(
        knowledge,
        "get_settings",
        lambda: SimpleNamespace(healthwise_web_search_enabled=True, rag_top_k=3, healthwise_country="IN"),
    )
    monkeypatch.setattr(knowledge.web_search_service, "search", lambda *_args, **_kwargs: outcome)
    local_calls = []
    monkeypatch.setattr(knowledge, "retrieve_chunks", lambda *args, **kwargs: local_calls.append(args[0]) or [])
    response = knowledge.answer_from_sources("How should I deal with my headache?")
    answer_text = " ".join((response["answer"], *response["self_care"])).casefold()

    assert "feel much better" in answer_text
    assert "almost everyone" not in answer_text
    assert response["sources"][0]["id"] == "medlineplus-headache"
    assert response["self_care"]
    assert local_calls == []


def test_stomachache_answer_keeps_self_care_and_warning_evidence_in_separate_sections(monkeypatch):
    doc = web_search._parse_response(XML_RESPONSE, 1)[0]
    outcome = WebSearchOutcome([(doc, 1.0)], datetime.now(timezone.utc), False, "live_results")
    fake_settings = SimpleNamespace(healthwise_web_search_enabled=True, rag_top_k=3, healthwise_country="IN")
    monkeypatch.setattr(knowledge, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(knowledge.web_search_service, "search", lambda *_args, **_kwargs: outcome)

    response = knowledge.answer_from_sources("I have a stomachache since this morning. How can I deal with it?")
    self_care = " ".join(response["self_care"]).casefold()
    warnings = " ".join(response["warning_signs"]).casefold()
    assert "clear fluids and rest" in self_care
    assert "sudden severe pain" in warnings
    assert "urgent medical help" not in response["answer"].casefold()
    assert "digestion" not in str(response).casefold()
    assert "swallowed food" not in str(response).casefold()
    assert response["common_causes"] == []
    assert response["sources"][0]["url"] == "https://medlineplus.gov/abdominalpain.html"


def test_abdominal_warning_list_keeps_its_lead_in_and_separates_care_guidance():
    document = _web_document(
        "Abdominal Pain",
        "abdominalpain",
        "Call your health care provider if mild pain lasts a week or more. Get medical help immediately if:\n\n"
        "• You have abdominal pain that is sudden and sharp\n\n"
        "• You also have pain in your chest, neck or shoulder",
    )
    chunk = knowledge._web_document_chunk(
        document,
        1.0,
        "abdominal_pain",
        datetime.now(timezone.utc),
        False,
        question="I have a stomachache. How should I deal with it?",
    )
    answer, _ = generate_grounded_answer("I have a stomachache. How should I deal with it?", [chunk])
    warning_text = " ".join(answer.warning_signs).casefold()
    assert answer.warning_signs_intro == "Get medical help immediately if:"
    assert "if you have abdominal pain that is sudden and sharp" in warning_text
    assert not warning_text.startswith("you have")
    assert "chest, neck or shoulder" in warning_text
    assert warning_text.count("get medical help immediately if") == 0
    assert "severe pain does not always mean" not in warning_text
    assert "call your health care provider" in answer.professional_care.casefold()
    assert "[1]" in answer.professional_care
    section_warning_text = " ".join(
        statement.text
        for section in answer.sections
        if section.key == "warning_signs"
        for statement in section.statements
    ).casefold()
    assert "if you have abdominal pain that is sudden and sharp" in section_warning_text
    assert not section_warning_text.startswith("you have")


def test_abdominal_retrieval_excludes_unrelated_kidney_stone_passages():
    document = _web_document(
        "Kidney Stones",
        "kidneystones",
        "A kidney stone may cause great pain. Extreme pain in your back or side may be a sign of a kidney stone.",
    )
    chunk = knowledge._web_document_chunk(
        document,
        1.0,
        "abdominal_pain",
        datetime.now(timezone.utc),
        False,
        question="I have a stomachache. How should I deal with it?",
    )
    assert chunk.text == ""


def test_self_care_classifier_does_not_treat_urgent_list_items_as_self_care():
    assert not _is_self_care("Get medical help immediately if: You can't move your bowels, especially if vomiting.")


def test_answer_sections_deduplicate_near_identical_evidence_passages():
    first = RetrievedChunk(
        chunk_id="source-a:1:0",
        text="For a mild headache, rest in a quiet room and drink water to stay hydrated.",
        source_id="source-a",
        title="Headache",
        source_name="Source A",
        source_url="https://example.test/a",
        publisher="Source A",
        category="Neurological health",
        retrieved_at=datetime.now(timezone.utc),
        content_hash="a",
        document_version=1,
        score=1.0,
    )
    second = first.model_copy(
        update={
            "chunk_id": "source-b:1:0",
            "source_id": "source-b",
            "title": "Headache",
            "text": "For a mild headache, rest in a quiet room and drink water to stay hydrated.",
            "source_url": "https://example.test/b",
            "publisher": "Source B",
            "content_hash": "b",
        }
    )
    answer, _ = generate_grounded_answer("I have a mild headache. How should I deal with it?", [first, second])
    assert len(answer.self_care) == 1
    section_statements = [
        statement.text
        for section in answer.sections
        for statement in section.statements
        if section.key != "questions_for_clinician"
    ]
    assert sum("rest in a quiet room" in item.casefold() for item in section_statements) == 1


def test_head_injury_headache_is_routed_to_warning_evidence_without_routine_self_care():
    chunk = RetrievedChunk(
        chunk_id="headache-injury",
        text=(
            "Seek medical care right away for a headache after a blow to the head. "
            "Rest in a quiet room and drink fluids to stay hydrated."
        ),
        source_id="medlineplus-headache",
        title="Headache",
        source_name="MedlinePlus",
        source_url="https://medlineplus.gov/headache.html",
        publisher="National Library of Medicine",
        category="Neurological health",
        retrieved_at=datetime.now(timezone.utc),
        content_hash="head-injury-evidence",
        document_version=1,
        score=1.0,
    )
    question = "I have a headache after hitting my head."
    answer, _ = generate_grounded_answer(question, [chunk])
    assert "right away" in " ".join(answer.warning_signs).casefold()
    assert answer.self_care == []
    assert answer.follow_up_questions == []
    assert answer.answer == "The source identifies these warning signs:"
    assert answer.warning_signs_intro == ""
    assert answer.professional_care == ""
    assert "[1]" in " ".join(answer.warning_signs)


def test_headache_chunk_keeps_relevant_late_self_care_and_drops_unrelated_sentences():
    doc = WebDocument(
        source_id="medlineplus-headache-test",
        title="Headache",
        organization="National Library of Medicine",
        publisher="National Library of Medicine",
        url="https://medlineplus.gov/headache.html",
        summary=(
            "Headaches can have many forms and causes.\n\n"
            "Sometimes you can have a migraine without a headache.\n\n"
            "A concussion may happen after an injury.\n\n"
            "Rest in a quiet room and drink fluids to stay hydrated.\n\n"
            "Seek medical care for a sudden severe headache."
        ),
        snippet="Headache information",
        publication_date=None,
        updated_date=None,
        rank=0,
    )
    chunk = knowledge._web_document_chunk(
        doc,
        1.0,
        "headache",
        datetime.now(timezone.utc),
        False,
        question="I have a mild headache. What should I do?",
    )
    answer, _ = generate_grounded_answer("I have a mild headache. What should I do?", [chunk])
    full_answer = " ".join((answer.answer, *answer.self_care, *answer.warning_signs)).casefold()
    assert "rest in a quiet room" in full_answer
    assert "sudden severe headache" in full_answer
    assert "migraine" not in full_answer
    assert "concussion" not in full_answer


def test_html_extraction_preserves_blocks_lists_deduplicates_and_skips_navigation():
    text = knowledge.extract_html_text(
        "<nav>Navigation unrelated</nav><main><h2>Self-care</h2>"
        "<p>Rest in a quiet place and drink fluids.</p><p>Rest in a quiet place and drink fluids.</p>"
        "<ul><li>Watch for worsening symptoms.</li></ul></main>"
    )
    assert "Navigation unrelated" not in text
    assert text.count("Rest in a quiet place") == 1
    assert "Self-care" in text and "Watch for worsening symptoms." in text
    assert "Self-care\n\nRest" in text


def test_explicit_migraine_question_uses_migraine_source_for_headache_claim():
    response = knowledge.answer_from_sources("Can a migraine happen without a headache?")

    assert response["retrieval_status"] == "sources_retrieved"
    assert any(source["title"] == "Migraine" for source in response["sources"])
    assert "without a headache" in response["answer"].casefold()


def test_medline_xml_parser_extracts_summary_and_rejects_unapproved_urls():
    docs = web_search._parse_response(XML_RESPONSE, 5)
    assert len(docs) == 1
    assert docs[0].title == "Abdominal Pain"
    assert "Abdominal pain can have many possible causes" in docs[0].summary
    assert "<p>" not in docs[0].summary
    assert docs[0].snippet
    assert docs[0].publication_date is None
    assert docs[0].url == "https://medlineplus.gov/abdominalpain.html"


def test_inline_html_preserves_existing_spaces_without_splitting_medical_terms():
    extracted = web_search.html_to_text(
        "<p>Get help for a headache <strong>after</strong> a blow to the head.</p><p>Water contains H<sub>2</sub>O.</p>"
    )
    assert "headache after a blow" in extracted
    assert "headacheafter" not in extracted
    assert "H2O" in extracted
    assert "H 2 O" not in extracted
    assert "organs. Pain" in web_search.html_to_text("Some organs.Pain can occur.")


def test_medline_replacement_character_at_list_boundary_is_normalized():
    extracted = web_search.html_to_text(
        "Get medical help immediately if:\n\n\ufffd You have a headache after a blow to the head."
    )
    assert "* You have a headache after a blow to the head." in extracted
    assert "\ufffd" not in extracted


def test_risk_factors_are_not_self_care_and_severity_alone_is_not_a_warning():
    assert not _is_self_care(
        "You are more likely to get tension headaches if you work too much, do not get enough sleep, "
        "miss meals, or use alcohol."
    )
    assert not _is_warning("Severe pain does not always mean a serious problem.")
    assert _is_warning("Get medical help immediately if you have sudden severe abdominal pain.")
    assert _is_self_care("Drinking less is better for your health than drinking more.")
    assert _is_self_care("Having a quit date and a quitting plan can help you stop successfully.")


def test_medline_client_caches_identical_queries_and_obeys_source_url_allowlist(monkeypatch):
    provider = MedlinePlusProvider(timeout_seconds=2)
    opener = FakeOpener()
    provider._opener = opener
    monkeypatch.setattr(web_search, "_ensure_public_host", lambda: None)
    first = provider.search('"abdominal pain" OR stomachache')
    second = provider.search('"abdominal pain" OR stomachache')
    assert len(opener.calls) == 1
    assert first.documents[0].url.startswith("https://medlineplus.gov/")
    assert first.from_cache is False
    assert second.from_cache is True
    assert second.retrieved_at == first.retrieved_at
    assert "rettype=brief" in opener.calls[0][0]


def test_medline_retrieval_format_is_part_of_cache_identity(monkeypatch):
    assert web_search.web_search_service.provider.retrieval_type == "brief"
    brief = MedlinePlusProvider(timeout_seconds=2, retrieval_type="brief")
    full_topic = MedlinePlusProvider(timeout_seconds=2, retrieval_type="topic")
    brief_opener = FakeOpener()
    topic_opener = FakeOpener()
    brief._opener = brief_opener
    full_topic._opener = topic_opener
    monkeypatch.setattr(web_search, "_ensure_public_host", lambda: None)
    brief.search("headache")
    full_topic.search("headache")
    assert "rettype=brief" in brief_opener.calls[0][0]
    assert "rettype=topic" in topic_opener.calls[0][0]


def test_medline_cache_clear_refetches_without_resetting_rate_limits(monkeypatch):
    provider = MedlinePlusProvider(timeout_seconds=2)
    opener = FakeOpener()
    provider._opener = opener
    monkeypatch.setattr(web_search, "_ensure_public_host", lambda: None)
    provider.search("headache")
    assert provider.search("headache").from_cache is True
    assert provider.clear_cache() == 1
    assert provider.search("headache").from_cache is False
    assert len(opener.calls) == 2
    assert len(provider._request_times) == 2


def test_cache_clear_route_is_admin_protected_and_development_only(monkeypatch):
    client = TestClient(app)
    app.dependency_overrides[require_admin] = lambda: object()
    try:
        monkeypatch.setattr(routes, "get_settings", lambda: SimpleNamespace(app_env="production"))
        assert client.post("/api/v1/knowledge/admin/medlineplus-cache/clear").status_code == 404
        monkeypatch.setattr(routes, "get_settings", lambda: SimpleNamespace(app_env="development"))
        response = client.post("/api/v1/knowledge/admin/medlineplus-cache/clear")
        assert response.status_code == 200
        assert response.json()["status"] == "cleared"
        assert isinstance(response.json()["entries_removed"], int)
    finally:
        app.dependency_overrides.pop(require_admin, None)


def test_medline_provider_uses_bounded_timeout_and_rejects_redirect_outside_host(monkeypatch):
    provider = MedlinePlusProvider(timeout_seconds=1.5)
    opener = FakeOpener()
    provider._opener = opener
    monkeypatch.setattr(web_search, "_ensure_public_host", lambda: None)
    provider.search("cough")
    assert opener.calls[0][1] == 1.5
    handler = web_search._ApprovedRedirectHandler()
    with pytest.raises(SourceUnavailable, match="redirected outside"):
        handler.redirect_request(None, None, 302, "Found", {}, "http://127.0.0.1/private")


class FixtureProvider:
    provider_id = "medlineplus-fixture"
    rights_verified = True
    rights_basis = "Test-only reviewed MedlinePlus fixture rights."
    attribution = "Source: MedlinePlus test fixture"

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.queries = []

    def search(self, query: str, max_results: int = 5):
        self.queries.append(query)
        if self.fail:
            raise SourceUnavailable("offline")
        response = web_search._parse_response(XML_RESPONSE, max_results)
        return WebSearchResponse(response, datetime.now(timezone.utc), False)


def test_search_service_filters_topic_inconsistent_results_and_reports_cache_status():
    service = WebSearchService(FixtureProvider())
    outcome = service.search("stomach pain", limit=4)
    assert outcome.status == "live_results"
    assert len(outcome.documents) == 1
    assert outcome.documents[0][0].title == "Abdominal Pain"

    unavailable = WebSearchService(FixtureProvider(fail=True)).search("stomach pain")
    assert unavailable.status == "unavailable"
    assert unavailable.documents == []


def test_live_web_evidence_becomes_structured_cited_response(monkeypatch):
    doc = web_search._parse_response(XML_RESPONSE, 1)[0]
    outcome = WebSearchOutcome([(doc, 1.0)], datetime.now(timezone.utc), False, "live_results")
    fake_settings = SimpleNamespace(healthwise_web_search_enabled=True, rag_top_k=3, healthwise_country="IN")
    monkeypatch.setattr(knowledge, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(knowledge.web_search_service, "search", lambda *_args, **_kwargs: outcome)

    response = knowledge.answer_from_sources("I have a stomachache. How can I improve my situation?")
    assert response["retrieval_mode"] == "live"
    assert response["live_search_status"] == "live_results"
    assert response["sources"][0]["url"] == "https://medlineplus.gov/abdominalpain.html"
    assert response["sources"][0]["description"]
    assert response["common_causes"] == []
    assert response["self_care"] or "clear fluids and rest" in response["answer"]
    assert response["warning_signs"]
    assert any("[1]" in item for item in (*response["self_care"], *response["warning_signs"]))
    assert "Reference numbers" in response["explanation"]


def test_multi_intent_symptom_answer_covers_supported_causes_and_self_care():
    chunk = _condition_chunk(
        "medlineplus-abdominal-pain",
        "Abdominal Pain",
        "Abdominal pain can have many possible causes, including gas and constipation. "
        "At home, drink clear fluids and rest. Get urgent medical help for sudden severe pain.",
    )
    answer, _generation = generate_grounded_answer(
        "I have a stomachache since this morning. What could be the problem and how can I deal with it?",
        [chunk],
    )
    assert answer.common_causes
    assert answer.self_care
    assert answer.warning_signs
    assert {"possible_causes", "self_care"}.issubset({section.key for section in answer.sections})
    assert all("[1]" in statement for statement in (*answer.common_causes, *answer.self_care))


def test_missing_requested_self_care_is_reported_without_inventing_steps():
    chunk = _condition_chunk(
        "medlineplus-abdominal-pain",
        "Abdominal Pain",
        "Abdominal pain can have many possible causes, including gas and constipation.",
    )
    answer, _generation = generate_grounded_answer(
        "I have a stomachache. What could be the cause and how can I deal with it?",
        [chunk],
    )
    assert answer.common_causes
    assert answer.self_care == []
    assert "did not contain enough relevant evidence for self-care" in answer.limitations


def test_web_outage_falls_back_to_local_without_claiming_live_freshness(monkeypatch):
    local_chunk = knowledge.retrieve_chunks("How long does an acute cough usually last?")[0]
    fake_settings = SimpleNamespace(healthwise_web_search_enabled=True, rag_top_k=3, healthwise_country="IN")
    monkeypatch.setattr(knowledge, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(
        knowledge.web_search_service,
        "search",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(SourceUnavailable("offline")),
    )
    monkeypatch.setattr(knowledge, "retrieve_chunks", lambda *_args, **_kwargs: [local_chunk])
    response = knowledge.answer_from_sources("How long does an acute cough usually last?")
    assert response["retrieval_mode"] == "local_fallback"
    assert response["live_search_status"] == "unavailable"
    assert "Live MedlinePlus retrieval was unavailable" in response["explanation"]
    assert response["sources"][0]["provider"] == "local knowledge base"
