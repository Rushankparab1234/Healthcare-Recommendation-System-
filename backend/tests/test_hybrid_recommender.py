
import pandas as pd
import pytest

from ai_engine.recommendation.content_based import (
    ContentBasedRecommender,
)
from ai_engine.recommendation.collaborative import (
    CollaborativeFilteringRecommender,
)
from ai_engine.recommendation.hybrid_recommender import HybridRecommender


@pytest.fixture
def setup_models():
    providers = pd.DataFrame(
        [
            {
                "provider_id": "p1",
                "name": "Cardiology One",
                "specialty": "Cardiology",
                "location": "Mumbai",
                "consultation_type": "video",
                "languages": "English, Marathi",
                "availability_pattern": "weekdays_evening",
                "experience_years": 8,
                "consultation_fee_inr": 900,
                "is_demo": True,
            },
            {
                "provider_id": "p2",
                "name": "Cardiology Two",
                "specialty": "Cardiology",
                "location": "Mumbai",
                "consultation_type": "video",
                "languages": "English, Hindi",
                "availability_pattern": "weekends",
                "experience_years": 6,
                "consultation_fee_inr": 800,
                "is_demo": True,
            },
            {
                "provider_id": "p3",
                "name": "Dermatology One",
                "specialty": "Dermatology",
                "location": "Mumbai",
                "consultation_type": "video",
                "languages": "English",
                "availability_pattern": "weekdays",
                "experience_years": 10,
                "consultation_fee_inr": 700,
                "is_demo": True,
            },
            {
                "provider_id": "p4",
                "name": "Cardiology Three",
                "specialty": "Cardiology",
                "location": "Pune",
                "consultation_type": "in-person",
                "languages": "Marathi, Hindi",
                "availability_pattern": "weekdays",
                "experience_years": 12,
                "consultation_fee_inr": 1200,
                "is_demo": True,
            },
            {
                "provider_id": "p5",
                "name": "Cardiology Four",
                "specialty": "Cardiology",
                "location": "Pune",
                "consultation_type": "hybrid",
                "languages": "English, Marathi",
                "availability_pattern": "weekdays_evening",
                "experience_years": 4,
                "consultation_fee_inr": 700,
                "is_demo": True,
            },
            {
                "provider_id": "p6",
                "name": "Cardiology Five",
                "specialty": "Cardiology",
                "location": "Nashik",
                "consultation_type": "video",
                "languages": "English, Marathi",
                "availability_pattern": "weekends",
                "experience_years": None,
                "consultation_fee_inr": 600,
                "is_demo": True,
            },
            {
                "provider_id": "p7",
                "name": "Cardiology Six",
                "specialty": "Cardiology",
                "location": "Nagpur",
                "consultation_type": "video",
                "languages": "Marathi, Hindi",
                "availability_pattern": "weekends",
                "experience_years": 10,
                "consultation_fee_inr": None,
                "is_demo": True,
            },
            {
                "provider_id": "p8",
                "name": "Cardiology Seven",
                "specialty": "Cardiology",
                "location": "Pune",
                "consultation_type": "in-person",
                "languages": "English",
                "availability_pattern": "weekdays",
                "experience_years": 3,
                "consultation_fee_inr": 1500,
                "is_demo": True,
            },
        ]
    )

    interactions = pd.DataFrame(
        [
            {"user_id": "u1", "provider_id": "p1", "interaction": "save"},
            {"user_id": "u2", "provider_id": "p1", "interaction": "save"},
            {"user_id": "u2", "provider_id": "p2", "interaction": "save"},
            {"user_id": "u3", "provider_id": "p1", "interaction": "save"},
            {"user_id": "u3", "provider_id": "p2", "interaction": "save"},
            {"user_id": "u2", "provider_id": "p5", "interaction": "save"},
            {"user_id": "u3", "provider_id": "p5", "interaction": "save"},
            {"user_id": "u2", "provider_id": "p6", "interaction": "save"},
            {"user_id": "u3", "provider_id": "p6", "interaction": "save"},
            {"user_id": "u2", "provider_id": "p7", "interaction": "save"},
            {"user_id": "u3", "provider_id": "p7", "interaction": "save"},
            {"user_id": "u2", "provider_id": "p8", "interaction": "save"},
            {"user_id": "u3", "provider_id": "p8", "interaction": "save"},
            {"user_id": "u4", "provider_id": "p3", "interaction": "save"},
            {"user_id": "u4", "provider_id": "p4", "interaction": "save"},
        ]
    )

    content_model = ContentBasedRecommender()
    content_model.fit(providers)

    collaborative_model = CollaborativeFilteringRecommender()
    collaborative_model.fit(providers, interactions)

    hybrid_model = HybridRecommender(
        content_recommender=content_model,
        collaborative_recommender=collaborative_model,
    )

    return hybrid_model, interactions


# Existing regression tests


def test_hybrid_returns_recommendations(setup_models):
    model, interactions = setup_models

    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        location="Mumbai",
        consultation_type="video",
    )

    assert len(results) > 0


def test_specialty_filter_is_strict(setup_models):
    model, interactions = setup_models

    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        top_k=10,
    )

    assert all(
        item["provider"]["specialty"] == "cardiology"
        for item in results
    )


def test_collaborative_filtering_cannot_override_specialty(
    setup_models,
):
    model, interactions = setup_models

    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        top_k=10,
    )

    recommended_ids = [
        item["provider_id"] for item in results
    ]

    assert "p3" not in recommended_ids


def test_saved_providers_are_excluded(setup_models):
    model, interactions = setup_models

    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        top_k=10,
    )

    recommended_ids = [
        item["provider_id"] for item in results
    ]

    assert "p1" not in recommended_ids


def test_hybrid_scores_are_sorted(setup_models):
    model, interactions = setup_models

    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        top_k=10,
    )

    scores = [item["hybrid_score"] for item in results]

    assert scores == sorted(scores, reverse=True)


def test_hybrid_score_contains_both_components(setup_models):
    model, interactions = setup_models

    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        top_k=10,
    )

    assert results

    for item in results:
        expected = (
            0.60 * item["content_score"]
            + 0.40 * item["collaborative_score"]
        )

        assert item["hybrid_score"] == pytest.approx(
            expected,
            abs=0.0001,
        )


def test_cold_start_uses_content_based_fallback(setup_models):
    model, interactions = setup_models

    results = model.recommend(
        user_id="new-user",
        interactions=interactions,
        specialty="Cardiology",
        location="Mumbai",
        consultation_type="video",
    )

    assert results

    for item in results:
        assert item["collaborative_score"] == 0.0
        assert item["hybrid_score"] == pytest.approx(
            item["content_score"],
            abs=0.0001,
        )


def test_missing_specialty_is_rejected(setup_models):
    model, interactions = setup_models

    with pytest.raises(ValueError, match="specialty is required"):
        model.recommend(
            user_id="u1",
            interactions=interactions,
            specialty="",
        )


def test_invalid_top_k_is_rejected(setup_models):
    model, interactions = setup_models

    with pytest.raises(ValueError, match="top_k must be positive"):
        model.recommend(
            user_id="u1",
            interactions=interactions,
            specialty="Cardiology",
            top_k=0,
        )


def test_invalid_weights_are_rejected():
    with pytest.raises(ValueError, match="cannot be negative"):
        HybridRecommender(
            content_recommender=ContentBasedRecommender(),
            collaborative_recommender=CollaborativeFilteringRecommender(),
            content_weight=-0.1,
            collaborative_weight=1.1,
        )


# New v2 hybrid tests


def test_language_preference_is_supported(setup_models):
    model, interactions = setup_models

    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        languages=["English", "Marathi"],
        top_k=10,
    )

    assert results
    assert any(
        "preferred language" in reason
        for item in results
        for reason in item["matched_attributes"]
    )


def test_availability_preference_is_supported(setup_models):
    model, interactions = setup_models

    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        availability_pattern="weekends",
        top_k=10,
    )

    assert results
    assert any(
        "availability preference" in reason
        for item in results
        for reason in item["matched_attributes"]
    )


def test_minimum_experience_is_enforced_after_candidate_merge(
    setup_models,
):
    model, interactions = setup_models

    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        min_experience_years=5,
        top_k=10,
    )

    assert results

    for item in results:
        assert item["provider"]["experience_years"] >= 5

    recommended_ids = {item["provider_id"] for item in results}

    assert "p5" not in recommended_ids
    assert "p8" not in recommended_ids
    assert "p6" not in recommended_ids


def test_maximum_fee_is_enforced_after_candidate_merge(
    setup_models,
):
    model, interactions = setup_models

    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        max_consultation_fee_inr=1000,
        top_k=10,
    )

    assert results

    for item in results:
        assert item["provider"]["consultation_fee_inr"] <= 1000

    recommended_ids = {item["provider_id"] for item in results}

    assert "p4" not in recommended_ids
    assert "p7" not in recommended_ids
    assert "p8" not in recommended_ids


def test_combined_hard_constraints_are_enforced(setup_models):
    model, interactions = setup_models

    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        min_experience_years=5,
        max_consultation_fee_inr=1000,
        top_k=10,
    )

    assert results

    for item in results:
        provider = item["provider"]

        assert provider["specialty"] == "cardiology"
        assert provider["experience_years"] >= 5
        assert provider["consultation_fee_inr"] <= 1000


def test_missing_experience_is_excluded_when_required(setup_models):
    model, interactions = setup_models

    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        min_experience_years=5,
        top_k=10,
    )

    recommended_ids = {item["provider_id"] for item in results}

    assert "p6" not in recommended_ids


def test_missing_fee_is_excluded_when_required(setup_models):
    model, interactions = setup_models

    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        max_consultation_fee_inr=1000,
        top_k=10,
    )

    recommended_ids = {item["provider_id"] for item in results}

    assert "p7" not in recommended_ids


def test_collaborative_candidates_cannot_bypass_numeric_constraints(
    setup_models,
):
    model, interactions = setup_models

    collaborative_results = model.collaborative_recommender.recommend(
        user_id="u1",
        top_k=10,
        exclude_saved=True,
    )

    collaborative_ids = {
        item["provider_id"] for item in collaborative_results
    }

    # Confirm that collaborative filtering actually proposes
    # providers that violate the requested constraints.
    assert "p5" in collaborative_ids
    assert "p8" in collaborative_ids

    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        min_experience_years=5,
        max_consultation_fee_inr=1000,
        top_k=10,
    )

    recommended_ids = {item["provider_id"] for item in results}

    assert "p5" not in recommended_ids
    assert "p8" not in recommended_ids


def test_negative_experience_constraint_is_rejected(setup_models):
    model, interactions = setup_models

    with pytest.raises(ValueError, match="experience cannot be negative"):
        model.recommend(
            user_id="u1",
            interactions=interactions,
            specialty="Cardiology",
            min_experience_years=-1,
        )


def test_negative_fee_constraint_is_rejected(setup_models):
    model, interactions = setup_models

    with pytest.raises(ValueError, match="fee cannot be negative"):
        model.recommend(
            user_id="u1",
            interactions=interactions,
            specialty="Cardiology",
            max_consultation_fee_inr=-100,
        )
