import pandas as pd
import pytest

from ai_engine.recommendation.content_based import (
    ContentBasedRecommender,
)


@pytest.fixture
def providers():
    return pd.DataFrame(
        [
            {
                "provider_id": "p1",
                "name": "Provider One",
                "specialty": "Cardiology",
                "location": "Mumbai",
                "consultation_type": "video",
                "is_demo": True,
            },
            {
                "provider_id": "p2",
                "name": "Provider Two",
                "specialty": "Cardiology",
                "location": "Mumbai",
                "consultation_type": "video",
                "is_demo": True,
            },
            {
                "provider_id": "p3",
                "name": "Provider Three",
                "specialty": "Cardiology",
                "location": "Pune",
                "consultation_type": "in-person",
                "is_demo": True,
            },
            {
                "provider_id": "p4",
                "name": "Provider Four",
                "specialty": "Dermatology",
                "location": "Mumbai",
                "consultation_type": "video",
                "is_demo": True,
            },
        ]
    )


@pytest.fixture
def interactions():
    return pd.DataFrame(
        [
            {
                "user_id": "u1",
                "provider_id": "p1",
                "interaction": "save",
                "label": 1,
            },
            {
                "user_id": "u1",
                "provider_id": "p2",
                "interaction": "view",
                "label": 0,
            },
        ]
    )


@pytest.fixture
def model(providers):
    recommender = ContentBasedRecommender()
    recommender.fit(providers)
    return recommender


def test_model_fits_provider_data(model):
    assert model.is_fitted
    assert len(model.providers) == 4


def test_similar_providers_returns_results(model):
    results = model.similar_providers("p1", top_k=2)

    assert len(results) == 2
    assert results[0]["provider"]["provider_id"] == "p2"
    assert results[0]["similarity"] == 1.0


def test_specialty_filter(model, interactions):
    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        top_k=5,
    )

    assert all(item["provider"]["specialty"] == "cardiology" for item in results)


def test_saved_providers_are_excluded(model, interactions):
    results = model.recommend(
        user_id="u1",
        interactions=interactions,
        specialty="Cardiology",
        exclude_saved=True,
    )

    ids = [item["provider_id"] for item in results]

    assert "p1" not in ids


def test_views_are_not_treated_as_saved(model, interactions):
    saved_ids = model._get_saved_provider_ids(
        "u1",
        interactions,
    )

    assert saved_ids == ["p1"]


def test_cold_start_user(model, interactions):
    results = model.recommend(
        user_id="new_user",
        interactions=interactions,
        specialty="Cardiology",
        location="Mumbai",
        consultation_type="video",
    )

    assert len(results) > 0

    assert all(item["history_similarity"] == 0.0 for item in results)


def test_unknown_provider_raises_error(model):
    with pytest.raises(ValueError):
        model.similar_providers("unknown-provider")


def test_invalid_top_k_raises_error(model, interactions):
    with pytest.raises(ValueError):
        model.recommend(
            user_id="u1",
            interactions=interactions,
            top_k=0,
        )


def test_v2_provider_attributes_are_supported(providers):
    v2 = providers.copy()

    v2["languages"] = [
        "English, Hindi",
        "English, Marathi",
        "Hindi, Marathi",
        "English, Gujarati",
    ]
    v2["experience_years"] = [3, 7, 11, 15]
    v2["consultation_fee_inr"] = [500, 650, 800, 1000]
    v2["availability_pattern"] = [
        "Weekday mornings",
        "Weekday afternoons",
        "Weekend mornings",
        "Weekend afternoons",
    ]

    recommender = ContentBasedRecommender()
    recommender.fit(v2)

    assert recommender.is_fitted
    assert "experience_years" in recommender.active_numeric_fields
    assert "consultation_fee_inr" in recommender.active_numeric_fields
    assert "languages" in recommender.active_categorical_fields


def test_minimum_experience_filter(providers, interactions):
    v2 = providers.copy()
    v2["experience_years"] = [3, 7, 11, 15]
    v2["consultation_fee_inr"] = [500, 650, 800, 1000]

    recommender = ContentBasedRecommender()
    recommender.fit(v2)

    results = recommender.recommend(
        user_id="new_user",
        interactions=interactions,
        specialty="Cardiology",
        min_experience_years=8,
        exclude_saved=False,
    )

    assert results
    assert all(item["provider"]["experience_years"] >= 8 for item in results)


def test_maximum_fee_filter(providers, interactions):
    v2 = providers.copy()
    v2["experience_years"] = [3, 7, 11, 15]
    v2["consultation_fee_inr"] = [500, 650, 800, 1000]

    recommender = ContentBasedRecommender()
    recommender.fit(v2)

    results = recommender.recommend(
        user_id="new_user",
        interactions=interactions,
        specialty="Cardiology",
        max_consultation_fee_inr=650,
        exclude_saved=False,
    )

    assert results
    assert all(item["provider"]["consultation_fee_inr"] <= 650 for item in results)


def test_combined_numeric_constraints(providers, interactions):
    v2 = providers.copy()
    v2["experience_years"] = [3, 7, 11, 15]
    v2["consultation_fee_inr"] = [500, 650, 800, 1000]

    recommender = ContentBasedRecommender()
    recommender.fit(v2)

    results = recommender.recommend(
        user_id="new_user",
        interactions=interactions,
        specialty="Cardiology",
        min_experience_years=7,
        max_consultation_fee_inr=650,
        exclude_saved=False,
    )

    assert results

    assert all(
        item["provider"]["experience_years"] >= 7 and item["provider"]["consultation_fee_inr"] <= 650
        for item in results
    )


def test_language_preference_is_supported(providers, interactions):
    v2 = providers.copy()
    v2["languages"] = [
        "English, Hindi",
        "English, Marathi",
        "Hindi, Marathi",
        "English, Gujarati",
    ]

    recommender = ContentBasedRecommender()
    recommender.fit(v2)

    results = recommender.recommend(
        user_id="new_user",
        interactions=interactions,
        specialty="Cardiology",
        languages=["Marathi"],
        exclude_saved=False,
    )

    assert results
    assert all(item["query_similarity"] >= 0 for item in results)


def test_location_remains_a_soft_preference(providers, interactions):
    recommender = ContentBasedRecommender()
    recommender.fit(providers)

    results = recommender.recommend(
        user_id="new_user",
        interactions=interactions,
        specialty="Cardiology",
        location="Mumbai",
        exclude_saved=False,
        top_k=5,
    )

    assert len(results) == 3
    assert any(item["provider"]["location"] != "mumbai" for item in results)


def test_negative_numeric_constraint_is_rejected(providers, interactions):
    v2 = providers.copy()
    v2["experience_years"] = [3, 7, 11, 15]
    v2["consultation_fee_inr"] = [500, 650, 800, 1000]

    recommender = ContentBasedRecommender()
    recommender.fit(v2)

    with pytest.raises(ValueError):
        recommender.recommend(
            user_id="u1",
            interactions=interactions,
            min_experience_years=-1,
        )


def test_numeric_filter_requires_dataset_attribute(model, interactions):
    with pytest.raises(ValueError):
        model.recommend(
            user_id="u1",
            interactions=interactions,
            min_experience_years=5,
        )
