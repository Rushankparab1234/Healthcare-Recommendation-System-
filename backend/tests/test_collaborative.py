
import pandas as pd
import pytest

from ai_engine.recommendation.collaborative import (
    CollaborativeFilteringRecommender,
)


@pytest.fixture
def sample_data():
    providers = pd.DataFrame(
        [
            {"provider_id": "p1", "name": "Provider One"},
            {"provider_id": "p2", "name": "Provider Two"},
            {"provider_id": "p3", "name": "Provider Three"},
            {"provider_id": "p4", "name": "Provider Four"},
        ]
    )

    interactions = pd.DataFrame(
        [
            {"user_id": "u1", "provider_id": "p1", "interaction": "save"},
            {"user_id": "u1", "provider_id": "p2", "interaction": "save"},
            {"user_id": "u2", "provider_id": "p1", "interaction": "save"},
            {"user_id": "u2", "provider_id": "p2", "interaction": "save"},
            {"user_id": "u3", "provider_id": "p1", "interaction": "save"},
            {"user_id": "u3", "provider_id": "p3", "interaction": "save"},
            {"user_id": "u3", "provider_id": "p4", "interaction": "view"},
        ]
    )

    return providers, interactions


def test_model_fits_interaction_data(sample_data):
    providers, interactions = sample_data

    model = CollaborativeFilteringRecommender()
    model.fit(providers, interactions)

    assert model.is_fitted
    assert model.user_item_matrix.shape == (3, 4)
    assert model.item_similarity.shape == (4, 4)


def test_views_are_not_positive_interactions(sample_data):
    providers, interactions = sample_data

    model = CollaborativeFilteringRecommender()
    model.fit(providers, interactions)

    assert model.user_item_matrix.loc["u3", "p4"] == 0


def test_saved_interactions_are_binary(sample_data):
    providers, interactions = sample_data

    duplicate_save = pd.DataFrame(
        [
            {"user_id": "u1", "provider_id": "p1", "interaction": "save"}
        ]
    )

    interactions = pd.concat(
        [interactions, duplicate_save],
        ignore_index=True,
    )

    model = CollaborativeFilteringRecommender()
    model.fit(providers, interactions)

    assert model.user_item_matrix.loc["u1", "p1"] == 1


def test_recommendations_exclude_saved_providers(sample_data):
    providers, interactions = sample_data

    model = CollaborativeFilteringRecommender()
    model.fit(providers, interactions)

    results = model.recommend("u1", top_k=5)

    recommended_ids = [item["provider_id"] for item in results]

    assert "p1" not in recommended_ids
    assert "p2" not in recommended_ids


def test_recommendations_are_ranked(sample_data):
    providers, interactions = sample_data

    model = CollaborativeFilteringRecommender()
    model.fit(providers, interactions)

    results = model.recommend("u3", top_k=5)

    scores = [item["collaborative_score"] for item in results]

    assert scores == sorted(scores, reverse=True)


def test_user_without_saves_gets_empty_results(sample_data):
    providers, interactions = sample_data

    interactions = pd.concat(
        [
            interactions,
            pd.DataFrame(
                [
                    {
                        "user_id": "u4",
                        "provider_id": "p4",
                        "interaction": "view",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    model = CollaborativeFilteringRecommender()
    model.fit(providers, interactions)

    assert model.recommend("u4") == []


def test_unknown_provider_raises_error(sample_data):
    providers, interactions = sample_data

    model = CollaborativeFilteringRecommender()
    model.fit(providers, interactions)

    with pytest.raises(ValueError, match="Unknown provider ID"):
        model.similar_providers("unknown")


def test_invalid_top_k_raises_error(sample_data):
    providers, interactions = sample_data

    model = CollaborativeFilteringRecommender()
    model.fit(providers, interactions)

    with pytest.raises(ValueError, match="top_k must be positive"):
        model.recommend("u1", top_k=0)


def test_unfitted_model_raises_error():
    model = CollaborativeFilteringRecommender()

    with pytest.raises(RuntimeError, match="not fitted"):
        model.recommend("u1")
