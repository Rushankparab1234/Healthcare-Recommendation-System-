
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class CollaborativeFilteringRecommender:
    REQUIRED_PROVIDER_COLUMNS = {
        "provider_id",
        "name",
    }

    REQUIRED_INTERACTION_COLUMNS = {
        "user_id",
        "provider_id",
        "interaction",
    }

    def __init__(self) -> None:
        self.providers: pd.DataFrame | None = None
        self.user_item_matrix: pd.DataFrame | None = None
        self.item_similarity: pd.DataFrame | None = None

        self.provider_index: dict[str, int] = {}
        self.is_fitted = False

    @staticmethod
    def _normalize_id(value: Any) -> str:
        if pd.isna(value):
            raise ValueError("User and provider IDs cannot be empty.")

        normalized = str(value).strip()

        if not normalized:
            raise ValueError("User and provider IDs cannot be empty.")

        return normalized

    def fit(
        self,
        providers: pd.DataFrame,
        interactions: pd.DataFrame,
    ) -> "CollaborativeFilteringRecommender":

        missing_provider_columns = (
            self.REQUIRED_PROVIDER_COLUMNS - set(providers.columns)
        )

        missing_interaction_columns = (
            self.REQUIRED_INTERACTION_COLUMNS - set(interactions.columns)
        )

        if missing_provider_columns:
            raise ValueError(
                f"Missing provider columns: {sorted(missing_provider_columns)}"
            )

        if missing_interaction_columns:
            raise ValueError(
                f"Missing interaction columns: "
                f"{sorted(missing_interaction_columns)}"
            )

        if providers.empty:
            raise ValueError("Provider dataset cannot be empty.")

        if interactions.empty:
            raise ValueError("Interaction dataset cannot be empty.")

        provider_data = providers.copy()
        interaction_data = interactions.copy()

        provider_data["provider_id"] = (
            provider_data["provider_id"].map(self._normalize_id)
        )

        interaction_data["provider_id"] = (
            interaction_data["provider_id"].map(self._normalize_id)
        )

        interaction_data["user_id"] = (
            interaction_data["user_id"].map(self._normalize_id)
        )

        interaction_data["interaction"] = (
            interaction_data["interaction"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.casefold()
        )

        if provider_data["provider_id"].duplicated().any():
            raise ValueError("Provider IDs must be unique.")

        known_provider_ids = set(provider_data["provider_id"])
        interaction_provider_ids = set(interaction_data["provider_id"])

        unknown_provider_ids = (
            interaction_provider_ids - known_provider_ids
        )

        if unknown_provider_ids:
            raise ValueError(
                f"Interactions contain unknown provider IDs: "
                f"{sorted(unknown_provider_ids)}"
            )

        self.providers = provider_data.reset_index(drop=True)

        self.provider_index = {
            provider_id: index
            for index, provider_id in enumerate(
                self.providers["provider_id"]
            )
        }

        # Only saves count as positive preference signals.
        saved_interactions = interaction_data[
            interaction_data["interaction"] == "save"
        ].copy()

        # Build a binary user-provider matrix.
        # Duplicate saves are counted only once.
        if saved_interactions.empty:
            user_ids = sorted(interaction_data["user_id"].unique())

            self.user_item_matrix = pd.DataFrame(
                0.0,
                index=user_ids,
                columns=self.providers["provider_id"].tolist(),
            )
        else:
            self.user_item_matrix = pd.crosstab(
                saved_interactions["user_id"],
                saved_interactions["provider_id"],
            ).clip(upper=1).astype(float)

            # Include providers with no saves.
            self.user_item_matrix = self.user_item_matrix.reindex(
                columns=self.providers["provider_id"].tolist(),
                fill_value=0.0,
            )

            # Include users who viewed providers but saved none.
            all_users = sorted(interaction_data["user_id"].unique())

            self.user_item_matrix = self.user_item_matrix.reindex(
                index=all_users,
                fill_value=0.0,
            )

        # Transpose to get provider-user interactions.
        provider_user_matrix = self.user_item_matrix.T

        similarity_array = cosine_similarity(provider_user_matrix)

        self.item_similarity = pd.DataFrame(
            similarity_array,
            index=self.user_item_matrix.columns,
            columns=self.user_item_matrix.columns,
        )

        self.is_fitted = True

        return self

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError(
                "Model is not fitted. Call fit() before recommendations."
            )

    def _get_saved_provider_ids(self, user_id: str) -> list[str]:
        if user_id not in self.user_item_matrix.index:
            return []

        user_row = self.user_item_matrix.loc[user_id]

        return user_row[user_row > 0].index.tolist()

    def recommend(
        self,
        user_id: str,
        top_k: int = 5,
        exclude_saved: bool = True,
    ) -> list[dict[str, Any]]:

        self._check_fitted()

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        user_id = self._normalize_id(user_id)

        saved_provider_ids = self._get_saved_provider_ids(user_id)

        # Collaborative filtering needs positive interaction history.
        if not saved_provider_ids:
            return []

        # Aggregate similarity to all providers saved by this user.
        scores = self.item_similarity[saved_provider_ids].mean(axis=1)

        if exclude_saved:
            scores = scores.drop(
                labels=saved_provider_ids,
                errors="ignore",
            )

        recommendations = []

        for provider_id, score in scores.items():

            if score <= 0:
                continue

            provider_row = self.providers[
                self.providers["provider_id"] == provider_id
            ].iloc[0]

            # Identify the saved providers contributing most
            # to this candidate's recommendation score.
            contributions = (
                self.item_similarity.loc[
                    provider_id, saved_provider_ids
                ]
                .sort_values(ascending=False)
            )

            contributing_ids = contributions[
                contributions > 0
            ].head(3).index.tolist()

            contributing_names = []

            for saved_id in contributing_ids:
                saved_provider = self.providers[
                    self.providers["provider_id"] == saved_id
                ].iloc[0]

                contributing_names.append(saved_provider["name"])

            matched_attributes = [
                f"Similar users also saved this provider"
            ]

            matched_attributes.extend(
                [
                    f"Related to saved provider: {name}"
                    for name in contributing_names
                ]
            )

            recommendations.append(
                {
                    "provider": provider_row.to_dict(),
                    "provider_id": provider_id,
                    "collaborative_score": round(float(score), 4),
                    "matched_attributes": matched_attributes,
                    "explanation": (
                        "Recommended because this provider has similar "
                        "save patterns among users who saved providers "
                        "in your history."
                    ),
                    "data_completeness": (
                        "Based on synthetic save interactions; "
                        "not a clinical quality signal."
                    ),
                }
            )

        recommendations.sort(
            key=lambda item: (
                -item["collaborative_score"],
                item["provider_id"],
            )
        )

        return recommendations[:top_k]

    def similar_providers(
        self,
        provider_id: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:

        self._check_fitted()

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        provider_id = self._normalize_id(provider_id)

        if provider_id not in self.provider_index:
            raise ValueError(
                f"Unknown provider ID: {provider_id}"
            )

        similarities = self.item_similarity[provider_id].drop(
            labels=[provider_id]
        )

        similarities = similarities[similarities > 0]

        similarities = similarities.sort_values(
            ascending=False,
            kind="stable",
        ).head(top_k)

        results = []

        for candidate_id, score in similarities.items():
            provider_row = self.providers[
                self.providers["provider_id"] == candidate_id
            ].iloc[0]

            results.append(
                {
                    "provider": provider_row.to_dict(),
                    "provider_id": candidate_id,
                    "similarity_score": round(float(score), 4),
                }
            )

        return results
