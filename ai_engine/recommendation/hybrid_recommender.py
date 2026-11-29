
from __future__ import annotations

from math import isfinite
from typing import Any, Iterable

from ai_engine.recommendation.content_based import (
    ContentBasedRecommender,
)
from ai_engine.recommendation.collaborative import (
    CollaborativeFilteringRecommender,
)


class HybridRecommender:

    def __init__(
        self,
        content_recommender: ContentBasedRecommender,
        collaborative_recommender: CollaborativeFilteringRecommender,
        content_weight: float = 0.60,
        collaborative_weight: float = 0.40,
    ) -> None:

        if content_weight < 0 or collaborative_weight < 0:
            raise ValueError("Recommendation weights cannot be negative.")

        if content_weight + collaborative_weight <= 0:
            raise ValueError(
                "At least one recommendation weight must be positive."
            )

        self.content_recommender = content_recommender
        self.collaborative_recommender = collaborative_recommender

        total_weight = content_weight + collaborative_weight

        self.content_weight = content_weight / total_weight
        self.collaborative_weight = collaborative_weight / total_weight

    @staticmethod
    def _normalize(value: Any) -> str:
        if value is None:
            return ""

        return " ".join(str(value).casefold().split())

    @staticmethod
    def _numeric_value(value: Any) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None

        if not isfinite(number):
            return None

        return number

    @staticmethod
    def _parse_preferences(languages: Iterable[str] | str | None):
        if languages is None:
            return None

        if isinstance(languages, str):
            return [languages]

        return list(languages)

    def _check_models(self) -> None:
        if not self.content_recommender.is_fitted:
            raise RuntimeError("Content-based model has not been fitted.")

        if not self.collaborative_recommender.is_fitted:
            raise RuntimeError("Collaborative model has not been fitted.")

    def _passes_hard_constraints(
        self,
        provider: dict[str, Any],
        specialty: str,
        min_experience_years: float | None,
        max_consultation_fee_inr: float | None,
    ) -> bool:

        if self._normalize(provider.get("specialty")) != specialty:
            return False

        if min_experience_years is not None:
            experience = self._numeric_value(
                provider.get("experience_years")
            )

            if experience is None or experience < min_experience_years:
                return False

        if max_consultation_fee_inr is not None:
            fee = self._numeric_value(
                provider.get("consultation_fee_inr")
            )

            if fee is None or fee > max_consultation_fee_inr:
                return False

        return True

    def recommend(
        self,
        user_id: str,
        interactions,
        specialty: str,
        location: str | None = None,
        consultation_type: str | None = None,
        languages: Iterable[str] | str | None = None,
        min_experience_years: float | None = None,
        max_consultation_fee_inr: float | None = None,
        availability_pattern: str | None = None,
        top_k: int = 5,
        exclude_saved: bool = True,
    ) -> list[dict[str, Any]]:

        self._check_models()

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not specialty or not specialty.strip():
            raise ValueError("An explicit specialty is required.")

        if (
            min_experience_years is not None
            and min_experience_years < 0
        ):
            raise ValueError("Minimum experience cannot be negative.")

        if (
            max_consultation_fee_inr is not None
            and max_consultation_fee_inr < 0
        ):
            raise ValueError("Maximum consultation fee cannot be negative.")

        selected_specialty = self._normalize(specialty)
        preferred_languages = self._parse_preferences(languages)

        providers = self.content_recommender.providers
        candidate_limit = len(providers)

        # Generate content-based candidates using all preferences.
        content_results = self.content_recommender.recommend(
            user_id=user_id,
            interactions=interactions,
            specialty=specialty,
            location=location,
            consultation_type=consultation_type,
            languages=preferred_languages,
            min_experience_years=min_experience_years,
            max_consultation_fee_inr=max_consultation_fee_inr,
            availability_pattern=availability_pattern,
            top_k=candidate_limit,
            exclude_saved=exclude_saved,
        )

        # Generate collaborative candidates independently.
        collaborative_results = self.collaborative_recommender.recommend(
            user_id=user_id,
            top_k=candidate_limit,
            exclude_saved=exclude_saved,
        )

        content_by_id = {
            str(item["provider_id"]): item
            for item in content_results
        }

        collaborative_by_id = {
            str(item["provider_id"]): item
            for item in collaborative_results
        }

        provider_by_id = {
            str(row["provider_id"]): row.to_dict()
            for _, row in providers.iterrows()
        }

        candidate_ids = set(content_by_id) | set(collaborative_by_id)

        # Apply hard eligibility constraints after candidate merging.
        eligible_ids = []

        for provider_id in candidate_ids:
            provider = provider_by_id.get(provider_id)

            if provider is None:
                continue

            if self._passes_hard_constraints(
                provider=provider,
                specialty=selected_specialty,
                min_experience_years=min_experience_years,
                max_consultation_fee_inr=max_consultation_fee_inr,
            ):
                eligible_ids.append(provider_id)

        collaborative_available = any(
            provider_id in collaborative_by_id
            for provider_id in eligible_ids
        )

        # Preserve full content weight when collaborative signals
        # are unavailable for eligible candidates.
        if collaborative_available:
            active_content_weight = self.content_weight
            active_collaborative_weight = self.collaborative_weight
        else:
            active_content_weight = 1.0
            active_collaborative_weight = 0.0

        recommendations = []

        for provider_id in eligible_ids:
            content_item = content_by_id.get(provider_id)
            collaborative_item = collaborative_by_id.get(provider_id)

            content_score = (
                float(content_item["content_score"])
                if content_item
                else 0.0
            )

            collaborative_score = (
                float(collaborative_item["collaborative_score"])
                if collaborative_item
                else 0.0
            )

            hybrid_score = (
                active_content_weight * content_score
                + active_collaborative_weight * collaborative_score
            )

            provider = provider_by_id[provider_id]

            matched_attributes = []

            if content_item:
                matched_attributes.extend(
                    content_item.get("matched_attributes", [])
                )

            if collaborative_item:
                matched_attributes.extend(
                    collaborative_item.get("matched_attributes", [])
                )

            matched_attributes = list(dict.fromkeys(matched_attributes))

            if collaborative_item:
                explanation = (
                    "Ranked using provider attribute similarity "
                    "and collaborative save patterns."
                )
            else:
                explanation = (
                    "Ranked using provider attribute similarity. "
                    "Collaborative interaction history was unavailable "
                    "for this candidate."
                )

            recommendations.append(
                {
                    "provider": provider,
                    "provider_id": provider_id,
                    "content_score": round(content_score, 4),
                    "collaborative_score": round(
                        collaborative_score, 4
                    ),
                    "hybrid_score": round(hybrid_score, 4),
                    "matched_attributes": matched_attributes,
                    "explanation": explanation,
                    "data_completeness": (
                        "Synthetic provider and interaction data; "
                        "not a clinical quality signal."
                    ),
                }
            )

        recommendations.sort(
            key=lambda item: (
                -item["hybrid_score"],
                item["provider_id"],
            )
        )

        return recommendations[:top_k]
