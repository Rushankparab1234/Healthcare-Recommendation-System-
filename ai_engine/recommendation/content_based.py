
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


class ContentBasedRecommender:
    """
    Content-based healthcare provider recommendation model.

    Specialty is a strict eligibility condition.

    Location, consultation type, languages and availability
    are soft preferences used for similarity ranking.

    Minimum experience and maximum consultation fee are
    optional hard eligibility constraints.

    User preferences are learned from explicitly saved providers.
    Views are not treated as negative feedback.
    """

    REQUIRED_PROVIDER_COLUMNS = {
        "provider_id",
        "name",
        "specialty",
        "location",
        "consultation_type",
    }

    REQUIRED_INTERACTION_COLUMNS = {
        "user_id",
        "provider_id",
        "interaction",
    }

    CATEGORICAL_FIELDS = {
        "specialty",
        "location",
        "consultation_type",
        "availability_pattern",
        "languages",
    }

    NUMERIC_FIELDS = {
        "experience_years",
        "consultation_fee_inr",
    }

    LANGUAGE_FIELD = "languages"

    DEFAULT_WEIGHTS = {
        "specialty": 1.5,
        "location": 1.0,
        "consultation_type": 1.0,
        "languages": 1.0,
        "availability_pattern": 0.8,
        "experience_years": 0.8,
        "consultation_fee_inr": 0.8,
    }

    def __init__(
        self,
        field_weights: dict[str, float] | None = None,
        history_weight: float = 0.70,
        query_weight: float = 0.30,
        numeric_bins: int = 5,
    ) -> None:

        if history_weight < 0 or query_weight < 0:
            raise ValueError("Similarity weights cannot be negative.")

        if history_weight + query_weight <= 0:
            raise ValueError("At least one similarity weight must be positive.")

        if numeric_bins < 2:
            raise ValueError("numeric_bins must be at least 2.")

        self.field_weights = self.DEFAULT_WEIGHTS.copy()

        if field_weights is not None:
            self.field_weights.update(field_weights)

        if any(
            weight <= 0
            for weight in self.field_weights.values()
        ):
            raise ValueError("Feature weights must be positive.")

        self.history_weight = (
            history_weight / (history_weight + query_weight)
        )

        self.query_weight = (
            query_weight / (history_weight + query_weight)
        )

        self.numeric_bins = numeric_bins

        self.vectorizer = DictVectorizer(sparse=True)

        self.providers: pd.DataFrame | None = None
        self.provider_matrix: csr_matrix | None = None

        self.provider_index: dict[str, int] = {}

        self.active_categorical_fields: list[str] = []
        self.active_numeric_fields: list[str] = []

        self.numeric_centers: dict[str, np.ndarray] = {}
        self.numeric_scales: dict[str, float] = {}

        self.is_fitted = False

    @staticmethod
    def _normalize_value(value: Any) -> str:
        """Normalize a single categorical value."""

        if value is None:
            return ""

        if isinstance(value, (list, tuple, set)):
            return ""

        try:
            if pd.isna(value):
                return ""
        except (TypeError, ValueError):
            return ""

        return " ".join(
            str(value).casefold().split()
        )

    @classmethod
    def _parse_languages(
        cls,
        value: Any,
    ) -> list[str]:
        """Convert language values into normalized tokens."""

        if value is None:
            return []

        if isinstance(value, (list, tuple, set)):
            values = value
        else:
            try:
                if pd.isna(value):
                    return []
            except (TypeError, ValueError):
                pass

            values = str(value).replace(";", ",").split(",")

        languages = {
            cls._normalize_value(language)
            for language in values
            if cls._normalize_value(language)
        }

        return sorted(languages)

    def _configure_numeric_features(
        self,
        data: pd.DataFrame,
    ) -> None:
        """Create numeric feature centers from the training dataset."""

        self.active_numeric_fields = []
        self.numeric_centers = {}
        self.numeric_scales = {}

        for field in self.NUMERIC_FIELDS:

            if field not in data.columns:
                continue

            values = pd.to_numeric(
                data[field],
                errors="coerce",
            )

            if values.notna().sum() == 0:
                continue

            self.active_numeric_fields.append(field)

            minimum = float(values.min())
            maximum = float(values.max())

            centers = np.linspace(
                minimum,
                maximum,
                self.numeric_bins,
            )

            scale = (maximum - minimum) / max(
                self.numeric_bins - 1,
                1,
            )

            if scale == 0:
                scale = 1.0

            self.numeric_centers[field] = centers
            self.numeric_scales[field] = scale

    def _build_feature_dict(
        self,
        row: dict[str, Any],
    ) -> dict[str, float]:
        """Convert provider attributes into weighted features."""

        features: dict[str, float] = {}

        for field in self.active_categorical_fields:

            value = self._normalize_value(
                row.get(field)
            )

            if value:
                features[
                    f"{field}={value}"
                ] = self.field_weights[field]

        language_values = self._parse_languages(
            row.get(self.LANGUAGE_FIELD)
        )

        for language in language_values:
            features[
                f"language={language}"
            ] = self.field_weights["languages"]

        for field in self.active_numeric_fields:

            raw_value = row.get(field)

            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                continue

            if not np.isfinite(value):
                continue

            centers = self.numeric_centers[field]
            scale = self.numeric_scales[field]

            weight = self.field_weights[field]

            for index, center in enumerate(centers):

                distance = (value - center) / scale

                similarity = np.exp(
                    -0.5 * (distance ** 2)
                )

                features[
                    f"{field}_bin_{index}"
                ] = float(weight * similarity)

        return features

    def fit(
        self,
        providers: pd.DataFrame,
    ) -> ContentBasedRecommender:
        """Fit the provider feature representation."""

        self.is_fitted = False

        missing = (
            self.REQUIRED_PROVIDER_COLUMNS
            - set(providers.columns)
        )

        if missing:
            raise ValueError(
                f"Missing provider columns: {sorted(missing)}"
            )

        if providers.empty:
            raise ValueError("Provider dataset cannot be empty.")

        data = providers.copy()

        data["provider_id"] = (
            data["provider_id"]
            .astype(str)
            .str.strip()
        )

        if data["provider_id"].eq("").any():
            raise ValueError("Provider IDs cannot be empty.")

        if data["provider_id"].duplicated().any():
            raise ValueError("Provider IDs must be unique.")

        self.active_categorical_fields = [
            field
            for field in self.CATEGORICAL_FIELDS
            if field in data.columns
        ]

        for field in self.active_categorical_fields:

            if field == self.LANGUAGE_FIELD:
                data[field] = data[field].apply(
                    self._parse_languages
                )
            else:
                data[field] = data[field].map(
                self._normalize_value
            )

        for field in self.NUMERIC_FIELDS:
            if field in data.columns:
                data[field] = pd.to_numeric(
                    data[field],
                    errors="coerce",
                )

        self._configure_numeric_features(data)

        if self.LANGUAGE_FIELD in data.columns:
            data[self.LANGUAGE_FIELD] = data[
                self.LANGUAGE_FIELD
            ].apply(self._parse_languages)

        records = data.to_dict(orient="records")

        feature_dicts = [
            self._build_feature_dict(record)
            for record in records
        ]

        self.vectorizer = DictVectorizer(
            sparse=True
        )

        self.provider_matrix = (
            self.vectorizer.fit_transform(feature_dicts)
        )

        self.providers = data.reset_index(drop=True)

        self.provider_index = {
            provider_id: index
            for index, provider_id in enumerate(
                self.providers["provider_id"]
            )
        }

        self.is_fitted = True

        return self

    def _check_fitted(self) -> None:

        if (
            not self.is_fitted
            or self.providers is None
            or self.provider_matrix is None
        ):
            raise RuntimeError(
                "Fit the model before making recommendations."
            )

    def _get_saved_provider_ids(
        self,
        user_id: str,
        interactions: pd.DataFrame,
    ) -> list[str]:
        """Return providers explicitly saved by the requested user."""

        missing = (
            self.REQUIRED_INTERACTION_COLUMNS
            - set(interactions.columns)
        )

        if missing:
            raise ValueError(
                f"Missing interaction columns: {sorted(missing)}"
            )

        user_interactions = interactions[
            interactions["user_id"].astype(str)
            == str(user_id)
        ]

        saved = user_interactions[
            user_interactions["interaction"]
            .astype(str)
            .str.strip()
            .str.casefold()
            .eq("save")
        ]

        saved_ids = (
            saved["provider_id"]
            .astype(str)
            .unique()
            .tolist()
        )

        unknown_ids = (
            set(saved_ids)
            - set(self.provider_index)
        )

        if unknown_ids:
            raise ValueError(
                "Interactions contain unknown provider IDs: "
                f"{sorted(unknown_ids)}"
            )

        return saved_ids

    def _build_user_profile(
        self,
        saved_provider_ids: list[str],
    ) -> csr_matrix | None:
        """Build a profile from previously saved providers."""

        if not saved_provider_ids:
            return None

        indices = [
            self.provider_index[provider_id]
            for provider_id in saved_provider_ids
        ]

        saved_matrix = self.provider_matrix[indices]

        profile = csr_matrix(
            np.asarray(
                saved_matrix.mean(axis=0)
            )
        )

        return normalize(profile)

    def _build_query_vector(
        self,
        specialty: str | None,
        location: str | None,
        consultation_type: str | None,
        languages: list[str] | str | None = None,
        availability_pattern: str | None = None,
    ) -> csr_matrix | None:
        """Build a vector from explicit user preferences."""

        query = {
            "specialty": specialty,
            "location": location,
            "consultation_type": consultation_type,
            "availability_pattern": availability_pattern,
            "languages": languages,
        }

        features = self._build_feature_dict(query)

        if not features:
            return None

        vector = self.vectorizer.transform(
            [features]
        )

        if vector.nnz == 0:
            return None

        return normalize(vector)

    def recommend(
        self,
        user_id: str,
        interactions: pd.DataFrame,
        specialty: str | None = None,
        location: str | None = None,
        consultation_type: str | None = None,
        top_k: int = 5,
        exclude_saved: bool = True,
        languages: list[str] | str | None = None,
        min_experience_years: float | None = None,
        max_consultation_fee_inr: float | None = None,
        availability_pattern: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Generate personalized provider recommendations.

        Specialty:
            Strict eligibility filter.

        Location, consultation type, languages and availability:
            Soft preferences used for similarity ranking.

        Minimum experience and maximum fee:
            Optional hard eligibility constraints.
        """

        self._check_fitted()

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if (
            min_experience_years is not None
            and min_experience_years < 0
        ):
            raise ValueError(
                "Minimum experience cannot be negative."
            )

        if (
            max_consultation_fee_inr is not None
            and max_consultation_fee_inr < 0
        ):
            raise ValueError(
                "Maximum consultation fee cannot be negative."
            )

        if (
            min_experience_years is not None
            and "experience_years"
            not in self.active_numeric_fields
        ):
            raise ValueError(
                "Experience filtering requires experience_years data."
            )

        if (
            max_consultation_fee_inr is not None
            and "consultation_fee_inr"
            not in self.active_numeric_fields
        ):
            raise ValueError(
                "Fee filtering requires consultation_fee_inr data."
            )

        saved_ids = self._get_saved_provider_ids(
            user_id,
            interactions,
        )

        user_profile = self._build_user_profile(
            saved_ids
        )

        query_vector = self._build_query_vector(
            specialty,
            location,
            consultation_type,
            languages,
            availability_pattern,
        )

        candidates = self.providers.copy()

        # Specialty is the only categorical hard filter.
        if specialty:
            selected_specialty = self._normalize_value(
                specialty
            )

            candidates = candidates[
                candidates["specialty"]
                == selected_specialty
            ]

        # Minimum experience is a hard eligibility condition.
        if min_experience_years is not None:
            candidates = candidates[
                candidates["experience_years"].notna()
                & (
                    candidates["experience_years"]
                    >= min_experience_years
                )
            ]

        # Maximum consultation fee is a hard eligibility condition.
        if max_consultation_fee_inr is not None:
            candidates = candidates[
                candidates["consultation_fee_inr"].notna()
                & (
                    candidates["consultation_fee_inr"]
                    <= max_consultation_fee_inr
                )
            ]

        # Exclude only explicitly saved providers when requested.
        if exclude_saved and saved_ids:
            candidates = candidates[
                ~candidates["provider_id"].isin(saved_ids)
            ]

        if candidates.empty:
            return []

        candidate_indices = [
            self.provider_index[provider_id]
            for provider_id in candidates["provider_id"]
        ]

        candidate_matrix = self.provider_matrix[
            candidate_indices
        ]

        # Similarity to saved-provider history.
        if user_profile is not None:
            history_scores = cosine_similarity(
                candidate_matrix,
                user_profile,
            ).ravel()
        else:
            history_scores = np.zeros(
                len(candidates)
            )

        # Similarity to explicit request preferences.
        if query_vector is not None:
            query_scores = cosine_similarity(
                candidate_matrix,
                query_vector,
            ).ravel()
        else:
            query_scores = np.zeros(
                len(candidates)
            )

        # Use available evidence without penalizing cold-start users.
        if (
            user_profile is not None
            and query_vector is not None
        ):
            final_scores = (
                self.history_weight * history_scores
                + self.query_weight * query_scores
            )

        elif user_profile is not None:
            final_scores = history_scores

        elif query_vector is not None:
            final_scores = query_scores

        else:
            final_scores = np.zeros(
                len(candidates)
            )

        results = []

        for position, (_, provider) in enumerate(
            candidates.iterrows()
        ):

            matched_attributes = []

            if specialty:
                matched_attributes.append(
                    f"Matches selected {specialty} specialty"
                )

            if (
                location
                and provider.get("location")
                == self._normalize_value(location)
            ):
                matched_attributes.append(
                    f"Matches preferred location: {location}"
                )

            if (
                consultation_type
                and provider.get("consultation_type")
                == self._normalize_value(consultation_type)
            ):
                matched_attributes.append(
                    f"Matches consultation type: {consultation_type}"
                )

            if languages:
                preferred_languages = self._parse_languages(
                    languages
                )

                provider_languages = self._parse_languages(
                    provider.get("languages")
                )

                if set(preferred_languages).intersection(
                    provider_languages
                ):
                    matched_attributes.append(
                        "Matches at least one preferred language"
                    )

            if (
                availability_pattern
                and provider.get("availability_pattern")
                == self._normalize_value(availability_pattern)
            ):
                matched_attributes.append(
                    f"Matches availability preference: "
                    f"{availability_pattern}"
                )

            if min_experience_years is not None:
                matched_attributes.append(
                    f"Meets minimum experience: "
                    f"{min_experience_years} years"
                )

            if max_consultation_fee_inr is not None:
                matched_attributes.append(
                    f"Meets maximum consultation fee: "
                    f"INR {max_consultation_fee_inr}"
                )

            if (
                user_profile is not None
                and history_scores[position] > 0
            ):
                matched_attributes.append(
                    "Similar attributes to previously saved providers"
                )

            if not matched_attributes:
                matched_attributes.append(
                    "No specific preference match was identified"
                )

            provider_data = provider.to_dict()

            results.append({
                "provider": provider_data,
                "provider_id": provider["provider_id"],
                "content_score": round(
                    float(final_scores[position]),
                    4,
                ),
                "history_similarity": round(
                    float(history_scores[position]),
                    4,
                ),
                "query_similarity": round(
                    float(query_scores[position]),
                    4,
                ),
                "matched_attributes": matched_attributes,
                "explanation": (
                    "Ranked using provider attribute similarity "
                    "and available user preferences. "
                    "This score represents preference relevance, "
                    "not clinical quality."
                ),
                "data_completeness": (
                    "Synthetic demo provider data"
                    if provider_data.get("is_demo", False)
                    else "Provider attributes supplied in dataset"
                ),
            })

        # Deterministic ordering.
        results.sort(
            key=lambda item: (
                -item["content_score"],
                item["provider_id"],
            )
        )

        return results[:top_k]

    def similar_providers(
        self,
        provider_id: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Find providers with similar attributes."""

        self._check_fitted()

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if provider_id not in self.provider_index:
            raise ValueError(
                f"Unknown provider ID: {provider_id}"
            )

        index = self.provider_index[provider_id]

        similarities = cosine_similarity(
            self.provider_matrix[index],
            self.provider_matrix,
        ).ravel()

        similarities[index] = -1.0

        ranked_indices = sorted(
            range(len(similarities)),
            key=lambda i: (
                -similarities[i],
                self.providers.iloc[i]["provider_id"],
            ),
        )

        results = []

        for candidate_index in ranked_indices[:top_k]:

            provider = self.providers.iloc[
                candidate_index
            ]

            results.append({
                "provider": provider.to_dict(),
                "similarity": round(
                    float(similarities[candidate_index]),
                    4,
                ),
            })

        return results
