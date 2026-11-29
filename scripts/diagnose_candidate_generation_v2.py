"""
Candidate-generation diagnostics for HealthWise AI recommendation models.

Run from the project root:
    python scripts/diagnose_candidate_generation_v2.py

This script does not modify model code or datasets. It performs the same
leave-one-positive-save-out evaluation used by the v2 experiments and writes
three diagnostic CSV files under outputs/.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.recommendation.collaborative import CollaborativeFilteringRecommender
from ai_engine.recommendation.content_based import ContentBasedRecommender

PROVIDERS_PATH = PROJECT_ROOT / "data" / "synthetic" / "providers_v2.csv"
INTERACTIONS_PATH = PROJECT_ROOT / "data" / "synthetic" / "interactions.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TOP_K = 5
RANDOM_SEED = 42


def normalize_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip().casefold()


def get_provider_dict(item: dict[str, Any]) -> dict[str, Any]:
    nested = item.get("provider")
    if isinstance(nested, dict):
        return nested
    return item


def get_provider_id(item: dict[str, Any]) -> str:
    provider = get_provider_dict(item)
    value = item.get("provider_id", provider.get("provider_id"))
    return str(value) if value is not None else ""


def get_score(item: dict[str, Any], keys: tuple[str, ...]) -> float:
    for key in keys:
        value = item.get(key)
        if value is not None:
            try:
                number = float(value)
                if np.isfinite(number):
                    return number
            except (TypeError, ValueError):
                pass
    return np.nan


def main() -> None:
    if not PROVIDERS_PATH.exists():
        raise FileNotFoundError(f"Missing provider dataset: {PROVIDERS_PATH}")
    if not INTERACTIONS_PATH.exists():
        raise FileNotFoundError(f"Missing interaction dataset: {INTERACTIONS_PATH}")

    providers = pd.read_csv(PROVIDERS_PATH)
    interactions = pd.read_csv(INTERACTIONS_PATH)

    required_provider_cols = {"provider_id", "name", "specialty"}
    required_interaction_cols = {"user_id", "provider_id", "interaction"}
    missing_provider = required_provider_cols - set(providers.columns)
    missing_interaction = required_interaction_cols - set(interactions.columns)
    if missing_provider:
        raise ValueError(f"providers_v2.csv is missing columns: {sorted(missing_provider)}")
    if missing_interaction:
        raise ValueError(f"interactions.csv is missing columns: {sorted(missing_interaction)}")

    providers["provider_id"] = providers["provider_id"].astype(str)
    interactions["provider_id"] = interactions["provider_id"].astype(str)
    interactions["user_id"] = interactions["user_id"].astype(str)
    interactions["interaction"] = interactions["interaction"].astype(str).str.strip().str.casefold()

    saves = interactions[interactions["interaction"] == "save"].copy()
    save_counts = saves.groupby("user_id")["provider_id"].nunique()
    eligible_users = sorted(save_counts[save_counts >= 2].index.tolist())

    print("=" * 76)
    print("CANDIDATE GENERATION DIAGNOSTICS V2")
    print("=" * 76)
    print(f"Providers: {len(providers)}")
    print(f"Positive save interactions: {len(saves)}")
    print(f"Eligible users: {len(eligible_users)}")
    print(f"Evaluation cases: {int(saves['user_id'].isin(eligible_users).sum())}")
    print(f"Top K: {TOP_K}")

    case_rows: list[dict[str, Any]] = []
    membership_rows: list[dict[str, Any]] = []

    for user_id in eligible_users:
        user_saves = saves[saves["user_id"] == user_id]
        for heldout_index, heldout in user_saves.iterrows():
            target_provider_id = str(heldout["provider_id"])
            target_row = providers[providers["provider_id"] == target_provider_id]
            if target_row.empty:
                continue
            specialty = str(target_row.iloc[0]["specialty"])
            train_interactions = interactions.drop(index=heldout_index).copy()

            content_model = ContentBasedRecommender()
            content_model.fit(providers)
            content_results = content_model.recommend(
                user_id=user_id,
                interactions=train_interactions,
                specialty=specialty,
                top_k=TOP_K,
                exclude_saved=True,
            )

            collaborative_model = CollaborativeFilteringRecommender()
            collaborative_model.fit(providers, train_interactions)
            collaborative_results = collaborative_model.recommend(
                user_id=user_id,
                top_k=len(providers),
                exclude_saved=True,
            )

            content_results = [
                item
                for item in content_results
                if normalize_text(get_provider_dict(item).get("specialty")) == normalize_text(specialty)
            ]
            collaborative_results = [
                item
                for item in collaborative_results
                if normalize_text(get_provider_dict(item).get("specialty")) == normalize_text(specialty)
            ]

            content_map = {get_provider_id(item): item for item in content_results if get_provider_id(item)}
            collab_map = {get_provider_id(item): item for item in collaborative_results if get_provider_id(item)}

            content_ids = set(content_map)
            collab_ids = set(collab_map)
            union_ids = content_ids | collab_ids
            intersection_ids = content_ids & collab_ids
            content_only_ids = content_ids - collab_ids
            collab_only_ids = collab_ids - content_ids

            specialty_catalog_ids = set(
                providers.loc[
                    providers["specialty"].map(normalize_text) == normalize_text(specialty),
                    "provider_id",
                ].astype(str)
            )
            user_saved_ids = set(
                train_interactions.loc[
                    (train_interactions["user_id"] == user_id) & (train_interactions["interaction"] == "save"),
                    "provider_id",
                ].astype(str)
            )
            eligible_specialty_ids = specialty_catalog_ids - user_saved_ids

            target_rank_content = next(
                (i for i, item in enumerate(content_results, 1) if get_provider_id(item) == target_provider_id), np.nan
            )
            target_rank_collab = next(
                (i for i, item in enumerate(collaborative_results, 1) if get_provider_id(item) == target_provider_id),
                np.nan,
            )

            case_rows.append(
                {
                    "user_id": user_id,
                    "target_provider_id": target_provider_id,
                    "specialty": specialty,
                    "specialty_catalog_size": len(specialty_catalog_ids),
                    "user_saved_count_in_specialty": len(specialty_catalog_ids & user_saved_ids),
                    "eligible_unsaved_specialty_count": len(eligible_specialty_ids),
                    "content_candidate_count": len(content_ids),
                    "collaborative_candidate_count": len(collab_ids),
                    "shared_candidate_count": len(intersection_ids),
                    "content_only_candidate_count": len(content_only_ids),
                    "collaborative_only_candidate_count": len(collab_only_ids),
                    "content_candidate_recall_of_eligible": (
                        len(content_ids & eligible_specialty_ids) / len(eligible_specialty_ids)
                        if eligible_specialty_ids
                        else np.nan
                    ),
                    "collaborative_candidate_recall_of_eligible": (
                        len(collab_ids & eligible_specialty_ids) / len(eligible_specialty_ids)
                        if eligible_specialty_ids
                        else np.nan
                    ),
                    "collaborative_coverage_of_content": (
                        len(intersection_ids) / len(content_ids) if content_ids else np.nan
                    ),
                    "candidate_jaccard": (len(intersection_ids) / len(union_ids) if union_ids else np.nan),
                    "target_rank_content": target_rank_content,
                    "target_rank_collaborative": target_rank_collab,
                    "target_found_content": target_provider_id in content_ids,
                    "target_found_collaborative": target_provider_id in collab_ids,
                    "content_candidate_ids": "|".join(sorted(content_ids)),
                    "collaborative_candidate_ids": "|".join(sorted(collab_ids)),
                    "content_only_candidate_ids": "|".join(sorted(content_only_ids)),
                    "collaborative_only_candidate_ids": "|".join(sorted(collab_only_ids)),
                }
            )

            for provider_id in sorted(union_ids):
                content_item = content_map.get(provider_id, {})
                collab_item = collab_map.get(provider_id, {})
                provider_row = providers[providers["provider_id"] == provider_id]
                provider_name = str(provider_row.iloc[0]["name"]) if not provider_row.empty else ""
                membership_rows.append(
                    {
                        "user_id": user_id,
                        "target_provider_id": target_provider_id,
                        "specialty": specialty,
                        "provider_id": provider_id,
                        "provider_name": provider_name,
                        "in_content_candidates": provider_id in content_ids,
                        "in_collaborative_candidates": provider_id in collab_ids,
                        "content_score": get_score(content_item, ("content_score", "score")),
                        "collaborative_score": get_score(collab_item, ("collaborative_score", "score")),
                        "content_rank": (
                            next(
                                (
                                    i
                                    for i, item in enumerate(content_results, 1)
                                    if get_provider_id(item) == provider_id
                                ),
                                np.nan,
                            )
                        ),
                        "collaborative_rank": (
                            next(
                                (
                                    i
                                    for i, item in enumerate(collaborative_results, 1)
                                    if get_provider_id(item) == provider_id
                                ),
                                np.nan,
                            )
                        ),
                        "is_heldout_target": provider_id == target_provider_id,
                    }
                )

    cases = pd.DataFrame(case_rows)
    membership = pd.DataFrame(membership_rows)

    if cases.empty:
        raise RuntimeError(
            "No evaluation cases were generated. Check interaction labels, provider IDs, "
            "and whether eligible users have at least two saves."
        )

    numeric_cols = [
        "specialty_catalog_size",
        "user_saved_count_in_specialty",
        "eligible_unsaved_specialty_count",
        "content_candidate_count",
        "collaborative_candidate_count",
        "shared_candidate_count",
        "content_only_candidate_count",
        "collaborative_only_candidate_count",
        "content_candidate_recall_of_eligible",
        "collaborative_candidate_recall_of_eligible",
        "collaborative_coverage_of_content",
        "candidate_jaccard",
    ]

    summary_rows = []
    for col in numeric_cols:
        summary_rows.append({"diagnostic": col, "value": cases[col].mean()})
    summary_rows.extend(
        [
            {
                "diagnostic": "cases_with_collaborative_only_candidates",
                "value": int((cases["collaborative_only_candidate_count"] > 0).sum()),
            },
            {
                "diagnostic": "cases_with_identical_candidate_sets",
                "value": int((cases["candidate_jaccard"] == 1.0).sum()),
            },
            {"diagnostic": "cases_target_found_by_content", "value": int(cases["target_found_content"].sum())},
            {
                "diagnostic": "cases_target_found_by_collaborative",
                "value": int(cases["target_found_collaborative"].sum()),
            },
            {
                "diagnostic": "cases_target_missing_from_collaborative",
                "value": int((~cases["target_found_collaborative"]).sum()),
            },
        ]
    )
    summary = pd.DataFrame(summary_rows)

    specialty_summary = (
        cases.groupby("specialty", dropna=False)
        .agg(
            evaluation_cases=("user_id", "size"),
            mean_catalog_size=("specialty_catalog_size", "mean"),
            mean_eligible_unsaved=("eligible_unsaved_specialty_count", "mean"),
            mean_content_candidates=("content_candidate_count", "mean"),
            mean_collaborative_candidates=("collaborative_candidate_count", "mean"),
            mean_shared_candidates=("shared_candidate_count", "mean"),
            mean_content_only=("content_only_candidate_count", "mean"),
            mean_collaborative_only=("collaborative_only_candidate_count", "mean"),
            collaborative_target_found_rate=("target_found_collaborative", "mean"),
        )
        .reset_index()
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_DIR / "candidate_generation_summary_v2.csv"
    cases_path = OUTPUT_DIR / "candidate_generation_cases_v2.csv"
    membership_path = OUTPUT_DIR / "candidate_generation_membership_v2.csv"
    specialty_path = OUTPUT_DIR / "candidate_generation_by_specialty_v2.csv"

    summary.to_csv(summary_path, index=False)
    cases.to_csv(cases_path, index=False)
    membership.to_csv(membership_path, index=False)
    specialty_summary.to_csv(specialty_path, index=False)

    print("\nOverall diagnostics")
    print(summary.to_string(index=False))
    print("\nBy-specialty diagnostics")
    print(specialty_summary.to_string(index=False))
    print("\nSaved outputs:")
    for path in (summary_path, cases_path, membership_path, specialty_path):
        print(path)


if __name__ == "__main__":
    main()
