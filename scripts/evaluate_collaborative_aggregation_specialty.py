"""
Specialty-constrained collaborative aggregation experiment.

Compares mean and maximum item-item cosine similarity while restricting
candidate providers to the held-out target's specialty BEFORE ranking.

Protocol:
- Leave one positive save out for each eligible user.
- Train using all remaining interactions.
- Use only "save" interactions as positive preference signals.
- Exclude providers already saved by the user.
- Restrict candidates to the held-out provider's specialty.
- Keep only candidates with strictly positive collaborative scores.
- Rank within that specialty and evaluate the held-out target at K=5.

This is an evaluation-only script. It does not modify model code or datasets.

Run from project root:
    .\.venv\Scripts\python.exe scripts\evaluate_collaborative_aggregation_specialty.py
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

from ai_engine.recommendation.collaborative import (
    CollaborativeFilteringRecommender,
)

PROVIDERS_PATH = PROJECT_ROOT / "data" / "synthetic" / "providers_v2.csv"
INTERACTIONS_PATH = PROJECT_ROOT / "data" / "synthetic" / "interactions.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TOP_K = 5
STRATEGIES = ("mean", "max")


def normalize_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip().casefold()


def aggregate_scores(values: np.ndarray, strategy: str) -> float:
    if values.size == 0:
        return 0.0
    if strategy == "mean":
        return float(np.mean(values))
    if strategy == "max":
        return float(np.max(values))
    raise ValueError(f"Unknown strategy: {strategy}")


def evaluate_rank(
    ranked_ids: list[str],
    target_id: str,
) -> dict[str, float | bool]:
    try:
        rank = ranked_ids.index(target_id) + 1
    except ValueError:
        rank = None

    found = rank is not None and rank <= TOP_K
    return {
        "precision_at_5": (1.0 / TOP_K) if found else 0.0,
        "recall_at_5": 1.0 if found else 0.0,
        "ndcg_at_5": (1.0 / np.log2(rank + 1)) if found else 0.0,
        "map_at_5": (1.0 / rank) if found else 0.0,
        "target_found": bool(found),
        "target_rank_at_5": float(rank) if found else np.nan,
        "target_rank_full": float(rank) if rank is not None else np.nan,
    }


def main() -> None:
    if not PROVIDERS_PATH.exists():
        raise FileNotFoundError(f"Provider file not found: {PROVIDERS_PATH}")
    if not INTERACTIONS_PATH.exists():
        raise FileNotFoundError(f"Interaction file not found: {INTERACTIONS_PATH}")

    providers = pd.read_csv(PROVIDERS_PATH)
    interactions = pd.read_csv(INTERACTIONS_PATH)

    required_provider_columns = {"provider_id", "name", "specialty"}
    required_interaction_columns = {"user_id", "provider_id", "interaction"}

    missing_provider = required_provider_columns - set(providers.columns)
    missing_interaction = required_interaction_columns - set(interactions.columns)
    if missing_provider:
        raise ValueError(f"Provider dataset missing columns: {sorted(missing_provider)}")
    if missing_interaction:
        raise ValueError(f"Interaction dataset missing columns: {sorted(missing_interaction)}")

    providers = providers.copy()
    interactions = interactions.copy()

    providers["provider_id"] = providers["provider_id"].astype(str).str.strip()
    providers["specialty_normalized"] = providers["specialty"].map(normalize_text)

    interactions["provider_id"] = interactions["provider_id"].astype(str).str.strip()
    interactions["user_id"] = interactions["user_id"].astype(str).str.strip()
    interactions["interaction"] = interactions["interaction"].fillna("").astype(str).str.strip().str.casefold()

    if providers["provider_id"].duplicated().any():
        raise ValueError("Provider IDs must be unique.")

    known_provider_ids = set(providers["provider_id"])
    unknown_ids = set(interactions["provider_id"]) - known_provider_ids
    if unknown_ids:
        raise ValueError(f"Interactions contain unknown provider IDs: {sorted(unknown_ids)}")

    provider_lookup = providers.set_index("provider_id")
    saves = interactions[interactions["interaction"] == "save"].copy()
    save_counts = saves.groupby("user_id")["provider_id"].nunique()
    eligible_users = sorted(save_counts[save_counts >= 2].index.tolist())

    case_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []
    case_number = 0

    for user_id in eligible_users:
        user_saves = saves[saves["user_id"] == user_id]

        for heldout_index, heldout in user_saves.iterrows():
            case_number += 1
            target_id = str(heldout["provider_id"])
            target_specialty = str(provider_lookup.loc[target_id, "specialty"])
            target_specialty_normalized = normalize_text(target_specialty)

            train_interactions = interactions.drop(index=heldout_index).copy()

            model = CollaborativeFilteringRecommender()
            model.fit(providers.drop(columns=["specialty_normalized"]), train_interactions)

            saved_ids = model._get_saved_provider_ids(user_id)
            if not saved_ids:
                raise RuntimeError(f"User {user_id} has no saved providers after holding out {target_id}.")

            saved_id_set = set(saved_ids)

            specialty_catalog = providers[providers["specialty_normalized"] == target_specialty_normalized]
            specialty_catalog_ids = set(specialty_catalog["provider_id"].astype(str))

            eligible_ids = sorted(specialty_catalog_ids - saved_id_set)

            similarity_to_saved = model.item_similarity.loc[:, saved_ids]
            case_rankings: dict[str, list[str]] = {}

            for strategy in STRATEGIES:
                scored: list[tuple[str, float]] = []

                for candidate_id in eligible_ids:
                    values = similarity_to_saved.loc[candidate_id].to_numpy(dtype=float)
                    score = aggregate_scores(values, strategy)

                    # Match current recommender eligibility: positive scores only.
                    if score > 0:
                        scored.append((candidate_id, score))

                # Stable deterministic tie-break by provider ID.
                scored.sort(key=lambda item: (-round(item[1], 12), item[0]))
                ranked_ids = [provider_id for provider_id, _ in scored]
                case_rankings[strategy] = ranked_ids

                metrics = evaluate_rank(ranked_ids, target_id)
                target_score = next(
                    (score for provider_id, score in scored if provider_id == target_id),
                    0.0,
                )

                case_rows.append(
                    {
                        "case_id": case_number,
                        "user_id": user_id,
                        "target_provider_id": target_id,
                        "target_specialty": target_specialty,
                        "saved_provider_count": len(saved_ids),
                        "specialty_catalog_size": len(specialty_catalog_ids),
                        "eligible_same_specialty_count": len(eligible_ids),
                        "positive_score_candidate_count": len(scored),
                        "strategy": strategy,
                        "target_score": target_score,
                        "target_found": metrics["target_found"],
                        "target_rank_at_5": metrics["target_rank_at_5"],
                        "target_rank_full": metrics["target_rank_full"],
                        "precision_at_5": metrics["precision_at_5"],
                        "recall_at_5": metrics["recall_at_5"],
                        "ndcg_at_5": metrics["ndcg_at_5"],
                        "map_at_5": metrics["map_at_5"],
                    }
                )

                for rank, (provider_id, score) in enumerate(scored, start=1):
                    provider_row = provider_lookup.loc[provider_id]
                    score_rows.append(
                        {
                            "case_id": case_number,
                            "user_id": user_id,
                            "target_provider_id": target_id,
                            "target_specialty": target_specialty,
                            "strategy": strategy,
                            "provider_id": provider_id,
                            "provider_name": provider_row["name"],
                            "score": score,
                            "rank": rank,
                            "is_target": provider_id == target_id,
                        }
                    )

                for rank, provider_id in enumerate(ranked_ids[:TOP_K], start=1):
                    ranking_rows.append(
                        {
                            "case_id": case_number,
                            "user_id": user_id,
                            "target_provider_id": target_id,
                            "target_specialty": target_specialty,
                            "strategy": strategy,
                            "rank": rank,
                            "provider_id": provider_id,
                        }
                    )

            if case_rankings["mean"] == case_rankings["max"]:
                pass

    cases = pd.DataFrame(case_rows)
    scores = pd.DataFrame(score_rows)
    rankings = pd.DataFrame(ranking_rows)

    if cases.empty:
        raise RuntimeError("No evaluation cases were generated.")

    summary = (
        cases.groupby("strategy")
        .agg(
            evaluation_cases=("case_id", "nunique"),
            precision_at_5=("precision_at_5", "mean"),
            recall_at_5=("recall_at_5", "mean"),
            ndcg_at_5=("ndcg_at_5", "mean"),
            map_at_5=("map_at_5", "mean"),
            target_found_rate=("target_found", "mean"),
            mean_target_rank_when_found=("target_rank_at_5", "mean"),
            mean_eligible_same_specialty=("eligible_same_specialty_count", "mean"),
            mean_positive_candidate_count=("positive_score_candidate_count", "mean"),
        )
        .reset_index()
    )

    catalog_size = providers["provider_id"].nunique()
    coverage = (
        rankings.groupby("strategy")["provider_id"].nunique().rename("unique_providers_recommended").reset_index()
    )
    coverage["catalog_coverage_at_5"] = coverage["unique_providers_recommended"] / catalog_size
    summary = summary.merge(coverage, on="strategy", how="left")

    case_pivot = cases.pivot(index="case_id", columns="strategy", values="target_rank_full")
    target_found_by_strategy = cases.pivot(index="case_id", columns="strategy", values="target_found")

    comparison = pd.DataFrame(
        [
            {
                "evaluation_cases": cases["case_id"].nunique(),
                "mean_max_order_identical_cases": int(
                    sum(
                        1
                        for case_id in cases["case_id"].unique()
                        if rankings[(rankings["case_id"] == case_id) & (rankings["strategy"] == "mean")][
                            "provider_id"
                        ].tolist()
                        == rankings[(rankings["case_id"] == case_id) & (rankings["strategy"] == "max")][
                            "provider_id"
                        ].tolist()
                    )
                ),
                "mean_target_rank_better_cases": int(
                    (
                        (case_pivot["mean"] < case_pivot["max"])
                        & case_pivot["mean"].notna()
                        & case_pivot["max"].notna()
                    ).sum()
                ),
                "max_target_rank_better_cases": int(
                    (
                        (case_pivot["max"] < case_pivot["mean"])
                        & case_pivot["mean"].notna()
                        & case_pivot["max"].notna()
                    ).sum()
                ),
                "same_target_rank_cases": int(
                    (
                        (case_pivot["mean"] == case_pivot["max"])
                        & case_pivot["mean"].notna()
                        & case_pivot["max"].notna()
                    ).sum()
                ),
                "mean_found_targets": int(target_found_by_strategy["mean"].sum()),
                "max_found_targets": int(target_found_by_strategy["max"].sum()),
            }
        ]
    )

    specialty_summary = (
        cases.groupby(["target_specialty", "strategy"])
        .agg(
            evaluation_cases=("case_id", "nunique"),
            target_found_rate=("target_found", "mean"),
            ndcg_at_5=("ndcg_at_5", "mean"),
            map_at_5=("map_at_5", "mean"),
            mean_positive_candidate_count=("positive_score_candidate_count", "mean"),
        )
        .reset_index()
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "summary": OUTPUT_DIR / "collaborative_aggregation_specialty_summary.csv",
        "cases": OUTPUT_DIR / "collaborative_aggregation_specialty_cases.csv",
        "scores": OUTPUT_DIR / "collaborative_aggregation_specialty_scores.csv",
        "rankings": OUTPUT_DIR / "collaborative_aggregation_specialty_rankings.csv",
        "comparison": OUTPUT_DIR / "collaborative_aggregation_specialty_diagnostics.csv",
        "by_specialty": OUTPUT_DIR / "collaborative_aggregation_specialty_by_specialty.csv",
    }

    summary.to_csv(outputs["summary"], index=False)
    cases.to_csv(outputs["cases"], index=False)
    scores.to_csv(outputs["scores"], index=False)
    rankings.to_csv(outputs["rankings"], index=False)
    comparison.to_csv(outputs["comparison"], index=False)
    specialty_summary.to_csv(outputs["by_specialty"], index=False)

    print("=" * 76)
    print("SPECIALTY-CONSTRAINED COLLABORATIVE AGGREGATION EXPERIMENT")
    print("=" * 76)
    print(f"Providers: {catalog_size}")
    print(f"Positive save interactions: {len(saves)}")
    print(f"Eligible users: {len(eligible_users)}")
    print(f"Evaluation cases: {cases['case_id'].nunique()}")
    print(f"Top K: {TOP_K}")
    print("Candidate restriction: target specialty applied BEFORE ranking")

    print("\nMetric comparison")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print("\nMean vs maximum comparison")
    print(comparison.to_string(index=False))

    print("\nBy-specialty comparison")
    print(specialty_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print("\nSaved outputs:")
    for path in outputs.values():
        print(path)


if __name__ == "__main__":
    main()
