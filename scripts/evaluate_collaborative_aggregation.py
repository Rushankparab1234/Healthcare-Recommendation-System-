"""
Compare aggregation strategies for item-based collaborative filtering.

Strategies:
- mean: current implementation
- max: strongest similarity to any provider saved by the user
- sum: total similarity to all providers saved by the user

The script uses the same leave-one-positive-save-out protocol:
- Only "save" interactions are positive signals.
- One save is held out per evaluation case.
- The remaining interactions train the collaborative model.
- Saved providers are excluded from recommendations.
- Only strictly positive similarity scores are eligible, matching the
  current CollaborativeFilteringRecommender implementation.

Run from the project root:
    .\.venv\Scripts\python.exe scripts\evaluate_collaborative_aggregation.py

This script does not modify recommender source code or input datasets.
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
STRATEGIES = ("mean", "max", "sum")


def dcg_at_k(rank: int | None, k: int) -> float:
    """Binary-relevance DCG for one held-out relevant provider."""
    if rank is None or rank > k:
        return 0.0
    return 1.0 / np.log2(rank + 1)


def evaluate_one_case(
    ranked_provider_ids: list[str],
    target_provider_id: str,
    k: int,
) -> dict[str, float]:
    """Calculate ranking metrics for one case with one relevant target."""
    try:
        target_rank = ranked_provider_ids.index(target_provider_id) + 1
    except ValueError:
        target_rank = None

    found = target_rank is not None and target_rank <= k

    precision = (1.0 / k) if found else 0.0
    recall = 1.0 if found else 0.0
    ndcg = dcg_at_k(target_rank, k)
    average_precision = (1.0 / target_rank) if found else 0.0

    return {
        "precision_at_5": precision,
        "recall_at_5": recall,
        "ndcg_at_5": ndcg,
        "map_at_5": average_precision,
        "target_found": float(found),
        "target_rank": float(target_rank) if found else np.nan,
        "target_rank_full": float(target_rank) if target_rank is not None else np.nan,
    }


def aggregate_scores(
    similarity_values: np.ndarray,
    strategy: str,
) -> float:
    if similarity_values.size == 0:
        return 0.0

    if strategy == "mean":
        return float(np.mean(similarity_values))
    if strategy == "max":
        return float(np.max(similarity_values))
    if strategy == "sum":
        return float(np.sum(similarity_values))

    raise ValueError(f"Unknown aggregation strategy: {strategy}")


def rank_candidates(
    scored_candidates: list[tuple[str, float]],
    strategy: str,
    saved_provider_count: int,
) -> list[tuple[str, float]]:
    """
    Sort scores using a precision-normalized key.

    Mean and sum are mathematically proportional within one evaluation case.
    Rounding only the sorting key prevents floating-point noise from breaking
    ties. Original scores are retained in the output CSV.
    """

    def ranking_score(score: float) -> float:
        # Sum is exactly a positive scalar multiple of mean for a fixed case.
        # Normalize it back to mean scale before sorting to guarantee the same
        # mathematical ordering despite floating-point representation.
        if strategy == "sum":
            score = score / saved_provider_count
        return round(score, 12)

    return sorted(
        scored_candidates,
        key=lambda item: (-ranking_score(item[1]), item[0]),
    )


def main() -> None:
    if not PROVIDERS_PATH.exists():
        raise FileNotFoundError(f"Provider file not found: {PROVIDERS_PATH}\nExpected data/synthetic/providers_v2.csv.")
    if not INTERACTIONS_PATH.exists():
        raise FileNotFoundError(f"Interaction file not found: {INTERACTIONS_PATH}")

    providers = pd.read_csv(PROVIDERS_PATH)
    interactions = pd.read_csv(INTERACTIONS_PATH)

    required_provider_columns = {"provider_id", "name"}
    required_interaction_columns = {"user_id", "provider_id", "interaction"}

    missing_provider_columns = required_provider_columns - set(providers.columns)
    missing_interaction_columns = required_interaction_columns - set(interactions.columns)

    if missing_provider_columns:
        raise ValueError(f"providers_v2.csv missing columns: {sorted(missing_provider_columns)}")
    if missing_interaction_columns:
        raise ValueError(f"interactions.csv missing columns: {sorted(missing_interaction_columns)}")

    providers = providers.copy()
    interactions = interactions.copy()

    providers["provider_id"] = providers["provider_id"].astype(str).str.strip()
    interactions["provider_id"] = interactions["provider_id"].astype(str).str.strip()
    interactions["user_id"] = interactions["user_id"].astype(str).str.strip()
    interactions["interaction"] = interactions["interaction"].fillna("").astype(str).str.strip().str.casefold()

    if providers["provider_id"].duplicated().any():
        raise ValueError("Provider IDs must be unique.")

    known_provider_ids = set(providers["provider_id"])
    unknown_ids = set(interactions["provider_id"]) - known_provider_ids
    if unknown_ids:
        raise ValueError(f"Interactions contain unknown provider IDs: {sorted(unknown_ids)}")

    saves = interactions[interactions["interaction"] == "save"].copy()
    save_counts = saves.groupby("user_id")["provider_id"].nunique()
    eligible_users = sorted(save_counts[save_counts >= 2].index.tolist())

    case_metrics: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    ranking_rows: list[dict[str, Any]] = []

    evaluation_case_number = 0

    for user_id in eligible_users:
        user_saves = saves[saves["user_id"] == user_id]

        for heldout_index, heldout in user_saves.iterrows():
            evaluation_case_number += 1
            target_provider_id = str(heldout["provider_id"])

            train_interactions = interactions.drop(index=heldout_index).copy()

            model = CollaborativeFilteringRecommender()
            model.fit(providers, train_interactions)

            saved_provider_ids = model._get_saved_provider_ids(user_id)

            if not saved_provider_ids:
                raise RuntimeError(
                    f"User {user_id} has no remaining saves after holding out "
                    f"{target_provider_id}. This case should not be eligible."
                )

            similarity_to_saved = model.item_similarity.loc[:, saved_provider_ids]

            # Exclude providers already saved by this user.
            candidate_ids = [
                provider_id
                for provider_id in model.item_similarity.index.astype(str)
                if provider_id not in set(saved_provider_ids)
            ]

            case_strategy_rankings: dict[str, list[str]] = {}

            for strategy in STRATEGIES:
                scored_candidates = []

                for provider_id in candidate_ids:
                    values = similarity_to_saved.loc[provider_id].to_numpy(dtype=float)
                    score = aggregate_scores(values, strategy)

                    # Match the existing model's positive-score eligibility rule.
                    if score <= 0:
                        continue

                    scored_candidates.append((provider_id, score))

                scored_candidates = rank_candidates(
                    scored_candidates,
                    strategy=strategy,
                    saved_provider_count=len(saved_provider_ids),
                )
                ranked_ids = [provider_id for provider_id, _ in scored_candidates]
                case_strategy_rankings[strategy] = ranked_ids

                metric_values = evaluate_one_case(
                    ranked_provider_ids=ranked_ids,
                    target_provider_id=target_provider_id,
                    k=TOP_K,
                )

                case_metrics.append(
                    {
                        "case_id": evaluation_case_number,
                        "user_id": user_id,
                        "target_provider_id": target_provider_id,
                        "strategy": strategy,
                        "saved_provider_count": len(saved_provider_ids),
                        "candidate_count_before_top_k": len(ranked_ids),
                        "recommended_count": min(len(ranked_ids), TOP_K),
                        "target_score": (
                            next(
                                (
                                    score
                                    for provider_id, score in scored_candidates
                                    if provider_id == target_provider_id
                                ),
                                0.0,
                            )
                        ),
                        "target_found": bool(metric_values["target_found"]),
                        **metric_values,
                    }
                )

                for rank, (provider_id, score) in enumerate(scored_candidates, start=1):
                    score_rows.append(
                        {
                            "case_id": evaluation_case_number,
                            "user_id": user_id,
                            "target_provider_id": target_provider_id,
                            "strategy": strategy,
                            "provider_id": provider_id,
                            "score": score,
                            "rank": rank,
                            "is_target": provider_id == target_provider_id,
                        }
                    )

                for rank, provider_id in enumerate(ranked_ids[:TOP_K], start=1):
                    ranking_rows.append(
                        {
                            "case_id": evaluation_case_number,
                            "user_id": user_id,
                            "target_provider_id": target_provider_id,
                            "strategy": strategy,
                            "rank": rank,
                            "provider_id": provider_id,
                        }
                    )

            # The sum and mean rankings should be identical for a fixed user case.
            if case_strategy_rankings["mean"] != case_strategy_rankings["sum"]:
                raise AssertionError(
                    "Mean and sum rankings still differ after precision-normalized "
                    "tie-breaking. Inspect the saved-provider count and score values "
                    f"for case {evaluation_case_number}, user {user_id}."
                )

    cases = pd.DataFrame(case_metrics)
    scores = pd.DataFrame(score_rows)
    rankings = pd.DataFrame(ranking_rows)

    if cases.empty:
        raise RuntimeError("No evaluation cases generated. Check that users have at least two saves.")

    summary = (
        cases.groupby("strategy")
        .agg(
            evaluation_cases=("case_id", "nunique"),
            precision_at_5=("precision_at_5", "mean"),
            recall_at_5=("recall_at_5", "mean"),
            ndcg_at_5=("ndcg_at_5", "mean"),
            map_at_5=("map_at_5", "mean"),
            target_found_rate=("target_found", "mean"),
            mean_target_rank_when_found=("target_rank", "mean"),
            mean_candidate_count=("candidate_count_before_top_k", "mean"),
            mean_recommended_count=("recommended_count", "mean"),
        )
        .reset_index()
    )

    catalog_size = providers["provider_id"].nunique()
    coverage_rows = []
    for strategy in STRATEGIES:
        strategy_ids = rankings.loc[rankings["strategy"] == strategy, "provider_id"].nunique()
        coverage_rows.append(
            {
                "strategy": strategy,
                "catalog_coverage_at_5": strategy_ids / catalog_size if catalog_size else 0.0,
                "unique_providers_recommended": strategy_ids,
            }
        )
    coverage = pd.DataFrame(coverage_rows)
    summary = summary.merge(coverage, on="strategy", how="left")

    pivot = cases.pivot(
        index="case_id",
        columns="strategy",
        values="target_rank_full",
    )
    mean_sum_rank_identical = bool(pivot["mean"].fillna(-1).equals(pivot["sum"].fillna(-1)))

    target_scores = cases.pivot(
        index="case_id",
        columns="strategy",
        values="target_score",
    )
    mean_sum_target_scores_scaled = bool(
        np.allclose(
            target_scores["sum"].to_numpy(),
            target_scores["mean"].to_numpy()
            * cases.drop_duplicates("case_id")
            .set_index("case_id")
            .loc[target_scores.index, "saved_provider_count"]
            .to_numpy(),
            rtol=1e-9,
            atol=1e-12,
        )
    )

    diagnostics = pd.DataFrame(
        [
            {"diagnostic": "evaluation_cases", "value": cases["case_id"].nunique()},
            {"diagnostic": "eligible_users", "value": len(eligible_users)},
            {"diagnostic": "provider_catalog_size", "value": catalog_size},
            {"diagnostic": "positive_save_interactions", "value": len(saves)},
            {"diagnostic": "mean_sum_rankings_identical", "value": mean_sum_rank_identical},
            {"diagnostic": "sum_equals_mean_times_saved_count", "value": mean_sum_target_scores_scaled},
            {
                "diagnostic": "mean_max_top5_order_identical_cases",
                "value": int(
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
            },
        ]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_DIR / "collaborative_aggregation_summary.csv"
    cases_path = OUTPUT_DIR / "collaborative_aggregation_cases.csv"
    scores_path = OUTPUT_DIR / "collaborative_aggregation_scores.csv"
    rankings_path = OUTPUT_DIR / "collaborative_aggregation_rankings.csv"
    diagnostics_path = OUTPUT_DIR / "collaborative_aggregation_diagnostics.csv"

    summary.to_csv(summary_path, index=False)
    cases.to_csv(cases_path, index=False)
    scores.to_csv(scores_path, index=False)
    rankings.to_csv(rankings_path, index=False)
    diagnostics.to_csv(diagnostics_path, index=False)

    print("=" * 76)
    print("COLLABORATIVE FILTERING AGGREGATION EXPERIMENT")
    print("=" * 76)
    print(f"Providers: {catalog_size}")
    print(f"Positive save interactions: {len(saves)}")
    print(f"Eligible users: {len(eligible_users)}")
    print(f"Evaluation cases: {cases['case_id'].nunique()}")
    print(f"Top K: {TOP_K}")

    print("\nMetric comparison")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print("\nAggregation diagnostics")
    print(diagnostics.to_string(index=False))

    print("\nSaved outputs:")
    for path in (
        summary_path,
        cases_path,
        scores_path,
        rankings_path,
        diagnostics_path,
    ):
        print(path)


if __name__ == "__main__":
    main()
