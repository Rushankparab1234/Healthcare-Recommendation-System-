from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.recommendation.content_based import ContentBasedRecommender
from ai_engine.recommendation.collaborative import CollaborativeFilteringRecommender
from ai_engine.evaluation.ranking_metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    map_at_k,
    coverage_at_k,
)

PROVIDERS_PATH = PROJECT_ROOT / "data" / "synthetic" / "providers_v2.csv"
INTERACTIONS_PATH = PROJECT_ROOT / "data" / "synthetic" / "interactions.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TOP_K = 5
CONTENT_WEIGHT = 0.20
COLLABORATIVE_WEIGHT = 0.80
RRF_CONSTANT = 60


def _provider_id(item: dict[str, Any]) -> str:
    return str(item.get("provider_id", item.get("id", "")))


def _score(item: dict[str, Any], key: str) -> float:
    value = item.get(key, 0.0)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return value if np.isfinite(value) else 0.0


def _rank_items(items: list[dict[str, Any]], score_key: str) -> list[dict[str, Any]]:
    return sorted(
        items,
        key=lambda item: (-_score(item, score_key), _provider_id(item)),
    )


def _minmax_scores(items: list[dict[str, Any]], score_key: str) -> dict[str, float]:
    """Normalize scores among items returned by one model; absent items remain 0."""
    values = {
        _provider_id(item): _score(item, score_key)
        for item in items
        if _provider_id(item)
    }
    if not values:
        return {}

    low = min(values.values())
    high = max(values.values())
    if np.isclose(high, low):
        return {provider_id: 1.0 for provider_id in values}

    return {
        provider_id: (value - low) / (high - low)
        for provider_id, value in values.items()
    }


def _rank_map(items: list[dict[str, Any]], score_key: str) -> dict[str, int]:
    ordered = _rank_items(items, score_key)
    return {
        _provider_id(item): rank
        for rank, item in enumerate(ordered, start=1)
        if _provider_id(item)
    }


def _target_rank(ranked_ids: list[str], target_id: str) -> float:
    try:
        return float(ranked_ids.index(target_id) + 1)
    except ValueError:
        return np.nan


def _evaluate_rankings(
    method_name: str,
    rankings: list[list[str]],
    targets: list[str],
    catalog_size: int,
) -> dict[str, Any]:
    precisions, recalls, ndcgs, maps, target_ranks = [], [], [], [], []
    hits = []

    for ranked_ids, target_id in zip(rankings, targets):
        relevant = {target_id}
        precisions.append(precision_at_k(ranked_ids, relevant, TOP_K))
        recalls.append(recall_at_k(ranked_ids, relevant, TOP_K))
        ndcgs.append(ndcg_at_k(ranked_ids, relevant, TOP_K))
        maps.append(map_at_k(ranked_ids, relevant, TOP_K))
        rank = _target_rank(ranked_ids, target_id)
        target_ranks.append(rank)
        hits.append(float(np.isfinite(rank) and rank <= TOP_K))

    found_ranks = [rank for rank in target_ranks if np.isfinite(rank)]
    return {
        "method": method_name,
        "precision_at_5": float(np.mean(precisions)),
        "recall_at_5": float(np.mean(recalls)),
        "ndcg_at_5": float(np.mean(ndcgs)),
        "map_at_5": float(np.mean(maps)),
        "target_found_rate": float(np.mean(np.isfinite(target_ranks))),
        "hit_rate_at_5": float(np.mean(hits)),
        "mean_target_rank_when_found": (
            float(np.mean(found_ranks)) if found_ranks else np.nan
        ),
        "catalog_coverage_at_5": coverage_at_k(rankings, catalog_size, TOP_K),
        "average_result_count": float(np.mean([len(r) for r in rankings])),
    }


def _make_model_recommendations(
    providers: pd.DataFrame,
    train_interactions: pd.DataFrame,
    user_id: str,
    specialty: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    content_model = ContentBasedRecommender()
    content_model.fit(providers)

    collaborative_model = CollaborativeFilteringRecommender()

    # The collaborative recommender expects provider_id, name, and specialty.
    # Some v2 provider files may use a different display-name column or omit it.
    # Add a display-only fallback without changing the source CSV.
    collaborative_providers = providers.copy()
    if "name" not in collaborative_providers.columns:
        if "provider_name" in collaborative_providers.columns:
            collaborative_providers["name"] = collaborative_providers["provider_name"]
        elif "description" in collaborative_providers.columns:
            collaborative_providers["name"] = collaborative_providers["description"]
        else:
            collaborative_providers["name"] = (
                collaborative_providers["provider_id"].astype(str)
            )

    # fit() expects providers first and interactions second.
    collaborative_model.fit(collaborative_providers, train_interactions)

    content_results = content_model.recommend(
        user_id=user_id,
        interactions=train_interactions,
        specialty=specialty,
        top_k=len(providers),
        exclude_saved=True,
    )
    collaborative_results = collaborative_model.recommend(
        user_id=user_id,
        top_k=len(providers),
        exclude_saved=True,
    )

    # Both recommenders store provider attributes inside item["provider"].
    # Filtering on item["specialty"] would silently remove every candidate.
    content_results = [
        item for item in content_results
        if str(
            item.get("provider", {}).get("specialty", "")
        ).strip().casefold() == specialty.strip().casefold()
    ]
    collaborative_results = [
        item for item in collaborative_results
        if str(
            item.get("provider", {}).get("specialty", "")
        ).strip().casefold() == specialty.strip().casefold()
    ]
    return content_results, collaborative_results


def main() -> None:
    if not PROVIDERS_PATH.exists():
        raise FileNotFoundError(f"Missing provider dataset: {PROVIDERS_PATH}")
    if not INTERACTIONS_PATH.exists():
        raise FileNotFoundError(f"Missing interaction dataset: {INTERACTIONS_PATH}")

    providers = pd.read_csv(PROVIDERS_PATH)
    interactions = pd.read_csv(INTERACTIONS_PATH)

    required_provider_columns = {"provider_id", "specialty"}
    required_interaction_columns = {"user_id", "provider_id", "interaction", "label"}
    if not required_provider_columns.issubset(providers.columns):
        raise ValueError(f"providers_v2.csv must contain {required_provider_columns}")
    if not required_interaction_columns.issubset(interactions.columns):
        raise ValueError(
            f"interactions.csv must contain {required_interaction_columns}"
        )

    positive = interactions[
        (interactions["interaction"].astype(str).str.casefold() == "save")
        & (pd.to_numeric(interactions["label"], errors="coerce") == 1)
    ].copy()

    cases: list[dict[str, Any]] = []
    method_rankings: dict[str, list[list[str]]] = {
        "Content baseline": [],
        "Collaborative baseline": [],
        "Raw weighted fusion 20/80": [],
        "Min-max weighted fusion 20/80": [],
        "Weighted reciprocal-rank fusion 20/80": [],
    }
    targets: list[str] = []
    candidate_diagnostics: list[dict[str, Any]] = []

    eligible_users = 0
    for user_id, user_saves in positive.groupby("user_id", sort=True):
        saved_ids = user_saves["provider_id"].astype(str).tolist()
        if len(saved_ids) < 2:
            continue

        eligible_users += 1
        for held_out_provider_id in saved_ids:
            mask = ~(
                (interactions["user_id"].astype(str) == str(user_id))
                & (interactions["provider_id"].astype(str) == str(held_out_provider_id))
            )
            train_interactions = interactions.loc[mask].copy()

            target_rows = providers[
                providers["provider_id"].astype(str) == str(held_out_provider_id)
            ]
            if target_rows.empty:
                continue
            specialty = str(target_rows.iloc[0]["specialty"])

            content_results, collaborative_results = _make_model_recommendations(
                providers=providers,
                train_interactions=train_interactions,
                user_id=str(user_id),
                specialty=specialty,
            )

            content_results = _rank_items(content_results, "content_score")
            collaborative_results = _rank_items(
                collaborative_results, "collaborative_score"
            )

            content_by_id = {
                _provider_id(item): item
                for item in content_results
                if _provider_id(item)
            }
            collaborative_by_id = {
                _provider_id(item): item
                for item in collaborative_results
                if _provider_id(item)
            }

            candidate_ids = sorted(set(content_by_id) | set(collaborative_by_id))
            content_norm = _minmax_scores(content_results, "content_score")
            collaborative_norm = _minmax_scores(
                collaborative_results, "collaborative_score"
            )
            content_ranks = _rank_map(content_results, "content_score")
            collaborative_ranks = _rank_map(
                collaborative_results, "collaborative_score"
            )

            raw_scores: dict[str, float] = {}
            minmax_scores: dict[str, float] = {}
            rrf_scores: dict[str, float] = {}

            for provider_id in candidate_ids:
                content_score = _score(
                    content_by_id.get(provider_id, {}), "content_score"
                )
                collaborative_score = _score(
                    collaborative_by_id.get(provider_id, {}),
                    "collaborative_score",
                )

                raw_scores[provider_id] = (
                    CONTENT_WEIGHT * content_score
                    + COLLABORATIVE_WEIGHT * collaborative_score
                )
                minmax_scores[provider_id] = (
                    CONTENT_WEIGHT * content_norm.get(provider_id, 0.0)
                    + COLLABORATIVE_WEIGHT
                    * collaborative_norm.get(provider_id, 0.0)
                )

                content_rank = content_ranks.get(provider_id)
                collaborative_rank = collaborative_ranks.get(provider_id)
                rrf_scores[provider_id] = (
                    CONTENT_WEIGHT / (RRF_CONSTANT + content_rank)
                    if content_rank is not None else 0.0
                ) + (
                    COLLABORATIVE_WEIGHT
                    / (RRF_CONSTANT + collaborative_rank)
                    if collaborative_rank is not None else 0.0
                )

            raw_order = sorted(
                candidate_ids,
                key=lambda pid: (-raw_scores[pid], pid),
            )
            minmax_order = sorted(
                candidate_ids,
                key=lambda pid: (-minmax_scores[pid], pid),
            )
            rrf_order = sorted(
                candidate_ids,
                key=lambda pid: (-rrf_scores[pid], pid),
            )
            content_order = [
                _provider_id(item) for item in content_results
                if _provider_id(item)
            ]
            collaborative_order = [
                _provider_id(item) for item in collaborative_results
                if _provider_id(item)
            ]

            method_rankings["Content baseline"].append(content_order[:TOP_K])
            method_rankings["Collaborative baseline"].append(
                collaborative_order[:TOP_K]
            )
            method_rankings["Raw weighted fusion 20/80"].append(raw_order[:TOP_K])
            method_rankings["Min-max weighted fusion 20/80"].append(
                minmax_order[:TOP_K]
            )
            method_rankings["Weighted reciprocal-rank fusion 20/80"].append(
                rrf_order[:TOP_K]
            )
            targets.append(str(held_out_provider_id))

            case_id = f"{user_id}__{held_out_provider_id}"
            case_record: dict[str, Any] = {
                "case_id": case_id,
                "user_id": str(user_id),
                "target_provider_id": str(held_out_provider_id),
                "specialty": specialty,
                "content_candidate_count": len(content_by_id),
                "collaborative_candidate_count": len(collaborative_by_id),
                "union_candidate_count": len(candidate_ids),
                "collaborative_only_candidate_count": len(
                    set(collaborative_by_id) - set(content_by_id)
                ),
            }

            orders = {
                "content": content_order,
                "collaborative": collaborative_order,
                "raw_fusion": raw_order,
                "minmax_fusion": minmax_order,
                "weighted_rrf": rrf_order,
            }
            for name, order in orders.items():
                case_record[f"{name}_target_rank"] = _target_rank(
                    order, str(held_out_provider_id)
                )
                case_record[f"{name}_top5"] = "|".join(order[:TOP_K])

            cases.append(case_record)

            candidate_diagnostics.append({
                "case_id": case_id,
                "content_candidate_count": len(content_by_id),
                "collaborative_candidate_count": len(collaborative_by_id),
                "union_candidate_count": len(candidate_ids),
                "collaborative_only_candidate_count": len(
                    set(collaborative_by_id) - set(content_by_id)
                ),
                "content_only_candidate_count": len(
                    set(content_by_id) - set(collaborative_by_id)
                ),
            })

    if not targets:
        raise RuntimeError(
            "No evaluation cases were generated. Check the save interactions "
            "and provider IDs."
        )

    summary_rows = [
        _evaluate_rankings(
            method_name=method_name,
            rankings=rankings,
            targets=targets,
            catalog_size=len(providers),
        )
        for method_name, rankings in method_rankings.items()
    ]

    summary = pd.DataFrame(summary_rows)
    case_df = pd.DataFrame(cases)
    diagnostics_df = pd.DataFrame(candidate_diagnostics)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_DIR / "score_calibration_comparison_v2.csv"
    cases_path = OUTPUT_DIR / "score_calibration_cases_v2.csv"
    diagnostics_path = OUTPUT_DIR / "score_calibration_candidate_diagnostics_v2.csv"

    summary.to_csv(summary_path, index=False)
    case_df.to_csv(cases_path, index=False)
    diagnostics_df.to_csv(diagnostics_path, index=False)

    print("\nScore Calibration Evaluation v2")
    print("=" * 72)
    print(f"Providers: {len(providers)}")
    print(f"Positive save interactions: {len(positive)}")
    print(f"Eligible users: {eligible_users}")
    print(f"Evaluation cases: {len(targets)}")
    print(f"Content weight: {CONTENT_WEIGHT:.2f}")
    print(f"Collaborative weight: {COLLABORATIVE_WEIGHT:.2f}")
    print(f"RRF constant: {RRF_CONSTANT}")
    print("\nMetric comparison")
    print(
        summary[
            [
                "method",
                "precision_at_5",
                "recall_at_5",
                "ndcg_at_5",
                "map_at_5",
                "target_found_rate",
                "mean_target_rank_when_found",
                "catalog_coverage_at_5",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )

    print("\nCandidate generation diagnostics")
    print(
        diagnostics_df[
            [
                "content_candidate_count",
                "collaborative_candidate_count",
                "union_candidate_count",
                "collaborative_only_candidate_count",
            ]
        ].mean().to_string()
    )

    print("\nSaved outputs:")
    print(summary_path)
    print(cases_path)
    print(diagnostics_path)


if __name__ == "__main__":
    main()
