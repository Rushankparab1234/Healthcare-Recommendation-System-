"""
Leakage-free consolidated evaluation for HealthWise AI.

Inputs:
  data/synthetic/providers_v2.csv
  data/synthetic/interactions.csv

Run from project root:
  .\.venv\Scripts\python.exe scripts\evaluate_recommendation_system_leakage_free.py

Dependencies:
  pandas, numpy, scikit-learn

Important methodology:
- Each held-out (user, provider) save is removed before CF and popularity are fitted.
- In cold-start simulations, all saves for the target user except the sampled
  profile saves are removed from the training interactions.
- Specialty is an explicit candidate filter, not a content feature.
- Candidate pools always include the held-out target and exclude known saves.
- No timestamps are available, so this is not a chronological evaluation.
- Data are synthetic; this is not clinical validation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROVIDERS = ROOT / "data" / "synthetic" / "providers_v2.csv"
DEFAULT_INTERACTIONS = ROOT / "data" / "synthetic" / "interactions.csv"
DEFAULT_OUTPUT = ROOT / "outputs" / "leakage_free_recommender_experiments"


def clean_id(value) -> str:
    return str(value).strip()


def load_data(provider_path: Path, interaction_path: Path):
    providers = pd.read_csv(provider_path)
    interactions = pd.read_csv(interaction_path)

    required_p = {"provider_id", "name", "specialty"}
    required_i = {"user_id", "provider_id", "interaction"}
    if not required_p.issubset(providers.columns):
        raise ValueError(f"Provider file missing: {sorted(required_p - set(providers.columns))}")
    if not required_i.issubset(interactions.columns):
        raise ValueError(f"Interaction file missing: {sorted(required_i - set(interactions.columns))}")

    providers["provider_id"] = providers["provider_id"].map(clean_id)
    interactions["provider_id"] = interactions["provider_id"].map(clean_id)
    interactions["user_id"] = interactions["user_id"].map(clean_id)
    interactions["interaction"] = interactions["interaction"].astype(str).str.lower().str.strip()

    providers = providers.drop_duplicates("provider_id").reset_index(drop=True)
    interactions = interactions[interactions["interaction"].eq("save")].copy()
    interactions = interactions.drop_duplicates(["user_id", "provider_id"]).reset_index(drop=True)

    unknown = set(interactions.provider_id) - set(providers.provider_id)
    if unknown:
        raise ValueError(f"Unknown provider IDs in interactions: {sorted(unknown)}")
    if providers["provider_id"].duplicated().any():
        raise ValueError("Provider IDs must be unique.")
    return providers, interactions


def build_content_matrix(providers: pd.DataFrame):
    """Build provider features; specialty is deliberately excluded (hard filter)."""
    categorical = [
        c for c in ["location", "consultation_type", "languages", "availability_pattern"] if c in providers.columns
    ]
    numeric = [c for c in ["experience_years", "consultation_fee_inr"] if c in providers.columns]

    numeric_values = {col: pd.to_numeric(providers[col], errors="coerce") for col in numeric}
    records = []
    for _, (_, row) in enumerate(providers.iterrows()):
        features = {}
        for col in categorical:
            value = row[col]
            if pd.isna(value):
                continue
            if col == "languages":
                tokens = [token.strip().lower() for token in str(value).replace("|", ",").split(",") if token.strip()]
                for token in tokens:
                    features[f"{col}={token}"] = 1.0
            else:
                features[f"{col}={str(value).strip().lower()}"] = 1.0

        for col in numeric:
            values = numeric_values[col]
            value = pd.to_numeric(row[col], errors="coerce")
            if pd.notna(value) and values.notna().any():
                low, high = values.min(), values.max()
                features[f"{col}__scaled"] = 0.0 if high == low else float((value - low) / (high - low))
        records.append(features)

    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(records)
    return matrix


def build_item_cf(training_interactions: pd.DataFrame, provider_ids: list[str]):
    """Build item-item cosine similarities using training interactions only."""
    if training_interactions.empty:
        return {pid: i for i, pid in enumerate(provider_ids)}, np.zeros(
            (len(provider_ids), len(provider_ids)), dtype=float
        )

    user_item = (
        pd.crosstab(
            training_interactions["user_id"],
            training_interactions["provider_id"],
        )
        .reindex(columns=provider_ids, fill_value=0)
        .clip(upper=1)
    )
    similarities = cosine_similarity(user_item.T)
    return {pid: i for i, pid in enumerate(provider_ids)}, similarities


def content_scores_for_profile(
    content_matrix,
    id_to_idx: dict[str, int],
    profile_ids: list[str],
    candidate_ids: list[str],
):
    if not profile_ids or not candidate_ids:
        return {pid: 0.0 for pid in candidate_ids}

    profile_matrix = content_matrix[[id_to_idx[pid] for pid in profile_ids]]
    # scipy sparse mean(axis=0) returns np.matrix; sklearn rejects np.matrix.
    # Convert it to a regular 2D NumPy ndarray with shape (1, n_features).
    profile_vector = np.asarray(profile_matrix.mean(axis=0)).reshape(1, -1)
    candidate_matrix = content_matrix[[id_to_idx[pid] for pid in candidate_ids]]
    scores = cosine_similarity(profile_vector, candidate_matrix).ravel()
    return {pid: float(score) for pid, score in zip(candidate_ids, scores, strict=True)}


def collaborative_scores_for_profile(
    cf_index: dict[str, int],
    cf_similarity: np.ndarray,
    profile_ids: list[str],
    candidate_ids: list[str],
):
    if not profile_ids or not candidate_ids:
        return {pid: 0.0 for pid in candidate_ids}

    scores = {}
    profile_indices = [cf_index[pid] for pid in profile_ids]
    for pid in candidate_ids:
        candidate_idx = cf_index[pid]
        scores[pid] = float(np.mean([cf_similarity[profile_idx, candidate_idx] for profile_idx in profile_indices]))
    return scores


def sort_by_score(scores: dict[str, float], candidate_ids: list[str]):
    return sorted(candidate_ids, key=lambda pid: (-scores.get(pid, 0.0), pid))


def positive_cf_ranking(cf_scores: dict[str, float]):
    positive = [pid for pid, score in cf_scores.items() if score > 0]
    return sort_by_score(cf_scores, positive)


def weighted_rrf(
    cf_ranking: list[str],
    content_ranking: list[str],
    candidate_ids: list[str],
    cf_weight: float,
    content_weight: float,
    rrf_constant: int = 60,
):
    """Rank all candidates; missing CF candidates receive content-rank tie-breaks."""
    cf_positions = {pid: rank for rank, pid in enumerate(cf_ranking, start=1)}
    content_positions = {pid: rank for rank, pid in enumerate(content_ranking, start=1)}
    fused = {}
    for pid in candidate_ids:
        score = 0.0
        if pid in cf_positions:
            score += cf_weight / (rrf_constant + cf_positions[pid])
        if pid in content_positions:
            score += content_weight / (rrf_constant + content_positions[pid])
        fused[pid] = score

    return sorted(
        candidate_ids,
        key=lambda pid: (
            -fused[pid],
            content_positions.get(pid, 10**9),
            cf_positions.get(pid, 10**9),
            pid,
        ),
    )


def metric_values(ranking: list[str], target_id: str, candidate_count: int):
    rank = ranking.index(target_id) + 1 if target_id in ranking else np.nan
    reciprocal_rank = 1.0 / rank if pd.notna(rank) else 0.0
    ndcg = 1.0 / math.log2(rank + 1) if pd.notna(rank) else 0.0
    return {
        "target_rank": rank,
        "mrr": reciprocal_rank,
        "ndcg": ndcg,
        "map": reciprocal_rank,  # one relevant item per test case
        "hit_at_1": float(pd.notna(rank) and rank <= 1),
        "hit_at_3": float(pd.notna(rank) and rank <= 3),
        "candidate_count": int(candidate_count),
    }


def training_without_target(interactions: pd.DataFrame, user_id: str, target_id: str):
    mask = ~(interactions["user_id"].eq(user_id) & interactions["provider_id"].eq(target_id))
    return interactions.loc[mask].copy()


def evaluate_case(
    case_id: str,
    user_id: str,
    target_id: str,
    profile_ids: list[str],
    training_interactions: pd.DataFrame,
    providers: pd.DataFrame,
    content_matrix,
    id_to_idx: dict[str, int],
    specialty_by_id: dict[str, str],
):
    provider_ids = providers["provider_id"].tolist()
    target_specialty = specialty_by_id[target_id]

    # Specialty is treated as an explicit user query constraint.
    candidates = [pid for pid in provider_ids if specialty_by_id[pid] == target_specialty and pid not in profile_ids]
    if target_id not in candidates:
        raise RuntimeError(f"Held-out target {target_id} missing from candidate pool.")

    cf_index, cf_similarity = build_item_cf(training_interactions, provider_ids)
    cf_scores = collaborative_scores_for_profile(cf_index, cf_similarity, profile_ids, candidates)
    content_scores = content_scores_for_profile(content_matrix, id_to_idx, profile_ids, candidates)

    cf_rank = positive_cf_ranking(cf_scores)
    content_rank = sort_by_score(content_scores, candidates)

    # Popularity is calculated from the same case-specific training data.
    popularity = training_interactions["provider_id"].value_counts().to_dict()
    popularity_scores = {pid: float(popularity.get(pid, 0)) for pid in candidates}
    popularity_rank = sort_by_score(popularity_scores, candidates)

    cf_first = cf_rank + [pid for pid in content_rank if pid not in cf_rank]
    rrf_rank = weighted_rrf(cf_rank, content_rank, candidates, 0.5, 0.5)

    strategies = {
        "collaborative_only": cf_rank,
        "cf_first_content_fallback": cf_first,
        "content_only": content_rank,
        "popularity_training_only": popularity_rank,
        "rrf_50_50": rrf_rank,
    }

    # Rank-fusion weight sensitivity; missing CF candidates use content rank
    # as a deterministic secondary ordering, not as a fabricated CF score.
    for cf_weight in [0, 20, 40, 60, 80, 100]:
        content_weight = 100 - cf_weight
        strategies[f"rrf_cf_{cf_weight}_content_{content_weight}"] = weighted_rrf(
            cf_rank,
            content_rank,
            candidates,
            cf_weight / 100.0,
            content_weight / 100.0,
        )

    metric_rows = []
    recommendation_rows = []
    for strategy, ranking in strategies.items():
        values = metric_values(ranking, target_id, len(candidates))
        metric_rows.append(
            {
                "case_id": case_id,
                "user_id": user_id,
                "target_provider_id": target_id,
                "target_specialty": target_specialty,
                "profile_save_count": len(profile_ids),
                "strategy": strategy,
                "cf_target_positive": int(cf_scores.get(target_id, 0.0) > 0),
                "cf_target_score": cf_scores.get(target_id, 0.0),
                "content_target_score": content_scores.get(target_id, 0.0),
                **values,
            }
        )
        for rank, pid in enumerate(ranking, start=1):
            recommendation_rows.append(
                {
                    "case_id": case_id,
                    "user_id": user_id,
                    "strategy": strategy,
                    "rank": rank,
                    "provider_id": pid,
                    "is_target": int(pid == target_id),
                    "cf_score": cf_scores.get(pid, 0.0),
                    "content_score": content_scores.get(pid, 0.0),
                    "popularity_training_count": popularity_scores.get(pid, 0.0),
                    "is_cf_positive": int(cf_scores.get(pid, 0.0) > 0),
                }
            )

    return metric_rows, recommendation_rows, len(candidates)


def make_main_cases(providers, interactions, content_matrix, repeats: int, seed: int):
    rng = np.random.default_rng(seed)
    provider_ids = providers["provider_id"].tolist()
    id_to_idx = {pid: i for i, pid in enumerate(provider_ids)}
    specialty_by_id = providers.set_index("provider_id")["specialty"].astype(str).to_dict()

    metric_rows, recommendation_rows, case_metadata = [], [], []
    eligible_users = 0

    for user_id, group in interactions.groupby("user_id"):
        saved = sorted(set(group["provider_id"]))
        if len(saved) < 2:
            continue
        eligible_users += 1

        for repeat_idx in range(repeats):
            target_id = saved[int(rng.integers(0, len(saved)))]
            profile_ids = [pid for pid in saved if pid != target_id]
            training = training_without_target(interactions, user_id, target_id)

            case_id = f"{user_id}::{target_id}::split_{repeat_idx + 1}"
            case_metrics, case_recs, candidate_count = evaluate_case(
                case_id,
                user_id,
                target_id,
                profile_ids,
                training,
                providers,
                content_matrix,
                id_to_idx,
                specialty_by_id,
            )
            metric_rows.extend(case_metrics)
            recommendation_rows.extend(case_recs)
            case_metadata.append(
                {
                    "case_id": case_id,
                    "user_id": user_id,
                    "target_provider_id": target_id,
                    "profile_save_count": len(profile_ids),
                    "candidate_count": candidate_count,
                    "split": repeat_idx + 1,
                }
            )

    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(recommendation_rows),
        pd.DataFrame(case_metadata),
        eligible_users,
    )


def user_cluster_bootstrap(
    metrics_df: pd.DataFrame,
    comparisons: list[tuple[str, str]],
    iterations: int,
    seed: int,
):
    rng = np.random.default_rng(seed)
    rows = []
    metrics_to_compare = ["ndcg", "map", "mrr", "hit_at_1", "hit_at_3"]

    for strategy_a, strategy_b in comparisons:
        for metric in metrics_to_compare:
            subset = metrics_df[metrics_df["strategy"].isin([strategy_a, strategy_b])]
            wide = subset.pivot_table(
                index=["user_id", "case_id"],
                columns="strategy",
                values=metric,
                aggfunc="first",
            )
            if strategy_a not in wide.columns or strategy_b not in wide.columns:
                continue
            paired = wide[[strategy_a, strategy_b]].dropna()
            if paired.empty:
                continue

            user_deltas = (paired[strategy_a] - paired[strategy_b]).groupby(level="user_id").mean()
            values = user_deltas.to_numpy()
            draws = rng.choice(values, size=(iterations, len(values)), replace=True).mean(axis=1)
            rows.append(
                {
                    "strategy_a": strategy_a,
                    "strategy_b": strategy_b,
                    "metric": metric,
                    "delta_a_minus_b": float(values.mean()),
                    "ci_2_5": float(np.quantile(draws, 0.025)),
                    "ci_97_5": float(np.quantile(draws, 0.975)),
                    "probability_delta_positive": float(np.mean(draws > 0)),
                    "users": int(len(values)),
                    "paired_cases": int(len(paired)),
                    "bootstrap_iterations": int(iterations),
                }
            )
    return pd.DataFrame(rows)


def cold_start_experiments(providers, interactions, content_matrix, max_profile_size: int, seed: int):
    rng = np.random.default_rng(seed)
    provider_ids = providers["provider_id"].tolist()
    id_to_idx = {pid: i for i, pid in enumerate(provider_ids)}
    specialty_by_id = providers.set_index("provider_id")["specialty"].astype(str).to_dict()
    rows = []

    for user_id, group in interactions.groupby("user_id"):
        saved = sorted(set(group["provider_id"]))
        if not saved:
            continue

        for target_id in saved:
            available_profile = [pid for pid in saved if pid != target_id]
            for profile_size in range(0, max_profile_size + 1):
                if profile_size > len(available_profile):
                    continue
                if profile_size == 0:
                    profile_ids = []
                else:
                    profile_ids = sorted(rng.choice(available_profile, size=profile_size, replace=False).tolist())

                # Remove every target-user save not explicitly in the simulated profile.
                keep_mask = ~interactions["user_id"].eq(user_id) | interactions["provider_id"].isin(profile_ids)
                training = interactions.loc[keep_mask].copy()
                # The held-out target must never be part of training.
                training = training.loc[~(training["user_id"].eq(user_id) & training["provider_id"].eq(target_id))]

                candidates = [
                    pid
                    for pid in provider_ids
                    if specialty_by_id[pid] == specialty_by_id[target_id] and pid not in profile_ids
                ]
                if target_id not in candidates:
                    continue

                popularity = training["provider_id"].value_counts().to_dict()
                pop_scores = {pid: float(popularity.get(pid, 0)) for pid in candidates}
                pop_rank = sort_by_score(pop_scores, candidates)

                if profile_size == 0:
                    strategies = {"zero_history_popularity": pop_rank}
                else:
                    cf_index, cf_similarity = build_item_cf(training, provider_ids)
                    cf_scores = collaborative_scores_for_profile(cf_index, cf_similarity, profile_ids, candidates)
                    content_scores = content_scores_for_profile(content_matrix, id_to_idx, profile_ids, candidates)
                    cf_rank = positive_cf_ranking(cf_scores)
                    content_rank = sort_by_score(content_scores, candidates)
                    strategies = {
                        "collaborative_only": cf_rank,
                        "cf_first_content_fallback": (cf_rank + [pid for pid in content_rank if pid not in cf_rank]),
                        "content_only": content_rank,
                    }

                for strategy, ranking in strategies.items():
                    rows.append(
                        {
                            "user_id": user_id,
                            "target_provider_id": target_id,
                            "profile_save_count": profile_size,
                            "strategy": strategy,
                            **metric_values(ranking, target_id, len(candidates)),
                        }
                    )

    return pd.DataFrame(rows)


def catalog_stress_experiment(providers, interactions, content_matrix, repeats: int, seed: int):
    """Use a fixed set of target cases and nested candidate subsets per pool size."""
    rng = np.random.default_rng(seed)
    provider_ids = providers["provider_id"].tolist()
    id_to_idx = {pid: i for i, pid in enumerate(provider_ids)}
    specialty_by_id = providers.set_index("provider_id")["specialty"].astype(str).to_dict()
    rows = []

    for user_id, group in interactions.groupby("user_id"):
        saved = sorted(set(group["provider_id"]))
        if len(saved) < 2:
            continue
        for split in range(repeats):
            target_id = saved[int(rng.integers(0, len(saved)))]
            profile_ids = [pid for pid in saved if pid != target_id]
            all_candidates = [
                pid
                for pid in provider_ids
                if specialty_by_id[pid] == specialty_by_id[target_id] and pid not in profile_ids
            ]
            if target_id not in all_candidates:
                continue

            scores = content_scores_for_profile(content_matrix, id_to_idx, profile_ids, all_candidates)
            distractors = [pid for pid in all_candidates if pid != target_id]
            rng.shuffle(distractors)
            max_size = min(5, len(all_candidates))

            for pool_size in range(2, max_size + 1):
                selected = [target_id] + distractors[: pool_size - 1]
                ranking = sort_by_score(scores, selected)
                rows.append(
                    {
                        "case_id": f"{user_id}::{target_id}::split_{split + 1}",
                        "user_id": user_id,
                        "target_provider_id": target_id,
                        "candidate_pool_size": pool_size,
                        **metric_values(ranking, target_id, len(selected)),
                    }
                )
    return pd.DataFrame(rows)


def diversity_metrics(recommendations: pd.DataFrame):
    rows = []
    if recommendations.empty:
        return pd.DataFrame()
    catalog_size = recommendations["provider_id"].nunique()

    for strategy, group in recommendations.groupby("strategy"):
        for cutoff in [3, 5]:
            top = group[group["rank"] <= cutoff]
            counts = top["provider_id"].value_counts()
            if counts.empty:
                continue
            shares = counts / counts.sum()
            values = counts.to_numpy(dtype=float)
            gini = (
                float(np.abs(np.subtract.outer(values, values)).sum() / (2 * len(values) * values.sum()))
                if values.sum()
                else 0.0
            )
            rows.append(
                {
                    "strategy": strategy,
                    "cutoff": cutoff,
                    "unique_providers": int(counts.size),
                    "catalog_coverage": float(counts.size / catalog_size) if catalog_size else 0.0,
                    "exposures": int(counts.sum()),
                    "gini": gini,
                    "hhi": float((shares**2).sum()),
                    "top_5_provider_exposure_share": float(shares.head(5).sum()),
                    "mean_recommendations_per_case": float(top.groupby("case_id").size().mean()),
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--providers", type=Path, default=DEFAULT_PROVIDERS)
    parser.add_argument("--interactions", type=Path, default=DEFAULT_INTERACTIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--max-profile-size", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.repeats < 1 or args.bootstrap < 1:
        raise ValueError("--repeats and --bootstrap must be positive integers.")

    args.output.mkdir(parents=True, exist_ok=True)
    providers, interactions = load_data(args.providers, args.interactions)
    content_matrix = build_content_matrix(providers)

    main_metrics, recommendations, cases, eligible_users = make_main_cases(
        providers, interactions, content_matrix, args.repeats, args.seed
    )

    main_metrics.to_csv(args.output / "strategy_case_metrics.csv", index=False)
    recommendations.to_csv(args.output / "strategy_recommendations.csv", index=False)
    cases.to_csv(args.output / "evaluation_cases.csv", index=False)

    summary = (
        main_metrics.groupby("strategy")
        .agg(
            cases=("case_id", "nunique"),
            users=("user_id", "nunique"),
            mean_ndcg=("ndcg", "mean"),
            mean_map=("map", "mean"),
            mean_mrr=("mrr", "mean"),
            hit_at_1=("hit_at_1", "mean"),
            hit_at_3=("hit_at_3", "mean"),
            mean_target_rank=("target_rank", "mean"),
            mean_candidate_count=("candidate_count", "mean"),
            positive_cf_target_coverage=("cf_target_positive", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(args.output / "overall_strategy_summary.csv", index=False)

    comparisons = [
        ("collaborative_only", "content_only"),
        ("cf_first_content_fallback", "collaborative_only"),
        ("cf_first_content_fallback", "content_only"),
        ("rrf_50_50", "collaborative_only"),
        ("rrf_50_50", "content_only"),
        ("popularity_training_only", "content_only"),
    ]
    bootstrap = user_cluster_bootstrap(main_metrics, comparisons, args.bootstrap, args.seed + 1)
    bootstrap.to_csv(args.output / "paired_user_bootstrap.csv", index=False)

    specialty = (
        main_metrics.groupby(["strategy", "target_specialty"])
        .agg(
            cases=("case_id", "nunique"),
            mean_ndcg=("ndcg", "mean"),
            mean_map=("map", "mean"),
            mean_mrr=("mrr", "mean"),
            hit_at_1=("hit_at_1", "mean"),
            hit_at_3=("hit_at_3", "mean"),
            mean_target_rank=("target_rank", "mean"),
        )
        .reset_index()
    )
    specialty.to_csv(args.output / "by_specialty_summary.csv", index=False)

    diversity = diversity_metrics(recommendations)
    diversity.to_csv(args.output / "exposure_diversity_summary.csv", index=False)

    cold = cold_start_experiments(providers, interactions, content_matrix, args.max_profile_size, args.seed + 2)
    cold.to_csv(args.output / "cold_start_profile_size_cases.csv", index=False)
    cold_summary = (
        cold.groupby(["profile_save_count", "strategy"])
        .agg(
            cases=("target_provider_id", "size"),
            users=("user_id", "nunique"),
            mean_ndcg=("ndcg", "mean"),
            mean_map=("map", "mean"),
            mean_mrr=("mrr", "mean"),
            hit_at_1=("hit_at_1", "mean"),
            hit_at_3=("hit_at_3", "mean"),
            mean_target_rank=("target_rank", "mean"),
        )
        .reset_index()
    )
    cold_summary.to_csv(args.output / "cold_start_profile_size_summary.csv", index=False)

    catalog = catalog_stress_experiment(providers, interactions, content_matrix, args.repeats, args.seed + 3)
    catalog.to_csv(args.output / "catalog_size_stress_cases.csv", index=False)
    catalog_summary = (
        catalog.groupby("candidate_pool_size")
        .agg(
            cases=("case_id", "nunique"),
            mean_ndcg=("ndcg", "mean"),
            mean_map=("map", "mean"),
            mean_mrr=("mrr", "mean"),
            hit_at_1=("hit_at_1", "mean"),
            hit_at_3=("hit_at_3", "mean"),
            mean_target_rank=("target_rank", "mean"),
        )
        .reset_index()
    )
    catalog_summary.to_csv(args.output / "catalog_size_stress_summary.csv", index=False)

    metadata = {
        "provider_count": int(len(providers)),
        "save_interaction_count": int(len(interactions)),
        "user_count": int(interactions.user_id.nunique()),
        "eligible_user_count": int(eligible_users),
        "evaluation_case_count": int(cases["case_id"].nunique()),
        "repeated_holdouts_per_eligible_user": int(args.repeats),
        "bootstrap_iterations": int(args.bootstrap),
        "specialties": sorted(providers["specialty"].dropna().astype(str).unique().tolist()),
        "leakage_controls": [
            "Held-out user-provider save removed before fitting item-item CF.",
            "Held-out user-provider save removed before calculating popularity.",
            "Cold-start simulation removes all target-user saves except sampled profile saves.",
            "Specialty used as candidate filter and excluded from content feature matrix.",
        ],
        "evaluation_notes": [
            "Synthetic offline evaluation; not clinical validation.",
            "No timestamps are available; no chronological split is claimed.",
            "One relevant target per case; MAP equals reciprocal rank for each case.",
            "Hit@3 can be uninformative when candidate pools contain three or fewer providers.",
            "Catalog stress test uses nested samples of existing candidates, not generated new providers.",
            "Zero-history baseline is non-personalized training-only popularity.",
        ],
        "seed": int(args.seed),
    }
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nLeakage-free experiments completed.")
    print(f"Output folder: {args.output}")
    print("\nOverall strategy summary:")
    print(summary.to_string(index=False))
    print("\nPaired user-level bootstrap:")
    print(bootstrap.to_string(index=False))
    print("\nCold-start summary:")
    print(cold_summary.to_string(index=False))
    print("\nCatalog-size stress summary:")
    print(catalog_summary.to_string(index=False))
    print("\nMetadata:")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
