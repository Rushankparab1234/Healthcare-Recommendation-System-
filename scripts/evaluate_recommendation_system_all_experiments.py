"""
Healthcare Recommendation System: consolidated recommender evaluation.

Inputs (default paths are relative to the project root):
  data/synthetic/providers_v2.csv
  data/synthetic/interactions.csv

Run from the project root:
  .\.venv\Scripts\python.exe scripts\evaluate_recommendation_system_all_experiments.py

Dependencies:
  pandas, numpy, scikit-learn

This is an offline experiment on synthetic interaction data, not a clinical
validation study. The specialty of the held-out target is treated as an
explicit search constraint. No timestamps exist, so this script does not
claim to perform a chronological evaluation.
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
DEFAULT_OUTPUT = ROOT / "outputs" / "all_recommender_experiments"


def normalize_id(value) -> str:
    return str(value).strip()


def load_data(provider_path: Path, interaction_path: Path):
    providers = pd.read_csv(provider_path)
    interactions = pd.read_csv(interaction_path)

    required_p = {"provider_id", "name", "specialty"}
    required_i = {"user_id", "provider_id", "interaction"}
    if not required_p.issubset(providers.columns):
        raise ValueError(f"providers file missing columns: {sorted(required_p - set(providers.columns))}")
    if not required_i.issubset(interactions.columns):
        raise ValueError(f"interactions file missing columns: {sorted(required_i - set(interactions.columns))}")

    providers["provider_id"] = providers["provider_id"].map(normalize_id)
    interactions["provider_id"] = interactions["provider_id"].map(normalize_id)
    interactions["user_id"] = interactions["user_id"].map(normalize_id)
    providers = providers.drop_duplicates("provider_id").reset_index(drop=True)
    interactions = interactions[interactions["interaction"].astype(str).str.lower().eq("save")].copy()
    interactions = interactions.drop_duplicates(["user_id", "provider_id"]).reset_index(drop=True)

    unknown = set(interactions.provider_id) - set(providers.provider_id)
    if unknown:
        raise ValueError(f"Interactions reference unknown provider IDs: {sorted(unknown)[:10]}")
    return providers, interactions


def build_content_features(providers: pd.DataFrame):
    categorical = [
        c
        for c in ["specialty", "location", "consultation_type", "languages", "availability_pattern"]
        if c in providers.columns
    ]
    numeric = [c for c in ["experience_years", "consultation_fee_inr"] if c in providers.columns]
    rows = []
    for _, row in providers.iterrows():
        item = {}
        for col in categorical:
            value = row[col]
            if pd.notna(value):
                if col == "languages":
                    parts = [x.strip().lower() for x in str(value).replace("|", ",").split(",") if x.strip()]
                    for part in parts:
                        item[f"{col}={part}"] = 1.0
                else:
                    item[f"{col}={str(value).strip().lower()}"] = 1.0
        for col in numeric:
            values = pd.to_numeric(providers[col], errors="coerce")
            val = pd.to_numeric(row[col], errors="coerce")
            if pd.notna(val) and values.notna().any():
                lo, hi = values.min(), values.max()
                item[f"{col}__scaled"] = 0.0 if hi == lo else float((val - lo) / (hi - lo))
        rows.append(item)
    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(rows)
    sim = cosine_similarity(matrix)
    return matrix, sim


def rank_desc(scores: dict[str, float], candidates: list[str]):
    return sorted(candidates, key=lambda pid: (-float(scores.get(pid, 0.0)), pid))


def reciprocal_rank_fusion(rankings: list[list[str]], weights: list[float], candidates: list[str], c: int = 60):
    scores = {pid: 0.0 for pid in candidates}
    for ranking, weight in zip(rankings, weights, strict=True):
        positions = {pid: i + 1 for i, pid in enumerate(ranking)}
        for pid in candidates:
            if pid in positions:
                scores[pid] += weight / (c + positions[pid])
    return rank_desc(scores, candidates), scores


def metrics(ranking: list[str], target: str, candidate_count: int):
    if not ranking:
        return {"target_rank": np.nan, "mrr": 0.0, "ndcg": 0.0, "map": 0.0, "hit_at_3": 0.0}
    rank = ranking.index(target) + 1 if target in ranking else np.nan
    rr = 1.0 / rank if pd.notna(rank) else 0.0
    ndcg = 1.0 / math.log2(rank + 1) if pd.notna(rank) else 0.0
    ap = rr  # one relevant item per held-out case
    return {
        "target_rank": rank,
        "mrr": rr,
        "ndcg": ndcg,
        "map": ap,
        "hit_at_3": float(pd.notna(rank) and rank <= 3),
        "candidate_count": candidate_count,
    }


def make_case_rows(providers, interactions, similarity, seed=42, repeats=1):
    id_to_idx = {pid: i for i, pid in enumerate(providers.provider_id)}
    provider_ids = providers.provider_id.tolist()
    specialty_by_id = providers.set_index("provider_id")["specialty"].astype(str).to_dict()
    cases = []
    rng = np.random.default_rng(seed)

    for user_id, group in interactions.groupby("user_id"):
        saved = sorted(set(group.provider_id))
        if len(saved) < 2:
            continue
        for repeat in range(repeats):
            targets = saved if repeats == 1 else [saved[int(rng.integers(0, len(saved)))]]
            for target in targets:
                train = [pid for pid in saved if pid != target]
                target_specialty = specialty_by_id[target]
                candidates = [
                    pid for pid in provider_ids if specialty_by_id[pid] == target_specialty and pid not in train
                ]
                if target not in candidates:
                    continue

                # Content profile from the user's remaining saved-provider vectors.
                train_idx = [id_to_idx[pid] for pid in train]
                content_scores = {}
                for pid in candidates:
                    j = id_to_idx[pid]
                    content_scores[pid] = float(np.mean([similarity[i, j] for i in train_idx])) if train_idx else 0.0
                content_rank = rank_desc(content_scores, candidates)

                # Item-item CF: mean similarity to the providers the user saved.
                cf_scores = {}
                for pid in candidates:
                    j = id_to_idx[pid]
                    cf_scores[pid] = float(np.mean([similarity[i, j] for i in train_idx])) if train_idx else 0.0
                # This dataset has provider features but not a user-item learned similarity.
                # Use the existing saved-item similarity structure from co-save patterns below.
                cases.append(
                    {
                        "case_id": f"{user_id}::{target}::{repeat}",
                        "user_id": user_id,
                        "target_provider_id": target,
                        "target_specialty": target_specialty,
                        "train_saved_ids": train,
                        "candidate_ids": candidates,
                        "content_scores": content_scores,
                        "content_rank": content_rank,
                        "train_count": len(train),
                        "repeat": repeat,
                    }
                )
    return cases


def build_cf_similarity(providers, interactions):
    ids = providers.provider_id.tolist()
    users = sorted(interactions.user_id.unique())
    matrix = (
        pd.crosstab(interactions.user_id, interactions.provider_id)
        .reindex(index=users, columns=ids, fill_value=0)
        .clip(upper=1)
    )
    item_sim = cosine_similarity(matrix.T)
    return {pid: i for i, pid in enumerate(ids)}, item_sim


def add_rankings(cases, providers, interactions, seed=42):
    cf_index, cf_sim = build_cf_similarity(providers, interactions)
    popularity = interactions.provider_id.value_counts().to_dict()
    rows, recs = [], []

    for case in cases:
        candidates = case["candidate_ids"]
        train = case["train_saved_ids"]
        target = case["target_provider_id"]
        content_scores = case["content_scores"]
        content_rank = case["content_rank"]

        cf_scores = {}
        for pid in candidates:
            j = cf_index[pid]
            cf_scores[pid] = float(np.mean([cf_sim[cf_index[s], j] for s in train])) if train else 0.0
        cf_positive = {pid: score for pid, score in cf_scores.items() if score > 0}
        cf_rank = rank_desc(cf_positive, list(cf_positive))

        # Four explicit strategies: CF-only, CF-first fallback, content-first fallback,
        # and reciprocal-rank fusion. Candidate pool is the same across strategies.
        cf_only = cf_rank
        cf_first = cf_rank + [pid for pid in content_rank if pid not in cf_rank]
        content_first = content_rank
        rrf, _ = reciprocal_rank_fusion([cf_rank, content_rank], [0.5, 0.5], candidates)

        # Global popularity is used only as a non-personalized zero-history baseline.
        pop_rank = sorted(candidates, key=lambda pid: (-popularity.get(pid, 0), pid))
        strategies = {
            "collaborative_only": cf_only,
            "cf_first_content_fallback": cf_first,
            "content_first": content_first,
            "rrf_50_50": rrf,
            "popularity_no_personal_history": pop_rank,
        }

        # Weighted RRF sensitivity.
        for cf_weight in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            content_weight = 1.0 - cf_weight
            weighted, _ = reciprocal_rank_fusion([cf_rank, content_rank], [cf_weight, content_weight], candidates)
            strategies[f"rrf_cf_{int(cf_weight * 100)}_content_{int(content_weight * 100)}"] = weighted

        for strategy, ranking in strategies.items():
            m = metrics(ranking, target, len(candidates))
            rows.append(
                {
                    "case_id": case["case_id"],
                    "user_id": case["user_id"],
                    "target_provider_id": target,
                    "target_specialty": case["target_specialty"],
                    "train_saved_count": case["train_count"],
                    "strategy": strategy,
                    "cf_positive_target": float(cf_scores.get(target, 0.0) > 0),
                    "content_target_score": float(content_scores.get(target, 0.0)),
                    "cf_target_score": float(cf_scores.get(target, 0.0)),
                    **m,
                }
            )
            for pos, pid in enumerate(ranking, start=1):
                recs.append(
                    {
                        "case_id": case["case_id"],
                        "user_id": case["user_id"],
                        "strategy": strategy,
                        "rank": pos,
                        "provider_id": pid,
                        "is_target": int(pid == target),
                        "is_cf_positive": int(cf_scores.get(pid, 0.0) > 0),
                        "content_score": content_scores.get(pid, 0.0),
                        "cf_score": cf_scores.get(pid, 0.0),
                    }
                )
    return pd.DataFrame(rows), pd.DataFrame(recs)


def user_bootstrap(case_metrics: pd.DataFrame, comparisons: list[tuple[str, str]], n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    output = []
    metric_cols = ["ndcg", "map", "mrr", "hit_at_3"]
    for a, b in comparisons:
        wide = case_metrics[case_metrics.strategy.isin([a, b])].pivot_table(
            index=["user_id", "case_id"], columns="strategy", values=metric_cols
        )
        for metric in metric_cols:
            if (metric, a) not in wide.columns or (metric, b) not in wide.columns:
                continue
            paired = wide[[(metric, a), (metric, b)]].dropna()
            paired.columns = ["a", "b"]
            by_user = paired.assign(delta=paired.a - paired.b).groupby(level="user_id").delta.mean()
            vals = by_user.to_numpy()
            if len(vals) == 0:
                continue
            samples = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
            output.append(
                {
                    "strategy_a": a,
                    "strategy_b": b,
                    "metric": metric,
                    "delta_a_minus_b": float(vals.mean()),
                    "ci_2_5": float(np.quantile(samples, 0.025)),
                    "ci_97_5": float(np.quantile(samples, 0.975)),
                    "probability_delta_positive": float(np.mean(samples > 0)),
                    "users": len(vals),
                    "bootstrap_iterations": n_boot,
                }
            )
    return pd.DataFrame(output)


def cold_start_experiment(providers, interactions, similarity, cf_index, cf_sim):
    rows = []
    id_to_idx = {pid: i for i, pid in enumerate(providers.provider_id)}
    specialty = providers.set_index("provider_id").specialty.astype(str).to_dict()
    popularity = interactions.provider_id.value_counts().to_dict()
    rng = np.random.default_rng(2026)

    for user_id, group in interactions.groupby("user_id"):
        saved = sorted(set(group.provider_id))
        if not saved:
            continue
        # Test one target at a time; vary how many of the other saves form the profile.
        for target in saved:
            remaining = [pid for pid in saved if pid != target]
            if not remaining:
                continue
            candidates = [pid for pid in providers.provider_id if specialty[pid] == specialty[target]]
            # Explicit profile sizes. Zero-save is a global popularity baseline, not personalized.
            for profile_size in [0, 1, 2, 3]:
                if profile_size == 0:
                    train = []
                else:
                    if len(remaining) < profile_size:
                        continue
                    train = list(rng.choice(remaining, size=profile_size, replace=False))
                content_scores = {
                    pid: float(np.mean([similarity[id_to_idx[s], id_to_idx[pid]] for s in train])) if train else 0.0
                    for pid in candidates
                }
                cf_scores = {
                    pid: float(np.mean([cf_sim[cf_index[s], cf_index[pid]] for s in train])) if train else 0.0
                    for pid in candidates
                }
                content_rank = rank_desc(content_scores, candidates)
                cf_rank = rank_desc(
                    {p: s for p, s in cf_scores.items() if s > 0}, [p for p, s in cf_scores.items() if s > 0]
                )
                pop_rank = sorted(candidates, key=lambda p: (-popularity.get(p, 0), p))
                if profile_size == 0:
                    strategies = {"zero_history_popularity_baseline": pop_rank}
                else:
                    strategies = {
                        "content_profile": content_rank,
                        "collaborative_only": cf_rank,
                        "cf_first_fallback": cf_rank + [p for p in content_rank if p not in cf_rank],
                    }
                for strategy, ranking in strategies.items():
                    rows.append(
                        {
                            "user_id": user_id,
                            "target_provider_id": target,
                            "profile_save_count": profile_size,
                            "strategy": strategy,
                            **metrics(ranking, target, len(candidates)),
                        }
                    )
    return pd.DataFrame(rows)


def catalog_growth_stress(providers, interactions, similarity):
    """
    Controlled catalog-size stress test without inventing new provider records.
    For each target case, subsample the existing same-specialty candidate pool
    to sizes 2..5 while always retaining the target. This tests catalog thinning,
    not real-world growth. The full catalog has only five providers per specialty.
    """
    rows = []
    rng = np.random.default_rng(2027)
    specialty = providers.set_index("provider_id").specialty.astype(str).to_dict()
    id_to_idx = {pid: i for i, pid in enumerate(providers.provider_id)}
    for user_id, group in interactions.groupby("user_id"):
        saved = sorted(set(group.provider_id))
        if len(saved) < 2:
            continue
        for target in saved:
            train = [p for p in saved if p != target]
            pool = [p for p in providers.provider_id if specialty[p] == specialty[target] and p not in train]
            if target not in pool:
                continue
            scores = {p: float(np.mean([similarity[id_to_idx[s], id_to_idx[p]] for s in train])) for p in pool}
            for size in range(2, len(pool) + 1):
                if size > len(pool):
                    continue
                others = [p for p in pool if p != target]
                chosen = [target] + list(rng.choice(others, size=size - 1, replace=False))
                ranking = rank_desc(scores, chosen)
                rows.append(
                    {
                        "user_id": user_id,
                        "target_provider_id": target,
                        "candidate_pool_size": size,
                        "strategy": "content_profile",
                        **metrics(ranking, target, len(chosen)),
                    }
                )
    return pd.DataFrame(rows)


def diversity_report(recs: pd.DataFrame):
    rows = []
    for strategy, group in recs.groupby("strategy"):
        counts = group.provider_id.value_counts()
        shares = counts / counts.sum()
        gini = (
            float(
                np.abs(np.subtract.outer(counts.to_numpy(), counts.to_numpy())).sum() / (2 * len(counts) * counts.sum())
            )
            if len(counts) and counts.sum()
            else 0.0
        )
        hhi = float((shares**2).sum())
        rows.append(
            {
                "strategy": strategy,
                "unique_providers": int(counts.size),
                "catalog_coverage": float(counts.size / recs.provider_id.nunique())
                if recs.provider_id.nunique()
                else 0.0,
                "total_exposures": int(counts.sum()),
                "gini": gini,
                "hhi": hhi,
                "top_5_exposure_share": float(shares.head(5).sum()),
                "mean_list_size": float(group.groupby("case_id").size().mean()),
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Run all recommender experiments in one pipeline.")
    parser.add_argument("--providers", type=Path, default=DEFAULT_PROVIDERS)
    parser.add_argument("--interactions", type=Path, default=DEFAULT_INTERACTIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument(
        "--repeats", type=int, default=10, help="Randomized repeated leave-one-save-out splits per eligible user."
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    providers, interactions = load_data(args.providers, args.interactions)
    _, content_sim = build_content_features(providers)
    cf_index, cf_sim = build_cf_similarity(providers, interactions)

    cases = make_case_rows(providers, interactions, content_sim, seed=42, repeats=args.repeats)
    case_metrics, recommendations = add_rankings(cases, providers, interactions)
    case_metrics.to_csv(args.output / "strategy_case_metrics.csv", index=False)
    recommendations.to_csv(args.output / "strategy_recommendations.csv", index=False)

    comparisons = [
        ("content_first", "collaborative_only"),
        ("cf_first_content_fallback", "collaborative_only"),
        ("rrf_50_50", "collaborative_only"),
        ("content_first", "cf_first_content_fallback"),
        ("content_first", "rrf_50_50"),
    ]
    bootstrap = user_bootstrap(case_metrics, comparisons, n_boot=args.bootstrap)
    bootstrap.to_csv(args.output / "paired_user_bootstrap.csv", index=False)

    cold = cold_start_experiment(providers, interactions, content_sim, cf_index, cf_sim)
    cold.to_csv(args.output / "cold_start_profile_size_cases.csv", index=False)
    cold_summary = (
        cold.groupby(["profile_save_count", "strategy"])
        .agg(
            cases=("target_rank", "size"),
            mean_ndcg=("ndcg", "mean"),
            mean_map=("map", "mean"),
            mean_mrr=("mrr", "mean"),
            hit_at_3=("hit_at_3", "mean"),
            mean_target_rank=("target_rank", "mean"),
        )
        .reset_index()
    )
    cold_summary.to_csv(args.output / "cold_start_profile_size_summary.csv", index=False)

    growth = catalog_growth_stress(providers, interactions, content_sim)
    growth.to_csv(args.output / "catalog_size_stress_cases.csv", index=False)
    growth_summary = (
        growth.groupby("candidate_pool_size")
        .agg(
            cases=("target_rank", "size"),
            mean_ndcg=("ndcg", "mean"),
            mean_map=("map", "mean"),
            mean_mrr=("mrr", "mean"),
            hit_at_3=("hit_at_3", "mean"),
            mean_target_rank=("target_rank", "mean"),
        )
        .reset_index()
    )
    growth_summary.to_csv(args.output / "catalog_size_stress_summary.csv", index=False)

    diversity = diversity_report(recommendations)
    diversity.to_csv(args.output / "exposure_diversity_summary.csv", index=False)

    specialty = (
        case_metrics.groupby(["strategy", "target_specialty"])
        .agg(
            cases=("case_id", "nunique"),
            mean_ndcg=("ndcg", "mean"),
            mean_map=("map", "mean"),
            mean_mrr=("mrr", "mean"),
            hit_at_3=("hit_at_3", "mean"),
            mean_target_rank=("target_rank", "mean"),
        )
        .reset_index()
    )
    specialty.to_csv(args.output / "by_specialty_summary.csv", index=False)

    summary = (
        case_metrics.groupby("strategy")
        .agg(
            cases=("case_id", "nunique"),
            users=("user_id", "nunique"),
            mean_ndcg=("ndcg", "mean"),
            mean_map=("map", "mean"),
            mean_mrr=("mrr", "mean"),
            hit_at_3=("hit_at_3", "mean"),
            mean_target_rank=("target_rank", "mean"),
            mean_candidate_count=("candidate_count", "mean"),
            positive_cf_target_coverage=("cf_positive_target", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(args.output / "overall_strategy_summary.csv", index=False)

    metadata = {
        "provider_count": int(len(providers)),
        "save_interaction_count": int(len(interactions)),
        "user_count": int(interactions.user_id.nunique()),
        "specialties": sorted(providers.specialty.dropna().astype(str).unique().tolist()),
        "eligible_leave_one_save_out_users": int((interactions.groupby("user_id").provider_id.nunique() >= 2).sum()),
        "case_count": int(case_metrics.case_id.nunique()),
        "repeated_holdout_splits_per_user": int(args.repeats),
        "note": (
            "Synthetic offline experiment; target specialty is treated as a known explicit query "
            "constraint. No timestamp-based split is possible."
        ),
        "catalog_stress_note": (
            "Catalog-size stress test subsamples existing same-specialty providers; it is not "
            "a real catalog-growth simulation."
        ),
        "cold_start_note": (
            "Zero-history results use global popularity only; they are not personalized. "
            "One-/multi-save profiles use sampled prior saves."
        ),
    }
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nAll experiments completed.")
    print(f"Output folder: {args.output}")
    print("\nOverall strategy summary:")
    print(summary.to_string(index=False))
    print("\nPaired user-level bootstrap:")
    print(bootstrap.to_string(index=False))
    print("\nCold-start summary:")
    print(cold_summary.to_string(index=False))
    print("\nCatalog-size stress summary:")
    print(growth_summary.to_string(index=False))
    print("\nRun metadata:")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
