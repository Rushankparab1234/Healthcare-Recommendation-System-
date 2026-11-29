"""
HealthWise AI - Supplemental recommender experiments.

Run from project root:
  .\.venv\Scripts\python.exe scripts\run_healthwise_supplemental_experiments.py

Reuses the existing comprehensive experiment module and its synthetic data
generator. It does not rerun the previous full 180-provider experiment.

Experiments:
1. Minimum common-user thresholds for item-item collaborative filtering.
2. Rank-discounted provider exposure from existing Top-5 recommendations.
3. Catalog-size stress test across multiple provider counts.

Synthetic data only. No clinical validation or real patient/provider data.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = ROOT / "scripts" / "run_comprehensive_healthwise_recommender_experiments.py"
BASE_OUTPUT = ROOT / "outputs" / "comprehensive_recommender_experiments"
DEFAULT_OUTPUT = ROOT / "outputs" / "supplemental_recommender_experiments"


def load_base_module():
    if not BASE_SCRIPT.exists():
        raise FileNotFoundError(
            f"Could not find the existing experiment script: {BASE_SCRIPT}"
        )
    spec = importlib.util.spec_from_file_location("healthwise_base_experiments", BASE_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def rank_discounted_exposure(recommendations: pd.DataFrame, providers: pd.DataFrame):
    """Compute rank-discounted exposure and standard concentration metrics."""
    required = {"evaluation_mode", "strategy", "rank", "provider_id", "seed"}
    missing = required - set(recommendations.columns)
    if missing:
        raise ValueError(f"Recommendation file is missing columns: {sorted(missing)}")

    rows = []
    provider_catalog = providers[["seed", "provider_id"]].drop_duplicates()
    rec = recommendations.copy()
    rec["provider_entity_id"] = (
        rec["seed"].astype(str) + ":" + rec["provider_id"].astype(str)
    )
    rec["discount"] = 1.0 / np.log2(rec["rank"].astype(float) + 1.0)

    for (mode, strategy), group in rec.groupby(["evaluation_mode", "strategy"]):
        for cutoff in (3, 5):
            selected = group[group["rank"] <= cutoff]
            catalog = provider_catalog.assign(
                provider_entity_id=lambda x: (
                    x["seed"].astype(str) + ":" + x["provider_id"].astype(str)
                )
            )["provider_entity_id"].tolist()

            exposure = (
                selected.groupby("provider_entity_id")["discount"]
                .sum()
                .reindex(catalog, fill_value=0.0)
            )
            total = float(exposure.sum())
            shares = exposure / total if total else exposure.astype(float)
            values = exposure.to_numpy(dtype=float)
            n = len(values)

            gini = (
                float(
                    np.abs(np.subtract.outer(values, values)).sum()
                    / (2 * n * values.sum())
                )
                if n and values.sum()
                else 0.0
            )
            rows.append({
                "evaluation_mode": mode,
                "strategy": strategy,
                "cutoff": cutoff,
                "catalog_provider_entities_including_zero_exposure": n,
                "providers_with_exposure": int((values > 0).sum()),
                "zero_exposure_providers": int((values == 0).sum()),
                "catalog_coverage": float((values > 0).sum() / n) if n else 0.0,
                "total_discounted_exposure": total,
                "rank_discounted_gini": gini,
                "rank_discounted_hhi": float((shares ** 2).sum()) if total else 0.0,
                "top_5_discounted_exposure_share": (
                    float(shares.sort_values(ascending=False).head(5).sum())
                    if total else 0.0
                ),
                "discount_definition": "1 / log2(rank + 1)",
            })
    return pd.DataFrame(rows)


def build_threshold_similarity(training, provider_ids, base, min_common_users):
    """Build cosine similarity, then zero item pairs below a co-save threshold."""
    if training.empty:
        return np.zeros((len(provider_ids), len(provider_ids))), np.zeros(
            (len(provider_ids), len(provider_ids))
        )

    user_item = pd.crosstab(
        training["user_id"], training["provider_id"]
    ).reindex(columns=provider_ids, fill_value=0).clip(upper=1)

    item_users = user_item.to_numpy(dtype=float).T
    intersections = item_users @ item_users.T
    item_counts = item_users.sum(axis=1)
    denominator = np.sqrt(np.outer(item_counts, item_counts))
    cosine = np.divide(
        intersections,
        denominator,
        out=np.zeros_like(intersections),
        where=denominator > 0,
    )
    filtered = cosine.copy()
    filtered[intersections < min_common_users] = 0.0
    np.fill_diagonal(filtered, 0.0)
    np.fill_diagonal(cosine, 0.0)
    return filtered, intersections


def evaluate_thresholds(base, seed, n_users, n_providers, repeats, thresholds):
    providers, users, interactions, truth = base.generate_synthetic_data(
        seed, n_users, n_providers
    )
    provider_ids = providers["provider_id"].tolist()
    provider_rows = providers.set_index("provider_id")
    matrix, _ = base.make_content_matrix(providers)
    id_to_idx = {pid: i for i, pid in enumerate(provider_ids)}
    rng = np.random.default_rng(seed + 1000)
    rows = []

    for user_id, group in interactions.groupby("user_id"):
        saved = sorted(set(group["provider_id"]))
        if len(saved) < 2:
            continue
        targets = rng.choice(saved, size=min(repeats, len(saved)), replace=False)

        for target_id in targets:
            target_id = str(target_id)
            profile = [pid for pid in saved if pid != target_id]
            train = interactions.loc[
                ~(
                    interactions["user_id"].eq(user_id)
                    & interactions["provider_id"].eq(target_id)
                )
            ].copy()
            target = provider_rows.loc[target_id]

            modes = {
                "known_specialty": [
                    pid for pid in provider_ids
                    if provider_rows.loc[pid, "specialty"] == target["specialty"]
                    and pid not in profile
                ],
                "all_catalog": [pid for pid in provider_ids if pid not in profile],
            }
            content_scores = base.content_profile_scores(
                matrix, id_to_idx, profile, provider_ids
            )
            for mode, candidates in modes.items():
                if target_id not in candidates:
                    continue
                content_rank = base.rank_scores(
                    {pid: content_scores.get(pid, 0.0) for pid in candidates},
                    candidates,
                )

                for threshold in thresholds:
                    similarity, intersections = build_threshold_similarity(
                        train, provider_ids, base, threshold
                    )
                    index = {pid: i for i, pid in enumerate(provider_ids)}
                    profile_indices = [index[pid] for pid in profile]
                    cf_scores = {
                        pid: float(np.mean(similarity[profile_indices, index[pid]]))
                        if profile_indices else 0.0
                        for pid in candidates
                    }
                    cf_rank = base.positive_rank(cf_scores)
                    hybrid_rank = base.rrf_rank(
                        cf_rank, content_rank, candidates,
                        cf_weight=0.6, content_weight=0.4,
                    )

                    for strategy, ranking in (
                        ("cf_only", cf_rank),
                        ("rrf_cf60_content40", hybrid_rank),
                    ):
                        metric = base.ranking_metrics(
                            ranking, target_id, len(candidates)
                        )
                        rows.append({
                            "seed": seed,
                            "user_id": user_id,
                            "target_provider_id": target_id,
                            "evaluation_mode": mode,
                            "min_common_users": threshold,
                            "strategy": strategy,
                            "profile_save_count": len(profile),
                            "candidate_count": len(candidates),
                            "target_pair_max_common_users": int(
                                intersections[index[target_id], profile_indices].max()
                            ) if profile_indices else 0,
                            **metric,
                        })
    return pd.DataFrame(rows)


def summarize_thresholds(cases: pd.DataFrame):
    if cases.empty:
        return pd.DataFrame()
    return cases.groupby(
        ["evaluation_mode", "min_common_users", "strategy"]
    ).agg(
        cases=("target_provider_id", "size"),
        users=("user_id", "nunique"),
        mean_ndcg=("ndcg", "mean"),
        mean_map=("map", "mean"),
        mean_mrr=("mrr", "mean"),
        hit_at_1=("hit_at_1", "mean"),
        hit_at_3=("hit_at_3", "mean"),
        mean_target_rank=("target_rank", "mean"),
        mean_candidate_count=("candidate_count", "mean"),
    ).reset_index()


def catalog_stress_test(base, seeds, catalog_sizes, n_users, repeats):
    rows = []
    for n_providers in catalog_sizes:
        for seed in seeds:
            print(
                f"[catalog stress] seed={seed}, providers={n_providers}: generating data",
                flush=True,
            )
            providers, users, interactions, truth = base.generate_synthetic_data(
                seed, n_users, n_providers
            )
            provider_ids = providers["provider_id"].tolist()
            provider_rows = providers.set_index("provider_id")
            matrix, _ = base.make_content_matrix(providers)
            id_to_idx = {pid: i for i, pid in enumerate(provider_ids)}
            rng = np.random.default_rng(seed + 1000)
            completed = 0

            for user_id, group in interactions.groupby("user_id"):
                saved = sorted(set(group["provider_id"]))
                if len(saved) < 2:
                    continue
                targets = rng.choice(
                    saved, size=min(repeats, len(saved)), replace=False
                )

                for target_id in targets:
                    target_id = str(target_id)
                    profile = [pid for pid in saved if pid != target_id]
                    train = interactions.loc[
                        ~(
                            interactions["user_id"].eq(user_id)
                            & interactions["provider_id"].eq(target_id)
                        )
                    ].copy()
                    target = provider_rows.loc[target_id]
                    cf_matrices = base.build_cf_similarity_matrices(
                        train, provider_ids
                    )
                    cf_index = {pid: i for i, pid in enumerate(provider_ids)}

                    modes = {
                        "known_specialty": [
                            pid for pid in provider_ids
                            if provider_rows.loc[pid, "specialty"] == target["specialty"]
                            and pid not in profile
                        ],
                        "all_catalog": [
                            pid for pid in provider_ids if pid not in profile
                        ],
                    }

                    content_all = base.content_profile_scores(
                        matrix, id_to_idx, profile, provider_ids
                    )
                    cf_all = base.scores_from_similarity(
                        cf_matrices["cosine"], cf_index, profile, provider_ids
                    )

                    for mode, candidates in modes.items():
                        if target_id not in candidates:
                            continue
                        content_rank = base.rank_scores(
                            {pid: content_all.get(pid, 0.0) for pid in candidates},
                            candidates,
                        )
                        cf_rank = base.positive_rank(
                            {pid: cf_all.get(pid, 0.0) for pid in candidates}
                        )
                        hybrid_rank = base.rrf_rank(
                            cf_rank, content_rank, candidates,
                            cf_weight=0.6, content_weight=0.4,
                        )
                        popularity = train["provider_id"].value_counts().to_dict()
                        popularity_rank = base.rank_scores(
                            {pid: float(popularity.get(pid, 0)) for pid in candidates},
                            candidates,
                        )

                        for strategy, ranking in (
                            ("content_only", content_rank),
                            ("cf_cosine", cf_rank),
                            ("rrf_cosine_cf60_content40", hybrid_rank),
                            ("popularity", popularity_rank),
                        ):
                            metric = base.ranking_metrics(
                                ranking, target_id, len(candidates)
                            )
                            rows.append({
                                "seed": seed,
                                "users": n_users,
                                "providers": n_providers,
                                "interactions": len(interactions),
                                "user_id": user_id,
                                "target_provider_id": target_id,
                                "evaluation_mode": mode,
                                "strategy": strategy,
                                **metric,
                            })
                    completed += 1
                    if completed % 100 == 0:
                        print(
                            f"[catalog stress] seed={seed}, providers={n_providers}: "
                            f"{completed} held-out targets complete",
                            flush=True,
                        )
            print(
                f"[catalog stress] seed={seed}, providers={n_providers}: "
                f"{completed} held-out targets complete",
                flush=True,
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-output", type=Path, default=BASE_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--users", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[21, 42, 73])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--thresholds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument(
        "--catalog-sizes", type=int, nargs="+", default=[60, 120, 180, 240]
    )
    parser.add_argument("--skip-thresholds", action="store_true")
    parser.add_argument("--skip-catalog-stress", action="store_true")
    parser.add_argument("--skip-exposure", action="store_true")
    args = parser.parse_args()

    if args.users < 30 or args.repeats < 1:
        raise ValueError("Use at least 30 users and at least one repeat.")
    if any(x < 1 for x in args.thresholds):
        raise ValueError("All co-interaction thresholds must be >= 1.")
    if any(x < 30 for x in args.catalog_sizes):
        raise ValueError("Catalog sizes must be >= 30.")
    if any(x < 30 * 1 for x in args.catalog_sizes):
        raise ValueError("Catalog size is too small for the six-specialty generator.")

    args.output.mkdir(parents=True, exist_ok=True)
    base = load_base_module()

    if not args.skip_exposure:
        rec_path = args.base_output / "strategy_recommendations_with_explanations.csv"
        providers_path = args.base_output / "synthetic_providers.csv"
        if not rec_path.exists() or not providers_path.exists():
            raise FileNotFoundError(
                "Existing comprehensive outputs not found. Expected:\n"
                f"  {rec_path}\n  {providers_path}"
            )
        recommendations = pd.read_csv(rec_path)
        providers = pd.read_csv(providers_path)
        exposure = rank_discounted_exposure(recommendations, providers)
        exposure.to_csv(args.output / "rank_discounted_exposure.csv", index=False)
        print("\nRank-discounted exposure report saved.", flush=True)

    if not args.skip_thresholds:
        threshold_frames = []
        for seed in args.seeds:
            print(f"[thresholds] Starting seed {seed}", flush=True)
            threshold_frames.append(
                evaluate_thresholds(
                    base, seed, args.users, 180, args.repeats, args.thresholds
                )
            )
        threshold_cases = pd.concat(threshold_frames, ignore_index=True)
        threshold_summary = summarize_thresholds(threshold_cases)
        threshold_cases.to_csv(
            args.output / "minimum_cointeraction_threshold_cases.csv", index=False
        )
        threshold_summary.to_csv(
            args.output / "minimum_cointeraction_threshold_summary.csv", index=False
        )
        print("\nMinimum co-interaction threshold summary:", flush=True)
        print(threshold_summary.to_string(index=False), flush=True)

    if not args.skip_catalog_stress:
        stress_cases = catalog_stress_test(
            base, args.seeds, args.catalog_sizes, args.users, args.repeats
        )
        stress_summary = stress_cases.groupby(
            ["providers", "evaluation_mode", "strategy"]
        ).agg(
            cases=("target_provider_id", "size"),
            users=("user_id", "nunique"),
            mean_ndcg=("ndcg", "mean"),
            std_ndcg=("ndcg", "std"),
            mean_map=("map", "mean"),
            mean_mrr=("mrr", "mean"),
            hit_at_1=("hit_at_1", "mean"),
            hit_at_3=("hit_at_3", "mean"),
            mean_target_rank=("target_rank", "mean"),
            mean_candidate_count=("candidate_count", "mean"),
        ).reset_index()
        stress_cases.to_csv(
            args.output / "catalog_size_stress_cases.csv", index=False
        )
        stress_summary.to_csv(
            args.output / "catalog_size_stress_summary.csv", index=False
        )
        print("\nCatalog-size stress summary:", flush=True)
        print(stress_summary.to_string(index=False), flush=True)

    metadata = {
        "synthetic_only": True,
        "base_output": str(args.base_output),
        "output": str(args.output),
        "seeds": args.seeds,
        "users": args.users,
        "repeats_per_user": args.repeats,
        "cointeraction_thresholds": args.thresholds,
        "catalog_sizes": args.catalog_sizes,
        "rank_discount": "1 / log2(rank + 1)",
        "experiments_skipped": {
            "exposure": args.skip_exposure,
            "thresholds": args.skip_thresholds,
            "catalog_stress": args.skip_catalog_stress,
        },
        "limitations": [
            "All data and preferences are synthetic.",
            "Results are offline ranking diagnostics, not clinical effectiveness evidence.",
            "No real provider quality, credentials, availability, or patient outcomes are represented.",
            "Catalog-size comparisons use generated catalogs and should be interpreted as controlled stress tests.",
            "Thresholds count distinct co-saving users between provider pairs.",
        ],
    }
    (args.output / "supplemental_run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("\nSupplemental experiments completed.", flush=True)
    print(f"Reports saved to: {args.output}", flush=True)


if __name__ == "__main__":
    main()
