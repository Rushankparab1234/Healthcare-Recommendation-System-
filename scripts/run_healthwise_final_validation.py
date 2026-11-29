"""
HealthWise AI — final synthetic recommender validation.

Run from the project root:
  .\.venv\Scripts\python.exe scripts\run_healthwise_final_validation.py

This is a separate experiment. It does not overwrite earlier scripts or reports.
All data are synthetic; results are offline ranking diagnostics, not clinical evidence.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE_SCRIPT = ROOT / "scripts" / "run_comprehensive_healthwise_recommender_experiments.py"
DEFAULT_OUTPUT = ROOT / "outputs" / "final_recommender_validation"
STRATEGIES = ("content_only", "cf_cosine", "rrf_cf60_content40", "popularity")
MODES = ("all_catalog", "known_specialty")


def load_base():
    spec = importlib.util.spec_from_file_location("healthwise_base_validation", BASE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BASE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def generate_controlled(base, seed, n_users, n_providers, profile_policy):
    """Use independent RNG streams and explicit profile sizes."""
    user_rng = np.random.default_rng(seed + 202)
    interaction_rng = np.random.default_rng(seed + 303)

    providers, _, _, _ = base.generate_synthetic_data(seed + 404, 0 + 30, n_providers)
    # Replace users/interactions generated above with independent user preferences.
    # Provider generation is reproducible for each catalog size, while user traits
    # are independent of catalog construction.
    provider_langs = {row.provider_id: set(row.languages.split(",")) for row in providers.itertuples()}

    users, interactions, truth = [], [], []
    specialties = base.SPECIALTIES
    for i in range(n_users):
        uid = f"U{seed}_{i + 1:04d}"
        primary = str(user_rng.choice(specialties))
        secondary = str(user_rng.choice([s for s in specialties if s != primary]))
        city = str(user_rng.choice(base.CITIES))
        consult = str(user_rng.choice(base.CONSULT_TYPES))
        language = str(user_rng.choice(base.LANGUAGES))
        max_fee = int(user_rng.choice([500, 800, 1000, 1500, 2200]))
        availability = str(user_rng.choice(base.AVAILABILITY))
        exp = int(user_rng.integers(3, 16))

        user = {
            "user_id": uid,
            "primary_specialty_preference": primary,
            "secondary_specialty_preference": secondary,
            "preferred_city": city,
            "preferred_consultation_type": consult,
            "preferred_language": language,
            "max_fee_preference_inr": max_fee,
            "preferred_availability": availability,
            "preferred_experience_years": exp,
            "is_synthetic": True,
        }
        users.append(user)
        truth.append({k: v for k, v in user.items() if k != "is_synthetic"})

        utility = []
        for p in providers.itertuples():
            score = 2.4 if p.specialty == primary else (1.1 if p.specialty == secondary else 0.0)
            score += 1.0 if p.location == city else 0.0
            score += 0.55 if p.consultation_type in (consult, "Both") else 0.0
            score += 0.65 if language in provider_langs[p.provider_id] else 0.0
            score += 0.55 if p.consultation_fee_inr <= max_fee else -min(1.0, (p.consultation_fee_inr - max_fee) / 2500)
            score += 0.35 if p.availability_pattern == availability else 0.0
            score -= abs(p.experience_years - exp) / 60.0
            score += float(user_rng.normal(0, 0.12))
            utility.append(score)
        probs = np.exp((np.asarray(utility) - max(utility)) / 0.85)
        probs /= probs.sum()

        if profile_policy == "fixed":
            n_saves = 8
        elif profile_policy == "density":
            n_saves = max(8, int(round(n_providers * 0.08)))
        else:
            raise ValueError(profile_policy)
        n_saves = min(n_saves, n_providers - 1)
        selected = interaction_rng.choice(n_providers, size=n_saves, replace=False, p=probs)
        for idx in selected:
            interactions.append(
                {
                    "user_id": uid,
                    "provider_id": providers.iloc[int(idx)].provider_id,
                    "interaction": "save",
                    "label": 1,
                    "is_synthetic": True,
                }
            )

    return providers, pd.DataFrame(users), pd.DataFrame(interactions), pd.DataFrame(truth)


def make_similarity_components(training, provider_ids):
    """Build item-item cosine similarity and co-interaction counts efficiently.

    Avoids pandas.crosstab, which was being recomputed thousands of times.
    """
    n_providers = len(provider_ids)
    if training.empty:
        zero = np.zeros((n_providers, n_providers), dtype=np.float32)
        return zero, zero.astype(np.int32)

    provider_index = {pid: i for i, pid in enumerate(provider_ids)}
    user_codes, _ = pd.factorize(training["user_id"], sort=False)
    provider_codes = training["provider_id"].map(provider_index).to_numpy(dtype=np.int32)

    user_item = np.zeros((int(user_codes.max()) + 1, n_providers), dtype=np.float32)
    user_item[user_codes, provider_codes] = 1.0

    item_users = user_item.T
    common = item_users @ item_users.T
    counts = item_users.sum(axis=1)
    denom = np.sqrt(np.outer(counts, counts))
    cosine = np.divide(common, denom, out=np.zeros_like(common), where=denom > 0).astype(np.float32, copy=False)
    np.fill_diagonal(cosine, 0.0)
    return cosine, common


def make_similarity(base, training, provider_ids, threshold=1, components=None):
    cosine, common = components if components is not None else make_similarity_components(training, provider_ids)
    similarity = cosine.copy()
    similarity[common < threshold] = 0.0
    np.fill_diagonal(similarity, 0.0)
    return similarity


def make_rankings(
    base,
    providers,
    training,
    profile,
    candidates,
    matrix,
    idx,
    threshold=1,
    similarity_components=None,
):
    ids = providers.provider_id.tolist()
    content_scores = base.content_profile_scores(matrix, idx, profile, candidates)
    content = base.rank_scores(content_scores, candidates)
    sim = make_similarity(base, training, ids, threshold, components=similarity_components)
    cf_scores = base.scores_from_similarity(sim, idx, profile, candidates)
    cf = base.positive_rank(cf_scores)
    popularity_counts = training.provider_id.value_counts().to_dict()
    pop = base.rank_scores({p: float(popularity_counts.get(p, 0)) for p in candidates}, candidates)
    hybrid = base.rrf_rank(cf, content, candidates, cf_weight=0.6, content_weight=0.4)
    return {
        "content_only": content,
        "cf_cosine": cf,
        "rrf_cf60_content40": hybrid,
        "popularity": pop,
    }


def metrics_for(base, ranking, target, candidate_count):
    return base.ranking_metrics(ranking, target, candidate_count)


def evaluate_catalog(base, seed, n_users, n_providers, repeats, profile_policy, thresholds):
    providers, users, interactions, truth = generate_controlled(base, seed, n_users, n_providers, profile_policy)
    ids = providers.provider_id.tolist()
    rows = []
    rng = np.random.default_rng(seed + 909)
    matrix, _ = base.make_content_matrix(providers)
    idx = {pid: i for i, pid in enumerate(ids)}
    p_rows = providers.set_index("provider_id")

    for uid, group in interactions.groupby("user_id"):
        saved = sorted(group.provider_id.unique())
        targets = rng.choice(saved, size=min(repeats, len(saved)), replace=False)
        for target in targets:
            target = str(target)
            profile = [p for p in saved if p != target]
            train = interactions.loc[~(interactions.user_id.eq(uid) & interactions.provider_id.eq(target))].copy()
            target_row = p_rows.loc[target]
            candidate_modes = {
                "all_catalog": [p for p in ids if p not in profile],
                "known_specialty": [
                    p for p in ids if p_rows.loc[p, "specialty"] == target_row.specialty and p not in profile
                ],
            }
            # The training split is identical across candidate modes and thresholds.
            # Build its similarity components once per held-out target.
            similarity_components = make_similarity_components(train, ids)
            for mode, candidates in candidate_modes.items():
                if target not in candidates:
                    continue
                for threshold in thresholds:
                    rankings = make_rankings(
                        base,
                        providers,
                        train,
                        profile,
                        candidates,
                        matrix,
                        idx,
                        threshold,
                        similarity_components=similarity_components,
                    )
                    for strategy, ranking in rankings.items():
                        row = {
                            "seed": seed,
                            "user_id": uid,
                            "case_id": f"{seed}:{uid}:{target}",
                            "target_provider_id": target,
                            "providers": n_providers,
                            "profile_policy": profile_policy,
                            "profile_save_count": len(profile),
                            "evaluation_mode": mode,
                            "threshold": threshold,
                            "strategy": strategy,
                            "cf_target_covered": int(target in ranking) if strategy == "cf_cosine" else np.nan,
                            "cf_positive_target": np.nan,
                        }
                        if strategy == "cf_cosine":
                            row["cf_positive_target"] = int(target in ranking)
                        row.update(metrics_for(base, ranking, target, len(candidates)))
                        rows.append(row)
    return pd.DataFrame(rows), providers, users, interactions


def evaluate_cold_start(base, seed, n_users, n_providers, repeats, max_profile):
    providers, users, interactions, truth = generate_controlled(base, seed, n_users, n_providers, "fixed")
    ids = providers.provider_id.tolist()
    p_rows = providers.set_index("provider_id")
    matrix, _ = base.make_content_matrix(providers)
    idx = {p: i for i, p in enumerate(ids)}
    rows = []
    rng = np.random.default_rng(seed + 1201)

    # New-user profile-size test: target user contributes only selected profile saves.
    for uid, group in interactions.groupby("user_id"):
        saved = sorted(group.provider_id.unique())
        for target in rng.choice(saved, size=min(repeats, len(saved)), replace=False):
            target = str(target)
            available = [p for p in saved if p != target]
            for size in range(max_profile + 1):
                if size > len(available):
                    continue
                profile = sorted(rng.choice(available, size=size, replace=False).tolist()) if size else []
                keep = ~interactions.user_id.eq(uid) | interactions.provider_id.isin(profile)
                train = interactions.loc[keep].copy()
                train = train.loc[~(train.user_id.eq(uid) & train.provider_id.eq(target))]
                candidates = [
                    p for p in ids if p_rows.loc[p, "specialty"] == p_rows.loc[target, "specialty"] and p not in profile
                ]
                rankings = make_rankings(base, providers, train, profile, candidates, matrix, idx)
                for strategy, ranking in rankings.items():
                    rows.append(
                        {
                            "seed": seed,
                            "user_id": uid,
                            "target_provider_id": target,
                            "cold_start_type": "new_user_profile",
                            "profile_save_count": size,
                            "strategy": strategy,
                            **metrics_for(base, ranking, target, len(candidates)),
                            "cf_target_covered": int(target in ranking) if strategy == "cf_cosine" else np.nan,
                        }
                    )

    # New-provider test: remove one entire provider from all interaction history.
    # The target remains in the content catalog but is unseen by collaborative filtering.
    for uid, group in interactions.groupby("user_id"):
        saved = sorted(group.provider_id.unique())
        for target in rng.choice(saved, size=min(repeats, len(saved)), replace=False):
            target = str(target)
            profile = [p for p in saved if p != target]
            train = interactions.loc[~interactions.provider_id.eq(target)].copy()
            train = train.loc[~(train.user_id.eq(uid))]
            train = pd.concat(
                [train, interactions.loc[interactions.user_id.eq(uid) & interactions.provider_id.isin(profile)]],
                ignore_index=True,
            )
            candidates = [
                p for p in ids if p_rows.loc[p, "specialty"] == p_rows.loc[target, "specialty"] and p not in profile
            ]
            rankings = make_rankings(base, providers, train, profile, candidates, matrix, idx)
            for strategy, ranking in rankings.items():
                rows.append(
                    {
                        "seed": seed,
                        "user_id": uid,
                        "target_provider_id": target,
                        "cold_start_type": "new_provider",
                        "profile_save_count": len(profile),
                        "strategy": strategy,
                        **metrics_for(base, ranking, target, len(candidates)),
                        "cf_target_covered": int(target in ranking) if strategy == "cf_cosine" else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def paired_cluster_bootstrap(cases, group_columns, strategy_a, strategy_b, iterations, seed):
    rng = np.random.default_rng(seed)
    metrics = ["ndcg", "map", "mrr", "hit_at_1", "hit_at_3"]
    rows = []
    for group_key, frame in cases.groupby(group_columns, dropna=False):
        wide = frame.pivot_table(
            index=["seed", "user_id", "case_id"], columns="strategy", values=metrics, aggfunc="first"
        )
        for metric in metrics:
            try:
                pair = pd.DataFrame(
                    {
                        "a": wide[(metric, strategy_a)],
                        "b": wide[(metric, strategy_b)],
                    }
                ).dropna()
            except KeyError:
                continue
            if pair.empty:
                continue
            delta = (pair.a - pair.b).groupby(level=["seed", "user_id"]).mean().to_numpy()
            draws = rng.choice(delta, size=(iterations, len(delta)), replace=True).mean(axis=1)
            key_values = group_key if isinstance(group_key, tuple) else (group_key,)
            record = dict(zip(group_columns, key_values, strict=True))
            record.update(
                {
                    "strategy_a": strategy_a,
                    "strategy_b": strategy_b,
                    "metric": metric,
                    "delta_a_minus_b": float(delta.mean()),
                    "ci_2_5": float(np.quantile(draws, 0.025)),
                    "ci_97_5": float(np.quantile(draws, 0.975)),
                    "probability_delta_positive": float(np.mean(draws > 0)),
                    "user_seed_clusters": int(len(delta)),
                    "paired_cases": int(len(pair)),
                    "bootstrap_iterations": iterations,
                }
            )
            rows.append(record)
    return pd.DataFrame(rows)


def summarize(cases, keys):
    return (
        cases.groupby(keys)
        .agg(
            cases=("case_id", "nunique"),
            users=("user_id", "nunique"),
            mean_ndcg=("ndcg", "mean"),
            mean_map=("map", "mean"),
            mean_mrr=("mrr", "mean"),
            hit_at_1=("hit_at_1", "mean"),
            hit_at_3=("hit_at_3", "mean"),
            mean_candidate_count=("candidate_count", "mean"),
        )
        .reset_index()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[21, 42, 73])
    parser.add_argument("--catalog-sizes", type=int, nargs="+", default=[60, 120, 180, 240])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--max-profile-size", type=int, default=3)
    parser.add_argument("--thresholds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.users < 30 or args.repeats < 1 or args.bootstrap < 100:
        raise ValueError("Use >=30 users, >=1 repeat, and >=100 bootstrap iterations.")
    if any(n < 30 or n % 6 for n in args.catalog_sizes):
        raise ValueError("Catalog sizes must be >=30 and divisible by six.")
    args.output.mkdir(parents=True, exist_ok=True)
    base = load_base()

    catalog_frames = []
    for policy in ("fixed", "density"):
        for n_providers in args.catalog_sizes:
            for seed in args.seeds:
                print(f"[catalog] policy={policy}, providers={n_providers}, seed={seed}", flush=True)
                frame, _, _, _ = evaluate_catalog(
                    base, seed, args.users, n_providers, args.repeats, policy, args.thresholds
                )
                catalog_frames.append(frame)
    catalog = pd.concat(catalog_frames, ignore_index=True)
    catalog.to_csv(args.output / "controlled_catalog_cases.csv", index=False)
    catalog_summary = summarize(catalog, ["profile_policy", "providers", "evaluation_mode", "threshold", "strategy"])
    catalog_summary.to_csv(args.output / "controlled_catalog_summary.csv", index=False)

    # Paired comparisons within each exact catalog/policy/mode/threshold condition.
    boot_frames = []
    for policy in ("fixed", "density"):
        subset = catalog[catalog.profile_policy.eq(policy)]
        boot_frames.append(
            paired_cluster_bootstrap(
                subset,
                ["providers", "evaluation_mode", "threshold"],
                "rrf_cf60_content40",
                "content_only",
                args.bootstrap,
                args.seeds[0] + 400,
            )
        )
    pd.concat(boot_frames, ignore_index=True).to_csv(args.output / "catalog_paired_bootstrap.csv", index=False)

    cold_frames = []
    for seed in args.seeds:
        print(f"[cold-start] seed={seed}", flush=True)
        cold_frames.append(evaluate_cold_start(base, seed, args.users, 180, args.repeats, args.max_profile_size))
    cold = pd.concat(cold_frames, ignore_index=True)
    cold["case_id"] = (
        cold["seed"].astype(str)
        + ":"
        + cold["user_id"].astype(str)
        + ":"
        + cold["target_provider_id"].astype(str)
        + ":"
        + cold["cold_start_type"].astype(str)
        + ":"
        + cold["profile_save_count"].astype(str)
    )
    cold.to_csv(args.output / "cold_start_final_cases.csv", index=False)
    cold_summary = (
        cold.groupby(["cold_start_type", "profile_save_count", "strategy"])
        .agg(
            cases=("target_provider_id", "size"),
            users=("user_id", "nunique"),
            mean_ndcg=("ndcg", "mean"),
            mean_map=("map", "mean"),
            mean_mrr=("mrr", "mean"),
            hit_at_1=("hit_at_1", "mean"),
            hit_at_3=("hit_at_3", "mean"),
            cf_target_coverage=("cf_target_covered", "mean"),
        )
        .reset_index()
    )
    cold_summary.to_csv(args.output / "cold_start_final_summary.csv", index=False)

    cold_boot = paired_cluster_bootstrap(
        cold,
        ["cold_start_type", "profile_save_count"],
        "rrf_cf60_content40",
        "content_only",
        args.bootstrap,
        args.seeds[0] + 800,
    )
    cold_boot.to_csv(args.output / "cold_start_paired_bootstrap.csv", index=False)

    metadata = {
        "synthetic_only": True,
        "seeds": args.seeds,
        "users_per_seed": args.users,
        "catalog_sizes": args.catalog_sizes,
        "repeats_per_user": args.repeats,
        "thresholds": args.thresholds,
        "bootstrap_iterations": args.bootstrap,
        "catalog_design": {
            "fixed": "8 saves per user at every catalog size",
            "density": "max(8, round(8% of catalog size)) saves per user",
            "rng_independence": "user preference RNG is independent of provider catalog RNG",
            "provider_generation": "provider catalogs are synthetic and generated independently for each size",
        },
        "cold_start_design": {
            "new_user_profile": (
                "target user's training history is restricted to 0-3 selected profile saves; held-out target removed"
            ),
            "new_provider": "target provider is removed from all interaction history but remains in content catalog",
        },
        "limitations": [
            "All providers, preferences and interactions are synthetic.",
            "No timestamps; no temporal validation.",
            "No clinical outcomes, provider credentials, quality, or real availability.",
            "Synthetic ranking metrics do not establish clinical suitability or effectiveness.",
            "Catalog sizes are generated stress scenarios, not production traffic simulations.",
        ],
    }
    (args.output / "final_validation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nFINAL VALIDATION COMPLETE")
    print(f"Reports: {args.output}")
    print("\nControlled catalog summary:")
    print(catalog_summary.to_string(index=False))
    print("\nCold-start summary:")
    print(cold_summary.to_string(index=False))


if __name__ == "__main__":
    main()
