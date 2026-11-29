r"""
Comprehensive synthetic recommender experiment pipeline for HealthWise AI.

Run from project root:
  .\.venv\Scripts\python.exe scripts\run_comprehensive_healthwise_recommender_experiments.py

Dependencies:
  pandas, numpy, scikit-learn

This script:
- Generates a reproducible synthetic provider catalog and user interaction dataset.
- Evaluates known-specialty recommendation and all-catalog specialty inference.
- Repeats evaluation over multiple random seeds.
- Compares content, popularity, item-item CF variants, CF-first fallback and RRF.
- Tests cold-start profile sizes.
- Reports paired user-cluster bootstrap intervals.
- Reports Top-3/Top-5 exposure including providers with zero exposure.
- Produces recommendation explanations based on matching attributes.
- Saves all generated datasets and reports to a new output directory.

Synthetic data only. No clinical validation or real patient/provider data.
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
DEFAULT_OUTPUT = ROOT / "outputs" / "comprehensive_recommender_experiments"

SPECIALTIES = [
    "Cardiology",
    "Dermatology",
    "General Medicine",
    "Neurology",
    "Orthopedics",
    "Pulmonology",
]
CITIES = ["Mumbai", "Pune", "Bengaluru", "Delhi", "Hyderabad", "Nashik"]
CONSULT_TYPES = ["In-person", "Online", "Both"]
LANGUAGES = ["English", "Hindi", "Marathi", "Gujarati", "Kannada", "Tamil"]
AVAILABILITY = ["Weekdays", "Weekends", "Evenings", "Flexible"]


def generate_synthetic_data(seed: int, n_users: int, n_providers: int):
    rng = np.random.default_rng(seed)
    if n_providers < len(SPECIALTIES) * 5:
        raise ValueError(f"Use at least {len(SPECIALTIES) * 5} providers.")
    if n_users < 30:
        raise ValueError("Use at least 30 users for meaningful synthetic experiments.")

    providers = []
    per_specialty = n_providers // len(SPECIALTIES)
    extra = n_providers % len(SPECIALTIES)
    provider_num = 1

    for s_idx, specialty in enumerate(SPECIALTIES):
        count = per_specialty + (1 if s_idx < extra else 0)
        for _ in range(count):
            lang_count = int(rng.integers(1, 4))
            langs = sorted(rng.choice(LANGUAGES, size=lang_count, replace=False).tolist())
            providers.append(
                {
                    "provider_id": f"P{provider_num:04d}",
                    "name": f"Demo Provider {provider_num:04d}",
                    "specialty": specialty,
                    "location": str(rng.choice(CITIES)),
                    "consultation_type": str(rng.choice(CONSULT_TYPES, p=[0.45, 0.25, 0.30])),
                    "languages": ",".join(langs),
                    "experience_years": int(rng.integers(1, 31)),
                    "consultation_fee_inr": int(rng.choice([300, 400, 500, 600, 800, 1000, 1200, 1500, 1800, 2200])),
                    "availability_pattern": str(rng.choice(AVAILABILITY)),
                    "is_synthetic": True,
                }
            )
            provider_num += 1
    providers = pd.DataFrame(providers)

    provider_langs = {row.provider_id: set(row.languages.split(",")) for row in providers.itertuples()}

    users = []
    interactions = []
    truth_rows = []

    provider_specialties = providers["specialty"].unique().tolist()
    for user_idx in range(n_users):
        user_id = f"U{seed}_{user_idx + 1:04d}"
        primary = str(rng.choice(provider_specialties))
        secondary = str(rng.choice([s for s in provider_specialties if s != primary]))
        preferred_city = str(rng.choice(CITIES))
        preferred_consult = str(rng.choice(CONSULT_TYPES))
        preferred_language = str(rng.choice(LANGUAGES))
        max_fee = int(rng.choice([500, 800, 1000, 1500, 2200]))
        preferred_availability = str(rng.choice(AVAILABILITY))
        preferred_exp = int(rng.integers(3, 16))

        users.append(
            {
                "user_id": user_id,
                "primary_specialty_preference": primary,
                "secondary_specialty_preference": secondary,
                "preferred_city": preferred_city,
                "preferred_consultation_type": preferred_consult,
                "preferred_language": preferred_language,
                "max_fee_preference_inr": max_fee,
                "preferred_availability": preferred_availability,
                "preferred_experience_years": preferred_exp,
                "is_synthetic": True,
            }
        )

        utilities = []
        for row in providers.itertuples():
            score = 0.0
            if row.specialty == primary:
                score += 2.4
            elif row.specialty == secondary:
                score += 1.1
            if row.location == preferred_city:
                score += 1.0
            if row.consultation_type == preferred_consult or row.consultation_type == "Both":
                score += 0.55
            if preferred_language in provider_langs[row.provider_id]:
                score += 0.65
            if row.consultation_fee_inr <= max_fee:
                score += 0.55
            else:
                score -= min(1.0, (row.consultation_fee_inr - max_fee) / 2500)
            if row.availability_pattern == preferred_availability:
                score += 0.35
            score -= abs(row.experience_years - preferred_exp) / 60.0
            score += float(rng.normal(0, 0.12))
            utilities.append(score)

        utilities = np.asarray(utilities, dtype=float)
        probabilities = np.exp((utilities - utilities.max()) / 0.85)
        probabilities /= probabilities.sum()
        interaction_count = int(rng.integers(6, min(13, n_providers // 3) + 1))
        chosen_indices = rng.choice(len(providers), size=interaction_count, replace=False, p=probabilities)

        for idx in chosen_indices:
            provider = providers.iloc[int(idx)]
            interactions.append(
                {
                    "user_id": user_id,
                    "provider_id": provider["provider_id"],
                    "interaction": "save",
                    "label": 1,
                    "is_synthetic": True,
                }
            )

        # Keep the known latent preference data separate from recommender inputs.
        truth_rows.append(
            {
                "user_id": user_id,
                "primary_specialty_preference": primary,
                "secondary_specialty_preference": secondary,
                "preferred_city": preferred_city,
                "preferred_consultation_type": preferred_consult,
                "preferred_language": preferred_language,
                "max_fee_preference_inr": max_fee,
                "preferred_availability": preferred_availability,
                "preferred_experience_years": preferred_exp,
            }
        )

    return (
        providers,
        pd.DataFrame(users),
        pd.DataFrame(interactions),
        pd.DataFrame(truth_rows),
    )


def make_content_matrix(providers: pd.DataFrame):
    categorical = [
        "specialty",
        "location",
        "consultation_type",
        "availability_pattern",
    ]
    numeric = ["experience_years", "consultation_fee_inr"]
    numeric_data = {col: pd.to_numeric(providers[col], errors="coerce") for col in numeric}
    feature_dicts = []

    for _, row in providers.iterrows():
        features = {}
        for col in categorical:
            value = row[col]
            if pd.notna(value):
                features[f"{col}={str(value).strip().lower()}"] = 1.0
        for language in str(row["languages"]).split(","):
            if language.strip():
                features[f"language={language.strip().lower()}"] = 1.0
        for col in numeric:
            value = pd.to_numeric(row[col], errors="coerce")
            values = numeric_data[col]
            if pd.notna(value) and values.notna().any():
                low, high = values.min(), values.max()
                features[f"{col}__scaled"] = 0.0 if high == low else float((value - low) / (high - low))
        feature_dicts.append(features)

    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(feature_dicts)
    return matrix, vectorizer


def content_profile_scores(matrix, id_to_idx, profile_ids, candidates):
    if not candidates:
        return {}
    if not profile_ids:
        return {pid: 0.0 for pid in candidates}
    profile_matrix = matrix[[id_to_idx[pid] for pid in profile_ids]]
    profile_vector = np.asarray(profile_matrix.mean(axis=0)).reshape(1, -1)
    candidate_matrix = matrix[[id_to_idx[pid] for pid in candidates]]
    values = cosine_similarity(profile_vector, candidate_matrix).ravel()
    return dict(zip(candidates, values.astype(float), strict=True))


def build_cf_similarity_matrices(training: pd.DataFrame, provider_ids: list[str]):
    """Fit all item-item similarity variants once for a training split."""
    if training.empty:
        zero = np.zeros((len(provider_ids), len(provider_ids)), dtype=float)
        return {name: zero.copy() for name in ["cosine", "shrinkage", "jaccard", "overlap"]}

    user_item = (
        pd.crosstab(training["user_id"], training["provider_id"])
        .reindex(columns=provider_ids, fill_value=0)
        .clip(upper=1)
    )

    if user_item.empty or user_item.shape[0] == 0:
        zero = np.zeros((len(provider_ids), len(provider_ids)), dtype=float)
        return {name: zero.copy() for name in ["cosine", "shrinkage", "jaccard", "overlap"]}

    item_users = user_item.to_numpy(dtype=float).T
    intersections = item_users @ item_users.T
    item_counts = item_users.sum(axis=1)
    denominator = np.sqrt(np.outer(item_counts, item_counts))
    cosine = np.divide(intersections, denominator, out=np.zeros_like(intersections), where=denominator > 0)
    union = item_counts[:, None] + item_counts[None, :] - intersections
    jaccard = np.divide(intersections, union, out=np.zeros_like(intersections), where=union > 0)
    minimum = np.minimum(item_counts[:, None], item_counts[None, :])
    overlap = np.divide(intersections, minimum, out=np.zeros_like(intersections), where=minimum > 0)
    shrinkage = cosine * (intersections / (intersections + 5.0))
    return {
        "cosine": cosine,
        "shrinkage": shrinkage,
        "jaccard": jaccard,
        "overlap": overlap,
    }


def scores_from_similarity(similarity, index, profile_ids, candidates):
    if not profile_ids:
        return {pid: 0.0 for pid in candidates}
    profile_indices = [index[pid] for pid in profile_ids]
    return {pid: float(np.mean(similarity[profile_indices, index[pid]])) for pid in candidates}


def build_cf_scores(training, provider_ids, profile_ids, candidates, method):
    """Convenience wrapper used by cold-start experiments."""
    matrices = build_cf_similarity_matrices(training, provider_ids)
    index = {pid: i for i, pid in enumerate(provider_ids)}
    return scores_from_similarity(matrices[method], index, profile_ids, candidates)


def rank_scores(scores, candidates):
    return sorted(candidates, key=lambda pid: (-float(scores.get(pid, 0.0)), pid))


def positive_rank(scores):
    candidates = [pid for pid, score in scores.items() if score > 0]
    return rank_scores(scores, candidates)


def rrf_rank(cf_rank, content_rank, candidates, cf_weight=0.5, content_weight=0.5, c=60):
    cf_pos = {pid: i for i, pid in enumerate(cf_rank, start=1)}
    content_pos = {pid: i for i, pid in enumerate(content_rank, start=1)}
    fused = {}
    for pid in candidates:
        value = 0.0
        if pid in cf_pos:
            value += cf_weight / (c + cf_pos[pid])
        if pid in content_pos:
            value += content_weight / (c + content_pos[pid])
        fused[pid] = value
    return sorted(
        candidates,
        key=lambda pid: (
            -fused[pid],
            content_pos.get(pid, 10**9),
            cf_pos.get(pid, 10**9),
            pid,
        ),
    )


def ranking_metrics(ranking, target, n_candidates):
    rank = ranking.index(target) + 1 if target in ranking else np.nan
    rr = 1.0 / rank if pd.notna(rank) else 0.0
    return {
        "target_rank": rank,
        "ndcg": 1.0 / math.log2(rank + 1) if pd.notna(rank) else 0.0,
        "mrr": rr,
        "map": rr,
        "hit_at_1": float(pd.notna(rank) and rank == 1),
        "hit_at_3": float(pd.notna(rank) and rank <= 3),
        "candidate_count": int(n_candidates),
    }


def recommendation_explanation(target_row, profile_rows):
    if profile_rows.empty:
        return "No saved-provider profile; ranked using a non-personalized fallback."

    reasons = []
    if (profile_rows["specialty"] == target_row["specialty"]).any():
        reasons.append("matches a specialty in the saved-provider profile")
    if (profile_rows["location"] == target_row["location"]).any():
        reasons.append("matches a previously saved provider's location")
    if (profile_rows["consultation_type"] == target_row["consultation_type"]).any():
        reasons.append("matches a previously saved consultation type")

    profile_languages = set()
    for value in profile_rows["languages"].astype(str):
        profile_languages.update(x.strip() for x in value.split(",") if x.strip())
    target_languages = set(x.strip() for x in str(target_row["languages"]).split(","))
    common_languages = sorted(profile_languages & target_languages)
    if common_languages:
        reasons.append("shares language options: " + ", ".join(common_languages[:3]))

    if not reasons:
        reasons.append("has similar provider attributes to the saved-provider profile")
    return "; ".join(reasons) + "."


def run_case(
    seed,
    user_id,
    target_id,
    profile_ids,
    train,
    providers,
    matrix,
    id_to_idx,
    truth_by_user,
    mode,
    cf_matrices,
):
    provider_ids = providers["provider_id"].tolist()
    provider_rows = providers.set_index("provider_id")
    target = provider_rows.loc[target_id]

    if mode == "known_specialty":
        candidates = [
            pid
            for pid in provider_ids
            if provider_rows.loc[pid, "specialty"] == target["specialty"] and pid not in profile_ids
        ]
    elif mode == "all_catalog":
        candidates = [pid for pid in provider_ids if pid not in profile_ids]
    else:
        raise ValueError(mode)

    if target_id not in candidates:
        raise RuntimeError("Held-out target missing from candidate pool.")

    content_scores = content_profile_scores(matrix, id_to_idx, profile_ids, candidates)
    content_ranking = rank_scores(content_scores, candidates)
    popularity = train["provider_id"].value_counts().to_dict()
    popularity_scores = {pid: float(popularity.get(pid, 0)) for pid in candidates}
    popularity_ranking = rank_scores(popularity_scores, candidates)

    metric_rows, rec_rows = [], []
    # Resolve the saved-provider profile once per evaluation case. Repeating
    # this pandas lookup for every strategy and every candidate is expensive.
    profile_rows = provider_rows.loc[profile_ids].copy() if profile_ids else pd.DataFrame(columns=provider_rows.columns)
    cf_methods = ["cosine", "shrinkage", "jaccard", "overlap"]
    cf_index = {pid: i for i, pid in enumerate(provider_ids)}

    for cf_method in cf_methods:
        cf_scores = scores_from_similarity(cf_matrices[cf_method], cf_index, profile_ids, candidates)
        cf_ranking = positive_rank(cf_scores)
        fallback_ranking = cf_ranking + [pid for pid in content_ranking if pid not in cf_ranking]
        strategies = {
            f"cf_{cf_method}": cf_ranking,
            f"fallback_{cf_method}": fallback_ranking,
        }
        for weight in [0.2, 0.4, 0.6, 0.8]:
            strategies[f"rrf_{cf_method}_cf_{int(weight * 100)}"] = rrf_rank(
                cf_ranking,
                content_ranking,
                candidates,
                cf_weight=weight,
                content_weight=1.0 - weight,
            )

        if cf_method == "cosine":
            strategies["content_only"] = content_ranking
            strategies["popularity_training_only"] = popularity_ranking

        for strategy, ranking in strategies.items():
            metrics = ranking_metrics(ranking, target_id, len(candidates))
            metric_rows.append(
                {
                    "seed": seed,
                    "case_id": f"{seed}:{user_id}:{target_id}",
                    "user_id": user_id,
                    "target_provider_id": target_id,
                    "target_specialty": target["specialty"],
                    "evaluation_mode": mode,
                    "profile_save_count": len(profile_ids),
                    "strategy": strategy,
                    "cf_positive_target": int(cf_scores.get(target_id, 0.0) > 0),
                    "cf_target_score": float(cf_scores.get(target_id, 0.0)),
                    "content_target_score": float(content_scores.get(target_id, 0.0)),
                    **metrics,
                }
            )
            # Metrics use the complete ranking above. Persist only Top-5 rows,
            # which are sufficient for the Top-3/Top-5 exposure analysis and
            # make the recommendations CSV substantially smaller.
            for rank, pid in enumerate(ranking[:5], start=1):
                rec_rows.append(
                    {
                        "seed": seed,
                        "case_id": f"{seed}:{user_id}:{target_id}",
                        "user_id": user_id,
                        "evaluation_mode": mode,
                        "strategy": strategy,
                        "rank": rank,
                        "provider_id": pid,
                        "provider_entity_id": f"{seed}:{pid}",
                        "is_target": int(pid == target_id),
                        "cf_score": float(cf_scores.get(pid, 0.0)),
                        "content_score": float(content_scores.get(pid, 0.0)),
                        "popularity_training_count": int(popularity_scores.get(pid, 0)),
                        "explanation": recommendation_explanation(
                            provider_rows.loc[pid],
                            profile_rows,
                        ),
                    }
                )

    # Specialty inference: aggregate content scores by specialty across the full catalog.
    if mode == "all_catalog":
        specialty_scores = {}
        for specialty in SPECIALTIES:
            ids = [pid for pid in candidates if provider_rows.loc[pid, "specialty"] == specialty]
            specialty_scores[specialty] = float(np.mean([content_scores[pid] for pid in ids])) if ids else 0.0
        predicted = sorted(specialty_scores, key=lambda s: (-specialty_scores[s], s))[0]
        truth = truth_by_user[user_id]
        metric_rows.append(
            {
                "seed": seed,
                "case_id": f"{seed}:{user_id}:{target_id}",
                "user_id": user_id,
                "target_provider_id": target_id,
                "target_specialty": target["specialty"],
                "evaluation_mode": mode,
                "profile_save_count": len(profile_ids),
                "strategy": "specialty_inference_content",
                "specialty_prediction": predicted,
                "specialty_top1_correct": int(predicted == truth["primary_specialty_preference"]),
                "specialty_target_correct": int(predicted == target["specialty"]),
                **ranking_metrics(content_ranking, target_id, len(candidates)),
            }
        )

    return metric_rows, rec_rows


def paired_bootstrap(metrics_df, comparisons, iterations, seed):
    rng = np.random.default_rng(seed)
    rows = []
    metric_names = ["ndcg", "map", "mrr", "hit_at_1", "hit_at_3"]

    for mode in metrics_df["evaluation_mode"].unique():
        mode_data = metrics_df[metrics_df["evaluation_mode"] == mode]
        for a, b in comparisons:
            for metric in metric_names:
                subset = mode_data[mode_data["strategy"].isin([a, b])]
                wide = subset.pivot_table(
                    index=["seed", "user_id", "case_id"], columns="strategy", values=metric, aggfunc="first"
                )
                if a not in wide.columns or b not in wide.columns:
                    continue
                paired = wide[[a, b]].dropna()
                if paired.empty:
                    continue
                # Cluster all repeated cases by (seed,user), not by individual case.
                delta = (paired[a] - paired[b]).groupby(level=["seed", "user_id"]).mean()
                vals = delta.to_numpy()
                draws = rng.choice(vals, size=(iterations, len(vals)), replace=True).mean(axis=1)
                rows.append(
                    {
                        "evaluation_mode": mode,
                        "strategy_a": a,
                        "strategy_b": b,
                        "metric": metric,
                        "delta_a_minus_b": float(vals.mean()),
                        "ci_2_5": float(np.quantile(draws, 0.025)),
                        "ci_97_5": float(np.quantile(draws, 0.975)),
                        "probability_delta_positive": float(np.mean(draws > 0)),
                        "user_seed_clusters": int(len(vals)),
                        "paired_cases": int(len(paired)),
                        "bootstrap_iterations": iterations,
                    }
                )
    return pd.DataFrame(rows)


def diversity_report(recommendations, provider_ids):
    rows = []
    for (mode, strategy), group in recommendations.groupby(["evaluation_mode", "strategy"]):
        for cutoff in [3, 5]:
            top = group[group["rank"] <= cutoff]
            exposure_key = "provider_entity_id" if "provider_entity_id" in top.columns else "provider_id"
            counts = top[exposure_key].value_counts().reindex(provider_ids, fill_value=0)
            total = counts.sum()
            shares = counts / total if total else counts.astype(float)
            values = counts.to_numpy(dtype=float)
            gini = (
                float(np.abs(np.subtract.outer(values, values)).sum() / (2 * len(values) * values.sum()))
                if values.sum()
                else 0.0
            )
            rows.append(
                {
                    "evaluation_mode": mode,
                    "strategy": strategy,
                    "cutoff": cutoff,
                    "catalog_providers_including_zero_exposure": len(provider_ids),
                    "providers_with_exposure": int((counts > 0).sum()),
                    "zero_exposure_providers": int((counts == 0).sum()),
                    "catalog_coverage": float((counts > 0).sum() / len(provider_ids)),
                    "total_exposures": int(total),
                    "gini_including_zero_exposure": gini,
                    "hhi": float((shares**2).sum()) if total else 0.0,
                    "top_5_provider_exposure_share": float(shares.sort_values(ascending=False).head(5).sum())
                    if total
                    else 0.0,
                    "mean_list_size": float(top.groupby("case_id").size().mean()) if not top.empty else 0.0,
                }
            )
    return pd.DataFrame(rows)


def run_cold_start(providers, users, interactions, seeds, n_repeats, max_profile):
    rows = []
    for seed in seeds:
        provider_ids = providers["provider_id"].tolist()
        matrix, _ = make_content_matrix(providers)
        id_to_idx = {pid: i for i, pid in enumerate(provider_ids)}
        specialty = providers.set_index("provider_id")["specialty"].to_dict()
        for user_id, group in interactions.groupby("user_id"):
            saved = sorted(set(group["provider_id"]))
            if not saved:
                continue
            rng = np.random.default_rng(seed + sum(ord(ch) for ch in user_id))
            for target in rng.choice(saved, size=min(n_repeats, len(saved)), replace=False):
                target = str(target)
                available = [pid for pid in saved if pid != target]
                for profile_size in range(0, max_profile + 1):
                    if profile_size > len(available):
                        continue
                    profile = (
                        []
                        if profile_size == 0
                        else sorted(rng.choice(available, size=profile_size, replace=False).tolist())
                    )
                    # Keep other users' data and only the explicitly selected profile
                    # saves for this user; remove the held-out target.
                    keep = ~interactions["user_id"].eq(user_id) | interactions["provider_id"].isin(profile)
                    train = interactions.loc[keep].copy()
                    train = train.loc[~(train["user_id"].eq(user_id) & train["provider_id"].eq(target))]
                    candidates = [
                        pid for pid in provider_ids if specialty[pid] == specialty[target] and pid not in profile
                    ]
                    pop = train["provider_id"].value_counts().to_dict()
                    pop_rank = rank_scores({pid: float(pop.get(pid, 0)) for pid in candidates}, candidates)
                    if profile_size == 0:
                        strategies = {"zero_history_popularity": pop_rank}
                    else:
                        content = content_profile_scores(matrix, id_to_idx, profile, candidates)
                        content_rank = rank_scores(content, candidates)
                        cf = build_cf_scores(train, provider_ids, profile, candidates, "cosine")
                        cf_rank = positive_rank(cf)
                        strategies = {
                            "content_only": content_rank,
                            "collaborative_only": cf_rank,
                            "cf_first_fallback": cf_rank + [p for p in content_rank if p not in cf_rank],
                        }
                    for strategy, ranking in strategies.items():
                        rows.append(
                            {
                                "seed": seed,
                                "user_id": user_id,
                                "target_provider_id": target,
                                "profile_save_count": profile_size,
                                "strategy": strategy,
                                **ranking_metrics(ranking, target, len(candidates)),
                            }
                        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--users", type=int, default=200)
    parser.add_argument("--providers", type=int, default=180)
    parser.add_argument("--seeds", type=int, nargs="+", default=[21, 42, 73])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--max-profile-size", type=int, default=3)
    args = parser.parse_args()

    if args.repeats < 1 or args.bootstrap < 1:
        raise ValueError("repeats and bootstrap must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)

    all_metrics, all_recs, all_cases = [], [], []
    all_providers, all_users, all_interactions, all_truth = [], [], [], []
    all_cold_rows = []

    for seed in args.seeds:
        providers, users, interactions, truth = generate_synthetic_data(seed, args.users, args.providers)
        matrix, _ = make_content_matrix(providers)
        provider_ids = providers["provider_id"].tolist()
        id_to_idx = {pid: i for i, pid in enumerate(provider_ids)}
        truth_by_user = truth.set_index("user_id").to_dict("index")

        cold_seed = run_cold_start(providers, users, interactions, [seed], args.repeats, args.max_profile_size)
        all_cold_rows.append(cold_seed)

        all_providers.append(providers.assign(seed=seed))
        all_users.append(users.assign(seed=seed))
        all_interactions.append(interactions.assign(seed=seed))
        all_truth.append(truth.assign(seed=seed))

        rng = np.random.default_rng(seed + 1000)
        print(
            f"[seed {seed}] Generated {len(users)} users, {len(providers)} providers, "
            f"and {len(interactions)} interactions. Starting ranking evaluation...",
            flush=True,
        )
        completed_cases = 0
        for user_id, group in interactions.groupby("user_id"):
            saved = sorted(set(group["provider_id"]))
            if len(saved) < 2:
                continue
            chosen_targets = rng.choice(saved, size=min(args.repeats, len(saved)), replace=False)
            for target_id in chosen_targets:
                target_id = str(target_id)
                profile = [pid for pid in saved if pid != target_id]
                train = interactions.loc[
                    ~(interactions["user_id"].eq(user_id) & interactions["provider_id"].eq(target_id))
                ].copy()
                cf_matrices = build_cf_similarity_matrices(train, provider_ids)

                for mode in ["known_specialty", "all_catalog"]:
                    metrics_rows, rec_rows = run_case(
                        seed,
                        user_id,
                        target_id,
                        profile,
                        train,
                        providers,
                        matrix,
                        id_to_idx,
                        truth_by_user,
                        mode,
                        cf_matrices,
                    )
                    all_metrics.extend(metrics_rows)
                    all_recs.extend(rec_rows)
                    all_cases.append(
                        {
                            "seed": seed,
                            "user_id": user_id,
                            "target_provider_id": target_id,
                            "profile_save_count": len(profile),
                            "candidate_count_known_specialty": sum(
                                providers["specialty"].eq(
                                    providers.loc[providers.provider_id.eq(target_id), "specialty"].iloc[0]
                                )
                            )
                            - sum(
                                providers["provider_id"].isin(profile)
                                & providers["specialty"].eq(
                                    providers.loc[providers.provider_id.eq(target_id), "specialty"].iloc[0]
                                )
                            ),
                            "candidate_count_all_catalog": len(provider_ids) - len(profile),
                        }
                    )
                    completed_cases += 1
                    if completed_cases % 25 == 0:
                        print(
                            f"[seed {seed}] Completed {completed_cases} held-out cases; "
                            f"stored {len(all_recs):,} Top-5 recommendation rows so far.",
                            flush=True,
                        )
        print(
            f"[seed {seed}] Finished evaluation: {completed_cases} held-out cases.",
            flush=True,
        )

    print("Combining results and writing CSV reports...", flush=True)
    providers_all = pd.concat(all_providers, ignore_index=True)
    users_all = pd.concat(all_users, ignore_index=True)
    interactions_all = pd.concat(all_interactions, ignore_index=True)
    truth_all = pd.concat(all_truth, ignore_index=True)
    metrics_df = pd.DataFrame(all_metrics)
    recs_df = pd.DataFrame(all_recs)
    cases_df = pd.DataFrame(all_cases)

    providers_all.to_csv(args.output / "synthetic_providers.csv", index=False)
    users_all.to_csv(args.output / "synthetic_users.csv", index=False)
    interactions_all.to_csv(args.output / "synthetic_interactions.csv", index=False)
    truth_all.to_csv(args.output / "synthetic_latent_user_preferences.csv", index=False)
    metrics_df.to_csv(args.output / "strategy_case_metrics.csv", index=False)
    recs_df.to_csv(args.output / "strategy_recommendations_with_explanations.csv", index=False)
    cases_df.to_csv(args.output / "evaluation_cases.csv", index=False)

    summary = (
        metrics_df.groupby(["evaluation_mode", "strategy"])
        .agg(
            cases=("case_id", "nunique"),
            users=("user_id", "nunique"),
            seeds=("seed", "nunique"),
            mean_ndcg=("ndcg", "mean"),
            std_ndcg=("ndcg", "std"),
            mean_map=("map", "mean"),
            mean_mrr=("mrr", "mean"),
            hit_at_1=("hit_at_1", "mean"),
            hit_at_3=("hit_at_3", "mean"),
            mean_target_rank=("target_rank", "mean"),
            mean_candidate_count=("candidate_count", "mean"),
            positive_cf_target_coverage=("cf_positive_target", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(args.output / "overall_strategy_summary.csv", index=False)

    specialty_summary = (
        metrics_df.groupby(["evaluation_mode", "strategy", "target_specialty"])
        .agg(
            cases=("case_id", "nunique"),
            mean_ndcg=("ndcg", "mean"),
            mean_map=("map", "mean"),
            hit_at_3=("hit_at_3", "mean"),
        )
        .reset_index()
    )
    specialty_summary.to_csv(args.output / "by_specialty_summary.csv", index=False)

    comparisons = [
        ("content_only", "cf_cosine"),
        ("fallback_cosine", "cf_cosine"),
        ("fallback_cosine", "content_only"),
        ("rrf_cosine_cf_20", "content_only"),
        ("rrf_cosine_cf_40", "content_only"),
        ("rrf_cosine_cf_60", "content_only"),
        ("rrf_cosine_cf_80", "content_only"),
        ("popularity_training_only", "content_only"),
        ("cf_shrinkage", "cf_cosine"),
        ("cf_jaccard", "cf_cosine"),
        ("cf_overlap", "cf_cosine"),
    ]
    bootstrap = paired_bootstrap(metrics_df, comparisons, args.bootstrap, args.seeds[0] + 900)
    bootstrap.to_csv(args.output / "paired_user_seed_bootstrap.csv", index=False)

    exposure = diversity_report(
        recs_df,
        sorted(
            {
                f"{seed}:{pid}"
                for seed in args.seeds
                for pid in providers_all.loc[providers_all["seed"].eq(seed), "provider_id"].astype(str)
            }
        ),
    )
    exposure.to_csv(args.output / "topk_exposure_diversity.csv", index=False)

    cold = pd.concat(all_cold_rows, ignore_index=True) if all_cold_rows else pd.DataFrame()
    cold.to_csv(args.output / "cold_start_cases.csv", index=False)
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
        )
        .reset_index()
    )
    cold_summary.to_csv(args.output / "cold_start_summary.csv", index=False)

    inference = metrics_df[metrics_df["strategy"].eq("specialty_inference_content")].copy()
    inference_summary = (
        inference.groupby("evaluation_mode")
        .agg(
            cases=("case_id", "nunique"),
            primary_preference_accuracy=("specialty_top1_correct", "mean"),
            heldout_target_specialty_accuracy=("specialty_target_correct", "mean"),
        )
        .reset_index()
    )
    inference_summary.to_csv(args.output / "specialty_inference_summary.csv", index=False)

    # Model-level variability across random seeds.
    seed_summary = (
        metrics_df.groupby(["seed", "evaluation_mode", "strategy"])
        .agg(
            cases=("case_id", "nunique"),
            mean_ndcg=("ndcg", "mean"),
            mean_map=("map", "mean"),
            hit_at_3=("hit_at_3", "mean"),
        )
        .reset_index()
    )
    seed_summary.to_csv(args.output / "per_seed_robustness.csv", index=False)

    metadata = {
        "synthetic_only": True,
        "seeds": args.seeds,
        "users_per_seed": args.users,
        "providers_per_seed": args.providers,
        "repeats_per_user": args.repeats,
        "bootstrap_iterations": args.bootstrap,
        "specialties": SPECIALTIES,
        "evaluation_modes": [
            "known_specialty: target specialty is used as a hard candidate filter",
            "all_catalog: candidates span all specialties; specialty is inferred from profile content",
        ],
        "leakage_controls": [
            "Held-out user-provider save removed before fitting CF and popularity.",
            "CF similarity is recomputed for each held-out case.",
            "Cold-start training retains only the selected profile saves for the target user.",
            "Latent preference truth is stored separately and never passed to rankers.",
        ],
        "limitations": [
            "Synthetic preferences and interactions are generated from explicit rules.",
            "Synthetic performance does not establish real-world or clinical recommendation quality.",
            "No timestamps or temporal ordering are generated, so no chronological evaluation is performed.",
            (
                "Specialty inference is evaluated against synthetic latent user preference and "
                "held-out target specialty separately."
            ),
            (
                "Exposure diversity is calculated on the full generated provider catalog, including "
                "zero-exposure providers."
            ),
        ],
    }
    (args.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nComprehensive synthetic experiments completed.")
    print(f"Output folder: {args.output}")
    print("\nOverall strategy summary:")
    print(summary.to_string(index=False))
    print("\nSpecialty inference:")
    print(inference_summary.to_string(index=False))
    print("\nCold-start summary:")
    print(cold_summary.to_string(index=False))
    print("\nPer-seed robustness:")
    print(seed_summary.to_string(index=False))
    print("\nMetadata:")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
