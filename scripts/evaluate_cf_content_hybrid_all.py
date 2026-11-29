"""
End-to-end collaborative/content/hybrid recommendation experiment.

Experiments run together on identical leave-one-save-out folds:
1. collaborative_only_cosine
2. content_only
3. collaborative_with_content_fallback
4. hybrid_rank_fusion

Inputs:
    data/synthetic/providers_v2.csv
    data/synthetic/interactions.csv

Outputs:
    outputs/cf_content_hybrid_experiment_summary.csv
    outputs/cf_content_hybrid_experiment_cases.csv
    outputs/cf_content_hybrid_recommendations.csv
    outputs/cf_content_hybrid_diversity.csv
    outputs/cf_content_hybrid_by_specialty.csv

Run from project root:
    python scripts/evaluate_cf_content_hybrid_all.py

Method definitions:
- Collaborative-only: item-item cosine similarity from positive saves only.
  Only positive-score candidates are considered recommended.
- Content-only: v2-style weighted provider features and a profile made from
  the user's remaining saved providers.
- CF + content fallback: rank positive-CF candidates first; if a candidate
  has no positive CF score, use its content score as a fallback ordering
  signal. A fallback candidate is explicitly marked in the output.
- Hybrid rank fusion: reciprocal-rank fusion of the full CF and content
  rankings. This avoids directly combining differently scaled raw scores.

All experiments use the same held-out target, same specialty-constrained
candidate pool, and same train-only user history.

This is an offline ranking experiment on synthetic data, not clinical
validation or evidence of provider quality.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


ROOT = Path(__file__).resolve().parents[1]
PROVIDERS_PATH = ROOT / "data" / "synthetic" / "providers_v2.csv"
INTERACTIONS_PATH = ROOT / "data" / "synthetic" / "interactions.csv"
OUTPUT_DIR = ROOT / "outputs"

TOP_K = 5
EPSILON = 1e-12
RRF_CONSTANT = 60

CATEGORICAL_FIELDS = [
    "specialty",
    "location",
    "consultation_type",
    "availability_pattern",
]
FIELD_WEIGHTS = {
    "specialty": 1.5,
    "location": 1.0,
    "consultation_type": 1.0,
    "languages": 1.0,
    "availability_pattern": 0.8,
    "experience_years": 0.8,
    "consultation_fee_inr": 0.8,
}
NUMERIC_FIELDS = ["experience_years", "consultation_fee_inr"]
NUMERIC_BINS = 5


def normalize_text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(str(value).casefold().split())


def parse_languages(value) -> list[str]:
    if value is None or (not isinstance(value, (list, tuple, set)) and pd.isna(value)):
        return []
    values = value if isinstance(value, (list, tuple, set)) else str(value).replace(";", ",").split(",")
    return sorted({normalize_text(item) for item in values if normalize_text(item)})


def validate_inputs(providers: pd.DataFrame, interactions: pd.DataFrame) -> None:
    required_p = {"provider_id", "name", "specialty", "location", "consultation_type"}
    required_i = {"user_id", "provider_id", "interaction"}
    missing_p = required_p - set(providers.columns)
    missing_i = required_i - set(interactions.columns)
    if missing_p:
        raise ValueError(f"providers_v2.csv missing columns: {sorted(missing_p)}")
    if missing_i:
        raise ValueError(f"interactions.csv missing columns: {sorted(missing_i)}")
    if providers.empty or providers["provider_id"].isna().any():
        raise ValueError("Provider dataset must be non-empty with non-null provider IDs.")
    if providers["provider_id"].astype(str).duplicated().any():
        raise ValueError("Provider IDs must be unique.")
    if interactions[["user_id", "provider_id", "interaction"]].isna().any().any():
        raise ValueError("Interaction user_id, provider_id, and interaction cannot be null.")
    unknown = set(interactions["provider_id"].astype(str)) - set(providers["provider_id"].astype(str))
    if unknown:
        raise ValueError(f"Interactions contain unknown provider IDs: {sorted(unknown)[:10]}")


def build_content_matrix(providers: pd.DataFrame):
    """Build v2-style weighted categorical/language/RBF numeric features."""
    data = providers.copy()
    active_categorical = [field for field in CATEGORICAL_FIELDS if field in data.columns]
    numeric_centers = {}
    numeric_scales = {}

    for field in NUMERIC_FIELDS:
        if field not in data.columns:
            continue
        values = pd.to_numeric(data[field], errors="coerce")
        if values.notna().sum() == 0:
            continue
        low, high = float(values.min()), float(values.max())
        centers = np.linspace(low, high, NUMERIC_BINS)
        scale = (high - low) / max(NUMERIC_BINS - 1, 1)
        numeric_centers[field] = centers
        numeric_scales[field] = scale if scale else 1.0
        data[field] = values

    def feature_dict(row):
        features = {}
        for field in active_categorical:
            value = normalize_text(row.get(field))
            if value:
                features[f"{field}={value}"] = FIELD_WEIGHTS[field]

        for language in parse_languages(row.get("languages")):
            features[f"language={language}"] = FIELD_WEIGHTS["languages"]

        for field, centers in numeric_centers.items():
            try:
                value = float(row.get(field))
            except (TypeError, ValueError):
                continue
            if not np.isfinite(value):
                continue
            scale = numeric_scales[field]
            for index, center in enumerate(centers):
                distance = (value - center) / scale
                features[f"{field}_bin_{index}"] = float(
                    FIELD_WEIGHTS[field] * np.exp(-0.5 * distance ** 2)
                )
        return features

    records = data.to_dict(orient="records")
    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform([feature_dict(row) for row in records])
    matrix = normalize(matrix)
    return matrix


def binary_user_item(users, provider_ids, train_saves):
    user_index = {user: i for i, user in enumerate(users)}
    provider_index = {provider: i for i, provider in enumerate(provider_ids)}
    matrix = np.zeros((len(users), len(provider_ids)), dtype=float)
    for row in train_saves.itertuples(index=False):
        matrix[user_index[str(row.user_id)], provider_index[str(row.provider_id)]] = 1.0
    return matrix, user_index, provider_index


def make_rank(scores: dict[str, float], candidate_ids: list[str], positive_only=False):
    rows = [(provider_id, float(scores.get(provider_id, 0.0))) for provider_id in candidate_ids]
    if positive_only:
        rows = [(provider_id, score) for provider_id, score in rows if score > EPSILON]
    rows.sort(key=lambda item: (-round(item[1], 12), item[0]))
    return [provider_id for provider_id, _ in rows]


def ranking_metrics(ranked_ids: list[str], target_id: str):
    rank = ranked_ids.index(target_id) + 1 if target_id in ranked_ids else np.nan
    ndcg = 1.0 / np.log2(rank + 1) if pd.notna(rank) and rank <= TOP_K else 0.0
    ap = 1.0 / rank if pd.notna(rank) and rank <= TOP_K else 0.0
    hit = int(pd.notna(rank) and rank <= TOP_K)
    return {
        "target_positive_and_ranked": int(pd.notna(rank)),
        "target_found_at_5": hit,
        "target_rank": rank,
        "precision_at_5": hit / TOP_K,
        "recall_at_5": float(hit),
        "ndcg_at_5": float(ndcg),
        "map_at_5": float(ap),
    }


def gini(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or np.all(values == 0):
        return 0.0
    values = np.sort(values)
    n = len(values)
    return float((2 * np.sum((np.arange(1, n + 1) * values)) / (n * values.sum())) - (n + 1) / n)


def intra_list_diversity(provider_ids, content_matrix, provider_index):
    if len(provider_ids) < 2:
        return np.nan
    indices = [provider_index[provider_id] for provider_id in provider_ids]
    sub = content_matrix[indices]
    similarity = cosine_similarity(sub)
    upper = similarity[np.triu_indices(len(indices), k=1)]
    return float(1.0 - upper.mean()) if len(upper) else np.nan


def main():
    if not PROVIDERS_PATH.exists():
        raise FileNotFoundError(f"Missing input: {PROVIDERS_PATH}")
    if not INTERACTIONS_PATH.exists():
        raise FileNotFoundError(f"Missing input: {INTERACTIONS_PATH}")

    providers = pd.read_csv(PROVIDERS_PATH, dtype={"provider_id": str})
    interactions = pd.read_csv(INTERACTIONS_PATH, dtype={"user_id": str, "provider_id": str})
    validate_inputs(providers, interactions)

    providers["provider_id"] = providers["provider_id"].astype(str)
    providers["specialty"] = providers["specialty"].astype(str)
    interactions["user_id"] = interactions["user_id"].astype(str)
    interactions["provider_id"] = interactions["provider_id"].astype(str)
    interactions["interaction"] = interactions["interaction"].astype(str).str.strip().str.lower()

    provider_ids = providers["provider_id"].tolist()
    provider_index = {provider_id: i for i, provider_id in enumerate(provider_ids)}
    specialty_by_id = providers.set_index("provider_id")["specialty"].to_dict()
    saves = interactions.loc[interactions["interaction"] == "save",
                             ["user_id", "provider_id"]].drop_duplicates()
    users = sorted(saves["user_id"].unique().tolist())
    save_counts = saves.groupby("user_id")["provider_id"].nunique()
    eligible_users = save_counts[save_counts >= 2].index.tolist()

    # Provider feature vectors are fitted only on provider catalog attributes.
    # No interaction labels or held-out target information enter this matrix.
    content_matrix = build_content_matrix(providers)

    case_rows = []
    recommendation_rows = []
    case_no = 0

    for user_id in eligible_users:
        user_saved = saves.loc[saves["user_id"] == user_id, "provider_id"].tolist()

        for target_id in user_saved:
            case_no += 1
            train_saves = saves.loc[
                ~((saves["user_id"] == user_id) & (saves["provider_id"] == target_id))
            ].copy()
            saved_ids = train_saves.loc[
                train_saves["user_id"] == user_id, "provider_id"
            ].tolist()

            target_specialty = specialty_by_id[target_id]
            saved_set = set(saved_ids)
            candidates = [
                provider_id for provider_id in provider_ids
                if specialty_by_id[provider_id] == target_specialty
                and provider_id not in saved_set
            ]
            if target_id not in candidates:
                raise RuntimeError(f"Held-out target {target_id} missing from candidate set.")

            matrix, user_index, p_index = binary_user_item(users, provider_ids, train_saves)
            item_user = matrix.T
            overlap = item_user @ item_user.T
            counts = np.diag(overlap).astype(float)
            denom = np.sqrt(np.outer(counts, counts))
            cosine = np.divide(overlap, denom, out=np.zeros_like(overlap), where=denom > 0)

            user_row = user_index[user_id]
            user_saved_indices = [p_index[provider_id] for provider_id in saved_ids]
            cf_scores_array = (
                cosine[user_saved_indices].mean(axis=0)
                if user_saved_indices else np.zeros(len(provider_ids))
            )
            cf_scores = {
                provider_id: float(cf_scores_array[p_index[provider_id]])
                for provider_id in candidates
            }

            # Content profile is the mean of train-only saved provider vectors.
            if saved_ids:
                content_profile = normalize(
                    np.asarray(content_matrix[user_saved_indices].mean(axis=0))
                )
                content_scores_array = cosine_similarity(
                    content_matrix, content_profile
                ).ravel()
            else:
                content_scores_array = np.zeros(len(provider_ids))

            content_scores = {
                provider_id: float(content_scores_array[p_index[provider_id]])
                for provider_id in candidates
            }

            cf_full_rank = make_rank(cf_scores, candidates, positive_only=False)
            cf_positive_rank = make_rank(cf_scores, candidates, positive_only=True)
            content_rank = make_rank(content_scores, candidates, positive_only=False)

            # Fallback: collaborative-positive candidates first; content score
            # orders fallback candidates that have no positive CF evidence.
            fallback_rank = sorted(
                candidates,
                key=lambda provider_id: (
                    0 if cf_scores[provider_id] > EPSILON else 1,
                    -round(cf_scores[provider_id], 12)
                    if cf_scores[provider_id] > EPSILON else -round(content_scores[provider_id], 12),
                    -round(content_scores[provider_id], 12),
                    provider_id,
                ),
            )

            # Rank fusion: reciprocal-rank fusion across complete candidate lists.
            cf_positive_positions = {
                provider_id: rank
                for rank, provider_id in enumerate(cf_positive_rank, 1)
            }
            content_positions = {
                provider_id: rank
                for rank, provider_id in enumerate(content_rank, 1)
            }
            # Candidates without positive CF evidence receive the same
            # conservative missing-rank penalty, not arbitrary provider-ID ranks.
            missing_cf_rank = len(candidates) + 1
            rrf_scores = {
                provider_id: (
                    1.0 / (
                        RRF_CONSTANT
                        + cf_positive_positions.get(provider_id, missing_cf_rank)
                    )
                    + 1.0 / (RRF_CONSTANT + content_positions[provider_id])
                )
                for provider_id in candidates
            }
            hybrid_rank = sorted(
                candidates,
                key=lambda provider_id: (-round(rrf_scores[provider_id], 12), provider_id),
            )

            methods = {
                "collaborative_only_cosine": cf_positive_rank,
                "content_only": content_rank,
                "collaborative_with_content_fallback": fallback_rank,
                "hybrid_rank_fusion": hybrid_rank,
            }

            for method, ranked in methods.items():
                metrics = ranking_metrics(ranked, target_id)
                target_cf_positive = cf_scores[target_id] > EPSILON
                target_content_positive = content_scores[target_id] > EPSILON
                if method == "collaborative_only_cosine":
                    target_score_positive = target_cf_positive
                    score_type = "collaborative"
                elif method == "content_only":
                    target_score_positive = target_content_positive
                    score_type = "content"
                elif method == "collaborative_with_content_fallback":
                    target_score_positive = target_cf_positive or target_content_positive
                    score_type = "collaborative" if target_cf_positive else "content_fallback"
                else:
                    target_score_positive = target_cf_positive or target_content_positive
                    score_type = "rank_fusion"

                top_recs = ranked[:TOP_K]
                case_rows.append({
                    "case_id": f"case_{case_no:03d}",
                    "user_id": user_id,
                    "target_provider_id": target_id,
                    "target_specialty": target_specialty,
                    "strategy": method,
                    "saved_provider_count": len(saved_ids),
                    "candidate_count": len(candidates),
                    "target_cf_score": cf_scores[target_id],
                    "target_content_score": content_scores[target_id],
                    "target_cf_positive": int(target_cf_positive),
                    "target_content_positive": int(target_content_positive),
                    "target_positive_under_strategy": int(target_score_positive),
                    "target_score_source": score_type,
                    "positive_cf_candidate_count": sum(
                        cf_scores[provider_id] > EPSILON for provider_id in candidates
                    ),
                    **metrics,
                })

                for position, provider_id in enumerate(top_recs, 1):
                    recommendation_rows.append({
                        "case_id": f"case_{case_no:03d}",
                        "user_id": user_id,
                        "target_provider_id": target_id,
                        "target_specialty": target_specialty,
                        "strategy": method,
                        "rank": position,
                        "provider_id": provider_id,
                        "is_heldout_target": int(provider_id == target_id),
                        "cf_score": cf_scores[provider_id],
                        "content_score": content_scores[provider_id],
                        "cf_positive": int(cf_scores[provider_id] > EPSILON),
                        "recommendation_source": (
                            "collaborative"
                            if method == "collaborative_only_cosine"
                            else "content"
                            if method == "content_only"
                            else "collaborative"
                            if method == "collaborative_with_content_fallback"
                            and cf_scores[provider_id] > EPSILON
                            else "content_fallback"
                            if method == "collaborative_with_content_fallback"
                            else "rank_fusion"
                        ),
                    })

    cases = pd.DataFrame(case_rows)
    recs = pd.DataFrame(recommendation_rows)

    summary = cases.groupby("strategy", as_index=False).agg(
        evaluation_cases=("case_id", "nunique"),
        positive_target_cases=("target_positive_under_strategy", "sum"),
        positive_target_coverage=("target_positive_under_strategy", "mean"),
        target_found_at_5=("target_found_at_5", "mean"),
        precision_at_5=("precision_at_5", "mean"),
        recall_at_5=("recall_at_5", "mean"),
        ndcg_at_5=("ndcg_at_5", "mean"),
        map_at_5=("map_at_5", "mean"),
        mean_target_rank=("target_rank", "mean"),
        mean_positive_cf_candidates=("positive_cf_candidate_count", "mean"),
    )

    by_specialty = cases.groupby(["strategy", "target_specialty"], as_index=False).agg(
        evaluation_cases=("case_id", "nunique"),
        positive_target_coverage=("target_positive_under_strategy", "mean"),
        ndcg_at_5=("ndcg_at_5", "mean"),
        map_at_5=("map_at_5", "mean"),
        target_found_at_5=("target_found_at_5", "mean"),
    )

    diversity_rows = []
    for method, method_recs in recs.groupby("strategy"):
        exposure = method_recs["provider_id"].value_counts().reindex(provider_ids, fill_value=0)
        list_diversities = []
        list_sizes = []
        for _, group in method_recs.groupby("case_id"):
            ids = group.sort_values("rank")["provider_id"].tolist()
            list_sizes.append(len(ids))
            list_diversities.append(
                intra_list_diversity(ids, content_matrix, provider_index)
            )
        valid_diversity = [value for value in list_diversities if pd.notna(value)]
        total_exposures = int(exposure.sum())
        probabilities = (
            exposure[exposure > 0].to_numpy(dtype=float) / total_exposures
            if total_exposures else np.array([])
        )
        hhi = float(np.sum(probabilities ** 2)) if len(probabilities) else 0.0
        diversity_rows.append({
            "strategy": method,
            "unique_providers_recommended": int((exposure > 0).sum()),
            "catalog_coverage": float((exposure > 0).sum() / len(provider_ids)),
            "total_recommendation_exposures": total_exposures,
            "exposure_gini": gini(exposure.to_numpy()),
            "exposure_hhi": hhi,
            "top_5_provider_exposure_share": float(
                exposure.sort_values(ascending=False).head(5).sum() / total_exposures
            ) if total_exposures else 0.0,
            "mean_intra_list_diversity": float(np.mean(valid_diversity))
            if valid_diversity else np.nan,
            "mean_recommendation_list_size": float(np.mean(list_sizes))
            if list_sizes else 0.0,
            "content_fallback_exposures": int(
                (method_recs["recommendation_source"] == "content_fallback").sum()
            ),
        })
    diversity = pd.DataFrame(diversity_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "cf_content_hybrid_experiment_summary.csv": summary,
        "cf_content_hybrid_experiment_cases.csv": cases,
        "cf_content_hybrid_recommendations.csv": recs,
        "cf_content_hybrid_diversity.csv": diversity,
        "cf_content_hybrid_by_specialty.csv": by_specialty,
    }
    for filename, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)

    print("\nCOLLABORATIVE + CONTENT + HYBRID EXPERIMENTS")
    print("=" * 72)
    print(f"Providers: {len(providers)}")
    print(f"Users with at least two saves: {len(eligible_users)}")
    print(f"Positive saves: {len(saves)}")
    print(f"Leave-one-save-out cases: {cases['case_id'].nunique()}")
    print(f"Strategies evaluated: {cases['strategy'].nunique()}")
    print(f"Top K: {TOP_K}")
    print("\nOverall ranking and positive-target coverage:")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nRecommendation diversity and exposure:")
    print(diversity.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nSaved outputs:")
    for filename in outputs:
        print(OUTPUT_DIR / filename)

    print("\nInterpretation cautions:")
    print("- Synthetic provider attributes are not verified qualifications, fees, or availability.")
    print("- Positive-target coverage means a method assigns the target a positive score.")
    print("- Target_found_at_5 measures whether the held-out target is in the returned top five.")
    print("- Collaborative fallback preserves positive-CF candidates before content-only fallback candidates.")
    print("- Hybrid uses reciprocal-rank fusion; it does not combine uncalibrated raw scores.")
    print("- Catalog coverage/exposure are measured over repeated leave-one-save-out recommendation lists.")
    print("- These are offline ranking experiments, not clinical validation or treatment recommendations.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
