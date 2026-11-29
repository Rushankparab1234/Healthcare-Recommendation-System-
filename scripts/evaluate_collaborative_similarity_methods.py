"""
Collaborative filtering similarity and smoothing experiments.

This script compares item-item similarity metrics and a user-user CF fallback
using leave-one-save-out evaluation with specialty-constrained candidates.

Inputs (project root):
    data/synthetic/providers_v2.csv
    data/synthetic/interactions.csv

Outputs:
    outputs/collaborative_similarity_experiment_summary.csv
    outputs/collaborative_similarity_experiment_cases.csv
    outputs/collaborative_similarity_zero_similarity_diagnostics.csv
    outputs/collaborative_similarity_by_specialty.csv

Run:
    python scripts/evaluate_collaborative_similarity_methods.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
PROVIDERS_PATH = ROOT / "data" / "synthetic" / "providers_v2.csv"
INTERACTIONS_PATH = ROOT / "data" / "synthetic" / "interactions.csv"
OUTPUT_DIR = ROOT / "outputs"

TOP_K = 5
SHRINKAGE_ALPHA = 2.0
EPSILON = 1e-12


def validate_inputs(providers: pd.DataFrame, interactions: pd.DataFrame) -> None:
    required_providers = {"provider_id", "name", "specialty"}
    required_interactions = {"user_id", "provider_id", "interaction"}
    missing_p = required_providers - set(providers.columns)
    missing_i = required_interactions - set(interactions.columns)
    if missing_p:
        raise ValueError(f"providers_v2.csv is missing columns: {sorted(missing_p)}")
    if missing_i:
        raise ValueError(f"interactions.csv is missing columns: {sorted(missing_i)}")
    if providers["provider_id"].isna().any() or providers["provider_id"].duplicated().any():
        raise ValueError("Provider IDs must be non-null and unique.")
    if interactions[["user_id", "provider_id", "interaction"]].isna().any().any():
        raise ValueError("Interaction user_id, provider_id, and interaction cannot be null.")
    unknown = set(interactions["provider_id"].astype(str)) - set(providers["provider_id"].astype(str))
    if unknown:
        raise ValueError(f"Interactions contain unknown provider IDs: {sorted(unknown)[:10]}")


def binary_train_matrix(
    users: list[str],
    provider_ids: list[str],
    train_saves: pd.DataFrame,
) -> np.ndarray:
    user_index = {value: index for index, value in enumerate(users)}
    provider_index = {value: index for index, value in enumerate(provider_ids)}
    matrix = np.zeros((len(users), len(provider_ids)), dtype=np.float64)
    for row in train_saves.itertuples(index=False):
        matrix[user_index[str(row.user_id)], provider_index[str(row.provider_id)]] = 1.0
    return matrix


def item_similarity_matrices(matrix: np.ndarray) -> dict[str, np.ndarray]:
    """Return item-item similarity matrices for binary user-item data."""
    item_user = matrix.T
    intersection = item_user @ item_user.T
    counts = np.diag(intersection).astype(float)
    denominator_cosine = np.sqrt(np.outer(counts, counts))
    cosine = np.divide(
        intersection,
        denominator_cosine,
        out=np.zeros_like(intersection),
        where=denominator_cosine > 0,
    )

    union = counts[:, None] + counts[None, :] - intersection
    jaccard = np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0,
    )

    dice_denominator = counts[:, None] + counts[None, :]
    dice = np.divide(
        2.0 * intersection,
        dice_denominator,
        out=np.zeros_like(intersection),
        where=dice_denominator > 0,
    )

    minimum = np.minimum(counts[:, None], counts[None, :])
    overlap = np.divide(
        intersection,
        minimum,
        out=np.zeros_like(intersection),
        where=minimum > 0,
    )

    shrinkage = cosine * np.divide(
        intersection,
        intersection + SHRINKAGE_ALPHA,
        out=np.zeros_like(intersection),
        where=(intersection + SHRINKAGE_ALPHA) > 0,
    )

    return {
        "item_cosine_mean": cosine,
        "item_jaccard_mean": jaccard,
        "item_dice_mean": dice,
        "item_overlap_mean": overlap,
        "item_cosine_shrinkage_mean": shrinkage,
    }


def user_user_scores(matrix: np.ndarray, user_row: int) -> np.ndarray:
    """Weighted user-user CF scores for every provider."""
    similarities = cosine_similarity(matrix, dense_output=True)[user_row].copy()
    similarities[user_row] = 0.0
    similarities = np.maximum(similarities, 0.0)

    positive = similarities > 0
    if not positive.any():
        return np.zeros(matrix.shape[1], dtype=float)

    weighted = similarities @ matrix
    normalizer = similarities.sum()
    if normalizer <= EPSILON:
        return np.zeros(matrix.shape[1], dtype=float)
    return weighted / normalizer


def ranking_metrics(ranked_ids: list[str], target_id: str, catalog_ids: list[str]) -> dict:
    found = target_id in ranked_ids
    rank = ranked_ids.index(target_id) + 1 if found else np.nan
    relevance = [1 if provider_id == target_id else 0 for provider_id in ranked_ids[:TOP_K]]
    precision = sum(relevance) / TOP_K
    recall = float(found)
    dcg = 1.0 / np.log2(rank + 1) if found and rank <= TOP_K else 0.0
    idcg = 1.0
    ndcg = dcg / idcg
    average_precision = (1.0 / rank) if found and rank <= TOP_K else 0.0
    return {
        "target_found": int(found),
        "target_rank_at_5": rank if found and rank <= TOP_K else np.nan,
        "target_rank_full": rank,
        "precision_at_5": precision,
        "recall_at_5": recall,
        "ndcg_at_5": ndcg,
        "map_at_5": average_precision,
        "candidate_count": len(catalog_ids),
        "positive_score_candidate_count": None,
    }


def order_candidates(
    candidate_ids: list[str],
    scores: np.ndarray,
    provider_index: dict[str, int],
    top_k: int,
) -> tuple[list[str], int]:
    values = [(provider_id, float(scores[provider_index[provider_id]])) for provider_id in candidate_ids]
    positive_count = sum(score > EPSILON for _, score in values)
    # Keep zero-score candidates as a deterministic fallback so every method
    # can produce a full candidate ranking; target_found remains meaningful.
    values.sort(key=lambda item: (-round(item[1], 12), item[0]))
    return [provider_id for provider_id, _ in values[:top_k]], positive_count


def main() -> None:
    if not PROVIDERS_PATH.exists():
        raise FileNotFoundError(f"Missing input: {PROVIDERS_PATH}")
    if not INTERACTIONS_PATH.exists():
        raise FileNotFoundError(f"Missing input: {INTERACTIONS_PATH}")

    providers = pd.read_csv(PROVIDERS_PATH, dtype={"provider_id": str})
    interactions = pd.read_csv(
        INTERACTIONS_PATH,
        dtype={"user_id": str, "provider_id": str},
    )
    validate_inputs(providers, interactions)

    providers["provider_id"] = providers["provider_id"].astype(str)
    providers["specialty"] = providers["specialty"].astype(str)
    interactions["user_id"] = interactions["user_id"].astype(str)
    interactions["provider_id"] = interactions["provider_id"].astype(str)
    interactions["interaction"] = interactions["interaction"].astype(str).str.lower()

    saves = interactions.loc[interactions["interaction"] == "save", ["user_id", "provider_id"]].drop_duplicates()
    if saves.empty:
        raise ValueError("No positive 'save' interactions found.")

    provider_ids = providers["provider_id"].tolist()
    provider_index = {value: index for index, value in enumerate(provider_ids)}
    specialty_by_id = providers.set_index("provider_id")["specialty"].to_dict()
    users = sorted(saves["user_id"].unique().tolist())

    user_save_counts = saves.groupby("user_id")["provider_id"].nunique()
    eligible_users = user_save_counts[user_save_counts >= 2].index.tolist()

    case_rows = []
    zero_rows = []
    case_number = 0

    for user_id in eligible_users:
        user_saves = saves.loc[saves["user_id"] == user_id, "provider_id"].tolist()

        for target_id in user_saves:
            case_number += 1
            train_saves = saves.loc[~((saves["user_id"] == user_id) & (saves["provider_id"] == target_id))].copy()

            matrix = binary_train_matrix(users, provider_ids, train_saves)
            user_row = users.index(user_id)
            saved_ids = train_saves.loc[train_saves["user_id"] == user_id, "provider_id"].tolist()

            target_specialty = specialty_by_id[target_id]
            already_saved = set(saved_ids)
            candidates = [
                provider_id
                for provider_id in provider_ids
                if specialty_by_id[provider_id] == target_specialty and provider_id not in already_saved
            ]

            if target_id not in candidates:
                raise RuntimeError(f"Held-out target {target_id} is not in the candidate set for {user_id}.")

            matrices = item_similarity_matrices(matrix)
            for method_name, similarity in matrices.items():
                scores = np.zeros(len(provider_ids), dtype=float)
                if saved_ids:
                    saved_indices = [provider_index[value] for value in saved_ids]
                    scores = similarity[saved_indices].mean(axis=0)

                ranked, positive_count = order_candidates(candidates, scores, provider_index, TOP_K)
                metrics = ranking_metrics(ranked, target_id, candidates)
                metrics["positive_score_candidate_count"] = positive_count

                case_rows.append(
                    {
                        "case_id": f"case_{case_number:03d}",
                        "user_id": user_id,
                        "target_provider_id": target_id,
                        "target_specialty": target_specialty,
                        "strategy": method_name,
                        "saved_provider_count": len(saved_ids),
                        "eligible_same_specialty_count": len(candidates),
                        "target_score": float(scores[provider_index[target_id]]),
                        **metrics,
                    }
                )

            # User-user CF is a fallback with a different source of signal.
            uu_scores = user_user_scores(matrix, user_row)
            uu_ranked, uu_positive_count = order_candidates(candidates, uu_scores, provider_index, TOP_K)
            uu_metrics = ranking_metrics(uu_ranked, target_id, candidates)
            uu_metrics["positive_score_candidate_count"] = uu_positive_count
            case_rows.append(
                {
                    "case_id": f"case_{case_number:03d}",
                    "user_id": user_id,
                    "target_provider_id": target_id,
                    "target_specialty": target_specialty,
                    "strategy": "user_user_cosine_weighted",
                    "saved_provider_count": len(saved_ids),
                    "eligible_same_specialty_count": len(candidates),
                    "target_score": float(uu_scores[provider_index[target_id]]),
                    **uu_metrics,
                }
            )

            # Explain whether the held-out item has any item-item connection
            # to this user's remaining saved providers under the baseline.
            cosine = matrices["item_cosine_mean"]
            target_index = provider_index[target_id]
            target_similarities = [float(cosine[target_index, provider_index[saved_id]]) for saved_id in saved_ids]
            zero_rows.append(
                {
                    "case_id": f"case_{case_number:03d}",
                    "user_id": user_id,
                    "target_provider_id": target_id,
                    "target_specialty": target_specialty,
                    "saved_provider_count": len(saved_ids),
                    "max_cosine_to_saved": max(target_similarities, default=0.0),
                    "mean_cosine_to_saved": float(np.mean(target_similarities)) if target_similarities else 0.0,
                    "positive_cosine_links": int(sum(value > EPSILON for value in target_similarities)),
                    "zero_cosine_links": int(sum(value <= EPSILON for value in target_similarities)),
                    "user_user_target_score": float(uu_scores[target_index]),
                    "user_user_target_found": int(target_id in uu_ranked),
                }
            )

    cases = pd.DataFrame(case_rows)
    zero_diagnostics = pd.DataFrame(zero_rows)

    summary = cases.groupby("strategy", as_index=False).agg(
        evaluation_cases=("case_id", "nunique"),
        precision_at_5=("precision_at_5", "mean"),
        recall_at_5=("recall_at_5", "mean"),
        ndcg_at_5=("ndcg_at_5", "mean"),
        map_at_5=("map_at_5", "mean"),
        target_found_rate=("target_found", "mean"),
        mean_target_rank_when_found=("target_rank_full", "mean"),
        mean_positive_score_candidates=("positive_score_candidate_count", "mean"),
        mean_candidate_count=("candidate_count", "mean"),
    )

    by_specialty = cases.groupby(["strategy", "target_specialty"], as_index=False).agg(
        evaluation_cases=("case_id", "nunique"),
        ndcg_at_5=("ndcg_at_5", "mean"),
        map_at_5=("map_at_5", "mean"),
        target_found_rate=("target_found", "mean"),
        mean_target_rank_when_found=("target_rank_full", "mean"),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "collaborative_similarity_experiment_summary.csv": summary,
        "collaborative_similarity_experiment_cases.csv": cases,
        "collaborative_similarity_zero_similarity_diagnostics.csv": zero_diagnostics,
        "collaborative_similarity_by_specialty.csv": by_specialty,
    }
    for filename, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)

    print("\nCOLLABORATIVE SIMILARITY METHODS EXPERIMENT")
    print("=" * 58)
    print(f"Providers: {len(providers)}")
    print(f"Users with at least two saves: {len(eligible_users)}")
    print(f"Positive save interactions: {len(saves)}")
    print(f"Leave-one-save-out cases: {zero_diagnostics['case_id'].nunique()}")
    print("Candidate pool: same specialty, excluding user's saved providers")
    print(f"Top K: {TOP_K}")
    print("\nMethod comparison:")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    zero_target = zero_diagnostics["max_cosine_to_saved"] <= EPSILON
    print("\nWhy item-item cosine returns zero:")
    print(
        f"Cases with no positive cosine link to any remaining saved provider: "
        f"{int(zero_target.sum())}/{len(zero_diagnostics)}"
    )
    print(
        f"Cases where user-user CF gives target a positive score: "
        f"{int((zero_diagnostics['user_user_target_score'] > EPSILON).sum())}/"
        f"{len(zero_diagnostics)}"
    )
    print(
        f"Cases where user-user CF finds target in top {TOP_K}: "
        f"{int(zero_diagnostics['user_user_target_found'].sum())}/"
        f"{len(zero_diagnostics)}"
    )

    print("\nSaved outputs:")
    for filename in outputs:
        print(OUTPUT_DIR / filename)

    print("\nInterpretation notes:")
    print("- Item-item methods are compared using the same folds and candidate pools.")
    print("- Shrinkage downweights weak co-occurrence; it cannot create a link where overlap is zero.")
    print("- User-user CF tests a different collaborative signal and can recover some item-item misses.")
    print("- Zero-score candidates are retained only as deterministic fallback rankings.")
    print("- The dataset is small and synthetic; treat results as exploratory, not clinical evidence.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
