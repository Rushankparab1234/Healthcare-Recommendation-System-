
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.recommendation.content_based import (
    ContentBasedRecommender,
)
from ai_engine.recommendation.collaborative import (
    CollaborativeFilteringRecommender,
)
from ai_engine.evaluation.ranking_metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    map_at_k,
    coverage_at_k,
)


DATA_DIR = ROOT / "data" / "synthetic"
OUTPUT_DIR = ROOT / "outputs"

K = 5
CONTENT_WEIGHT = 0.80
COLLABORATIVE_WEIGHT = 0.20

MODEL_NAMES = [
    "Content baseline",
    "Collaborative baseline",
    "Raw 80/20",
    "MinMax 80/20",
    "Rank fusion 80/20",
]

METRICS = [
    "Precision@5",
    "Recall@5",
    "NDCG@5",
    "MAP@5",
]

providers = pd.read_csv(DATA_DIR / "providers.csv")
interactions = pd.read_csv(DATA_DIR / "interactions.csv")

providers["provider_id"] = providers["provider_id"].astype(str)
interactions["provider_id"] = interactions["provider_id"].astype(str)
interactions["user_id"] = interactions["user_id"].astype(str)

interactions["interaction"] = (
    interactions["interaction"]
    .astype(str)
    .str.strip()
    .str.casefold()
)

saved = interactions[
    interactions["interaction"] == "save"
].copy()

save_counts = saved["user_id"].value_counts()
eligible_users = set(save_counts[save_counts >= 2].index)

test_cases = saved[
    saved["user_id"].isin(eligible_users)
]

metric_values = {
    name: {metric: [] for metric in METRICS}
    for name in MODEL_NAMES
}

all_rankings = {
    name: []
    for name in MODEL_NAMES
}

target_ranks = {
    name: []
    for name in MODEL_NAMES
}


def minmax_normalize(score_map):
    """Normalize observed scores to [0, 1]."""
    if not score_map:
        return {}

    values = np.array(list(score_map.values()), dtype=float)
    minimum = float(values.min())
    maximum = float(values.max())

    if maximum == minimum:
        return {
            provider_id: 1.0
            for provider_id in score_map
        }

    return {
        provider_id: (score - minimum) / (maximum - minimum)
        for provider_id, score in score_map.items()
    }


def rank_normalize(score_map):
    """Convert scores to normalized ranking contributions."""
    ordered = sorted(
        score_map.items(),
        key=lambda item: (-item[1], item[0]),
    )

    total = len(ordered)

    if total == 0:
        return {}

    return {
        provider_id: (total - position) / total
        for position, (provider_id, _) in enumerate(ordered)
    }


def sort_scores(score_map):
    return [
        provider_id
        for provider_id, _ in sorted(
            score_map.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]


def record_metrics(model_name, ranking, target_provider_id):
    relevant = {target_provider_id}

    all_rankings[model_name].append(ranking)

    if target_provider_id in ranking:
        rank = ranking.index(target_provider_id) + 1
    else:
        rank = None

    target_ranks[model_name].append(rank)

    metric_values[model_name]["Precision@5"].append(
        precision_at_k(ranking, relevant, K)
    )

    metric_values[model_name]["Recall@5"].append(
        recall_at_k(ranking, relevant, K)
    )

    metric_values[model_name]["NDCG@5"].append(
        ndcg_at_k(ranking, relevant, K)
    )

    metric_values[model_name]["MAP@5"].append(
        map_at_k(ranking, relevant, K)
    )


print("\nSCORE CALIBRATION EXPERIMENT")
print("---------------------------")
print("Providers:", len(providers))
print("Eligible users:", len(eligible_users))
print("Held-out saves:", len(test_cases))
print("Cutoff K:", K)

evaluated_cases = 0

for heldout_index, heldout in test_cases.iterrows():

    user_id = heldout["user_id"]
    target_provider_id = heldout["provider_id"]

    target_rows = providers[
        providers["provider_id"] == target_provider_id
    ]

    if target_rows.empty:
        continue

    specialty = str(target_rows.iloc[0]["specialty"])

    # Remove the held-out positive interaction.
    train_interactions = interactions.drop(
        index=heldout_index
    ).reset_index(drop=True)

    content_model = ContentBasedRecommender()
    content_model.fit(providers)

    collaborative_model = CollaborativeFilteringRecommender()
    collaborative_model.fit(providers, train_interactions)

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

    content_by_id = {
        item["provider_id"]: item
        for item in content_results
    }

    collaborative_by_id = {
        item["provider_id"]: item
        for item in collaborative_results
    }

    provider_by_id = {
        str(row["provider_id"]): row.to_dict()
        for _, row in providers.iterrows()
    }

    # Strict specialty eligibility.
    content_by_id = {
        provider_id: item
        for provider_id, item in content_by_id.items()
        if provider_id in provider_by_id
        and str(
            provider_by_id[provider_id]["specialty"]
        ).casefold() == specialty.casefold()
    }

    collaborative_by_id = {
        provider_id: item
        for provider_id, item in collaborative_by_id.items()
        if provider_id in provider_by_id
        and str(
            provider_by_id[provider_id]["specialty"]
        ).casefold() == specialty.casefold()
    }

    content_ids = set(content_by_id)
    collaborative_ids = set(collaborative_by_id)

    union_ids = content_ids | collaborative_ids

    # Scores only exist for candidates actually returned by each model.
    content_scores = {
        provider_id: float(item["content_score"])
        for provider_id, item in content_by_id.items()
    }

    collaborative_scores = {
        provider_id: float(item["collaborative_score"])
        for provider_id, item in collaborative_by_id.items()
    }

    # Standalone content baseline.
    content_ranking = sort_scores(content_scores)

    # Standalone collaborative baseline.
    collaborative_ranking = sort_scores(collaborative_scores)

    # Raw weighted fusion.
    raw_scores = {
        provider_id: (
            CONTENT_WEIGHT * content_scores.get(provider_id, 0.0)
            + COLLABORATIVE_WEIGHT
            * collaborative_scores.get(provider_id, 0.0)
        )
        for provider_id in union_ids
    }

    raw_ranking = sort_scores(raw_scores)

    # Min-max normalization.
    normalized_content = minmax_normalize(content_scores)
    normalized_collaborative = minmax_normalize(
        collaborative_scores
    )

    minmax_scores = {
        provider_id: (
            CONTENT_WEIGHT
            * normalized_content.get(provider_id, 0.0)
            + COLLABORATIVE_WEIGHT
            * normalized_collaborative.get(provider_id, 0.0)
        )
        for provider_id in union_ids
    }

    minmax_ranking = sort_scores(minmax_scores)

    # Rank-based fusion.
    content_rank_scores = rank_normalize(content_scores)
    collaborative_rank_scores = rank_normalize(
        collaborative_scores
    )

    rank_fusion_scores = {
        provider_id: (
            CONTENT_WEIGHT
            * content_rank_scores.get(provider_id, 0.0)
            + COLLABORATIVE_WEIGHT
            * collaborative_rank_scores.get(provider_id, 0.0)
        )
        for provider_id in union_ids
    }

    rank_fusion_ranking = sort_scores(rank_fusion_scores)

    rankings = {
        "Content baseline": content_ranking,
        "Collaborative baseline": collaborative_ranking,
        "Raw 80/20": raw_ranking,
        "MinMax 80/20": minmax_ranking,
        "Rank fusion 80/20": rank_fusion_ranking,
    }

    for model_name, ranking in rankings.items():
        record_metrics(
            model_name,
            ranking,
            target_provider_id,
        )

    evaluated_cases += 1


if evaluated_cases == 0:
    raise RuntimeError("No evaluation cases were processed.")

summary_rows = []

for model_name in MODEL_NAMES:

    row = {"Model": model_name}

    for metric in METRICS:
        row[metric] = float(
            np.mean(metric_values[model_name][metric])
        )

    row["Catalog Coverage@5"] = coverage_at_k(
        all_rankings[model_name],
        catalog_size=len(providers),
        k=K,
    )

    valid_ranks = [
        rank
        for rank in target_ranks[model_name]
        if rank is not None
    ]

    row["Target Found"] = len(valid_ranks)
    row["Average Target Rank"] = (
        float(np.mean(valid_ranks))
        if valid_ranks else np.nan
    )

    summary_rows.append(row)


summary = pd.DataFrame(summary_rows)

print("\nCALIBRATION RESULTS")
print("-------------------")

print(
    summary.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)

print("\nEVALUATION DETAILS")
print("------------------")
print("Evaluated cases:", evaluated_cases)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_path = OUTPUT_DIR / "score_calibration_comparison.csv"
summary.to_csv(output_path, index=False)

print("\nSaved results to:")
print(output_path)
