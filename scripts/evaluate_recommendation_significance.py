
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
)

DATA_DIR = ROOT / "data" / "synthetic"
OUTPUT_DIR = ROOT / "outputs"

K = 5
CONTENT_WEIGHT = 0.80
COLLABORATIVE_WEIGHT = 0.20

BOOTSTRAP_ITERATIONS = 10000
CONFIDENCE_LEVEL = 0.95
RANDOM_SEED = 42

METRICS = [
    "Precision@5",
    "Recall@5",
    "NDCG@5",
    "MAP@5",
    "Average Target Rank",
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
eligible_users = sorted(
    save_counts[save_counts >= 2].index.tolist()
)

test_cases = saved[
    saved["user_id"].isin(eligible_users)
]

provider_by_id = {
    str(row["provider_id"]): row.to_dict()
    for _, row in providers.iterrows()
}


def sort_scores(score_map):
    return [
        provider_id
        for provider_id, _ in sorted(
            score_map.items(),
            key=lambda item: (-item[1], item[0]),
        )
    ]


def calculate_case_metrics(ranking, target_provider_id):
    relevant = {target_provider_id}

    if target_provider_id in ranking:
        target_rank = ranking.index(target_provider_id) + 1
    else:
        target_rank = np.nan

    return {
        "Precision@5": precision_at_k(
            ranking, relevant, K
        ),
        "Recall@5": recall_at_k(
            ranking, relevant, K
        ),
        "NDCG@5": ndcg_at_k(
            ranking, relevant, K
        ),
        "MAP@5": map_at_k(
            ranking, relevant, K
        ),
        "Average Target Rank": target_rank,
    }


print("\nPAIRED USER-LEVEL SIGNIFICANCE EVALUATION")
print("-----------------------------------------")
print("Providers:", len(providers))
print("Eligible users:", len(eligible_users))
print("Held-out saves:", len(test_cases))
print("Cutoff K:", K)

records = []

for heldout_index, heldout in test_cases.iterrows():

    user_id = heldout["user_id"]
    target_provider_id = heldout["provider_id"]

    target_rows = providers[
        providers["provider_id"] == target_provider_id
    ]

    if target_rows.empty:
        continue

    specialty = str(target_rows.iloc[0]["specialty"])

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

    # Keep only providers matching the target specialty.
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

    content_scores = {
        provider_id: float(item["content_score"])
        for provider_id, item in content_by_id.items()
    }

    collaborative_scores = {
        provider_id: float(item["collaborative_score"])
        for provider_id, item in collaborative_by_id.items()
    }

    # Content baseline.
    content_ranking = sort_scores(content_scores)

    # Raw 80/20 hybrid fusion.
    candidate_ids = (
        set(content_scores) | set(collaborative_scores)
    )

    hybrid_scores = {
        provider_id: (
            CONTENT_WEIGHT * content_scores.get(provider_id, 0.0)
            + COLLABORATIVE_WEIGHT
            * collaborative_scores.get(provider_id, 0.0)
        )
        for provider_id in candidate_ids
    }

    hybrid_ranking = sort_scores(hybrid_scores)

    content_metrics = calculate_case_metrics(
        content_ranking,
        target_provider_id,
    )

    hybrid_metrics = calculate_case_metrics(
        hybrid_ranking,
        target_provider_id,
    )

    records.append({
        "user_id": user_id,
        "target_provider_id": target_provider_id,
        **{
            f"Content {metric}": value
            for metric, value in content_metrics.items()
        },
        **{
            f"Hybrid {metric}": value
            for metric, value in hybrid_metrics.items()
        },
    })

case_results = pd.DataFrame(records)

if case_results.empty:
    raise RuntimeError("No evaluation cases were processed.")

evaluated_users = sorted(
    case_results["user_id"].unique().tolist()
)

if len(evaluated_users) < 2:
    raise RuntimeError(
        "At least two evaluated users are required for user-level bootstrap."
    )

print("\nEVALUATION CHECK")
print("----------------")
print("Evaluated cases:", len(case_results))
print("Evaluated users:", len(evaluated_users))

# Calculate original case-weighted metric averages.
point_estimates = {}

for metric in METRICS:
    content_values = case_results[
        f"Content {metric}"
    ].dropna()

    hybrid_values = case_results[
        f"Hybrid {metric}"
    ].dropna()

    content_mean = float(content_values.mean())
    hybrid_mean = float(hybrid_values.mean())

    point_estimates[metric] = {
        "Content baseline": content_mean,
        "Hybrid 80/20": hybrid_mean,
        "Difference": hybrid_mean - content_mean,
    }

# Group all cases by user for cluster resampling.
user_case_indices = {
    user_id: np.flatnonzero(
        case_results["user_id"].to_numpy() == user_id
    )
    for user_id in evaluated_users
}

rng = np.random.default_rng(RANDOM_SEED)

bootstrap_differences = {
    metric: []
    for metric in METRICS
}

for iteration in range(BOOTSTRAP_ITERATIONS):

    sampled_users = rng.choice(
        evaluated_users,
        size=len(evaluated_users),
        replace=True,
    )

    sampled_indices = np.concatenate([
        user_case_indices[user_id]
        for user_id in sampled_users
    ])

    sample = case_results.iloc[sampled_indices]

    for metric in METRICS:

        content_mean = sample[
            f"Content {metric}"
        ].mean()

        hybrid_mean = sample[
            f"Hybrid {metric}"
        ].mean()

        difference = hybrid_mean - content_mean

        if pd.notna(difference):
            bootstrap_differences[metric].append(
                float(difference)
            )

# Summarize paired bootstrap confidence intervals.
alpha = 1.0 - CONFIDENCE_LEVEL
lower_percentile = (alpha / 2) * 100
upper_percentile = (1 - alpha / 2) * 100

summary_rows = []

for metric in METRICS:

    differences = np.array(
        bootstrap_differences[metric],
        dtype=float,
    )

    if len(differences) == 0:
        raise RuntimeError(
            f"No valid bootstrap estimates for {metric}."
        )

    lower_bound, upper_bound = np.percentile(
        differences,
        [lower_percentile, upper_percentile],
    )

    estimates = point_estimates[metric]

    summary_rows.append({
        "Metric": metric,
        "Content baseline": estimates["Content baseline"],
        "Hybrid 80/20": estimates["Hybrid 80/20"],
        "Hybrid minus content": estimates["Difference"],
        "95% CI lower": float(lower_bound),
        "95% CI upper": float(upper_bound),
        "Bootstrap probability difference positive": float(
            np.mean(differences > 0)
        ),
    })

summary = pd.DataFrame(summary_rows)

print("\nPAIRED BOOTSTRAP RESULTS")
print("-----------------------")
print(
    summary.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)

print("\nINTERPRETATION GUIDE")
print("--------------------")
print("Positive difference: favors Hybrid 80/20.")
print("Negative difference: favors Content baseline.")
print("CI entirely above zero: evidence favoring Hybrid.")
print("CI entirely below zero: evidence favoring Content.")
print("CI includes zero: inconclusive at the 95% interval level.")

# Save the summary.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_path = (
    OUTPUT_DIR / "recommendation_significance_summary.csv"
)

summary.to_csv(output_path, index=False)

# Save per-case paired results for auditability.
case_output_path = (
    OUTPUT_DIR / "recommendation_significance_cases.csv"
)

case_results.to_csv(case_output_path, index=False)

print("\nSAVED OUTPUTS")
print("-------------")
print(output_path)
print(case_output_path)

print("\nBootstrap iterations:", BOOTSTRAP_ITERATIONS)
print("Random seed:", RANDOM_SEED)
print("Confidence level:", CONFIDENCE_LEVEL)