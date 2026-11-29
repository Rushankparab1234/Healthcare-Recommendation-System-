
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

# Each tuple is (content weight, collaborative weight).
CONFIGURATIONS = {
    "A_Content_100": (1.0, 0.0),
    "B_Content_80": (0.8, 0.2),
    "C_Content_60": (0.6, 0.4),
    "D_Content_40": (0.4, 0.6),
    "E_Content_20": (0.2, 0.8),
    "F_Collaborative_100": (0.0, 1.0),
}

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

saved_interactions = interactions[
    interactions["interaction"] == "save"
].copy()

save_counts = saved_interactions["user_id"].value_counts()
eligible_users = set(save_counts[save_counts >= 2].index)

test_cases = saved_interactions[
    saved_interactions["user_id"].isin(eligible_users)
]

metric_names = [
    "Precision@5",
    "Recall@5",
    "NDCG@5",
    "MAP@5",
]

results = {
    name: {
        metric: []
        for metric in metric_names
    }
    for name in CONFIGURATIONS
}

all_rankings = {
    name: []
    for name in CONFIGURATIONS
}

target_ranks = {
    name: []
    for name in CONFIGURATIONS
}

evaluated_cases = 0

print("\nWEIGHT SENSITIVITY EXPERIMENT")
print("----------------------------")
print("Providers:", len(providers))
print("Eligible users:", len(eligible_users))
print("Held-out saves:", len(test_cases))
print("Configurations:", len(CONFIGURATIONS))
print("Cutoff K:", K)

for heldout_index, heldout in test_cases.iterrows():

    user_id = heldout["user_id"]
    target_provider_id = heldout["provider_id"]

    target_rows = providers[
        providers["provider_id"] == target_provider_id
    ]

    if target_rows.empty:
        continue

    target_provider = target_rows.iloc[0]
    selected_specialty = str(target_provider["specialty"])

    # Remove the held-out save from training.
    train_interactions = interactions.drop(
        index=heldout_index
    ).reset_index(drop=True)

    # Fit both models using training data only.
    content_model = ContentBasedRecommender()
    content_model.fit(providers)

    collaborative_model = CollaborativeFilteringRecommender()
    collaborative_model.fit(providers, train_interactions)

    # Generate full rankings for both models.
    content_results = content_model.recommend(
        user_id=user_id,
        interactions=train_interactions,
        specialty=selected_specialty,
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

    # Merge candidates and enforce specialty eligibility.
    # Check whether collaborative recommendations exist
    # within the selected specialty.
    eligible_collaborative_ids = {
        provider_id
        for provider_id in collaborative_by_id
        if provider_id in provider_by_id
        and str(
            provider_by_id[provider_id]["specialty"]
        ).casefold() == selected_specialty.casefold()
    }

    collaborative_available = bool(eligible_collaborative_ids)

    relevant = {target_provider_id}

    for config_name, (content_weight, collaborative_weight) in (
        CONFIGURATIONS.items()
    ):

        # Use only the relevant model's candidates for standalone baselines.
        # Hybrid configurations can use candidates from either model.
        if collaborative_weight == 0:
            candidate_ids = set(content_by_id)

        elif content_weight == 0:
            candidate_ids = set(collaborative_by_id)

        else:
            candidate_ids = (
                set(content_by_id) | set(collaborative_by_id)
            )

        # Enforce the selected specialty for every configuration.
        eligible_ids = [
            provider_id
            for provider_id in candidate_ids
            if provider_id in provider_by_id
            and str(
                provider_by_id[provider_id]["specialty"]
            ).casefold() == selected_specialty.casefold()
        ]

        # If no eligible collaborative candidates exist,
        # mixed configurations fall back to content-only.
        if (
            content_weight > 0
            and collaborative_weight > 0
            and not collaborative_available
        ):
            active_content_weight = 1.0
            active_collaborative_weight = 0.0
        else:
            active_content_weight = content_weight
            active_collaborative_weight = collaborative_weight

        ranked_candidates = []

        for provider_id in eligible_ids:

            content_item = content_by_id.get(provider_id)
            collaborative_item = collaborative_by_id.get(provider_id)

            content_score = (
                float(content_item["content_score"])
                if content_item else 0.0
            )

            collaborative_score = (
                float(collaborative_item["collaborative_score"])
                if collaborative_item else 0.0
            )

            combined_score = (
                active_content_weight * content_score
                + active_collaborative_weight * collaborative_score
            )

            ranked_candidates.append(
                (provider_id, combined_score)
            )

        ranked_candidates.sort(
            key=lambda item: (-item[1], item[0])
        )

        ranking = [
            provider_id
            for provider_id, _ in ranked_candidates
        ]

        all_rankings[config_name].append(ranking)

        if target_provider_id in ranking:
            target_rank = ranking.index(target_provider_id) + 1
        else:
            target_rank = None

        target_ranks[config_name].append(target_rank)

        results[config_name]["Precision@5"].append(
            precision_at_k(ranking, relevant, K)
        )

        results[config_name]["Recall@5"].append(
            recall_at_k(ranking, relevant, K)
        )

        results[config_name]["NDCG@5"].append(
            ndcg_at_k(ranking, relevant, K)
        )

        results[config_name]["MAP@5"].append(
            map_at_k(ranking, relevant, K)
        )

    # Continue with the next configuration.


    evaluated_cases += 1


if evaluated_cases == 0:
    raise RuntimeError("No eligible test cases were evaluated.")

summary_rows = []

for config_name, weights in CONFIGURATIONS.items():

    row = {
        "Configuration": config_name,
        "Content Weight": weights[0],
        "Collaborative Weight": weights[1],
    }

    for metric_name in metric_names:
        row[metric_name] = float(
            np.mean(results[config_name][metric_name])
        )

    row["Catalog Coverage@5"] = coverage_at_k(
        all_rankings[config_name],
        catalog_size=len(providers),
        k=K,
    )

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

print("\nWEIGHT COMPARISON RESULTS")
print("-------------------------")

print(
    summary.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)

print("\nTARGET RANK DIAGNOSTICS")
print("----------------------")

for config_name, ranks in target_ranks.items():
    valid_ranks = [rank for rank in ranks if rank is not None]

    print(f"\n{config_name}")
    print("Target found:", len(valid_ranks), "/", len(ranks))

    if valid_ranks:
        print("Average target rank:", round(np.mean(valid_ranks), 4))
        print("Rank 1:", sum(rank == 1 for rank in valid_ranks))
        print("Rank 2:", sum(rank == 2 for rank in valid_ranks))
        print("Rank 3:", sum(rank == 3 for rank in valid_ranks))
        print("Rank 4:", sum(rank == 4 for rank in valid_ranks))
        print("Rank 5:", sum(rank == 5 for rank in valid_ranks))
        print("Outside top 5:", sum(rank > 5 for rank in valid_ranks))


print("\nEXPERIMENT DETAILS")
print("------------------")
print("Evaluated cases:", evaluated_cases)
print("Excluded users:", interactions["user_id"].nunique() - len(eligible_users))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_path = OUTPUT_DIR / "hybrid_weight_comparison.csv"
summary.to_csv(output_path, index=False)

print("\nSaved results to:")
print(output_path)