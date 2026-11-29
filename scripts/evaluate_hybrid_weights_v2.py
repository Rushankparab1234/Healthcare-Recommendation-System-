import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.recommendation.content_based import ContentBasedRecommender
from ai_engine.recommendation.collaborative import CollaborativeFilteringRecommender
from ai_engine.evaluation.ranking_metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    map_at_k,
    coverage_at_k,
)

DATA_DIR = ROOT / "data" / "synthetic"
OUTPUT_DIR = ROOT / "outputs"

PROVIDER_FILE = "providers_v2.csv"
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

providers = pd.read_csv(DATA_DIR / PROVIDER_FILE)
interactions = pd.read_csv(DATA_DIR / "interactions.csv")

required_provider_columns = {"provider_id", "name", "specialty"}
required_interaction_columns = {"user_id", "provider_id", "interaction"}

if not required_provider_columns.issubset(providers.columns):
    raise ValueError(
        "Provider dataset is missing required columns: "
        f"{sorted(required_provider_columns - set(providers.columns))}"
    )

if not required_interaction_columns.issubset(interactions.columns):
    raise ValueError(
        "Interaction dataset is missing required columns: "
        f"{sorted(required_interaction_columns - set(interactions.columns))}"
    )

providers["provider_id"] = providers["provider_id"].astype(str)
interactions["provider_id"] = interactions["provider_id"].astype(str)
interactions["user_id"] = interactions["user_id"].astype(str)
interactions["interaction"] = (
    interactions["interaction"].astype(str).str.strip().str.casefold()
)

if providers["provider_id"].duplicated().any():
    raise ValueError("Provider dataset contains duplicate provider IDs.")

unknown_provider_ids = (
    set(interactions["provider_id"]) - set(providers["provider_id"])
)
if unknown_provider_ids:
    raise ValueError(
        "Interactions contain provider IDs missing from the provider catalog: "
        f"{sorted(unknown_provider_ids)}"
    )

provider_by_id = providers.set_index("provider_id").to_dict("index")

saved_interactions = interactions[
    interactions["interaction"] == "save"
].copy()
save_counts = saved_interactions["user_id"].value_counts()
eligible_users = set(save_counts[save_counts >= 2].index)
test_cases = saved_interactions[
    saved_interactions["user_id"].isin(eligible_users)
]

metric_names = [
    f"Precision@{K}",
    f"Recall@{K}",
    f"NDCG@{K}",
    f"MAP@{K}",
]

results = {
    name: {metric: [] for metric in metric_names}
    for name in CONFIGURATIONS
}
all_rankings = {name: [] for name in CONFIGURATIONS}
target_ranks = {name: [] for name in CONFIGURATIONS}
target_found_anywhere = {name: [] for name in CONFIGURATIONS}
target_found_at_k = {name: [] for name in CONFIGURATIONS}

print("\nV2 WEIGHT SENSITIVITY EXPERIMENT")
print("--------------------------------")
print("Provider dataset:", PROVIDER_FILE)
print("Providers:", len(providers))
print("Users:", interactions["user_id"].nunique())
print("Eligible users:", len(eligible_users))
print("Held-out saves:", len(test_cases))
print("Configurations:", len(CONFIGURATIONS))
print("Cutoff K:", K)

evaluated_cases = 0

for heldout_index, heldout in test_cases.iterrows():
    user_id = heldout["user_id"]
    target_provider_id = heldout["provider_id"]

    target_provider = provider_by_id.get(target_provider_id)
    if target_provider is None:
        continue

    # Specialty is the only request filter derived from the held-out target.
    # Other provider attributes are not used as user preferences.
    selected_specialty = str(target_provider["specialty"])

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
        item["provider_id"]: item for item in content_results
    }
    collaborative_by_id = {
        item["provider_id"]: item for item in collaborative_results
    }

    # Keep candidates that satisfy the same specialty eligibility rule.
    eligible_content_ids = {
        provider_id
        for provider_id in content_by_id
        if provider_id in provider_by_id
        and str(provider_by_id[provider_id]["specialty"]).casefold()
        == selected_specialty.casefold()
    }
    eligible_collaborative_ids = {
        provider_id
        for provider_id in collaborative_by_id
        if provider_id in provider_by_id
        and str(provider_by_id[provider_id]["specialty"]).casefold()
        == selected_specialty.casefold()
    }

    collaborative_available = bool(eligible_collaborative_ids)
    relevant = {target_provider_id}

    for config_name, (content_weight, collaborative_weight) in (
        CONFIGURATIONS.items()
    ):
        # Standalone baselines use only their own model's candidates.
        # Hybrid configurations use the union of both candidate sets.
        if collaborative_weight == 0:
            candidate_ids = eligible_content_ids
        elif content_weight == 0:
            candidate_ids = eligible_collaborative_ids
        else:
            candidate_ids = (
                eligible_content_ids | eligible_collaborative_ids
            )

        # Fall back to content-only when no collaborative candidates
        # are available in the selected specialty.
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

        for provider_id in candidate_ids:
            content_item = content_by_id.get(provider_id)
            collaborative_item = collaborative_by_id.get(provider_id)

            content_score = (
                float(content_item["content_score"])
                if content_item is not None
                else 0.0
            )
            collaborative_score = (
                float(collaborative_item["collaborative_score"])
                if collaborative_item is not None
                else 0.0
            )

            combined_score = (
                active_content_weight * content_score
                + active_collaborative_weight * collaborative_score
            )
            ranked_candidates.append((provider_id, combined_score))

        ranked_candidates.sort(
            key=lambda item: (-item[1], item[0])
        )
        ranking = [
            provider_id for provider_id, _ in ranked_candidates
        ]

        all_rankings[config_name].append(ranking)

        found = target_provider_id in ranking
        target_found_anywhere[config_name].append(int(found))
        target_found_at_k[config_name].append(
            int(target_provider_id in ranking[:K])
        )
        target_ranks[config_name].append(
            ranking.index(target_provider_id) + 1 if found else np.nan
        )

        results[config_name][f"Precision@{K}"].append(
            precision_at_k(ranking, relevant, K)
        )
        results[config_name][f"Recall@{K}"].append(
            recall_at_k(ranking, relevant, K)
        )
        results[config_name][f"NDCG@{K}"].append(
            ndcg_at_k(ranking, relevant, K)
        )
        results[config_name][f"MAP@{K}"].append(
            map_at_k(ranking, relevant, K)
        )

    evaluated_cases += 1

if evaluated_cases == 0:
    raise RuntimeError("No eligible evaluation cases were processed.")

summary_rows = []

for config_name, (content_weight, collaborative_weight) in (
    CONFIGURATIONS.items()
):
    row = {
        "Configuration": config_name,
        "Content Weight": content_weight,
        "Collaborative Weight": collaborative_weight,
    }

    for metric_name in metric_names:
        row[metric_name] = float(np.mean(results[config_name][metric_name]))

    row["Target Found Rate"] = float(
        np.mean(target_found_anywhere[config_name])
    )
    row[f"Hit Rate@{K}"] = float(
        np.mean(target_found_at_k[config_name])
    )

    valid_ranks = [
        rank for rank in target_ranks[config_name]
        if not np.isnan(rank)
    ]
    row["Mean Target Rank (when found)"] = (
        float(np.mean(valid_ranks)) if valid_ranks else np.nan
    )

    row[f"Catalog Coverage@{K}"] = coverage_at_k(
        all_rankings[config_name],
        catalog_size=len(providers),
        k=K,
    )
    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

print("\nV2 WEIGHT COMPARISON RESULTS")
print("----------------------------")
print(summary.to_string(
    index=False,
    float_format=lambda value: f"{value:.4f}",
))

print("\nTARGET RANK DIAGNOSTICS")
print("----------------------")

for config_name, ranks in target_ranks.items():
    valid_ranks = [rank for rank in ranks if not np.isnan(rank)]

    print(f"\n{config_name}")
    print("Target found:", len(valid_ranks), "/", len(ranks))

    if valid_ranks:
        print("Mean target rank:", round(float(np.mean(valid_ranks)), 4))
        for rank_number in range(1, K + 1):
            count = sum(rank == rank_number for rank in valid_ranks)
            print(f"Rank {rank_number}: {count}")
        print("Outside top 5:", sum(rank > K for rank in valid_ranks))

print("\nEXPERIMENT DETAILS")
print("------------------")
print("Evaluated cases:", evaluated_cases)
print("Evaluated users:", len(eligible_users))
print(
    "Excluded users:",
    interactions["user_id"].nunique() - len(eligible_users),
)
print("Held-out target specialty is used as the request filter.")
print("Other held-out provider attributes are not used as preferences.")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output_path = OUTPUT_DIR / "hybrid_weight_comparison_v2.csv"
summary.to_csv(output_path, index=False)

print("\nSaved v2 weight comparison to:")
print(output_path)
