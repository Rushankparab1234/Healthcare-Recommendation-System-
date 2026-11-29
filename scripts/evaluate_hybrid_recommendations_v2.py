import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.recommendation.content_based import ContentBasedRecommender
from ai_engine.recommendation.collaborative import CollaborativeFilteringRecommender
from ai_engine.recommendation.hybrid_recommender import HybridRecommender
from ai_engine.evaluation.ranking_metrics import (
    precision_at_k, recall_at_k, ndcg_at_k, map_at_k, coverage_at_k,
)

DATA_DIR = ROOT / "data" / "synthetic"
OUTPUT_DIR = ROOT / "outputs"
PROVIDER_FILE = "providers_v2.csv"
K = 5
CONTENT_WEIGHT = 0.80
COLLABORATIVE_WEIGHT = 0.20

providers = pd.read_csv(DATA_DIR / PROVIDER_FILE)
interactions = pd.read_csv(DATA_DIR / "interactions.csv")

required_interaction_columns = {"user_id", "provider_id", "interaction"}
required_provider_columns = {"provider_id", "name", "specialty"}

if not required_interaction_columns.issubset(interactions.columns):
    raise ValueError(
        f"Interaction dataset is missing columns: "
        f"{sorted(required_interaction_columns - set(interactions.columns))}"
    )
if not required_provider_columns.issubset(providers.columns):
    raise ValueError(
        f"Provider dataset is missing columns: "
        f"{sorted(required_provider_columns - set(providers.columns))}"
    )

providers["provider_id"] = providers["provider_id"].astype(str)
interactions["provider_id"] = interactions["provider_id"].astype(str)
interactions["user_id"] = interactions["user_id"].astype(str)
interactions["interaction"] = (
    interactions["interaction"].astype(str).str.strip().str.casefold()
)

if providers["provider_id"].duplicated().any():
    raise ValueError("Provider dataset contains duplicate provider IDs.")

unknown_ids = set(interactions["provider_id"]) - set(providers["provider_id"])
if unknown_ids:
    raise ValueError(
        f"Interactions reference unknown provider IDs: {sorted(unknown_ids)}"
    )

saved = interactions[interactions["interaction"] == "save"].copy()
save_counts = saved["user_id"].value_counts()
eligible_users = set(save_counts[save_counts >= 2].index)
test_cases = saved[saved["user_id"].isin(eligible_users)]

model_names = ["Content-based", "Collaborative", "Hybrid"]
metric_names = [f"Precision@{K}", f"Recall@{K}", f"NDCG@{K}", f"MAP@{K}"]
metric_values = {
    name: {metric: [] for metric in metric_names} for name in model_names
}
all_rankings = {name: [] for name in model_names}
target_found_anywhere = {name: [] for name in model_names}
target_found_at_k = {name: [] for name in model_names}
target_ranks = {name: [] for name in model_names}

provider_by_id = providers.set_index("provider_id").to_dict("index")

print("\nV2 RECOMMENDATION EVALUATION")
print("----------------------------")
print("Provider dataset:", PROVIDER_FILE)
print("Providers:", len(providers))
print("Users:", interactions["user_id"].nunique())
print("Total saves:", len(saved))
print("Eligible users:", len(eligible_users))
print("Held-out test cases:", len(test_cases))
print("Hybrid weights:", CONTENT_WEIGHT, "/", COLLABORATIVE_WEIGHT)
print("Cutoff K:", K)

evaluated_cases = 0

for heldout_index, heldout in test_cases.iterrows():
    user_id = heldout["user_id"]
    target_provider_id = heldout["provider_id"]
    target_provider = provider_by_id.get(target_provider_id)
    if target_provider is None:
        continue

    # Only specialty is used from the held-out provider as the request filter.
    # Other target attributes are not passed as user preferences.
    selected_specialty = str(target_provider["specialty"])

    train_interactions = interactions.drop(
        index=heldout_index
    ).reset_index(drop=True)

    content_model = ContentBasedRecommender()
    content_model.fit(providers)

    collaborative_model = CollaborativeFilteringRecommender()
    collaborative_model.fit(providers, train_interactions)

    hybrid_model = HybridRecommender(
        content_recommender=content_model,
        collaborative_recommender=collaborative_model,
        content_weight=CONTENT_WEIGHT,
        collaborative_weight=COLLABORATIVE_WEIGHT,
    )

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
    hybrid_results = hybrid_model.recommend(
        user_id=user_id,
        interactions=train_interactions,
        specialty=selected_specialty,
        top_k=len(providers),
        exclude_saved=True,
    )

    def keep_selected_specialty(results):
        return [
            item["provider_id"]
            for item in results
            if item["provider_id"] in provider_by_id
            and str(provider_by_id[item["provider_id"]]["specialty"]).casefold()
            == selected_specialty.casefold()
        ]

    rankings = {
        "Content-based": keep_selected_specialty(content_results),
        "Collaborative": keep_selected_specialty(collaborative_results),
        "Hybrid": keep_selected_specialty(hybrid_results),
    }
    relevant = {target_provider_id}

    for model_name, ranking in rankings.items():
        all_rankings[model_name].append(ranking)
        metric_values[model_name][f"Precision@{K}"].append(
            precision_at_k(ranking, relevant, K)
        )
        metric_values[model_name][f"Recall@{K}"].append(
            recall_at_k(ranking, relevant, K)
        )
        metric_values[model_name][f"NDCG@{K}"].append(
            ndcg_at_k(ranking, relevant, K)
        )
        metric_values[model_name][f"MAP@{K}"].append(
            map_at_k(ranking, relevant, K)
        )

        found = target_provider_id in ranking
        target_found_anywhere[model_name].append(int(found))
        target_found_at_k[model_name].append(
            int(target_provider_id in ranking[:K])
        )
        target_ranks[model_name].append(
            ranking.index(target_provider_id) + 1 if found else np.nan
        )

    evaluated_cases += 1

if evaluated_cases == 0:
    raise RuntimeError(
        "No eligible test cases were evaluated. Check the interaction data."
    )

summary_rows = []
for model_name in model_names:
    row = {"Model": model_name}
    for metric_name in metric_names:
        row[metric_name] = float(np.mean(metric_values[model_name][metric_name]))

    row["Target Found Rate"] = float(np.mean(target_found_anywhere[model_name]))
    row[f"Hit Rate@{K}"] = float(np.mean(target_found_at_k[model_name]))

    valid_ranks = [
        rank for rank in target_ranks[model_name] if not np.isnan(rank)
    ]
    row["Mean Target Rank (when found)"] = (
        float(np.mean(valid_ranks)) if valid_ranks else np.nan
    )
    row[f"Catalog Coverage@{K}"] = coverage_at_k(
        all_rankings[model_name],
        catalog_size=len(providers),
        k=K,
    )
    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

print("\nV2 EVALUATION RESULTS")
print("---------------------")
print(summary.to_string(
    index=False,
    float_format=lambda value: f"{value:.4f}",
))

print("\nEVALUATION DETAILS")
print("------------------")
print("Evaluated holdout cases:", evaluated_cases)
print("Evaluated users:", len(eligible_users))
print(
    "Users excluded for fewer than two saves:",
    interactions["user_id"].nunique() - len(eligible_users),
)
print("Only the held-out provider's specialty is used as the request filter.")
print("Other held-out provider attributes are not used as query preferences.")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
output_path = OUTPUT_DIR / "recommendation_evaluation_summary_v2.csv"
summary.to_csv(output_path, index=False)

print("\nSaved v2 evaluation summary to:")
print(output_path)
