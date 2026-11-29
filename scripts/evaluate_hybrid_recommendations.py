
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
from ai_engine.recommendation.hybrid_recommender import (
    HybridRecommender,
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

providers = pd.read_csv(DATA_DIR / "providers.csv")
interactions = pd.read_csv(DATA_DIR / "interactions.csv")

required_columns = {
    "user_id",
    "provider_id",
    "interaction",
}

if not required_columns.issubset(interactions.columns):
    raise ValueError("Interaction dataset is missing required columns.")

if not {"provider_id", "name", "specialty"}.issubset(
    providers.columns
):
    raise ValueError("Provider dataset is missing required columns.")

providers["provider_id"] = providers["provider_id"].astype(str)
interactions["provider_id"] = interactions["provider_id"].astype(str)
interactions["user_id"] = interactions["user_id"].astype(str)

interactions["interaction"] = (
    interactions["interaction"].astype(str).str.strip().str.casefold()
)

saved_interactions = interactions[
    interactions["interaction"] == "save"
].copy()

save_counts = saved_interactions["user_id"].value_counts()

# Only users with at least two saves can retain positive history
# after one save is held out.
eligible_users = set(save_counts[save_counts >= 2].index)

test_cases = saved_interactions[
    saved_interactions["user_id"].isin(eligible_users)
]

print("\nEVALUATION DATA")
print("----------------")
print("Total providers:", len(providers))
print("Total users:", interactions["user_id"].nunique())
print("Total saves:", len(saved_interactions))
print("Eligible users:", len(eligible_users))
print("Held-out test cases:", len(test_cases))
print("Evaluation cutoff K:", K)

model_names = [
    "Content-based",
    "Collaborative",
    "Hybrid",
]

metric_names = [
    "Precision@5",
    "Recall@5",
    "NDCG@5",
    "MAP@5",
]

metric_values = {
    model_name: {
        metric_name: []
        for metric_name in metric_names
    }
    for model_name in model_names
}

all_rankings = {
    model_name: []
    for model_name in model_names
}

evaluated_cases = 0

for heldout_index, heldout in test_cases.iterrows():

    user_id = heldout["user_id"]
    target_provider_id = heldout["provider_id"]

    target_provider_rows = providers[
        providers["provider_id"] == target_provider_id
    ]

    if target_provider_rows.empty:
        continue

    target_provider = target_provider_rows.iloc[0]
    selected_specialty = target_provider["specialty"]

    # Remove exactly one positive interaction from training.
    train_interactions = interactions.drop(
        index=heldout_index
    ).reset_index(drop=True)

    # Fit all models using only the training interactions.
    content_model = ContentBasedRecommender()
    content_model.fit(providers)

    collaborative_model = CollaborativeFilteringRecommender()
    collaborative_model.fit(providers, train_interactions)

    hybrid_model = HybridRecommender(
        content_recommender=content_model,
        collaborative_recommender=collaborative_model,
        content_weight=0.60,
        collaborative_weight=0.40,
    )

    # Generate full candidate rankings before applying K.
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

    # Apply the same specialty eligibility rule to every model.
    def keep_selected_specialty(results):
        return [
            item["provider_id"]
            for item in results
            if item["provider"]["specialty"].casefold()
            == str(selected_specialty).casefold()
        ]

    rankings = {
        "Content-based": keep_selected_specialty(content_results),
        "Collaborative": keep_selected_specialty(collaborative_results),
        "Hybrid": keep_selected_specialty(hybrid_results),
    }

    relevant = {target_provider_id}

    for model_name, ranking in rankings.items():

        all_rankings[model_name].append(ranking)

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

    evaluated_cases += 1


if evaluated_cases == 0:
    raise RuntimeError(
        "No eligible test cases were evaluated. "
        "Check the interaction dataset."
    )

# Aggregate metric values across all holdout cases.
summary_rows = []

for model_name in model_names:

    row = {"Model": model_name}

    for metric_name in metric_names:
        values = metric_values[model_name][metric_name]
        row[metric_name] = float(np.mean(values))

    row["Catalog Coverage@5"] = coverage_at_k(
        all_rankings[model_name],
        catalog_size=len(providers),
        k=K,
    )

    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)

print("\nEVALUATION RESULTS")
print("------------------")
print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nEVALUATION DETAILS")
print("------------------")
print("Evaluated holdout cases:", evaluated_cases)
print("Users excluded for insufficient save history:",
      interactions["user_id"].nunique() - len(eligible_users))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_path = OUTPUT_DIR / "recommendation_evaluation_summary.csv"
summary.to_csv(output_path, index=False)

print("\nSaved evaluation summary to:")
print(output_path)
