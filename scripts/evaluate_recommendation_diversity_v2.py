import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.recommendation.content_based import ContentBasedRecommender
from ai_engine.recommendation.collaborative import (
    CollaborativeFilteringRecommender,
)
from ai_engine.evaluation.diversity_metrics import (
    catalog_coverage,
    intra_list_diversity,
    exposure_counts,
    exposure_gini,
    exposure_hhi,
    top_provider_exposure_share,
    user_level_distinctiveness,
)

DATA_DIR = ROOT / "data" / "synthetic"
OUTPUT_DIR = ROOT / "outputs"

PROVIDER_FILE = "providers_v2.csv"
K = 5

# Compare the content baseline with the best-performing hybrid
# configuration from the v2 weight sensitivity experiment.
CONTENT_WEIGHT = 0.20
COLLABORATIVE_WEIGHT = 0.80

MODEL_NAMES = [
    "Content baseline",
    "Hybrid 20/80",
]

# Categorical provider attributes used to measure within-list diversity.
DIVERSITY_FEATURES = [
    "location",
    "consultation_type",
    "languages",
    "availability_pattern",
]

providers = pd.read_csv(DATA_DIR / PROVIDER_FILE)
interactions = pd.read_csv(DATA_DIR / "interactions.csv")

required_provider_columns = {
    "provider_id",
    "name",
    "specialty",
    *DIVERSITY_FEATURES,
}
required_interaction_columns = {
    "user_id",
    "provider_id",
    "interaction",
}

missing_provider_columns = required_provider_columns - set(providers.columns)
missing_interaction_columns = (
    required_interaction_columns - set(interactions.columns)
)

if missing_provider_columns:
    raise ValueError(
        f"Provider dataset is missing columns: {sorted(missing_provider_columns)}"
    )
if missing_interaction_columns:
    raise ValueError(
        "Interaction dataset is missing columns: "
        f"{sorted(missing_interaction_columns)}"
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
catalog_ids = providers["provider_id"].tolist()
catalog_size = len(catalog_ids)

saved = interactions[interactions["interaction"] == "save"].copy()
save_counts = saved["user_id"].value_counts()
eligible_users = sorted(save_counts[save_counts >= 2].index.tolist())
test_cases = saved[saved["user_id"].isin(eligible_users)]

case_rankings = {name: [] for name in MODEL_NAMES}
user_recommendations = {
    name: {user_id: set() for user_id in eligible_users}
    for name in MODEL_NAMES
}
case_records = []

print("\nV2 RECOMMENDATION DIVERSITY EVALUATION")
print("--------------------------------------")
print("Provider dataset:", PROVIDER_FILE)
print("Providers:", catalog_size)
print("Eligible users:", len(eligible_users))
print("Held-out saves:", len(test_cases))
print("Cutoff K:", K)
print(
    "Hybrid weights:",
    CONTENT_WEIGHT,
    "/",
    COLLABORATIVE_WEIGHT,
)
print("Diversity features:", ", ".join(DIVERSITY_FEATURES))

evaluated_cases = 0

for heldout_index, heldout in test_cases.iterrows():
    user_id = heldout["user_id"]
    target_provider_id = heldout["provider_id"]

    target_provider = provider_by_id.get(target_provider_id)
    if target_provider is None:
        continue

    # Use only specialty as the request filter. Do not use the held-out
    # provider's other attributes as user preferences.
    specialty = str(target_provider["specialty"])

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
        item["provider_id"]: item for item in content_results
    }
    collaborative_by_id = {
        item["provider_id"]: item for item in collaborative_results
    }

    # Apply the same specialty eligibility rule to both candidate sets.
    content_by_id = {
        provider_id: item
        for provider_id, item in content_by_id.items()
        if provider_id in provider_by_id
        and str(provider_by_id[provider_id]["specialty"]).casefold()
        == specialty.casefold()
    }
    collaborative_by_id = {
        provider_id: item
        for provider_id, item in collaborative_by_id.items()
        if provider_id in provider_by_id
        and str(provider_by_id[provider_id]["specialty"]).casefold()
        == specialty.casefold()
    }

    content_scores = {
        provider_id: float(item["content_score"])
        for provider_id, item in content_by_id.items()
    }
    collaborative_scores = {
        provider_id: float(item["collaborative_score"])
        for provider_id, item in collaborative_by_id.items()
    }

    # Content-only ranking.
    content_ranking = sorted(
        content_scores,
        key=lambda provider_id: (
            -content_scores[provider_id],
            provider_id,
        ),
    )[:K]

    # Hybrid ranking uses the union of candidates and the selected 20/80
    # raw weighted score. Missing component scores are treated as zero,
    # matching the weight sensitivity experiment.
    candidate_ids = set(content_scores) | set(collaborative_scores)

    hybrid_scores = {
        provider_id: (
            CONTENT_WEIGHT * content_scores.get(provider_id, 0.0)
            + COLLABORATIVE_WEIGHT
            * collaborative_scores.get(provider_id, 0.0)
        )
        for provider_id in candidate_ids
    }

    hybrid_ranking = sorted(
        hybrid_scores,
        key=lambda provider_id: (
            -hybrid_scores[provider_id],
            provider_id,
        ),
    )[:K]

    rankings = {
        "Content baseline": content_ranking,
        "Hybrid 20/80": hybrid_ranking,
    }

    case_record = {
        "user_id": user_id,
        "target_provider_id": target_provider_id,
        "specialty": specialty,
    }

    for model_name, ranking in rankings.items():
        case_rankings[model_name].append(ranking)
        user_recommendations[model_name][user_id].update(ranking)

        diversity_value = intra_list_diversity(
            ranking,
            provider_by_id,
            DIVERSITY_FEATURES,
        )

        case_record[f"{model_name} Intra-list Diversity"] = diversity_value
        case_record[f"{model_name} Recommendation Count"] = len(ranking)

    case_records.append(case_record)
    evaluated_cases += 1

if evaluated_cases == 0:
    raise RuntimeError("No eligible diversity evaluation cases were processed.")

case_results = pd.DataFrame(case_records)
summary_rows = []
exposure_rows = []

for model_name in MODEL_NAMES:
    rankings = case_rankings[model_name]

    counts = exposure_counts(rankings, catalog_ids)
    diversity_values = case_results[
        f"{model_name} Intra-list Diversity"
    ].dropna()

    distinctiveness = user_level_distinctiveness(
        user_recommendations[model_name]
    )
    total_exposures = sum(counts.values())

    summary_rows.append({
        "Model": model_name,
        "Catalog Coverage": catalog_coverage(rankings, catalog_size),
        "Unique Providers Recommended": len({
            provider_id
            for ranking in rankings
            for provider_id in ranking
        }),
        "Total Recommendation Exposures": total_exposures,
        "Average Intra-list Diversity": (
            float(diversity_values.mean())
            if not diversity_values.empty
            else np.nan
        ),
        "Provider Exposure Gini": exposure_gini(counts),
        "Provider Exposure HHI": exposure_hhi(counts),
        "Top 5 Provider Exposure Share": top_provider_exposure_share(
            counts,
            top_n=5,
        ),
        "User-level Distinctiveness": distinctiveness,
        "Average Recommendation List Size": float(
            np.mean([len(ranking) for ranking in rankings])
        ),
    })

    for provider_id, count in counts.items():
        provider = provider_by_id[provider_id]
        exposure_rows.append({
            "Model": model_name,
            "provider_id": provider_id,
            "name": provider["name"],
            "specialty": provider["specialty"],
            "location": provider["location"],
            "consultation_type": provider["consultation_type"],
            "languages": provider["languages"],
            "availability_pattern": provider["availability_pattern"],
            "recommendation_exposures": count,
            "exposure_share": (
                count / total_exposures if total_exposures else 0.0
            ),
        })

summary = pd.DataFrame(summary_rows)
exposure_summary = pd.DataFrame(exposure_rows)

print("\nV2 DIVERSITY RESULTS")
print("--------------------")
print(summary.to_string(
    index=False,
    float_format=lambda value: f"{value:.4f}",
))

print("\nEVALUATION DETAILS")
print("------------------")
print("Evaluated cases:", evaluated_cases)
print("Evaluated users:", len(eligible_users))
print("Users excluded for fewer than two saves:",
      interactions["user_id"].nunique() - len(eligible_users))
print("Diversity features:", ", ".join(DIVERSITY_FEATURES))
print(
    "Note: experience and consultation fee are numeric attributes and "
    "are not included in this categorical diversity metric."
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

summary_path = OUTPUT_DIR / "recommendation_diversity_summary_v2.csv"
case_path = OUTPUT_DIR / "recommendation_diversity_cases_v2.csv"
exposure_path = OUTPUT_DIR / "recommendation_provider_exposure_v2.csv"

summary.to_csv(summary_path, index=False)
case_results.to_csv(case_path, index=False)
exposure_summary.to_csv(exposure_path, index=False)

print("\nSAVED V2 OUTPUTS")
print("----------------")
print(summary_path)
print(case_path)
print(exposure_path)
