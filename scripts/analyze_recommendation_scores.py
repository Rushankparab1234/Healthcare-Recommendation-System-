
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


DATA_DIR = ROOT / "data" / "synthetic"
OUTPUT_DIR = ROOT / "outputs"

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

score_records = []
case_records = []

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

    provider_by_id = {
        str(row["provider_id"]): row.to_dict()
        for _, row in providers.iterrows()
    }

    eligible_content = {
        provider_id: item
        for provider_id, item in content_by_id.items()
        if provider_id in provider_by_id
        and str(provider_by_id[provider_id]["specialty"]).casefold()
        == specialty.casefold()
    }

    eligible_collaborative = {
        provider_id: item
        for provider_id, item in collaborative_by_id.items()
        if provider_id in provider_by_id
        and str(provider_by_id[provider_id]["specialty"]).casefold()
        == specialty.casefold()
    }

    content_ids = set(eligible_content)
    collaborative_ids = set(eligible_collaborative)

    union_ids = content_ids | collaborative_ids

    case_records.append(
        {
            "user_id": user_id,
            "target_provider_id": target_provider_id,
            "specialty": specialty,
            "content_candidates": len(content_ids),
            "collaborative_candidates": len(collaborative_ids),
            "candidate_overlap": len(content_ids & collaborative_ids),
            "candidate_union": len(union_ids),
        }
    )

    # Store only scores actually returned by each model.
    for provider_id, item in eligible_content.items():
        score_records.append(
            {
                "model": "content",
                "user_id": user_id,
                "provider_id": provider_id,
                "score": float(item["content_score"]),
            }
        )

    for provider_id, item in eligible_collaborative.items():
        score_records.append(
            {
                "model": "collaborative",
                "user_id": user_id,
                "provider_id": provider_id,
                "score": float(item["collaborative_score"]),
            }
        )


scores = pd.DataFrame(score_records)
cases = pd.DataFrame(case_records)

if scores.empty:
    raise RuntimeError("No recommendation scores were collected.")

print("\nSCORE DISTRIBUTION")
print("------------------")

summary = (
    scores.groupby("model")["score"]
    .agg(
        count="count",
        minimum="min",
        maximum="max",
        mean="mean",
        median="median",
        std="std",
    )
)

print(
    summary.to_string(
        float_format=lambda value: f"{value:.4f}"
    )
)

print("\nSCORE PERCENTILES")
print("-----------------")

percentiles = (
    scores.groupby("model")["score"]
    .quantile([0.10, 0.25, 0.50, 0.75, 0.90])
    .unstack()
)

percentiles.columns = [
    "P10",
    "P25",
    "P50",
    "P75",
    "P90",
]

print(
    percentiles.to_string(
        float_format=lambda value: f"{value:.4f}"
    )
)

print("\nCANDIDATE OVERLAP")
print("-----------------")
print("Evaluation cases:", len(cases))
print("Average content candidates:", round(cases["content_candidates"].mean(), 2))
print(
    "Average collaborative candidates:",
    round(cases["collaborative_candidates"].mean(), 2),
)
print("Average candidate overlap:", round(cases["candidate_overlap"].mean(), 2))
print("Average candidate union:", round(cases["candidate_union"].mean(), 2))

print("\nCANDIDATE COUNTS")
print("----------------")
print(
    cases[
        [
            "content_candidates",
            "collaborative_candidates",
            "candidate_overlap",
            "candidate_union",
        ]
    ].describe().to_string()
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

score_path = OUTPUT_DIR / "recommendation_score_distributions.csv"
case_path = OUTPUT_DIR / "recommendation_candidate_overlap.csv"

scores.to_csv(score_path, index=False)
cases.to_csv(case_path, index=False)

print("\nSaved files:")
print(score_path)
print(case_path)
