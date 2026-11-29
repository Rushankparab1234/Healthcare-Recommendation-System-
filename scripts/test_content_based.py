
from pathlib import Path

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from ai_engine.recommendation.content_based import (
    ContentBasedRecommender,
)


ROOT = Path(__file__).resolve().parents[1]

providers = pd.read_csv(
    ROOT / "data" / "synthetic" / "providers.csv"
)

interactions = pd.read_csv(
    ROOT / "data" / "synthetic" / "interactions.csv"
)

model = ContentBasedRecommender()

model.fit(providers)

print("\nMODEL INFORMATION")
print("-----------------")
print("Providers:", len(providers))
print("Feature names:", model.vectorizer.get_feature_names_out())

print("\nSIMILAR PROVIDERS")
print("-----------------")

example_provider = providers.iloc[0]["provider_id"]

similar = model.similar_providers(
    provider_id=example_provider,
    top_k=5,
)

for result in similar:
    print(
        result["provider"]["name"],
        "| Similarity:",
        result["similarity"],
    )

print("\nPERSONALIZED RECOMMENDATIONS")
print("----------------------------")

example_user = interactions.iloc[0]["user_id"]

recommendations = model.recommend(
    user_id=example_user,
    interactions=interactions,
    specialty="Cardiology",
    location="Mumbai",
    consultation_type="video",
    top_k=5,
)

for index, result in enumerate(recommendations, start=1):
    print(f"\nRank: {index}")
    print("Provider:", result["provider"]["name"])
    print("Score:", result["content_score"])
    print("History similarity:", result["history_similarity"])
    print("Query similarity:", result["query_similarity"])
    print("Reasons:", result["matched_attributes"])
