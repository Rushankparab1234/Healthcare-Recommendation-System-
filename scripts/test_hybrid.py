
import sys
from pathlib import Path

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
from ai_engine.recommendation.hybrid_recommender import HybridRecommender


DATA_DIR = ROOT / "data" / "synthetic"

providers = pd.read_csv(DATA_DIR / "providers.csv")
interactions = pd.read_csv(DATA_DIR / "interactions.csv")

content_model = ContentBasedRecommender()
content_model.fit(providers)

collaborative_model = CollaborativeFilteringRecommender()
collaborative_model.fit(providers, interactions)

hybrid_model = HybridRecommender(
    content_recommender=content_model,
    collaborative_recommender=collaborative_model,
    content_weight=0.60,
    collaborative_weight=0.40,
)

user_id = "synthetic-user-001"

specialty = "Cardiology"
location = "Mumbai"
consultation_type = "video"

results = hybrid_model.recommend(
    user_id=user_id,
    interactions=interactions,
    specialty=specialty,
    location=location,
    consultation_type=consultation_type,
    top_k=5,
)

print("\nHYBRID RECOMMENDATION RESULTS")
print("-----------------------------")
print("User:", user_id)
print("Selected specialty:", specialty)
print("Selected location:", location)
print("Consultation type:", consultation_type)

for rank, item in enumerate(results, start=1):
    print(f"\nRank: {rank}")
    print("Provider:", item["provider"]["name"])
    print("Specialty:", item["provider"]["specialty"])
    print("Content score:", item["content_score"])
    print("Collaborative score:", item["collaborative_score"])
    print("Hybrid score:", item["hybrid_score"])
    print("Explanation:", item["explanation"])

# Verify the hard specialty constraint.
assert all(
    item["provider"]["specialty"].casefold() == specialty.casefold()
    for item in results
)

print("\nSPECIALTY VALIDATION: PASSED")
