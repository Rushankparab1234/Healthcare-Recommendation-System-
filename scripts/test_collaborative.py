
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.recommendation.collaborative import (
    CollaborativeFilteringRecommender,
)


DATA_DIR = ROOT / "data" / "synthetic"

providers = pd.read_csv(DATA_DIR / "providers.csv")
interactions = pd.read_csv(DATA_DIR / "interactions.csv")

model = CollaborativeFilteringRecommender()
model.fit(providers, interactions)

print("\nMODEL INFORMATION")
print("-----------------")
print("Providers:", len(providers))
print("Users:", model.user_item_matrix.shape[0])
print("Interaction matrix:", model.user_item_matrix.shape)
print(
    "Positive saves:",
    int(model.user_item_matrix.values.sum()),
)

user_id = model.user_item_matrix.index[0]

print("\nSAVED PROVIDERS")
print("---------------")
saved_ids = model._get_saved_provider_ids(user_id)
print(saved_ids)

print("\nCOLLABORATIVE RECOMMENDATIONS")
print("-----------------------------")

results = model.recommend(user_id, top_k=5)

if not results:
    print("No collaborative recommendations available.")
else:
    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print("Provider:", result["provider"]["name"])
        print("Provider ID:", result["provider_id"])
        print("Score:", result["collaborative_score"])
        print("Reasons:", result["matched_attributes"])

print("\nSIMILAR PROVIDERS")
print("-----------------")

if saved_ids:
    similar = model.similar_providers(saved_ids[0], top_k=5)

    for item in similar:
        print(
            item["provider"]["name"],
            "| Similarity:",
            item["similarity_score"],
        )
