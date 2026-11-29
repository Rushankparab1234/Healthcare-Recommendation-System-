
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.recommendation.content_based import (
    ContentBasedRecommender,
)


def main():
    providers_path = ROOT / "data" / "synthetic" / "providers_v2.csv"
    interactions_path = ROOT / "data" / "synthetic" / "interactions.csv"

    providers = pd.read_csv(providers_path)
    interactions = pd.read_csv(interactions_path)

    print("\nDATASET INFORMATION")
    print("-------------------")
    print("Providers:", len(providers))
    print("Interactions:", len(interactions))
    print("Specialties:", providers["specialty"].nunique())
    print("Columns:", list(providers.columns))

    model = ContentBasedRecommender()
    model.fit(providers)

    print("\nMODEL INFORMATION")
    print("-----------------")
    print("Active categorical fields:", model.active_categorical_fields)
    print("Active numeric fields:", model.active_numeric_fields)
    print("Feature count:", len(model.vectorizer.get_feature_names_out()))

    test_cases = [
        {
            "name": "Cardiology recommendations",
            "preferences": {
                "specialty": "Cardiology",
                "location": "Pune",
                "consultation_type": "video",
            },
        },
        {
            "name": "Language preference",
            "preferences": {
                "specialty": "Cardiology",
                "languages": ["English", "Marathi"],
            },
        },
        {
            "name": "Minimum experience filter",
            "preferences": {
                "specialty": "Cardiology",
                "min_experience_years": 5,
            },
        },
        {
            "name": "Maximum consultation fee filter",
            "preferences": {
                "specialty": "Cardiology",
                "max_consultation_fee_inr": 1000,
            },
        },
        {
            "name": "Combined constraints",
            "preferences": {
                "specialty": "Cardiology",
                "location": "Pune",
                "consultation_type": "video",
                "languages": ["English", "Marathi"],
                "min_experience_years": 5,
                "max_consultation_fee_inr": 1000,
            },
        },
    ]

    test_user = "new-synthetic-user"

    for case in test_cases:
        print(f"\n{case['name'].upper()}")
        print("-" * len(case["name"]))

        recommendations = model.recommend(
            user_id=test_user,
            interactions=interactions,
            top_k=5,
            **case["preferences"],
        )

        if not recommendations:
            print("No eligible recommendations found.")
            continue

        for rank, result in enumerate(recommendations, start=1):
            provider = result["provider"]

            print(f"\nRank: {rank}")
            print("Provider:", provider["name"])
            print("Specialty:", provider["specialty"])
            print("Location:", provider["location"])
            print("Consultation:", provider["consultation_type"])
            print("Languages:", provider["languages"])
            print("Experience:", provider["experience_years"])
            print("Fee:", provider["consultation_fee_inr"])
            print("Score:", round(result["content_score"], 4))
            print("Matched attributes:", result["matched_attributes"])

            assert (
                str(provider["specialty"]).strip().casefold()
                == str(case["preferences"]["specialty"]).strip().casefold()
            )

            if "min_experience_years" in case["preferences"]:
                assert (
                    provider["experience_years"]
                    >= case["preferences"]["min_experience_years"]
                )

            if "max_consultation_fee_inr" in case["preferences"]:
                assert (
                    provider["consultation_fee_inr"]
                    <= case["preferences"]["max_consultation_fee_inr"]
                )

    print("\nSMOKE TEST COMPLETED")


if __name__ == "__main__":
    main()
