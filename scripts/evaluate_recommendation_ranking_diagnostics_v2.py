import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.recommendation.content_based import ContentBasedRecommender
from ai_engine.recommendation.collaborative import CollaborativeFilteringRecommender

DATA_DIR = ROOT / "data" / "synthetic"
OUTPUT_DIR = ROOT / "outputs"
PROVIDER_FILE = "providers_v2.csv"
K = 5
CONTENT_WEIGHT = 0.20
COLLABORATIVE_WEIGHT = 0.80


def spearman_rank_correlation(content_ranking, hybrid_ranking):
    """Spearman correlation over the union of provider rankings."""
    union_ids = list(dict.fromkeys(content_ranking + hybrid_ranking))
    if len(union_ids) < 2:
        return np.nan

    content_positions = {
        provider_id: rank
        for rank, provider_id in enumerate(content_ranking, start=1)
    }
    hybrid_positions = {
        provider_id: rank
        for rank, provider_id in enumerate(hybrid_ranking, start=1)
    }
    bottom_rank = max(len(content_ranking), len(hybrid_ranking)) + 1

    x = pd.Series([
        content_positions.get(provider_id, bottom_rank)
        for provider_id in union_ids
    ]).rank(method="average").to_numpy()
    y = pd.Series([
        hybrid_positions.get(provider_id, bottom_rank)
        for provider_id in union_ids
    ]).rank(method="average").to_numpy()

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


providers = pd.read_csv(DATA_DIR / PROVIDER_FILE)
interactions = pd.read_csv(DATA_DIR / "interactions.csv")

required_provider = {"provider_id", "name", "specialty"}
required_interaction = {"user_id", "provider_id", "interaction"}

if not required_provider.issubset(providers.columns):
    raise ValueError(
        f"Missing provider columns: {sorted(required_provider - set(providers.columns))}"
    )
if not required_interaction.issubset(interactions.columns):
    raise ValueError(
        f"Missing interaction columns: {sorted(required_interaction - set(interactions.columns))}"
    )

providers["provider_id"] = providers["provider_id"].astype(str)
interactions["provider_id"] = interactions["provider_id"].astype(str)
interactions["user_id"] = interactions["user_id"].astype(str)
interactions["interaction"] = (
    interactions["interaction"].astype(str).str.strip().str.casefold()
)

if providers["provider_id"].duplicated().any():
    raise ValueError("Duplicate provider IDs found.")

unknown_ids = set(interactions["provider_id"]) - set(providers["provider_id"])
if unknown_ids:
    raise ValueError(f"Unknown provider IDs in interactions: {sorted(unknown_ids)}")

provider_by_id = providers.set_index("provider_id").to_dict("index")
saved = interactions[interactions["interaction"] == "save"].copy()
save_counts = saved["user_id"].value_counts()
eligible_users = set(save_counts[save_counts >= 2].index)
test_cases = saved[saved["user_id"].isin(eligible_users)]

case_rows = []
contribution_rows = []

print("\\nV2 HYBRID RANKING DIAGNOSTICS")
print("-----------------------------")
print("Provider dataset:", PROVIDER_FILE)
print("Providers:", len(providers))
print("Eligible users:", len(eligible_users))
print("Held-out saves:", len(test_cases))
print("Cutoff K:", K)
print("Hybrid weights:", CONTENT_WEIGHT, "/", COLLABORATIVE_WEIGHT)

for heldout_index, heldout in test_cases.iterrows():
    user_id = heldout["user_id"]
    target_provider_id = heldout["provider_id"]
    target_provider = provider_by_id.get(target_provider_id)
    if target_provider is None:
        continue

    # Only specialty from the held-out provider is used as the request filter.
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

    content_by_id = {
        pid: item for pid, item in content_by_id.items()
        if pid in provider_by_id
        and str(provider_by_id[pid]["specialty"]).casefold() == specialty.casefold()
    }
    collaborative_by_id = {
        pid: item for pid, item in collaborative_by_id.items()
        if pid in provider_by_id
        and str(provider_by_id[pid]["specialty"]).casefold() == specialty.casefold()
    }

    content_scores = {
        pid: float(item["content_score"])
        for pid, item in content_by_id.items()
    }
    collaborative_scores = {
        pid: float(item["collaborative_score"])
        for pid, item in collaborative_by_id.items()
    }

    content_ranking = sorted(
        content_scores,
        key=lambda pid: (-content_scores[pid], pid),
    )

    # Same raw weighted score-fusion logic as the v2 weight experiment.
    candidate_ids = set(content_scores) | set(collaborative_scores)
    hybrid_scores = {
        pid: (
            CONTENT_WEIGHT * content_scores.get(pid, 0.0)
            + COLLABORATIVE_WEIGHT * collaborative_scores.get(pid, 0.0)
        )
        for pid in candidate_ids
    }
    hybrid_ranking = sorted(
        hybrid_scores,
        key=lambda pid: (-hybrid_scores[pid], pid),
    )

    content_top = content_ranking[:K]
    hybrid_top = hybrid_ranking[:K]
    content_top_set = set(content_top)
    hybrid_top_set = set(hybrid_top)
    overlap = content_top_set & hybrid_top_set
    top_union = content_top_set | hybrid_top_set

    content_only = set(content_scores) - set(collaborative_scores)
    collaborative_only = set(collaborative_scores) - set(content_scores)
    shared = set(content_scores) & set(collaborative_scores)

    weighted_content_sum = float(
        sum(CONTENT_WEIGHT * score for score in content_scores.values())
    )
    weighted_collaborative_sum = float(
        sum(
            COLLABORATIVE_WEIGHT * score
            for score in collaborative_scores.values()
        )
    )
    weighted_total = weighted_content_sum + weighted_collaborative_sum

    content_target_rank = (
        content_ranking.index(target_provider_id) + 1
        if target_provider_id in content_ranking else np.nan
    )
    hybrid_target_rank = (
        hybrid_ranking.index(target_provider_id) + 1
        if target_provider_id in hybrid_ranking else np.nan
    )

    row = {
        "user_id": user_id,
        "target_provider_id": target_provider_id,
        "specialty": specialty,
        "content_candidate_count": len(content_scores),
        "collaborative_candidate_count": len(collaborative_scores),
        "shared_candidate_count": len(shared),
        "content_only_candidate_count": len(content_only),
        "collaborative_only_candidate_count": len(collaborative_only),
        "candidate_union_count": len(candidate_ids),
        "content_top5_ids": "|".join(content_top),
        "hybrid_top5_ids": "|".join(hybrid_top),
        "top5_overlap_count": len(overlap),
        "top5_overlap_rate": len(overlap) / K if K else np.nan,
        "top5_jaccard": len(overlap) / len(top_union) if top_union else np.nan,
        "top5_set_identical": content_top_set == hybrid_top_set,
        "top5_order_identical": content_top == hybrid_top,
        "full_ranking_spearman": spearman_rank_correlation(
            content_ranking, hybrid_ranking
        ),
        "target_rank_content": content_target_rank,
        "target_rank_hybrid": hybrid_target_rank,
        "weighted_content_score_sum": weighted_content_sum,
        "weighted_collaborative_score_sum": weighted_collaborative_sum,
        "weighted_content_score_share": (
            weighted_content_sum / weighted_total if weighted_total > 0 else np.nan
        ),
        "weighted_collaborative_score_share": (
            weighted_collaborative_sum / weighted_total if weighted_total > 0 else np.nan
        ),
    }
    case_rows.append(row)

    contribution_rows.append({
        "user_id": user_id,
        "target_provider_id": target_provider_id,
        "weighted_content_score_sum": weighted_content_sum,
        "weighted_collaborative_score_sum": weighted_collaborative_sum,
        "weighted_content_score_share": row["weighted_content_score_share"],
        "weighted_collaborative_score_share": row["weighted_collaborative_score_share"],
        "content_candidate_count": len(content_scores),
        "collaborative_candidate_count": len(collaborative_scores),
        "shared_candidate_count": len(shared),
        "content_only_candidate_count": len(content_only),
        "collaborative_only_candidate_count": len(collaborative_only),
    })

if not case_rows:
    raise RuntimeError("No eligible ranking diagnostic cases were processed.")

cases = pd.DataFrame(case_rows)
contributions = pd.DataFrame(contribution_rows)

summary = pd.DataFrame([{
    "Evaluated Cases": len(cases),
    "Evaluated Users": len(eligible_users),
    "Mean Top5 Overlap Count": cases["top5_overlap_count"].mean(),
    "Mean Top5 Overlap Rate": cases["top5_overlap_rate"].mean(),
    "Mean Top5 Jaccard": cases["top5_jaccard"].mean(),
    "Cases With Identical Top5 Set": int(cases["top5_set_identical"].sum()),
    "Cases With Identical Ordered Top5": int(cases["top5_order_identical"].sum()),
    "Mean Full Ranking Spearman": cases["full_ranking_spearman"].mean(),
    "Mean Content Candidate Count": cases["content_candidate_count"].mean(),
    "Mean Collaborative Candidate Count": cases["collaborative_candidate_count"].mean(),
    "Mean Shared Candidate Count": cases["shared_candidate_count"].mean(),
    "Mean Content-only Candidate Count": cases["content_only_candidate_count"].mean(),
    "Mean Collaborative-only Candidate Count": cases["collaborative_only_candidate_count"].mean(),
    "Cases With Collaborative-only Candidates": int(
        (cases["collaborative_only_candidate_count"] > 0).sum()
    ),
    "Mean Weighted Content Score Share": contributions[
        "weighted_content_score_share"
    ].mean(),
    "Mean Weighted Collaborative Score Share": contributions[
        "weighted_collaborative_score_share"
    ].mean(),
    "Mean Content Target Rank": cases["target_rank_content"].mean(),
    "Mean Hybrid Target Rank": cases["target_rank_hybrid"].mean(),
}])

print("\\nRANKING DIAGNOSTIC SUMMARY")
print("--------------------------")
print(summary.to_string(
    index=False,
    float_format=lambda value: f"{value:.4f}",
))

print("\\nINTERPRETATION")
print("--------------")
print("Top-5 overlap rate = shared top-5 providers divided by K.")
print("Identical ordered top-5 means both membership and order match.")
print("Collaborative-only candidates are absent from the content candidate set.")
print(
    "Score contribution shares are descriptive sums over candidate scores, "
    "not calibrated probabilities."
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
summary_path = OUTPUT_DIR / "recommendation_ranking_diagnostics_summary_v2.csv"
case_path = OUTPUT_DIR / "recommendation_ranking_diagnostics_cases_v2.csv"
contribution_path = OUTPUT_DIR / "recommendation_score_contributions_v2.csv"

summary.to_csv(summary_path, index=False)
cases.to_csv(case_path, index=False)
contributions.to_csv(contribution_path, index=False)

print("\\nSAVED V2 DIAGNOSTIC OUTPUTS")
print("---------------------------")
print(summary_path)
print(case_path)
print(contribution_path)
