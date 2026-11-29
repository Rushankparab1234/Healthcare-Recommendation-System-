"""
Corrected collaborative-filtering evaluation.

Reads the case-level output from:
    scripts/evaluate_collaborative_similarity_methods.py

It separates:
1. Positive-score target coverage across all evaluation cases.
2. Ranking quality across all cases, assigning zero relevance when the
   held-out target has no positive score.
3. Ranking quality conditional on the target receiving a positive score.
4. Positive candidate-list sizes.

Important:
The previous experiment retained zero-score candidates for deterministic
tie-breaking. This script does NOT treat a zero-score target as a successful
recommendation.

Run from the project root:
    python scripts/evaluate_collaborative_similarity_corrected.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "outputs" / "collaborative_similarity_experiment_cases.csv"
OUTPUT_DIR = ROOT / "outputs"

TOP_K = 5
EPSILON = 1e-12


def validate_columns(df: pd.DataFrame) -> None:
    required = {
        "case_id",
        "user_id",
        "target_provider_id",
        "target_specialty",
        "strategy",
        "target_score",
        "target_rank_full",
        "positive_score_candidate_count",
        "eligible_same_specialty_count",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Input is missing required columns: {sorted(missing)}\n"
            f"Available columns: {list(df.columns)}"
        )


def reciprocal_rank(rank: float) -> float:
    if pd.isna(rank) or rank > TOP_K:
        return 0.0
    return 1.0 / float(rank)


def ndcg_at_k(rank: float) -> float:
    if pd.isna(rank) or rank > TOP_K:
        return 0.0
    return 1.0 / np.log2(float(rank) + 1.0)


def evaluate_group(group: pd.DataFrame) -> dict:
    total_cases = len(group)
    positive_target = group["target_has_positive_score"]
    scoreable = group.loc[positive_target].copy()

    # The target's original full rank is also its rank among positive-score
    # candidates whenever its own score is positive: all positive scores sort
    # before all zero scores in the original ranking.
    all_case_ranks = group["positive_target_rank"]
    scoreable_ranks = scoreable["positive_target_rank"]

    found_in_top_k = positive_target & (all_case_ranks <= TOP_K)
    precision_all = found_in_top_k.sum() / (total_cases * TOP_K)
    recall_all = found_in_top_k.mean()
    ndcg_all = all_case_ranks.map(ndcg_at_k).mean()
    map_all = all_case_ranks.map(reciprocal_rank).mean()

    if len(scoreable):
        precision_scoreable = (
            (scoreable_ranks <= TOP_K).sum() / (len(scoreable) * TOP_K)
        )
        recall_scoreable = (scoreable_ranks <= TOP_K).mean()
        ndcg_scoreable = scoreable_ranks.map(ndcg_at_k).mean()
        map_scoreable = scoreable_ranks.map(reciprocal_rank).mean()
        mean_rank_scoreable = scoreable_ranks.mean()
    else:
        precision_scoreable = np.nan
        recall_scoreable = np.nan
        ndcg_scoreable = np.nan
        map_scoreable = np.nan
        mean_rank_scoreable = np.nan

    positive_counts = group["positive_score_candidate_count"]
    return {
        "evaluation_cases": total_cases,
        "positive_target_cases": int(positive_target.sum()),
        "positive_target_coverage": float(positive_target.mean()),
        "zero_score_target_cases": int((~positive_target).sum()),
        "precision_at_5_all_cases": float(precision_all),
        "recall_at_5_all_cases": float(recall_all),
        "ndcg_at_5_all_cases": float(ndcg_all),
        "map_at_5_all_cases": float(map_all),
        "precision_at_5_scoreable_cases": float(precision_scoreable)
        if pd.notna(precision_scoreable) else np.nan,
        "recall_at_5_scoreable_cases": float(recall_scoreable)
        if pd.notna(recall_scoreable) else np.nan,
        "ndcg_at_5_scoreable_cases": float(ndcg_scoreable)
        if pd.notna(ndcg_scoreable) else np.nan,
        "map_at_5_scoreable_cases": float(map_scoreable)
        if pd.notna(map_scoreable) else np.nan,
        "mean_target_rank_scoreable_cases": float(mean_rank_scoreable)
        if pd.notna(mean_rank_scoreable) else np.nan,
        "mean_positive_candidates": float(positive_counts.mean()),
        "median_positive_candidates": float(positive_counts.median()),
        "mean_returned_positive_candidates_at_5": float(
            np.minimum(positive_counts, TOP_K).mean()
        ),
    }


def summarize(data: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in data.groupby(group_columns, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_columns, keys))
        row.update(evaluate_group(group))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Could not find input file:\n{INPUT_PATH}\n\n"
            "Run evaluate_collaborative_similarity_methods.py first."
        )

    raw = pd.read_csv(INPUT_PATH)
    validate_columns(raw)

    data = raw.copy()
    data["user_id"] = data["user_id"].astype(str)
    data["case_id"] = data["case_id"].astype(str)
    data["strategy"] = data["strategy"].astype(str).str.strip()
    for column in [
        "target_score",
        "target_rank_full",
        "positive_score_candidate_count",
        "eligible_same_specialty_count",
    ]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data[[
        "target_score",
        "positive_score_candidate_count",
        "eligible_same_specialty_count",
    ]].isna().any().any():
        raise ValueError("Score and candidate-count columns contain missing/non-numeric values.")

    duplicate = data.duplicated(["case_id", "strategy"], keep=False)
    if duplicate.any():
        raise ValueError(
            "Duplicate case_id/strategy rows found:\n"
            + data.loc[duplicate, ["case_id", "strategy"]].head(10).to_string(index=False)
        )

    cases_per_strategy = data.groupby("strategy")["case_id"].nunique()
    if cases_per_strategy.nunique() != 1:
        raise ValueError(
            "Strategies do not have the same number of evaluation cases:\n"
            + cases_per_strategy.to_string()
        )

    # A target is scoreable only if the method gives it a genuinely positive score.
    data["target_has_positive_score"] = data["target_score"] > EPSILON
    data["zero_score_target"] = ~data["target_has_positive_score"]

    # Preserve rank only for positive-score targets. A zero-score target is
    # treated as not recommended, regardless of its arbitrary tie-break rank.
    data["positive_target_rank"] = data["target_rank_full"].where(
        data["target_has_positive_score"], np.nan
    )

    summary = summarize(data, ["strategy"])
    by_specialty = summarize(data, ["strategy", "target_specialty"])

    # Per-case diagnostics make the coverage/ranking distinction inspectable.
    diagnostics = data[[
        "case_id",
        "user_id",
        "target_provider_id",
        "target_specialty",
        "strategy",
        "target_score",
        "target_has_positive_score",
        "target_rank_full",
        "positive_target_rank",
        "positive_score_candidate_count",
        "eligible_same_specialty_count",
    ]].copy()
    diagnostics["zero_score_target"] = ~diagnostics["target_has_positive_score"]
    diagnostics["returned_positive_candidates_at_5"] = np.minimum(
        diagnostics["positive_score_candidate_count"], TOP_K
    )

    coverage_by_strategy = data.groupby("strategy", as_index=False).agg(
        evaluation_cases=("case_id", "nunique"),
        positive_target_cases=("target_has_positive_score", "sum"),
        zero_score_target_cases=("zero_score_target", "sum"),
        mean_positive_candidates=("positive_score_candidate_count", "mean"),
    )
    coverage_by_strategy["positive_target_coverage"] = (
        coverage_by_strategy["positive_target_cases"]
        / coverage_by_strategy["evaluation_cases"]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "collaborative_similarity_corrected_summary.csv": summary,
        "collaborative_similarity_corrected_cases.csv": diagnostics,
        "collaborative_similarity_corrected_by_specialty.csv": by_specialty,
        "collaborative_similarity_corrected_coverage.csv": coverage_by_strategy,
    }
    for filename, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)

    display_columns = [
        "strategy",
        "positive_target_cases",
        "positive_target_coverage",
        "ndcg_at_5_all_cases",
        "map_at_5_all_cases",
        "ndcg_at_5_scoreable_cases",
        "map_at_5_scoreable_cases",
        "mean_target_rank_scoreable_cases",
        "mean_positive_candidates",
    ]

    print("\nCORRECTED COLLABORATIVE-FILTERING EVALUATION")
    print("=" * 68)
    print(f"Input rows: {len(data)}")
    print(f"Evaluation cases per strategy: {cases_per_strategy.iloc[0]}")
    print(f"Strategies: {data['strategy'].nunique()}")
    print(f"Top K: {TOP_K}")
    print("\nCorrected method comparison:")
    print(summary[display_columns].to_string(
        index=False, float_format=lambda value: f"{value:.4f}"
    ))

    print("\nCoverage interpretation:")
    print(coverage_by_strategy.to_string(
        index=False, float_format=lambda value: f"{value:.4f}"
    ))

    print("\nImportant:")
    print("- Zero-score targets are NOT counted as successful recommendations.")
    print("- All-case NDCG/MAP assign zero relevance when target score is zero.")
    print("- Scoreable-case NDCG/MAP are conditional on a positive target score.")
    print("- Positive-target rank is retained from the original ranking because")
    print("  every positive-score candidate sorts ahead of zero-score candidates.")
    print("- Candidate-list sizes are reported separately from ranking quality.")
    print("- Results are exploratory and based on a small synthetic dataset.")

    print("\nSaved outputs:")
    for filename in outputs:
        print(OUTPUT_DIR / filename)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
