"""
Paired user-level bootstrap: item overlap vs item cosine.

Input:
    outputs/collaborative_similarity_corrected_cases.csv

Compares the two methods on identical leave-one-save-out cases:
- all-case NDCG@5 and MAP@5 (zero-score target receives zero credit)
- positive-target coverage
- target rank among cases where both methods have positive target scores

Users are resampled as clusters to preserve repeated cases per user.

Run from project root:
    python scripts/evaluate_overlap_vs_cosine_bootstrap.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "outputs" / "collaborative_similarity_corrected_cases.csv"
OUTPUT_DIR = ROOT / "outputs"

N_BOOTSTRAP = 10_000
RANDOM_SEED = 42
ALPHA = 0.05
BASELINE = "item_cosine_mean"
CANDIDATE = "item_overlap_mean"


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Missing input file:\n{INPUT_PATH}\nRun evaluate_collaborative_similarity_corrected.py first."
        )

    df = pd.read_csv(INPUT_PATH)
    required = {
        "case_id",
        "user_id",
        "strategy",
        "target_score",
        "positive_target_rank",
        "target_has_positive_score",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df["strategy"] = df["strategy"].astype(str).str.strip()
    df["user_id"] = df["user_id"].astype(str)
    df["case_id"] = df["case_id"].astype(str)

    selected = df[df["strategy"].isin([BASELINE, CANDIDATE])].copy()
    if set(selected["strategy"].unique()) != {BASELINE, CANDIDATE}:
        raise ValueError(f"Expected {BASELINE} and {CANDIDATE} in input.")

    if selected.duplicated(["case_id", "strategy"]).any():
        raise ValueError("Duplicate case_id/strategy rows found.")

    selected["target_score"] = pd.to_numeric(selected["target_score"], errors="coerce")
    selected["positive_target_rank"] = pd.to_numeric(selected["positive_target_rank"], errors="coerce")
    selected["target_has_positive_score"] = (
        selected["target_has_positive_score"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )
    if selected["target_has_positive_score"].isna().any():
        raise ValueError("Could not parse target_has_positive_score values.")

    metric_columns = ["target_score", "positive_target_rank", "target_has_positive_score"]
    wide = selected.pivot(index=["user_id", "case_id"], columns="strategy", values=metric_columns)

    required_pairs = [
        ("target_score", BASELINE),
        ("target_score", CANDIDATE),
        ("positive_target_rank", BASELINE),
        ("positive_target_rank", CANDIDATE),
        ("target_has_positive_score", BASELINE),
        ("target_has_positive_score", CANDIDATE),
    ]
    if any(column not in wide.columns for column in required_pairs):
        raise ValueError("Mean/candidate pairs are incomplete.")

    paired = wide.reset_index()
    paired.columns = [
        "_".join(str(part) for part in col if part != "") if isinstance(col, tuple) else str(col)
        for col in paired.columns
    ]

    # Re-name fields into concise columns.
    paired = paired.rename(
        columns={
            f"target_score_{BASELINE}": "cosine_score",
            f"target_score_{CANDIDATE}": "overlap_score",
            f"positive_target_rank_{BASELINE}": "cosine_rank",
            f"positive_target_rank_{CANDIDATE}": "overlap_rank",
            f"target_has_positive_score_{BASELINE}": "cosine_positive",
            f"target_has_positive_score_{CANDIDATE}": "overlap_positive",
        }
    )

    if not (paired["cosine_positive"] == paired["overlap_positive"]).all():
        raise ValueError(
            "Positive-target coverage differs between cosine and overlap. "
            "This script expects paired rank comparisons to use common positive cases."
        )

    paired["cosine_ndcg"] = paired["cosine_rank"].map(
        lambda rank: 1 / np.log2(rank + 1) if pd.notna(rank) and rank <= 5 else 0.0
    )
    paired["overlap_ndcg"] = paired["overlap_rank"].map(
        lambda rank: 1 / np.log2(rank + 1) if pd.notna(rank) and rank <= 5 else 0.0
    )
    paired["cosine_map"] = paired["cosine_rank"].map(lambda rank: 1 / rank if pd.notna(rank) and rank <= 5 else 0.0)
    paired["overlap_map"] = paired["overlap_rank"].map(lambda rank: 1 / rank if pd.notna(rank) and rank <= 5 else 0.0)

    paired["ndcg_delta"] = paired["overlap_ndcg"] - paired["cosine_ndcg"]
    paired["map_delta"] = paired["overlap_map"] - paired["cosine_map"]
    paired["coverage_delta"] = paired["overlap_positive"].astype(int) - paired["cosine_positive"].astype(int)

    common_positive = paired["cosine_positive"] & paired["overlap_positive"]
    paired["rank_improvement"] = np.where(
        common_positive,
        paired["cosine_rank"] - paired["overlap_rank"],
        np.nan,
    )

    user_effects = paired.groupby("user_id", as_index=False).agg(
        cases=("case_id", "count"),
        ndcg_delta=("ndcg_delta", "mean"),
        map_delta=("map_delta", "mean"),
        coverage_delta=("coverage_delta", "mean"),
        rank_improvement=("rank_improvement", "mean"),
        common_positive_cases=("rank_improvement", "count"),
    )

    user_ids = user_effects["user_id"].to_numpy()
    user_cases = {user_id: paired.loc[paired["user_id"] == user_id] for user_id in user_ids}
    rng = np.random.default_rng(RANDOM_SEED)

    metrics = {
        "ndcg_delta": "NDCG@5 improvement (overlap minus cosine; all cases)",
        "map_delta": "MAP@5 improvement (overlap minus cosine; all cases)",
        "coverage_delta": "Positive-target coverage change (overlap minus cosine)",
        "rank_improvement": "Target-rank improvement (cosine rank minus overlap rank; common positive cases)",
    }

    bootstrap_rows = []
    for replicate in range(1, N_BOOTSTRAP + 1):
        sampled_users = rng.choice(user_ids, size=len(user_ids), replace=True)
        sample = pd.concat(
            [user_cases[user_id] for user_id in sampled_users],
            ignore_index=True,
        )
        row = {"replicate": replicate}
        for metric in metrics:
            values = sample[metric].dropna()
            row[metric] = float(values.mean()) if len(values) else np.nan
        bootstrap_rows.append(row)

    bootstrap = pd.DataFrame(bootstrap_rows)

    summary_rows = []
    for metric, description in metrics.items():
        distribution = bootstrap[metric].dropna()
        observed = float(paired[metric].mean())
        lower = float(distribution.quantile(ALPHA / 2))
        upper = float(distribution.quantile(1 - ALPHA / 2))
        summary_rows.append(
            {
                "metric": metric,
                "description": description,
                "observed_difference_favoring_overlap": observed,
                "ci_95_lower": lower,
                "ci_95_upper": upper,
                "bootstrap_probability_difference_gt_zero": float((distribution > 0).mean()),
                "bootstrap_replicates": len(distribution),
                "interpretation": (
                    "CI entirely above zero: evidence favors overlap in this sample"
                    if lower > 0
                    else "CI entirely below zero: evidence favors cosine in this sample"
                    if upper < 0
                    else "CI crosses zero: no clear evidence of a difference"
                ),
            }
        )

    summary = pd.DataFrame(summary_rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "overlap_vs_cosine_bootstrap_summary.csv": summary,
        "overlap_vs_cosine_user_effects.csv": user_effects,
        "overlap_vs_cosine_bootstrap_distribution.csv": bootstrap,
        "overlap_vs_cosine_paired_cases.csv": paired,
    }
    for filename, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)

    print("\nPAIRED USER-LEVEL BOOTSTRAP: OVERLAP VS COSINE")
    print("=" * 66)
    print(f"Paired cases: {len(paired)}")
    print(f"Users (bootstrap clusters): {len(user_ids)}")
    print(f"Cases where both methods give positive target scores: {int(common_positive.sum())}")
    print(f"Bootstrap resamples: {N_BOOTSTRAP}")
    print(f"Random seed: {RANDOM_SEED}")
    print("\nObserved differences and 95% cluster-bootstrap intervals:")
    print(
        summary[
            [
                "metric",
                "observed_difference_favoring_overlap",
                "ci_95_lower",
                "ci_95_upper",
                "bootstrap_probability_difference_gt_zero",
                "interpretation",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )

    print("\nUser-level direction counts:")
    print(f"Overlap improves NDCG for {(user_effects['ndcg_delta'] > 0).sum()} users")
    print(f"Cosine improves NDCG for {(user_effects['ndcg_delta'] < 0).sum()} users")
    print(f"NDCG tie for {(user_effects['ndcg_delta'] == 0).sum()} users")
    print("\nSaved outputs:")
    for filename in outputs:
        print(OUTPUT_DIR / filename)

    print("\nNotes:")
    print("- NDCG/MAP use all 91 cases; a zero-score target receives zero credit.")
    print("- Target-rank comparison is conditional on both methods scoring the target positively.")
    print("- Users are resampled as clusters to preserve repeated cases per user.")
    print("- This is exploratory evidence from a small synthetic dataset, not clinical evidence.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
