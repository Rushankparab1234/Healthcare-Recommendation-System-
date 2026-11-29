"""
Paired user-level bootstrap comparison: collaborative mean vs max aggregation.

Input:
    outputs/collaborative_aggregation_specialty_cases.csv

Outputs:
    outputs/collaborative_aggregation_significance_summary.csv
    outputs/collaborative_aggregation_significance_user_effects.csv
    outputs/collaborative_aggregation_significance_bootstrap.csv

Run from the project root:
    python scripts/evaluate_collaborative_aggregation_significance.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "outputs" / "collaborative_aggregation_specialty_cases.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

N_BOOTSTRAP = 10_000
RANDOM_SEED = 42
CONFIDENCE_LEVEL = 0.95

STRATEGY_ALIASES = {
    "mean": "mean",
    "max": "max",
}

COLUMN_ALIASES = {
    "user": ["user_id", "user", "uid"],
    "case": ["case_id", "evaluation_case_id", "fold_id", "case"],
    "strategy": ["strategy", "aggregation", "aggregation_method"],
    "ndcg": ["ndcg_at_k", "ndcg@5", "ndcg_at_5", "ndcg", "ndcg_5"],
    "map": ["map_at_k", "map@5", "map_at_5", "map", "map_5"],
    "found": ["target_found", "target_found_flag", "found_target", "hit"],
    "rank": ["target_rank_full", "rank_full", "target_rank", "target_rank_at_5", "target_position", "rank"],
}


def resolve_column(df: pd.DataFrame, logical_name: str) -> str:
    """Find a supported column name, ignoring case and surrounding spaces."""
    normalized = {str(column).strip().lower(): column for column in df.columns}
    for candidate in COLUMN_ALIASES[logical_name]:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]
    raise ValueError(
        f"Could not identify the '{logical_name}' column. "
        f"Accepted names: {COLUMN_ALIASES[logical_name]}. "
        f"Found columns: {list(df.columns)}"
    )


def to_numeric(series: pd.Series, column_name: str) -> pd.Series:
    converted = pd.to_numeric(series, errors="coerce")
    invalid = series.notna() & converted.isna()
    if invalid.any():
        examples = series[invalid].astype(str).head(5).tolist()
        raise ValueError(f"Column '{column_name}' contains non-numeric values, e.g. {examples}")
    return converted


def normalize_found(series: pd.Series) -> pd.Series:
    """Convert common boolean/0-1 representations into integer flags."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    text = series.astype(str).str.strip().str.lower()
    mapping = {
        "true": 1,
        "false": 0,
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0,
    }
    converted = text.map(mapping)
    if converted.isna().any():
        bad = text[converted.isna()].unique().tolist()[:5]
        raise ValueError(f"Unrecognized target-found values: {bad}")
    return converted.astype(int)


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_PATH}\n\n"
            "Generate collaborative_aggregation_specialty_cases.csv first, "
            "and run this script from the project root."
        )

    df = pd.read_csv(INPUT_PATH)
    if df.empty:
        raise ValueError("Input CSV is empty.")

    user_col = resolve_column(df, "user")
    case_col = resolve_column(df, "case")
    strategy_col = resolve_column(df, "strategy")
    ndcg_col = resolve_column(df, "ndcg")
    map_col = resolve_column(df, "map")
    found_col = resolve_column(df, "found")
    rank_col = resolve_column(df, "rank")

    data = df[[user_col, case_col, strategy_col, ndcg_col, map_col, found_col, rank_col]].copy()
    data.columns = ["user_id", "case_id", "strategy", "ndcg", "map", "target_found", "target_rank"]

    if data[["user_id", "case_id", "strategy"]].isna().any().any():
        raise ValueError("user_id, case_id, and strategy must not contain missing values.")

    data["user_id"] = data["user_id"].astype(str)
    data["case_id"] = data["case_id"].astype(str)
    data["strategy"] = data["strategy"].astype(str).str.strip().str.lower().map(STRATEGY_ALIASES)
    if data["strategy"].isna().any():
        unknown = df.loc[data["strategy"].isna(), strategy_col].unique().tolist()
        raise ValueError(f"Unexpected strategy labels. Expected mean and max; found {unknown}")

    data["ndcg"] = to_numeric(data["ndcg"], ndcg_col)
    data["map"] = to_numeric(data["map"], map_col)
    data["target_found"] = normalize_found(data["target_found"])
    data["target_rank"] = to_numeric(data["target_rank"], rank_col)

    duplicate_mask = data.duplicated(["user_id", "case_id", "strategy"], keep=False)
    if duplicate_mask.any():
        examples = data.loc[duplicate_mask, ["user_id", "case_id", "strategy"]].head(10)
        raise ValueError(
            "Duplicate user/case/strategy rows found. Each evaluation case must "
            f"have exactly one row per strategy.\n{examples.to_string(index=False)}"
        )

    strategies = set(data["strategy"].unique())
    if strategies != {"mean", "max"}:
        raise ValueError(f"Expected both mean and max strategies; found {sorted(strategies)}")

    # Pair the two strategies on exactly the same user and held-out case.
    metrics = ["ndcg", "map", "target_found", "target_rank"]
    wide = data.pivot(index=["user_id", "case_id"], columns="strategy", values=metrics)
    required_pairs = wide.dropna(
        subset=[
            ("ndcg", "mean"),
            ("ndcg", "max"),
            ("map", "mean"),
            ("map", "max"),
            ("target_found", "mean"),
            ("target_found", "max"),
        ]
    )
    if len(required_pairs) != data["case_id"].nunique():
        raise ValueError("The input does not contain complete paired mean/max rows for every case.")

    paired = required_pairs.reset_index()
    paired.columns = [
        "_".join(str(part) for part in col if part != "") if isinstance(col, tuple) else str(col)
        for col in paired.columns
    ]

    # Validate that target discovery is identical between strategies, as found
    # in the previous experiment. If not, rank comparisons still use common hits.
    paired["found_mean"] = paired["target_found_mean"].astype(int)
    paired["found_max"] = paired["target_found_max"].astype(int)
    common_found = (paired["found_mean"] == 1) & (paired["found_max"] == 1)

    paired["ndcg_improvement_max"] = paired["ndcg_max"] - paired["ndcg_mean"]
    paired["map_improvement_max"] = paired["map_max"] - paired["map_mean"]
    paired["found_rate_change_max"] = paired["found_max"] - paired["found_mean"]

    # Positive rank improvement means max places the target earlier.
    paired["rank_improvement_max"] = np.where(
        common_found,
        paired["target_rank_mean"] - paired["target_rank_max"],
        np.nan,
    )

    user_effects = paired.groupby("user_id", as_index=False).agg(
        cases=("case_id", "count"),
        ndcg_improvement_max=("ndcg_improvement_max", "mean"),
        map_improvement_max=("map_improvement_max", "mean"),
        found_rate_change_max=("found_rate_change_max", "mean"),
        rank_improvement_max=("rank_improvement_max", "mean"),
        common_found_cases=("rank_improvement_max", "count"),
    )

    # Bootstrap users as clusters. When a user is sampled more than once,
    # that user's full cluster of cases is included once per sampled occurrence.
    rng = np.random.default_rng(RANDOM_SEED)
    user_ids = user_effects["user_id"].to_numpy()
    user_to_rows = {user_id: paired.loc[paired["user_id"] == user_id] for user_id in user_ids}

    metric_columns = {
        "ndcg_improvement_max": "ndcg_improvement_max",
        "map_improvement_max": "map_improvement_max",
        "found_rate_change_max": "found_rate_change_max",
        "rank_improvement_max": "rank_improvement_max",
    }

    bootstrap_records = []
    for replicate in range(N_BOOTSTRAP):
        sampled_users = rng.choice(user_ids, size=len(user_ids), replace=True)
        sampled_clusters = [user_to_rows[user_id] for user_id in sampled_users]
        sample = pd.concat(sampled_clusters, ignore_index=True)

        record = {"replicate": replicate + 1}
        for output_name, source_column in metric_columns.items():
            values = sample[source_column].dropna()
            record[output_name] = float(values.mean()) if len(values) else np.nan
        bootstrap_records.append(record)

    bootstrap = pd.DataFrame(bootstrap_records)

    observed = {
        "ndcg_improvement_max": float(paired["ndcg_improvement_max"].mean()),
        "map_improvement_max": float(paired["map_improvement_max"].mean()),
        "found_rate_change_max": float(paired["found_rate_change_max"].mean()),
        "rank_improvement_max": float(paired["rank_improvement_max"].mean()),
    }

    alpha = 1 - CONFIDENCE_LEVEL
    summary_rows = []
    descriptions = {
        "ndcg_improvement_max": "NDCG@5 improvement (max minus mean)",
        "map_improvement_max": "MAP@5 improvement (max minus mean)",
        "found_rate_change_max": "Target-found-rate change (max minus mean)",
        "rank_improvement_max": "Target-rank improvement (mean rank minus max rank; common hits only)",
    }

    for metric, description in descriptions.items():
        distribution = bootstrap[metric].dropna()
        lower = float(distribution.quantile(alpha / 2))
        upper = float(distribution.quantile(1 - alpha / 2))
        probability_positive = float((distribution > 0).mean())
        summary_rows.append(
            {
                "metric": metric,
                "description": description,
                "observed_difference_favoring_max": observed[metric],
                "ci_95_lower": lower,
                "ci_95_upper": upper,
                "bootstrap_probability_difference_gt_zero": probability_positive,
                "bootstrap_replicates": int(distribution.shape[0]),
                "interpretation": (
                    "CI entirely above zero: evidence favors max in this sample"
                    if lower > 0
                    else "CI entirely below zero: evidence favors mean in this sample"
                    if upper < 0
                    else "CI crosses zero: no clear evidence of a difference"
                ),
            }
        )

    summary = pd.DataFrame(summary_rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = OUTPUT_DIR / "collaborative_aggregation_significance_summary.csv"
    user_path = OUTPUT_DIR / "collaborative_aggregation_significance_user_effects.csv"
    bootstrap_path = OUTPUT_DIR / "collaborative_aggregation_significance_bootstrap.csv"

    summary.to_csv(summary_path, index=False)
    user_effects.to_csv(user_path, index=False)
    bootstrap.to_csv(bootstrap_path, index=False)

    print("\nPAIRED USER-LEVEL BOOTSTRAP: MEAN VS MAX")
    print("=" * 58)
    print(f"Input rows: {len(data)}")
    print(f"Paired evaluation cases: {len(paired)}")
    print(f"Unique users (bootstrap clusters): {len(user_ids)}")
    print(f"Cases where both strategies found target: {int(common_found.sum())}")
    print(f"Bootstrap replicates: {N_BOOTSTRAP}")
    print(f"Random seed: {RANDOM_SEED}")
    print("\nObserved differences and 95% cluster-bootstrap confidence intervals:")
    print(
        summary[
            [
                "metric",
                "observed_difference_favoring_max",
                "ci_95_lower",
                "ci_95_upper",
                "bootstrap_probability_difference_gt_zero",
                "interpretation",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )

    print("\nSaved files:")
    print(summary_path)
    print(user_path)
    print(bootstrap_path)

    print("\nInterpretation notes:")
    print("- Positive NDCG/MAP differences favor max aggregation.")
    print("- Positive target-rank improvement means max ranks the target earlier.")
    print("- Rank comparison is conditional on both strategies finding the target.")
    print("- Users, not individual cases, are resampled to preserve within-user dependence.")
    print("- These are exploratory results on a small synthetic dataset, not clinical evidence.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
