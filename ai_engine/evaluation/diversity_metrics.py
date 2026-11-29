
from itertools import combinations

import numpy as np


def catalog_coverage(rankings, catalog_size):
    """Fraction of the catalog appearing in at least one ranking."""
    if catalog_size <= 0:
        raise ValueError("catalog_size must be greater than zero.")

    recommended = {
        provider_id
        for ranking in rankings
        for provider_id in ranking
    }

    return len(recommended) / catalog_size


def intra_list_diversity(ranking, provider_by_id, feature_columns):
    """
    Average pairwise categorical dissimilarity within one ranking.

    Each feature contributes equally. A feature differs when its
    values differ between two providers.
    """
    if len(ranking) < 2:
        return np.nan

    distances = []

    for first_id, second_id in combinations(ranking, 2):
        first = provider_by_id.get(first_id)
        second = provider_by_id.get(second_id)

        if first is None or second is None:
            continue

        comparisons = []

        for column in feature_columns:
            first_value = str(first.get(column, "")).strip().casefold()
            second_value = str(second.get(column, "")).strip().casefold()

            comparisons.append(
                float(first_value != second_value)
            )

        if comparisons:
            distances.append(float(np.mean(comparisons)))

    return float(np.mean(distances)) if distances else np.nan


def exposure_counts(rankings, catalog_ids):
    """Count how often each catalog provider is recommended."""
    counts = {provider_id: 0 for provider_id in catalog_ids}

    for ranking in rankings:
        for provider_id in ranking:
            if provider_id in counts:
                counts[provider_id] += 1

    return counts


def exposure_gini(counts):
    """Gini coefficient of provider recommendation exposure."""
    values = np.asarray(list(counts.values()), dtype=float)

    if values.size == 0:
        return np.nan

    if np.all(values == 0):
        return 0.0

    values = np.sort(values)
    total = values.sum()
    n = len(values)

    if total == 0:
        return 0.0

    index = np.arange(1, n + 1)

    return float(
        (2 * np.sum(index * values) / (n * total))
        - ((n + 1) / n)
    )


def exposure_hhi(counts):
    """Herfindahl-Hirschman Index of recommendation exposure."""
    values = np.asarray(list(counts.values()), dtype=float)
    total = values.sum()

    if total == 0:
        return 0.0

    shares = values / total
    return float(np.sum(shares ** 2))


def top_provider_exposure_share(counts, top_n=5):
    """Share of all recommendation exposures received by top providers."""
    if top_n <= 0:
        raise ValueError("top_n must be greater than zero.")

    values = sorted(counts.values(), reverse=True)
    total = sum(values)

    if total == 0:
        return 0.0

    return float(sum(values[:top_n]) / total)


def user_level_distinctiveness(user_recommendations):
    """
    Mean pairwise Jaccard distance between users' aggregate
    recommendation sets.
    """
    user_sets = [
        set(provider_ids)
        for provider_ids in user_recommendations.values()
    ]

    if len(user_sets) < 2:
        return np.nan

    distances = []

    for first_set, second_set in combinations(user_sets, 2):
        union = first_set | second_set

        if not union:
            distances.append(0.0)
            continue

        intersection = first_set & second_set
        distances.append(
            1.0 - (len(intersection) / len(union))
        )

    return float(np.mean(distances)) if distances else np.nan
