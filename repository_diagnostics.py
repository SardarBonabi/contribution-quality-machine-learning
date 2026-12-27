"""Representative holdout evaluation by repository coverage.

Research is under review. Full code and data are proprietary.
"""
import pandas as pd
from pandas.api.types import is_complex_dtype, is_numeric_dtype

from quality_baseline import validate_repository_ids


def repository_summary(scored: pd.DataFrame) -> pd.DataFrame:
    """Distinguish performance on familiar repositories from cold starts.

    Pass the output of quality_metrics.score_holdout. Pooled gain gives each
    contribution equal weight. The repository mean gives each repository one
    vote, so a high-volume project cannot dominate that comparison. Positive
    gain favors the model. Report only coverage groups present in the holdout.
    """
    rows = []
    for coverage, group in scored.groupby("coverage", sort=True):
        gains = group.groupby("repository", observed=True, sort=False)["brier_gain"].mean()
        rows.append({
            "coverage": coverage,
            "repositories": len(gains),
            "contributions": len(group),
            "merge_rate": group["merged"].mean(),
            "model_brier": group["model_brier"].mean(),
            "baseline_brier": group["baseline_brier"].mean(),
            "pooled_gain": group["brier_gain"].mean(),
            "mean_repository_gain": gains.mean(),
        })
    return pd.DataFrame(rows)


def within_repository_auc(scored: pd.DataFrame) -> dict:
    """Compare merge rankings using only pairs from the same repository.

    Pass the output of score_holdout. Each merged and unmerged pair gets
    equal weight, with half credit for ties. A repository with just one
    outcome class supplies no pairs. The repository base rate ties every
    pair within a project. Return aggregate diagnostics without identifiers.
    """
    forecasts = ["model_probability", "baseline_probability"]
    required = ["repository", "merged", *forecasts]
    if not scored.columns.is_unique or not set(required).issubset(scored.columns):
        raise ValueError("Expected unique columns with repository, outcome and both forecasts")
    validate_repository_ids(scored["repository"])
    if not scored["merged"].isin([0, 1]).all():
        raise ValueError("Expected observed binary merge outcomes")
    for name in forecasts:
        values = scored[name]
        if not is_numeric_dtype(values) or is_complex_dtype(values):
            raise ValueError("Expected real numeric forecasts")
        if values.isna().any() or not values.between(0, 1).all():
            raise ValueError("Expected observed probabilities in [0, 1]")

    # Rank once per repository. Subtracting the minimum possible rank sum
    # counts wins and half-ties without materializing all pairs.
    groups = scored.groupby("repository", observed=True, sort=False)
    positives = groups["merged"].sum().astype("float64")
    pairs = positives * (groups.size() - positives)
    total_pairs = int(pairs.sum())
    result = {
        "repositories": len(pairs),
        "comparable_repositories": int(pairs.gt(0).sum()),
        "comparable_pairs": total_pairs,
        "model_auc": None,
        "repository_baseline_auc": None,
    }
    if total_pairs:
        ranks = groups[forecasts].rank(method="average")
        positive_ranks = ranks.loc[scored["merged"].eq(1)].sum()
        minimum = (positives * (positives + 1) / 2).sum()
        auc = (positive_ranks - minimum) / total_pairs
        result["model_auc"] = float(auc["model_probability"])
        result["repository_baseline_auc"] = float(auc["baseline_probability"])
    return result
