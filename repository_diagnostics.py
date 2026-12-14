"""Representative holdout evaluation by repository coverage.

Research is under review. Full code and data are proprietary.
"""
import pandas as pd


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
