"""Representative paired bootstrap for holdout forecast comparisons.

Research is under review. Full code and data are proprietary.
"""
from numbers import Integral

import numpy as np
import pandas as pd


def brier_gain_interval(scored: pd.DataFrame, *, draws: int = 2000, seed: int = 42):
    """Estimate a 95% percentile interval for contribution-weighted Brier gain.

    Pass the output of quality_metrics.score_holdout. Resample repositories
    with replacement, keeping all contributions and both forecasts together.
    This assumes independent repositories and conditions on the fitted models.
    Intervals can be unstable with few repositories.
    """
    if isinstance(draws, bool) or not isinstance(draws, Integral) or draws < 2:
        raise ValueError("Supply at least two bootstrap draws")
    clusters = scored.groupby("repository", observed=True, sort=False)["brier_gain"]
    totals = clusters.agg(["sum", "size"])
    if len(totals) < 2:
        raise ValueError("Repository bootstrap requires at least two repositories")

    gains = totals["sum"].to_numpy()
    counts = totals["size"].to_numpy()
    rng = np.random.default_rng(seed)
    samples = np.empty(draws)
    for draw in range(draws):
        selected = rng.integers(len(totals), size=len(totals))
        # Each resampled portfolio can contain a different number of rows.
        samples[draw] = gains[selected].sum() / counts[selected].sum()
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return {
        "pooled_gain": float(gains.sum() / counts.sum()),
        "lower_95": float(lower),
        "upper_95": float(upper),
        "repositories": len(totals),
        "draws": int(draws),
    }
