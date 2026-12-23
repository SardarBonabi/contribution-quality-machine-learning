"""Representative paired bootstrap for holdout forecast comparisons.

Research is under review. Full code and data are proprietary.
"""
from numbers import Integral

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype


def _repository_totals(scored: pd.DataFrame) -> pd.DataFrame:
    """Validate the paired sample before reducing it to repository totals."""
    columns = ["repository", "brier_gain"]
    if not scored.columns.is_unique or not set(columns).issubset(scored.columns):
        raise ValueError("Expected unique columns including repository and brier_gain")
    if scored["repository"].isna().any():
        raise ValueError("Every scored contribution needs a repository for resampling")
    gain = scored["brier_gain"]
    if not is_numeric_dtype(gain) or is_bool_dtype(gain) or is_complex_dtype(gain):
        raise ValueError("Brier gains must be real numbers")
    if gain.isna().any() or not gain.between(-1, 1).all():
        raise ValueError("Brier gains must be observed and within [-1, 1]")
    return gain.astype("float64").groupby(scored["repository"], observed=True, sort=False).agg(
        ["sum", "size"]
    )


def brier_gain_interval(scored: pd.DataFrame, *, draws: int = 2000, seed: int = 42):
    """Estimate a 95% percentile interval for contribution-weighted Brier gain.

    Pass the output of quality_metrics.score_holdout. Resample repositories
    with replacement, keeping all contributions and both forecasts together.
    This assumes independent repositories and conditions on the fitted models.
    Intervals can be unstable with few repositories.
    """
    if isinstance(draws, bool) or not isinstance(draws, Integral) or draws < 2:
        raise ValueError("Supply at least two bootstrap draws")
    totals = _repository_totals(scored)
    if len(totals) < 2:
        raise ValueError("Repository bootstrap requires at least two repositories")

    gains = totals["sum"].to_numpy()
    counts = totals["size"].to_numpy()
    rng = np.random.default_rng(seed)
    samples = np.empty(draws)
    # Draw several replicates at once, limiting the index matrix to about
    # a million entries per batch or one replicate for very large samples.
    repositories = len(totals)
    batch_size = max(1, 1_000_000 // repositories)
    for start in range(0, draws, batch_size):
        stop = min(start + batch_size, draws)
        selected = rng.integers(repositories, size=(stop - start, repositories))
        # Each replicate can contain a different number of contributions.
        samples[start:stop] = gains[selected].sum(axis=1) / counts[selected].sum(axis=1)
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return {
        "pooled_gain": float(gains.sum() / counts.sum()),
        "lower_95": float(lower),
        "upper_95": float(upper),
        "repositories": len(totals),
        "draws": int(draws),
    }
