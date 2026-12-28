"""Representative holdout metrics; research under review, full code/data proprietary.

No empirical performance is reproduced. Lower Brier scores indicate more
accurate probability forecasts; Brier alone does not establish calibration.
"""
import numpy as np
import pandas as pd
from pandas.api.types import is_complex_dtype, is_numeric_dtype

from quality_adjustment import illustrative_acceptance_residual
from quality_baseline import RepositoryBaseline


def _numeric_values(values):
    """Convert nullable pandas numbers without accepting text or complex values."""
    if isinstance(values, pd.Series):
        if not is_numeric_dtype(values.dtype) or is_complex_dtype(values.dtype):
            raise ValueError("Expected real numeric outcomes and probabilities")
        return values.to_numpy(dtype=float, na_value=np.nan)
    return values


def _paired_residual(observed, probability):
    """Pair outcomes with predictions before converting to arrays.

    When both inputs are Series, their indexes must match in order. Array
    inputs are paired by position.
    """
    if isinstance(observed, pd.Series) and isinstance(probability, pd.Series):
        if not observed.index.equals(probability.index):
            raise ValueError("Outcome and probability indexes must match in order")
    return illustrative_acceptance_residual(_numeric_values(observed), _numeric_values(probability))


def brier_score(observed, probability):
    """Mean squared probability error with index checks for paired Series."""
    residual = _paired_residual(observed, probability)
    return float(np.mean(np.square(residual)))


def compare_probabilities(observed, model_probability, baseline_probability):
    """Compare discrimination and probability error on the same held-out rows."""
    model_brier = brier_score(observed, model_probability)
    baseline_brier = brier_score(observed, baseline_probability)
    from sklearn.metrics import roc_auc_score
    outcomes = _numeric_values(observed)
    return {
        "model_auc": roc_auc_score(outcomes, _numeric_values(model_probability)),
        "repository_baseline_auc": roc_auc_score(
            outcomes, _numeric_values(baseline_probability)
        ),
        "model_brier": model_brier,
        "repository_baseline_brier": baseline_brier,
    }


def score_holdout(evaluation: pd.DataFrame, model_probability, baseline: RepositoryBaseline):
    """Pair forecasts on the same contributions for downstream diagnostics.

    Pass a training-only baseline and out-of-sample model probabilities in
    evaluation order. Positive Brier gain means lower error for the model.
    The returned frame includes identifiers and is for local aggregation only.
    """
    if not evaluation.columns.is_unique or not {"repository", "merged"}.issubset(evaluation):
        raise ValueError("Expected unique columns including repository and merged")

    repositories = evaluation["repository"]
    observed = evaluation["merged"]
    baseline_probability = baseline.predict(repositories)
    model_error = np.square(_paired_residual(observed, model_probability))
    baseline_error = np.square(_paired_residual(observed, baseline_probability))

    # A known repository can have the same rate as the global fallback.
    seen = repositories.isin(baseline.rates.keys())
    return pd.DataFrame({
        "repository": repositories,
        "coverage": np.where(seen, "seen", "unseen"),
        "merged": observed.astype("int64"),
        "model_probability": np.asarray(model_probability, dtype=float),
        "baseline_probability": baseline_probability,
        "model_brier": model_error,
        "baseline_brier": baseline_error,
        "brier_gain": baseline_error - model_error,
    }, index=evaluation.index)


def validate_scored_forecasts(scored: pd.DataFrame) -> None:
    """Keep ranking and calibration on the same complete outcome pairs."""
    forecasts = ["model_probability", "baseline_probability"]
    if not scored.columns.is_unique or not {"merged", *forecasts}.issubset(scored):
        raise ValueError("Expected unique columns with outcome and both forecasts")
    if scored.empty:
        return
    outcomes = scored["merged"]
    if not is_numeric_dtype(outcomes) or is_complex_dtype(outcomes) or not outcomes.isin([0, 1]).all():
        raise ValueError("Expected observed binary merge outcomes")
    for name in forecasts:
        values = scored[name]
        if not is_numeric_dtype(values) or is_complex_dtype(values):
            raise ValueError("Expected real numeric forecasts")
        if values.isna().any() or not values.between(0, 1).all():
            raise ValueError("Expected observed probabilities in [0, 1]")
