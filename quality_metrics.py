"""Representative holdout metrics; research under review, full code/data proprietary.

No empirical performance is reproduced. Lower Brier scores indicate more
accurate probability forecasts; Brier alone does not establish calibration.
"""
import numpy as np
import pandas as pd

from quality_adjustment import illustrative_acceptance_residual
from quality_baseline import RepositoryBaseline


def _paired_residual(observed, probability):
    """Pair outcomes with predictions before converting to arrays.

    When both inputs are Series, their indexes must match in order. Array
    inputs are paired by position.
    """
    if isinstance(observed, pd.Series) and isinstance(probability, pd.Series):
        if not observed.index.equals(probability.index):
            raise ValueError("Outcome and probability indexes must match in order")
    return illustrative_acceptance_residual(observed, probability)


def brier_score(observed, probability):
    """Mean squared probability error with index checks for paired Series."""
    residual = _paired_residual(observed, probability)
    return float(np.mean(np.square(residual)))


def compare_probabilities(observed, model_probability, baseline_probability):
    """Compare discrimination and probability error on the same held-out rows."""
    model_brier = brier_score(observed, model_probability)
    baseline_brier = brier_score(observed, baseline_probability)
    from sklearn.metrics import roc_auc_score
    return {
        "model_auc": roc_auc_score(observed, model_probability),
        "repository_baseline_auc": roc_auc_score(observed, baseline_probability),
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
        "merged": observed,
        "model_probability": np.asarray(model_probability, dtype=float),
        "baseline_probability": baseline_probability,
        "model_brier": model_error,
        "baseline_brier": baseline_error,
        "brier_gain": baseline_error - model_error,
    }, index=evaluation.index)
