"""Representative reconstruction of the quality model.

Feature names, hyperparameters, and residual formula are illustrative choices,
not the original research specification. No research performance is reproduced.
Caller supplies an explicitly held-out evaluation set and training-only features.
Research is under review. Full code and data are proprietary.
"""
import pandas as pd

from holdout_checks import (
    validate_observation_split,
    validate_repository_split,
    validate_temporal_split,
)
from quality_adjustment import illustrative_acceptance_residual
from quality_baseline import fit_repository_baseline
from quality_calibration import calibration_table
from quality_inputs import validate_model_inputs
from quality_metrics import compare_probabilities, score_holdout
from quality_uncertainty import brier_gain_interval
from repository_diagnostics import repository_summary, within_repository_auc


def holdout_diagnostics(scored: pd.DataFrame, *, bins=10, draws=2000, seed=42):
    """Summarize score_holdout rows without exposing individual predictions.

    A single repository supports a calibration table and a coverage summary.
    In that case the repository resampling interval is unavailable.
    """
    interval = None
    if scored["repository"].nunique() > 1:
        interval = brier_gain_interval(scored, draws=draws, seed=seed)
    return {
        "calibration": calibration_table(scored, bins=bins),
        "repository_coverage": repository_summary(scored),
        "within_repository_auc": within_repository_auc(scored),
        "brier_gain_interval": interval,
    }


def evaluate_merge_model(train: pd.DataFrame, evaluation: pd.DataFrame, features: list[str],
                         *, observation_key: str | None = None,
                         time_key: str | None = None,
                         label_time_key: str | None = None,
                         require_unseen_repositories: bool = False,
                         include_diagnostics: bool = False):
    """Compare XGBoost with a repository base rate learned only on train.

    merged is binary. Features must be known before the merge decision; exclude
    post-decision fields and target-derived leakage. Split by time or repository
    to match the intended generalization question, and tune without this holdout.
    Supply observation_key to check record-level uniqueness and split disjointness.
    Set require_unseen_repositories=True for a cold-start evaluation. By
    default, a temporal holdout may include familiar repositories.
    Supply time_key to enforce a strictly later temporal holdout. Pair it with
    label_time_key to reject training outcomes still unknown at the first
    holdout prediction. This column is required only on train.

    Return the fitted model, metrics and merge probabilities. Set
    include_diagnostics=True to add calibration, repository coverage,
    within-repository ranking and a paired Brier gain interval under
    metrics["diagnostics"].
    """
    validate_model_inputs(train, evaluation, features)
    if not isinstance(require_unseen_repositories, bool):
        raise ValueError("require_unseen_repositories must be Boolean")
    if require_unseen_repositories:
        validate_repository_split(train, evaluation)
    if observation_key is not None:
        if observation_key in features:
            raise ValueError("Exclude the observation identifier from model features")
        validate_observation_split(train, evaluation, observation_key)
    if label_time_key is not None:
        if time_key is None:
            raise ValueError("label_time_key requires time_key")
        if label_time_key in features:
            raise ValueError("Exclude outcome availability from model features")
    if time_key is not None:
        validate_temporal_split(train, evaluation, time_key, label_time_key=label_time_key)
    from xgboost import XGBClassifier

    model = XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.05,
        objective="binary:logistic", eval_metric="logloss", random_state=42,
    )
    model.fit(train[features], train["merged"].astype("int64"))
    probability = model.predict_proba(evaluation[features])[:, 1]
    baseline_model = fit_repository_baseline(train)
    if include_diagnostics:
        scored = score_holdout(evaluation, probability, baseline_model)
        baseline = scored["baseline_probability"]
    else:
        baseline = baseline_model.predict(evaluation["repository"])
    metrics = compare_probabilities(evaluation["merged"], probability, baseline)
    if include_diagnostics:
        metrics["diagnostics"] = holdout_diagnostics(scored)
    return model, metrics, probability

