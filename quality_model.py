"""Representative reconstruction of the quality model.

Feature names, hyperparameters, and residual formula are illustrative choices,
not the original research specification. No research performance is reproduced.
Caller supplies an explicitly held-out evaluation set and training-only features.
"""
import pandas as pd
from quality_adjustment import illustrative_acceptance_residual

from quality_baseline import fit_repository_baseline
from quality_inputs import validate_model_inputs
from holdout_checks import validate_observation_split, validate_temporal_split
from quality_metrics import compare_probabilities


def evaluate_merge_model(train: pd.DataFrame, evaluation: pd.DataFrame, features: list[str],
                         *, observation_key: str | None = None,
                         time_key: str | None = None):
    """Compare XGBoost with a repository base rate learned only on train.

    merged is binary. Features must be known before the merge decision; exclude
    post-decision fields and target-derived leakage. Split by time or repository
    to match the intended generalization question, and tune without this holdout.
    Supply observation_key to check record-level uniqueness and split disjointness.
    Supply time_key to enforce a strictly later temporal holdout.
    """
    validate_model_inputs(train, evaluation, features)
    if observation_key is not None:
        if observation_key in features:
            raise ValueError("Exclude the observation identifier from model features")
        validate_observation_split(train, evaluation, observation_key)
    if time_key is not None:
        validate_temporal_split(train, evaluation, time_key)
    from xgboost import XGBClassifier

    model = XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.05,
        objective="binary:logistic", eval_metric="logloss", random_state=42,
    )
    model.fit(train[features], train["merged"])
    probability = model.predict_proba(evaluation[features])[:, 1]
    baseline_model = fit_repository_baseline(train)
    baseline = baseline_model.predict(evaluation["repository"])
    metrics = compare_probabilities(evaluation["merged"], probability, baseline)
    return model, metrics, probability

