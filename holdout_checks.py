"""Representative holdout integrity checks; research under review, full code/data proprietary."""


def validate_observation_split(train, evaluation, observation_key):
    """Require unique, observed, disjoint record IDs when a key is supplied.

    Repository overlap may be intentional for a temporal holdout; use a stable
    observation ID, not the repository ID or a row position. This check does not
    establish time ordering or rule out leakage through derived features.
    """
    if not isinstance(observation_key, str) or not observation_key.strip():
        raise ValueError("Supply an observation identifier column name")
    for frame in (train, evaluation):
        if observation_key not in frame.columns:
            raise ValueError("Observation identifier column is missing")
        values = frame[observation_key]
        if values.isna().any() or values.duplicated().any():
            raise ValueError("Observation identifiers must be observed and unique")
    if train[observation_key].isin(evaluation[observation_key]).any():
        raise ValueError("Training and evaluation observations overlap")


def _timestamps(frame, key):
    """Normalize explicit times to UTC without guessing numeric epoch units."""
    from numbers import Number
    import pandas as pd

    if not isinstance(key, str) or not key.strip():
        raise ValueError("Supply a timestamp column name")
    if frame.empty or not frame.columns.is_unique or key not in frame.columns:
        raise ValueError("Expected nonempty samples with a unique timestamp column")
    values = frame[key]
    if values.isna().any() or any(isinstance(value, Number) for value in values):
        raise ValueError("Supply observed timestamps with explicit units")
    parsed = pd.to_datetime(values, utc=True, format="mixed", errors="raise")
    if parsed.isna().any():
        raise ValueError("Timestamps must not be missing")
    return parsed


def validate_temporal_split(train, evaluation, time_key, *, label_time_key=None):
    """Require all training observations to precede the first holdout prediction.

    A pull request opened before the cutoff can still be awaiting a decision.
    Supply label_time_key on train to check when each outcome became known.
    Without it, only observation order is checked. Naive times are treated as
    UTC. Feature availability still needs a separate point-in-time review.
    """
    observed = _timestamps(train, time_key)
    cutoff = _timestamps(evaluation, time_key).min()
    if observed.max() >= cutoff:
        raise ValueError("Temporal holdout must start strictly after all training observations")
    if label_time_key is None:
        return

    if label_time_key == time_key:
        raise ValueError("Supply a separate column for training outcome availability")
    known = _timestamps(train, label_time_key)
    if (known < observed).any():
        raise ValueError("A training outcome cannot precede its observation")
    if known.max() >= cutoff:
        raise ValueError("Every training outcome must be known before the holdout starts")


def validate_repository_split(train, evaluation):
    """Require an entirely unseen set of repositories at evaluation time.

    Multiple contributions per repository are expected within either split.
    Use the same stable identifiers on both sides. This check can accompany
    a temporal cutoff when evaluating future activity in new repositories.
    """
    from quality_baseline import validate_repository_ids

    for frame in (train, evaluation):
        if frame.empty or not frame.columns.is_unique or "repository" not in frame:
            raise ValueError("Expected nonempty samples with a repository column")
        validate_repository_ids(frame["repository"])
    if evaluation["repository"].isin(train["repository"].unique()).any():
        raise ValueError("Repository holdout overlaps training repositories")
