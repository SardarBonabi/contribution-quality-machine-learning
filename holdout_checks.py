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


def validate_temporal_split(train, evaluation, time_key):
    """Optionally require all training observations to precede the holdout.

    Use explicit observation timestamps; naive times are interpreted as UTC.
    Numeric epochs must be converted with a known unit upstream. Equal boundary
    times are rejected. This does not verify label maturity, feature availability,
    embargo periods or repository disjointness; those require separate design.
    """
    from numbers import Number
    import pandas as pd

    if not isinstance(time_key, str) or not time_key.strip():
        raise ValueError("Supply an observation time column name")
    times = []
    for frame in (train, evaluation):
        if not frame.columns.is_unique or time_key not in frame.columns or frame.empty:
            raise ValueError("Expected nonempty samples with unique columns and observation times")
        values = frame[time_key]
        if values.isna().any() or values.map(lambda value: isinstance(value, Number)).any():
            raise ValueError("Supply observed timestamps, not numeric epochs")
        parsed = pd.to_datetime(values, utc=True, format="mixed", errors="raise")
        if parsed.isna().any():
            raise ValueError("Observation time must not be missing")
        times.append(parsed)
    if times[0].max() >= times[1].min():
        raise ValueError("Temporal holdout must start strictly after all training observations")
