"""Representative structural preprocessing; research under review.

Full research code and data remain proprietary. Feature selection and cluster
interpretation are outside this illustrative numerical input contract.
"""
import numpy as np
import pandas as pd


def structural_columns(features) -> tuple[str, ...] | None:
    """Capture a named feature order, or keep the positional array contract."""
    if not isinstance(features, pd.DataFrame):
        return None
    columns = features.columns
    if not columns.is_unique or any(not isinstance(c, str) or not c.strip() for c in columns):
        raise ValueError("Structural feature names must be unique, nonblank strings")
    return tuple(columns)


def structural_counts(features):
    """Validate both training and scoring matrices without imputing missing counts.

    Columns must have the same meaning and order at scoring time. This array
    interface cannot detect swapped columns; callers own feature alignment.
    """
    values = np.asarray(features)
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError("Expected a nonempty matrix with at least one feature")
    if values.dtype.kind not in "iuf":
        raise ValueError("Structural counts must be real numeric values")
    with np.errstate(over="ignore", invalid="ignore"):
        values = values.astype(np.float64, copy=True)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Structural counts must be finite and nonnegative")
    return values


def log_structural_counts(features, *, columns: tuple[str, ...] | None = None):
    """Align named inputs to training order before transforming their counts.

    A pipeline fitted on a DataFrame requires the same named features when
    scoring. Reject schema drift before a value reaches the fitted scaler.
    """
    if columns is not None:
        supplied = structural_columns(features)
        if supplied is None or set(supplied) != set(columns):
            raise ValueError("Scoring requires the same named structural features as training")
        if supplied != columns:
            features = features.loc[:, list(columns)]
    return np.log1p(structural_counts(features))
