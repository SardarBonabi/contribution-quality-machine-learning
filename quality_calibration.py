"""Representative calibration checks for merge forecasts.

Research is under review. Full code and data are proprietary.
"""
from numbers import Integral

import numpy as np
import pandas as pd

from quality_metrics import validate_scored_forecasts


def calibration_table(
    scored: pd.DataFrame, *, bins: int = 10, by_coverage: bool = False
) -> pd.DataFrame:
    """Compare predicted and observed merge rates in occupied probability bins.

    Pass the output of quality_metrics.score_holdout. Each forecast assigns
    rows to its own bins on the same grid. Intervals include the lower bound,
    and the last bin includes 1. Positive gaps indicate underprediction.
    Set by_coverage to compare familiar repositories with cold starts on
    the same grid. Only occupied bins within each observed group appear.
    """
    if isinstance(bins, bool) or not isinstance(bins, Integral) or bins < 1:
        raise ValueError("bins must be a positive integer")

    validate_scored_forecasts(scored)
    if not isinstance(by_coverage, bool):
        raise ValueError("by_coverage must be Boolean")
    if by_coverage:
        if "coverage" not in scored or not scored["coverage"].isin(["seen", "unseen"]).all():
            raise ValueError("Expected seen or unseen coverage for each contribution")
        groups = scored.groupby("coverage", observed=True, sort=True)
        tables = []
        for coverage, group in groups:
            table = _calibration_bins(group, bins)
            table.insert(0, "coverage", coverage)
            tables.append(table)
        if not tables:
            empty = _calibration_bins(scored, bins)
            empty.insert(0, "coverage", scored["coverage"])
            return empty
        return pd.concat(tables, ignore_index=True)
    return _calibration_bins(scored, bins)


def _calibration_bins(scored: pd.DataFrame, bins: int) -> pd.DataFrame:
    edges = np.arange(1, bins) / bins
    tables = []
    for forecast in ("model", "baseline"):
        probability = scored[f"{forecast}_probability"]
        bucket = np.searchsorted(edges, probability, side="right")
        grouped = scored.groupby(bucket, sort=True)
        table = grouped.agg(
            contributions=("merged", "size"),
            predicted_rate=(probability.name, "mean"),
            observed_rate=("merged", "mean"),
        )
        table["gap"] = table["observed_rate"] - table["predicted_rate"]
        table.insert(0, "upper", (table.index + 1) / bins)
        table.insert(0, "lower", table.index / bins)
        table.insert(0, "forecast", forecast)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def calibration_summary(
    scored: pd.DataFrame, *, bins: int = 10, by_coverage: bool = False
) -> pd.DataFrame:
    """Compare expected calibration error and signed bias on a common grid.

    Weight each occupied bin by its contribution count. Opposing errors
    cancel in the signed gap but not in expected calibration error. Positive
    signed gaps indicate underprediction. Compare like-for-like bin counts
    and inspect calibration_table for sparse bins before interpreting gaps.
    """
    table = calibration_table(scored, bins=bins, by_coverage=by_coverage)
    keys = ["coverage", "forecast"] if by_coverage else ["forecast"]
    weighted = table["gap"] * table["contributions"]
    summary = table.assign(signed=weighted, absolute=weighted.abs()).groupby(
        keys, observed=True, sort=False
    ).agg(
        contributions=("contributions", "sum"),
        occupied_bins=("gap", "size"),
        signed_gap=("signed", "sum"),
        expected_calibration_error=("absolute", "sum"),
    )
    for column in ("signed_gap", "expected_calibration_error"):
        summary[column] = summary[column].div(summary["contributions"])
    return summary.reset_index()
