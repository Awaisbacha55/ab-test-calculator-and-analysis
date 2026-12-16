"""Exploratory segment analyses with explicit multiple-testing adjustment."""

from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from src.frequentist import two_proportion_test


def binary_segment_analysis(
    data: pd.DataFrame,
    segment_column: str,
    variant_column: str,
    outcome_column: str,
    control_value: Any,
    treatment_value: Any,
    alpha: float = 0.05,
    min_group_size: int = 100,
) -> pd.DataFrame:
    """Compare a binary outcome across segment levels and adjust p-values.

    Benjamini-Hochberg adjusted p-values are computed over testable segments
    for this one outcome and this segmentation only. Segments below
    ``min_group_size`` in either variant are retained in the output with
    ``testable=False`` and null inferential fields instead of being silently
    dropped.
    """
    for value, name in (
        (segment_column, "segment_column"),
        (variant_column, "variant_column"),
        (outcome_column, "outcome_column"),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty column name.")
    if control_value == treatment_value:
        raise ValueError("control_value and treatment_value must differ.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one.")
    if (
        not isinstance(min_group_size, (int, np.integer))
        or isinstance(min_group_size, (bool, np.bool_))
        or min_group_size <= 0
    ):
        raise ValueError("min_group_size must be a positive integer.")

    required = (segment_column, variant_column, outcome_column)
    missing_columns = [column for column in required if column not in data]
    if missing_columns:
        raise ValueError(
            "Data is missing required columns: " + ", ".join(missing_columns)
        )
    if data.empty:
        raise ValueError("data must contain at least one row.")
    if data[list(required)].isna().any().any():
        raise ValueError("Segment, variant, and outcome columns cannot contain NaNs.")
    if not data[variant_column].isin((control_value, treatment_value)).all():
        raise ValueError("Variant column contains values outside the selected arms.")
    if not data[outcome_column].isin((0, 1, False, True)).all():
        raise ValueError("outcome_column must contain only binary 0/1 values.")

    segment_values = sorted(data[segment_column].unique(), key=lambda value: str(value))
    rows = []
    for segment_value in segment_values:
        segment_data = data.loc[data[segment_column] == segment_value]
        control = segment_data.loc[
            segment_data[variant_column] == control_value, outcome_column
        ]
        treatment = segment_data.loc[
            segment_data[variant_column] == treatment_value, outcome_column
        ]
        row = {
            "segment": segment_value,
            "control_n": int(control.size),
            "treatment_n": int(treatment.size),
            "control_conversions": int(control.sum()),
            "treatment_conversions": int(treatment.sum()),
            "control_rate": float(control.mean()) if control.size else np.nan,
            "treatment_rate": (
                float(treatment.mean()) if treatment.size else np.nan
            ),
            "absolute_lift": np.nan,
            "relative_lift": np.nan,
            "ci_lower": np.nan,
            "ci_upper": np.nan,
            "p_value": np.nan,
            "testable": False,
        }
        if min(control.size, treatment.size) >= min_group_size:
            result = two_proportion_test(
                control_conversions=row["control_conversions"],
                control_total=row["control_n"],
                treatment_conversions=row["treatment_conversions"],
                treatment_total=row["treatment_n"],
                alpha=alpha,
            )
            row.update(
                {
                    "control_rate": result.control_rate,
                    "treatment_rate": result.treatment_rate,
                    "absolute_lift": result.absolute_lift,
                    "relative_lift": (
                        result.relative_lift
                        if result.relative_lift is not None
                        else np.nan
                    ),
                    "ci_lower": result.ci_lower,
                    "ci_upper": result.ci_upper,
                    "p_value": result.p_value,
                    "testable": True,
                }
            )
        rows.append(row)

    result_frame = pd.DataFrame(rows)
    result_frame["p_value_bh"] = np.nan
    testable = result_frame["testable"]
    if testable.any():
        result_frame.loc[testable, "p_value_bh"] = multipletests(
            result_frame.loc[testable, "p_value"].to_numpy(),
            alpha=alpha,
            method="fdr_bh",
        )[1]
    return result_frame
