"""Data-quality and assignment checks for the Cookie Cats experiment."""

from typing import Dict, List, Optional, TypedDict

import numpy as np
import pandas as pd

from src.stats_engine import check_srm


class SRMAudit(TypedDict):
    evaluable: bool
    chi2_statistic: Optional[float]
    p_value: Optional[float]
    passed: Optional[bool]


class CookieCatsAudit(TypedDict):
    row_count: int
    group_counts: Dict[str, int]
    missing_values: Dict[str, int]
    duplicate_user_ids: int
    unexpected_versions: List[str]
    invalid_game_rounds: int
    invalid_retention_values: Dict[str, int]
    data_quality_passed: bool
    srm: SRMAudit
    randomization_balance_note: str


COOKIE_CATS_COLUMNS = (
    "userid",
    "version",
    "sum_gamerounds",
    "retention_1",
    "retention_7",
)
COOKIE_CATS_GROUPS = ("gate_30", "gate_40")
RETENTION_COLUMNS = ("retention_1", "retention_7")


def audit_cookie_cats_dataset(
    data: pd.DataFrame,
    expected_control_ratio: float = 0.5,
    srm_alpha: float = 0.001,
) -> CookieCatsAudit:
    """Audit Cookie Cats fields, assignment counts, and sample-ratio mismatch.

    The control group is ``gate_30``. This dataset has no pre-treatment
    covariates, so assignment balance can only be checked through arm counts
    and SRM; outcome columns are not used as baseline balance measures.
    """
    if not 0.0 < expected_control_ratio < 1.0:
        raise ValueError("expected_control_ratio must be between zero and one.")
    if not 0.0 < srm_alpha < 1.0:
        raise ValueError("srm_alpha must be between zero and one.")

    missing_columns = sorted(set(COOKIE_CATS_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    missing_values = {
        column: int(data[column].isna().sum()) for column in COOKIE_CATS_COLUMNS
    }
    group_counts = {
        group: int((data["version"] == group).sum()) for group in COOKIE_CATS_GROUPS
    }
    unexpected_versions = sorted(
        str(value)
        for value in data.loc[
            data["version"].notna()
            & ~data["version"].isin(COOKIE_CATS_GROUPS),
            "version",
        ].unique()
    )
    duplicate_user_ids = int(data["userid"].duplicated().sum())

    game_rounds = pd.to_numeric(data["sum_gamerounds"], errors="coerce")
    valid_game_rounds = (
        game_rounds.notna()
        & np.isfinite(game_rounds)
        & (game_rounds >= 0)
        & (game_rounds % 1 == 0)
    )
    invalid_game_rounds = int((~valid_game_rounds).sum())

    invalid_retention_values = {
        column: int((~data[column].isin((0, 1))).sum())
        for column in RETENTION_COLUMNS
    }

    data_quality_passed = (
        len(data) > 0
        and not any(missing_values.values())
        and duplicate_user_ids == 0
        and not unexpected_versions
        and invalid_game_rounds == 0
        and not any(invalid_retention_values.values())
    )

    total_assigned = sum(group_counts.values())
    if total_assigned:
        srm_result = check_srm(
            control_count=group_counts["gate_30"],
            treatment_count=group_counts["gate_40"],
            expected_ratio=expected_control_ratio,
        )
        srm: SRMAudit = {
            "evaluable": True,
            "chi2_statistic": srm_result["chi2_statistic"],
            "p_value": srm_result["p_value"],
            "passed": srm_result["p_value"] >= srm_alpha,
        }
    else:
        srm = {
            "evaluable": False,
            "chi2_statistic": None,
            "p_value": None,
            "passed": None,
        }

    return {
        "row_count": int(len(data)),
        "group_counts": group_counts,
        "missing_values": missing_values,
        "duplicate_user_ids": duplicate_user_ids,
        "unexpected_versions": unexpected_versions,
        "invalid_game_rounds": invalid_game_rounds,
        "invalid_retention_values": invalid_retention_values,
        "data_quality_passed": data_quality_passed,
        "srm": srm,
        "randomization_balance_note": (
            "No pre-treatment covariates are included; assignment balance is "
            "assessed through arm counts and SRM only."
        ),
    }
