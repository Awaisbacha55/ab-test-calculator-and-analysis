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


class MarketingABAudit(TypedDict):
    row_count: int
    group_counts: Dict[str, int]
    missing_values: Dict[str, int]
    duplicate_user_ids: int
    unexpected_groups: List[str]
    invalid_conversion_values: int
    invalid_total_ads: int
    invalid_days: int
    invalid_hours: int
    data_quality_passed: bool
    srm: SRMAudit
    allocation_note: str


COOKIE_CATS_COLUMNS = (
    "userid",
    "version",
    "sum_gamerounds",
    "retention_1",
    "retention_7",
)
COOKIE_CATS_GROUPS = ("gate_30", "gate_40")
RETENTION_COLUMNS = ("retention_1", "retention_7")
MARKETING_AB_COLUMNS = (
    "user id",
    "test group",
    "converted",
    "total ads",
    "most ads day",
    "most ads hour",
)
MARKETING_AB_GROUPS = ("psa", "ad")
MARKETING_AB_DAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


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


def audit_marketing_dataset(
    data: pd.DataFrame,
    expected_control_ratio: Optional[float] = None,
    srm_alpha: float = 0.001,
) -> MarketingABAudit:
    """Audit the Marketing A/B schema and optionally test its assignment ratio.

    The source file does not specify the planned PSA/control allocation.
    Therefore SRM is marked unevaluable unless the caller supplies the
    pre-specified control fraction; the observed fraction must not be used as
    its own expected ratio.
    """
    if expected_control_ratio is not None and not (
        0.0 < expected_control_ratio < 1.0
    ):
        raise ValueError("expected_control_ratio must be between zero and one.")
    if not 0.0 < srm_alpha < 1.0:
        raise ValueError("srm_alpha must be between zero and one.")

    missing_columns = sorted(set(MARKETING_AB_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    missing_values = {
        column: int(data[column].isna().sum()) for column in MARKETING_AB_COLUMNS
    }
    group_counts = {
        group: int((data["test group"] == group).sum())
        for group in MARKETING_AB_GROUPS
    }
    unexpected_groups = sorted(
        str(value)
        for value in data.loc[
            data["test group"].notna()
            & ~data["test group"].isin(MARKETING_AB_GROUPS),
            "test group",
        ].unique()
    )
    duplicate_user_ids = int(data["user id"].duplicated().sum())
    invalid_conversion_values = int(
        (~data["converted"].isin((0, 1, False, True))).sum()
    )

    total_ads = pd.to_numeric(data["total ads"], errors="coerce")
    valid_total_ads = (
        total_ads.notna()
        & np.isfinite(total_ads)
        & (total_ads >= 0)
        & (total_ads % 1 == 0)
    )
    invalid_total_ads = int((~valid_total_ads).sum())

    invalid_days = int(
        (~data["most ads day"].isin(MARKETING_AB_DAYS)).sum()
    )
    hours = pd.to_numeric(data["most ads hour"], errors="coerce")
    valid_hours = (
        hours.notna()
        & np.isfinite(hours)
        & (hours >= 0)
        & (hours <= 23)
        & (hours % 1 == 0)
    )
    invalid_hours = int((~valid_hours).sum())

    data_quality_passed = (
        len(data) > 0
        and not any(missing_values.values())
        and duplicate_user_ids == 0
        and not unexpected_groups
        and invalid_conversion_values == 0
        and invalid_total_ads == 0
        and invalid_days == 0
        and invalid_hours == 0
    )

    total_assigned = sum(group_counts.values())
    if (
        expected_control_ratio is not None
        and total_assigned > 0
        and all(group_counts[group] > 0 for group in MARKETING_AB_GROUPS)
    ):
        srm_result = check_srm(
            control_count=group_counts["psa"],
            treatment_count=group_counts["ad"],
            expected_ratio=expected_control_ratio,
        )
        srm: SRMAudit = {
            "evaluable": True,
            "chi2_statistic": srm_result["chi2_statistic"],
            "p_value": srm_result["p_value"],
            "passed": srm_result["p_value"] >= srm_alpha,
        }
        allocation_note = (
            f"SRM evaluated using the supplied expected PSA/control fraction "
            f"{expected_control_ratio:.4f}; verify it matches the experiment plan."
        )
    else:
        srm = {
            "evaluable": False,
            "chi2_statistic": None,
            "p_value": None,
            "passed": None,
        }
        allocation_note = (
            "The planned PSA/control allocation is absent; SRM cannot be "
            "judged from the observed allocation alone."
        )

    return {
        "row_count": int(len(data)),
        "group_counts": group_counts,
        "missing_values": missing_values,
        "duplicate_user_ids": duplicate_user_ids,
        "unexpected_groups": unexpected_groups,
        "invalid_conversion_values": invalid_conversion_values,
        "invalid_total_ads": invalid_total_ads,
        "invalid_days": invalid_days,
        "invalid_hours": invalid_hours,
        "data_quality_passed": data_quality_passed,
        "srm": srm,
        "allocation_note": allocation_note,
    }
