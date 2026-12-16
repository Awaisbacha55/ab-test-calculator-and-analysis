import pandas as pd

from src.data_quality import audit_marketing_dataset


def test_marketing_audit_marks_missing_allocation_as_unevaluable():
    data = pd.DataFrame(
        {
            "user id": [1, 2, 3, 4],
            "test group": ["psa", "psa", "ad", "ad"],
            "converted": [False, True, False, True],
            "total ads": [1, 2, 3, 4],
            "most ads day": ["Monday", "Tuesday", "Monday", "Sunday"],
            "most ads hour": [1, 2, 3, 4],
        }
    )

    audit = audit_marketing_dataset(data)
    assert audit["data_quality_passed"]
    assert audit["srm"]["evaluable"] is False
    assert audit["srm"]["p_value"] is None


def test_marketing_audit_runs_srm_when_target_is_provided():
    data = pd.DataFrame(
        {
            "user id": range(100),
            "test group": ["psa"] * 5 + ["ad"] * 95,
            "converted": [False] * 100,
            "total ads": [1] * 100,
            "most ads day": ["Monday"] * 100,
            "most ads hour": [12] * 100,
        }
    )

    audit = audit_marketing_dataset(data, expected_control_ratio=0.05)
    assert audit["data_quality_passed"]
    assert audit["srm"]["evaluable"] is True
    assert audit["srm"]["passed"] is True


def test_marketing_audit_finds_duplicate_ids_and_invalid_outcomes():
    data = pd.DataFrame(
        {
            "user id": [1, 1],
            "test group": ["psa", "ad"],
            "converted": [False, 2],
            "total ads": [1, -1],
            "most ads day": ["Monday", "Funday"],
            "most ads hour": [2, 24],
        }
    )

    audit = audit_marketing_dataset(data, expected_control_ratio=0.5)
    assert not audit["data_quality_passed"]
    assert audit["duplicate_user_ids"] == 1
    assert audit["invalid_conversion_values"] == 1
    assert audit["invalid_total_ads"] == 1
    assert audit["invalid_days"] == 1
    assert audit["invalid_hours"] == 1
