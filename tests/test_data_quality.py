import pandas as pd
import pytest

from src.data_quality import audit_cookie_cats_dataset


def make_dataset():
    return pd.DataFrame(
        {
            "userid": [1, 2, 3, 4],
            "version": ["gate_30", "gate_30", "gate_40", "gate_40"],
            "sum_gamerounds": [10, 20, 15, 25],
            "retention_1": [0, 1, 0, 1],
            "retention_7": [0, 0, 1, 1],
        }
    )


def test_audit_passes_clean_balanced_dataset():
    audit = audit_cookie_cats_dataset(make_dataset())

    assert audit["data_quality_passed"] is True
    assert audit["group_counts"] == {"gate_30": 2, "gate_40": 2}
    assert audit["srm"]["evaluable"] is True
    assert audit["srm"]["passed"] is True
    assert "No pre-treatment covariates" in audit["randomization_balance_note"]


def test_audit_flags_invalid_data_and_detects_srm():
    data = make_dataset()
    data.loc[1, "userid"] = data.loc[0, "userid"]
    data.loc[2, "version"] = "unexpected"
    data.loc[3, "sum_gamerounds"] = -1
    data.loc[0, "retention_1"] = 2

    audit = audit_cookie_cats_dataset(data)

    assert audit["data_quality_passed"] is False
    assert audit["duplicate_user_ids"] == 1
    assert audit["unexpected_versions"] == ["unexpected"]
    assert audit["invalid_game_rounds"] == 1
    assert audit["invalid_retention_values"]["retention_1"] == 1


def test_audit_flags_material_sample_ratio_mismatch():
    data = pd.concat([make_dataset()] * 25, ignore_index=True)
    data["userid"] = range(len(data))
    data["version"] = ["gate_30"] * 50 + ["gate_40"] * 50
    data.loc[50:79, "version"] = "gate_30"

    audit = audit_cookie_cats_dataset(data)

    assert audit["group_counts"] == {"gate_30": 80, "gate_40": 20}
    assert audit["srm"]["p_value"] < 0.001
    assert audit["srm"]["passed"] is False


def test_audit_rejects_missing_required_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        audit_cookie_cats_dataset(pd.DataFrame({"userid": [1]}))


def test_empty_dataset_fails_data_quality_and_cannot_run_srm():
    data = make_dataset().iloc[0:0]

    audit = audit_cookie_cats_dataset(data)

    assert audit["data_quality_passed"] is False
    assert audit["srm"]["evaluable"] is False
    assert audit["srm"]["passed"] is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"expected_control_ratio": 0.0},
        {"expected_control_ratio": 1.0},
        {"srm_alpha": 0.0},
        {"srm_alpha": 1.0},
    ],
)
def test_audit_rejects_invalid_test_parameters(kwargs):
    with pytest.raises(ValueError):
        audit_cookie_cats_dataset(make_dataset(), **kwargs)
