import pandas as pd
import pytest

from src.segments import binary_segment_analysis


def test_segment_analysis_reports_lifts_and_bh_adjusted_p_values():
    data = pd.DataFrame(
        {
            "segment": ["weekday"] * 8 + ["weekend"] * 8,
            "variant": ["control"] * 4 + ["treatment"] * 4
            + ["control"] * 4 + ["treatment"] * 4,
            "converted": [0, 0, 0, 1, 1, 1, 1, 1] * 2,
        }
    )
    result = binary_segment_analysis(
        data, "segment", "variant", "converted", "control", "treatment",
        min_group_size=2,
    )

    assert len(result) == 2
    assert result["testable"].all()
    assert (result["p_value_bh"] >= result["p_value"]).all()
    assert (result["absolute_lift"] > 0.0).all()


def test_segment_analysis_preserves_small_untestable_segments():
    data = pd.DataFrame(
        {
            "segment": ["small", "small", "large", "large", "large", "large"],
            "variant": [
                "control", "treatment", "control", "control",
                "treatment", "treatment",
            ],
            "converted": [0, 1, 0, 0, 1, 1],
        }
    )
    result = binary_segment_analysis(
        data, "segment", "variant", "converted", "control", "treatment",
        min_group_size=2,
    )

    small = result.loc[result["segment"] == "small"].iloc[0]
    assert not small["testable"]
    assert pd.isna(small["p_value"])


def test_segment_analysis_rejects_missing_or_nonbinary_data():
    data = pd.DataFrame(
        {
            "segment": ["a", "a"],
            "variant": ["control", "treatment"],
            "converted": [0, None],
        }
    )
    with pytest.raises(ValueError, match="NaNs"):
        binary_segment_analysis(
            data, "segment", "variant", "converted", "control", "treatment"
        )
