from pathlib import Path

from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).parents[1] / "streamlit_app.py"
APP_MODULE_PATH = Path(__file__).parents[1] / "app" / "streamlit_app.py"


def test_app_renders_planner_and_default_analyzer() -> None:
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)

    assert not app.exception
    assert [element.value for element in app.title] == [
        "A/B Test Experiment Calculator"
    ]
    assert len(app.get("plotly_chart")) >= 3


def test_app_module_runs_as_direct_entrypoint() -> None:
    app = AppTest.from_file(str(APP_MODULE_PATH)).run(timeout=60)

    assert not app.exception
    assert [element.value for element in app.title] == [
        "A/B Test Experiment Calculator"
    ]


def test_zero_conversion_and_equal_small_continuous_samples_render() -> None:
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    app.number_input(key="binary_control_successes").set_value(0)
    app.number_input(key="binary_treatment_successes").set_value(0)
    app.run(timeout=60)
    assert not app.exception

    app.radio(key="analyzer_metric_type").set_value("Continuous mean")
    app.run(timeout=60)
    app.number_input(key="continuous_control_n").set_value(2)
    app.number_input(key="continuous_treatment_n").set_value(2)
    app.number_input(key="continuous_control_std").set_value(0.0)
    app.number_input(key="continuous_treatment_std").set_value(0.0)
    app.number_input(key="continuous_control_mean").set_value(10.0)
    app.number_input(key="continuous_treatment_mean").set_value(10.0)
    app.run(timeout=60)

    assert not app.exception
    assert len(app.get("plotly_chart")) >= 3
