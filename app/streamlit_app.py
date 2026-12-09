"""Streamlit entry point for the A/B Test Analyzer and Sample Size Calculator."""

import streamlit as st


def main() -> None:
    """Render the placeholder interface for the project tools."""
    st.set_page_config(
        page_title="A/B Test Analyzer & Sample Size Calculator",
        page_icon="📊",
        layout="wide",
    )
    st.title("A/B Test Analyzer & Sample Size Calculator")
    st.write(
        "Plan experiment sample sizes and analyze observed A/B test results."
    )

    planner_tab, analyzer_tab = st.tabs(
        ["1. Sample Size Planner", "2. Experiment Result Analyzer"]
    )

    with planner_tab:
        st.header("Sample Size Planner")
        st.info(
            "Enter a baseline conversion rate, minimum detectable effect, "
            "significance level, and target power to estimate sample size per variant."
        )

    with analyzer_tab:
        st.header("Experiment Result Analyzer")
        st.info(
            "Provide control and treatment counts or experiment observations to "
            "review sample ratio, frequentist results, and Bayesian estimates."
        )


if __name__ == "__main__":
    main()
