# Deploying the Streamlit app

ABTest Lab is prepared for Streamlit Community Cloud. No raw dataset, secret,
database, or local absolute path is needed to start the calculator. Its entry
point is the root `streamlit_app.py`, which imports the UI from
`app/streamlit_app.py`; all Python dependencies are declared in the root
`requirements.txt`.

## Publish on Streamlit Community Cloud

1. Push the repository to GitHub and confirm the branch to deploy is `main`.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) and choose
   **Create app** → **Yup, I have an app**.
3. Select repository `Awaisbacha55/ab-test-calculator-and-analysis`, branch
   `main`, and entrypoint file `streamlit_app.py`.
4. In **Advanced settings**, choose Python 3.12. This matches the documented
   local environment. No secrets are required for the current app.
5. Deploy, wait for the build to finish, and open the generated
   `*.streamlit.app` URL.
6. Smoke-test both tabs in the hosted app, then paste the URL into the Live
   app placeholder in `README.md`.

Community Cloud uses the repository root as the working directory and can
install dependencies from the root `requirements.txt` even when the UI code
is in a subdirectory. The root entry point keeps the configured deployment
path simple. See the [official deployment
guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
for current UI details.

## Local production-like smoke test

From the repository root with the Python 3.12 environment active:

```powershell
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
streamlit run streamlit_app.py
```

Verify the planner renders its sample-size curve and the analyzer renders
binary and continuous results. The automated `AppTest` tests cover the default
screen, zero conversions, and equal two-observation continuous groups.

No `.streamlit/config.toml` is required for the current app. Add one only if
the deployed app needs explicit theme or server settings; do not put secrets
in a committed config file.
