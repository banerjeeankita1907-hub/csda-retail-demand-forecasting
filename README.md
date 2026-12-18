# CSDA Retail Demand & Inventory Analytics Dashboard

A Streamlit application for retail sales exploration, machine-learning demand forecasting, model evaluation, and inventory replenishment recommendations.

## Important data note
The application generates a fully synthetic demonstration dataset on startup (7,300 daily observations across 10 store-product series). It does not use records from a real retailer or live inventory. Forecast dates follow the generated sample history and are not current market forecasts.

## Run locally
```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
python project.py
streamlit run app.py
```

## Publish a public website with Streamlit Community Cloud
1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
2. Authorize access to your public repositories, if asked.
3. Choose **Create app** → **Yup, I have an app**.
4. Select repository `banerjeeankita1907-hub/csda-retail-demand-forecasting`.
5. Select branch `main` and entrypoint `app.py`.
6. Choose a subdomain (optional) and click **Deploy**.
7. Wait for Streamlit's deployment logs to report that the app is running; then share the generated `*.streamlit.app` URL.

The repository already contains `requirements.txt`; the app trains the model and creates its synthetic demonstration data during startup. Streamlit Community Cloud requires GitHub authorization and repository admin permission to deploy an app.

## Deploy with Railway instead
Create a new Railway project from this GitHub repository. Railway reads `railway.json`; its start command regenerates the synthetic dataset and starts Streamlit on Railway's assigned `$PORT`. Generate a public domain in Railway's service networking settings after the first successful deployment.

## Main modules
- Historical sales analysis with filters
- Random Forest demand forecasting
- Seasonal-naive baseline comparison
- 14-day recursive forecast
- Illustrative inventory reorder recommendations
- CSV downloads and model evaluation

## Academic integrity
The results are measured on generated synthetic data. They are not evidence of a real company deployment, industry placement, or operational business impact.
