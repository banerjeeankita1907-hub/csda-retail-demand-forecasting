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

## Deploy on Railway
Create a new Railway project from this GitHub repository. Railway reads `railway.json`; the start command regenerates the synthetic dataset and starts Streamlit on Railway's assigned `$PORT`. Generate a public domain in Railway's service networking settings after the first successful deployment.

## Main modules
- Historical sales analysis with filters
- Random Forest demand forecasting
- Seasonal-naive baseline comparison
- 14-day recursive forecast
- Illustrative inventory reorder recommendations
- CSV downloads and model evaluation
