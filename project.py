"""Reproducible synthetic retail demand forecasting prototype."""
from __future__ import annotations
import math
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent
SEED = 42
PRODUCTS = {
    "P001": {"name": "Rice 5kg", "base": 24, "price": 420.0},
    "P002": {"name": "Cooking Oil 1L", "base": 31, "price": 145.0},
    "P003": {"name": "Wheat Flour 5kg", "base": 19, "price": 250.0},
    "P004": {"name": "Milk 1L", "base": 58, "price": 62.0},
    "P005": {"name": "Tea 250g", "base": 16, "price": 135.0},
}
STORES = {"S001": 1.00, "S002": 0.78}
FEATURES = [
    "day_of_week", "month", "day_of_month", "is_weekend", "price",
    "promotion", "lag_7", "lag_14", "lag_28", "rolling_mean_7",
    "rolling_mean_28", "store_factor", "product_base"
]

def generate_data():
    dates = pd.date_range("2024-01-01", periods=730, freq="D")
    rows, rng = [], np.random.default_rng(SEED)
    for store_id, store_factor in STORES.items():
        for product_id, p in PRODUCTS.items():
            for i, date in enumerate(dates):
                dow = date.dayofweek
                weekly = 1.0 + (0.13 if dow in [4, 5, 6] else -0.035)
                annual = 1.0 + 0.12 * math.sin(2 * math.pi * date.dayofyear / 365.25)
                trend = 1.0 + 0.00018 * i
                promotion = int(rng.random() < 0.11)
                price = p["price"] * (1.0 + rng.normal(0, 0.012) - 0.045 * promotion)
                price_effect = max(0.82, 1.0 - 0.65 * (price / p["price"] - 1.0))
                demand = p["base"] * store_factor * weekly * annual * trend * price_effect * (1 + 0.20 * promotion)
                units = int(max(0, round(demand + rng.normal(0, max(2.2, p["base"] * 0.11)))))
                rows.append({"date": date, "store_id": store_id, "product_id": product_id,
                             "product_name": p["name"], "units_sold": units,
                             "unit_price": round(float(price), 2), "promotion": promotion})
    return pd.DataFrame(rows).sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)

def add_features(df):
    out = df.copy()
    out["price"] = out["unit_price"]
    out["day_of_week"] = out.date.dt.dayofweek
    out["month"] = out.date.dt.month
    out["day_of_month"] = out.date.dt.day
    out["is_weekend"] = (out.day_of_week >= 5).astype(int)
    out["store_factor"] = out.store_id.map(STORES)
    out["product_base"] = out.product_id.map({k: v["base"] for k, v in PRODUCTS.items()})
    grouped = out.groupby(["store_id", "product_id"], sort=False).units_sold
    out["lag_7"] = grouped.shift(7)
    out["lag_14"] = grouped.shift(14)
    out["lag_28"] = grouped.shift(28)
    out["rolling_mean_7"] = grouped.transform(lambda s: s.shift(1).rolling(7).mean())
    out["rolling_mean_28"] = grouped.transform(lambda s: s.shift(1).rolling(28).mean())
    return out.dropna(subset=FEATURES).reset_index(drop=True)

def score(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y, pred))),
        "WAPE_pct": float(np.abs(y-pred).sum() / max(1, np.abs(y).sum()) * 100),
        "sMAPE_pct": float(np.mean(2*np.abs(y-pred)/(np.abs(y)+np.abs(pred)+1e-8))*100)
    }

def future_features(history, store_id, product_id, date, price):
    g = history[(history.store_id == store_id) & (history.product_id == product_id)].sort_values("date")
    vals = g.units_sold.to_numpy()
    lag = lambda n: float(vals[-n]) if len(vals) >= n else float(np.mean(vals))
    return {"day_of_week": date.dayofweek, "month": date.month, "day_of_month": date.day,
            "is_weekend": int(date.dayofweek >= 5), "price": price, "promotion": 0,
            "lag_7": lag(7), "lag_14": lag(14), "lag_28": lag(28),
            "rolling_mean_7": float(np.mean(vals[-7:])), "rolling_mean_28": float(np.mean(vals[-28:])),
            "store_factor": STORES[store_id], "product_base": PRODUCTS[product_id]["base"]}

def main():
    raw = generate_data()
    raw.to_csv(ROOT / "synthetic_retail_sales.csv", index=False)
    feat = add_features(raw)
    cutoff = raw.date.max() - pd.Timedelta(days=27)
    train, test = feat[feat.date < cutoff], feat[feat.date >= cutoff]
    model = RandomForestRegressor(n_estimators=220, max_depth=13, min_samples_leaf=3,
                                  random_state=SEED, n_jobs=1)
    model.fit(train[FEATURES], train.units_sold)
    preds = np.maximum(0, model.predict(test[FEATURES]))
    baseline = np.maximum(0, test.lag_7.to_numpy())
    y = test.units_sold.to_numpy()
    comparison = pd.DataFrame([
        {"Model": "Seasonal-naive (lag 7)", **score(y, baseline)},
        {"Model": "Random Forest", **score(y, preds)}
    ])
    comparison.to_csv(ROOT / "model_metrics.csv", index=False)
    test_out = test[["date", "store_id", "product_id", "product_name", "units_sold"]].copy()
    test_out["random_forest_prediction"] = np.round(preds, 2)
    test_out["lag7_baseline_prediction"] = np.round(baseline, 2)
    test_out.to_csv(ROOT / "test_predictions.csv", index=False)
    perm = permutation_importance(model, test[FEATURES], test.units_sold,
                                  n_repeats=5, random_state=SEED, n_jobs=1,
                                  scoring="neg_mean_absolute_error")
    importance = pd.DataFrame({"feature": FEATURES, "importance": perm.importances_mean})
    importance.sort_values("importance", ascending=False).to_csv(ROOT / "feature_importance.csv", index=False)

    history, forecast_rows = raw.copy(), []
    future_dates = pd.date_range(raw.date.max() + pd.Timedelta(days=1), periods=14, freq="D")
    for store_id in STORES:
        for product_id, p in PRODUCTS.items():
            for dt in future_dates:
                f = future_features(history, store_id, product_id, dt, float(p["price"]))
                pred = max(0.0, float(model.predict(pd.DataFrame([f])[FEATURES])[0]))
                forecast_rows.append({"date": dt, "store_id": store_id, "product_id": product_id,
                                      "product_name": p["name"], "forecast_units": pred})
                history = pd.concat([history, pd.DataFrame([{
                    "date": dt, "store_id": store_id, "product_id": product_id,
                    "product_name": p["name"], "units_sold": int(round(pred)),
                    "unit_price": float(p["price"]), "promotion": 0
                }])], ignore_index=True)
    forecast = pd.DataFrame(forecast_rows)
    forecast.to_csv(ROOT / "next_14_day_forecast.csv", index=False)

    rng = np.random.default_rng(SEED + 99)
    residual = y - preds
    residual_sd = float(np.std(residual, ddof=1))
    reorder_rows = []
    for store_id in STORES:
        for product_id, p in PRODUCTS.items():
            f = forecast[(forecast.store_id == store_id) & (forecast.product_id == product_id)]
            next7, next14 = float(f.head(7).forecast_units.sum()), float(f.forecast_units.sum())
            safety = 1.645 * residual_sd * math.sqrt(7)
            reorder_point = next7 + safety
            stock = int(round(next14 * rng.uniform(0.20, 1.40)))
            order_qty = max(0, int(math.ceil(next14 + safety - stock))) if stock < reorder_point else 0
            reorder_rows.append({"store_id": store_id, "product_id": product_id, "product_name": p["name"],
                "on_hand_units_demo": stock, "forecast_next_7_days": round(next7, 1),
                "forecast_next_14_days": round(next14, 1), "estimated_safety_stock": round(safety, 1),
                "reorder_point": round(reorder_point, 1), "recommended_order_qty": order_qty,
                "action": "REORDER" if stock < reorder_point else "MONITOR"})
    reorder = pd.DataFrame(reorder_rows).sort_values(["action", "recommended_order_qty"], ascending=[True, False])
    reorder.to_csv(ROOT / "reorder_recommendations.csv", index=False)

    rf, base = score(y, preds), score(y, baseline)
    summary = {"rows": int(len(raw)), "series": 10, "date_start": str(raw.date.min().date()),
        "date_end": str(raw.date.max().date()), "train_rows": int(len(train)), "test_rows": int(len(test)),
        "cutoff": str(cutoff.date()), "rf": rf, "baseline": base,
        "mae_improvement_pct": (base["MAE"]-rf["MAE"])/base["MAE"]*100,
        "reorder_count": int((reorder.action == "REORDER").sum()),
        "total_suggested_units": int(reorder.recommended_order_qty.sum()), "residual_sd": residual_sd,
        "top_features": importance.head(5).to_dict("records")}
    with open(ROOT / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
