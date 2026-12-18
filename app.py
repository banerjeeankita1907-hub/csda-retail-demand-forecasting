from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st
import project

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Retail Demand & Inventory Analytics", page_icon="📦", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:1.4rem}
.hero{padding:1.35rem 1.5rem;border-radius:16px;background:linear-gradient(110deg,#10253f,#1d5671);color:white}
.hero h1{color:white;margin:0 0 .35rem 0}.hero p{color:#e1edf5;margin:0}
.notice{border:1px solid #d6a94a;background:rgba(245,190,65,.12);padding:.8rem 1rem;border-radius:10px;margin-top:1rem}
[data-testid="stMetric"]{border:1px solid rgba(128,128,128,.22);border-radius:12px;padding:.8rem}
</style>
<div class="hero"><h1>Retail Demand Forecasting & Inventory Decision Support</h1>
<p>Machine-learning demonstration · Sales analytics · 14-day demand projection · Replenishment planning</p></div>
<div class="notice"><b>Academic demonstration only:</b> all sales and inventory records are synthetically generated. They do not represent a real retailer, customer, supplier, or live inventory system. Forecasts follow the sample history ending 30 December 2025.</div>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Generating synthetic dataset and training the forecasting model…")
def load():
    project.main()
    names = ["synthetic_retail_sales.csv","model_metrics.csv","next_14_day_forecast.csv",
             "reorder_recommendations.csv","feature_importance.csv","test_predictions.csv"]
    data = {n: pd.read_csv(ROOT/n) for n in names}
    with open(ROOT/"results_summary.json", encoding="utf-8") as f:
        data["summary"] = json.load(f)
    for n in ["synthetic_retail_sales.csv","next_14_day_forecast.csv","test_predictions.csv"]:
        data[n]["date"] = pd.to_datetime(data[n]["date"])
    return data

try:
    D = load()
except Exception as e:
    st.error(f"Unable to generate the demonstration: {e}")
    st.stop()

sales=D["synthetic_retail_sales.csv"]; metrics=D["model_metrics.csv"]
forecast=D["next_14_day_forecast.csv"]; reorder=D["reorder_recommendations.csv"]
importance=D["feature_importance.csv"]; predictions=D["test_predictions.csv"]; summary=D["summary"]

with st.sidebar:
    st.header("Dashboard filters")
    stores=["All stores"]+sorted(sales.store_id.unique().tolist())
    products=["All products"]+sorted(sales.product_name.unique().tolist())
    store=st.selectbox("Store",stores); product=st.selectbox("Product",products)
    st.divider()
    st.caption(f"{len(sales):,} generated observations · {sales.date.min():%d %b %Y} – {sales.date.max():%d %b %Y}")
    st.caption("Fixed random seed: 42")

def filtered(df):
    x=df.copy()
    if "store_id" in x and store!="All stores": x=x[x.store_id==store]
    if "product_name" in x and product!="All products": x=x[x.product_name==product]
    return x

s=filtered(sales); f=filtered(forecast); r=filtered(reorder); p=filtered(predictions)
rf=float(metrics.loc[metrics.Model=="Random Forest","MAE"].iloc[0])
base=float(metrics.loc[metrics.Model.str.contains("Seasonal-naive",regex=False),"MAE"].iloc[0])
a,b,c,d=st.columns(4)
a.metric("Sales observations",f"{len(sales):,}")
b.metric("Random Forest MAE",f"{rf:.2f} units/day")
c.metric("MAE improvement",f"{(base-rf)/base*100:.1f}%")
d.metric("Reorder flags",int((reorder.action=="REORDER").sum()))

sales_tab,forecast_tab,inventory_tab,model_tab,data_tab=st.tabs(
    ["📈 Sales analysis","🔮 Demand forecast","📦 Inventory actions","🧠 Model evaluation","🗂️ Data explorer"])
with sales_tab:
    st.subheader("Historical sales pattern")
    daily=s.groupby("date",as_index=False).units_sold.sum()
    st.plotly_chart(px.line(daily,x="date",y="units_sold",title="Daily units sold"),use_container_width=True)
    x=s.groupby("product_name",as_index=False).units_sold.sum().sort_values("units_sold",ascending=False)
    st.plotly_chart(px.bar(x,x="product_name",y="units_sold",title="Units sold by product"),use_container_width=True)
    x=s.assign(weekday=s.date.dt.day_name()).groupby("weekday",as_index=False).units_sold.mean()
    order=["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    x["weekday"]=pd.Categorical(x.weekday,categories=order,ordered=True);x=x.sort_values("weekday")
    st.plotly_chart(px.bar(x,x="weekday",y="units_sold",title="Average demand by weekday"),use_container_width=True)
with forecast_tab:
    st.subheader("14-day recursive demand projection")
    x=f.groupby("date",as_index=False).forecast_units.sum()
    st.plotly_chart(px.line(x,x="date",y="forecast_units",markers=True,title="Projected demand"),use_container_width=True)
    st.caption("Forecast dates are relative to the sample history ending 30 December 2025, not current live forecasts.")
    st.dataframe(f.sort_values(["date","store_id","product_name"]),use_container_width=True,hide_index=True)
    st.download_button("Download forecast CSV",f.to_csv(index=False).encode(),"filtered_forecast.csv")
with inventory_tab:
    st.subheader("Inventory replenishment recommendations")
    x,y,z=st.columns(3)
    x.metric("Reorder flags",int((r.action=="REORDER").sum()))
    y.metric("Suggested order quantity",f"{int(r.recommended_order_qty.sum()):,} units")
    z.metric("Items monitored",len(r))
    st.caption("On-hand stock is a synthetic snapshot. Safety-stock logic is illustrative and must be recalibrated with real lead times, service levels, costs, and stock records.")
    st.dataframe(r.sort_values(["action","recommended_order_qty"],ascending=[True,False]),use_container_width=True,hide_index=True)
    st.download_button("Download replenishment CSV",r.to_csv(index=False).encode(),"filtered_reorder_recommendations.csv")
    if not r.empty:
        st.plotly_chart(px.bar(r,x="recommended_order_qty",y="product_name",color="store_id",orientation="h",title="Suggested order quantities"),use_container_width=True)
with model_tab:
    st.subheader("Time-ordered hold-out evaluation")
    st.dataframe(metrics.round(3),use_container_width=True,hide_index=True)
    long=metrics.melt(id_vars="Model",value_vars=["MAE","RMSE"],var_name="Metric",value_name="Error")
    st.plotly_chart(px.bar(long,x="Metric",y="Error",color="Model",barmode="group",title="Model prediction error (lower is better)"),use_container_width=True)
    st.plotly_chart(px.bar(importance.head(10).sort_values("importance"),x="importance",y="feature",orientation="h",title="Permutation feature importance"),use_container_width=True)
    st.caption("Feature importance is a model diagnostic, not evidence of causal influence.")
with data_tab:
    st.subheader("Historical records")
    st.dataframe(s.sort_values("date",ascending=False),use_container_width=True,hide_index=True)
    st.download_button("Download filtered sales CSV",s.to_csv(index=False).encode(),"filtered_sales.csv")
    st.subheader("Reproducibility")
    st.json({"random_seed":42,"model":"RandomForestRegressor","holdout_days":28,"forecast_days":14,
             "dataset":"synthetic, generated at application start"})
st.divider()
st.caption("B.S. Computer Science and Data Analytics · BO CDA 210 Summer Industry Project prototype · Not for operational inventory decisions.")
