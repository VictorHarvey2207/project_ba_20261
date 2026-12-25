"""Charts from reports/insights/ (written by python -m src.insights)."""
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parents[2] / "reports/insights"

st.set_page_config(page_title="Market insights", page_icon="📊", layout="wide")
st.title("Market insights")
st.caption(
    "Historical sales in Ames, Iowa, 2006-2010, training homes only. Not current market prices. "
    "Distances, renovation history and interest rate are simulated."
)
if not (DATA / "feature_importance.csv").exists():
    st.info("No data yet. Run `python -m src.insights`.")
    st.stop()


def price_chart(title, filename, column, label, sort):
    table = pd.read_csv(DATA / filename)
    table["order"] = range(len(table))  # file order, used for ordered groups such as age bands
    st.subheader(title)
    st.bar_chart(table, x=column, y="median_price", x_label=label, y_label="Median sale price (USD)",
                 horizontal=True, sort=sort, height=max(280, 28 * len(table)))
    with st.expander("Sample sizes and price ranges"):
        st.dataframe(table.drop(columns="order"), hide_index=True)


price_chart("Price by neighborhood", "price_by_neighborhood.csv", "neighborhood", "Neighborhood", "-median_price")
price_chart("Price by building type", "price_by_building_type.csv", "building_type", "Building type", "-median_price")
price_chart("Price by house age at sale", "price_by_house_age.csv", "house_age_years", "Age (years)", "order")

st.subheader("What the model relies on")
importance = pd.read_csv(DATA / "feature_importance.csv").head(10)
importance["source"] = importance["simulated"].map({True: "simulated", False: "recorded"})
st.bar_chart(importance, x="feature", y="rmse_increase_usd", x_label="Input",
             y_label="Increase in error (RMSE, USD) when shuffled", horizontal=True, sort="-rmse_increase_usd", height=360)
st.caption(
    "Permutation importance on 5-fold validation data. It shows what the model uses, not what causes "
    "prices; related inputs share their importance."
)
