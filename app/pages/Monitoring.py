"""Dashboard over reports/monitoring/summary.json (written by python -m src.monitor)."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

SUMMARY = Path(__file__).resolve().parents[2] / "reports/monitoring/summary.json"

st.set_page_config(page_title="Monitoring", page_icon="📈", layout="wide")
st.title("Model monitoring")
st.caption("Historical replay simulation, not live market data.")
if not SUMMARY.exists():
    st.info("No report yet. Run `python -m src.replay` and then `python -m src.monitor`.")
    st.stop()

summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
rolling = summary["rolling"]


def money(value):
    return "N/A" if value is None else f"${value:,.0f}"


st.caption(
    f"Model {', '.join(summary['model_versions'])} · invalid requests {summary['n_invalid_requests']} "
    f"({summary['invalid_rate']:.1%}) · batches `normal_*`: reserved homes in date order; "
    "`shift_*`: the largest of those homes, to simulate drift."
)

columns = st.columns(4)
columns[0].metric("Predictions", summary["n_predictions"])
columns[1].metric("Rolling MAE", money(rolling["MAE_USD"]), help=f"Baseline {money(summary['baseline']['MAE_USD'])}")
columns[2].metric("Rolling RMSE", money(rolling["RMSE_USD"]), help=f"Baseline {money(summary['baseline']['RMSE_USD'])}")
columns[3].metric("Interval coverage",
                  "N/A" if rolling["coverage_pct"] is None else f"{rolling['coverage_pct']:.1f}%")
for alert in rolling["alerts"]:
    st.error(alert)

series_path = SUMMARY.with_name("rolling.csv")
if series_path.exists():
    series = pd.read_csv(series_path, parse_dates=["revealed_at_utc"])
    window = summary["policy"]["window"]
    st.subheader("Rolling error as labels arrive")
    if series.empty:
        st.info(f"The chart starts after {window} matched labels.")
    else:
        for metric, column in zip(("MAE_USD", "RMSE_USD"), st.columns(2)):
            limit = summary["baseline"][metric] * (1 + summary["policy"]["error_increase"])
            chart = series.set_index("revealed_at_utc")[[metric]].assign(alert_limit=limit)
            column.markdown(f"**{metric.split('_')[0]} (USD), last {window} labels**")
            column.line_chart(chart, x_label="Simulated feedback arrival (UTC)",
                              color=["#1f77b4", "#d62728"])
        st.caption("Red line: alert limit (baseline + 20%). Each point shows a feedback wave.")

st.subheader("Batches")
batches = summary["batches"]
st.dataframe(pd.DataFrame([
    {"batch": b["batch"], "n": b["n"], "status": b["status"],
     "drifted": ", ".join(b["drifted_features"]), "reasons": "; ".join(b["reasons"]), **b["performance"]}
    for b in batches
]), hide_index=True)

st.subheader("Feature drift (PSI)")
psi = pd.DataFrame({b["batch"]: {r["feature"]: r["psi"] for r in b["drift"]} for b in batches})
key_features = [row["feature"] for row in batches[0]["drift"] if row["key_feature"]]
st.dataframe(psi.loc[key_features])
st.caption(f"Alert at PSI ≥ {summary['policy']['psi_alert']}.")
with st.expander("Context features (never trigger an alert)"):
    st.caption(
        "Calendar fields differ by construction because replay is later than training; "
        "interest rate and distances are simulated."
    )
    st.dataframe(psi.drop(index=key_features))
