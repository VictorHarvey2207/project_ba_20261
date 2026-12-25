"""Drift, delayed-label error and retraining triggers from the API prediction log.

    python -m src.monitor                           # replay results
    python -m src.monitor --data data/monitoring    # live API log (with feedback.csv if any)
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.clean_data import load_clean_data
from src.feature_engineering import training_data

ROOT = Path(__file__).resolve().parents[1]
FEEDBACK_COLUMNS = ["prediction_id", "actual_price_usd", "revealed_at_utc"]
KEY_NUMERIC = ("GrLivArea", "LotArea", "TotalBsmtSF", "OverallQual", "YearBuilt", "GarageCars")
KEY_CATEGORIES = ("Neighborhood", "BldgType")
# Reported but never a trigger: they follow the calendar or the simulator.
CONTEXT = ("ReferenceYear", "ReferenceMonth", "LocalInterestRate", "DistanceToSchool",
           "DistanceToHospital", "DistanceToTransit")
CATEGORY_ALIASES = {"2fmCon": "2FmCon"}

POLICY = {
    "psi_alert": 0.25,
    "error_increase": 0.20,
    "coverage_min": 0.85,
    "invalid_rate_max": 0.05,
    "consecutive_drift_batches": 2,
    "min_drift_n": 50,
    "min_label_n": 50,
    "window": 50,
}


def read_jsonl(path):
    """Return the parsed lines and the number of unreadable ones."""
    rows, bad = [], 0
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad


def predictions_table(records):
    """One row per unique prediction_id, with the model inputs as columns."""
    rows, seen = [], set()
    for record in records:
        if record["prediction_id"] in seen:
            continue
        seen.add(record["prediction_id"])
        rows.append({
            **record["model_inputs"],
            **{k: record[k] for k in ("prediction_id", "timestamp_utc", "model_version",
                                      "estimated_price", "lower_bound", "upper_bound")},
            "batch": record.get("batch", "live"),
        })
    return pd.DataFrame(rows)


def match_feedback(predictions, feedback):
    """Return valid labelled predictions in feedback arrival order and count rejected rows."""
    counts = {"unknown_id": 0, "invalid_price": 0, "invalid_timestamp": 0,
              "duplicate": 0, "conflicting": 0}
    frame = feedback.reindex(columns=FEEDBACK_COLUMNS).copy()
    frame["actual_price_usd"] = pd.to_numeric(frame["actual_price_usd"], errors="coerce")
    valid = np.isfinite(frame["actual_price_usd"]) & frame["actual_price_usd"].gt(0)
    counts["invalid_price"] = int((~valid).sum())
    frame = frame[valid]
    known = frame["prediction_id"].isin(predictions["prediction_id"])
    counts["unknown_id"] = int((~known).sum())
    frame = frame[known].merge(predictions[["prediction_id", "timestamp_utc"]], on="prediction_id")
    frame["revealed_at_utc"] = pd.to_datetime(frame["revealed_at_utc"], format="ISO8601",
                                             utc=True, errors="coerce")
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], format="ISO8601",
                                             utc=True, errors="coerce")
    delayed = frame["revealed_at_utc"].gt(frame["timestamp_utc"])
    counts["invalid_timestamp"] = int((~delayed).sum())
    frame = frame[delayed].sort_values("revealed_at_utc")
    prices = frame.groupby("prediction_id")["actual_price_usd"].nunique()
    conflicting = set(prices[prices > 1].index)
    counts["conflicting"] = int(frame["prediction_id"].isin(conflicting).sum())
    frame = frame[~frame["prediction_id"].isin(conflicting)]
    counts["duplicate"] = int(frame.duplicated("prediction_id").sum())
    frame = frame.drop_duplicates("prediction_id")
    matched = predictions.merge(frame[FEEDBACK_COLUMNS], on="prediction_id")
    matched["timestamp_utc"] = pd.to_datetime(matched["timestamp_utc"], format="ISO8601", utc=True)
    return matched.sort_values(["revealed_at_utc", "timestamp_utc", "prediction_id"]), counts


def psi(expected, actual):
    """Population stability index of two count vectors, with add-half smoothing."""
    expected = np.asarray(expected, float) + 0.5
    actual = np.asarray(actual, float) + 0.5
    e, a = expected / expected.sum(), actual / actual.sum()
    return float(((a - e) * np.log(a / e)).sum())


def numeric_psi(reference, current):
    """Quintile bins of the training values, so small batches are not mostly noise."""
    edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, 6)))[1:-1]
    bins = len(edges) + 1

    def count(values):
        return np.bincount(np.searchsorted(edges, values.dropna(), side="right"), minlength=bins)

    return psi(count(reference), count(current))


def categorical_psi(reference, current):
    """Categories under 5% of training share one bin; unseen ones have their own."""
    share = reference.value_counts(normalize=True)
    common = list(share[share >= 0.05].index)

    def count(values):
        values = values.replace(CATEGORY_ALIASES)
        kept = values.where(values.isin(common), "_rare")
        kept = kept.where(values.isin(share.index), "_unseen")
        return kept.value_counts().reindex([*common, "_rare", "_unseen"], fill_value=0)

    return psi(count(reference), count(current))


def drift_table(reference, current):
    rows = []
    for feature in (*KEY_NUMERIC, *KEY_CATEGORIES, *CONTEXT):
        categorical = feature in KEY_CATEGORIES
        value = None
        if len(current) >= POLICY["min_drift_n"]:
            measure = categorical_psi if categorical else numeric_psi
            value = round(measure(reference[feature], current[feature]), 4)
        rows.append({"feature": feature, "key_feature": feature not in CONTEXT,
                     "n": len(current), "psi": value,
                     "drift": bool(value is not None and feature not in CONTEXT
                                   and value >= POLICY["psi_alert"])})
    return rows


def performance(matched):
    """Error and interval coverage; None when there are too few labels."""
    result = {"n_labelled": len(matched), "MAE_USD": None, "RMSE_USD": None,
              "coverage_pct": None, "MAPE_pct": None, "mean_actual_price_usd": None}
    if len(matched) < POLICY["min_label_n"]:
        return result
    actual = matched["actual_price_usd"]
    error = matched["estimated_price"] - actual
    inside = actual.between(matched["lower_bound"], matched["upper_bound"])
    result.update(MAE_USD=round(float(error.abs().mean()), 2),
                  RMSE_USD=round(float(np.sqrt((error ** 2).mean())), 2),
                  coverage_pct=round(float(inside.mean() * 100), 2),
                  MAPE_pct=round(float((error.abs() / actual).mean() * 100), 2),
                  mean_actual_price_usd=round(float(actual.mean()), 2))
    return result


def performance_alerts(result, baseline):
    if result["MAE_USD"] is None:
        return []
    alerts = []
    for metric in ("MAE_USD", "RMSE_USD"):
        limit = baseline[metric] * (1 + POLICY["error_increase"])
        if result[metric] > limit:
            alerts.append(f"{metric} {result[metric]:,.0f} is above {limit:,.0f}")
    if result["coverage_pct"] < POLICY["coverage_min"] * 100:
        alerts.append(f"coverage {result['coverage_pct']:.1f}% is below {POLICY['coverage_min']:.0%}")
    return alerts


def rolling_series(matched, window=POLICY["window"]):
    """Summarize the latest labels after each distinct feedback arrival time."""
    matched = matched.reset_index(drop=True)
    error = matched["estimated_price"] - matched["actual_price_usd"]
    series = pd.DataFrame({
        "revealed_at_utc": matched["revealed_at_utc"],
        "n_labels": np.arange(1, len(matched) + 1),
        "MAE_USD": error.abs().rolling(window).mean(),
        "RMSE_USD": np.sqrt((error ** 2).rolling(window).mean()),
    })
    series = series.drop_duplicates("revealed_at_utc", keep="last").dropna()
    return series.round({"MAE_USD": 2, "RMSE_USD": 2})


def analyse(predictions, feedback, reference, baseline, invalid_requests=0):
    """Evaluate each batch in order of its first prediction, then the rolling window."""
    matched, rejected = match_feedback(predictions, feedback)
    batches, previous_drift, streak = [], set(), {}
    order = predictions.sort_values("timestamp_utc", kind="stable")
    for name in order["batch"].unique():
        current = predictions[predictions["batch"].eq(name)]
        drift = drift_table(reference, current)
        drifted = {row["feature"] for row in drift if row["drift"]}
        persistent = sorted(drifted & previous_drift)
        previous_drift = drifted
        result = performance(matched[matched["batch"].eq(name)])
        reasons = performance_alerts(result, baseline)
        if persistent:
            reasons.append("drift in two consecutive batches: " + ", ".join(persistent))
        streak[name] = reasons
        status = "review_retraining" if reasons else "watch" if drifted else "ok"
        if len(current) < POLICY["min_drift_n"]:
            status = "insufficient_data"
        batches.append({"batch": name, "n": len(current), "status": status, "reasons": reasons,
                        "drifted_features": sorted(drifted), "performance": result, "drift": drift})

    recent = matched.tail(POLICY["window"])
    rolling = performance(recent)
    total = len(predictions) + invalid_requests
    invalid_rate = invalid_requests / total if total else 0.0
    alerts = performance_alerts(rolling, baseline)
    if invalid_rate > POLICY["invalid_rate_max"]:
        alerts.append(f"invalid request rate {invalid_rate:.1%}: check the client and the input form")
    return {
        "model_versions": sorted(predictions["model_version"].unique()),
        "n_predictions": len(predictions),
        "n_invalid_requests": invalid_requests,
        "invalid_rate": round(invalid_rate, 4),
        "rejected_feedback": rejected,
        "baseline": {k: round(baseline[k], 2) for k in ("MAE_USD", "RMSE_USD")},
        "policy": POLICY,
        "rolling": {**rolling, "alerts": alerts},
        "batches": batches,
    }


def html_report(summary):
    def table(rows):
        return pd.DataFrame(rows).to_html(index=False, na_rep="N/A", border=1)

    parts = ["<!doctype html><meta charset='utf-8'><title>Monitoring report</title>",
             "<h1>Monitoring report</h1>",
             f"<p>Model {html.escape(', '.join(summary['model_versions']))}. "
             f"{summary['n_predictions']} predictions, {summary['n_invalid_requests']} invalid requests.</p>",
             "<h2>Rolling window by feedback arrival time</h2>", table([{**summary["rolling"],
                                              "alerts": "; ".join(summary["rolling"]["alerts"]) or "none"}])]
    for batch in summary["batches"]:
        parts += [f"<h2>{html.escape(batch['batch'])}: {batch['status']}</h2>",
                  f"<p>{html.escape('; '.join(batch['reasons']) or 'No retraining reason.')}</p>",
                  table([batch["performance"]]), table(batch["drift"])]
    parts += [
        "<h2>Method</h2><ul>",
        "<li>Reference: training inputs of the deployed model version.</li>",
        "<li>PSI: numeric features in training quintiles; categories under 5% of training pooled as "
        "one bin; values never seen in training have their own bin; add-half smoothing.</li>",
        f"<li>Drift needs at least {POLICY['min_drift_n']} rows and error at least "
        f"{POLICY['min_label_n']} matched labels, otherwise N/A.</li></ul>",
        "<h2>Limitations</h2><ul>",
        "<li>Historical replay simulation, not live market data.</li>",
        "<li>Shifted batches reuse replay homes; they are a scenario, not new evidence.</li>",
        "<li>Dollar errors grow with house price, so compare percentage error before concluding "
        "that the model got worse.</li>",
        "<li>Calendar, interest rate and distances are shown but never trigger an alert.</li></ul>",
    ]
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/monitoring/replay")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/monitoring")
    args = parser.parse_args()

    records, bad = read_jsonl(args.data / "prediction_logs.jsonl")
    if not records:
        raise SystemExit("No predictions logged yet: N/A.")
    invalid, _ = read_jsonl(args.data / "invalid_requests.jsonl")
    feedback_path = args.data / "feedback.csv"
    feedback = (pd.read_csv(feedback_path) if feedback_path.exists()
                else pd.DataFrame(columns=FEEDBACK_COLUMNS))
    reference, _ = training_data(load_clean_data())
    test = json.loads((ROOT / "reports/final_evaluation.json").read_text(encoding="utf-8"))["test"]

    predictions = predictions_table(records)
    summary = analyse(predictions, feedback, reference, test, len(invalid))
    summary["unreadable_log_lines"] = bad
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output / "drift.html").write_text(html_report(summary), encoding="utf-8")
    pd.DataFrame(
        [{"batch": b["batch"], "status": b["status"], **b["performance"]} for b in summary["batches"]]
    ).to_csv(args.output / "performance.csv", index=False)
    matched, _ = match_feedback(predictions, feedback)
    rolling_series(matched).to_csv(args.output / "rolling.csv", index=False)
    for batch in summary["batches"]:
        print(batch["batch"], batch["n"], batch["status"], batch["performance"]["MAE_USD"],
              batch["drifted_features"], batch["reasons"])
    print("rolling", summary["rolling"])


if __name__ == "__main__":
    main()
