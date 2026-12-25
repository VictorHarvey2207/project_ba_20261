"""Send the reserved replay homes through a running API, then reveal their prices.

    uvicorn api.main:app --port 8000
    python -m src.replay --url http://localhost:8000

Batches: two chronological halves (normal), then two batches of the largest replay
homes (shifted composition). Inputs and prices stay paired; no value is modified.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import requests

from src.clean_data import load_clean_data
from src.feature_engineering import RAW_FIELDS, historical_inputs

ROOT = Path(__file__).resolve().parents[1]
FIELDS = {
    "neighborhood": "Neighborhood", "living_area": "GrLivArea", "lot_area": "LotArea",
    "basement_area": "TotalBsmtSF", "overall_quality": "OverallQual", "overall_condition": "OverallCond",
    "year_built": "YearBuilt", "year_remodeled": "YearRemodAdd", "bedrooms": "BedroomAbvGr",
    "full_bathrooms": "FullBath", "half_bathrooms": "HalfBath", "garage_cars": "GarageCars",
    "reference_year": "ReferenceYear", "reference_month": "ReferenceMonth",
    "distance_to_school_km": "DistanceToSchool", "distance_to_hospital_km": "DistanceToHospital",
    "distance_to_transit_km": "DistanceToTransit", "renovation_count": "RenovationCount",
    "local_interest_rate": "LocalInterestRate",
}


def payload(row):
    """API request for one cleaned record; missing values are left out."""
    body = {}
    for key, column in FIELDS.items():
        value = row[column]
        if pd.notna(value):
            body[key] = value.item() if hasattr(value, "item") else value
    body["building_type"] = {"2FmCon": "2fmCon"}.get(row["BldgType"], row["BldgType"])
    body["renovation_level"] = {"Absent": "None"}.get(row["RenovationLevel"], row["RenovationLevel"])
    return body


def replay_rows(clean):
    held_out = clean[clean["partition"].eq("replay")]
    rows = historical_inputs(held_out).assign(Id=held_out["Id"])
    return rows.sort_values(["ReferenceYear", "ReferenceMonth", "Id"])


def batches(rows):
    half = len(rows) // 2
    largest = rows.sort_values(["GrLivArea", "Id"], ascending=[False, True]).head(140)
    largest = largest.sort_values(["ReferenceYear", "ReferenceMonth", "Id"])
    return {
        "normal_1": rows.iloc[:half], "normal_2": rows.iloc[half:],
        "shift_1": largest.iloc[:70], "shift_2": largest.iloc[70:],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--output", type=Path, default=ROOT / "data/monitoring/replay")
    args = parser.parse_args()

    clean = load_clean_data()
    rows = replay_rows(clean)
    assert set(RAW_FIELDS) <= set(rows.columns)
    logged, manifest, skipped = [], [], []
    with requests.Session() as session:
        for name, group in batches(rows).items():
            for _, row in group.iterrows():
                response = session.post(f"{args.url.rstrip('/')}/predict", json=payload(row), timeout=60)
                if response.status_code == 422:
                    skipped.append(int(row["Id"]))
                    continue
                response.raise_for_status()
                record = {**response.json(), "batch": name, "source": "replay_simulation"}
                logged.append(record)
                manifest.append({"batch": name, "Id": int(row["Id"]), "prediction_id": record["prediction_id"]})

    if not logged:
        raise SystemExit("No replay predictions accepted by the API.")

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "prediction_logs.jsonl").open("w", encoding="utf-8") as sink:
        sink.writelines(json.dumps(record) + "\n" for record in logged)

    # Read held-out prices only after saving every prediction.
    prices = pd.read_csv(ROOT / "data/processed/merged_data.csv", usecols=["Id", "SalePrice"])
    feedback = pd.DataFrame(manifest).merge(prices, on="Id", validate="many_to_one")
    feedback = feedback.rename(columns={"SalePrice": "actual_price_usd"})
    # Simulate waves after the last prediction, with overlapping delays between groups.
    position = pd.RangeIndex(len(feedback))
    delay_days = position // 25 + 3 - position % 3
    replay_end = pd.to_datetime([record["timestamp_utc"] for record in logged],
                                format="ISO8601", utc=True).max().ceil("s")
    feedback["revealed_at_utc"] = replay_end + pd.to_timedelta(delay_days, unit="D")
    feedback["source"] = "replay_simulation"
    feedback[["prediction_id", "actual_price_usd", "revealed_at_utc", "source"]].to_csv(
        args.output / "feedback.csv", index=False)
    report = ROOT / "reports/monitoring"
    report.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest)[["batch", "Id"]].to_csv(report / "replay_manifest.csv", index=False)
    print(f"{len(logged)} predictions, {len(skipped)} rejected by validation: {sorted(set(skipped))}")


if __name__ == "__main__":
    main()
