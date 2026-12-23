"""Calibrate the selected model and evaluate the locked test exactly once."""
import csv
import hashlib
import json
import math
import subprocess
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from src.clean_data import load_clean_data
from src.feature_engineering import historical_inputs
from src.train import scores

ROOT = Path(__file__).resolve().parents[1]
SELECTION_COMMIT = "66c526c20d87023bf369f5fe0dbe150d3d7cc038"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def labels_for(path, ids):
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if int(row["Id"]) in ids:
                labels[int(row["Id"])] = float(row["SalePrice"])
    if set(labels) != ids or any(not np.isfinite(v) or v <= 0 for v in labels.values()):
        raise ValueError("Missing or invalid labels for reserved IDs.")
    return labels


def predict(model, inputs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories.*", category=UserWarning)
        values = np.maximum(model.predict(inputs), 0)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite prediction.")
    return values


def main():
    report = ROOT / "reports/final_evaluation.json"
    calibration_file = ROOT / "models/interval_calibration.json"
    if report.exists() or calibration_file.exists():
        raise RuntimeError("Evaluation already exists; do not rerun against the locked test.")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if commit != SELECTION_COMMIT:
        raise RuntimeError("Selection commit changed; verify the locked protocol before evaluation.")
    meta = json.loads((ROOT / "models/model_metadata.json").read_text(encoding="utf-8"))
    model_path = ROOT / "models/model_pipeline.joblib"
    clean_path = ROOT / "data/processed/clean_data.csv"
    raw_path = ROOT / "data/raw/train.csv"
    if digest(model_path) != meta["model_sha256"] or digest(clean_path) != meta["clean_data_sha256"]:
        raise ValueError("Model or clean data hash differs from the selected version.")
    source_meta = json.loads((ROOT / "data/synthetic/generation_metadata.json").read_text())
    if digest(raw_path) != source_meta["input_raw_train_sha256"]:
        raise ValueError("Raw file hash differs from the data-generation input.")
    model = joblib.load(model_path)
    clean = load_clean_data(clean_path)
    if clean.loc[clean.partition.ne("train"), "SalePrice"].notna().any():
        raise ValueError("Held-out labels must be masked in the clean table.")
    cal = clean.loc[clean.partition.eq("calibration")].sort_values("Id")
    test = clean.loc[clean.partition.eq("test")].sort_values("Id")
    cal_labels = labels_for(raw_path, set(cal.Id))
    cal_y = np.array([cal_labels[i] for i in cal.Id])
    cal_pred = predict(model, historical_inputs(cal))
    n = len(cal_y)
    k = math.ceil((n + 1) * 0.9)
    if k > n:
        raise ValueError("Insufficient calibration records for finite conformal interval.")
    q = float(np.partition(np.abs(cal_y - cal_pred), k - 1)[k - 1])
    test_pred = predict(model, historical_inputs(test))
    test_labels = labels_for(raw_path, set(test.Id))
    actual = np.array([test_labels[i] for i in test.Id])
    lower = np.maximum(test_pred - q, 0)
    upper = test_pred + q
    residual = actual - test_pred
    metrics = scores(actual, test_pred)
    metrics.update({"n": len(test), "coverage_pct": float(np.mean((lower <= actual) & (actual <= upper)) * 100),
                    "mean_width_USD": float(np.mean(upper - lower)),
                    "over_15_pct": float(np.mean((test_pred - actual) / actual > 0.15) * 100),
                    "under_15_pct": float(np.mean((test_pred - actual) / actual < -0.15) * 100),
                    "mean_residual_USD": float(residual.mean())})
    groups = []
    for col in ["Neighborhood", "BldgType"]:
        for value in sorted(test[col].dropna().unique()):
            mask = test[col].to_numpy() == value
            if mask.sum() < 5:
                continue
            groups.append({"field": col, "segment": value, "n": int(mask.sum()),
                           "MAE_USD": float(np.mean(np.abs(residual[mask]))),
                           "mean_residual_USD": float(residual[mask].mean())})
    output = {"selection_commit": commit, "model_sha256": digest(model_path),
              "model_version": meta["model_version"], "split_version": meta["split_version"],
              "test": metrics, "segments_min_n_5": groups}
    interval = {"model_version": meta["model_version"], "model_sha256": digest(model_path),
                "alpha": 0.1, "n_cal": n, "k": k, "q_USD": q,
                "lower_bound": "max(0, prediction-q)", "upper_bound": "prediction+q",
                "prediction_policy": "max(0, prediction)"}
    calibration_file.write_text(json.dumps(interval, indent=2) + "\n", encoding="utf-8")
    report.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print("Calibration and one locked test evaluation recorded.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
