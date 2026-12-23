"""Reconstruct aggregate diagnostics from the already evaluated, frozen bundle."""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

from src.clean_data import load_clean_data
from src.evaluate import ROOT, SELECTION_COMMIT, digest, labels_for, predict
from src.feature_engineering import historical_inputs, training_data
from src.train import scores

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_object(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_test(root):
    metadata = load_object(root / "models/model_metadata.json")
    calibration = load_object(root / "models/interval_calibration.json")
    official = load_object(root / "reports/final_evaluation.json")
    generation = load_object(root / "data/synthetic/generation_metadata.json")
    clean_path = root / "data/processed/clean_data.csv"
    model_path = root / "models/model_pipeline.joblib"
    raw_path = root / "data/raw/train.csv"
    model_hash = digest(model_path)
    if not all(record["model_sha256"] == model_hash for record in (metadata, calibration, official)):
        raise ValueError("The bundle does not match the previously evaluated model.")
    if not metadata["model_version"] == calibration["model_version"] == official["model_version"]:
        raise ValueError("Model versions do not match.")
    if not (official["selection_commit"] == SELECTION_COMMIT
            and official["split_version"] == metadata["split_version"]
            and digest(clean_path) == metadata["clean_data_sha256"]
            and digest(raw_path) == generation["input_raw_train_sha256"]):
        raise ValueError("The evaluation data or locked protocol has changed.")

    clean = load_clean_data(clean_path)
    _, train_y = training_data(clean)
    test = clean.loc[clean.partition.eq("test")].sort_values("Id")
    if not test.Id.is_unique or len(test) != official["test"]["n"]:
        raise ValueError("Test IDs do not match the frozen evaluation.")
    prediction = predict(joblib.load(model_path), historical_inputs(test))
    labels = labels_for(raw_path, set(test.Id))
    actual = np.asarray([labels[i] for i in test.Id])
    margin = calibration["q_USD"]
    lower = np.maximum(prediction - margin, 0)
    upper = prediction + margin
    relative_error = (prediction - actual) / actual
    observed = scores(actual, prediction)
    observed.update({
        "coverage_pct": float(np.mean((lower <= actual) & (actual <= upper)) * 100),
        "mean_width_USD": float(np.mean(upper - lower)),
        "over_15_pct": float(np.mean(relative_error > 0.15) * 100),
        "under_15_pct": float(np.mean(relative_error < -0.15) * 100),
        "mean_residual_USD": float(np.mean(actual - prediction)),
    })
    for metric, value in observed.items():
        np.testing.assert_allclose(value, official["test"][metric], rtol=1e-10, atol=1e-6,
                                   err_msg=f"Locked test metric changed: {metric}")
    return actual, prediction, float(train_y.median()), model_hash


def price_bands(actual, prediction):
    order = np.argsort(prediction, kind="stable")
    groups = []
    for number, group in enumerate(np.array_split(order, 5), 1):
        if len(group) < 5:
            raise ValueError("Too few observations for aggregate price bands.")
        residual = actual[group] - prediction[group]
        groups.append({
            "predicted_price_band": number, "n": len(group),
            "mean_prediction_USD": float(np.mean(prediction[group])),
            "mean_actual_USD": float(np.mean(actual[group])),
            "mean_residual_USD": float(np.mean(residual)),
            "MAE_USD": float(np.mean(np.abs(residual))),
        })
    return pd.DataFrame(groups)


def save_figure(bands, residual, path):
    edges = [-np.inf, -60000, -30000, -15000, 0, 15000, 30000, 60000, np.inf]
    labels = ["<−60", "−60 to −30", "−30 to −15", "−15 to 0",
              "0 to 15", "15 to 30", "30 to 60", "≥60"]
    counts, _ = np.histogram(residual, bins=edges)
    figure, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), layout="constrained")
    figure.suptitle("Locked test residual diagnostics | XGBoost 1.0.0 | n=187", fontsize=14)
    x = bands["mean_prediction_USD"] / 1000
    y = bands["mean_actual_USD"] / 1000
    low, high = min(x.min(), y.min()), max(x.max(), y.max())
    axes[0].plot([low, high], [low, high], "--", color="#697888", label="Perfect agreement")
    axes[0].scatter(x, y, s=45, color="#16697a", zorder=3)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    axes[0].set(title="Actual vs. predicted price", xlabel="Mean predicted price (USD thousands)",
                ylabel="Mean actual price (USD thousands)")
    axes[1].axhline(0, linestyle="--", color="#697888")
    axes[1].plot(x, bands["mean_residual_USD"] / 1000, "o-", color="#16697a")
    axes[1].set(title="Residual vs. predicted price", xlabel="Mean predicted price (USD thousands)",
                ylabel="Mean actual − predicted (USD thousands)")
    axes[2].bar(labels, counts, color="#16697a", width=.85)
    axes[2].tick_params(axis="x", labelrotation=38, labelsize=8)
    axes[2].set(title="Distribution of residuals", xlabel="Actual − predicted (USD thousands)",
                ylabel="Number of observations")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    out = parser.parse_args().output_dir
    actual, prediction, median, model_hash = frozen_test(ROOT)
    bands = price_bands(actual, prediction)
    out.mkdir(parents=True, exist_ok=True)
    bands.to_csv(out / "residual_by_price_band.csv", index=False, float_format="%.6f")
    save_figure(bands, actual - prediction, out / "residual_diagnostics.png")
    baseline = {
        "model_sha256": model_hash, "baseline": "development_train_median",
        "n_test": len(actual), "metrics": scores(actual, np.full(len(actual), median)),
    }
    (out / "test_baseline.json").write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    print("All existing test metrics reproduced. Aggregate diagnostics saved.")


if __name__ == "__main__":
    main()
