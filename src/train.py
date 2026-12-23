"""Cross-validate candidate models using development train only."""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.clean_data import load_clean_data
from src.feature_engineering import training_data
from src.preprocessing import build_regressor, development_folds

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def scores(y, prediction):
    predicted = np.maximum(np.asarray(prediction), 0)
    actual = np.asarray(y)
    return {
        "MAE_USD": mean_absolute_error(actual, predicted),
        "RMSE_USD": mean_squared_error(actual, predicted) ** 0.5,
        "MAPE_pct": np.mean(np.abs(predicted - actual) / actual) * 100,
        "R2": r2_score(actual, predicted),
        "within_15_pct": np.mean(np.abs(predicted - actual) / actual <= 0.15) * 100,
        "cost_over_1_5": np.mean(1.5 * np.maximum(predicted - actual, 0) + np.maximum(actual - predicted, 0)),
        "cost_under_1_5": np.mean(np.maximum(predicted - actual, 0) + 1.5 * np.maximum(actual - predicted, 0)),
    }


def candidates():
    return {
        "median": DummyRegressor(strategy="median"),
        "linear": build_regressor(LinearRegression()),
        "ridge_1": build_regressor(Ridge(alpha=1)),
        "ridge_100": build_regressor(Ridge(alpha=100)),
        "lasso_100": build_regressor(Lasso(alpha=100, max_iter=20000)),
        "lasso_500": build_regressor(Lasso(alpha=500, max_iter=20000)),
        "random_forest": build_regressor(RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.8, random_state=SEED, n_jobs=1), scale=False, select=False),
        "xgboost": build_regressor(XGBRegressor(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, objective="reg:squarederror", random_state=SEED, n_jobs=1), scale=False, select=False),
    }


def main():
    if (ROOT / "models/model_selection.json").exists() or (ROOT / "reports/final_evaluation.json").exists():
        raise RuntimeError("A model selection already exists; run a new study in a separate workspace.")
    clean = load_clean_data(ROOT / "data/processed/clean_data.csv")
    X, y = training_data(clean)
    folds = list(development_folds().split(X))
    results = []
    for name, estimator in candidates().items():
        for number, (fit, valid) in enumerate(folds, 1):
            estimator.fit(X.iloc[fit], y.iloc[fit])
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Found unknown categories.*", category=UserWarning)
                prediction = estimator.predict(X.iloc[valid])
            results.append({"model": name, "fold": number, "fit_n": len(fit),
                            "validation_n": len(valid), **scores(y.iloc[valid], prediction)})
        print(f"Completed {name}", flush=True)
    metrics = pd.DataFrame(results)
    summary = metrics.groupby("model").agg({c: ["mean", "std"] for c in scores(y.iloc[:3], y.iloc[:3])})
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index().sort_values(["RMSE_USD_mean", "MAE_USD_mean", "model"])
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    metrics.to_csv(out / "model_cv_folds.csv", index=False, float_format="%.6f")
    summary.to_csv(out / "model_comparison.csv", index=False, float_format="%.6f")
    winner = summary.iloc[0]["model"]
    if winner == "median":
        model = DummyRegressor(strategy="median").fit(X, y)
    else:
        model = candidates()[winner].fit(X, y)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models/model_pipeline.joblib")
    selection = {"chosen_model": winner, "criterion": "lowest mean CV RMSE; MAE then name as tie breakers",
                 "split_version": "1.0.0", "seed": SEED, "folds": 5, "train_n": len(X),
                 "positive_prediction_policy": "clip at zero for metrics and inference"}
    (ROOT / "models/model_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    print(summary[["model", "RMSE_USD_mean", "MAE_USD_mean", "MAPE_pct_mean", "R2_mean"]].round(3).to_string(index=False))
    print("Selected:", winner)


if __name__ == "__main__":
    main()
