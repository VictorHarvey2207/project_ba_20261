"""Compare input groups with the same development folds."""
import warnings
from pathlib import Path
import pandas as pd
from xgboost import XGBRegressor
from src.clean_data import load_clean_data
from src.feature_engineering import CATEGORIES, DERIVED, NUMERIC, training_data
from src.preprocessing import build_regressor, development_folds
from src.train import scores

SYNTHETIC = {"DistanceToSchool", "DistanceToHospital", "DistanceToTransit",
             "RenovationCount", "RenovationLevel", "LocalInterestRate"}
ROOT = Path(__file__).resolve().parents[1]


def model_for(variant):
    estimator = XGBRegressor(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.85,
                             colsample_bytree=0.85, objective="reg:squarederror", random_state=42, n_jobs=1)
    model = build_regressor(estimator, scale=False, select=False)
    columns = model.named_steps["preprocess"].named_steps["columns"]
    numeric = list(NUMERIC)
    category = list(CATEGORIES)
    if variant == "A_real":
        numeric = [c for c in numeric if c not in SYNTHETIC]
        category = [c for c in category if c not in SYNTHETIC]
    if variant == "C_engineered":
        numeric += list(DERIVED)
    columns.transformers = [(name, pipe, numeric if name == "numeric" else category)
                            for name, pipe, _ in columns.transformers]
    return model


def main():
    X, y = training_data(load_clean_data(ROOT / "data/processed/clean_data.csv"))
    records = []
    for variant in ("A_real", "B_synthetic", "C_engineered"):
        for fold, (fit, valid) in enumerate(development_folds().split(X), 1):
            model = model_for(variant).fit(X.iloc[fit], y.iloc[fit])
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Found unknown categories.*", category=UserWarning)
                prediction = model.predict(X.iloc[valid])
            records.append({"variant": variant, "fold": fold, **scores(y.iloc[valid], prediction)})
        print("Completed", variant, flush=True)
    df = pd.DataFrame(records)
    df.to_csv(ROOT / "reports/ablation_folds.csv", index=False, float_format="%.6f")
    fields = ["MAE_USD", "RMSE_USD", "MAPE_pct", "R2"]
    summary = df.groupby("variant")[fields].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary.to_csv(ROOT / "reports/ablation.csv", float_format="%.6f")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
