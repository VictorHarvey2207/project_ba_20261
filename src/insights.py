"""Market insights and feature importance from the development training homes only.

Run: python -m src.insights   (writes reports/insights/)
Held-out partitions are never read for prices or for importance.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from app.names import NEIGHBORHOODS
from src.clean_data import load_clean_data
from src.feature_engineering import training_data
from src.preprocessing import development_folds
from src.train import candidates

ROOT = Path(__file__).resolve().parents[1]
BUILDING_NAMES = {"1Fam": "Single-family", "2FmCon": "Two-family conversion", "Duplx": "Duplex",
                  "TwnhsE": "Townhouse (end unit)", "TwnhsI": "Townhouse (inside unit)"}
AGE_BINS = [-1, 5, 20, 40, 60, 500]
AGE_LABELS = ["0-5", "6-20", "21-40", "41-60", "over 60"]
SIMULATED = ("DistanceToSchool", "DistanceToHospital", "DistanceToTransit",
             "RenovationCount", "RenovationLevel", "LocalInterestRate")
SEED, REPEATS = 42, 5


def price_table(prices, groups, name):
    """Sample size, median and middle half of sale prices for each group."""
    frame = pd.DataFrame({name: groups.array, "price": prices.to_numpy()})  # .array keeps category order
    grouped = frame.groupby(name, observed=True)["price"]
    table = pd.DataFrame({"homes": grouped.size(), "median_price": grouped.median(),
                          "lower_quartile": grouped.quantile(0.25),
                          "upper_quartile": grouped.quantile(0.75)})
    return table.reset_index()


def permutation_importance(X, y):
    """Increase in validation RMSE when one input is shuffled, averaged over the CV folds."""
    increases = {column: [] for column in X.columns}
    rng = np.random.default_rng(SEED)
    for fit, valid in development_folds().split(X):
        model = candidates()["xgboost"].fit(X.iloc[fit], y.iloc[fit])
        inputs, actual = X.iloc[valid], y.iloc[valid].to_numpy()

        def rmse(frame):
            return float(np.sqrt(np.mean((np.maximum(model.predict(frame), 0) - actual) ** 2)))

        base = rmse(inputs)
        for column in X.columns:
            for _ in range(REPEATS):
                shuffled = inputs.copy()
                shuffled[column] = inputs[column].to_numpy()[rng.permutation(len(inputs))]
                increases[column].append(rmse(shuffled) - base)
    table = pd.DataFrame({
        "feature": list(increases),
        "rmse_increase_usd": [round(float(np.mean(v)), 1) for v in increases.values()],
    })
    table["simulated"] = table["feature"].isin(SIMULATED)
    return table.sort_values("rmse_increase_usd", ascending=False).reset_index(drop=True)


def main():
    clean = load_clean_data(ROOT / "data/processed/clean_data.csv")
    X, y = training_data(clean)
    train = clean.loc[clean["partition"].eq("train")].sort_values("Id")
    age = (train["YrSold"] - train["YearBuilt"]).clip(lower=0)
    tables = {
        "price_by_neighborhood": price_table(y, train["Neighborhood"].map(NEIGHBORHOODS), "neighborhood"),
        "price_by_building_type": price_table(y, train["BldgType"].map(BUILDING_NAMES), "building_type"),
        "price_by_house_age": price_table(y, pd.cut(age, AGE_BINS, labels=AGE_LABELS), "house_age_years"),
        "feature_importance": permutation_importance(X, y),
    }
    out = ROOT / "reports/insights"
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"## {name}\n{table.head(30).to_string(index=False)}")


if __name__ == "__main__":
    main()
