import unittest
from io import BytesIO
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.clean_data import load_clean_data
from src.feature_engineering import build_features, historical_inputs, price_per_sqm_eda, training_data
from src.preprocessing import build_preprocessor, build_regressor, development_folds


class TestPreprocessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "data/processed/clean_data.csv"
        cls.cleaned = load_clean_data(path)
        cls.X, cls.y = training_data(cls.cleaned)

    def test_formulas_and_units(self):
        inputs = self.X.iloc[[0]].copy()
        inputs.loc[:, ["ReferenceYear", "YearBuilt", "YearRemodAdd"]] = [2009, 1980, 2000]
        inputs.loc[:, ["GrLivArea", "TotalBsmtSF", "FullBath", "HalfBath", "OverallQual"]] = [1000, 500, 2, 1, 5]
        inputs.loc[:, ["DistanceToSchool", "DistanceToHospital", "DistanceToTransit"]] = [1, 1, 1]
        row = build_features(inputs).iloc[0]
        self.assertEqual(row["HouseAge"], 29)
        self.assertEqual(row["YearsSinceRenovation"], 9)
        self.assertEqual(row["IsRenovated"], 1)
        self.assertEqual(row["TotalFloorArea"], 1500)
        self.assertEqual(row["TotalBathrooms"], 2.5)
        self.assertEqual(row["AmenityScore"], 50)
        self.assertEqual(row["QualityAreaInteraction"], 5000)
        eda = pd.DataFrame({"partition": ["train"], "SalePrice": [92903.04], "GrLivArea": [1000]})
        self.assertAlmostEqual(price_per_sqm_eda(eda).iloc[0], 1000)
        with self.assertRaisesRegex(ValueError, "train EDA"):
            price_per_sqm_eda(eda.assign(partition="test"))

    def test_bad_year_and_censored_renovation(self):
        inputs = self.X.iloc[:3].copy()
        inputs.loc[:, "ReferenceYear"] = 2009
        inputs["YearBuilt"] = [2011, 1940, 1990]
        inputs["YearRemodAdd"] = [2011, 1950, 2010]
        result = build_features(inputs)
        self.assertTrue(pd.isna(result["HouseAge"].iloc[0]))
        self.assertEqual(result["HouseAge"].iloc[1], 69)
        self.assertTrue(result["IsRenovated"].isna().all())
        self.assertTrue(result["RenovationCount"].iloc[[0, 2]].isna().all())

    def test_protected_columns_are_inert_and_inference_matches_historical_input(self):
        row = self.cleaned.loc[self.cleaned["partition"].eq("train")].iloc[[0]]
        raw = historical_inputs(row)
        extra = raw.assign(Id="fake", SalePrice=-1, PricePerSqm=100, DaysOnMarket=999,
                           partition="test", split_version="x", SaleCondition="Partial")
        pd.testing.assert_frame_equal(build_features(raw), build_features(extra))
        pipeline = build_preprocessor().fit(self.X)
        np.testing.assert_allclose(pipeline.transform(raw), pipeline.transform(extra))
        with self.assertRaisesRegex(ValueError, "missing="):
            pipeline.transform(raw.drop(columns="ReferenceYear"))

    def test_fold_fit_does_not_use_validation_or_unknown_categories(self):
        fit, validation = next(development_folds().split(self.X))
        train_fold = self.X.iloc[fit]
        pipeline = build_preprocessor().fit(train_fold)
        columns = pipeline.named_steps["columns"]
        numeric = columns.named_transformers_["numeric"]
        selector = numeric.named_steps["review"]
        position = list(numeric.named_steps["impute"].feature_names_in_).index("GrLivArea")
        self.assertEqual(numeric.named_steps["impute"].statistics_[position], train_fold["GrLivArea"].median())
        self.assertEqual(selector.vif_before_.keys(), set(selector.feature_names_in_))
        self.assertTrue({"YearBuilt", "YearRemodAdd", "TotalBsmtSF", "HalfBath"} <= set(selector.dropped_))
        self.assertTrue(np.isfinite(list(selector.vif_after_.values())).all())
        category_encoder = columns.named_transformers_["categorical"].named_steps["encode"]
        categories = category_encoder.categories_[0].copy()
        validation_fold = self.X.iloc[validation].copy()
        validation_fold.loc[:, "Neighborhood"] = "NewNeighborhood"
        validation_fold["GrLivArea"] = float("nan")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Found unknown categories.*", category=UserWarning)
            transformed = pipeline.transform(validation_fold)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertNotIn("NewNeighborhood", categories)
        np.testing.assert_array_equal(categories, category_encoder.categories_[0])
        self.assertEqual(numeric.named_steps["impute"].statistics_[position], train_fold["GrLivArea"].median())

    def test_fitted_feature_names_and_order_survive_serialization(self):
        model = build_regressor(Ridge(alpha=1.0), log_target=True).fit(self.X, self.y)
        pipeline = model.regressor_.named_steps["preprocess"]
        sample = self.X.iloc[:3]
        names = pipeline.get_feature_names_out()
        self.assertEqual(len(names), pipeline.transform(sample).shape[1])
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("numeric__HouseAge", names)
        self.assertTrue(any(name.startswith("categorical__Neighborhood_") for name in names))
        self.assertNotIn("numeric__YearBuilt", names)
        self.assertFalse(any("SalePrice" in name for name in names))

        buffer = BytesIO()
        joblib.dump(model, buffer)
        buffer.seek(0)
        reloaded = joblib.load(buffer)
        np.testing.assert_array_equal(
            names, reloaded.regressor_.named_steps["preprocess"].get_feature_names_out()
        )
        np.testing.assert_allclose(model.predict(sample), reloaded.predict(sample))

    def test_log_target_returns_usd_and_loader_refuses_exposed_labels(self):
        model = build_regressor(Ridge(alpha=1.0), log_target=True).fit(self.X, self.y)
        sample = self.X.iloc[:3]
        predicted = model.predict(sample)
        np.testing.assert_allclose(predicted, np.expm1(model.regressor_.predict(sample)))
        self.assertGreater(float(predicted.min()), 1000)
        exposed = self.cleaned.copy()
        exposed.loc[exposed["partition"].eq("test"), "SalePrice"] = 100
        with self.assertRaisesRegex(ValueError, "blank held-out labels"):
            training_data(exposed)


if __name__ == "__main__":
    unittest.main()
