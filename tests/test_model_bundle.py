import hashlib
import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.clean_data import load_clean_data
from src.evaluate import predict
from src.feature_engineering import training_data
from src.train import scores

ROOT = Path(__file__).resolve().parents[1]


class TestModelBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = ROOT / "models/model_pipeline.joblib"
        cls.model = joblib.load(cls.model_path)
        cls.meta = json.loads((ROOT / "models/model_metadata.json").read_text())
        cls.interval = json.loads((ROOT / "models/interval_calibration.json").read_text())
        cls.X, cls.y = training_data(load_clean_data(ROOT / "data/processed/clean_data.csv"))

    def test_bundle_metadata_and_calibration(self):
        digest = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        self.assertEqual(digest, self.meta["model_sha256"])
        self.assertEqual(digest, self.interval["model_sha256"])
        self.assertEqual(self.meta["model_version"], self.interval["model_version"])
        self.assertEqual((self.interval["n_cal"], self.interval["k"]), (187, 170))
        self.assertGreaterEqual(self.interval["q_USD"], 0)

    def test_model_reloaded_predicts_train_inputs_consistently(self):
        sample = self.X.iloc[:5]
        a = predict(self.model, sample)
        b = predict(joblib.load(self.model_path), sample)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue((a >= 0).all())
        expected = self.model.named_steps["preprocess"].get_feature_names_out()
        self.assertEqual(len(expected), len(set(expected)))
        self.assertEqual(list(self.X.columns), self.meta["raw_input_fields"])
        self.assertEqual(expected.tolist(), self.meta["transformed_feature_names"])

    def test_residual_bands_reconcile_with_frozen_test_report(self):
        report = json.loads((ROOT / "reports/final_evaluation.json").read_text())
        bands = pd.read_csv(ROOT / "reports/residual_by_price_band.csv")
        self.assertEqual(bands.n.sum(), report["test"]["n"])
        self.assertGreaterEqual(bands.n.min(), 5)
        self.assertAlmostEqual(np.average(bands.MAE_USD, weights=bands.n),
                               report["test"]["MAE_USD"], delta=0.001)
        self.assertAlmostEqual(np.average(bands.mean_residual_USD, weights=bands.n),
                               report["test"]["mean_residual_USD"], delta=0.001)

    def test_metric_formulas_and_prediction_clipping(self):
        outcome = scores([100, 200], [120, -10])
        self.assertAlmostEqual(outcome["MAE_USD"], 110)
        self.assertAlmostEqual(outcome["RMSE_USD"], np.sqrt(20200))
        self.assertAlmostEqual(outcome["MAPE_pct"], 60)
        self.assertEqual(outcome["within_15_pct"], 0)

    def test_cv_coverage_and_ablation_alignment(self):
        cv = pd.read_csv(ROOT / "reports/model_cv_folds.csv")
        self.assertEqual(len(cv), 40)
        self.assertEqual(set(cv.groupby("model").size()), {5})
        winner = cv.groupby("model")["RMSE_USD"].mean().idxmin()
        self.assertEqual(winner, self.meta["chosen_model"])
        ablation = pd.read_csv(ROOT / "reports/ablation_folds.csv")
        selected = cv.loc[cv.model.eq("xgboost")].sort_values("fold")
        engineered = ablation.loc[ablation.variant.eq("C_engineered")].sort_values("fold")
        np.testing.assert_allclose(selected.RMSE_USD, engineered.RMSE_USD)


if __name__ == "__main__":
    unittest.main()
