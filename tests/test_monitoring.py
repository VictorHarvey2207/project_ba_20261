import unittest

import numpy as np
import pandas as pd

from src import monitor
from src.clean_data import load_clean_data
from src.feature_engineering import training_data

BASELINE = {"MAE_USD": 1000.0, "RMSE_USD": 1000.0}


class TestMonitoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference, _ = training_data(load_clean_data())

    def batch(self, rows, name, start):
        frame = rows.reset_index(drop=True).copy()
        frame["prediction_id"] = [f"{name}-{i}" for i in range(len(frame))]
        frame["timestamp_utc"] = [f"{start}-{i:05d}" for i in range(len(frame))]
        frame["batch"] = name
        frame["model_version"] = "1.0.0"
        frame["estimated_price"] = 100000.0
        frame["lower_bound"], frame["upper_bound"] = 90000.0, 110000.0
        return frame

    def feedback(self, predictions, actual):
        return pd.DataFrame({"prediction_id": predictions["prediction_id"], "actual_price_usd": actual})

    def test_stable_batches_do_not_fire(self):
        rows = self.reference.sample(120, random_state=1)
        data = pd.concat([self.batch(rows.iloc[:60], "a", 1), self.batch(rows.iloc[60:], "b", 2)])
        result = monitor.analyse(data, self.feedback(data, 100500), self.reference, BASELINE)
        self.assertEqual([b["status"] for b in result["batches"]], ["ok", "ok"])
        self.assertEqual(result["rolling"]["alerts"], [])

    def test_persistent_drift_fires_on_second_batch(self):
        large = self.reference.nlargest(120, "GrLivArea")
        data = pd.concat([self.batch(large.iloc[:60], "a", 1), self.batch(large.iloc[60:], "b", 2)])
        result = monitor.analyse(data, self.feedback(data, 100000), self.reference, BASELINE)
        first, second = result["batches"]
        self.assertIn("GrLivArea", first["drifted_features"])
        self.assertEqual((first["status"], second["status"]), ("watch", "review_retraining"))

    def test_error_and_coverage_fire(self):
        data = self.batch(self.reference.sample(60, random_state=2), "a", 1)
        result = monitor.analyse(data, self.feedback(data, 150000), self.reference, BASELINE)
        self.assertEqual(len(result["rolling"]["alerts"]), 3)
        self.assertEqual(result["batches"][0]["status"], "review_retraining")

    def test_too_few_labels_or_rows_give_na(self):
        data = self.batch(self.reference.sample(20, random_state=3), "a", 1)
        result = monitor.analyse(data, self.feedback(data, 150000), self.reference, BASELINE)
        self.assertIsNone(result["rolling"]["MAE_USD"])
        self.assertEqual(result["batches"][0]["status"], "insufficient_data")
        self.assertTrue(all(r["psi"] is None for r in result["batches"][0]["drift"]))

    def test_feedback_is_matched_once(self):
        data = self.batch(self.reference.head(3), "a", 1)
        feedback = pd.DataFrame({
            "prediction_id": ["a-0", "a-0", "a-1", "a-1", "a-2", "zzz"],
            "actual_price_usd": [1, 1, 1, 2, -5, 1],
        })
        matched, rejected = monitor.match_feedback(data, feedback)
        self.assertEqual(matched["prediction_id"].tolist(), ["a-0"])
        self.assertEqual(rejected, {"unknown_id": 1, "invalid_price": 1, "duplicate": 1, "conflicting": 2})

    def test_evidence_keeps_unlabelled_predictions(self):
        data = self.batch(self.reference.head(3), "a", 1)
        table = monitor.evidence_table(data, self.feedback(data.head(2), 100000))
        self.assertEqual(len(table), 3)
        self.assertEqual(int(table["actual_price_usd"].isna().sum()), 1)

    def test_rolling_series_uses_only_labelled_window(self):
        data = self.batch(self.reference.head(7), "a", 1)
        table = monitor.evidence_table(data, self.feedback(data.head(6), [101000] * 3 + [103000] * 3))
        series = monitor.rolling_series(table, window=3)
        self.assertEqual(series["n_labels"].tolist(), [3, 4, 5, 6])
        self.assertEqual(series["MAE_USD"].iloc[0], 1000)
        self.assertEqual(series["MAE_USD"].iloc[-1], 3000)

    def test_invalid_rate_alert(self):
        data = self.batch(self.reference.head(10), "a", 1)
        result = monitor.analyse(data, self.feedback(data.head(0), []), self.reference, BASELINE, 5)
        self.assertTrue(any("invalid request rate" in a for a in result["rolling"]["alerts"]))

    def test_psi_is_zero_for_identical_counts(self):
        self.assertAlmostEqual(monitor.psi([5, 10], [5, 10]), 0)
        self.assertTrue(np.isfinite(monitor.psi([10, 0], [0, 10])))


if __name__ == "__main__":
    unittest.main()
