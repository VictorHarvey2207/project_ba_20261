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
        frame["timestamp_utc"] = pd.date_range(
            f"2026-01-{start:02d}", periods=len(frame), freq="s", tz="UTC"
        ).astype(str).str.replace(" ", "T")
        frame["batch"] = name
        frame["model_version"] = "1.0.0"
        frame["estimated_price"] = 100000.0
        frame["lower_bound"], frame["upper_bound"] = 90000.0, 110000.0
        return frame

    def feedback(self, predictions, actual):
        return pd.DataFrame({
            "prediction_id": predictions["prediction_id"],
            "actual_price_usd": actual,
            "revealed_at_utc": pd.date_range("2026-02-01", periods=len(predictions), freq="s", tz="UTC"),
        })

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
            "revealed_at_utc": ["2026-02-02T00:00:00Z", *["2026-02-01T00:00:00Z"] * 5],
        })
        matched, rejected = monitor.match_feedback(data, feedback)
        self.assertEqual(matched["prediction_id"].tolist(), ["a-0"])
        self.assertEqual(matched["revealed_at_utc"].iloc[0], pd.Timestamp("2026-02-01T00:00:00Z"))
        self.assertEqual(rejected, {"unknown_id": 1, "invalid_price": 1, "invalid_timestamp": 0,
                                    "duplicate": 1, "conflicting": 2})

    def test_feedback_requires_a_timestamp_after_prediction(self):
        data = self.batch(self.reference.head(5), "a", 1)
        feedback = self.feedback(data, 100000)
        feedback["revealed_at_utc"] = [
            "2025-12-31T23:59:59Z",
            "2026-01-01T07:00:01+07:00",
            "invalid",
            None,
            "2025-12-31T19:00:05-05:00",
        ]
        matched, rejected = monitor.match_feedback(data, feedback)
        self.assertEqual(matched["prediction_id"].tolist(), ["a-4"])
        self.assertEqual(rejected["invalid_timestamp"], 4)
        matched, rejected = monitor.match_feedback(data, feedback.drop(columns="revealed_at_utc"))
        self.assertTrue(matched.empty)
        self.assertEqual(rejected["invalid_timestamp"], 5)

    def test_rolling_series_uses_only_labelled_window(self):
        data = self.batch(self.reference.head(7), "a", 1)
        feedback = self.feedback(data.head(6), [101000] * 3 + [103000] * 3)
        matched, _ = monitor.match_feedback(data, feedback)
        series = monitor.rolling_series(matched, window=3)
        self.assertEqual(series["n_labels"].tolist(), [3, 4, 5, 6])
        self.assertEqual(series["MAE_USD"].iloc[0], 1000)
        self.assertEqual(series["MAE_USD"].iloc[-1], 3000)

    def test_rolling_window_follows_feedback_waves(self):
        data = self.batch(self.reference.head(100), "a", 1)
        feedback = self.feedback(data, [103000] * 50 + [101000] * 50)
        feedback["revealed_at_utc"] = ["2026-02-02T00:00:00Z"] * 50 + ["2026-02-01T00:00:00Z"] * 50

        matched, _ = monitor.match_feedback(data, feedback)
        series = monitor.rolling_series(matched)
        self.assertEqual(series["n_labels"].tolist(), [50, 100])
        self.assertEqual(series["MAE_USD"].tolist(), [1000, 3000])
        self.assertEqual(series["RMSE_USD"].tolist(), [1000, 3000])
        self.assertEqual(series["revealed_at_utc"].dt.day.tolist(), [1, 2])

        result = monitor.analyse(data, feedback, self.reference, BASELINE)
        self.assertEqual(result["rolling"]["MAE_USD"], 3000)
        self.assertEqual(len(result["rolling"]["alerts"]), 2)

    def test_invalid_rate_alert(self):
        data = self.batch(self.reference.head(10), "a", 1)
        result = monitor.analyse(data, self.feedback(data.head(0), []), self.reference, BASELINE, 5)
        self.assertTrue(any("invalid request rate" in a for a in result["rolling"]["alerts"]))

    def test_psi_is_zero_for_identical_counts(self):
        self.assertAlmostEqual(monitor.psi([5, 10], [5, 10]), 0)
        self.assertTrue(np.isfinite(monitor.psi([10, 0], [0, 10])))


if __name__ == "__main__":
    unittest.main()
