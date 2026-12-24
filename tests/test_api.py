import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from api.main import app
from api.schemas import SQFT_TO_SQM
from src.clean_data import load_clean_data
from src.evaluate import predict
from src.feature_engineering import training_data

PAYLOAD = {
    "neighborhood": "NAmes", "building_type": "1Fam", "living_area": 1500, "lot_area": 9500,
    "basement_area": 1000, "overall_quality": 6, "overall_condition": 5, "year_built": 1975,
    "bedrooms": 3, "full_bathrooms": 2, "half_bathrooms": 0, "garage_cars": 2,
    "reference_year": 2009, "reference_month": 6,
}


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.log = Path(cls.folder.name) / "log.jsonl"
        os.environ["PREDICTION_LOG"] = str(cls.log)
        cls.client = TestClient(app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)
        os.environ.pop("PREDICTION_LOG")
        cls.folder.cleanup()

    def post(self, **changes):
        return self.client.post("/predict", json={**PAYLOAD, **changes})

    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok", "model_version": "1.0.0"})

    def test_prediction_bounds_stability_and_log(self):
        before = len(self.log.read_text().splitlines()) if self.log.exists() else 0
        first, second = self.post().json(), self.post().json()
        self.assertEqual(first["estimated_price"], second["estimated_price"])
        self.assertNotEqual(first["prediction_id"], second["prediction_id"])
        self.assertTrue(0 <= first["lower_bound"] <= first["estimated_price"] <= first["upper_bound"])
        self.assertAlmostEqual(first["upper_bound"] - first["estimated_price"], 43202.125, delta=0.01)
        logged = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual(len(logged), before + 2)
        self.assertEqual(logged[-1]["prediction_id"], second["prediction_id"])

    def test_square_metres_match_square_feet(self):
        metric = self.post(area_unit="m2", living_area=1500 * SQFT_TO_SQM, lot_area=9500 * SQFT_TO_SQM,
                           basement_area=1000 * SQFT_TO_SQM).json()
        self.assertAlmostEqual(metric["estimated_price"], self.post().json()["estimated_price"], delta=1)

    def test_invalid_requests_are_rejected(self):
        for changes in (
            {"living_area": -1}, {"year_built": 2010, "reference_year": 2009}, {"year_remodeled": 1960},
            {"neighborhood": "Hanoi"}, {"overall_quality": 11}, {"reference_year": 2026},
            {"SalePrice": 200000}, {"renovation_count": 2},
            {"renovation_count": 0, "renovation_level": "Major"},
        ):
            with self.subTest(changes=changes):
                self.assertEqual(self.post(**changes).status_code, 422)
        missing = {k: v for k, v in PAYLOAD.items() if k != "living_area"}
        self.assertEqual(self.client.post("/predict", json=missing).status_code, 422)

    def test_rejected_requests_are_counted_without_content(self):
        path = self.log.with_name("invalid_requests.jsonl")
        before = len(path.read_text().splitlines()) if path.exists() else 0
        self.post(living_area=-1)
        lines = path.read_text().splitlines()
        self.assertEqual(len(lines), before + 1)
        self.assertEqual(list(json.loads(lines[-1])), ["timestamp_utc"])

    def test_context_defaults_and_warnings(self):
        result = self.post().json()
        self.assertEqual(result["model_inputs"]["RenovationLevel"], "None")
        self.assertIn("LocalInterestRate", result["derived_context"])
        remodeled = self.post(year_remodeled=2007).json()["model_inputs"]
        self.assertEqual((remodeled["RenovationCount"], remodeled["RenovationLevel"]), (2, "Major"))
        late = self.post(reference_year=2010, reference_month=12, living_area=20000).json()["warnings"]
        self.assertTrue(any("2010-07" in w for w in late))
        self.assertTrue(any("GrLivArea" in w for w in late))

    def test_api_matches_offline_pipeline(self):
        inputs, _ = training_data(load_clean_data())
        rows = inputs.dropna().iloc[:25]
        service = app.state.service
        offline = predict(service.model, rows)
        names = {
            "neighborhood": "Neighborhood", "living_area": "GrLivArea", "lot_area": "LotArea",
            "basement_area": "TotalBsmtSF", "overall_quality": "OverallQual",
            "overall_condition": "OverallCond", "year_built": "YearBuilt", "year_remodeled": "YearRemodAdd",
            "bedrooms": "BedroomAbvGr", "full_bathrooms": "FullBath", "half_bathrooms": "HalfBath",
            "garage_cars": "GarageCars", "reference_year": "ReferenceYear", "reference_month": "ReferenceMonth",
            "distance_to_school_km": "DistanceToSchool", "distance_to_hospital_km": "DistanceToHospital",
            "distance_to_transit_km": "DistanceToTransit", "renovation_count": "RenovationCount",
            "local_interest_rate": "LocalInterestRate",
        }
        compared = 0
        for (_, row), expected in zip(rows.iterrows(), offline):
            if not row.YearBuilt <= row.YearRemodAdd <= row.ReferenceYear:
                continue
            payload = {key: (row[col].item() if hasattr(row[col], "item") else row[col]) for key, col in names.items()}
            payload["building_type"] = {"2FmCon": "2fmCon"}.get(row.BldgType, row.BldgType)
            payload["renovation_level"] = {"Absent": "None"}.get(row.RenovationLevel, row.RenovationLevel)
            response = self.client.post("/predict", json=payload)
            self.assertEqual(response.status_code, 200, response.text)
            np.testing.assert_allclose(response.json()["estimated_price"], expected, atol=0.01)
            compared += 1
        self.assertGreaterEqual(compared, 20)


if __name__ == "__main__":
    unittest.main()
