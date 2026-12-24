"""Load the frozen model bundle and turn a request into a prediction."""
import hashlib
import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from api.schemas import SQFT_TO_SQM, PropertyRequest
from src.clean_data import load_clean_data
from src.evaluate import predict
from src.feature_engineering import NUMERIC, RAW_FIELDS, training_data
from src.generate_synthetic import NEIGHBORHOOD_PROFILES, lookup_prior_month_rate

ROOT = Path(__file__).resolve().parents[1]
# Numeric inputs checked against the range seen in training.
RANGE_CHECKED = (
    "GrLivArea", "LotArea", "TotalBsmtSF", "YearBuilt", "BedroomAbvGr",
    "FullBath", "HalfBath", "GarageCars",
)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ValuationService:
    def __init__(self, root=ROOT):
        model_path = root / "models/model_pipeline.joblib"
        self.meta = _read_json(root / "models/model_metadata.json")
        self.interval = _read_json(root / "models/interval_calibration.json")
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        # Verify before unpickling: joblib.load runs code stored in the file.
        if not digest == self.meta["model_sha256"] == self.interval["model_sha256"]:
            raise RuntimeError("Model file does not match its metadata and calibration.")
        if list(RAW_FIELDS) != self.meta["raw_input_fields"]:
            raise RuntimeError("Feature code and model metadata list different input fields.")
        self.model = joblib.load(model_path)
        self.market = pd.read_csv(root / "data/synthetic/market_context.csv")
        inputs, _ = training_data(load_clean_data(root / "data/processed/clean_data.csv"))
        self.ranges = {f: (float(inputs[f].min()), float(inputs[f].max())) for f in RANGE_CHECKED}

    def build_inputs(self, request: PropertyRequest):
        """Return one model input row, the derived field names and warnings."""
        derived, warnings = [], []
        to_sqft = 1 / SQFT_TO_SQM if request.area_unit == "m2" else 1.0
        year, month = request.reference_year, request.reference_month
        built = request.year_built
        remodeled = request.year_remodeled if request.year_remodeled is not None else built
        row = {
            "Neighborhood": request.neighborhood,
            "BldgType": request.building_type,
            "GrLivArea": request.living_area * to_sqft,
            "LotArea": request.lot_area * to_sqft,
            "TotalBsmtSF": request.basement_area * to_sqft,
            "OverallQual": request.overall_quality,
            "OverallCond": request.overall_condition,
            "YearBuilt": built,
            "YearRemodAdd": remodeled,
            "BedroomAbvGr": request.bedrooms,
            "FullBath": request.full_bathrooms,
            "HalfBath": request.half_bathrooms,
            "GarageCars": request.garage_cars,
            "ReferenceYear": year,
            "ReferenceMonth": month,
        }

        profile = NEIGHBORHOOD_PROFILES[request.neighborhood]
        for field, given, base in (
            ("DistanceToSchool", request.distance_to_school_km, profile[0]),
            ("DistanceToHospital", request.distance_to_hospital_km, profile[1]),
            ("DistanceToTransit", request.distance_to_transit_km, profile[2]),
        ):
            row[field] = base if given is None else given
            if given is None:
                derived.append(field)

        if request.renovation_count is None:
            # Most likely value under the generator's rules.
            unrecorded = built < 1950 and remodeled == 1950
            if remodeled <= built or unrecorded:
                count, level = 0, "None"
            else:
                count = min(1 + math.floor(0.35 + (year - built) / 35), 10)
                level = "Major" if year - remodeled <= 5 else "Minor"
            derived += ["RenovationCount", "RenovationLevel"]
        else:
            count, level = request.renovation_count, request.renovation_level
        row["RenovationCount"], row["RenovationLevel"] = count, level

        if request.local_interest_rate is None:
            rate, fallback = lookup_prior_month_rate(year, month, self.market)
            derived.append("LocalInterestRate")
            if fallback:
                warnings.append("No interest rate for the month before the reference month; latest known rate used.")
        else:
            rate = request.local_interest_rate
        row["LocalInterestRate"] = rate

        if (year, month) > (2010, 7):
            warnings.append("Reference month is after the last sale in the data (2010-07).")
        for field, (low, high) in self.ranges.items():
            if not low <= row[field] <= high:
                warnings.append(f"{field}={row[field]:.0f} is outside the training range {low:.0f}-{high:.0f}.")
        if derived:
            warnings.append("Some context values are simulated defaults, not measurements of this property.")

        frame = pd.DataFrame([row], columns=list(RAW_FIELDS))
        frame[list(NUMERIC)] = frame[list(NUMERIC)].astype(float)
        return frame, derived, warnings

    def predict(self, request: PropertyRequest):
        frame, derived, warnings = self.build_inputs(request)
        price = float(predict(self.model, frame)[0])
        q = float(self.interval["q_USD"])
        return {
            "prediction_id": str(uuid.uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_version": self.meta["model_version"],
            "schema_version": self.meta["schema_version"],
            "currency": "USD",
            "estimated_price": round(price, 2),
            "lower_bound": round(max(0.0, price - q), 2),
            "upper_bound": round(price + q, 2),
            "target_coverage": 1 - float(self.interval["alpha"]),
            "derived_context": derived,
            "warnings": warnings,
            "model_inputs": frame.to_dict(orient="records")[0],
        }
