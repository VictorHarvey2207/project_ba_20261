from collections import Counter

import numpy as np
import pandas as pd


SQFT_TO_SQM = 0.09290304
DISTANCES = ("DistanceToSchool", "DistanceToHospital", "DistanceToTransit")
CATEGORIES = ("Neighborhood", "BldgType", "RenovationLevel")
NUMERIC = (
    "GrLivArea", "LotArea", "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd",
    "BedroomAbvGr", "FullBath", "HalfBath", "TotalBsmtSF", "GarageCars",
    "ReferenceYear", "ReferenceMonth", *DISTANCES, "RenovationCount", "LocalInterestRate",
)
RAW_FIELDS = (*NUMERIC, *CATEGORIES)
DERIVED = (
    "HouseAge", "YearsSinceRenovation", "IsRenovated", "TotalFloorArea", "TotalBathrooms",
    "HasGarage", "HasBasement", "AmenityScore", "QualityAreaInteraction",
)


def input_columns(frame):
    """Project a named input onto the Module 4 schema."""
    duplicates = [name for name, count in Counter(frame.columns).items()
                  if count > 1 and name in RAW_FIELDS]
    missing = set(RAW_FIELDS) - set(frame)
    if duplicates or missing:
        raise ValueError(f"Input columns: missing={sorted(missing)}, duplicates={sorted(duplicates)}")
    return frame.loc[:, list(RAW_FIELDS)].copy()


def historical_inputs(frame):
    """Map Ames sale period to the historical reference period."""
    return input_columns(frame.rename(columns={"YrSold": "ReferenceYear", "MoSold": "ReferenceMonth"}))


def training_data(cleaned):
    """Extract features and USD labels from the development train partition."""
    if cleaned.loc[cleaned["partition"].ne("train"), "SalePrice"].notna().any():
        raise ValueError("The cleaned table must have blank held-out labels.")
    train = cleaned.loc[cleaned["partition"].eq("train")].sort_values("Id")
    target = pd.to_numeric(train["SalePrice"], errors="coerce")
    if train.empty or not (np.isfinite(target) & target.gt(0)).all():
        raise ValueError("Training requires finite, positive USD labels.")
    return historical_inputs(train), target


def _year(frame, field):
    values = frame[field]
    return values.where(values.gt(0) & values.mod(1).eq(0))


def _flag(values):
    return values.gt(0).astype(float).where(values.notna())


def build_features(inputs):
    """Derive features without learning statistics or accessing sale prices."""
    features = input_columns(inputs)
    for field in NUMERIC:
        values = pd.to_numeric(features[field], errors="coerce").astype(float)
        features[field] = values.where(np.isfinite(values))

    positive = ("GrLivArea", "LotArea")
    counts = ("BedroomAbvGr", "FullBath", "HalfBath", "GarageCars", "RenovationCount")
    for field in positive:
        features[field] = features[field].where(features[field].gt(0))
    for field in counts:
        n = features[field]
        features[field] = n.where(n.ge(0) & n.mod(1).eq(0))
    features["TotalBsmtSF"] = features["TotalBsmtSF"].where(features["TotalBsmtSF"].ge(0))
    for field in DISTANCES:
        features[field] = features[field].where(features[field].ge(0))
    for field in ("OverallQual", "OverallCond"):
        n = features[field]
        features[field] = n.where(n.between(1, 10) & n.mod(1).eq(0))

    for field in CATEGORIES:
        text = features[field].astype("string").str.strip()
        features[field] = text.mask(text.str.casefold().isin(["", "na", "n/a", "<na>", "null", "nan"]))
    building = features["BldgType"].str.casefold()
    building_codes = {"1fam": "1Fam", "2fmcon": "2FmCon", "duplex": "Duplx", "duplx": "Duplx",
                      "twnhs": "TwnhsI", "twnhsi": "TwnhsI", "twnhse": "TwnhsE"}
    features["BldgType"] = building.map(building_codes).fillna("Unknown").where(building.notna())
    levels = features["RenovationLevel"].str.casefold()
    features["RenovationLevel"] = levels.map(
        {"none": "Absent", "absent": "Absent", "minor": "Minor", "major": "Major"}
    )

    reference = _year(features, "ReferenceYear")
    month = features["ReferenceMonth"]
    features["ReferenceYear"] = reference
    features["ReferenceMonth"] = month.where(month.between(1, 12) & month.mod(1).eq(0))
    built = _year(features, "YearBuilt")
    built = built.where(built.le(reference))
    remodel = _year(features, "YearRemodAdd")
    invalid_remodel = ~(remodel.ge(built) & remodel.le(reference))
    features.loc[invalid_remodel, ["RenovationLevel", "RenovationCount"]] = np.nan
    censored = built.lt(1950) & remodel.eq(1950)
    remodel = remodel.where(~invalid_remodel & ~censored)
    features["YearBuilt"] = built
    features["YearRemodAdd"] = remodel
    features["HouseAge"] = reference - built
    features["YearsSinceRenovation"] = reference - remodel
    features["IsRenovated"] = remodel.gt(built).astype(float).where(remodel.notna())
    features["TotalFloorArea"] = features["GrLivArea"] + features["TotalBsmtSF"]
    features["TotalBathrooms"] = features["FullBath"] + 0.5 * features["HalfBath"]
    features["HasGarage"] = _flag(features["GarageCars"])
    features["HasBasement"] = _flag(features["TotalBsmtSF"])
    school, hospital, transit = (features[field] for field in DISTANCES)
    features["AmenityScore"] = 100 * (0.4 / (1 + school) + 0.3 / (1 + hospital) + 0.3 / (1 + transit))
    features["QualityAreaInteraction"] = features["OverallQual"] * features["GrLivArea"]
    for field in CATEGORIES:
        values = features[field].astype(object)
        features[field] = values.where(pd.notna(values), np.nan)
    return features.loc[:, [*NUMERIC, *DERIVED, *CATEGORIES]]


def price_per_sqm_eda(train):
    """Analysis only: never pass this value to a feature transformer."""
    if not train["partition"].eq("train").all():
        raise ValueError("PricePerSqm is only available for train EDA.")
    price = pd.to_numeric(train["SalePrice"], errors="coerce")
    area = pd.to_numeric(train["GrLivArea"], errors="coerce")
    return (price.where(price.gt(0)) / (area.where(area.gt(0)) * SQFT_TO_SQM)).rename("PricePerSqm")
