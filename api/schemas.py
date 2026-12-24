"""Request and response schema for the valuation API (schema version module4-1.0)."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

SQFT_TO_SQM = 0.09290304

Neighborhood = Literal[
    "Blmngtn", "Blueste", "BrDale", "BrkSide", "ClearCr", "CollgCr", "Crawfor", "Edwards",
    "Gilbert", "IDOTRR", "MeadowV", "Mitchel", "NAmes", "NPkVill", "NWAmes", "NoRidge",
    "NridgHt", "OldTown", "SWISU", "Sawyer", "SawyerW", "Somerst", "StoneBr", "Timber", "Veenker",
]
BuildingType = Literal["1Fam", "2fmCon", "Duplx", "TwnhsE", "TwnhsI"]


class PropertyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    neighborhood: Neighborhood
    building_type: BuildingType
    area_unit: Literal["sqft", "m2"] = "sqft"
    living_area: float = Field(gt=0, description="Above-ground living area, in area_unit")
    lot_area: float = Field(gt=0, description="Lot area, in area_unit")
    basement_area: float = Field(ge=0, description="Total basement area, in area_unit")
    overall_quality: int = Field(ge=1, le=10)
    overall_condition: int = Field(ge=1, le=10)
    year_built: int = Field(ge=1800, le=2010)
    year_remodeled: Optional[int] = Field(default=None, ge=1800, le=2010)
    bedrooms: int = Field(ge=0, le=20)
    full_bathrooms: int = Field(ge=0, le=10)
    half_bathrooms: int = Field(ge=0, le=10)
    garage_cars: int = Field(ge=0, le=10)
    reference_year: int = Field(ge=2006, le=2010)
    reference_month: int = Field(ge=1, le=12)

    # Simulated context. Left empty, the API derives it (see docs/api_contract.md).
    distance_to_school_km: Optional[float] = Field(default=None, ge=0.1, le=10)
    distance_to_hospital_km: Optional[float] = Field(default=None, ge=0.2, le=15)
    distance_to_transit_km: Optional[float] = Field(default=None, ge=0.1, le=5)
    renovation_count: Optional[int] = Field(default=None, ge=0, le=10)
    renovation_level: Optional[Literal["None", "Minor", "Major"]] = None
    local_interest_rate: Optional[float] = Field(default=None, ge=2, le=10)

    @model_validator(mode="after")
    def check_consistency(self):
        if self.year_built > self.reference_year:
            raise ValueError("year_built must not be after reference_year")
        if self.year_remodeled is not None and not (
            self.year_built <= self.year_remodeled <= self.reference_year
        ):
            raise ValueError("year_remodeled must be between year_built and reference_year")
        if (self.renovation_count is None) != (self.renovation_level is None):
            raise ValueError("Provide renovation_count and renovation_level together, or neither")
        if self.renovation_count is not None and (self.renovation_count == 0) != (self.renovation_level == "None"):
            raise ValueError("renovation_count is 0 exactly when renovation_level is 'None'")
        return self


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    prediction_id: str
    timestamp_utc: str
    model_version: str
    schema_version: str
    currency: Literal["USD"] = "USD"
    estimated_price: float
    lower_bound: float
    upper_bound: float
    target_coverage: float
    derived_context: list[str]
    warnings: list[str]
    model_inputs: dict
