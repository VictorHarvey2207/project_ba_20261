"""Run with: streamlit run app/Home.py (the API must be running)."""
import os

import requests
import streamlit as st

NEIGHBORHOODS = {
    "Blmngtn": "Bloomington Heights", "Blueste": "Bluestem", "BrDale": "Briardale",
    "BrkSide": "Brookside", "ClearCr": "Clear Creek", "CollgCr": "College Creek",
    "Crawfor": "Crawford", "Edwards": "Edwards", "Gilbert": "Gilbert",
    "IDOTRR": "Iowa DOT and Rail Road", "MeadowV": "Meadow Village", "Mitchel": "Mitchell",
    "NAmes": "North Ames", "NPkVill": "Northpark Villa", "NWAmes": "Northwest Ames",
    "NoRidge": "Northridge", "NridgHt": "Northridge Heights", "OldTown": "Old Town",
    "SWISU": "South and West of Iowa State University", "Sawyer": "Sawyer",
    "SawyerW": "Sawyer West", "Somerst": "Somerset", "StoneBr": "Stone Brook",
    "Timber": "Timberland", "Veenker": "Veenker",
}
BUILDING_TYPES = {
    "Single-family": "1Fam", "Two-family conversion": "2fmCon", "Duplex": "Duplx",
    "Townhouse (end unit)": "TwnhsE", "Townhouse (inside unit)": "TwnhsI",
}
SQFT_TO_SQM = 0.09290304
AREA_KEYS = ("living", "lot", "basement")
SIMULATED = {
    "DistanceToSchool": ("Distance to school", "km"),
    "DistanceToHospital": ("Distance to hospital", "km"),
    "DistanceToTransit": ("Distance to transit", "km"),
    "RenovationCount": ("Number of renovations", ""),
    "RenovationLevel": ("Renovation level", ""),
    "LocalInterestRate": ("Local interest rate", "%"),
}
FIELD_LABELS = {
    "living_area": "Living area", "lot_area": "Lot area", "basement_area": "Basement area",
    "year_built": "Year built", "year_remodeled": "Year remodeled", "garage_cars": "Garage capacity",
    "bedrooms": "Bedrooms", "full_bathrooms": "Full bathrooms", "half_bathrooms": "Half bathrooms",
}


def convert_areas():
    """Keep the same physical size when the area unit changes."""
    factor = SQFT_TO_SQM if st.session_state["unit"] == "m2" else 1 / SQFT_TO_SQM
    for key in AREA_KEYS:
        st.session_state[key] = round(st.session_state[key] * factor, 2)


def readable_error(error):
    """Turn an API validation error into a sentence with form labels."""
    field = ".".join(str(part) for part in error["loc"][1:])
    message = error["msg"].removeprefix("Value error, ")
    for name, text in {**FIELD_LABELS, "reference_year": "reference year"}.items():
        message = message.replace(name, text.lower())
    message = message[:1].upper() + message[1:]
    return f"{FIELD_LABELS.get(field, field)}: {message}" if field else message


def api_url():
    """Environment variable first, then Streamlit secrets, then the local API."""
    value = os.getenv("API_URL")
    if not value:
        try:
            value = st.secrets.get("API_URL")
        except FileNotFoundError:
            value = None
    return (value or "http://localhost:8000").rstrip("/")


st.set_page_config(page_title="Ames Home Valuation", page_icon="🏠")
API_URL = api_url()
st.title("Ames Home Valuation")
st.caption(
    "Estimates historical sale prices (USD) in Ames, Iowa, 2006-2010. "
    "Not a current market price or a professional appraisal."
)

for key, value in zip(AREA_KEYS, (140.0, 880.0, 90.0)):
    st.session_state.setdefault(key, value)
    st.session_state[key] = st.session_state[key]  # keep the value when the label changes
unit = st.radio(
    "Area unit", ["m2", "sqft"], horizontal=True, key="unit", on_change=convert_areas,
    format_func={"m2": "m²", "sqft": "sq ft"}.get,
)
label = "m²" if unit == "m2" else "sq ft"

with st.container(border=True):
    left, right = st.columns(2)
    neighborhood = left.selectbox(
        "Neighborhood", list(NEIGHBORHOODS), index=list(NEIGHBORHOODS).index("NAmes"),
        format_func=NEIGHBORHOODS.get,
    )
    building = right.selectbox("Building type", list(BUILDING_TYPES))
    living = left.number_input(f"Living area ({label})", min_value=1.0, key="living")
    lot = right.number_input(f"Lot area ({label})", min_value=1.0, key="lot")
    basement = left.number_input(f"Basement area ({label})", min_value=0.0, key="basement")
    garage = right.number_input("Garage capacity (cars)", 0, 10, 2)
    quality = left.slider("Overall quality", 1, 10, 6, help="Materials and finish: 1 very poor, 5 average, 10 very excellent.")
    condition = right.slider("Overall condition", 1, 10, 5, help="Current state of the house: 1 very poor, 5 average, 10 very excellent.")
    built = left.number_input("Year built", 1800, 2010, 1975)
    remodeled = right.number_input("Year remodeled (leave empty if never)", 1800, 2010, value=None, step=1)
    bedrooms = left.number_input("Bedrooms above ground", 0, 20, 3)
    full_bath = right.number_input("Full bathrooms", 0, 10, 2)
    half_bath = left.number_input("Half bathrooms", 0, 10, 0)
    year = right.selectbox("Reference year", [2006, 2007, 2008, 2009, 2010], index=3)
    month = left.selectbox("Reference month", list(range(1, 13)), index=5)
    asking = right.number_input("Asking price in USD (optional)", min_value=0, value=0, step=1000)
    submitted = st.button("Estimate price", type="primary")

if submitted:
    payload = {
        "neighborhood": neighborhood, "building_type": BUILDING_TYPES[building], "area_unit": unit,
        "living_area": living, "lot_area": lot, "basement_area": basement,
        "overall_quality": quality, "overall_condition": condition,
        "year_built": int(built), "year_remodeled": None if remodeled is None else int(remodeled), "bedrooms": int(bedrooms),
        "full_bathrooms": int(full_bath), "half_bathrooms": int(half_bath),
        "garage_cars": int(garage), "reference_year": year, "reference_month": month,
    }
    try:
        with st.spinner("Estimating. The first request can take about a minute on free hosting."):
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=120)
    except requests.RequestException:
        st.error("Cannot reach the valuation API. Check that it is running and try again.")
        st.stop()
    if response.status_code == 422:
        for error in response.json()["detail"]:
            st.error(readable_error(error))
        st.stop()
    if not response.ok:
        st.error(f"The API returned an error ({response.status_code}).")
        st.stop()

    result = response.json()
    st.metric("Estimated price", f"${result['estimated_price']:,.0f}")
    st.write(
        f"Likely range: **\\${result['lower_bound']:,.0f} to \\${result['upper_bound']:,.0f}** "
        f"(target coverage {result['target_coverage']:.0%} across many homes, not a guarantee for this one)."
    )
    if asking:
        if asking > result["upper_bound"]:
            st.warning("The asking price is above the estimated range.")
        elif asking < result["lower_bound"]:
            st.warning("The asking price is below the estimated range.")
        else:
            st.info("The asking price is within the estimated range.")
        st.caption("This compares the asking price with the range. It is not advice on the best price to ask.")
    for message in result["warnings"]:
        st.warning(message)
    if result["derived_context"]:
        with st.expander("Simulated values used in this estimate", expanded=True):
            for name in result["derived_context"]:
                if name in SIMULATED:
                    text, suffix = SIMULATED[name]
                    raw = result["model_inputs"][name]
                    if name == "RenovationCount":
                        raw = int(raw)
                    value = f"{raw}{suffix}" if suffix == "%" else f"{raw} {suffix}".strip()
                    st.markdown(f"- {text}: **{value}**")
    st.caption(f"Model {result['model_version']} · prediction ID {result['prediction_id']}")
