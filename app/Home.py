"""Run with: streamlit run app/Home.py (the API must be running)."""
import os

import requests
import streamlit as st

NEIGHBORHOODS = (
    "Blmngtn Blueste BrDale BrkSide ClearCr CollgCr Crawfor Edwards Gilbert IDOTRR MeadowV "
    "Mitchel NAmes NPkVill NWAmes NoRidge NridgHt OldTown SWISU Sawyer SawyerW Somerst StoneBr "
    "Timber Veenker"
).split()
BUILDING_TYPES = {
    "Single-family": "1Fam", "Two-family conversion": "2fmCon", "Duplex": "Duplx",
    "Townhouse (end unit)": "TwnhsE", "Townhouse (inside unit)": "TwnhsI",
}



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

unit = st.radio("Area unit", ["m2", "sqft"], horizontal=True, format_func={"m2": "m²", "sqft": "sq ft"}.get)
label = "m²" if unit == "m2" else "sq ft"
defaults = {"m2": (140.0, 880.0, 90.0), "sqft": (1500.0, 9500.0, 1000.0)}[unit]

with st.form("property"):
    left, right = st.columns(2)
    neighborhood = left.selectbox("Neighborhood", NEIGHBORHOODS, index=NEIGHBORHOODS.index("NAmes"))
    building = right.selectbox("Building type", list(BUILDING_TYPES))
    living = left.number_input(f"Living area ({label})", min_value=1.0, value=defaults[0], key=f"living_{unit}")
    lot = right.number_input(f"Lot area ({label})", min_value=1.0, value=defaults[1], key=f"lot_{unit}")
    basement = left.number_input(f"Basement area ({label})", min_value=0.0, value=defaults[2], key=f"basement_{unit}")
    garage = right.number_input("Garage capacity (cars)", 0, 10, 2)
    quality = left.slider("Overall quality", 1, 10, 6)
    condition = right.slider("Overall condition", 1, 10, 5)
    built = left.number_input("Year built", 1800, 2010, 1975)
    remodeled = right.number_input("Year remodeled (leave empty if never)", 1800, 2010, value=None, step=1)
    bedrooms = left.number_input("Bedrooms above ground", 0, 20, 3)
    full_bath = right.number_input("Full bathrooms", 0, 10, 2)
    half_bath = left.number_input("Half bathrooms", 0, 10, 0)
    year = right.selectbox("Reference year", [2006, 2007, 2008, 2009, 2010], index=3)
    month = left.selectbox("Reference month", list(range(1, 13)), index=5)
    asking = right.number_input("Asking price in USD (optional)", min_value=0, value=0, step=1000)
    submitted = st.form_submit_button("Estimate price")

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
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=120)
    except requests.RequestException:
        st.error("Cannot reach the valuation API. Check that it is running and try again.")
        st.stop()
    if response.status_code == 422:
        for error in response.json()["detail"]:
            field = ".".join(str(part) for part in error["loc"][1:]) or "input"
            st.error(f"{field}: {error['msg']}")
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
    for message in result["warnings"]:
        st.warning(message)
    st.caption(f"Model {result['model_version']} · prediction ID {result['prediction_id']}")
