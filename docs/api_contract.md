# API contract (Module 6, schema module4-1.0, model 1.0.0)

Status: draft for team review.

## Run

```bash
python -m pip install -r requirements.txt     # Python 3.14.6
uvicorn api.main:app --port 8000              # terminal 1
streamlit run app/Home.py                     # terminal 2; set API_URL if the API is elsewhere
python -m unittest discover -s tests -p test_api.py -v
```

Interactive schema: `http://localhost:8000/docs`.

## Endpoints

| Endpoint | Behaviour |
|---|---|
| `GET /health` | `status`, `model_version` |
| `POST /predict` | Valid request: price and interval. Invalid request: HTTP 422 with the field and reason. |

## Request

Required: `neighborhood` (25 Ames codes), `building_type` (`1Fam`, `2fmCon`, `Duplx`, `TwnhsE`, `TwnhsI`),
`living_area`, `lot_area`, `basement_area`, `overall_quality` and `overall_condition` (1-10), `year_built`,
`bedrooms`, `full_bathrooms`, `half_bathrooms`, `garage_cars`, `reference_year` (2006-2010), `reference_month`.

`area_unit` is `sqft` (default) or `m2`; the API converts once with `sqft = m2 / 0.09290304`.
`year_remodeled` defaults to `year_built`. Unknown fields, including `SalePrice`, are rejected.

```json
{"neighborhood": "NAmes", "building_type": "1Fam", "living_area": 1500, "lot_area": 9500,
 "basement_area": 1000, "overall_quality": 6, "overall_condition": 5, "year_built": 1975,
 "bedrooms": 3, "full_bathrooms": 2, "half_bathrooms": 0, "garage_cars": 2,
 "reference_year": 2009, "reference_month": 6}
```

## Simulated context defaults

A user cannot know these values, so the API fills them when they are omitted and lists them in `derived_context`.

| Field | Default |
|---|---|
| Three distances | Neighborhood base value in `src/generate_synthetic.py` (the generator's mean, without noise) |
| `renovation_count`, `renovation_level` | 0 and `None` if never remodeled (or recorded as 1950 for a pre-1950 home). Otherwise count = `min(1 + floor(0.35 + age/35), 10)`; level = `Major` if remodeled in the last 5 years, else `Minor` |
| `local_interest_rate` | Simulated rate of the month before the reference month; latest known rate, with a warning, if absent |

These defaults differ from the per-home random values used in training, so predictions for a training or
test record differ slightly unless the original context values are sent.

## Response

`prediction_id`, `timestamp_utc`, `model_version`, `schema_version`, `currency`, `estimated_price`,
`lower_bound`, `upper_bound`, `target_coverage`, `derived_context`, `warnings`, `model_inputs`.

The interval is `estimate ± q` (split conformal, `models/interval_calibration.json`), floored at 0.
Its width is the same for every home.

## Prediction log (input to Module 7)

Each valid request appends the full response as one JSON line to `data/monitoring/prediction_logs.jsonl`
(override with `PREDICTION_LOG`; the folder is git-ignored). Delayed labels join on `prediction_id`.
Free hosting may erase local files on restart, so export the log or use persistent storage.
No personal data is collected.
