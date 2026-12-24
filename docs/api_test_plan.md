# API and UI test plan (T034)

## Fixtures (FAKE values, shape only; never used as outputs)

Request: see `docs/api_contract.md`. Response shape:

```json
{"prediction_id": "FAKE-ID", "model_version": "0.0.0", "estimated_price": 111111,
 "lower_bound": 100000, "upper_bound": 122222, "target_coverage": 0.9, "warnings": ["FAKE"]}
```

## Automated (`python -m unittest discover -s tests -p "test_api.py"`)

| Case | Expected |
|---|---|
| Health | 200 with model version |
| Valid request, repeated | Same estimate, new ID, ordered non-negative bounds, logged |
| m² and sq ft of the same home | Same estimate |
| Negative area, impossible year, unknown neighborhood, `SalePrice`, missing field | 422 |
| Rejected request | Counted without content |
| Omitted context | Defaults listed; out-of-range warnings |
| Cleaned training records | API equals offline pipeline |

Not automated: startup failure on a mismatched model file (guarded in `api/service.py`).

## Local smoke

1. `uvicorn api.main:app --port 8000`, then `streamlit run app/Home.py`.
2. Submit a home in m² and in sq ft; submit a remodel year before the build year.
3. Stop the API and submit again: a readable error must appear.

## Deployed smoke

`python scripts/smoke_test.py <API_URL> --ui <UI_URL>` writes `reports/smoke_test.md`.
