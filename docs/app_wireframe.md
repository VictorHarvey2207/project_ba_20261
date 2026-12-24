# UI and API skeleton (T034)

Documents the implemented screens; written after the first version of the code.

## Valuation page (`app/Home.py`)

```
Ames Home Valuation                         [sidebar: Home | Monitoring]
Historical prices 2006-2010, not an appraisal
Area unit: (m²) (sq ft)
| Neighborhood            | Building type            |
| Living area             | Lot area                 |
| Basement area           | Garage capacity          |
| Overall quality         | Overall condition        |
| Year built              | Year remodeled (optional)|
| Bedrooms                | Full bathrooms           |
| Half bathrooms          | Reference year           |
| Reference month         | Asking price (optional)  |
[ Estimate price ]
Estimated price | range | asking-price comparison | warnings | model version, prediction ID
```

Error states: API unreachable, invalid input (field and reason), other API error.

## Monitoring page (`app/pages/Monitoring.py`)

Counts, rolling MAE/RMSE/coverage, alerts, batch table, PSI table. Shows the last committed report.

## Flow

Browser → Streamlit → `POST /predict` → FastAPI → model bundle → response and prediction log.
