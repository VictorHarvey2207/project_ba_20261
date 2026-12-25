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

Areas keep their physical size when the unit changes. After an estimate, the page lists the simulated
context values that were used. Neighborhoods show full names; API codes are unchanged.

## Insights page (`app/pages/Insights.py`)

Median price by neighborhood, building type and house age (with sample sizes), and permutation importance.

## Monitoring page (`app/pages/Monitoring.py`)

Model version, invalid-request rate, scenario note, counts, rolling MAE/RMSE/coverage and chart, alerts, batch table, PSI table. Shows the last committed report.

## Flow

Browser → Streamlit → `POST /predict` → FastAPI → model bundle → response and prediction log.
