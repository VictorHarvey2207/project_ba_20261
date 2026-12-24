# Prediction log and feedback (Module 7)

Files are git-ignored: live logs in `data/monitoring/`, replay simulation in `data/monitoring/replay/`.
No personal data is stored.

## prediction_logs.jsonl (one line per valid request)

| Field | Meaning |
|---|---|
| `prediction_id` | UUID, key for delayed feedback |
| `timestamp_utc` | Time of prediction |
| `model_version`, `schema_version` | Artifact used |
| `model_inputs` | The 21 model input fields (areas in sqft) |
| `derived_context`, `warnings` | Simulated defaults and out-of-range notes |
| `estimated_price`, `lower_bound`, `upper_bound`, `target_coverage`, `currency` | Output |
| `batch`, `source` | Added by the replay script only |

## invalid_requests.jsonl

`timestamp_utc` only, one line per request rejected by validation.

## feedback.csv (delayed actual prices)

`prediction_id`, `actual_price_usd`; the replay also writes `revealed_at_utc` and `source`.
Unknown IDs, non-positive prices and conflicting prices are rejected; repeated rows count once.
