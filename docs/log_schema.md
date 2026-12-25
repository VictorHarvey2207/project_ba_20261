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

`prediction_id`, `actual_price_usd`, and `revealed_at_utc` are required. Record the label arrival
as an ISO 8601 timestamp after the prediction. Replay uses simulated arrival times and adds
`source=replay_simulation`.

Unknown IDs, invalid prices, missing or invalid timestamps, and feedback timestamped at or before
the prediction are excluded. If valid feedback repeats the same price, keep its earliest arrival.
If valid feedback disagrees on price for the same ID, exclude that ID from error metrics.

## Exporting logs from the deployed API

Each accepted prediction is also printed to the service log as `PREDICTION_LOG {json}`. Copy those
lines from the Render Logs page into a file, then rebuild the JSON Lines file and run the monitor:

```bash
grep -o 'PREDICTION_LOG .*' render.log | cut -d' ' -f2- > data/monitoring/prediction_logs.jsonl
python -m src.monitor
```

Render keeps service logs for a limited time, so export them regularly. Rejected requests are only
counted in the local file.

Keep feedback and row-level logs in `data/monitoring/`. Publish only aggregate metrics and
label-free evidence from `reports/monitoring/`.
