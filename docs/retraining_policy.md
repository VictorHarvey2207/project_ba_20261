# Monitoring and retraining policy

Status: proposal for team review. Thresholds are heuristics from `docs/DATA_MODEL_CONTRACT.md` section 7.

## Run

```bash
uvicorn api.main:app --port 8000       # terminal 1
python -m src.replay                   # terminal 2: predict, then reveal prices
python -m src.monitor                  # writes reports/monitoring/
streamlit run app/Home.py              # Monitoring page is in the sidebar
```

## Method

- Reference: the training inputs. Drift: PSI per feature, numeric features in training quintiles,
  categories under 5% of training pooled, at least 50 rows.
- Error: MAE, RMSE and interval coverage on matched labels, at least 50; rolling window of the last 50.
- Baseline: locked test (MAE 16,778; RMSE 23,417).
- `ReferenceYear`, `ReferenceMonth`, `LocalInterestRate` and distances are reported but never trigger:
  replay is later in time than training by construction, and these values are simulated.

## Triggers

| Signal | Threshold | Action |
|---|---|---|
| MAE or RMSE | more than 20% above baseline | Review retraining |
| Interval coverage | below 85% | Review retraining and recalibration |
| Key-feature PSI | 0.25 or more in one batch | Watch |
| Same key feature | 0.25 or more in two consecutive batches | Review retraining |
| Invalid request rate | above 5% | Check the client and form |

Too few rows or labels gives N/A. An alert starts a diagnosis; nothing retrains automatically.
If retraining is approved: build a new versioned model, recalibrate the interval, evaluate on data not
used for selection, and compare with the current version before replacing it.

## Replay scenarios

`normal_1`, `normal_2`: the 212 reserved homes in chronological halves.
`shift_1`, `shift_2`: the 140 largest of those homes, split in two. Inputs and prices stay paired.

## Limits

- The shifted batches reuse homes from the normal batches; they are a scenario, not new evidence.
- Larger homes cost more, so their dollar errors are larger even if relative error is unchanged.
- A 50-row window is noisy: in the deployed replay its MAE and RMSE cross the alert limit at times
  even inside the normal batches. Do not act on one window; use the batch result. The team should
  decide on a longer window or a persistence rule and validate it on new data.
- Replay is a simulation run locally; repeat it against the deployed URL (`--url`) once available.
- Free hosting may erase log files on restart.
