# Data, model & interface contract v0.1

Status: proposed; freeze via G0/G1. M1 owns data, M3 preprocessing, M4 split/evaluation, M5 API. Changes require decision log and downstream review. All fields and ranges below are proposed and must be checked against Kaggle dictionary and profiling; no claim of empirical local ranges.

## 1. Data lineage and keys
| Table/file | Grain | Key / constraints |
|---|---|---|
| raw/train.csv | historical sale record | Id unique, positive SalePrice; immutable |
| raw/test.csv | unlabelled property record | Id unique; no SalePrice, never use for scored evaluation |
| synthetic/property_context.csv | one record per Id | one-to-one with raw; synthetic source, generator version tracked |
| synthetic/market_context.csv | month | unique ReferenceYear, ReferenceMonth; rates known as of reference |
| processed/merged_data.csv | sale record | join Id 1:1, month many:1; no fanout or lost IDs |
| processed/split_manifest.csv | one labelled Id | partition, split_version; disjoint/exhaustive |
| monitoring/prediction_logs.csv | prediction request | prediction_id unique; inputs, timestamp, model version, pred/lower/upper |
| monitoring/feedback.csv | labelled prediction | prediction_id unique; actual_sale_price >0; reveal_timestamp; join only after predict |

Keep `SalePrice` separately as label. Data types numeric/category, no implicit unit conversions. Raw data immutable; join assertions, null checks and before/after counts. Store hash of inputs, generator config/version, seed, dataset license/usage notes. Data dictionary for all used fields, especially every synthetic field, including provenance, prediction availability and handling missing.

## 2. Raw input schema (MVP candidate, confirm after EDA)
Training and API must use same names/types/units. Input UI maps m² to sqft using `sqft = m² / 0.09290304`; never convert twice. Do not expose fields absent from selected model; record exact feature list in metadata. Historical reference year/month selected by user; restrict to dataset-supported years/months unless clearly labeled out-of-domain. `YrSold/MoSold` used as historical proxy for reference period; not claimed as known future sale date. Rate lookup uses prior month relative to reference (generate preceding month too).

| Field | Type/unit | Validation / notes |
|---|---|---|
| Neighborhood | string | Kaggle category list; unknown warning or reject |
| BldgType | string | valid category |
| GrLivArea | float sqft | >0 |
| LotArea | float sqft | >0 |
| OverallQual, OverallCond | integer | 1–10 |
| YearBuilt, YearRemodAdd | integer year | YearBuilt ≤ YearRemodAdd ≤ ReferenceYear; no remodel uses YearBuilt |
| BedroomAbvGr, FullBath, HalfBath | integer count | ≥0; documented plausible max after profiling |
| TotalBsmtSF | float sqft | ≥0 |
| GarageCars | integer count | ≥0 |
| ReferenceYear, ReferenceMonth | integer | year in supported historical period, month 1–12 |
| DistanceToSchool, DistanceToHospital, DistanceToTransit | float km | synthetic scenario inputs; see dictionary |
| RenovationCount, RenovationLevel | integer/category | synthetic scenario, consistent with renovation flag |
| LocalInterestRate | float percent | lookup prior month from synthetic market table, not live rate |

User inputs may be reduced by using deterministic context lookup; if context not known, use documented neighborhood scenario defaults and warning (same rule training/inference or explicitly test alternate). Do not generate random fields on every prediction. Ask for inputs required by final model; unknown missing handled consistently by trained pipeline. Optional asking price outside ML pipeline.

## 3. Synthetic data dictionary starter
M1 must implement and test; examples are design assumptions not verified observations. Seed 42, stable order/keys, deterministic generation, no target or target aggregate. Generate within existing IDs; do not multiply dataset rows or modify labels. Assign neighborhood-level profiles based on documented hypothetical amenity accessibility, not price rankings; variability at property level. Keep provenance and config; compare distributions by neighborhood and sensitivity to seed; train comparison A/B/C.

| Field | Type | Unit | Proposed valid range | Generation logic / constraint | Model use |
|---|---|---|---|---|---|
| DistanceToSchool | float | km | 0.1–10 | neighborhood base distance + bounded positive noise | eligible |
| DistanceToHospital | float | km | 0.2–15 | neighborhood base + bounded positive noise | eligible |
| DistanceToTransit | float | km | 0.1–5 | neighborhood base + bounded positive noise | eligible |
| RenovationCount | int | count | 0–10 | conditional on age and historical remodel flag; no recorded remodel → 0 by assumption, otherwise ≥1 | eligible |
| RenovationLevel | enum | none | None/Minor/Major | None iff count 0; otherwise draw documented probabilities conditioned on recorded remodel recency | eligible |
| DaysOnMarket | int | days | 1–365 | bounded right-skewed distribution by structural attributes and hypothetical market conditions, not SalePrice | EDA only; final days unavailable at listing |
| LocalInterestRate | float | %/year | 2–10 | monthly bounded smooth random walk, identical for same month, lagged lookup | eligible |

Do not assert causal significance of synthetic variables. If features add no performance, report that honestly; still deliver merged data and study. If generation parameters learned from data, fit from training only; do not derive from all price values.

## 4. Features and leakage matrix
| Feature | Logic | Use |
|---|---|---|
| HouseAge | ReferenceYear − YearBuilt | candidate predictor |
| YearsSinceRenovation | ReferenceYear − YearRemodAdd | candidate predictor |
| IsRenovated | YearRemodAdd > YearBuilt | candidate predictor |
| TotalFloorArea | GrLivArea + TotalBsmtSF | candidate predictor |
| TotalBathrooms | FullBath + 0.5×HalfBath (above ground; extend only if schema updated) | candidate predictor |
| HasGarage, HasBasement | respective counts/area >0 | candidate predictor |
| AmenityScore | 100 × [0.4/(1+d_school/1km)+0.3/(1+d_hospital/1km)+0.3/(1+d_transit/1km)] | candidate, weights hypothetical |
| QualityAreaInteraction | OverallQual × GrLivArea | candidate |
| PricePerSqm | SalePrice / (GrLivArea × 0.09290304) | EDA only, never predictor |
| Id, SalePrice, final DaysOnMarket | ID/target/post-decision | exclude from predictors |

Inspect other Kaggle fields for post-sale availability; exclude unless justified. Missing categorical structural absence vs unknown distinguished. Fit imputer, encoder, scaler, VIF-based feature decisions (on suitable design matrix), selection and tuning in train folds only. Use sklearn pipeline or equivalent self-authored composition. Tree models not required to scale; linear models scale numeric features; one-hot categories with unknown handling; test log target and invert for USD. VIF >5 review, not auto-delete; avoid redundant features/dummy trap. Record selection and exact raw input schema per final model.

## 5. Split and model selection protocol (proposed)
1. Reserve latest ~15% labelled records by chronological month as monitoring replay (choose complete month cut where practical; document exact counts, no leakage). Hold out before EDA/modeling; if timestamp ties, use deterministic rule or keep full month. Do not inspect target labels of replay until prediction logged.
2. Remaining labelled records: 70% train, 15% calibration, 15% locked test, seed 42. Approx total proportions 59.5/12.75/12.75/15. M4 publishes split manifest and masks labels of calibration/test/replay to modeling role; all rows disjoint, exact counts verified. Raw ingestion/structural checks allowed across inputs, but target-dependent EDA, learned cleaning, feature selection, tuning on train only. No unlabelled Kaggle test for metrics.
3. Same 5-fold CV on training for Median baseline, Linear, Ridge, Lasso, Random Forest, one boosting model (XGBoost/LightGBM). Preprocessing/tuning strictly inside training partition and folds; if many tuning trials, use nested CV or label CV estimate as selection estimate, retain independent locked test. Compare A/B/C on same folds. Select by CV RMSE then MAE/MAPE, bias/cost, stability and simplicity. Fit chosen pipeline on train only.
4. Calibration: r_i=abs(y_i-pred_i) in USD; for alpha=0.1, k=ceil((n_cal+1)*(1-alpha)), q = kth smallest absolute residual (if k>n_cal interval unbounded; stop and obtain adequate calibration). Lower=max(0,pred-q), upper=pred+q; ensure prediction nonnegative via documented consistent policy. Interval coverage target 90% marginal under exchangeability; distribution shift may invalidate calibration.
5. Locked test: one final evaluation, metrics MAE/RMSE/MAPE/R² in USD (MAPE percent), coverage, width, residual and segment errors, sample size. Report training CV means/std; don't tune on test. Compare baseline. If unable to meet KPI, report and get review; never manipulate test set. Separate time-ordered replay tests drift, not independent generalization proof under resampling.

## 6. Model artifact and API contract
Artifacts: `models/model_pipeline.joblib` (trusted local artifact, do not load untrusted pickle), `interval_calibration.json` (alpha, q, n_cal, model_version), `model_metadata.json` (model version, commit, feature names/types/units, train range, baseline, schema version, split version, package versions). Version them together; no retrain within request.

| Endpoint | Request | Response / behavior |
|---|---|---|
| GET /health | none | status, model ready/version; failure if artifact missing |
| POST /predict | JSON matching agreed raw schema | prediction_id, estimated_price, lower_bound, upper_bound, target_coverage, currency=USD, model_version, warning; 4xx for invalid schema |
| GET /model-info | none | supported dates, schema/model version, caveats; optional |
| POST /feedback | prediction_id, actual_sale_price, timestamp | optional; otherwise CSV import with same contract |

Example response (illustration only): estimated_price=250000, lower_bound=225000, upper_bound=275000, target_coverage=0.90, model_version=1.0. No hardcoded outputs. UI uses API URL via config, validates units, displays historical scope and synthetic assumptions; optional asking price comparison only. If unsupported neighborhood/period/values, warning or reject per schema; do not claim reliability out of domain. Log valid requests only; invalid count separately, avoid PII.

## 7. Monitoring protocol
Reference = raw/engineered training inputs for deployed version. Current batches = deployed API logs or reserved chronological replay; use same features and units. Replay normal and shifted compositions by sampling existing held-out records, without changing true price/input pairing; if deliberately modifying inputs, use separate unlabeled drift-only batch, never score it against original labels. Record scenario, size, window, source, version. Release labels after predictions recorded; deduplicate repeated prediction IDs and report unique IDs/sample sizes. Report PSI (train-defined bins with smoothing; categorical categories including unknown) or equivalent documented drift method; rolling MAE/RMSE only from matched labeled feedback (last 50 unique predictions or explicit larger window), coverage and missing/invalid rate. Baseline performance = locked test or predeclared CV estimate, consistent model/version. Trigger proposal: PSI ≥0.25 key feature; error >20% vs baseline, coverage <85%, missing >5%, drift for two consecutive batches. Insufficient n → N/A and no performance trigger. These are heuristic policies; alerts prompt diagnosis and review, not automatic retrain. Keep historical logs exported if cloud storage ephemeral; demonstrate real request logging and replay, label simulation clearly.
