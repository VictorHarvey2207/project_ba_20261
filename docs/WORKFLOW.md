# Team workflow & downstream handoff

## 1. CRISP-DM and parallel tracks
Business Understanding (M2/M1) → Data Understanding (M2/M1) → Data Preparation (M1/M3) → Modeling (M3) → Evaluation (M4) → Deployment/Monitoring (M5/M4) → business recommendations (all). Iterate on training data when evaluation fails; don't use test labels to improve model.

Parallel from W1: M4 split & evaluation protocol before EDA; M5 repo/API schema and local mock interface before trained model; M2 starts report/insight log. M1 hands data to M2/M3; M3 hands fitted artifacts to M4/M5; M4 signs calibration and version; M5 sends logs to M4; M2 consolidates evidence.

| Gate | Planned | Review requirements | Owner |
|---|---|---|---|
| G0 | W1 | scope, roles, AI policy, source/split/schema assumptions | M2 |
| G1 | W3 | synthetic dictionary, reproducibility, merged data, split checks, EDA, cleaning evidence | M1 + M2 |
| G2 | W5 | pipeline leakage checks, CV, selected model, calibration, locked test, model metadata | M4 |
| G3 | W7 | live API/UI, smoke tests, logs, drift and delayed-label error, triggers | M5 |
| G4 | W8 | PDF/PPTX, repository, evidence mapping, demo | M2 |

See master Tasks sheet. A task may start only after explicit dependencies Done (or documented approved exception). Gates require all listed task evidence and review; task readiness formula is advisory, not approval. W1–W8 relative, not deadline.

## 2. Daily/weekly work cycle
1. Owner filters Tasks by owner and status/ready; chooses one ready task. Confirm source files/versions and dependency evidence. Set In progress and update blockers.
2. Read task contract, write short implementation plan, test plan and scope; use agent only per AGENTS.md. Create branch `task/Txxx-short-name`; avoid simultaneous edits to same file without coordination.
3. Implement code yourself; make small commits, run local tests, record input/output, versions, errors and limitations. Don't overwrite raw; don't export secrets/test labels. Write notebook narrative and docs as evidence.
4. Open pull request referencing Task ID; include summary, upstream versions, acceptance checklist, tests run + evidence, known limitations, affected downstream IDs. Mark In review. Reviewer is different person; verify evidence and rerun key tests. If fail, return In progress/Blocked, not Done.
5. Owner/reviewer merge with approval, record commit/link/evidence and status Done. Notify downstream owner. If changes invalidate earlier artifacts, reopen affected tasks; update decision log and regenerate relevant outputs.
6. Weekly sync: review blocked tasks, dependencies, gates, risk log, version consistency, actual time vs plan. Scope additions only after Must and approval. One shared tracker; no multiple conflicting status files.

## 3. Handoff contracts
| From → To | Required evidence | Fail fast |
|---|---|---|
| M2 → all | business brief, scope, KPI/cost decisions | unclear target/time or unapproved change |
| M1 → M2/M3/M4 | raw manifest, synthetic script/config/dictionary, merge QC, split manifest (M4), cleaning rules | missing fields, unexpected join count, leakage |
| M2 → M1/M3 | EDA notebook, findings, outlier cases and recommendations | no sample sizes/implications, unverified causal claims |
| M3 → M4 | fold protocol, raw schema, trained pipeline, CV outputs, candidate versions | fit across holdout, inconsistent feature lists |
| M4 → M5 | approved model bundle, calibration, metrics and warning policy | mismatched versions or unsupported inputs |
| M5 → M4/M2 | live URLs, API smoke results, prediction logs, feedback, dashboard | hardcoded values, unmatched labels, missing source flags |
| All → M2 | report-ready figures, limitations, commit/evidence links | fabricated metrics, unreviewed claims |

## 4. Test matrix
Data: uniqueness, key integrity, valid domains, time consistency, reproducible synthetic, no SalePrice-based generation; compare counts. Split: disjoint and exhaustive labelled IDs; replay reserved by time; no fit from other partitions. Pipeline: unknown/missing inputs, deterministic output, feature order, same raw record offline/API, no target-derived predictor. Model: folds shared, USD metrics, calibrated interval, residual by segments, independent test. API: valid payload, missing required, negative area, impossible year, category, startup failure, nonnegative ordered bounds, version match. UI: unit conversion, form validation, actual HTTP response, error states, caveat. Monitoring: known stable/shifted batch, delayed labels, duplicates, minimum sample N/A, trigger fire/no-fire, export logs; no fake actual. Deployment: external live link and restart/cold-start check; document free-tier limits. Report: verify every metric and figure against actual outputs; no future price claims.

## 5. Demo script (planned)
1. Explain platform decision and scope (M2). 2. Show data dictionary and EDA/cleaning evidence (M1/M2). 3. Model comparison and interval/calibration (M3/M4). 4. Enter realistic historical sample into live UI; show API response and invalid input (M5). 5. Show logging, normal vs shift replay and delayed actual prices, trigger action (M4/M5). 6. Explain business recommendation and limitations (M2). Record backup demo but still verify live link. No hard-coded metric screenshots.
