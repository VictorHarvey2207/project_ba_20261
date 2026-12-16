# Task playbook — agent-assisted but student-authored

## 1. Master tracker
Open `Project_Tracker.xlsx`. Tasks is the single status source; filter by Owner/Week/Module/Priority. Dep 1–5 are upstream Task IDs; Ready status recalculates from Done prerequisites. Downstream lists are direct dependents, not all transitive dependents. If a requirement changes, examine all downstream tasks recursively, reopen affected ones, review contract, record Decision ID. The CSV is the initial task baseline for agent context; never assume it reflects later status. Members maps M1–M5 to actual names. Gates, Requirements, Decisions and Dashboard provide oversight. Do not create five independent copies.

Status meanings: Not started = no work; In progress = owner working; Blocked = reason and needed upstream/decision; In review = evidence ready; Done = reviewed/accepted. Ready formula reports prerequisites only. Optional tasks may be skipped with recorded decision; do not mark Done for work not done. Must tasks cannot be skipped without instructor-approved change. Dates and effort are estimates; adjust with team.

## 2. Task brief template (send to agent)
```text
Bạn là reviewer/tutor cho Intro to BA. Đọc AGENTS.md trước.
Task ID: T___ | Owner: M_ | Reviewer: M_
Current status / week / gate: ...
Requirement and acceptance (copy row from Tasks): ...
Upstream evidence (paths, commit, schema/model version): ...
Files actually available: ...
Allowed scope: explain concepts, propose algorithm/test plan, review student-authored code.
Do NOT write submitted code, invent results, modify contract, reveal holdout labels, change status or perform external actions.
Return: 1) confirmed requirements + blockers, 2) step-by-step approach/pseudocode conceptually, 3) test cases and pass criteria, 4) review findings (if code supplied), 5) proposed handoff + downstream IDs.
```

Examples by role: M1 asks agent to check whether synthetic dictionary covers every field, ranges and generation assumptions; M2 asks agent to critique EDA findings and avoid causal claims; M3 asks for a leakage audit on student-written pipeline and explanation of encoding/scaling; M4 asks to verify CV/interval methodology and metric interpretation without locked labels; M5 asks for API contract review and smoke-test checklist, not deploy code.

## 3. Task completion / pull request template
```text
Task ID / owner / reviewer:
Requirement IDs:
Upstream inputs + version:
Changes (student-authored):
Files actually produced:
Test command / observed output / evidence link:
Acceptance criteria (pass/fail per item):
Known limitations / blockers / assumptions:
Decision IDs (if any):
Downstream tasks affected:
Reviewer decision: accept / revise
```

## 4. Example downstream chain
Data dictionary → synthetic generation → merge QC → split manifest → EDA → cleaning rules → preprocessing/feature selection → CV → model selection/calibration/test → model artifact → API integration → cloud smoke → replay logs → drift/performance → report and demo. The actual dependency graph includes parallel tasks; refer to IDs in tracker instead of assuming a strictly sequential chain.

## 5. Failure scenarios
- Contract changed: pause affected work, create decision entry, update version and notify downstream; retest existing artifacts.
- Missing actual labels: show N/A for error, only drift; do not fabricate SalePrice.
- Missing file/version: mark Blocked with owner/dependency, ask for evidence; no assumptions about existing repo.
- KPI not met: diagnose with CV/training, document limitation; don't tune against locked test.
- Hosting unavailable: verify alternative free tier; document cold start/storage; preserve live link requirement.
- Agent wrote code: do not submit as own; confirm instructor's policy, rewrite independently as permitted and record review.
