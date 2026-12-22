# Synthetic Contextual Data Dictionary

- **Generator Script:** `src/generate_synthetic.py` (reusable entry point: `generate_context(df, market_df=None, seed=42, fallback_rate=None)`)
- **Generator Version:** `1.2.0`
- **Random Seed:** `42` (per-row deterministic RNG seeded from `SHA-256(f"{seed}:{Id}")` for `property_context`, guaranteeing identical output for any `Id` regardless of batch size, subset filtering, or cross-batch execution; chronological `seed=42` for `market_context`)
- **Anti-Leakage Guarantee:** **Zero** dependency on `SalePrice` or any target-derived aggregate. All fields are generated solely from pre-decision structural/temporal attributes and documented spatial/macro assumptions. Passing a DataFrame containing `SalePrice` raises `ValueError`.

---

## 1. Property Context Table (`data/synthetic/property_context.csv`)
**Grain:** One record per property `Id` (1:1 join with any input property table, e.g., `data/raw/train.csv` with 1,460 rows, `data/raw/test.csv` with 1,459 rows, or monitoring batches in Module 7).

| Column Name | Data Type | Unit | Valid Range | Generation Logic & Business Assumption | Provenance | Prediction Availability | Missing / Inference Handling |
|---|---|---|---|---|---|---|---|
| `Id` | `int64` | — | Positive integer (unique per batch) | Foreign key copied directly from input property table (sorted ascending before sampling). Not hard-coded to `1..1460`. | Raw / batch key | Key only (excluded from predictors) | Not nullable |
| `DistanceToSchool` | `float64` | `km` | `[0.1, 10.0]` | Hypothetical neighborhood base distance (by spatial zone of Ames — **not** ranked by `SalePrice`) multiplied by unbiased LogNormal noise: `base × LogNormal(mean=-0.5·σ², σ=0.25)` so `E[multiplier] = 1.0`, clipped to `[0.1, 10.0]`, rounded to 2 decimals. | Synthetic (`v1.2.0`) | Eligible predictor (scenario input) | Not nullable; inference falls back to neighborhood median if distance is omitted; if `Neighborhood` is missing or outside the 25 known categories, API rejects via Pydantic validation (preferred for Streamlit dropdown) or falls back to global median with an out-of-domain warning flag. |
| `DistanceToHospital` | `float64` | `km` | `[0.2, 15.0]` | Hypothetical neighborhood base distance to nearest regional hospital/clinic multiplied by unbiased LogNormal noise (`mean=-0.5·σ², σ=0.25`), clipped to `[0.2, 15.0]`, rounded to 2 decimals. | Synthetic (`v1.2.0`) | Eligible predictor (scenario input) | Same fallback policy as `DistanceToSchool` (neighborhood median; reject unknown/missing `Neighborhood` via Pydantic or global median + warning). |
| `DistanceToTransit` | `float64` | `km` | `[0.1, 5.0]` | Hypothetical neighborhood base distance to nearest transit/bus corridor multiplied by unbiased LogNormal noise (`mean=-0.5·σ², σ=0.28`), clipped to `[0.1, 5.0]`, rounded to 2 decimals. | Synthetic (`v1.2.0`) | Eligible predictor (scenario input) | Same fallback policy as `DistanceToSchool` (neighborhood median; reject unknown/missing `Neighborhood` via Pydantic or global median + warning). |
| `RenovationCount` | `int64` | `count` | `[0, 10]` | Conditional on recorded remodel flag and Ames pre-1950 registry rule: if `YearRemodAdd <= YearBuilt` **OR** (`YearBuilt < 1950` and `YearRemodAdd == 1950` — Ames sentinel value where pre-1950 remodel history was unrecorded, 166 rows in `train.csv`) → `0`; otherwise `clip(1 + Poisson(λ = 0.35 + max(0, YrSold - YearBuilt) / 35.0), 1, 10)`. All 3 chronology anomalies (`YrSold < YearRemodAdd`, `YrSold < YearBuilt`, `YearRemodAdd < YearBuilt`) are logged with counts and IDs in `generation_metadata.json` for Module 3. | Synthetic (`v1.2.0`) | Eligible predictor (scenario input) | Not nullable |
| `RenovationLevel` | `string` (enum) | — | `{"None", "Minor", "Major"}` | `"None"` if and only if `RenovationCount == 0`. Otherwise drawn from `{"Minor", "Major"}` conditioned on clamped remodel recency `recency = max(0, YrSold - YearRemodAdd)`: `P(Major) = 0.55` if recency ≤ 5 yrs, `0.40` if 6–15 yrs, `0.25` if > 15 yrs. Chronology anomalies (`YrSold < YearRemodAdd`, e.g., `Id = 524`) are logged in `generation_metadata.json` for Module 3. | Synthetic (`v1.2.0`) | Eligible predictor (scenario input) | Not nullable (note: read CSV with `keep_default_na=False` or `fillna("None")` so literal `"None"` is not parsed as `NaN`) |
| `DaysOnMarket` | `int64` | `days` | `[1, 365]` | Right-skewed `Gamma(shape=2.5, scale=μ/2.5)` clipped to `[1, 365]` and rounded to integer, where `HouseAge = max(0, YrSold - YearBuilt)` and `μ = clip(48.0 - 4.2·(OverallQual - 5.5) - 1.8·(OverallCond - 5.5) + 0.18·min(HouseAge, 100) + 0.004·max(0, GrLivArea - 1500) + 5.5·(prior_rate - 5.5), 14.0, 140.0)`. **Never uses `SalePrice`.** | Synthetic (`v1.2.0`) | **EDA only — EXCLUDED from model predictors** (post-listing outcome unavailable at valuation time; Module 6 API inference pipeline must NOT invoke `DaysOnMarket` generation) | Not nullable |

---

## 2. Market Context Table (`data/synthetic/market_context.csv`)
**Grain:** One record per unique `(ReferenceYear, ReferenceMonth)` from `2005-12` through `2010-07` (56 rows, including `2005-12` so that `2006-01` sales can perform a prior-month lagged lookup).

| Column Name | Data Type | Unit | Valid Range | Generation Logic & Business Assumption | Provenance | Prediction Availability | Missing / Inference Handling |
|---|---|---|---|---|---|---|---|
| `ReferenceYear` | `int64` | `year` | `2005..2010` | Calendar year of macro observation. | Synthetic calendar | Lookup key (prior month of `YrSold/MoSold`) | Not nullable |
| `ReferenceMonth` | `int64` | `month` | `1..12` | Calendar month of macro observation. | Synthetic calendar | Lookup key (prior month of `YrSold/MoSold`) | Not nullable |
| `LocalInterestRate` | `float64` | `%/year` | `[2.0, 10.0]` | Bounded smooth random walk starting at `6.10%` in `2005-12` with monthly increment `Normal(mean=-0.02, sd=0.14)`, clipped to `[2.0, 10.0]`, rounded to 2 decimals. Joined via **prior-month lagged lookup** (`t - 1`) to guarantee availability at decision time. | Synthetic (`v1.2.0`) | Eligible predictor (lagged lookup / scenario input) | **Serving fallback (Module 6–7):** if `(t - 1)` is outside `2005-12..2010-07`, use user-supplied `LocalInterestRate` or default to the latest month in `market_context.csv` (`2010-07`: `5.45%`) with an out-of-domain warning flag. |

---

## 3. Spatial Zone Assumptions (Hypothetical — Not Price-Ranked)
Neighborhood base distances (`km`) are grouped by hypothetical urban/suburban spatial ring in Ames:
- **Central / University Core** (`SWISU`, `OldTown`, `BrkSide`, `IDOTRR`, `Edwards`, `Crawfor`): closer to transit (`0.35–0.55 km`) and hospital (`1.40–2.20 km`), school (`0.75–1.05 km`).
- **Inner Suburban** (`NAmes`, `CollgCr`, `Sawyer`, `SawyerW`, `NWAmes`, `Veenker`, `ClearCr`, `Blueste`, `NPkVill`): moderate distances — school (`0.90–1.50 km`), hospital (`2.60–3.80 km`), transit (`0.65–1.10 km`).
- **Outer / Perimeter Suburban** (`NoRidge`, `NridgHt`, `StoneBr`, `Somerst`, `Gilbert`, `Timber`, `Blmngtn`, `Mitchel`, `MeadowV`, `BrDale`): further from central hospital (`4.30–6.20 km`) and transit (`1.15–1.90 km`), school (`1.15–1.85 km`).

---

## 4. Train/Serve Parity & Expected Analytical Behavior (Modules 2–7)
1. **Train/Serve Parity & Row-Level Determinism (Modules 6–7):** `generate_context()` seeds each row independently via `SHA-256(f"{seed}:{Id}")`, so the same `Id` receives identical synthetic values across subsets or batches and `test.csv` never repeats `train.csv`'s noise sequence. `lookup_prior_month_rate()` cleanly falls back to user input or `2010-07` (`5.45%`) with a warning flag. Unknown/missing `Neighborhood` values are rejected by Pydantic validation (preferred for Streamlit dropdown) or mapped to global median with a warning. Module 6 inference never generates `DaysOnMarket`.
2. **Expected Low Net Signal & Multicollinearity (Modules 4–5):** Because `SalePrice` is fixed historical data and synthetic features are generated strictly without `SalePrice`, `DistanceTo*` and `Renovation*` are expected to exhibit partial collinearity with `Neighborhood` / `HouseAge` and modest marginal predictive lift. This is an **expected consequence of honest anti-leakage design** — handle scientifically via VIF screening, ablation study (A/B/C), and feature selection in Modules 4–5 (never inject `SalePrice` into generation).
3. **Suburban Sprawl Pattern (Module 2 EDA):** In Ames, higher-priced newer neighborhoods (`NoRidge`, `NridgHt`, `StoneBr`, `Somerst`) lie in the Outer Suburban ring, while older budget neighborhoods (`IDOTRR`, `OldTown`, `Edwards`) lie in the Central Core. Consequently, `DistanceToTransit` and `DistanceToHospital` will correlate positively with `SalePrice` — consistent with U.S. suburban sprawl dynamics rather than a data error.

> **Note:** Synthetic variables represent documented scenario assumptions for analytics lifecycle training and must **not** be interpreted as observed empirical measurements or causal price drivers.

---

## 5. Clean Layer Notes (Module 3, `clean_version 1.0.0`)

`data/processed/clean_data.csv` keeps every field above with these changes (details: `docs/cleaning_rules.md`):

| Column | Change in clean layer | Type | Values |
|---|---|---|---|
| `RenovationLevel` | Literal `"None"` → `"Absent"` (same meaning: `RenovationCount == 0`) so default `pd.read_csv` no longer parses it as NaN. API/replay must call `standardize_rows()` to apply the same mapping. | `string` (enum) | `{"Absent", "Minor", "Major"}` |
| `HasGarage` | **New** flag, `1` if `GarageArea > 0` else `0`; added because `GarageYrBlt` of garage-less homes is set to `YearBuilt`. | `int64` | `{0, 1}` |
| `RemodYearCensored` | **New** flag, `1` if `YearBuilt < 1950` and `YearRemodAdd == 1950` (Ames records pre-1950 remodels as 1950). | `int64` | `{0, 1}` |
| `Utilities` | **Dropped** (100% `AllPub` on train). | — | — |
