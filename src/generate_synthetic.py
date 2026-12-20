"""
Deterministic synthetic contextual data generator and merger for the Ames Housing project.

Contract compliance (docs/DATA_MODEL_CONTRACT.md) — Version 1.1.0:
- Generates two synthetic tables without ANY dependency on SalePrice:
  1. data/synthetic/market_context.csv  (unique ReferenceYear, ReferenceMonth; includes prior month)
  2. data/synthetic/property_context.csv (1:1 with input property records by Id)
- Fixes Ames-specific domain nuances:
  * Treats YearBuilt < 1950 & YearRemodAdd == 1950 as unrecorded remodel (RenovationCount=0, RenovationLevel="None").
  * Clamps recency = max(0, YrSold - YearRemodAdd) and logs chronology anomalies (e.g., Id=524) for Module 3.
  * Uses multiplicative LogNormal noise with E[multiplier] = 1.0 for DistanceTo* so neighborhood means stay unbiased.
- Supports Train/Serve Parity (Module 6–7):
  * Exposes reusable generate_context(df, market_df=..., seed=..., fallback_rate=...) for any input DataFrame.
  * Provides lookup_prior_month_rate() with explicit fallback to latest known rate or user-supplied rate.
- Merges raw/train.csv + property_context.csv (1:1) + market_context.csv (many:1 prior-month lookup)
  into data/processed/merged_data.csv while leaving data/raw/train.csv immutable and SalePrice untouched.
- Writes provenance metadata (data/synthetic/generation_metadata.json), trend chart
  (reports/figures/market_interest_rate_trend.png), and QA report (reports/merge_qc.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

GENERATOR_VERSION = "1.2.0"
DEFAULT_SEED = 42

# Strictly pre-decision columns read from raw data for synthetic generation.
# SalePrice is intentionally EXCLUDED from this list to guarantee zero target leakage.
PRE_DECISION_COLUMNS = [
    "Id",
    "Neighborhood",
    "YearBuilt",
    "YearRemodAdd",
    "GrLivArea",
    "OverallQual",
    "OverallCond",
    "YrSold",
    "MoSold",
]

# Hypothetical neighborhood spatial profiles (school_km, hospital_km, transit_km).
# Assigned by geographic zone (Central/University, Inner Suburban, Outer Suburban), NOT by SalePrice.
NEIGHBORHOOD_PROFILES: Dict[str, Tuple[float, float, float]] = {
    # Central / University Core
    "SWISU": (0.75, 1.50, 0.35),
    "OldTown": (0.85, 1.40, 0.40),
    "BrkSide": (0.90, 1.65, 0.45),
    "IDOTRR": (1.05, 1.80, 0.50),
    "Edwards": (0.95, 2.20, 0.55),
    "Crawfor": (0.80, 2.10, 0.55),
    # Inner Suburban
    "NAmes": (0.95, 2.60, 0.65),
    "CollgCr": (1.10, 3.10, 0.75),
    "Sawyer": (1.05, 3.20, 0.80),
    "SawyerW": (1.25, 3.60, 0.90),
    "NWAmes": (1.00, 3.00, 0.80),
    "Veenker": (1.40, 3.40, 1.05),
    "ClearCr": (1.50, 3.80, 1.10),
    "Blueste": (1.15, 3.50, 0.85),
    "NPkVill": (0.90, 2.80, 0.70),
    # Outer / Perimeter Suburban
    "NoRidge": (1.35, 4.50, 1.35),
    "NridgHt": (1.45, 5.10, 1.55),
    "StoneBr": (1.70, 5.60, 1.75),
    "Somerst": (1.20, 4.30, 1.20),
    "Gilbert": (1.60, 5.80, 1.80),
    "Timber": (1.85, 6.20, 1.90),
    "Blmngtn": (1.50, 5.00, 1.45),
    "Mitchel": (1.40, 4.80, 1.30),
    "MeadowV": (1.30, 5.20, 1.25),
    "BrDale": (1.15, 4.40, 1.15),
}
DEFAULT_PROFILE = (1.25, 3.50, 0.95)

DISTANCE_SIGMAS = {
    "school": 0.25,
    "hospital": 0.25,
    "transit": 0.28,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prior_year_month(year: int, month: int) -> Tuple[int, int]:
    if month == 1:
        return year - 1, 12
    return year, month - 1


def _row_rng(base_seed: int, prop_id: int) -> np.random.Generator:
    """Create a deterministic per-row RNG from (base_seed, Id) for subset and cross-batch invariance."""
    digest = hashlib.sha256(f"{base_seed}:{prop_id}".encode("utf-8")).digest()
    row_seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return np.random.default_rng(row_seed)


def _sample_distance(rng: np.random.Generator, base: float, sigma: float, low: float, high: float) -> float:
    """Sample multiplicative LogNormal noise with E[multiplier] = 1.0, clipped to valid range."""
    mult = float(rng.lognormal(mean=-0.5 * (sigma**2), sigma=sigma))
    return round(float(np.clip(base * mult, low, high)), 2)


def generate_market_context(
    min_year: int,
    min_month: int,
    max_year: int,
    max_month: int,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Generate monthly LocalInterestRate table covering 1 month before min_month through max_month."""
    start_year, start_month = prior_year_month(min_year, min_month)

    months = []
    y, m = start_year, start_month
    while (y, m) <= (max_year, max_month):
        months.append((y, m))
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1

    rng = np.random.default_rng(seed)
    rates = np.empty(len(months), dtype=float)
    rates[0] = 6.10  # Initial hypothetical local rate (%/year)
    for idx in range(1, len(months)):
        step = rng.normal(loc=-0.02, scale=0.14)
        rates[idx] = float(np.clip(rates[idx - 1] + step, 2.0, 10.0))

    market_df = pd.DataFrame(
        {
            "ReferenceYear": [ym[0] for ym in months],
            "ReferenceMonth": [ym[1] for ym in months],
            "LocalInterestRate": np.round(rates, 2),
        }
    )
    return market_df


def lookup_prior_month_rate(
    year: int,
    month: int,
    market_df: pd.DataFrame,
    fallback_rate: Optional[float] = None,
) -> Tuple[float, bool]:
    """
    Look up prior-month LocalInterestRate from market_df.
    If (PriorYear, PriorMonth) is outside market_df (e.g., Module 6 inference / Module 7 new batch),
    falls back to user-provided fallback_rate or the latest available rate in market_df.
    Returns (rate, fallback_used).
    """
    py, pm = prior_year_month(int(year), int(month))
    match = market_df[(market_df["ReferenceYear"] == py) & (market_df["ReferenceMonth"] == pm)]
    if not match.empty:
        return float(match["LocalInterestRate"].iloc[0]), False

    if fallback_rate is not None:
        return round(float(np.clip(fallback_rate, 2.0, 10.0)), 2), True

    latest_row = market_df.sort_values(["ReferenceYear", "ReferenceMonth"]).iloc[-1]
    return float(latest_row["LocalInterestRate"]), True


def generate_property_context(
    pre_decision_df: pd.DataFrame,
    market_df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    fallback_rate: Optional[float] = None,
) -> pd.DataFrame:
    """Generate 1:1 synthetic contextual features per property Id without using SalePrice."""
    prop_df, _ = _generate_property_context_with_audit(
        pre_decision_df=pre_decision_df,
        market_df=market_df,
        seed=seed,
        fallback_rate=fallback_rate,
    )
    return prop_df


def _generate_property_context_with_audit(
    pre_decision_df: pd.DataFrame,
    market_df: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    fallback_rate: Optional[float] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Internal generator returning both property_context DataFrame and domain/chronology audit dict."""
    if "SalePrice" in pre_decision_df.columns:
        raise ValueError("Anti-leakage guard triggered: SalePrice must not be passed to generator.")

    missing_cols = [c for c in PRE_DECISION_COLUMNS if c not in pre_decision_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required pre-decision columns: {missing_cols}")

    df = pre_decision_df[PRE_DECISION_COLUMNS].sort_values("Id").reset_index(drop=True)
    n = len(df)

    # Fast dict lookup with fallback to latest known rate or fallback_rate
    rate_lookup = market_df.set_index(["ReferenceYear", "ReferenceMonth"])["LocalInterestRate"].to_dict()
    latest_market_rate = float(market_df.sort_values(["ReferenceYear", "ReferenceMonth"]).iloc[-1]["LocalInterestRate"])
    effective_fallback = (
        round(float(np.clip(fallback_rate, 2.0, 10.0)), 2) if fallback_rate is not None else latest_market_rate
    )

    d_school = np.empty(n, dtype=float)
    d_hospital = np.empty(n, dtype=float)
    d_transit = np.empty(n, dtype=float)
    renov_count = np.empty(n, dtype=int)
    renov_level = np.empty(n, dtype=object)
    dom = np.empty(n, dtype=int)

    pre1950_unrecorded_ids: List[int] = []
    yr_lt_remod_ids: List[int] = []
    yr_lt_built_ids: List[int] = []
    remod_lt_built_ids: List[int] = []
    fallback_rate_ids: List[int] = []

    for i, row in enumerate(df.itertuples(index=False)):
        prop_id = int(row.Id)
        rng = _row_rng(seed, prop_id)
        base_s, base_h, base_t = NEIGHBORHOOD_PROFILES.get(str(row.Neighborhood), DEFAULT_PROFILE)

        d_school[i] = _sample_distance(rng, base_s, DISTANCE_SIGMAS["school"], 0.1, 10.0)
        d_hospital[i] = _sample_distance(rng, base_h, DISTANCE_SIGMAS["hospital"], 0.2, 15.0)
        d_transit[i] = _sample_distance(rng, base_t, DISTANCE_SIGMAS["transit"], 0.1, 5.0)

        built_year = int(row.YearBuilt)
        remod_year = int(row.YearRemodAdd)
        sold_year = int(row.YrSold)
        sold_month = int(row.MoSold)

        if sold_year < built_year:
            yr_lt_built_ids.append(prop_id)
        if sold_year < remod_year:
            yr_lt_remod_ids.append(prop_id)
        if remod_year < built_year:
            remod_lt_built_ids.append(prop_id)

        age = max(0, sold_year - built_year)
        is_unrecorded_pre1950 = (built_year < 1950) and (remod_year == 1950)
        if is_unrecorded_pre1950:
            pre1950_unrecorded_ids.append(prop_id)

        if remod_year <= built_year or is_unrecorded_pre1950:
            renov_count[i] = 0
            renov_level[i] = "None"
        else:
            lam = 0.35 + (age / 35.0)
            count_val = int(np.clip(1 + rng.poisson(lam=lam), 1, 10))
            renov_count[i] = count_val
            recency = max(0, sold_year - remod_year)
            if recency <= 5:
                p_major = 0.55
            elif recency <= 15:
                p_major = 0.40
            else:
                p_major = 0.25
            renov_level[i] = "Major" if rng.random() < p_major else "Minor"

        # DaysOnMarket (EDA-only): driven by pre-decision structural attributes + prior-month rate
        py, pm = prior_year_month(sold_year, sold_month)
        if (py, pm) in rate_lookup:
            prior_rate = float(rate_lookup[(py, pm)])
        else:
            prior_rate = effective_fallback
            fallback_rate_ids.append(prop_id)

        qual = int(row.OverallQual)
        cond = int(row.OverallCond)
        area = float(row.GrLivArea)

        expected_dom = (
            48.0
            - 4.2 * (qual - 5.5)
            - 1.8 * (cond - 5.5)
            + 0.18 * min(age, 100)
            + 0.004 * max(0.0, area - 1500.0)
            + 5.5 * (prior_rate - 5.5)
        )
        expected_dom = float(np.clip(expected_dom, 14.0, 140.0))
        gamma_shape = 2.5
        gamma_scale = expected_dom / gamma_shape
        dom_val = int(np.clip(np.round(rng.gamma(shape=gamma_shape, scale=gamma_scale)), 1, 365))
        dom[i] = dom_val

    prop_df = pd.DataFrame(
        {
            "Id": df["Id"].astype(int),
            "DistanceToSchool": d_school,
            "DistanceToHospital": d_hospital,
            "DistanceToTransit": d_transit,
            "RenovationCount": renov_count,
            "RenovationLevel": renov_level,
            "DaysOnMarket": dom,
        }
    )
    audit = {
        "total_input_rows": n,
        "pre1950_remod1950_count": len(pre1950_unrecorded_ids),
        "yr_sold_lt_remod_count": len(yr_lt_remod_ids),
        "yr_sold_lt_remod_ids": yr_lt_remod_ids,
        "yr_sold_lt_built_count": len(yr_lt_built_ids),
        "yr_sold_lt_built_ids": yr_lt_built_ids,
        "remod_lt_built_count": len(remod_lt_built_ids),
        "remod_lt_built_ids": remod_lt_built_ids,
        "interest_rate_fallback_count": len(fallback_rate_ids),
        "interest_rate_fallback_ids": fallback_rate_ids[:20],
    }
    return prop_df, audit


def generate_context(
    df: pd.DataFrame,
    market_df: Optional[pd.DataFrame] = None,
    seed: int = DEFAULT_SEED,
    fallback_rate: Optional[float] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Reusable entry point for Module 1 (train), Module 6 (inference), and Module 7 (monitoring/test batches).
    Accepts any DataFrame containing PRE_DECISION_COLUMNS (must NOT contain SalePrice).
    Returns (property_context_df, market_context_df, audit_info).
    """
    if "SalePrice" in df.columns:
        raise ValueError("Anti-leakage guard triggered: drop SalePrice before calling generate_context().")

    pre_df = df[PRE_DECISION_COLUMNS].copy()
    if market_df is None:
        min_ym = int((pre_df["YrSold"] * 100 + pre_df["MoSold"]).min())
        max_ym = int((pre_df["YrSold"] * 100 + pre_df["MoSold"]).max())
        market_df = generate_market_context(min_ym // 100, min_ym % 100, max_ym // 100, max_ym % 100, seed=seed)

    prop_df, audit = _generate_property_context_with_audit(
        pre_decision_df=pre_df,
        market_df=market_df,
        seed=seed,
        fallback_rate=fallback_rate,
    )
    return prop_df, market_df, audit


def merge_and_validate(
    raw_df: pd.DataFrame,
    property_df: pd.DataFrame,
    market_df: pd.DataFrame,
    fallback_rate: Optional[float] = None,
) -> pd.DataFrame:
    """Merge raw_df with property_context (1:1) and market_context (many:1 prior-month with fallback)."""
    merged = raw_df.merge(property_df, on="Id", how="left", validate="one_to_one")

    rates = []
    for y, m in zip(merged["YrSold"], merged["MoSold"]):
        rate, _ = lookup_prior_month_rate(int(y), int(m), market_df, fallback_rate=fallback_rate)
        rates.append(rate)
    merged["LocalInterestRate"] = rates

    # Strict contract assertions
    assert len(merged) == len(raw_df), f"Row count mismatch: {len(merged)} != {len(raw_df)}"
    assert merged["Id"].is_unique, "Duplicate Id detected after merge."
    if "SalePrice" in raw_df.columns:
        assert (merged["SalePrice"].values == raw_df["SalePrice"].values).all(), "SalePrice modified during merge!"

    synth_cols = [
        "DistanceToSchool",
        "DistanceToHospital",
        "DistanceToTransit",
        "RenovationCount",
        "RenovationLevel",
        "DaysOnMarket",
        "LocalInterestRate",
    ]
    null_counts = merged[synth_cols].isnull().sum()
    assert int(null_counts.sum()) == 0, f"Nulls found in synthetic columns:\n{null_counts}"

    # Domain & consistency assertions
    assert merged["DistanceToSchool"].between(0.1, 10.0).all()
    assert merged["DistanceToHospital"].between(0.2, 15.0).all()
    assert merged["DistanceToTransit"].between(0.1, 5.0).all()
    assert merged["RenovationCount"].between(0, 10).all()
    assert merged["RenovationLevel"].isin(["None", "Minor", "Major"]).all()
    assert ((merged["RenovationCount"] == 0) == (merged["RenovationLevel"] == "None")).all()
    assert merged["DaysOnMarket"].between(1, 365).all()
    assert merged["LocalInterestRate"].between(2.0, 10.0).all()

    return merged


def plot_market_rate_trend(market_df: pd.DataFrame, out_path: Path) -> bool:
    """Save 56-month LocalInterestRate line chart for visual verification."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    df = market_df.sort_values(["ReferenceYear", "ReferenceMonth"]).reset_index(drop=True)
    labels = [f"{int(y)}-{int(m):02d}" for y, m in zip(df["ReferenceYear"], df["ReferenceMonth"])]

    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.plot(range(len(df)), df["LocalInterestRate"], marker="o", markersize=3.5, linewidth=1.8, color="#1f77b4", label="LocalInterestRate")
    ax.set_title("Synthetic Monthly LocalInterestRate Trend (2005-12 to 2010-07, seed=42)")
    ax.set_ylabel("LocalInterestRate (%/year)")
    ax.set_xlabel("Reference Month")
    ax.set_ylim(max(2.0, df["LocalInterestRate"].min() - 0.5), min(10.0, df["LocalInterestRate"].max() + 0.5))
    ax.grid(True, linestyle="--", alpha=0.4)

    # Mark the single chronological boundary between Development (train/cal/test: 2006-01..2009-10)
    # and Chronological Replay (2009-11..2010-07)
    if "2009-10" in labels and "2009-11" in labels:
        cut_x = labels.index("2009-10") + 0.5
        ax.axvline(cut_x, color="#d62728", linestyle="--", linewidth=1.6, label="Chronological Split: Dev (train/cal/test) | Replay (>=2009-11)")
        ax.axvspan(cut_x, len(df) - 0.5, color="#ff9896", alpha=0.14)
        ax.legend(loc="upper right", fontsize=8.5)

    tick_idx = list(range(0, len(df), 6))
    if tick_idx[-1] != len(df) - 1:
        # Avoid overlapping last two tick labels (e.g., 2010-06 and 2010-07)
        if (len(df) - 1) - tick_idx[-1] < 3:
            tick_idx[-1] = len(df) - 1
        else:
            tick_idx.append(len(df) - 1)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([labels[i] for i in tick_idx], rotation=35, ha="right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def write_merge_qc_report(
    report_path: Path,
    raw_df: pd.DataFrame,
    property_df: pd.DataFrame,
    market_df: pd.DataFrame,
    merged_df: pd.DataFrame,
    seed: int,
    alt_property_df: pd.DataFrame,
    audit: dict,
    chart_saved: bool,
    chart_rel_path: str,
) -> None:
    """Write QA report summarizing join integrity, domain audits, ranges, neighborhood profiles, and seed sensitivity."""
    synth_num = [
        "DistanceToSchool",
        "DistanceToHospital",
        "DistanceToTransit",
        "RenovationCount",
        "DaysOnMarket",
        "LocalInterestRate",
    ]
    stats_tbl = merged_df[synth_num].describe().T[["min", "mean", "50%", "std", "max"]].round(2)

    renov_dist = merged_df["RenovationLevel"].value_counts().to_dict()

    # Seed sensitivity check (seed vs seed+1)
    sens_rows = []
    for col in ["DistanceToSchool", "DistanceToHospital", "DistanceToTransit", "RenovationCount", "DaysOnMarket"]:
        m1 = property_df[col].mean()
        m2 = alt_property_df[col].mean()
        sens_rows.append(f"| `{col}` | {m1:.3f} | {m2:.3f} | {abs(m1 - m2):.3f} |")

    nb_summary = (
        merged_df.groupby("Neighborhood")[["DistanceToSchool", "DistanceToHospital", "DistanceToTransit"]]
        .mean()
        .round(2)
        .head(10)
    )

    lines = [
        "# Merge & Synthetic Data Quality Control Report",
        "",
        f"- **Generator Version:** `{GENERATOR_VERSION}`",
        f"- **Seed:** `{seed}`",
        f"- **Generated At (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`",
        "",
        "## 1. Join Integrity, Anti-Leakage & Domain Edge-Case Audit",
        f"- Raw `train.csv` rows: **{len(raw_df):,}** (cols: {raw_df.shape[1]})",
        f"- `property_context.csv` rows: **{len(property_df):,}** (1:1 join on `Id` — PASS)",
        f"- `market_context.csv` rows: **{len(market_df):,}** (`2005-12` to `2010-07`, unique `(ReferenceYear, ReferenceMonth)` — PASS)",
        f"- `merged_data.csv` rows: **{len(merged_df):,}** (cols: {merged_df.shape[1]}, 0 fanout, 0 lost IDs — PASS)",
        "- `SalePrice` preservation: **100% identical** to raw `train.csv` — PASS",
        "- Synthetic column nulls: **0** — PASS",
        "- `RenovationCount == 0` iff `RenovationLevel == 'None'`: **100% PASS**",
        f"- Ames pre-1950 sentinel (`YearBuilt < 1950 & YearRemodAdd == 1950`): **{audit['pre1950_remod1950_count']} records** treated as unrecorded remodel (`RenovationCount=0`, `RenovationLevel='None'`).",
        f"- Chronology anomalies flagged for Module 3 (`YrSold < YearRemodAdd`): **{audit['yr_sold_lt_remod_count']} records**, IDs `{audit['yr_sold_lt_remod_ids']}` (clamped `recency = max(0, YrSold - YearRemodAdd)`).",
        f"- Chronology anomalies (`YrSold < YearBuilt`): **{audit['yr_sold_lt_built_count']} records**, IDs `{audit['yr_sold_lt_built_ids']}`.",
        f"- Chronology anomalies (`YearRemodAdd < YearBuilt`): **{audit['remod_lt_built_count']} records**, IDs `{audit['remod_lt_built_ids']}`.",
        f"- Prior-month `LocalInterestRate` fallback triggered: **{audit['interest_rate_fallback_count']} records** (0 expected on historical `train.csv`).",
        "",
        "## 2. Synthetic Feature Summary Statistics",
        "",
        stats_tbl.to_markdown(),
        "",
        f"- `RenovationLevel` distribution: `{renov_dist}`",
        "",
        "## 3. Sample Neighborhood Mean Distances (First 10 Alphabetical — Unbiased LogNormal Noise)",
        "",
        nb_summary.to_markdown(),
        "",
        "## 4. Seed Sensitivity Check (`seed=42` vs `seed=43`)",
        "",
        "| Field | Mean (seed=42) | Mean (seed=43) | Abs Diff |",
        "|---|---:|---:|---:|",
        *sens_rows,
        "",
    ]
    if chart_saved:
        lines.extend(
            [
                "## 5. Monthly `LocalInterestRate` Visual Check (56 Months)",
                "",
                f"![Monthly LocalInterestRate Trend]({chart_rel_path})",
                "",
            ]
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic context and merge with Ames raw train.csv.")
    parser.add_argument("--raw-train", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--out-synthetic-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--out-merged", type=Path, default=Path("data/processed/merged_data.csv"))
    parser.add_argument("--out-report", type=Path, default=Path("reports/merge_qc.md"))
    parser.add_argument("--out-rate-chart", type=Path, default=Path("reports/figures/market_interest_rate_trend.png"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    raw_df = pd.read_csv(args.raw_train)
    pre_decision_df = raw_df[PRE_DECISION_COLUMNS].copy()

    property_df, market_df, audit = generate_context(pre_decision_df, market_df=None, seed=args.seed)
    alt_property_df, _, _ = generate_context(pre_decision_df, market_df=market_df, seed=args.seed + 1)

    merged_df = merge_and_validate(raw_df, property_df, market_df)

    args.out_synthetic_dir.mkdir(parents=True, exist_ok=True)
    args.out_merged.parent.mkdir(parents=True, exist_ok=True)

    market_path = args.out_synthetic_dir / "market_context.csv"
    property_path = args.out_synthetic_dir / "property_context.csv"
    metadata_path = args.out_synthetic_dir / "generation_metadata.json"

    market_df.to_csv(market_path, index=False)
    property_df.to_csv(property_path, index=False)
    merged_df.to_csv(args.out_merged, index=False)

    chart_saved = plot_market_rate_trend(market_df, args.out_rate_chart)

    metadata = {
        "generator_version": GENERATOR_VERSION,
        "seed": args.seed,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_raw_train": str(args.raw_train),
        "input_raw_train_sha256": sha256_file(args.raw_train),
        "pre_decision_columns_used": PRE_DECISION_COLUMNS,
        "distance_lognormal_sigmas": DISTANCE_SIGMAS,
        "domain_audit": audit,
        "outputs": {
            "market_context_csv": {
                "path": str(market_path),
                "rows": len(market_df),
                "sha256": sha256_file(market_path),
            },
            "property_context_csv": {
                "path": str(property_path),
                "rows": len(property_df),
                "sha256": sha256_file(property_path),
            },
            "merged_data_csv": {
                "path": str(args.out_merged),
                "rows": len(merged_df),
                "cols": merged_df.shape[1],
                "sha256": sha256_file(args.out_merged),
            },
            "market_rate_chart_png": str(args.out_rate_chart) if chart_saved else None,
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    write_merge_qc_report(
        report_path=args.out_report,
        raw_df=raw_df,
        property_df=property_df,
        market_df=market_df,
        merged_df=merged_df,
        seed=args.seed,
        alt_property_df=alt_property_df,
        audit=audit,
        chart_saved=chart_saved,
        chart_rel_path="figures/market_interest_rate_trend.png",
    )
    print(
        f"Generated v{GENERATOR_VERSION}: market_context ({len(market_df)} rows), "
        f"property_context ({len(property_df)} rows), merged_data ({merged_df.shape}), "
        f"chart_saved={chart_saved}."
    )


if __name__ == "__main__":
    main()
