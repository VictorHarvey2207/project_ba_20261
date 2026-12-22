"""
Module 3 — Data Cleaning for the Ames House Price project (HomeValue Analytics).

Input : data/processed/merged_data.csv   (Kaggle train.csv + synthetic context, 1,460 x 88)
        data/processed/split_manifest.csv (train / calibration / test / replay)
Output: data/processed/clean_data.csv     (analysis-ready table for Module 4)
        data/processed/clean_metadata.json
        docs/cleaning_audit_log.csv        (one row per changed cell / dropped row / deferred NA)
        reports/cleaning/*.csv             (before/after comparison tables)

Principles (docs/DATA_MODEL_CONTRACT.md §1, §4, §5 and reports/eda_v1.md §5.2):
- Raw / merged inputs are never overwritten.
- Only deterministic, row-level rules are applied to every partition (same rules the API can reuse).
  Nothing here is "learned" from the data (no medians, modes, quantiles): learned imputation,
  encoding and scaling belong to the Module 4 pipeline and must be fit inside training folds.
- Row exclusion (implausible outliers) is applied to the `train` partition only.
  Calibration / test / replay rows are kept untouched so evaluation stays unbiased.
- SalePrice is never modified.

Run:  python src/clean_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

CLEAN_VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parents[1]

# Token for "feature does not exist" (no basement, no garage, no pool ...).
# The literal "None" / "NA" are avoided on purpose: pandas.read_csv turns them into NaN by default.
ABSENT = "Absent"

# Read options that keep every literal label as text; only empty cells become NaN.
READ_KW = dict(keep_default_na=False, na_values=[""])

# ---------------------------------------------------------------------------------------------
# Rule definitions
# ---------------------------------------------------------------------------------------------

# C02 — inconsistent category labels -> official code in Kaggle data_description.txt
LABEL_MAP: dict[str, dict[str, str]] = {
    "MSZoning": {"C (all)": "C"},
    # property type naming (the example given in the project announcement)
    "BldgType": {"2fmCon": "2FmCon", "Duplex": "Duplx", "Twnhs": "TwnhsI"},
    # Exterior2nd spells the same materials differently from Exterior1st
    "Exterior2nd": {"Wd Shng": "WdShing", "CmentBd": "CemntBd", "Brk Cmn": "BrkComm"},
}

# C04 — structural absence: NaN means "the house has no such feature" when the indicator is true.
# indicator is evaluated on the row; None means "NaN always means absent" for that column.
STRUCTURAL_GROUPS: list[tuple[str, list[str]]] = [
    ("TotalBsmtSF == 0", ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]),
    ("GarageArea == 0", ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]),
    ("Fireplaces == 0", ["FireplaceQu"]),
    ("PoolArea == 0", ["PoolQC"]),
    ("always", ["Alley", "Fence", "MiscFeature"]),
]

# C08 — columns with (almost) no information on the training partition
NEAR_CONSTANT_DROP = ["Utilities"]  # train: 100% AllPub; only Id 945 (calibration) is NoSeWa

# C10 — implausible transactions (EDA DQ-03): very large house sold far below market,
# both are 'Partial' sales of unfinished new homes. Rule-based, not hard-coded IDs.
OUTLIER_RULE = "GrLivArea > 4000 and SalePrice < 300000"

# Columns where NaN is a TRUE unknown and is intentionally left for the Module 4 pipeline
# (imputer fitted inside training folds only).
DEFERRED_NA_COLUMNS = ["LotFrontage", "Electrical", "BsmtExposure", "BsmtFinType2", "MasVnrType"]


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def load_merged(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, **READ_KW)


def load_clean_data(path: Path | str = ROOT / "data/processed/clean_data.csv") -> pd.DataFrame:
    """Loader for downstream modules: keeps labels such as 'Absent' and 'SC20' as text."""
    df = pd.read_csv(path, **READ_KW)
    df["MSSubClass"] = df["MSSubClass"].astype(str)
    return df


class AuditLog:
    """Collects one record per changed cell, dropped row/column or deferred missing value."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def cell(self, df: pd.DataFrame, mask: pd.Series, col: str, new, rule: str, note: str) -> None:
        for idx in df.index[mask]:
            old = df.at[idx, col]
            self.rows.append(
                dict(Id=int(df.at[idx, "Id"]), column=col, action="modify",
                     old_value="" if pd.isna(old) else old, new_value="" if pd.isna(new) else new,
                     rule_id=rule, note=note)
            )

    def add(self, Id, column: str, action: str, rule: str, note: str, old="", new="") -> None:
        self.rows.append(dict(Id=Id, column=column, action=action, old_value=old, new_value=new,
                              rule_id=rule, note=note))

    def frame(self) -> pd.DataFrame:
        cols = ["Id", "column", "action", "old_value", "new_value", "rule_id", "note"]
        return pd.DataFrame(self.rows, columns=cols)


def _set(df: pd.DataFrame, mask: pd.Series, col: str, value, log: AuditLog, rule: str, note: str) -> None:
    if mask.any():
        log.cell(df, mask, col, value, rule, note)
        df.loc[mask, col] = value


# ---------------------------------------------------------------------------------------------
# Row-level rules (safe to reuse at inference time — no row is dropped here)
# ---------------------------------------------------------------------------------------------

def standardize_rows(df: pd.DataFrame, log: AuditLog | None = None) -> pd.DataFrame:
    """Apply rules C01–C07 to any batch (training data, API request, replay batch)."""
    log = log or AuditLog()
    df = df.copy()

    # C01 — trim stray whitespace in every text column
    text_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype).startswith("str")]
    for col in text_cols:
        stripped = df[col].where(df[col].isna(), df[col].astype(str).str.strip())
        changed = df[col].notna() & (stripped != df[col])
        if changed.any():
            for idx in df.index[changed]:
                log.cell(df, df.index == idx, col, stripped[idx], "C01", "strip whitespace")
            df[col] = stripped

    # C02 — harmonise inconsistent labels to the official data_description codes
    for col, mapping in LABEL_MAP.items():
        if col not in df.columns:
            continue
        for old, new in mapping.items():
            _set(df, df[col] == old, col, new, log, "C02", f"label '{old}' -> '{new}'")

    # C03 — MSSubClass is a nominal code stored as an integer -> text 'SC<code>'
    if "MSSubClass" in df.columns:
        as_text = "SC" + df["MSSubClass"].astype(str).str.replace(r"^SC", "", regex=True)
        df["MSSubClass"] = as_text  # logged once as a column-level action (1,460 identical edits)
        log.add("ALL", "MSSubClass", "retype", "C03", "integer code -> nominal text, e.g. 20 -> SC20")

    # C04 — structural absence: NaN means "no such feature"
    for indicator, cols in STRUCTURAL_GROUPS:
        if indicator == "always":
            has_none = pd.Series(True, index=df.index)
        else:
            col_ind, _, val = indicator.split()
            has_none = df[col_ind] == float(val)
        for col in cols:
            if col in df.columns:
                _set(df, df[col].isna() & has_none, col, ABSENT, log, "C04",
                     f"structural absence ({indicator})")

    # C04b — masonry veneer: no type and area 0 / missing -> no veneer
    if {"MasVnrType", "MasVnrArea"} <= set(df.columns):
        # tiny areas (<= 1 sq ft) with no type are data-entry noise -> 0
        noise = df["MasVnrType"].isna() & (df["MasVnrArea"] > 0) & (df["MasVnrArea"] <= 1)
        _set(df, noise, "MasVnrArea", 0.0, log, "C06", "area <= 1 sqft without veneer type -> 0")
        # a type is recorded but the area is 0 -> no veneer
        type_no_area = df["MasVnrType"].notna() & (df["MasVnrType"] != ABSENT) & (df["MasVnrArea"] == 0)
        _set(df, type_no_area, "MasVnrType", ABSENT, log, "C06", "veneer type recorded but area = 0 -> Absent")
        both_missing = df["MasVnrType"].isna() & df["MasVnrArea"].isna()
        _set(df, both_missing, "MasVnrArea", 0.0, log, "C05", "type and area both missing -> no veneer (EDA DQ-02)")
        no_veneer = df["MasVnrType"].isna() & (df["MasVnrArea"] == 0)
        _set(df, no_veneer, "MasVnrType", ABSENT, log, "C04", "structural absence (MasVnrArea == 0)")
        # remaining: area > 1 but type unknown -> left NaN for the pipeline (deferred)

    # C04c — synthetic RenovationLevel uses literal "None" (parsed as NaN by default readers)
    if "RenovationLevel" in df.columns:
        no_reno = df["RenovationLevel"].isna() | (df["RenovationLevel"] == "None")
        _set(df, no_reno, "RenovationLevel", ABSENT, log, "C04",
             "no renovation (RenovationCount == 0) -> 'Absent' (was literal 'None')")

    # C05 — GarageYrBlt has no meaning without a garage. Filling 0 would create a 2,000-year outlier
    # (EDA DQ-01), so we use YearBuilt and keep the information in an explicit HasGarage flag.
    if {"GarageYrBlt", "GarageArea", "YearBuilt"} <= set(df.columns):
        df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
        no_garage = df["GarageYrBlt"].isna() & (df["HasGarage"] == 0)
        if no_garage.any():
            for idx in df.index[no_garage]:
                log.cell(df, df.index == idx, "GarageYrBlt", df.at[idx, "YearBuilt"], "C05",
                         "no garage -> GarageYrBlt = YearBuilt (+ HasGarage = 0)")
            df.loc[no_garage, "GarageYrBlt"] = df.loc[no_garage, "YearBuilt"]
        df["GarageYrBlt"] = df["GarageYrBlt"].astype("Int64")

    # C07 — chronology: a remodel cannot be after the sale (EDA DQ-04, Id 524)
    if {"YearRemodAdd", "YrSold"} <= set(df.columns):
        late = df["YearRemodAdd"] > df["YrSold"]
        if late.any():
            for idx in df.index[late]:
                log.cell(df, df.index == idx, "YearRemodAdd", df.at[idx, "YrSold"], "C07",
                         "YearRemodAdd > YrSold -> clipped to YrSold")
            df.loc[late, "YearRemodAdd"] = df.loc[late, "YrSold"]
        # Ames records pre-1950 remodels as 1950: keep the value, flag that the date is censored
        if "YearBuilt" in df.columns:
            df["RemodYearCensored"] = ((df["YearBuilt"] < 1950) & (df["YearRemodAdd"] == 1950)).astype(int)

    return df


# ---------------------------------------------------------------------------------------------
# Full cleaning of the labelled dataset
# ---------------------------------------------------------------------------------------------

def clean(merged: pd.DataFrame, manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    log = AuditLog()
    if not merged["Id"].is_unique:
        raise ValueError("Id must be unique in merged data")
    if set(merged["Id"]) != set(manifest["Id"]):
        raise ValueError("merged data and split manifest must contain the same Ids")

    part = manifest.set_index("Id")["partition"]
    df = merged.copy()
    df["partition"] = df["Id"].map(part)
    original_price = df.set_index("Id")["SalePrice"].copy()

    # C01–C07 row-level rules
    df = standardize_rows(df, log)

    # C08 — drop near-constant columns (decided on train partition only)
    for col in NEAR_CONSTANT_DROP:
        train_share = df.loc[df["partition"] == "train", col].value_counts(normalize=True).iloc[0]
        log.add("ALL", col, "drop_column", "C08",
                f"top value share on train = {train_share:.4f}; carries no information")
        df = df.drop(columns=col)

    # C09 — duplicates (all columns except Id)
    feature_cols = [c for c in df.columns if c not in ("Id", "partition")]
    dup = df.duplicated(subset=feature_cols, keep="first")
    for Id in df.loc[dup, "Id"]:
        log.add(int(Id), "*", "drop_row", "C09", "exact duplicate of an earlier record")
    df = df.loc[~dup]

    # C10 — implausible outliers, train partition only
    outlier = (df["partition"] == "train") & df.eval(OUTLIER_RULE)
    for _, r in df.loc[outlier].iterrows():
        log.add(int(r["Id"]), "*", "drop_row", "C10",
                f"train-only outlier: GrLivArea={r['GrLivArea']}, SalePrice={r['SalePrice']}, "
                f"SaleCondition={r['SaleCondition']}")
    held_out_outliers = df.loc[(df["partition"] != "train") & df.eval(OUTLIER_RULE), "Id"].tolist()
    df = df.loc[~outlier]

    # C11 — log true unknowns that stay NaN for the Module 4 pipeline
    for col in DEFERRED_NA_COLUMNS:
        for Id in df.loc[df[col].isna(), "Id"]:
            log.add(int(Id), col, "defer_impute", "C11", "true unknown; impute inside training folds (Module 4)")

    # Flags only (no change) — documented for Module 4 / report
    misc = df["MiscFeature"].ne(ABSENT) & (df["MiscVal"] == 0)
    for Id in df.loc[misc, "Id"]:
        log.add(int(Id), "MiscVal", "flag", "F01", "MiscFeature present but MiscVal = 0 (kept)")

    df = df.drop(columns="partition").sort_values("Id").reset_index(drop=True)

    # Post-conditions
    remaining_na = df.isna().sum()
    unexpected = [c for c in remaining_na[remaining_na > 0].index if c not in DEFERRED_NA_COLUMNS]
    if unexpected:
        raise AssertionError(f"Unexpected missing values after cleaning: {unexpected}")
    if not df["Id"].is_unique:
        raise AssertionError("Id not unique after cleaning")
    if not (df.set_index("Id")["SalePrice"] == original_price.loc[df["Id"]]).all():
        raise AssertionError("SalePrice must never change")
    text_cols = df.select_dtypes(exclude="number").columns
    if df[text_cols].isin(["None", "NA", "nan", ""]).any().any():
        raise AssertionError("Ambiguous missing-value tokens remain")

    audit = log.frame()
    summary = dict(
        rows_in=int(len(merged)), rows_out=int(len(df)),
        cols_in=int(merged.shape[1]), cols_out=int(df.shape[1]),
        dropped_rows=audit.loc[audit.action == "drop_row", "Id"].astype(int).tolist(),
        dropped_columns=audit.loc[audit.action == "drop_column", "column"].tolist(),
        added_columns=["HasGarage", "RemodYearCensored"],
        held_out_rows_matching_outlier_rule=[int(i) for i in held_out_outliers],
        remaining_missing={c: int(v) for c, v in df.isna().sum().items() if v > 0},
        actions_by_rule=audit.groupby("rule_id").size().to_dict(),
    )
    return df, audit, summary


# ---------------------------------------------------------------------------------------------
# Before / after comparison tables
# ---------------------------------------------------------------------------------------------

def before_after_tables(merged: pd.DataFrame, clean_df: pd.DataFrame, manifest: pd.DataFrame) -> dict[str, pd.DataFrame]:
    before_na = merged.isna().sum()
    after_na = clean_df.isna().sum().reindex(before_na.index)
    missing = pd.DataFrame({
        "missing_before": before_na,
        "missing_after": after_na,
        "pct_before": (before_na / len(merged) * 100).round(2),
        "pct_after": (after_na / len(clean_df) * 100).round(2),
    })
    missing["column_dropped"] = missing["missing_after"].isna()
    missing = missing[(missing.missing_before > 0) | (missing.missing_after.fillna(0) > 0)]
    missing = missing.sort_values("missing_before", ascending=False).reset_index(names="column")

    labels = []
    for col, mapping in LABEL_MAP.items():
        for old, new in mapping.items():
            labels.append(dict(column=col, label_before=old, label_after=new,
                               rows=int((merged[col] == old).sum())))
    labels = pd.DataFrame(labels)

    part = manifest.set_index("Id")["partition"]
    rows = pd.DataFrame({
        "rows_before": merged["Id"].map(part).value_counts(),
        "rows_after": clean_df["Id"].map(part).value_counts(),
    }).fillna(0).astype(int)
    rows.loc["total"] = rows.sum()
    rows = rows.reset_index(names="partition")

    def price_stats(frame: pd.DataFrame, name: str) -> dict:
        tr = frame[frame["Id"].map(part) == "train"]
        sp = tr["SalePrice"]
        return dict(dataset=name, n=len(tr), mean=round(sp.mean(), 1), median=sp.median(),
                    std=round(sp.std(), 1), skew=round(sp.skew(), 3),
                    corr_GrLivArea=round(tr["GrLivArea"].corr(sp), 3),
                    corr_log_GrLivArea=round(np.log(tr["GrLivArea"]).corr(np.log(sp)), 3))
    train_target = pd.DataFrame([price_stats(merged, "before"), price_stats(clean_df, "after")])
    return dict(missing_before_after=missing, label_changes=labels,
                rows_by_partition=rows, train_target_before_after=train_target)


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", type=Path, default=ROOT / "data/processed/merged_data.csv")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/processed/split_manifest.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/clean_data.csv")
    ap.add_argument("--audit", type=Path, default=ROOT / "docs/cleaning_audit_log.csv")
    ap.add_argument("--report-dir", type=Path, default=ROOT / "reports/cleaning")
    args = ap.parse_args()

    merged = load_merged(args.merged)
    manifest = pd.read_csv(args.manifest)
    clean_df, audit, summary = clean(merged, manifest)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(args.out, index=False)
    audit.to_csv(args.audit, index=False)
    for name, table in before_after_tables(merged, clean_df, manifest).items():
        table.to_csv(args.report_dir / f"{name}.csv", index=False)

    meta = dict(
        clean_version=CLEAN_VERSION,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        input_merged_csv=rel(args.merged), input_merged_sha256=sha256_file(args.merged),
        input_manifest_csv=rel(args.manifest), input_manifest_sha256=sha256_file(args.manifest),
        output_clean_csv=rel(args.out), output_clean_sha256=sha256_file(args.out),
        audit_log_csv=rel(args.audit),
        read_csv_options="pd.read_csv(path, keep_default_na=False, na_values=['']) or src.clean_data.load_clean_data()",
        absent_token=ABSENT,
        **summary,
    )
    meta_path = args.out.with_name("clean_metadata.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(f"clean_data.csv: {summary['rows_in']} -> {summary['rows_out']} rows, "
          f"{summary['cols_in']} -> {summary['cols_out']} columns")
    print(f"dropped rows: {summary['dropped_rows']}; dropped columns: {summary['dropped_columns']}")
    print(f"remaining missing (deferred to Module 4): {summary['remaining_missing']}")
    print(f"audit actions by rule: {summary['actions_by_rule']}")


if __name__ == "__main__":
    main()
