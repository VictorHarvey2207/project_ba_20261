"""Clean Ames records and record the effect of every cleaning rule."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


VERSION = "1.1.0"
ROOT = Path(__file__).resolve().parents[1]
ABSENT = "Absent"
RAW_CATEGORIES = ("MasVnrType", "Alley", "Fence", "MiscFeature")
KEY = "Id"
TARGET = "SalePrice"
PARTITIONS = ("train", "calibration", "test", "replay")
MISSING = {"", "na", "n/a", "nan", "null", "<na>"}
LABEL_MAP = {
    "MSZoning": {"C (all)": "C"},
    "BldgType": {"2fmcon": "2FmCon", "duplex": "Duplx", "twnhs": "TwnhsI",
                 "duplx": "Duplx", "twnhsi": "TwnhsI", "1fam": "1Fam", "twnhse": "TwnhsE"},
    "Exterior2nd": {"Wd Shng": "WdShing", "CmentBd": "CemntBd", "Brk Cmn": "BrkComm"},
}
GARAGE = ("GarageType", "GarageFinish", "GarageQual", "GarageCond")
BASEMENT = ("BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2")
BASEMENT_AREAS = ("BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF")
RENOVATION = ("YearRemodAdd", "RenovationCount", "RenovationLevel")
QUALITY_FIELDS = (
    "LotFrontage", "MasVnrType", "MasVnrArea", "Electrical", "GarageYrBlt",
    "BldgType", "YearRemodAdd", "RenovationLevel", "PoolQC", "FireplaceQu",
    "Alley", "Fence", "MiscFeature", *GARAGE, *BASEMENT,
)
REQUIRED = {
    KEY, TARGET, "YrSold", "MoSold", "YearBuilt", "LotArea", "GrLivArea",
    "GarageCars", "GarageArea", "TotalBsmtSF", "PoolArea", "PoolQC",
    "Fireplaces", "FireplaceQu", *BASEMENT_AREAS, *RENOVATION, *QUALITY_FIELDS,
}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def missing(values):
    tokens = values.astype("string").fillna("").str.strip().str.casefold()
    return tokens.isin(MISSING)


def numbers(values):
    result = pd.to_numeric(values, errors="coerce").astype(float)
    return result.where(np.isfinite(result))


def read_manifest(path):
    manifest = pd.read_csv(path, dtype="string", keep_default_na=False)
    expected = {KEY, "YrSold", "MoSold", "partition", "split_version"}
    if not expected <= set(manifest):
        raise ValueError("Missing split manifest columns.")
    if not manifest[KEY].str.fullmatch(r"[1-9][0-9]*").all() or not manifest[KEY].is_unique:
        raise ValueError("Split manifest requires unique, positive integer IDs.")
    if set(manifest["partition"]) != set(PARTITIONS):
        raise ValueError("Split manifest must contain all four partitions.")
    if missing(manifest["split_version"]).any() or manifest["split_version"].nunique() != 1:
        raise ValueError("Split manifest must specify one version.")
    return manifest


def read_merged(path, manifest):
    train_ids = set(manifest.loc[manifest["partition"].eq("train"), KEY])
    columns = pd.read_csv(path, nrows=0).columns
    if not REQUIRED <= set(columns):
        raise ValueError(f"Missing merged columns: {sorted(REQUIRED - set(columns))}")
    features = pd.read_csv(path, usecols=lambda c: c != TARGET, dtype="string", keep_default_na=False)
    with path.open(encoding="utf-8-sig", newline="") as file:
        labels = [row[TARGET] if row[KEY] in train_ids else pd.NA for row in csv.DictReader(file)]
    features[TARGET] = pd.array(labels, dtype="string")
    return features.loc[:, columns]


def attach_partitions(rows, manifest):
    if set(rows[KEY]) != set(manifest[KEY]):
        raise ValueError("Merged data and manifest must contain the same set of IDs.")
    reference = manifest.set_index(KEY)
    result = rows.copy()
    result["partition"] = result[KEY].map(reference["partition"])
    result["split_version"] = result[KEY].map(reference["split_version"])
    for field in ("YrSold", "MoSold"):
        observed = numbers(result[field])
        expected = numbers(result[KEY].map(reference[field]))
        if observed.isna().any() or not observed.eq(expected).all():
            raise ValueError(f"{field} does not match the split manifest.")
    year = numbers(result["YrSold"])
    month = numbers(result["MoSold"])
    if not (year.gt(0) & year.mod(1).eq(0) & month.between(1, 12) & month.mod(1).eq(0)).all():
        raise ValueError("Reference period requires a positive integer year and a month in 1–12.")
    result.loc[~result["partition"].eq("train"), TARGET] = pd.NA
    return result


class Audit:
    def __init__(self):
        self.records = []

    def add(self, rule, partition, field, action, reason, before="", after="", rows="", ids=""):
        self.records.append(dict(
            rule=rule, partition=partition, field=field, action=action, reason=reason,
            before=before, after=after, affected_rows=rows, ids=ids,
        ))

    def event(self, frame, mask, rule, field, action, reason, before="", after=""):
        if not {KEY, "partition"} <= set(frame):
            return
        for partition, group in frame.loc[mask].groupby("partition", sort=False):
            ids = "|".join(sorted(set(group[KEY]), key=int))
            self.add(rule, partition, field, action, reason, before, after, len(group), ids)

    def table(self):
        return pd.DataFrame(self.records)


def deduplicate(frame, audit):
    exact = frame.duplicated(keep="first")
    audit.event(frame, exact, "CL03", KEY, "drop_exact_duplicate", "Identical visible fields.")
    unique_rows = frame.loc[~exact].copy()
    conflict = unique_rows.duplicated(KEY, keep=False)
    if (conflict & unique_rows["partition"].ne("train")).any():
        raise ValueError("Conflicting rows share a held-out ID; resolve from the source before cleaning.")
    audit.event(unique_rows, conflict, "CL03", KEY, "quarantine", "Conflicting visible fields for one train ID.")
    remaining = unique_rows.loc[~conflict].copy()
    possible_repeat = remaining.drop(columns=[KEY, TARGET, "partition", "split_version"]).duplicated(keep=False)
    audit.event(remaining, possible_repeat, "CL03", KEY, "flag", "Matching inputs with distinct IDs.")
    return remaining


def column(frame, field):
    if field in frame:
        return frame[field]
    return pd.Series(pd.NA, index=frame.index, dtype="string")


def clean_categories(frame, audit):
    for field, mapping in LABEL_MAP.items():
        if field not in frame:
            continue
        original = frame[field]
        key = original.str.casefold() if field == "BldgType" else original
        mapped = key.map(mapping).astype("string")
        if field == "BldgType":
            revised = mapped.mask(mapped.isna() & original.notna(), "Unknown")
        else:
            revised = mapped.where(mapped.notna(), original)
        changed = original.ne(revised).fillna(False)
        for old, new in sorted(set(zip(original[changed], revised[changed]))):
            audit.event(frame, changed & original.eq(old).fillna(False), "CL04", field,
                        "normalize", "Canonical Ames code or explicit unknown.", old, new)
        frame[field] = revised

    if "MSSubClass" in frame:
        original = frame["MSSubClass"]
        code = original.str.extract(r"^(?:SC)?([0-9]+)(?:\.0+)?$", expand=False)
        frame["MSSubClass"] = ("SC" + code).mask(code.isna() & original.notna(), "Unknown")
        changed = original.ne(frame["MSSubClass"]).fillna(False)
        audit.event(frame, changed, "CL04", "MSSubClass", "retype",
                    "Nominal code with an SC prefix survives CSV type inference.")


def clean_structural_missing(frame, audit, raw_categories):
    garage_absent = numbers(column(frame, "GarageCars")).eq(0) & numbers(column(frame, "GarageArea")).eq(0)
    basement_absent = numbers(column(frame, "TotalBsmtSF")).eq(0)
    for field in BASEMENT_AREAS:
        basement_absent &= numbers(column(frame, field)).eq(0)
    groups = (
        (GARAGE, garage_absent), (BASEMENT, basement_absent),
        (("PoolQC",), numbers(column(frame, "PoolArea")).eq(0)),
        (("FireplaceQu",), numbers(column(frame, "Fireplaces")).eq(0)),
    )
    for fields, absent in groups:
        present = [field for field in fields if field in frame]
        recorded = frame[present].notna() & ~frame[present].isin(["None", ABSENT])
        conflict = absent & recorded.any(axis=1)
        audit.event(frame, conflict, "CL01", "|".join(present), "flag",
                    "Zero structural measurements conflict with recorded categories.")
        absent &= ~conflict
        for field in present:
            structural = absent & frame[field].isna()
            frame.loc[structural, field] = ABSENT
            audit.event(frame, structural, "CL01", field, "structural_absence",
                        "Related structural measurements confirm absence.", "Missing", ABSENT)
    year_absent = garage_absent & column(frame, "GarageYrBlt").isna()
    if "GarageYrBlt" in frame:
        audit.event(frame, year_absent, "CL01", "GarageYrBlt", "keep_structural_missing",
                    "No garage; there is no valid build year.")
    for field in (*GARAGE, *BASEMENT, "GarageYrBlt", "PoolQC", "FireplaceQu", "LotFrontage", "Electrical", "MasVnrArea"):
        if field not in frame:
            continue
        remaining = frame[field].isna()
        if field == "GarageYrBlt":
            remaining &= ~year_absent
        audit.event(frame, remaining, "CL01", field, "defer",
                    "Presence or value unresolved; any statistical imputation belongs inside a train fold.")

    if "RenovationLevel" in frame:
        level = frame["RenovationLevel"]
        count = numbers(column(frame, "RenovationCount"))
        absent = level.eq("None").fillna(False) & count.eq(0)
        contradiction = level.eq("None").fillna(False) & ~count.eq(0)
        frame.loc[absent, "RenovationLevel"] = ABSENT
        frame.loc[contradiction, "RenovationLevel"] = pd.NA
        audit.event(frame, absent, "CL01", "RenovationLevel", "structural_absence",
                    "The recorded renovation count is zero.", "None", ABSENT)
        audit.event(frame, contradiction, "CL01", "RenovationLevel", "flag",
                    "None conflicts with a positive or unverified renovation count.")

    for field in RAW_CATEGORIES:
        if field not in frame:
            continue
        blanks = frame[field].isna()
        literal = pd.Series(pd.NA, index=frame.index, dtype="string")
        if raw_categories is not None and KEY in frame:
            literal = frame[KEY].map(raw_categories[field]).astype("string").str.strip().str.casefold()
        if field == "MasVnrType":
            area = numbers(column(frame, "MasVnrArea"))
            source_absent = blanks & literal.eq("none").fillna(False)
            structural = source_absent & area.eq(0)
            conflict = source_absent & ~area.eq(0)
            type_without_area = ~blanks & ~frame[field].eq(ABSENT).fillna(False) & area.eq(0)
            audit.event(frame, conflict | type_without_area, "CL02", field, "flag",
                        "Original type and area conflict; preserve the area and leave unknown types missing.")
            unknown = blanks & ~source_absent
        else:
            structural = blanks & literal.eq("na").fillna(False)
            unknown = blanks & ~structural
        frame.loc[structural, field] = ABSENT
        audit.event(frame, structural, "CL02", field, "structural_absence",
                    "Original Kaggle category token confirms absence.", "Missing", ABSENT)
        audit.event(frame, unknown, "CL02", field, "defer",
                    "Source does not establish structural absence.")


def standardize_rows(rows, audit=None, raw_categories=None):
    """Apply static category and missing-value rules to the fields supplied."""
    audit = audit if audit is not None else Audit()
    frame = rows.copy()
    for field in frame.columns.difference([KEY, TARGET, "partition", "split_version"]):
        values = frame[field]
        if pd.api.types.is_string_dtype(values) or field in {*LABEL_MAP, "MSSubClass"}:
            text = values.astype("string")
            stripped = text.str.strip()
            trimmed = text.ne(stripped).fillna(False)
            audit.event(frame, trimmed, "CL04", field, "trim", "Trim surrounding whitespace.")
            frame[field] = stripped
        frame.loc[missing(frame[field]), field] = pd.NA
    clean_categories(frame, audit)
    clean_structural_missing(frame, audit, raw_categories)
    return frame


def load_clean_data(path=ROOT / "data/processed/clean_data.csv"):
    """Read the cleaned table, preserving categorical absence and text codes."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"MSSubClass": "string"})


def clean_domains(frame, audit):
    result = frame.copy()
    for field, allow_zero in (("LotArea", False), ("GrLivArea", False), ("TotalBsmtSF", True),
                              ("GarageArea", True), ("GarageCars", True), ("MasVnrArea", True)):
        value = numbers(result[field])
        outside = value.lt(0) if allow_zero else value.le(0)
        invalid = result[field].notna() & (value.isna() | outside)
        if field == "GarageCars":
            invalid |= value.notna() & value.mod(1).ne(0)
        result.loc[invalid, field] = pd.NA
        audit.event(result, invalid, "CL05", field, "mask", "Invalid physical value; keep the record.")

    sale = numbers(result["YrSold"])
    built = numbers(result["YearBuilt"])
    bad_build = built.isna() | built.le(0) | built.mod(1).ne(0) | built.gt(sale)
    result.loc[bad_build, "YearBuilt"] = pd.NA
    result.loc[bad_build, "DaysOnMarket"] = pd.NA
    audit.event(result, bad_build, "CL05", "YearBuilt|DaysOnMarket", "mask",
                "Invalid or missing build year; dependent synthetic days are unavailable.")
    remodeled = numbers(result["YearRemodAdd"])
    sentinel = ~bad_build & built.lt(1950) & remodeled.eq(1950) & remodeled.le(sale)
    audit.event(result, sentinel, "CL05", "YearRemodAdd", "keep_sentinel", "Documented pre-1950 registry convention.")
    bad_remodel = ~sentinel & (bad_build | remodeled.isna() | remodeled.lt(built) |
                                remodeled.gt(sale) | remodeled.mod(1).ne(0))
    result.loc[bad_remodel, list(RENOVATION)] = pd.NA
    audit.event(result, bad_remodel, "CL05", "|".join(RENOVATION), "mask",
                "Remodel year missing or invalid; remove dependent generated context.")

    price = numbers(result[TARGET])
    rejected = result["partition"].eq("train") & (price.isna() | price.le(0))
    audit.event(result, rejected, "CL05", TARGET, "quarantine", "Train label is missing, non-numeric or nonpositive.")
    result = result.loc[~rejected].copy()

    review = result["partition"].eq("train") & numbers(result["GrLivArea"]).gt(4000)
    audit.event(result, review, "CL06", "GrLivArea", "keep_for_review",
                "EDA screen above 4,000 sqft; valid measurements are preserved.")
    train_price = numbers(result.loc[result["partition"].eq("train"), TARGET])
    q1, q3 = train_price.quantile([.25, .75])
    spread = q3 - q1
    unusual = train_price.lt(q1 - 1.5 * spread) | train_price.gt(q3 + 1.5 * spread)
    audit.event(result, unusual.reindex(result.index, fill_value=False),
                "CL06", TARGET, "keep_for_review", "Train-only IQR diagnostic; no row is filtered by it.")
    return result


def compare(before, after, audit):
    for partition in PARTITIONS:
        left = before.loc[before["partition"].eq(partition)]
        right = after.loc[after["partition"].eq(partition)]
        audit.add("QA", partition, "rows", "compare", "Input and accepted rows.", len(left), len(right))
        audit.add("QA", partition, KEY, "compare", "Duplicate IDs beyond first occurrence.",
                  left[KEY].duplicated().sum(), right[KEY].duplicated().sum())
        for field in QUALITY_FIELDS:
            counts = [int(missing(frame[field]).sum()) for frame in (left, right)]
            audit.add("QA", partition, field, "missing_count", "Literal missing; excludes Absent.", *counts)
            rates = [round(100 * count / len(frame), 3) if len(frame) else ""
                     for count, frame in zip(counts, (left, right))]
            audit.add("QA", partition, field, "missing_pct", "Percent of rows at each stage.", *rates)
        if partition == "train":
            for field in ("GrLivArea", TARGET):
                distributions = [numbers(frame[field]).dropna() for frame in (left, right)]
                for metric, fn in (("median", lambda x: x.median()),
                                   ("iqr", lambda x: x.quantile(.75) - x.quantile(.25))):
                    values = [round(fn(x), 3) if len(x) else "" for x in distributions]
                    audit.add("QA", partition, field, metric, "Distribution on train.", *values)


def clean(rows, manifest, raw_categories=None):
    before = attach_partitions(rows, manifest)
    audit = Audit()
    frame = deduplicate(before, audit)
    result = clean_domains(standardize_rows(frame, audit, raw_categories), audit)
    compare(before, result, audit)

    if not result[KEY].is_unique or result.loc[result["partition"].ne("train"), TARGET].notna().any():
        raise RuntimeError("Output contains duplicate keys or unmasked held-out labels.")
    held_out = before.loc[before["partition"].ne("train"), KEY]
    if not set(held_out) <= set(result[KEY]):
        raise RuntimeError("Cleaning removed a held-out ID.")
    accepted = result.set_index(KEY)
    keep = before.loc[before[KEY].isin(accepted.index)].drop_duplicates(KEY).set_index(KEY)
    for field in ("partition", "split_version", TARGET):
        if not accepted[field].equals(keep[field]):
            raise RuntimeError(f"Unexpected change to accepted {field}.")
    removed = sum(r["affected_rows"] for r in audit.records if r["action"] == "drop_exact_duplicate")
    quarantine_ids = {
        key for row in audit.records if row["action"] == "quarantine" for key in row["ids"].split("|")
    }
    exclusions = before.loc[~before[KEY].isin(accepted.index), [KEY, "partition"]]
    if quarantine_ids != set(exclusions[KEY]):
        raise RuntimeError("Excluded IDs do not match the quarantine audit.")
    excluded_rows = int((~before.duplicated(keep="first") & before[KEY].isin(quarantine_ids)).sum())
    if len(before) != len(result) + removed + excluded_rows:
        raise RuntimeError("Accepted, duplicate and quarantined row counts do not reconcile.")
    unique_exclusions = exclusions.drop_duplicates()
    audit.event(unique_exclusions, unique_exclusions[KEY].notna(), "QA", KEY, "excluded",
                "Unique keys in the exclusion tally are traceable to quarantine decisions.")
    return result, audit


def comparison_tables(audit):
    qa = audit.loc[audit["rule"].eq("QA")]
    missing = qa.loc[qa.action.isin(["missing_count", "missing_pct"])]
    missing = missing.pivot(index=["partition", "field"], columns="action", values=["before", "after"])
    missing.columns = [f"{action}_{stage}" for stage, action in missing.columns]
    missing = missing.reset_index()
    labels = audit.loc[
        audit["action"].eq("normalize") & audit["field"].isin(LABEL_MAP),
        ["partition", "field", "before", "after", "affected_rows"],
    ].reset_index(drop=True)
    return {
        "missing_before_after": missing,
        "label_changes": labels,
        "rows_by_partition": qa.loc[qa.field.eq("rows"), ["partition", "before", "after"]],
        "train_target_before_after": qa.loc[
            qa.action.isin(["median", "iqr"]), ["field", "action", "before", "after"]
        ],
    }


def run(merged, manifest_path, output, audit_path, raw_train=None, generation_metadata=None,
        report_dir=None):
    inputs = [merged, manifest_path]
    if raw_train is not None:
        if generation_metadata is None:
            raise ValueError("Generation metadata is required to verify the raw file.")
        inputs.extend([raw_train, generation_metadata])

    hashes = {p: sha256(p) for p in inputs}
    raw_categories = None
    if raw_train is not None:
        metadata = json.loads(generation_metadata.read_text(encoding="utf-8"))
        if hashes[raw_train] != metadata["input_raw_train_sha256"]:
            raise ValueError("Raw train hash does not match generation metadata.")
        raw = pd.read_csv(raw_train, usecols=[KEY, *RAW_CATEGORIES], dtype="string", keep_default_na=False)
        raw_categories = raw.set_index(KEY)
        if not raw_categories.index.is_unique:
            raise ValueError("Raw train contains duplicate IDs.")

    manifest = read_manifest(manifest_path)
    result, audit = clean(read_merged(merged, manifest), manifest, raw_categories)
    for path, original in hashes.items():
        current = sha256(path)
        if current != original:
            raise RuntimeError(f"Input changed during execution: {path}")
        audit.add("QA", "all", path.name, "sha256", "Input bytes.", original, current)
    audit.add("QA", "all", "cleaning_version", "version", "Cleaning rules version.", after=VERSION)
    audit.add("QA", "all", "split_version", "version", "Manifest version.", after=manifest["split_version"].iloc[0])
    if raw_train is None:
        audit.add("CL02", "all", "|".join(RAW_CATEGORIES), "source_pending", "Raw Kaggle tokens were unavailable.")

    table = audit.table()
    csv_outputs = [(output, result), (audit_path, table)]
    if report_dir is not None:
        csv_outputs.extend((report_dir / f"{name}.csv", df) for name, df in comparison_tables(table).items())
    outfile = output.with_name("clean_metadata.json")
    destinations = [path.resolve() for path, _ in csv_outputs] + [outfile.resolve()]
    if len(set(destinations)) != len(destinations) or set(destinations) & {p.resolve() for p in inputs}:
        raise ValueError("Output paths must be distinct and cannot overwrite inputs.")

    payloads = {path: df.to_csv(index=False, lineterminator="\n").encode("utf-8") for path, df in csv_outputs}
    metadata = {
        "clean_version": VERSION,
        "split_version": manifest["split_version"].iloc[0],
        "input_hashes": {p.name: digest for p, digest in hashes.items()},
        "output_hashes": {p.name: hashlib.sha256(data).hexdigest() for p, data in payloads.items()},
        "raw_categories_verified": raw_train is not None,
        "rows_in": int(table.loc[table.field.eq("rows"), "before"].sum()),
        "rows_out": len(result),
        "columns_out": len(result.columns),
        "partition_counts": result["partition"].value_counts().to_dict(),
        "masked_heldout_labels": int(result["partition"].ne("train").sum()),
    }
    payloads[outfile] = (json.dumps(metadata, indent=2) + "\n").encode("utf-8")
    staged = {}
    try:
        for path, data in payloads.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as file:
                staged[path] = Path(file.name)
                file.write(data)
        for path, temporary in staged.items():
            temporary.replace(path)
    finally:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)
    return result, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merged", type=Path, default=ROOT / "data/processed/merged_data.csv")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/split_manifest.csv")
    parser.add_argument("--output", "--out", type=Path, default=ROOT / "data/processed/clean_data.csv")
    parser.add_argument("--audit", type=Path, default=ROOT / "docs/cleaning_audit_log.csv")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/cleaning")
    parser.add_argument("--raw-train", type=Path)
    parser.add_argument("--generation-metadata", type=Path, default=ROOT / "data/synthetic/generation_metadata.json")
    args = parser.parse_args()
    raw_train = args.raw_train
    default_raw = ROOT / "data/raw/train.csv"
    if raw_train is None and default_raw.is_file():
        raw_train = default_raw
    result, _ = run(args.merged, args.manifest, args.output, args.audit,
                    raw_train, args.generation_metadata, args.report_dir)
    print(result["partition"].value_counts().reindex(PARTITIONS, fill_value=0).to_string())


if __name__ == "__main__":
    main()
