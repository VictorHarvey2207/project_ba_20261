"""Tests for Module 3 cleaning (src/clean_data.py). Run: python -m pytest tests/test_cleaning.py"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clean_data import (  # noqa: E402
    ABSENT, DEFERRED_NA_COLUMNS, LABEL_MAP, clean, load_clean_data, load_merged, standardize_rows,
)


class TestCleaning(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.merged = load_merged(ROOT / "data/processed/merged_data.csv")
        cls.manifest = pd.read_csv(ROOT / "data/processed/split_manifest.csv")
        cls.clean, cls.audit, cls.summary = clean(cls.merged, cls.manifest)
        cls.part = cls.manifest.set_index("Id")["partition"]

    def test_inputs_not_modified(self) -> None:
        again = load_merged(ROOT / "data/processed/merged_data.csv")
        pd.testing.assert_frame_equal(self.merged, again)

    def test_only_train_rows_dropped(self) -> None:
        dropped = set(self.merged["Id"]) - set(self.clean["Id"])
        self.assertEqual(dropped, {524, 1299})
        self.assertTrue(all(self.part[i] == "train" for i in dropped))
        for p in ("calibration", "test", "replay"):
            n_before = (self.manifest["partition"] == p).sum()
            n_after = (self.clean["Id"].map(self.part) == p).sum()
            self.assertEqual(n_before, n_after, p)

    def test_saleprice_unchanged(self) -> None:
        before = self.merged.set_index("Id")["SalePrice"]
        after = self.clean.set_index("Id")["SalePrice"]
        pd.testing.assert_series_equal(after, before.loc[after.index], check_names=False)

    def test_only_deferred_columns_have_missing(self) -> None:
        na = self.clean.isna().sum()
        self.assertEqual(set(na[na > 0].index), set(DEFERRED_NA_COLUMNS))
        self.assertLess(na["LotFrontage"], 300)
        for col in ("Electrical", "BsmtExposure", "BsmtFinType2"):
            self.assertEqual(na[col], 1, col)

    def test_plain_read_csv_round_trip(self) -> None:
        """Default pandas reader must not turn labels back into NaN."""
        plain = pd.read_csv(ROOT / "data/processed/clean_data.csv")
        na = plain.isna().sum()
        self.assertEqual(set(na[na > 0].index), set(DEFERRED_NA_COLUMNS))
        self.assertEqual(len(load_clean_data()), len(self.clean))

    def test_structural_absence_consistent(self) -> None:
        c = self.clean
        self.assertTrue(((c["BsmtQual"] == ABSENT) == (c["TotalBsmtSF"] == 0)).all())
        self.assertTrue(((c["GarageType"] == ABSENT) == (c["GarageArea"] == 0)).all())
        self.assertTrue(((c["FireplaceQu"] == ABSENT) == (c["Fireplaces"] == 0)).all())
        self.assertTrue(((c["PoolQC"] == ABSENT) == (c["PoolArea"] == 0)).all())
        self.assertTrue(((c["RenovationLevel"] == ABSENT) == (c["RenovationCount"] == 0)).all())
        self.assertTrue(((c["HasGarage"] == 0) == (c["GarageArea"] == 0)).all())

    def test_masonry_consistent(self) -> None:
        c = self.clean
        absent = c["MasVnrType"] == ABSENT
        self.assertTrue((c.loc[absent, "MasVnrArea"] == 0).all())
        self.assertTrue((c.loc[c["MasVnrType"].notna() & ~absent, "MasVnrArea"] > 0).all())
        self.assertEqual(sorted(c.loc[c["MasVnrType"].isna(), "Id"]), [625, 1301, 1335])

    def test_labels_harmonised(self) -> None:
        for col, mapping in LABEL_MAP.items():
            self.assertFalse(self.clean[col].isin(mapping.keys()).any(), col)
        self.assertTrue(set(self.clean["Exterior2nd"]) - {"Other"} <= set(self.clean["Exterior1st"]) | {"CBlock"})

    def test_types_and_columns(self) -> None:
        self.assertTrue(self.clean["MSSubClass"].str.match(r"^SC\d+$").all())
        self.assertNotIn("Utilities", self.clean.columns)
        self.assertTrue({"HasGarage", "RemodYearCensored"} <= set(self.clean.columns))
        self.assertFalse(self.clean["GarageYrBlt"].isna().any())
        self.assertFalse((self.clean["YearRemodAdd"] > self.clean["YrSold"]).any())
        self.assertEqual(self.clean["RemodYearCensored"].sum(),
                         ((self.clean["YearBuilt"] < 1950) & (self.clean["YearRemodAdd"] == 1950)).sum())

    def test_deterministic(self) -> None:
        again, _, _ = clean(self.merged, self.manifest)
        pd.testing.assert_frame_equal(self.clean, again)

    def test_row_rules_work_on_single_api_like_row(self) -> None:
        """standardize_rows must run on one raw row (API / replay batch) without dropping it."""
        row = self.merged[self.merged["Id"] == 1300].copy()
        out = standardize_rows(row)
        self.assertEqual(len(out), 1)
        self.assertTrue(out["MSSubClass"].iloc[0].startswith("SC"))

    def test_audit_log_covers_every_change(self) -> None:
        self.assertEqual(set(self.audit.loc[self.audit.action == "drop_row", "Id"]), {524, 1299})
        self.assertIn("C08", set(self.audit.rule_id))
        modified = self.audit[self.audit.action == "modify"]
        before = self.merged.set_index("Id")
        for _, r in modified.sample(min(200, len(modified)), random_state=0).iterrows():
            old = before.at[int(r.Id), r.column]
            self.assertEqual("" if pd.isna(old) else str(old), str(r.old_value))


if __name__ == "__main__":
    unittest.main()
