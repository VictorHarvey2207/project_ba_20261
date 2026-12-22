import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clean_data import PARTITIONS, RAW_CATEGORIES, REQUIRED, clean, standardize_rows


def sample():
    manifest = pd.DataFrame({
        "Id": ["1", "2", "3", "4"], "YrSold": "2008", "MoSold": "3",
        "partition": PARTITIONS, "split_version": "1.0.0",
    }, dtype="string")
    values = {
        "SalePrice": "175000", "YearBuilt": "1980", "YearRemodAdd": "1980",
        "LotArea": "9500", "GrLivArea": "1200", "GarageArea": "0", "GarageCars": "0",
        "TotalBsmtSF": "0", "BsmtFinSF1": "0", "BsmtFinSF2": "0", "BsmtUnfSF": "0",
        "BldgType": "1Fam", "RenovationCount": "0", "RenovationLevel": "None", "MasVnrArea": "0",
    }
    rows = pd.DataFrame("", columns=sorted(REQUIRED), index=range(4), dtype="string")
    rows[["Id", "YrSold", "MoSold"]] = manifest[["Id", "YrSold", "MoSold"]]
    for field, value in values.items():
        rows[field] = pd.array([value] * len(rows), dtype="string")
    return rows, manifest


class TestCleaning(unittest.TestCase):
    def test_missing_veneer_is_distinct_from_absence_and_conflict(self):
        rows, manifest = sample()
        rows.loc[1, "MasVnrArea"] = ""
        rows.loc[2, "MasVnrArea"] = "312"
        rows.loc[2, ["TotalBsmtSF", "BsmtUnfSF"]] = "600"
        raw = pd.DataFrame("", index=["1", "2", "3", "4"], columns=RAW_CATEGORIES, dtype="string")
        raw["MasVnrType"] = pd.array(["None", "NA", "None", ""], dtype="string")
        raw.loc["1", "Alley"] = "NA"
        result, audit = clean(rows, manifest, raw)
        result = result.set_index("Id")
        self.assertEqual(result.at["1", "MasVnrType"], "Absent")
        self.assertEqual(result.at["1", "Alley"], "Absent")
        self.assertTrue(pd.isna(result.at["2", "MasVnrType"]))
        self.assertTrue(pd.isna(result.at["2", "MasVnrArea"]))
        self.assertTrue(pd.isna(result.at["3", "MasVnrType"]))
        self.assertEqual(result.at["3", "MasVnrArea"], "312")
        self.assertEqual(result.at["1", "BsmtExposure"], "Absent")
        self.assertTrue(pd.isna(result.at["3", "BsmtExposure"]))
        self.assertEqual(result.at["1", "RenovationLevel"], "Absent")
        flagged = audit.table().query("rule == 'CL02' and action == 'flag'")
        self.assertEqual(flagged["ids"].tolist(), ["3"])

    def test_normalization_with_schema_without_optional_indicators(self):
        payload = pd.DataFrame({
            "BldgType": [" Duplex ", "town home"], "GarageCars": [1, 0],
            "TotalBsmtSF": [850, 0], "MSSubClass": [20, 30],
            "ReferenceYear": [2008, 2008], "ReferenceMonth": [3, 3],
        })
        normalized = standardize_rows(payload)
        self.assertEqual(normalized.BldgType.tolist(), ["Duplx", "Unknown"])
        self.assertEqual(normalized.MSSubClass.tolist(), ["SC20", "SC30"])
        pd.testing.assert_frame_equal(normalized, standardize_rows(normalized))

    def test_holdout_labels_do_not_affect_results_or_audit(self):
        rows, manifest = sample()
        a, logs_a = clean(rows, manifest)
        rows.loc[1:, "SalePrice"] = ["-5", "900000", ""]
        b, logs_b = clean(rows, manifest)
        pd.testing.assert_frame_equal(a, b)
        pd.testing.assert_frame_equal(logs_a.table(), logs_b.table())
        self.assertTrue(b.loc[b.partition.ne("train"), "SalePrice"].isna().all())

    def test_deduplicate_only_identical_rows_for_same_key(self):
        rows, manifest = sample()
        rows = pd.concat([rows, rows.iloc[[0]]], ignore_index=True)
        result, audit = clean(rows, manifest)
        self.assertEqual(result.Id.tolist(), ["1", "2", "3", "4"])
        self.assertEqual(audit.table().query("action == 'drop_exact_duplicate'").ids.tolist(), ["1"])
        self.assertIn("flag", set(audit.table().query("rule == 'CL03'").action))
        bad = rows.loc[rows.Id.eq("3")].assign(LotArea="7000")
        with self.assertRaisesRegex(ValueError, "held-out ID"):
            clean(pd.concat([rows, bad], ignore_index=True), manifest)

    def test_invalid_values_and_valid_outliers_are_treated_differently(self):
        rows, manifest = sample()
        rows.loc[0, ["GrLivArea", "SalePrice"]] = ["5000", "170000"]
        rows.loc[1, "GrLivArea"] = "-10"
        rows.loc[2, "LotArea"] = "bad"
        rows.loc[0, ["YearRemodAdd", "RenovationCount", "RenovationLevel"]] = ["2009", "2", "Major"]
        result, audit = clean(rows, manifest)
        output = result.set_index("Id")
        self.assertEqual(output.at["1", "GrLivArea"], "5000")
        mask = ["YearRemodAdd", "RenovationCount", "RenovationLevel"]
        self.assertTrue(output.loc["1", mask].isna().all())
        self.assertTrue(pd.isna(output.at["2", "GrLivArea"]))
        self.assertTrue(pd.isna(output.at["3", "LotArea"]))
        self.assertIn("keep_for_review", set(audit.table().action))
        rows.loc[0, "SalePrice"] = "-1"
        result, audit = clean(rows, manifest)
        self.assertEqual(result.Id.tolist(), ["2", "3", "4"])
        self.assertEqual(audit.table().query("action == 'excluded'").ids.tolist(), ["1"])

    def test_split_date_mismatch(self):
        rows, manifest = sample()
        rows.loc[0, "MoSold"] = "4"
        with self.assertRaisesRegex(ValueError, "MoSold"):
            clean(rows, manifest)


if __name__ == "__main__":
    unittest.main()
