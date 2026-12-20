"""Automated contract tests for synthetic data generation (v1.1.0), merge integrity, and split manifest."""

import json
from pathlib import Path
import sys
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from create_split import create_split_manifest  # noqa: E402
from generate_synthetic import (  # noqa: E402
    DEFAULT_PROFILE,
    NEIGHBORHOOD_PROFILES,
    PRE_DECISION_COLUMNS,
    generate_context,
    generate_market_context,
    generate_property_context,
    lookup_prior_month_rate,
    prior_year_month,
)


class TestDataAndSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_train = pd.read_csv(ROOT / "data/raw/train.csv")
        cls.raw_test = pd.read_csv(ROOT / "data/raw/test.csv")
        cls.prop_ctx = pd.read_csv(ROOT / "data/synthetic/property_context.csv", keep_default_na=False)
        cls.mkt_ctx = pd.read_csv(ROOT / "data/synthetic/market_context.csv")
        cls.merged = pd.read_csv(ROOT / "data/processed/merged_data.csv", keep_default_na=True)
        cls.merged["RenovationLevel"] = cls.merged["RenovationLevel"].fillna("None")
        cls.manifest = pd.read_csv(ROOT / "data/processed/split_manifest.csv")
        cls.gen_meta = json.loads((ROOT / "data/synthetic/generation_metadata.json").read_text(encoding="utf-8"))

    def test_raw_immutability_and_keys(self) -> None:
        self.assertEqual(len(self.raw_train), 1460)
        self.assertTrue(self.raw_train["Id"].is_unique)
        self.assertTrue((self.raw_train["SalePrice"] > 0).all())

    def test_anti_leakage_guard(self) -> None:
        with self.assertRaises(ValueError):
            generate_property_context(self.raw_train, self.mkt_ctx, seed=42)
        with self.assertRaises(ValueError):
            generate_context(self.raw_train, market_df=self.mkt_ctx, seed=42)

    def test_synthetic_determinism(self) -> None:
        pre = self.raw_train[PRE_DECISION_COLUMNS].copy()
        mkt_a = generate_market_context(2006, 1, 2010, 7, seed=42)
        mkt_b = generate_market_context(2006, 1, 2010, 7, seed=42)
        pd.testing.assert_frame_equal(mkt_a, mkt_b)

        prop_a = generate_property_context(pre, mkt_a, seed=42)
        prop_b = generate_property_context(pre, mkt_b, seed=42)
        pd.testing.assert_frame_equal(prop_a, prop_b)
        pd.testing.assert_frame_equal(prop_a, self.prop_ctx)

    def test_synthetic_domains_and_consistency(self) -> None:
        self.assertEqual(len(self.prop_ctx), len(self.raw_train))
        self.assertTrue(self.prop_ctx["Id"].is_unique)
        self.assertTrue(self.prop_ctx["DistanceToSchool"].between(0.1, 10.0).all())
        self.assertTrue(self.prop_ctx["DistanceToHospital"].between(0.2, 15.0).all())
        self.assertTrue(self.prop_ctx["DistanceToTransit"].between(0.1, 5.0).all())
        self.assertTrue(self.prop_ctx["RenovationCount"].between(0, 10).all())
        self.assertTrue(self.prop_ctx["RenovationLevel"].isin(["None", "Minor", "Major"]).all())
        self.assertTrue(((self.prop_ctx["RenovationCount"] == 0) == (self.prop_ctx["RenovationLevel"] == "None")).all())
        self.assertTrue(self.prop_ctx["DaysOnMarket"].between(1, 365).all())

        # Market context uniqueness and prior-month coverage
        self.assertFalse(self.mkt_ctx.duplicated(subset=["ReferenceYear", "ReferenceMonth"]).any())
        self.assertTrue(self.mkt_ctx["LocalInterestRate"].between(2.0, 10.0).all())
        self.assertIn((2005, 12), set(zip(self.mkt_ctx["ReferenceYear"], self.mkt_ctx["ReferenceMonth"])))

    def test_pre1950_remod1950_rule(self) -> None:
        mask = (self.merged["YearBuilt"] < 1950) & (self.merged["YearRemodAdd"] == 1950)
        self.assertEqual(int(mask.sum()), 166)
        self.assertTrue((self.merged.loc[mask, "RenovationCount"] == 0).all())
        self.assertTrue((self.merged.loc[mask, "RenovationLevel"] == "None").all())

    def test_chronology_anomaly_logged(self) -> None:
        self.assertIn(524, self.gen_meta["domain_audit"]["yr_sold_lt_remod_ids"])
        self.assertEqual(self.gen_meta["domain_audit"]["yr_sold_lt_remod_count"], 1)
        self.assertEqual(self.gen_meta["domain_audit"]["yr_sold_lt_built_count"], 0)
        self.assertEqual(self.gen_meta["domain_audit"]["remod_lt_built_count"], 0)
        row_524 = self.merged.loc[self.merged["Id"] == 524].iloc[0]
        self.assertGreaterEqual(int(row_524["RenovationCount"]), 1)
        self.assertIn(row_524["RenovationLevel"], {"Minor", "Major"})

    def test_all_three_chronology_anomalies_logged(self) -> None:
        # Kaggle test.csv contains real instances of all 3 chronology anomalies
        _, _, test_audit = generate_context(self.raw_test, market_df=self.mkt_ctx, seed=42)
        self.assertEqual(test_audit["yr_sold_lt_remod_count"], 2)
        self.assertEqual(test_audit["yr_sold_lt_built_count"], 1)
        self.assertEqual(test_audit["remod_lt_built_count"], 1)

    def test_row_level_subset_invariance(self) -> None:
        # Removing Id=1 must NOT alter synthetic values generated for remaining IDs (e.g., Id=2..20)
        subset = self.raw_train[PRE_DECISION_COLUMNS].iloc[1:20].copy()
        sub_prop, _, _ = generate_context(subset, market_df=self.mkt_ctx, seed=42)
        expected = self.prop_ctx[self.prop_ctx["Id"].isin(subset["Id"])].reset_index(drop=True)
        pd.testing.assert_frame_equal(sub_prop.reset_index(drop=True), expected)

    def test_distance_unbiased_around_base(self) -> None:
        # Compare realized overall mean against expected base mean across all 1,460 rows
        bases = [NEIGHBORHOOD_PROFILES.get(str(nb), DEFAULT_PROFILE) for nb in self.merged["Neighborhood"]]
        exp_school = sum(b[0] for b in bases) / len(bases)
        exp_hosp = sum(b[1] for b in bases) / len(bases)
        exp_transit = sum(b[2] for b in bases) / len(bases)

        self.assertAlmostEqual(float(self.merged["DistanceToSchool"].mean()), exp_school, delta=0.05)
        self.assertAlmostEqual(float(self.merged["DistanceToHospital"].mean()), exp_hosp, delta=0.10)
        self.assertAlmostEqual(float(self.merged["DistanceToTransit"].mean()), exp_transit, delta=0.05)

    def test_reusable_generate_context_and_fallback(self) -> None:
        # 1. Run reusable generate_context on Kaggle test.csv (Id 1461..2919)
        test_prop, _, test_audit = generate_context(self.raw_test, market_df=self.mkt_ctx, seed=42)
        self.assertEqual(len(test_prop), len(self.raw_test))
        self.assertEqual(set(test_prop["Id"]), set(self.raw_test["Id"]))
        self.assertEqual(test_audit["interest_rate_fallback_count"], 0)

        # 2. Out-of-domain future date (2026-06) triggers fallback cleanly without KeyError
        future_row = self.raw_test[PRE_DECISION_COLUMNS].iloc[[0]].copy()
        future_row["Id"] = 99999
        future_row["YrSold"] = 2026
        future_row["MoSold"] = 6
        future_prop, _, future_audit = generate_context(future_row, market_df=self.mkt_ctx, seed=42)
        self.assertEqual(len(future_prop), 1)
        self.assertEqual(future_audit["interest_rate_fallback_count"], 1)

        latest_rate = float(self.mkt_ctx.sort_values(["ReferenceYear", "ReferenceMonth"]).iloc[-1]["LocalInterestRate"])
        rate_default, used_default = lookup_prior_month_rate(2026, 6, self.mkt_ctx)
        self.assertTrue(used_default)
        self.assertEqual(rate_default, latest_rate)

        rate_custom, used_custom = lookup_prior_month_rate(2026, 6, self.mkt_ctx, fallback_rate=6.75)
        self.assertTrue(used_custom)
        self.assertEqual(rate_custom, 6.75)

    def test_merge_integrity_and_lagged_rate(self) -> None:
        self.assertEqual(len(self.merged), len(self.raw_train))
        self.assertEqual(self.merged.shape[1], self.raw_train.shape[1] + 7)
        self.assertTrue((self.merged["SalePrice"].values == self.raw_train["SalePrice"].values).all())

        rate_map = self.mkt_ctx.set_index(["ReferenceYear", "ReferenceMonth"])["LocalInterestRate"].to_dict()
        expected_rates = [
            rate_map[prior_year_month(int(y), int(m))]
            for y, m in zip(self.merged["YrSold"], self.merged["MoSold"])
        ]
        self.assertEqual(self.merged["LocalInterestRate"].tolist(), expected_rates)

    def test_split_manifest_disjoint_exhaustive_and_chronological(self) -> None:
        self.assertEqual(len(self.manifest), len(self.merged))
        self.assertTrue(self.manifest["Id"].is_unique)
        self.assertEqual(set(self.manifest["Id"]), set(self.merged["Id"]))
        self.assertEqual(set(self.manifest["partition"].unique()), {"train", "calibration", "test", "replay"})

        ym = self.manifest["YrSold"] * 100 + self.manifest["MoSold"]
        dev_max = ym[self.manifest["partition"] != "replay"].max()
        replay_min = ym[self.manifest["partition"] == "replay"].min()
        self.assertLess(dev_max, replay_min)

        # Determinism check
        m2, _ = create_split_manifest(self.merged, seed=42)
        pd.testing.assert_frame_equal(m2, self.manifest)


if __name__ == "__main__":
    unittest.main()
