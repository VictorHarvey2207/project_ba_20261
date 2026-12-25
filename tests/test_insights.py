import unittest

import pandas as pd

from src import insights


class TestInsights(unittest.TestCase):
    def test_price_table_counts_and_median(self):
        table = insights.price_table(pd.Series([100, 200, 300, 500]), pd.Series(["a", "a", "a", "b"]), "group")
        self.assertEqual(table["homes"].tolist(), [3, 1])
        self.assertEqual(table["median_price"].tolist(), [200, 500])

    def test_ordered_groups_keep_their_order(self):
        bands = pd.cut(pd.Series([30, 3, 10]), insights.AGE_BINS, labels=insights.AGE_LABELS)
        table = insights.price_table(pd.Series([1, 2, 3]), bands, "age")
        self.assertEqual(table["age"].tolist(), ["0-5", "6-20", "21-40"])

    def test_published_tables_cover_training_homes_only(self):
        for name in ("neighborhood", "building_type", "house_age"):
            table = pd.read_csv(insights.ROOT / f"reports/insights/price_by_{name}.csv")
            self.assertEqual(table["homes"].sum(), 874)


if __name__ == "__main__":
    unittest.main()
