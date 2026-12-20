"""Check chronological splitting, feature selection, and scaling."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from scaling import DAY, FEATURES, NUMERIC, compare_scalers, run, split_days


class ScalingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split = split_days({"source": DAY / "rides.csv"})
        cls.results = compare_scalers(cls.split)

    def test_latest_dates_stay_in_test_set(self):
        train, test = self.split["train"], self.split["test"]
        self.assertEqual((len(train), len(test)), (548, 183))
        self.assertLess(train["date"].max(), test["date"].min())
        self.assertNotIn("rentals", FEATURES)

    def test_test_rows_cannot_change_rankings(self):
        altered = self.split["test"].assign(rentals=0, wind=100, season="unseen", weather=9)
        after = compare_scalers({**self.split, "test": altered})
        for name, before in self.results["scores"].items():
            pd.testing.assert_series_equal(before, after["scores"][name])
            self.assertEqual(after["selected"][name], (5, 5))

    def test_scalers_change_units_and_keep_f_scores(self):
        scaled = self.results["scaled"]
        np.testing.assert_allclose(scaled["StandardScaler"].mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(scaled["MinMaxScaler"].min(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(scaled["MinMaxScaler"].max(axis=0), 1)
        np.testing.assert_allclose(np.median(scaled["RobustScaler"], axis=0), 0)
        scores = self.results["scores"]
        for name in ("MinMaxScaler", "RobustScaler"):
            self.assertEqual(list(scores["StandardScaler"].index), list(scores[name].index))
            np.testing.assert_allclose(scores["StandardScaler"], scores[name])
        self.assertEqual(scaled["Before scaling"].shape, (548, len(NUMERIC)))

    def test_outlier_and_chart(self):
        stress = self.results["stress"].set_index("scaler")["change (%)"].abs()
        self.assertLess(stress["RobustScaler"], stress["StandardScaler"])
        self.assertLess(stress["StandardScaler"], stress["MinMaxScaler"])
        with TemporaryDirectory() as folder:
            result = run(output=Path(folder))
            self.assertEqual(result["chart"].read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
