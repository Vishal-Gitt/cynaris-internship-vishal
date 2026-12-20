"""Tests for the training split, transformation, and plot."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from features import DAY, INPUTS, TARGET, build_preprocessor, prepare, run, split_rows


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(DAY / "passengers.csv")
        cls.split = split_rows({"data": cls.data})

    def test_split_is_disjoint_and_stratified(self):
        train, test = self.split["train"], self.split["test"]
        self.assertEqual(len(train) + len(test), len(self.data))
        self.assertTrue(train.index.intersection(test.index).empty)
        self.assertAlmostEqual(train[TARGET].mean(), test[TARGET].mean(), delta=0.01)

    def test_held_out_rows_cannot_change_rank_scores(self):
        before = prepare(self.split)
        unusual_test = self.split["test"].assign(fare=1_000_000, survived=0)
        after = prepare({**self.split, "test": unusual_test})
        pd.testing.assert_frame_equal(before["ranked"], after["ranked"])
        self.assertEqual(before["test_shape"], after["test_shape"])

    def test_new_port_and_class_keep_the_transform_usable(self):
        preprocessor = build_preprocessor().fit(self.split["train"][INPUTS])
        example = self.split["test"][INPUTS].iloc[[0]].copy()
        example.loc[:, "embarked"] = "unknown"
        example.loc[:, "pclass"] = 4
        with self.assertWarnsRegex(UserWarning, "Found unknown categories"):
            result = preprocessor.transform(example)[0]
        names = preprocessor.get_feature_names_out()
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(result[names == "pclass"].item(), -1)
        self.assertTrue((result[np.char.startswith(names.astype(str), "embarked_")] == 0).all())

    def test_workflow_delivers_five_features_and_three_scaled_distributions(self):
        with TemporaryDirectory() as folder:
            result = run(output=Path(folder))
            self.assertEqual(result["ranked"].shape, (5, 3))
            self.assertTrue(result["ranked"]["why it matters"].notna().all())
            self.assertEqual(result["train_shape"][1], 5)
            self.assertEqual(result["test_shape"][1], 5)
            self.assertEqual(result["labels"], {"died": 0, "survived": 1})
            scaled = result["scaling"]
            np.testing.assert_allclose(scaled["StandardScaler"].mean(axis=0), 0, atol=1e-12)
            np.testing.assert_allclose(scaled["MinMaxScaler"].min(axis=0), 0)
            np.testing.assert_allclose(scaled["MinMaxScaler"].max(axis=0), 1)
            np.testing.assert_allclose(np.median(scaled["RobustScaler"], axis=0), 0)
            self.assertEqual(result["chart"].read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
