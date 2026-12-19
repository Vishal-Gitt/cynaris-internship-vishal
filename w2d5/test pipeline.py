"""Tests for the Week 2 Day 5 end-to-end preprocessing pipeline."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
import pandas as pd

from pipeline import DATA, INPUTS, TARGET, run


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.output = Path(cls.folder.name)
        with redirect_stdout(StringIO()):
            cls.result = run(source=DATA, output=cls.output)

    def test_stratified_split_counts(self):
        train, test = self.result["train"], self.result["test"]
        self.assertEqual((len(train), len(test)), (981, 328))
        self.assertAlmostEqual(train[TARGET].mean(), test[TARGET].mean(), delta=0.01)

    def test_changing_holdout_leaves_fit_unchanged(self):
        # Corrupt holdout feature values on disk (keeping labels so stratify preserves the split).
        full = pd.read_csv(DATA)
        test_idx = self.result["test"].index
        full.loc[test_idx, "fare"] = 9999.0
        full.loc[test_idx, "age"] = 120.0
        alt_csv = self.output / "corrupted holdout.csv"
        full.to_csv(alt_csv, index=False)

        alt_out = self.output / "alt"
        with redirect_stdout(StringIO()):
            other_state = run(source=alt_csv, output=alt_out)

        original = self.result["search"]
        other = other_state["search"]
        self.assertEqual(original.best_index_, other.best_index_)
        self.assertEqual(self.result["selected_features"], other_state["selected_features"])
        untouched = self.result["test"][INPUTS]
        np.testing.assert_allclose(
            original.predict_proba(untouched)[:, 1],
            other.predict_proba(untouched)[:, 1],
        )

    def test_handles_missing_and_unseen_categories(self):
        best = self.result["search"].best_estimator_
        prep = best.named_steps["prep"]
        edge_rows = pd.DataFrame(
            [
                {
                    "pclass": 9,
                    "age": np.nan,
                    "sibsp": 0,
                    "parch": 0,
                    "fare": np.nan,
                    "sex": "other",
                    "embarked": "Z",
                },
                {
                    "pclass": np.nan,
                    "age": 30.0,
                    "sibsp": 1,
                    "parch": 0,
                    "fare": 15.0,
                    "sex": "female",
                    "embarked": np.nan,
                },
            ]
        )
        transformed = prep.transform(edge_rows[INPUTS])
        names = list(prep.get_feature_names_out())
        self.assertEqual(transformed.shape[0], 2)
        self.assertTrue(np.isfinite(transformed).all())
        pclass_col = names.index("pclass")
        self.assertEqual(transformed[0, pclass_col], -1.0)
        # Missing pclass imputes to training mode (3 -> encoded index 2.0).
        self.assertEqual(transformed[1, pclass_col], 2.0)
        preds = best.predict(edge_rows[INPUTS])
        self.assertEqual(len(preds), 2)
        self.assertTrue(set(np.unique(preds)).issubset({0, 1}))

    def test_smote_pipeline_does_not_alter_holdout(self):
        smote_model = self.result["comparison_models"]["SMOTE"]
        preds = smote_model.predict(self.result["test"][INPUTS])
        self.assertEqual(len(preds), len(self.result["test"]))
        self.assertTrue(set(np.unique(preds)).issubset({0, 1}))
        sampled = smote_model.named_steps["sample"].sampling_strategy_
        expected_added = self.result["train_counts"][0] - self.result["train_counts"][1]
        self.assertEqual(sampled[1], expected_added)

    def test_rejects_invalid_target_data(self):
        df = pd.read_csv(DATA)
        bad_file = self.output / "bad.csv"
        df.assign(survived=0).to_csv(bad_file, index=False)
        with self.assertRaisesRegex(ValueError, "both 0 and 1"):
            run(source=bad_file, output=self.output)

        missing_target = self.output / "missing target.csv"
        broken = df.copy()
        broken.loc[0, TARGET] = np.nan
        broken.to_csv(missing_target, index=False)
        with self.assertRaisesRegex(ValueError, "both 0 and 1"):
            run(source=missing_target, output=self.output)

    def test_saved_model_round_trips_identically(self):
        model_path = self.output / "model.joblib"
        self.assertTrue(model_path.exists())
        reloaded = joblib.load(model_path)
        x_test = self.result["test"][INPUTS]
        np.testing.assert_allclose(
            reloaded.predict_proba(x_test)[:, 1],
            self.result["search"].predict_proba(x_test)[:, 1],
        )

    def test_metrics_and_chart_are_valid(self):
        metrics = self.result["holdout_metrics"]
        for name in ("ROC AUC", "Average precision", "F1", "Recall", "Precision", "Balanced accuracy"):
            self.assertIn(name, metrics)
            self.assertGreaterEqual(metrics[name], 0.0)
            self.assertLessEqual(metrics[name], 1.0)
        self.assertGreater(metrics["ROC AUC"], self.result["baseline_auc"])
        chart = self.output / "results.png"
        self.assertEqual(chart.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
