"""Check the split, training-only SMOTE, and recorded holdout outputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from smote import DATA, FEATURES, evaluate_models, fit_models, run, split_days


class SmoteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split = split_days({"source": DATA})
        cls.trained = fit_models(cls.split)

    def test_later_dates_remain_an_imbalanced_holdout(self):
        self.assertEqual((len(self.split["train"]), len(self.split["test"])), (548, 183))
        self.assertLess(self.split["train"]["date"].max(), self.split["test"]["date"].min())
        self.assertNotIn("rentals", FEATURES)
        result = evaluate_models({**self.split, **self.trained})
        self.assertEqual(result["test_counts"], {0: 174, 1: 9})
        for outcome in result["evaluations"].values():
            self.assertEqual(outcome.confusion.sum(), 183)

    def test_smote_balances_only_training(self):
        self.assertEqual(self.trained["train_counts"], {0: 459, 1: 89})
        self.assertEqual(self.trained["balanced_counts"], {0: 459, 1: 459})
        for model in self.trained["models"].values():
            fitted_rows = model.named_steps["scale"].n_samples_seen_
            self.assertEqual(fitted_rows, len(self.split["train"]))
            predictions = model.predict(self.split["test"][FEATURES])
            self.assertEqual(len(predictions), len(self.split["test"]))

    def test_changed_holdout_does_not_influence_the_fit(self):
        altered = self.split["test"].assign(rentals=1, temperature=100)
        trained = fit_models({**self.split, "test": altered})
        reference = self.split["test"][FEATURES]
        for name, model in trained["models"].items():
            np.testing.assert_allclose(
                model.predict_proba(reference),
                self.trained["models"][name].predict_proba(reference),
            )

    def test_workflow_creates_chart_with_both_models(self):
        with TemporaryDirectory() as folder:
            result = run(output=Path(folder))
            self.assertEqual(set(result["evaluations"]), {"Baseline", "SMOTE"})
            self.assertEqual(result["chart"].read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
