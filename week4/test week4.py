"""Regression checks for Week 4. Run from the week4 folder."""

import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, confusion_matrix, roc_curve

from evaluation import evaluate, p
from w4d2.w4d2 import sample_grid
from w4d3.w4d3 import check_reload


class WeekFourTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = evaluate()

    def test_selection_uses_grouped_training_folds(self):
        state = self.result
        groups = p.profiles(p.load())
        train = state["train"]
        test = state["test"]
        self.assertEqual((len(train), len(test)), (1047, 262))
        self.assertTrue(
            set(groups.loc[train.index]).isdisjoint(groups.loc[test.index])
        )
        for fitting, validation in state["search"].cv:
            self.assertTrue(
                set(groups.loc[train.index[fitting]]).isdisjoint(
                    groups.loc[train.index[validation]]
                )
            )
        self.assertEqual(state["fold_auc"].shape, (5, 3))
        self.assertEqual(state["choice"], state["fold_auc"].mean().idxmax())

    def test_auc_and_report_values(self):
        state = self.result
        # The recommendation compares false alarms and detected survivors.
        counts = {"Decision tree": (22, 71), "Random forest": (16, 62)}
        for name, scores in state["scores"].items():
            fpr, tpr, _ = roc_curve(state["truth"], scores)
            tn, fp, fn, tp = confusion_matrix(
                state["truth"], state["labels"][name]
            ).ravel()
            if name in counts:
                self.assertEqual((fp, tp), counts[name])
            expected = [
                (tn + tp) / len(scores), tp / (tp + fp), tp / (tp + fn),
                2 * tp / (2 * tp + fp + fn), auc(fpr, tpr),
            ]
            np.testing.assert_allclose(state["metrics"].loc[name], expected)
            row = "| " + name + " | " + " | ".join(
                f"{value:.4f}" for value in expected
            ) + " |"
            report = Path(__file__).parent / "w4d2" / "Evaluation report.md"
            self.assertIn(row, report.read_text(encoding="utf-8"))

    def test_random_search_is_a_subset_of_the_grid(self):
        full = self.result["search"]
        sampled = sample_grid(self.result)
        self.assertEqual(len(full.cv_results_["params"]), 9)
        self.assertEqual(len(sampled.cv_results_["params"]), 5)

        def candidates(search):
            # The searches can return the same keys in a different order.
            return {
                tuple(sorted((k, repr(v)) for k, v in row.items()))
                for row in search.cv_results_["params"]
            }

        full_grid = candidates(full)
        sample = candidates(sampled)
        self.assertEqual(len(sample), 5)
        self.assertTrue(sample < full_grid)
        self.assertLessEqual(sampled.best_score_, full.best_score_ + 1e-12)

    def test_both_serializers(self):
        state = self.result
        check_reload(state["models"][state["choice"]], state["test"])


if __name__ == "__main__":
    unittest.main()
