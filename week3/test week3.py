"""Check the metrics and boundaries of the five executable exercises."""
import unittest

import numpy as np

from models import digits_split


class WeekTests(unittest.TestCase):
    def test_digits_holdout_has_disjoint_rows_and_all_classes(self):
        x_train, x_test, y_train, y_test = digits_split()
        self.assertTrue(set(x_train.index).isdisjoint(x_test.index))
        self.assertEqual(set(y_train), set(y_test))
        self.assertEqual(len(x_train) + len(x_test), 1797)

    def test_model_outputs(self):
        from w3d1.w3d1 import main as regression
        from w3d2.w3d2 import main as logistic
        from w3d3.w3d3 import main as trees
        from w3d4.w3d4 import main as distances
        from w3d5.w3d5 import main as searches

        table = regression()
        self.assertEqual(table.shape, (3, 4))
        np.testing.assert_allclose(table["RMSE"] ** 2, table["MSE"])
        binary, multi = logistic()
        self.assertGreater(binary["ROC AUC"], .5)
        self.assertEqual(set(multi.index), {"One-vs-rest", "Softmax"})
        for experiment in (trees, distances, searches):
            result = experiment()
            self.assertEqual(result["scores"].shape, (2, 3))
            self.assertTrue(result["scores"].to_numpy().min() > .5)
            self.assertTrue(result["scores"].to_numpy().max() <= 1)
        for search in result["models"].values():
            self.assertEqual(len(search.cv_results_["params"]), 12)
            self.assertEqual(search.n_splits_, 4)


if __name__ == "__main__":
    unittest.main()
