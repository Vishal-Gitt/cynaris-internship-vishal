"""Run from the practice folder with python -B -m unittest -v."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

import practice as p


class PracticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = p.load()
        cls.train, cls.test, cls.y, cls.truth = p.split(cls.data)
        cls.X = cls.train[p.RAW]
        cls.holdout = cls.test[p.RAW]

    def test_split_and_folds(self):
        groups = p.profiles(self.data)
        self.assertEqual(len(self.data), 1309)
        self.assertEqual(groups.nunique(), 1080)
        self.assertEqual((len(self.X), len(self.holdout)), (1047, 262))
        self.assertTrue(set(groups[self.X.index]).isdisjoint(groups[self.holdout.index]))
        self.assertLess(abs(self.y.mean() - self.truth.mean()), .01)
        splits = p.folds(self.X, self.y)
        self.assertEqual(len(splits), 5)
        seen = []
        for a, b in splits:
            self.assertTrue(set(groups[self.X.iloc[a].index]).isdisjoint(groups[self.X.iloc[b].index]))
            seen.extend(b)
        self.assertEqual(sorted(seen), list(range(len(self.X))))

    def test_missing_threshold_and_imputation(self):
        toy = pd.DataFrame(dict(a=[1, 2, 100, None, None],
                                b=["S", "C", "S", None, None],
                                c=[1, 2, None, None, None]))
        result = p.Cleaner().fit_transform(toy)
        self.assertEqual(result.columns.tolist(), ["a", "b"])
        self.assertEqual(result.iloc[-1].tolist(), [2, "S"])

    def test_export(self):
        clean = pd.read_csv(p.ROOT / "cleaned_df.csv")
        self.assertEqual(set(clean), set(p.RAW + ["survived"]))
        self.assertFalse(clean.isna().any().any())
        expected = self.data[p.RAW + ["survived"]].fillna({
            "age": self.train.age.median(), "fare": self.train.fare.median(),
            "embarked": self.train.embarked.mode().iloc[0]})
        pd.testing.assert_frame_equal(clean, expected, check_like=True)

    def test_test_data_cannot_refit_preprocessing(self):
        prep = p.preprocessing().fit(self.X, self.y)
        original = prep.transform(self.X)
        changed = self.holdout.copy()
        changed["fare"] = 1e8
        changed["age"] = np.nan
        state = joblib.hash(prep)
        transformed = prep.transform(changed)
        self.assertEqual(state, joblib.hash(prep))
        pd.testing.assert_frame_equal(original, prep.transform(self.X))
        self.assertGreater(transformed.fare.min(), 100)
        self.assertTrue(np.isfinite(transformed).all().all())
        self.assertAlmostEqual(original.age.mean(), 0)
        self.assertNotIn("survived", original)
        self.assertNotIn("family_size", original)
        self.assertLessEqual(np.triu(original.corr().abs(), 1).max(), 0.80)

    def test_grid_and_saved_predictions(self):
        search = p.search_models(self.X, self.y)
        table = p.comparison(search)
        self.assertEqual(table.shape[0], 9)
        self.assertEqual(search.n_splits_, 5)
        self.assertEqual(search.best_index_, table["mean"].idxmax())
        self.assertIsInstance(search.best_estimator_["model"], RandomForestClassifier)
        self.assertEqual(search.best_params_["model__max_depth"], 8)
        lr_rows = table[table.model == "LogisticRegression"]
        best_lr = search.cv_results_["params"][lr_rows["mean"].idxmax()]
        lr = clone(search.estimator).set_params(**best_lr).fit(self.X, self.y)
        self.assertGreaterEqual(lr.score(self.holdout, self.truth), .70)
        expected = search.predict(self.holdout)
        np.testing.assert_array_equal(p.predict(self.holdout), expected)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "roundtrip.pkl"
            joblib.dump(search.best_estimator_, path)
            np.testing.assert_array_equal(p.predict(p.SAMPLES, path), [1, 0])
            np.testing.assert_array_equal(p.predict(p.SAMPLES), p.predict(p.SAMPLES, path))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            p.predict([{"age": 25}])
        with self.assertRaises(ValueError):
            p.predict([dict(p.SAMPLES[0], embarked="unknown")])

    def test_notebook_outputs(self):
        for week, expected in enumerate([3, 1, 2], start=1):
            book = json.loads((p.ROOT / f"week{week}.ipynb").read_text(encoding="utf-8"))
            cells = [c for c in book["cells"] if c["cell_type"] == "code"]
            self.assertTrue(cells and all(c["execution_count"] for c in cells))
            outputs = [o for c in cells for o in c["outputs"]]
            self.assertFalse(any(o["output_type"] == "error" for o in outputs))
            self.assertGreaterEqual(sum("image/png" in o.get("data", {}) for o in outputs), expected)


if __name__ == "__main__":
    unittest.main()
