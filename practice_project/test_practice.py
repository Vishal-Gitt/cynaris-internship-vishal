"""Run from the practice folder with python -B -m unittest -v."""
import json
import unittest
import warnings
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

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
        self.assertTrue(self.X.index.intersection(self.holdout.index).empty)
        self.assertEqual(set(self.X.index) | set(self.holdout.index), set(self.data.index))
        self.assertTrue(set(groups[self.X.index]).isdisjoint(groups[self.holdout.index]))
        self.assertLess(abs(self.y.mean() - self.truth.mean()), .01)
        splits = p.folds(self.X, self.y)
        self.assertEqual(len(splits), 5)
        seen = []
        for a, b in splits:
            self.assertTrue(set(a).isdisjoint(b))
            self.assertEqual(sorted([*a, *b]), list(range(len(self.X))))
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
        # Observe the actual GridSearchCV fits, including its final refit.
        stages = [p.Cleaner, p.StandardScaler, p.CategoryEncoder, p.SelectFeatures]
        observed = {stage: Counter() for stage in stages}

        def trace(stage):
            original = stage.fit

            def checked_fit(instance, X, y=None, **kwargs):
                observed[stage][tuple(X.index)] += 1
                self.assertTrue(X.index.intersection(self.holdout.index).empty)
                if stage is p.SelectFeatures:
                    pd.testing.assert_series_equal(y, self.y.loc[X.index])
                    self.assertNotIn("survived", X)
                return original(instance, X, y, **kwargs)

            return checked_fit

        with ExitStack() as stack:
            for stage in stages:
                stack.enter_context(patch.object(stage, "fit", trace(stage)))
            search = p.search_models(self.X, self.y)

        expected_fits = Counter({tuple(self.X.index): 1})
        for train, _ in p.folds(self.X, self.y):
            expected_fits[tuple(self.X.index[train])] += 9
        for stage, rows in observed.items():
            self.assertEqual(rows, expected_fits, stage.__name__)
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

    def test_unseen_categories_after_reload(self):
        model = joblib.load(p.MODEL)
        prep = model[:-1]
        expected = prep.transform(self.X)
        batch = pd.DataFrame([p.SAMPLES[0], dict(p.SAMPLES[0], embarked="new"),
                              dict(p.SAMPLES[0], sex="new"), dict(p.SAMPLES[1], embarked="new", sex="new")])
        state = joblib.hash(model)
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always")
            result = prep.transform(batch)
        self.assertEqual(len(notices), 2)
        for column in ("sex", "embarked"):
            self.assertTrue(any(f"Unseen {column}" in str(w.message) for w in notices))
            features = [name for name in result if name.startswith(column + "_")]
            self.assertTrue(features)
            for row in batch.index[batch[column] == "new"]:
                np.testing.assert_allclose(result.loc[row, features], expected[features].mean())
        self.assertTrue(result.columns.equals(expected.columns))
        self.assertTrue(np.isfinite(result).all().all())
        self.assertEqual(joblib.hash(model), state)
        with self.assertWarnsRegex(UserWarning, "Unseen"):
            predictions = p.predict(batch)
        self.assertEqual(len(predictions), len(batch))
        self.assertEqual(predictions[0], p.predict([p.SAMPLES[0]])[0])

    def test_fold_only_category_uses_training_proportions(self):
        train, validation = p.folds(self.X, self.y)[0]
        x = self.X.copy()
        x.loc[x.index[validation], "embarked"] = "validation_only"
        prep = p.preprocessing().fit(x.iloc[train], self.y.iloc[train])
        fitted = prep.transform(x.iloc[train])
        with self.assertWarnsRegex(UserWarning, "Unseen embarked"):
            transformed = prep.transform(x.iloc[validation])
        self.assertTrue(fitted.columns.equals(transformed.columns))
        self.assertNotIn("embarked_validation_only", fitted)
        for col in ("embarked_Q", "embarked_S"):
            np.testing.assert_allclose(transformed[col], fitted[col].mean())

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
