from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from validation import DATA, FEATURES, run, tune_model


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.output = Path(cls.folder.name)
        with redirect_stdout(StringIO()):
            cls.result = run(output=cls.output)

    def test_folds_and_holdout_follow_time(self):
        train, test = self.result["train"], self.result["test"]
        self.assertEqual((len(train), len(test)), (548, 183))
        self.assertLess(train["date"].max(), test["date"].min())
        self.assertEqual(len(list(self.result["search"].cv.split(train))), 5)
        for prior, later in self.result["search"].cv.split(train):
            self.assertLess(train.iloc[prior]["date"].max(), train.iloc[later]["date"].min())

    def test_changing_holdout_does_not_change_selection_or_fit(self):
        test = self.result["test"]
        other = tune_model({**self.result, "test": test.assign(rentals=0, temperature=99)})["search"]
        original = self.result["search"]
        self.assertEqual(original.best_index_, other.best_index_)
        np.testing.assert_allclose(original.predict(test[FEATURES]), other.predict(test[FEATURES]))

    def test_prediction_and_chart_cover_the_holdout(self):
        test = self.result["test"]
        predictions = self.result["search"].predict(test[FEATURES])
        self.assertEqual(len(predictions), len(test))
        self.assertTrue(np.isfinite(predictions).all())
        self.assertEqual((self.output / "validation.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_duplicate_dates_are_rejected(self):
        days = pd.read_csv(DATA)
        invalid = self.output / "duplicate.csv"
        pd.concat([days, days.iloc[:1]]).to_csv(invalid, index=False)
        with self.assertRaisesRegex(ValueError, "one complete record"):
            run(source=invalid, output=self.output)


if __name__ == "__main__":
    unittest.main()
