import contextlib
import importlib.util
import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd


source_script = Path(__file__).with_name("clean data.py")
spec = importlib.util.spec_from_file_location("day3_clean_data", source_script)
exercise = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = exercise
spec.loader.exec_module(exercise)


def sample(*rows):
    return pd.DataFrame(rows, columns=exercise.COLUMNS, dtype="string")


class CleaningTests(unittest.TestCase):
    def test_invalid_rows_are_removed_and_codes_are_normalized(self):
        raw = sample(
            (" ind ", " eg. test ", "2024", "98.5"),
            ("IND", "EG. TEST", "2024.5", "95"),
            ("IND", "EG. TEST", "2023", ""),
            ("IND", "EG. TEST", "2022", "unknown"),
            ("IND", "EG. TEST", "2021", "101"),
            ("IND", None, "2020", "90"),
            (None, "EG. TEST", "2019", "90"),
            ("IND", "EG. TEST", None, "97"),
        )
        cleaned, invalid, duplicates = exercise.clean_rows(raw)

        self.assertEqual((invalid, duplicates), (7, 0))
        self.assertEqual(
            cleaned.iloc[0].tolist(), ["IND", "EG. TEST", 2024, 98.5]
        )
        self.assertEqual(str(cleaned["year"].dtype), "int64")
        self.assertEqual(str(cleaned["access_percent"].dtype), "float64")

    def test_exact_duplicates_are_removed(self):
        cleaned, invalid, duplicates = exercise.clean_rows(
            sample(("IND", "TEST", "2024", "98"), ("ind", "test", "2024", "98.0"))
        )
        self.assertEqual((len(cleaned), invalid, duplicates), (1, 0, 1))

    def test_conflicting_values_raise_an_error(self):
        raw = sample(("IND", "TEST", "2024", "98"), ("IND", "TEST", "2024", "99"))
        with self.assertRaisesRegex(ValueError, "Conflicting percentages"):
            exercise.clean_rows(raw)

    def test_all_invalid_rows_raise_an_error(self):
        raw = sample(("IND", "TEST", "2024", ""))
        with self.assertRaisesRegex(ValueError, "No valid electricity access rows"):
            exercise.clean_rows(raw)

    def test_missing_column_is_reported(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "sample.csv"
            source.write_text("country_code,year\nIND,2024\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing columns: access_percent"):
                exercise.load_and_inspect({"source": source})

    def test_workflow_exports_the_cleaned_rows(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "sample.csv"
            output = Path(tmp) / "clean data.csv"
            sample(("IND", "TEST", "2023", ""), ("IND", "TEST", "2024", "98")).to_csv(
                source, index=False
            )
            with contextlib.redirect_stdout(io.StringIO()):
                result = exercise.build_workflow().invoke({"source": source, "output": output})

            self.assertEqual(len(result["cleaned"]), 1)
            self.assertEqual(
                pd.read_csv(output).iloc[0].tolist(), ["IND", "TEST", 2024, 98.0]
            )


if __name__ == "__main__":
    unittest.main()
