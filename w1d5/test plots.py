import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
from PIL import Image

import plots


class PlotTests(unittest.TestCase):
    def test_source_has_three_aligned_series(self):
        result = plots.load_data({"source": plots.SOURCE})
        self.assertEqual(result["data"].shape[0], 96)
        yearly = result["yearly"]
        self.assertEqual(yearly.shape, (32, 3))
        self.assertEqual(list(yearly.columns), ["National", "Rural", "Urban"])
        self.assertEqual((yearly.index.min(), yearly.index.max()), (1993, 2024))
        self.assertFalse(yearly.isna().any().any())

    def test_duplicate_years_are_rejected(self):
        source = pd.read_csv(plots.SOURCE)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.csv"
            pd.concat([source, source.head(1)]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                plots.load_data({"source": path})

    def test_out_of_range_values_are_rejected(self):
        source = pd.read_csv(plots.SOURCE)
        source.loc[0, "access_percent"] = 101
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.csv"
            source.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "between 0 and 100"):
                plots.load_data({"source": path})

    def test_workflow_saves_three_charts_and_reports_results(self):
        with TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            report = io.StringIO()
            with contextlib.redirect_stdout(report):
                result = plots.build_workflow().invoke(
                    {"source": plots.SOURCE, "output_dir": output_dir}
                )
            self.assertEqual(tuple(path.name for path in result["plots"]), plots.PLOT_FILES)
            self.assertIn("32 complete years, 1993–2024", report.getvalue())
            self.assertIn("percentage points", report.getvalue())
            for path in result["plots"]:
                with Image.open(path) as image:
                    self.assertEqual(image.format, "PNG")
                    self.assertGreater(min(image.size), 550)
                    image.verify()


if __name__ == "__main__":
    unittest.main()
