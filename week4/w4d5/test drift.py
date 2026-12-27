"""Checks for the Day 5 drift-detection script.

Run from week4/w4d5:
    ..\..\.venv\Scripts\python.exe test drift.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WEEK4 = HERE.parent
PROJECT = WEEK4.parent / "practice_project"
sys.path.insert(0, str(WEEK4))
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(HERE))

from evaluation import evaluate, p
from w4d5 import simulate_new_data, score_frame, drift_report


class DriftTests:
    def setUp(self):
        self.result = evaluate()
        self.model = self.result["models"][self.result["choice"]]

    def test_simulated_data_has_expected_fields(self):
        frame = simulate_new_data(n_rows=50)
        for col in p.RAW:
            assert col in frame.columns, f"Missing column: {col}"
        assert len(frame) == 50

    def test_score_frame_returns_probabilities(self):
        test = self.result["test"]
        probs = score_frame(self.model, test)
        assert len(probs) == len(test)
        assert np.all((probs >= 0.0) & (probs <= 1.0))

    def test_drift_report_structure(self):
        baseline = score_frame(self.model, self.result["test"])
        new = score_frame(self.model, self.result["test"].sample(50, random_state=3))
        report = drift_report(baseline, new)
        assert "ks_statistic" in report
        assert "p_value" in report
        assert "drift_detected" in report
        assert isinstance(report["drift_detected"], bool)
        assert 0.0 <= report["p_value"] <= 1.0

    def test_same_data_no_drift(self):
        baseline = score_frame(self.model, self.result["test"])
        report = drift_report(baseline, baseline.copy())
        # Identical samples should NOT report drift (p-value will be 1.0).
        assert report["drift_detected"] is False
        assert report["p_value"] == 1.0


if __name__ == "__main__":
    t = DriftTests()
    t.setUp()
    failed = 0
    for name in sorted(dir(t)):
        if name.startswith("test_"):
            try:
                getattr(t, name)()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"FAIL {name}: {exc}")
    if failed:
        raise SystemExit(1)