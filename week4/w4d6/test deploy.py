"""Checks for the Day 6 deployment-readiness script.

Run from week4/w4d6:
    ..\..\.venv\Scripts\python.exe test deploy.py -v
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEEK4 = HERE.parent
PROJECT = WEEK4.parent / "practice_project"
sys.path.insert(0, str(WEEK4))
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(HERE))

from evaluation import p
from w4d6 import check_model_artifact, check_api_imports, check_requirements


class DeployTests:
    def setUp(self):
        pass

    def test_model_artifact_exists(self):
        info = check_model_artifact()
        assert info["exists"] is True, "Saved model artifact is missing"
        assert info["size_kb"] > 0, "Model artifact is empty"

    def test_api_imports_without_error(self):
        info = check_api_imports()
        assert info["importable"] is True, f"App import failed: {info.get('error')}"

    def test_requirements_have_pins(self):
        info = check_requirements()
        assert info["pinned_count"] > 0, "No pinned package versions found"

    def test_model_is_joblib_pickle(self):
        import joblib
        model = joblib.load(p.MODEL)
        assert hasattr(model, "predict_proba"), "Model lacks predict_proba"
        assert hasattr(model, "classes_"), "Model lacks classes_"


if __name__ == "__main__":
    t = DeployTests()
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