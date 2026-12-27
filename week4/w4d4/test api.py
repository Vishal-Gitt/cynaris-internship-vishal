"""Unit and integration checks for the Day 4 FastAPI serving endpoint.

Run from week4/w4d4:
    ..\\..\\.venv\\Scripts\\python.exe "test api.py" -v
"""

import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1] / "practice_project"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT))

import practice as p
from app import API_VERSION, MAX_BODY_BYTES, create_app


class ModelApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = joblib.load(p.MODEL)
        sample_df = pd.DataFrame(p.SAMPLES)[p.RAW]
        positive = cls.model.classes_.tolist().index(1)
        cls.expected_labels = cls.model.predict(sample_df).tolist()
        cls.expected_probs = cls.model.predict_proba(sample_df)[:, positive].tolist()

    def test_health_reports_loaded_model(self):
        with TestClient(create_app()) as client:
            response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_loaded"])
        self.assertEqual(body["model_name"], "titanic_model.pkl")
        self.assertEqual(body["model_type"], "RandomForestClassifier")
        self.assertEqual(body["features"], p.RAW)
        self.assertEqual(body["classes"], [0, 1])
        self.assertEqual(body["version"], API_VERSION)

    def test_predict_matches_saved_pipeline_samples(self):
        with TestClient(create_app()) as client:
            for row, expected_label, expected_prob in zip(
                p.SAMPLES, self.expected_labels, self.expected_probs
            ):
                response = client.post("/predict", json=row)
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["prediction"], expected_label)
                expected_text = "Survived" if expected_label == 1 else "Died"
                self.assertEqual(body["label"], expected_text)
                self.assertAlmostEqual(
                    body["survival_probability"], expected_prob, places=12
                )
                self.assertEqual(body["warnings"], [])

    def test_predict_normalizes_case_and_whitespace(self):
        mixed = {
            **p.SAMPLES[0],
            "sex": "  Female ",
            "embarked": " c ",
        }
        with TestClient(create_app()) as client:
            response = client.post("/predict", json=mixed)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["prediction"], self.expected_labels[0])
        self.assertAlmostEqual(
            body["survival_probability"], self.expected_probs[0], places=12
        )
        self.assertEqual(body["warnings"], [])

    def test_predict_handles_missing_optional_fields(self):
        row = {
            "pclass": 2,
            "sibsp": 0,
            "parch": 0,
            "sex": "female",
        }
        expected_df = pd.DataFrame(
            [{**row, "age": None, "fare": None, "embarked": None}]
        )[p.RAW]
        expected_label = int(self.model.predict(expected_df)[0])
        positive = self.model.classes_.tolist().index(1)
        expected_prob = float(self.model.predict_proba(expected_df)[0, positive])
        with TestClient(create_app()) as client:
            response = client.post("/predict", json=row)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["prediction"], expected_label)
        self.assertEqual(body["label"], "Survived" if expected_label == 1 else "Died")
        self.assertAlmostEqual(body["survival_probability"], expected_prob, places=12)
        self.assertEqual(body["warnings"], [])

    def test_predict_reports_warning_for_unseen_categories(self):
        with TestClient(create_app()) as client:
            bad_port = client.post("/predict", json={**p.SAMPLES[0], "embarked": "Z"})
            bad_sex = client.post("/predict", json={**p.SAMPLES[0], "sex": "other"})
        for response, column in ((bad_port, "embarked"), (bad_sex, "sex")):
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertTrue(0.0 <= body["survival_probability"] <= 1.0)
            self.assertTrue(
                any(f"Unseen {column}" in msg for msg in body["warnings"]),
                f"Expected unseen {column} warning in {body['warnings']}",
            )

    def test_concurrent_requests_isolate_warnings(self):
        known = p.SAMPLES[1]
        unknown = {**p.SAMPLES[0], "embarked": "Z"}
        tasks = [unknown if i % 2 == 0 else known for i in range(20)]
        with TestClient(create_app()) as client:
            with ThreadPoolExecutor(max_workers=6) as pool:
                responses = list(
                    pool.map(lambda row: client.post("/predict", json=row), tasks)
                )
        for i, response in enumerate(responses):
            self.assertEqual(response.status_code, 200)
            notes = response.json()["warnings"]
            if i % 2 == 0:
                self.assertTrue(any("Unseen embarked" in msg for msg in notes))
            else:
                self.assertEqual(notes, [])

    def test_batch_predict_returns_matching_order_and_count(self):
        payload = {"passengers": [p.SAMPLES[1], p.SAMPLES[0]]}
        with TestClient(create_app()) as client:
            response = client.post("/predict/batch", json=payload)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["count"], 2)
        self.assertEqual(len(body["predictions"]), 2)
        self.assertEqual(body["predictions"][0]["prediction"], self.expected_labels[1])
        self.assertEqual(body["predictions"][1]["prediction"], self.expected_labels[0])
        self.assertAlmostEqual(
            body["predictions"][0]["survival_probability"],
            self.expected_probs[1],
            places=12,
        )
        self.assertAlmostEqual(
            body["predictions"][1]["survival_probability"],
            self.expected_probs[0],
            places=12,
        )
        self.assertEqual(body["warnings"], [])

    def test_batch_predict_surfaces_unseen_warning_and_boundary_sizes(self):
        with TestClient(create_app()) as client:
            one = client.post("/predict/batch", json={"passengers": [p.SAMPLES[0]]})
            mixed = client.post(
                "/predict/batch",
                json={"passengers": [p.SAMPLES[0], {**p.SAMPLES[1], "embarked": "X"}]},
            )
            full = client.post(
                "/predict/batch", json={"passengers": [p.SAMPLES[0]] * 500}
            )
        self.assertEqual(one.status_code, 200)
        self.assertEqual(one.json()["count"], 1)
        self.assertEqual(mixed.status_code, 200)
        self.assertEqual(mixed.json()["count"], 2)
        self.assertTrue(
            any("Unseen embarked" in msg for msg in mixed.json()["warnings"])
        )
        self.assertEqual(full.status_code, 200)
        self.assertEqual(full.json()["count"], 500)

    def test_validation_rejects_invalid_payloads(self):
        bad_payloads = [
            {"age": 25, "sibsp": 0, "parch": 0, "sex": "male"},  # missing pclass
            {**p.SAMPLES[0], "pclass": 4},
            {**p.SAMPLES[0], "pclass": 0},
            {**p.SAMPLES[0], "pclass": True},  # bool rejected in strict mode
            {**p.SAMPLES[0], "pclass": "1"},  # stringified int rejected
            {**p.SAMPLES[0], "age": -5},
            {**p.SAMPLES[0], "age": 121},
            {**p.SAMPLES[0], "fare": -1.5},
            {**p.SAMPLES[0], "fare": 1001},
            {**p.SAMPLES[0], "sibsp": -1},
            {**p.SAMPLES[0], "sibsp": 21},
            {**p.SAMPLES[0], "parch": -1},
            {**p.SAMPLES[0], "parch": 21},
            {**p.SAMPLES[0], "sex": "   "},
            {**p.SAMPLES[0], "sex": "x" * 21},
            {**p.SAMPLES[0], "embarked": "   "},
            {**p.SAMPLES[0], "Age": 32},  # unknown extra key forbidden
        ]
        with TestClient(create_app()) as client:
            for payload in bad_payloads:
                response = client.post("/predict", json=payload)
                self.assertEqual(
                    response.status_code, 422, f"Expected 422 for {payload}"
                )
            self.assertEqual(
                client.post("/predict/batch", json={"passengers": []}).status_code,
                422,
            )
            self.assertEqual(
                client.post(
                    "/predict/batch",
                    json={"passengers": [p.SAMPLES[0]], "threshold": 0.7},
                ).status_code,
                422,
            )
            self.assertEqual(
                client.post(
                    "/predict/batch",
                    json={"passengers": [p.SAMPLES[0], {**p.SAMPLES[1], "pclass": 9}]},
                ).status_code,
                422,
            )
            self.assertEqual(
                client.post(
                    "/predict/batch", json={"passengers": [p.SAMPLES[0]] * 501}
                ).status_code,
                422,
            )

    def test_oversized_body_returns_413(self):
        huge = '{"sex": "' + ("a" * (MAX_BODY_BYTES + 100)) + '"}'
        with TestClient(create_app()) as client:
            response = client.post(
                "/predict",
                content=huge,
                headers={"content-type": "application/json"},
            )
        self.assertEqual(response.status_code, 413)

    def test_missing_and_invalid_model_return_503_without_leaking_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            missing_path = tmp_dir / "does not exist.pkl"
            multiclass_path = tmp_dir / "multiclass.pkl"
            corrupt_path = tmp_dir / "corrupt.pkl"

            dummy = DummyClassifier(strategy="uniform").fit(
                np.zeros((3, 1)), np.array([0, 1, 2])
            )
            joblib.dump(dummy, multiclass_path)
            corrupt_path.write_bytes(b"not a joblib artifact")

            for bad_path in (missing_path, multiclass_path, corrupt_path):
                with TestClient(create_app(model_path=bad_path)) as client:
                    health = client.get("/health")
                    single = client.post("/predict", json=p.SAMPLES[0])
                    batch = client.post(
                        "/predict/batch", json={"passengers": p.SAMPLES}
                    )
                self.assertEqual(health.status_code, 503)
                self.assertEqual(health.json()["status"], "unavailable")
                self.assertFalse(health.json()["model_loaded"])
                self.assertEqual(single.status_code, 503)
                self.assertEqual(batch.status_code, 503)
                for resp in (health, single, batch):
                    self.assertNotIn(str(bad_path), resp.text)
                    self.assertNotIn("Traceback", resp.text)

    def test_model_path_env_var_overrides_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_env = str(Path(tmp) / "missing.pkl")
            with mock.patch.dict(os.environ, {"MODEL_PATH": missing_env}):
                with TestClient(create_app()) as client:
                    self.assertEqual(client.get("/health").status_code, 503)
        with mock.patch.dict(os.environ, {"MODEL_PATH": ""}):
            with TestClient(create_app()) as client:
                self.assertEqual(client.get("/health").status_code, 200)


if __name__ == "__main__":
    unittest.main()
