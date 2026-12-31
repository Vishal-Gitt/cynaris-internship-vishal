"""Unit tests for the Week 3 MedScan loader, metrics and baseline dry-run.

Run from week3:
    py -3.12 "test week3.py" -v
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
WEEK1 = HERE.parent / "week1"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WEEK1))

import baseline
import loader
import metrics


class LoaderTests(unittest.TestCase):
    def _write_manifest(self, path: Path, rows: list[dict], fields=None) -> Path:
        cols = fields or ("path", "split", "label", "class_id", "sha256")
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_load_manifest_rejects_missing_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = self._write_manifest(
                Path(tmp) / "bad.csv",
                [{"path": "a.jpg", "split": "train"}],
                fields=("path", "split"),
            )
            with self.assertRaisesRegex(ValueError, "Missing manifest column"):
                loader.load_manifest(bad)

    def test_infer_patient_id_handles_kaggle_names(self):
        self.assertEqual(loader.infer_patient_id("train/PNEUMONIA/person123_bacteria_456.jpeg"), "person123")
        self.assertEqual(loader.infer_patient_id("train/NORMAL/IM-0115-0001.jpeg"), "IM-0115")
        self.assertEqual(loader.infer_patient_id("test/NORMAL/NORMAL2-IM-0345-0001.jpeg"), "IM-0345")
        self.assertIsNone(loader.infer_patient_id("train/NORMAL/scan.jpg"))

    def test_check_no_leakage_flags_cross_split_hash_and_patient(self):
        rows = [
            {"path": "train/NORMAL/person1_a.jpg", "split": "train", "label": "NORMAL", "class_id": 0, "sha256": "a" * 64, "patient_id": "person1"},
            {"path": "test/NORMAL/person1_b.jpg", "split": "test", "label": "NORMAL", "class_id": 0, "sha256": "b" * 64, "patient_id": "person1"},
        ]
        with self.assertRaisesRegex(ValueError, "Patient ID across splits"):
            loader.check_no_leakage(rows, check_patients=True)

        dup_hash = [
            {"path": "train/NORMAL/a.jpg", "split": "train", "label": "NORMAL", "class_id": 0, "sha256": "c" * 64, "patient_id": "p1"},
            {"path": "val/NORMAL/b.jpg", "split": "val", "label": "NORMAL", "class_id": 0, "sha256": "c" * 64, "patient_id": "p2"},
        ]
        with self.assertRaisesRegex(ValueError, "Hash across splits"):
            loader.check_no_leakage(dup_hash, check_patients=True)

    def test_make_internal_folds_keeps_patient_groups_disjoint(self):
        train_rows = []
        for idx in range(20):
            pid = f"person{idx // 2}"
            label = "PNEUMONIA" if idx % 4 != 0 else "NORMAL"
            cid = 1 if label == "PNEUMONIA" else 0
            train_rows.append({
                "path": f"train/{label}/{pid}_{idx}.jpg",
                "split": "train",
                "label": label,
                "class_id": cid,
                "sha256": f"{idx:064x}",
                "patient_id": pid,
            })
        folds = loader.make_internal_folds(train_rows, n_splits=2, seed=42)
        self.assertEqual(len(folds), 2)
        for tr_idx, va_idx in folds:
            tr_patients = {train_rows[i]["patient_id"] for i in tr_idx}
            va_patients = {train_rows[i]["patient_id"] for i in va_idx}
            self.assertTrue(tr_patients.isdisjoint(va_patients))

    def test_prepare_array_normalizes_with_imagenet_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "gray.png"
            # Uniform 128 gray image -> 128/255 normalized per channel in center
            Image.new("L", (224, 224), 128).save(img_path)
            arr = loader.prepare_array(img_path)
            self.assertEqual(arr.shape, (3, 224, 224))
            self.assertEqual(arr.dtype, np.float32)
            base = 128.0 / 255.0
            for ch in range(3):
                expected = (base - loader.IMAGENET_MEAN[ch]) / loader.IMAGENET_STD[ch]
                self.assertAlmostEqual(float(arr[ch, 112, 112]), expected, places=5)

    def test_class_weights_balance_training_counts(self):
        weights = loader.class_weights_from_labels([0, 1, 1, 1])
        self.assertAlmostEqual(weights[0], 2.0, places=6)
        self.assertAlmostEqual(weights[1], 4.0 / 6.0, places=6)

    def test_partial_patient_ids_still_group_known_patients(self):
        rows = [
            {"path": "train/NORMAL/IM-0001-0001.jpg", "split": "train", "label": "NORMAL", "class_id": 0, "sha256": f"{i:064x}", "patient_id": f"p{i // 2}"}
            for i in range(8)
        ]
        # Remove patient_id on one row only; known patient pairs must still stay together.
        rows[0]["patient_id"] = None
        rows.append({"path": "train/PNEUMONIA/x.jpg", "split": "train", "label": "PNEUMONIA", "class_id": 1, "sha256": "a" * 64, "patient_id": "p9"})
        rows.append({"path": "train/PNEUMONIA/y.jpg", "split": "train", "label": "PNEUMONIA", "class_id": 1, "sha256": "b" * 64, "patient_id": "p9"})
        folds = loader.make_internal_folds(rows, n_splits=2, seed=42)
        for tr_idx, va_idx in folds:
            tr_p = {rows[i]["patient_id"] for i in tr_idx if rows[i]["patient_id"]}
            va_p = {rows[i]["patient_id"] for i in va_idx if rows[i]["patient_id"]}
            self.assertTrue(tr_p.isdisjoint(va_p))

    def test_resolve_safe_path_blocks_traversal_and_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            with self.assertRaises(ValueError):
                loader.resolve_safe_path(root, "../secret.png")
            with self.assertRaises(ValueError):
                loader.resolve_safe_path(root, str(Path(tmp) / "abs.png"))


class MetricsTests(unittest.TestCase):
    def test_binary_metrics_and_covid_non_substitution(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.array([0.1, 0.7, 0.4, 0.9])
        res = metrics.binary_metrics(y_true, y_prob, threshold=0.5)
        self.assertEqual((res["tp"], res["tn"], res["fp"], res["fn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(res["sensitivity"], 0.5, places=6)
        self.assertAlmostEqual(res["specificity"], 0.5, places=6)
        self.assertAlmostEqual(res["pneumonia_fnr"], 0.5, places=6)
        self.assertAlmostEqual(res["pneumonia_f1"], 0.5, places=6)
        self.assertAlmostEqual(res["macro_f1"], 0.5, places=6)
        self.assertAlmostEqual(res["roc_auc"], 0.75, places=6)
        # Never substitute pneumonia FNR for COVID-19 FNR
        self.assertIsNone(res["covid_fnr"])
        self.assertIn("unavailable", res["covid_fnr_status"].lower())

    def test_binary_metrics_handles_single_class_undefined_denominators(self):
        res = metrics.binary_metrics(np.array([0, 0]), np.array([0.2, 0.8]), threshold=0.5)
        self.assertIsNone(res["roc_auc"])
        self.assertIsNone(res["sensitivity"])
        self.assertIsNone(res["pneumonia_fnr"])
        self.assertAlmostEqual(res["specificity"], 0.5, places=6)

    def test_select_threshold_favors_sensitivity_on_ties(self):
        y_true = np.array([0, 1, 1])
        y_prob = np.array([0.1, 0.5, 0.9])
        # Thresholds 0.2..0.5 all give F1=1.0 and sensitivity=1.0; ensure high sensitivity kept
        th = metrics.select_threshold(y_true, y_prob, grid_steps=11)
        res = metrics.binary_metrics(y_true, y_prob, threshold=th)
        self.assertEqual(res["pneumonia_f1"], 1.0)
        self.assertEqual(res["sensitivity"], 1.0)

    def test_bootstrap_auc_ci_is_reproducible_and_labels_level(self):
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
        ci1 = metrics.bootstrap_auc_ci(y_true, y_prob, n_resamples=100, seed=42)
        ci2 = metrics.bootstrap_auc_ci(y_true, y_prob, n_resamples=100, seed=42)
        self.assertEqual(ci1, ci2)
        self.assertEqual(ci1["level"], "image")
        self.assertLessEqual(ci1["low"], ci1["high"])

        groups = ["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4"]
        cig = metrics.bootstrap_auc_ci(y_true, y_prob, groups=groups, n_resamples=100, seed=42)
        self.assertEqual(cig["level"], "patient")

        with self.assertRaisesRegex(ValueError, "None"):
            metrics.bootstrap_auc_ci(y_true, y_prob, groups=["p1", None, "p2", "p2", "p3", "p3", "p4", "p4"])

    def test_validation_rejects_nan_and_single_class_threshold(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            metrics.binary_metrics([0, 1], [0.2, float("nan")])
        with self.assertRaisesRegex(ValueError, "both classes"):
            metrics.select_threshold([0, 0], [0.2, 0.8])


class BaselineDryRunTests(unittest.TestCase):
    def test_dry_run_marks_results_synthetic_and_target_unverified(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = baseline.run_dry_run(seed=42, output_dir=Path(tmp))
            out_file = Path(tmp) / "dry run summary.json"
            self.assertTrue(out_file.is_file())
            loaded = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertTrue(summary["synthetic_smoke_test"])
            self.assertFalse(loaded["real_dataset_evaluated"])
            self.assertFalse(loaded["target_087_verified"])
            self.assertIsNone(loaded["covid_fnr"])
            self.assertIn("train", loaded["counts"])
            self.assertEqual(len(loaded["folds"]), 2)


if __name__ == "__main__":
    unittest.main()
