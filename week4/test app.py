"""Unit and integration tests for the Week 4 MedScan API, Grad-CAM and web UI.

Run from week4:
    & "E:\\ai intern\\cynaris-internship-vishal\\.venv\\Scripts\\python.exe" "test app.py" -v
"""

import base64
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

HERE = Path(__file__).resolve().parent
WEEK1 = HERE.parent / "week1"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(WEEK1))

import app as api_module
import gradcam


def _png_bytes(size=(256, 200), color=120) -> bytes:
    buf = BytesIO()
    Image.new("L", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(size=(256, 200), color=140) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (color, color, color)).save(buf, format="JPEG")
    return buf.getvalue()


class GradCamTests(unittest.TestCase):
    def test_overlay_returns_rgb_image_matching_input_size(self):
        base = Image.new("RGB", (224, 224), (100, 100, 100))
        cam = np.zeros((7, 7), dtype=np.float32)
        cam[2:5, 2:5] = 1.0
        overlay = gradcam.make_overlay(base, cam, alpha=0.4)
        self.assertEqual((overlay.mode, overlay.size), ("RGB", (224, 224)))

    def test_border_shortcut_detector_flags_edge_heavy_heatmap(self):
        edge_cam = np.zeros((16, 16), dtype=np.float32)
        edge_cam[0, :] = 1.0
        edge_cam[-1, :] = 1.0
        center_cam = np.zeros((16, 16), dtype=np.float32)
        center_cam[5:11, 5:11] = 1.0

        edge_stats = gradcam.border_attention_ratio(edge_cam)
        center_stats = gradcam.border_attention_ratio(center_cam)
        uniform_7x7 = gradcam.border_attention_ratio(np.ones((7, 7), dtype=np.float32))
        self.assertTrue(edge_stats["shortcut_warning"])
        self.assertFalse(center_stats["shortcut_warning"])
        self.assertFalse(uniform_7x7["shortcut_warning"])
        with self.assertRaises(ValueError):
            gradcam.normalize_heatmap(np.array([[np.nan, 1.0], [0.0, 0.5]], dtype=np.float32))


class FakePredictor:
    """Minimal deterministic test double for verifying serving contract without weights."""

    model_version = "test-double-v1"
    classes = ("NORMAL", "PNEUMONIA")

    def predict(self, image: Image.Image, include_gradcam: bool = False) -> dict:
        assert image.size == (224, 224) and image.mode == "RGB"
        result = {
            "prediction": "PNEUMONIA",
            "probabilities": {"NORMAL": 0.22, "PNEUMONIA": 0.78},
            "threshold": 0.50,
            "model_version": self.model_version,
            "research_only": True,
            "covid_fnr_status": "unavailable (binary dataset)",
        }
        if include_gradcam:
            cam = np.zeros((7, 7), dtype=np.float32)
            cam[2:5, 2:5] = 1.0
            overlay = gradcam.make_overlay(image, cam)
            buf = BytesIO()
            overlay.save(buf, format="PNG")
            result["gradcam_png_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
            result["gradcam_shortcut_warning"] = gradcam.border_attention_ratio(cam)["shortcut_warning"]
        return result


class ServiceTests(unittest.TestCase):
    def test_health_and_predict_return_503_when_no_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.pt"
            with TestClient(api_module.create_app(checkpoint_path=missing)) as client:
                health = client.get("/health")
                pred = client.post(
                    "/predict",
                    files={"file": ("scan.png", _png_bytes(), "image/png")},
                )
            self.assertEqual(health.status_code, 503)
            self.assertEqual(health.json()["status"], "unavailable")
            self.assertFalse(health.json()["model_loaded"])
            self.assertEqual(pred.status_code, 503)
            for resp in (health, pred):
                self.assertNotIn(str(missing), resp.text)
                self.assertNotIn("Traceback", resp.text)

    def test_home_serves_web_demo_and_security_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            with TestClient(api_module.create_app(checkpoint_path=Path(tmp) / "none.pt")) as client:
                resp = client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("MedScan Diagnostics", resp.text)
        self.assertIn("research", resp.text.lower())
        self.assertEqual(resp.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(resp.headers.get("x-frame-options"), "DENY")
        self.assertEqual(resp.headers.get("referrer-policy"), "no-referrer")

    def test_upload_validation_rejects_bad_type_magic_corrupt_and_large_files(self):
        with TestClient(api_module.create_app(predictor=FakePredictor())) as client:
            # Disallowed MIME type
            bad_mime = client.post(
                "/predict",
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            self.assertEqual(bad_mime.status_code, 415)

            # Empty upload
            empty = client.post(
                "/predict",
                files={"file": ("empty.png", b"", "image/png")},
            )
            self.assertEqual(empty.status_code, 400)

            # Extension says PNG, bytes are plain text
            bad_magic = client.post(
                "/predict",
                files={"file": ("fake.png", b"not actually a png", "image/png")},
            )
            self.assertEqual(bad_magic.status_code, 415)

            # JPEG bytes declared as image/png
            mismatch = client.post(
                "/predict",
                files={"file": ("swap.png", _jpeg_bytes(), "image/png")},
            )
            self.assertEqual(mismatch.status_code, 415)

            # Valid PNG signature, truncated corrupt body
            corrupt = client.post(
                "/predict",
                files={"file": ("broken.png", b"\x89PNG\r\n\x1a\ncorrupt", "image/png")},
            )
            self.assertEqual(corrupt.status_code, 400)

            # 16-bit PNG rejected explicitly instead of clipping to white
            buf16 = BytesIO()
            Image.new("I;16", (64, 64), 1000).save(buf16, format="PNG")
            png16 = client.post(
                "/predict",
                files={"file": ("bit16.png", buf16.getvalue(), "image/png")},
            )
            self.assertEqual(png16.status_code, 400)

            # Oversized upload (> 5 MB)
            oversized = client.post(
                "/predict",
                files={"file": ("big.png", b"\x89PNG\r\n\x1a\n" + (b"0" * (api_module.MAX_UPLOAD_BYTES + 10)), "image/png")},
            )
            self.assertEqual(oversized.status_code, 413)

    def test_predict_returns_expected_contract_with_and_without_gradcam(self):
        with TestClient(api_module.create_app(predictor=FakePredictor())) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertTrue(health.json()["model_loaded"])

            plain = client.post(
                "/predict",
                files={"file": ("scan.jpg", _jpeg_bytes(), "image/jpeg")},
            )
            self.assertEqual(plain.status_code, 200)
            body = plain.json()
            self.assertEqual(body["prediction"], "PNEUMONIA")
            self.assertAlmostEqual(body["probabilities"]["PNEUMONIA"], 0.78, places=6)
            self.assertTrue(body["research_only"])
            self.assertNotIn("gradcam_png_base64", body)

            with_cam = client.post(
                "/predict?gradcam=true",
                files={"file": ("scan.png", _png_bytes(), "image/png")},
            )
            self.assertEqual(with_cam.status_code, 200)
            cam_body = with_cam.json()
            raw_png = base64.b64decode(cam_body["gradcam_png_base64"])
            with Image.open(BytesIO(raw_png)) as img:
                self.assertEqual(img.size, (224, 224))
            self.assertFalse(cam_body["gradcam_shortcut_warning"])


class GradioAndPackTests(unittest.TestCase):
    def test_gradio_demo_builds_and_predicts_with_pack_bundle(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("gradio_app", HERE / "gradio app.py")
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        mode, backend, metrics = mod.load_active_backend()
        self.assertEqual(mode, "pack")
        self.assertIsNotNone(backend)
        self.assertIsNotNone(metrics)
        self.assertFalse(metrics["real_clinical_data"])

        # Empty input returns safe message
        scores_empty, img_empty, note_empty = mod.predict_image(None)
        self.assertEqual(scores_empty, {})
        self.assertIsNone(img_empty)
        self.assertIn("Upload", note_empty)

        # Real PIL input produces normalized probabilities + overlay + synthetic warning
        sample = Image.new("L", (224, 224), 120)
        scores, overlay, note = mod.predict_image(sample, show_overlay=True)
        self.assertEqual(set(scores.keys()), {"normal", "pattern_a", "pattern_b"})
        self.assertAlmostEqual(sum(scores.values()), 1.0, places=3)
        self.assertEqual(overlay.size, (224, 224))
        self.assertIn("SYNTHETIC PACK DEMO ONLY", note)

        demo = mod.build_demo()
        self.assertEqual(demo.title, "MedScan Diagnostics — Week 4 Gradio Demo")


if __name__ == "__main__":
    unittest.main()
