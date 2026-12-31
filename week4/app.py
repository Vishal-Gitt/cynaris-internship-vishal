"""FastAPI serving endpoint and local research web demo for MedScan Diagnostics.

Run from week4:
    uvicorn app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import base64
import importlib.util
import logging
import math
import os
import sys
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Protocol

from anyio import to_thread
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image, ImageOps

API_VERSION = "0.4.0"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_SIDE = 8192
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png"}
JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
UNSUPPORTED_MODES = {"I", "I;16", "I;16B", "I;16L", "I;16S", "F"}

HERE = Path(__file__).resolve().parent
WEEK1_DIR = HERE.parent / "week1"
for folder in (HERE, WEEK1_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import gradcam
from data_pipeline import IMAGE_SIZE

logger = logging.getLogger("medscan_api")


class PredictorProtocol(Protocol):
    model_version: str
    classes: tuple[str, ...]

    def predict(self, image: Image.Image, include_gradcam: bool = False) -> dict: ...


class ResNetPredictor:
    """Lazy PyTorch ResNet-18 inference adapter for a trusted local checkpoint."""

    def __init__(self, checkpoint_path: Path):
        if not importlib.util.find_spec("torch") or not importlib.util.find_spec("torchvision"):
            raise RuntimeError("PyTorch and torchvision are not installed.")
        import torch
        from torch import nn
        from torchvision.models import resnet18

        if not checkpoint_path.is_file():
            raise FileNotFoundError("Checkpoint file is missing.")

        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or "state_dict" not in payload:
            raise ValueError("Checkpoint must be a dict containing state_dict.")
        classes = tuple(payload.get("classes", ("NORMAL", "PNEUMONIA")))
        if len(classes) != 2 or set(classes) != {"NORMAL", "PNEUMONIA"}:
            raise ValueError("Checkpoint must expose binary classes NORMAL and PNEUMONIA.")
        threshold = float(payload.get("threshold", 0.5))
        if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
            raise ValueError("Checkpoint threshold must be finite and within [0, 1].")

        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(classes))
        model.load_state_dict(payload["state_dict"])
        model.eval()

        self._torch = torch
        self.model = model
        self.classes = classes
        self.pneumonia_idx = classes.index("PNEUMONIA")
        self.normal_idx = classes.index("NORMAL")
        self.threshold = threshold
        self.model_version = str(payload.get("model_version", "resnet18-local"))

    def predict(self, image: Image.Image, include_gradcam: bool = False) -> dict:
        import numpy as np

        arr = np.asarray(image, dtype=np.float32) / 255.0
        mean = np.array((0.485, 0.456, 0.406), dtype=np.float32).reshape(1, 1, 3)
        std = np.array((0.229, 0.224, 0.225), dtype=np.float32).reshape(1, 1, 3)
        tensor = self._torch.from_numpy(np.transpose((arr - mean) / std, (2, 0, 1))).unsqueeze(0)

        with self._torch.no_grad():
            logits = self.model(tensor)
            probs = self._torch.softmax(logits, dim=1)[0].cpu().numpy()

        p_pneumonia = float(probs[self.pneumonia_idx])
        p_normal = float(probs[self.normal_idx])
        label = "PNEUMONIA" if p_pneumonia >= self.threshold else "NORMAL"
        result = {
            "prediction": label,
            "probabilities": {
                "NORMAL": p_normal,
                "PNEUMONIA": p_pneumonia,
            },
            "threshold": self.threshold,
            "model_version": self.model_version,
            "research_only": True,
            "covid_fnr_status": "unavailable (binary dataset)",
        }
        if include_gradcam:
            cls_idx = self.pneumonia_idx if label == "PNEUMONIA" else self.normal_idx
            cam = gradcam.compute_resnet_gradcam(self.model, tensor, cls_idx)
            stats = gradcam.border_attention_ratio(cam)
            overlay = gradcam.make_overlay(image, cam)
            buf = BytesIO()
            overlay.save(buf, format="PNG")
            result["gradcam_png_base64"] = base64.b64encode(buf.getvalue()).decode("ascii")
            result["gradcam_shortcut_warning"] = stats["shortcut_warning"]
            result["gradcam_border_ratio"] = stats["border_ratio"]
        return result


def _matches_declared_mime(data: bytes, content_type: str | None) -> bool:
    if content_type == "image/jpeg":
        return data.startswith(JPEG_MAGIC)
    if content_type == "image/png":
        return data.startswith(PNG_MAGIC)
    return False


def _decode_and_prepare(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as img:
            w, h = img.size
            if w <= 0 or h <= 0 or w > MAX_IMAGE_SIDE or h > MAX_IMAGE_SIDE or (w * h) > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions exceed safe processing limits.")
            if img.mode in UNSUPPORTED_MODES:
                raise HTTPException(status_code=400, detail="Export 16-bit or float images to 8-bit PNG/JPEG first.")
            img.load()
            oriented = ImageOps.exif_transpose(img)
            rgb = oriented.convert("L").convert("RGB")
            return ImageOps.pad(rgb, IMAGE_SIZE, method=Image.Resampling.BILINEAR)
    except HTTPException:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Uploaded file could not be decoded as a valid image.") from exc


def _resolve_checkpoint(checkpoint_path: str | Path | None) -> Path:
    if checkpoint_path is not None:
        return Path(checkpoint_path)
    configured = os.environ.get("MEDSCAN_CHECKPOINT")
    if configured:
        return Path(configured)
    return HERE.parent / "week3" / "artifacts" / "resnet18 baseline.pt"


def create_app(
    checkpoint_path: str | Path | None = None,
    predictor: PredictorProtocol | None = None,
) -> FastAPI:
    """Create the MedScan FastAPI service with safe startup and security headers."""
    resolved = _resolve_checkpoint(checkpoint_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = predictor
        app.state.model_version = predictor.model_version if predictor is not None else None
        app.state.classes = list(predictor.classes) if predictor is not None else []
        if predictor is None:
            try:
                loaded = ResNetPredictor(resolved)
                app.state.predictor = loaded
                app.state.model_version = loaded.model_version
                app.state.classes = list(loaded.classes)
            except FileNotFoundError:
                logger.info("No checkpoint found at startup; serving readiness as unavailable.")
            except RuntimeError as exc:
                logger.warning("Model backend unavailable (%s).", type(exc).__name__)
            except Exception as exc:
                logger.error("Failed to initialize model (%s).", type(exc).__name__)
        yield
        app.state.predictor = None

    app = FastAPI(
        title="MedScan Diagnostics API",
        description=(
            "Research-only chest X-ray screening prototype matching the Week 1 preprocessing "
            "dimensions with JPEG/PNG validation, readiness checks and optional Grad-CAM overlays."
        ),
        version=API_VERSION,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home():
        html_path = HERE / "demo ui.html"
        if not html_path.is_file():
            return HTMLResponse("<h1>MedScan Diagnostics</h1><p>Research prototype UI missing.</p>")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/health", summary="Check service and model readiness")
    def health(request: Request):
        active = getattr(request.app.state, "predictor", None)
        if active is None:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unavailable",
                    "model_loaded": False,
                    "version": API_VERSION,
                    "research_only": True,
                    "note": "No trained checkpoint is currently loaded.",
                },
            )
        return {
            "status": "ok",
            "model_loaded": True,
            "model_version": request.app.state.model_version,
            "classes": request.app.state.classes,
            "version": API_VERSION,
            "research_only": True,
        }

    @app.post("/predict", summary="Classify an uploaded chest X-ray (JPEG/PNG)")
    async def predict(
        request: Request,
        file: UploadFile = File(...),
        gradcam_overlay: bool = Query(default=False, alias="gradcam"),
    ):
        active = getattr(request.app.state, "predictor", None)
        if active is None:
            raise HTTPException(
                status_code=503,
                detail="Model checkpoint is not loaded yet. Train and configure a checkpoint first.",
            )

        if file.content_type not in ALLOWED_MIME_TYPES:
            raise HTTPException(status_code=415, detail="Only JPEG and PNG images are accepted.")

        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds the 5 MB limit.")
        if not _matches_declared_mime(data, file.content_type):
            raise HTTPException(status_code=415, detail="File signature does not match the declared image type.")

        prepared = await to_thread.run_sync(_decode_and_prepare, data)
        return await to_thread.run_sync(active.predict, prepared, gradcam_overlay)

    return app


app = create_app()
