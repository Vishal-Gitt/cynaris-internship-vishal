"""FastAPI serving endpoint for the Titanic survival pipeline.

Run from week4/w4d4:
    ..\\..\\.venv\\Scripts\\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

API_VERSION = "1.0.0"
MAX_BATCH_SIZE = 500
MAX_BODY_BYTES = 128 * 1024
PROJECT_DIR = Path(__file__).resolve().parents[2] / "practice_project"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import practice as p

logger = logging.getLogger("titanic_api")


class PassengerInput(BaseModel):
    """Validated input matching the seven raw Titanic pipeline fields."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        strict=True,
    )

    pclass: int = Field(..., ge=1, le=3, description="Ticket class (1, 2, or 3).")
    age: float | None = Field(
        default=None, ge=0, le=120, allow_inf_nan=False, description="Age in years."
    )
    sibsp: int = Field(
        ..., ge=0, le=20, description="Number of siblings or spouses aboard."
    )
    parch: int = Field(
        ..., ge=0, le=20, description="Number of parents or children aboard."
    )
    fare: float | None = Field(
        default=None, ge=0, le=1000, allow_inf_nan=False, description="Ticket fare."
    )
    sex: str = Field(
        ..., min_length=1, max_length=20, description="Sex category (female or male)."
    )
    embarked: str | None = Field(
        default=None,
        min_length=1,
        max_length=20,
        description="Embarkation port (C, Q, or S).",
    )

    @field_validator("sex")
    @classmethod
    def normalize_sex(cls, value: str) -> str:
        return value.lower()

    @field_validator("embarked")
    @classmethod
    def normalize_embarked(cls, value: str | None) -> str | None:
        return value.upper() if value is not None else None


class BatchPredictionRequest(BaseModel):
    """Batch request capped to keep memory and latency predictable."""

    model_config = ConfigDict(extra="forbid")

    passengers: list[PassengerInput] = Field(
        ..., min_length=1, max_length=MAX_BATCH_SIZE
    )


class PredictionItem(BaseModel):
    """Prediction output for one passenger record."""

    prediction: int
    label: Literal["Survived", "Died"]
    survival_probability: float = Field(..., ge=0.0, le=1.0)


class PredictionResponse(PredictionItem):
    """Single-passenger response including any fallback warnings."""

    warnings: list[str] = Field(default_factory=list)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response preserving input order."""

    count: int
    predictions: list[PredictionItem]
    warnings: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Service readiness payload reporting loaded model metadata."""

    status: Literal["ok", "unavailable"]
    model_loaded: bool
    model_name: str | None = None
    model_type: str | None = None
    features: list[str] = Field(default_factory=list)
    classes: list[int] = Field(default_factory=list)
    version: str = API_VERSION


async def _send_too_large(send) -> None:
    body = json.dumps({"detail": "Request body exceeds size limit."}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class _BodySizeLimitMiddleware:
    """Reject oversized write payloads before JSON parsing."""

    def __init__(self, app, max_bytes: int = MAX_BODY_BYTES):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    if int(value) > self.max_bytes:
                        await _send_too_large(send)
                        return
                except ValueError:
                    pass

        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > self.max_bytes:
                await _send_too_large(send)
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break

        full_body = b"".join(chunks)
        sent = False

        async def replay_receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


def _resolve_model_path(model_path: str | Path | None) -> Path:
    if model_path is not None:
        return Path(model_path)
    configured = os.environ.get("MODEL_PATH")
    return Path(configured) if configured else p.MODEL


def _load_trusted_model(path: Path):
    """Load only a trusted local joblib artifact built from practice.py."""
    if not path.is_file():
        raise FileNotFoundError("Model file is missing.")
    model = joblib.load(path)
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        raise ValueError("Loaded object does not expose predict_proba and classes_.")
    classes = [int(c) for c in model.classes_]
    if len(classes) != 2 or set(classes) != {0, 1}:
        raise ValueError("Loaded model must have binary classes {0, 1}.")
    return model


def _extract_known_categories(model) -> dict[str, set[str]]:
    """Read fitted category sets once at startup for thread-safe fallback notes."""
    try:
        encoder = model.named_steps["encode"].named_transformers_["category"]
        onehot = encoder.onehot_
    except (AttributeError, KeyError, TypeError):
        return {}
    cols = ("sex", "embarked")
    return {
        col: {str(v) for v in values}
        for col, values in zip(cols, onehot.categories_)
    }


def _unseen_category_notes(
    frame: pd.DataFrame, known_categories: dict[str, set[str]]
) -> list[str]:
    notes: list[str] = []
    for col, allowed in known_categories.items():
        if col not in frame.columns:
            continue
        non_null = frame[col].dropna().astype(str)
        unseen_count = int((~non_null.isin(allowed)).sum())
        if unseen_count:
            notes.append(
                f"Unseen {col} in {unseen_count} row(s). "
                "Using training proportions. Interpret predictions cautiously."
            )
    return notes


def _require_model(request: Request):
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not available.")
    return model


def _score_passengers(
    model,
    known_categories: dict[str, set[str]],
    passengers: list[PassengerInput],
) -> tuple[list[PredictionItem], list[str]]:
    frame = pd.DataFrame([row.model_dump() for row in passengers])[p.RAW]
    classes = [int(c) for c in model.classes_]
    positive_idx = classes.index(1)

    notes = _unseen_category_notes(frame, known_categories)
    probabilities = model.predict_proba(frame)

    items: list[PredictionItem] = []
    for row_probs in probabilities:
        pred_label = classes[int(row_probs.argmax())]
        surv_prob = float(row_probs[positive_idx])
        items.append(
            PredictionItem(
                prediction=pred_label,
                label="Survived" if pred_label == 1 else "Died",
                survival_probability=surv_prob,
            )
        )
    return items, notes


def create_app(model_path: str | Path | None = None) -> FastAPI:
    """Create a FastAPI app that loads the Titanic pipeline during startup."""
    resolved_path = _resolve_model_path(model_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = None
        app.state.model_name = None
        app.state.model_type = None
        app.state.classes = []
        app.state.known_categories = {}
        try:
            model = _load_trusted_model(resolved_path)
            estimator = (
                model.named_steps.get("model", model)
                if hasattr(model, "named_steps")
                else model
            )
            app.state.model = model
            app.state.model_name = resolved_path.name
            app.state.model_type = type(estimator).__name__
            app.state.classes = [int(c) for c in model.classes_]
            app.state.known_categories = _extract_known_categories(model)
        except FileNotFoundError:
            logger.error("Failed to load model artifact (missing file).")
        except ValueError:
            logger.error("Failed to load model artifact (invalid model interface).")
        except Exception as exc:
            logger.error("Failed to load model artifact (%s).", type(exc).__name__)
        yield
        app.state.model = None

    app = FastAPI(
        title="Titanic Survival Prediction API",
        description=(
            "Serves the saved Week 3 Titanic preprocessing and random forest "
            "pipeline over HTTP with input validation and readiness checks."
        ),
        version=API_VERSION,
        lifespan=lifespan,
    )
    app.add_middleware(_BodySizeLimitMiddleware, max_bytes=MAX_BODY_BYTES)

    @app.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse}},
        summary="Check service and model readiness",
    )
    def health(request: Request):
        model = getattr(request.app.state, "model", None)
        if model is None:
            payload = HealthResponse(status="unavailable", model_loaded=False)
            return JSONResponse(status_code=503, content=payload.model_dump())
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=request.app.state.model_name,
            model_type=request.app.state.model_type,
            features=list(p.RAW),
            classes=list(request.app.state.classes),
        )

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        responses={
            413: {"description": "Request body too large"},
            503: {"description": "Model unavailable"},
        },
        summary="Predict survival for one passenger",
    )
    def predict(passenger: PassengerInput, request: Request):
        model = _require_model(request)
        items, notes = _score_passengers(
            model, request.app.state.known_categories, [passenger]
        )
        item = items[0]
        return PredictionResponse(
            prediction=item.prediction,
            label=item.label,
            survival_probability=item.survival_probability,
            warnings=notes,
        )

    @app.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        responses={
            413: {"description": "Request body too large"},
            503: {"description": "Model unavailable"},
        },
        summary="Predict survival for up to 500 passengers",
    )
    def predict_batch(payload: BatchPredictionRequest, request: Request):
        model = _require_model(request)
        items, notes = _score_passengers(
            model, request.app.state.known_categories, payload.passengers
        )
        return BatchPredictionResponse(
            count=len(items),
            predictions=items,
            warnings=notes,
        )

    return app


app = create_app()
