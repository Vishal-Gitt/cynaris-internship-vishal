"""Grad-CAM overlay and border-shortcut checks for MedScan Diagnostics."""

from __future__ import annotations

import importlib.util
import threading

import numpy as np
from PIL import Image

_HOOK_LOCK = threading.Lock()


def normalize_heatmap(cam: np.ndarray) -> np.ndarray:
    """Scale a finite, non-negative 2D activation map into [0, 1]."""
    arr = np.asarray(cam, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("cam must be a non-empty 2D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("cam must contain only finite values")
    arr = np.maximum(arr, 0.0)
    peak = float(arr.max())
    if peak <= 0.0:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / peak).astype(np.float32, copy=False)


def _warm_colormap(values: np.ndarray) -> np.ndarray:
    """Map [0, 1] scalars to a restrained amber-crimson overlay (H, W, 3) uint8."""
    v = np.clip(values, 0.0, 1.0)
    r = np.clip(v * 1.45, 0.0, 1.0)
    g = np.clip(1.0 - np.abs(v - 0.55) * 2.1, 0.0, 1.0) * v
    b = np.clip(0.35 - v * 0.5, 0.0, 0.35) * (v > 0.05)
    rgb = np.stack([r, g, b], axis=-1)
    return np.round(rgb * 255.0).astype(np.uint8)


def make_overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.42) -> Image.Image:
    """Blend a coarse 2D heatmap over a 3-channel RGB radiograph."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be within [0, 1]")
    norm = normalize_heatmap(cam)
    heat_u8 = (norm * 255.0).astype(np.uint8)
    resized = np.asarray(
        Image.fromarray(heat_u8, mode="L").resize(image.size, Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    color = _warm_colormap(resized).astype(np.float32)
    weight = (resized * alpha)[..., None]
    blended = np.clip(base * (1.0 - weight) + color * weight, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def border_attention_ratio(
    cam: np.ndarray,
    margin_frac: float = 0.125,
    enrichment_threshold: float = 1.35,
) -> dict:
    """Compare border heatmap share against border area share to flag shortcut focus."""
    if not (0.0 < margin_frac < 0.5):
        raise ValueError("margin_frac must be strictly between 0 and 0.5")
    norm = normalize_heatmap(cam)
    h, w = norm.shape
    pad_h = max(1, int(round(h * margin_frac)))
    pad_w = max(1, int(round(w * margin_frac)))

    mask = np.zeros_like(norm, dtype=bool)
    mask[:pad_h, :] = True
    mask[-pad_h:, :] = True
    mask[:, :pad_w] = True
    mask[:, -pad_w:] = True

    total = float(norm.sum())
    area_frac = float(mask.sum()) / float(mask.size)
    border_share = float(norm[mask].sum() / total) if total > 0.0 else 0.0
    enrichment = (border_share / area_frac) if (total > 0.0 and area_frac > 0.0) else 0.0
    return {
        "border_ratio": round(border_share, 4),
        "border_enrichment": round(enrichment, 4),
        "shortcut_warning": enrichment >= enrichment_threshold,
        "threshold": enrichment_threshold,
    }


def compute_resnet_gradcam(model, input_tensor, class_index: int) -> np.ndarray:
    """Compute thread-safe Grad-CAM from layer4[-1] for a PyTorch ResNet-18 model."""
    if not importlib.util.find_spec("torch"):
        raise RuntimeError("PyTorch is required to compute ResNet-18 Grad-CAM maps.")
    import torch

    activations = []
    target_layer = model.layer4[-1]

    def forward_hook(_module, _inp, output):
        activations.append(output)

    with _HOOK_LOCK:
        model.eval()
        handle = target_layer.register_forward_hook(forward_hook)
        try:
            with torch.enable_grad():
                x = input_tensor.detach().requires_grad_(True)
                logits = model(x)
                if not (0 <= class_index < logits.shape[1]):
                    raise ValueError(f"class_index {class_index} out of range for {logits.shape[1]} classes")
                raw_act = activations[0]
                score = logits[0, class_index]
                grad = torch.autograd.grad(score, raw_act, retain_graph=False)[0]
                act = raw_act.detach()[0]
                weights = grad.detach()[0].mean(dim=(1, 2), keepdim=True)
                cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
                return normalize_heatmap(cam)
        finally:
            handle.remove()
