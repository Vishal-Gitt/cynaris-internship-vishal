"""Interactive Gradio demo for MedScan Diagnostics (Week 4).

Supports two explicit modes so results are never misrepresented:
1. Clinical ResNet-18 checkpoint mode (when week3/artifacts/resnet18 baseline.pt exists).
2. Provided synthetic pack demo mode (when week4/artifacts/pack baseline.joblib exists),
   strictly labeled as synthetic pack smoke testing (p197_xray_like_images.zip), NOT
   real clinical chest X-ray screening or COVID-19 diagnosis.

Run from week4:
    python "gradio app.py"
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
from PIL import Image

import gradcam

HERE = Path(__file__).resolve().parent
ARTIFACTS_DIR = HERE / "artifacts"
PACK_MODEL_PATH = ARTIFACTS_DIR / "pack baseline.joblib"
PACK_METRICS_PATH = ARTIFACTS_DIR / "pack metrics.json"
RESNET_CKPT_PATH = HERE.parent / "week3" / "artifacts" / "resnet18 baseline.pt"


def _load_validate_pack():
    spec = importlib.util.spec_from_file_location("week4_validate_pack", HERE / "validate pack.py")
    if spec is None or spec.loader is None:
        raise ImportError("Could not load validate pack.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_active_backend() -> tuple[str, object | None, dict | None]:
    """Return ('resnet', model, meta), ('pack', bundle, metrics), or ('none', None, None)."""
    metrics = None
    if PACK_METRICS_PATH.is_file():
        metrics = json.loads(PACK_METRICS_PATH.read_text(encoding="utf-8"))
    if RESNET_CKPT_PATH.is_file() and importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"):
        import app as api_module

        try:
            predictor = api_module.ResNetPredictor(RESNET_CKPT_PATH)
            return ("resnet", predictor, metrics)
        except Exception:
            pass
    if PACK_MODEL_PATH.is_file():
        bundle = joblib.load(PACK_MODEL_PATH)
        return ("pack", bundle, metrics)
    return ("none", None, metrics)


def _attention_map_from_gradient(image: Image.Image) -> np.ndarray:
    """Simple edge/gradient saliency proxy for the synthetic pack baseline (not Grad-CAM)."""
    arr = np.asarray(image.convert("L").resize((224, 224)), dtype=np.float32) / 255.0
    gy, gx = np.gradient(arr)
    mag = np.hypot(gx, gy)
    # Downsample to 7x7 grid to match the border-attention shortcut helper
    return mag.reshape(7, 32, 7, 32).mean(axis=(1, 3))


def predict_image(image: Image.Image | None, show_overlay: bool = True) -> tuple[dict, Image.Image | None, str]:
    if image is None:
        return {}, None, "Upload a JPEG or PNG image first."

    mode, backend, _ = load_active_backend()
    if mode == "none" or backend is None:
        return {}, None, "No trained checkpoint or synthetic pack bundle is loaded yet."

    if mode == "resnet":
        rgb = image.convert("L").convert("RGB").resize((224, 224))
        result = backend.predict(rgb, include_gradcam=show_overlay)
        overlay_img = None
        if show_overlay and "gradcam_png_base64" in result:
            import base64
            from io import BytesIO

            overlay_img = Image.open(BytesIO(base64.b64decode(result["gradcam_png_base64"]))).copy()
        note = (
            f"Prediction: {result['prediction']} (research-only ResNet-18 checkpoint, "
            f"threshold={result['threshold']:.2f}). "
            f"COVID-19 FNR: {result['covid_fnr_status']}."
        )
        return result["probabilities"], overlay_img, note

    # Synthetic pack demo mode
    validate_pack = _load_validate_pack()
    feats = validate_pack.features_from_image(image).reshape(1, -1)
    model = backend["model"]
    classes = list(backend["classes"])
    probs = model.predict_proba(feats)[0]
    scores = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
    top_idx = int(np.argmax(probs))

    overlay_img = None
    shortcut_note = ""
    if show_overlay:
        cam = _attention_map_from_gradient(image)
        stats = gradcam.border_attention_ratio(cam)
        overlay_img = gradcam.make_overlay(image.convert("RGB").resize((224, 224)), cam)
        shortcut_note = (
            f" Edge-saliency border ratio: {stats['border_ratio']:.2f} "
            f"(warning={stats['shortcut_warning']}; gradient proxy only, not ResNet Grad-CAM)."
        )

    note = (
        f"SYNTHETIC PACK DEMO ONLY (not a clinical diagnosis): top class = {classes[top_idx]} "
        f"({probs[top_idx]:.3f}) from model {backend['model_name']}. "
        f"Trained on p197_xray_like_images.zip (normal / pattern_a / pattern_b). "
        f"Real chest X-ray AUC (>=0.87) and COVID-19 FNR remain pending real dataset training.{shortcut_note}"
    )
    return scores, overlay_img, note


def _candidate_rows(metrics: dict | None) -> list[list]:
    if not metrics:
        return []
    return [
        [c["model"], c["cv_macro_ovr_auc"], c["cv_macro_f1"], c["cv_brier"]]
        for c in metrics.get("candidates", [])
    ]


def _stress_rows(metrics: dict | None) -> list[list]:
    if not metrics:
        return []
    return [
        [s["perturbation"], s["macro_ovr_auc"], s["macro_f1"], f"{s['errors']}/{s['total']}"]
        for s in metrics.get("stress_tests", [])
    ]


def build_demo() -> gr.Blocks:
    mode, _, metrics = load_active_backend()
    if mode == "resnet":
        status_banner = "**Mode:** Local ResNet-18 checkpoint loaded (research-only — not for clinical use)."
    elif mode == "pack":
        status_banner = (
            "**Mode:** Synthetic pack demo (`p197_xray_like_images.zip`, 150 images: "
            "`normal`, `pattern_a`, `pattern_b`). **NOT** real chest X-rays or clinical screening. "
            "Real test AUC (`≥ 0.87`) and COVID-19 FNR remain pending mentor confirmation and real dataset training."
        )
    else:
        status_banner = "**Mode:** Unavailable — run `validate pack.py` or provide a trained ResNet-18 checkpoint."

    with gr.Blocks(title="MedScan Diagnostics — Week 4 Gradio Demo") as demo:
        gr.Markdown("# MedScan Diagnostics · Research Demo (Week 4)")
        gr.Markdown(status_banner)

        with gr.Tab("Screen Image"):
            with gr.Row():
                with gr.Column():
                    img_in = gr.Image(type="pil", label="Upload image (PNG/JPEG)")
                    overlay_chk = gr.Checkbox(value=True, label="Show overlay / border shortcut check")
                    run_btn = gr.Button("Analyze", variant="primary")
                with gr.Column():
                    probs_out = gr.Label(num_top_classes=3, label="Class probabilities")
                    overlay_out = gr.Image(type="pil", label="Overlay view")
            note_out = gr.Textbox(label="Status & limitations", lines=3, interactive=False)
            run_btn.click(
                fn=predict_image,
                inputs=[img_in, overlay_chk],
                outputs=[probs_out, overlay_out, note_out],
            )

        with gr.Tab("Validation Metrics & Error Analysis"):
            gr.Markdown(
                "Results below are strictly from the Cynaris-provided synthetic pack "
                "(`p197_xray_like_images.zip`, `120` train / `30` test, `0` cross-split duplicates). "
                "They verify pipeline wiring and expose fragility to contrast, noise, brightness and framing crop."
            )
            gr.Dataframe(
                headers=["Candidate model", "5-fold CV macro OvR AUC", "5-fold CV macro-F1", "OOF Brier"],
                value=_candidate_rows(metrics),
                label="Candidate comparison (synthetic pack, 120 train images)",
                interactive=False,
            )
            gr.Dataframe(
                headers=["Perturbation", "Test macro OvR AUC", "Test macro-F1", "Errors"],
                value=_stress_rows(metrics),
                label="Held-out stress-test error analysis (30 test images)",
                interactive=False,
            )

    return demo


def main() -> None:
    demo = build_demo()
    demo.launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
