"""Held-out evaluation, model comparison and stress-test error analysis for Week 4.

Uses the Cynaris-provided synthetic pack (p197_xray_like_images.zip, 150 images,
classes: normal / pattern_a / pattern_b) because the real clinical chest X-ray
dataset and mentor scope confirmation are still pending. All outputs clearly
flag real_clinical_data=False and do NOT represent clinical AUC or COVID-19 FNR.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageEnhance
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
DEFAULT_PACK_DIR = HERE.parent / "week3" / "data" / "pack"
ARTIFACTS_DIR = HERE / "artifacts"
CLASSES = ("normal", "pattern_a", "pattern_b")


def features_from_image(image: Image.Image) -> np.ndarray:
    """Extract the same compact intensity, edge and 4x4 grid features from a PIL image."""
    arr = np.asarray(image.convert("L").resize((224, 224)), dtype=np.float32) / 255.0
    h, w = arr.shape
    grid = arr.reshape(4, h // 4, 4, w // 4).mean(axis=(1, 3)).ravel()
    gy, gx = np.gradient(arr)
    grad_mag = np.hypot(gx, gy)
    summary = np.array([
        arr.mean(),
        arr.std(),
        np.percentile(arr, 10),
        np.percentile(arr, 50),
        np.percentile(arr, 90),
        grad_mag.mean(),
        grad_mag.std(),
        np.percentile(grad_mag, 90),
    ], dtype=np.float32)
    return np.concatenate([summary, grid])


def _load_pack_rows(pack_dir: Path) -> tuple[list[dict], str]:
    labels_csv = pack_dir / "labels.csv"
    raw_csv = labels_csv.read_bytes()
    with labels_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows, sha256(raw_csv).hexdigest()


def _build_split_arrays(pack_dir: Path, rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[Image.Image], int, int]:
    class_to_id = {name: i for i, name in enumerate(CLASSES)}
    seen_hashes: dict[str, str] = {}
    cross_split_dups = 0
    decode_errors = 0
    x_tr, y_tr, x_te, y_te, te_imgs = [], [], [], [], []

    for r in rows:
        img_path = pack_dir / r["file"]
        digest = sha256(img_path.read_bytes()).hexdigest()
        prev = seen_hashes.get(digest)
        if prev is not None and prev != r["split"]:
            cross_split_dups += 1
        seen_hashes.setdefault(digest, r["split"])
        try:
            with Image.open(img_path) as im:
                gray = im.convert("L").copy()
        except Exception:
            decode_errors += 1
            continue
        feats = features_from_image(gray)
        cid = class_to_id[r["class"]]
        if r["split"] == "train":
            x_tr.append(feats)
            y_tr.append(cid)
        elif r["split"] == "test":
            x_te.append(feats)
            y_te.append(cid)
            te_imgs.append(gray)

    return (
        np.vstack(x_tr),
        np.array(y_tr, dtype=np.int64),
        np.vstack(x_te),
        np.array(y_te, dtype=np.int64),
        te_imgs,
        decode_errors,
        cross_split_dups,
    )


def _multiclass_brier(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    one_hot = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def _bootstrap_macro_auc_ci(y_true: np.ndarray, probs: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < probs.shape[1]:
            continue
        scores.append(float(roc_auc_score(y_true[idx], probs[idx], multi_class="ovr", average="macro")))
    if not scores:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def _apply_perturbation(img: Image.Image, kind: str, rng: np.random.Generator) -> Image.Image:
    if kind == "clean":
        return img
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if kind == "noise_mild":
        noisy = np.clip(arr + rng.normal(0.0, 0.05, arr.shape), 0.0, 1.0)
        return Image.fromarray((noisy * 255.0).astype(np.uint8), mode="L")
    if kind == "noise_heavy":
        noisy = np.clip(arr + rng.normal(0.0, 0.15, arr.shape), 0.0, 1.0)
        return Image.fromarray((noisy * 255.0).astype(np.uint8), mode="L")
    if kind == "brightness_plus_15":
        shifted = np.clip(arr + 0.15, 0.0, 1.0)
        return Image.fromarray((shifted * 255.0).astype(np.uint8), mode="L")
    if kind == "contrast_half":
        return ImageEnhance.Contrast(img).enhance(0.5)
    if kind == "center_crop_80":
        w, h = img.size
        dx, dy = int(w * 0.1), int(h * 0.1)
        return img.crop((dx, dy, w - dx, h - dy)).resize((w, h))
    if kind == "horizontal_flip":
        return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    raise ValueError(f"Unknown perturbation: {kind}")


def run_validation(pack_dir: Path = DEFAULT_PACK_DIR, save_artifacts: bool = True) -> dict:
    rows, labels_sha = _load_pack_rows(pack_dir)
    counts = Counter((r["split"], r["class"]) for r in rows)
    X_tr, y_tr, X_te, y_te, te_imgs, decode_errors, cross_split_dups = _build_split_arrays(pack_dir, rows)

    candidates = [
        ("logreg_alpha10", make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, max_iter=1000, random_state=42))),
        ("logreg_alpha1", make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, max_iter=1000, random_state=42))),
        ("logreg_alpha0.1", make_pipeline(StandardScaler(), LogisticRegression(alpha=0.1, max_iter=1000, random_state=42))),
        ("svc_rbf_c1.0", make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=1.0, kernel="rbf", random_state=42), ensemble=False))),
        ("rf_100_d6", RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)),
    ]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_results = []
    best_name = ""
    best_cv_auc = -1.0
    best_model = None
    best_brier = float("inf")

    for name, est in candidates:
        oof = np.zeros((len(y_tr), len(CLASSES)), dtype=np.float64)
        for tr_idx, va_idx in cv.split(X_tr, y_tr):
            est.fit(X_tr[tr_idx], y_tr[tr_idx])
            oof[va_idx] = est.predict_proba(X_tr[va_idx])
        cv_auc = float(roc_auc_score(y_tr, oof, multi_class="ovr", average="macro"))
        cv_f1 = float(f1_score(y_tr, oof.argmax(axis=1), average="macro"))
        cv_brier = _multiclass_brier(y_tr, oof, len(CLASSES))
        model_results.append({
            "model": name,
            "cv_macro_ovr_auc": round(cv_auc, 4),
            "cv_macro_f1": round(cv_f1, 4),
            "cv_brier": round(cv_brier, 4),
        })
        # Tie-break by lower Brier calibration score on OOF probabilities
        if (cv_auc, -cv_brier) > (best_cv_auc, -best_brier):
            best_cv_auc = cv_auc
            best_brier = cv_brier
            best_name = name
            best_model = est

    assert best_model is not None
    best_model.fit(X_tr, y_tr)
    test_probs = best_model.predict_proba(X_te)
    test_preds = test_probs.argmax(axis=1)
    test_auc = float(roc_auc_score(y_te, test_probs, multi_class="ovr", average="macro"))
    per_class_auc = {
        cls: round(float(roc_auc_score((y_te == i).astype(int), test_probs[:, i])), 4)
        for i, cls in enumerate(CLASSES)
    }
    test_f1 = float(f1_score(y_te, test_preds, average="macro"))
    test_acc = float(accuracy_score(y_te, test_preds))
    test_brier = _multiclass_brier(y_te, test_probs, len(CLASSES))
    ci_lo, ci_hi = _bootstrap_macro_auc_ci(y_te, test_probs)
    cm = confusion_matrix(y_te, test_preds).tolist()

    # Stress-test error analysis on held-out test images
    perturbations = [
        "clean",
        "noise_mild",
        "noise_heavy",
        "brightness_plus_15",
        "contrast_half",
        "center_crop_80",
        "horizontal_flip",
    ]
    stress_results = []
    for p_idx, kind in enumerate(perturbations):
        rng = np.random.default_rng(100 + p_idx)
        X_p = np.vstack([features_from_image(_apply_perturbation(im, kind, rng)) for im in te_imgs])
        probs_p = best_model.predict_proba(X_p)
        preds_p = probs_p.argmax(axis=1)
        stress_results.append({
            "perturbation": kind,
            "macro_ovr_auc": round(float(roc_auc_score(y_te, probs_p, multi_class="ovr", average="macro")), 4),
            "macro_f1": round(float(f1_score(y_te, preds_p, average="macro")), 4),
            "errors": int(np.sum(preds_p != y_te)),
            "total": int(len(y_te)),
        })

    report = {
        "source": "p197_xray_like_images.zip (synthetic seeded pack)",
        "labels_csv_sha256": labels_sha,
        "real_clinical_data": False,
        "total_images": len(rows),
        "decode_errors": decode_errors,
        "cross_split_sha256_duplicates": cross_split_dups,
        "counts": {f"{s}/{c}": counts[(s, c)] for s in ("train", "test") for c in CLASSES},
        "candidates": model_results,
        "selected_model": best_name,
        "test_macro_ovr_auc": round(test_auc, 4),
        "test_auc_bootstrap_95ci": [ci_lo, ci_hi],
        "test_per_class_ovr_auc": per_class_auc,
        "test_macro_f1": round(test_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_brier": round(test_brier, 4),
        "test_confusion_matrix": cm,
        "classes": list(CLASSES),
        "stress_tests": stress_results,
        "covid_fnr": None,
        "covid_fnr_status": "unavailable (synthetic pack uses normal / pattern_a / pattern_b, not COVID-19)",
    }

    if save_artifacts:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        bundle = {
            "model": best_model,
            "model_name": best_name,
            "classes": list(CLASSES),
            "labels_csv_sha256": labels_sha,
            "real_clinical_data": False,
            "source": report["source"],
            "covid_fnr_status": report["covid_fnr_status"],
            "feature_count": int(X_tr.shape[1]),
        }
        joblib.dump(bundle, ARTIFACTS_DIR / "pack baseline.joblib")
        (ARTIFACTS_DIR / "pack metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    report = run_validation(save_artifacts=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
