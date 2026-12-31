"""Offline audit and baseline smoke check for the provided Cynaris synthetic pack.

Runs strictly on the 150 synthetic images in p197_xray_like_images.zip (classes:
normal, pattern_a, pattern_b). Results verify pipeline wiring only and do NOT
represent real chest X-ray AUC or COVID-19 false-negative rates.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
PACK_DIR = HERE / "data" / "pack"
CLASSES = ("normal", "pattern_a", "pattern_b")


def extract_features(path: Path) -> np.ndarray:
    """Compact intensity, radial and edge statistics for a 224x224 grayscale PNG."""
    with Image.open(path) as img:
        arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    h, w = arr.shape
    grid = arr.reshape(4, h // 4, 4, w // 4).mean(axis=(1, 3)).ravel()
    gy, gx = np.gradient(arr)
    grad_mag = np.hypot(gx, gy)
    summary = np.array([
        arr.mean(), arr.std(), np.percentile(arr, 10), np.percentile(arr, 50), np.percentile(arr, 90),
        grad_mag.mean(), grad_mag.std(), np.percentile(grad_mag, 90),
    ], dtype=np.float32)
    return np.concatenate([summary, grid])


def audit_and_evaluate(pack_dir: Path = PACK_DIR) -> dict:
    labels_csv = pack_dir / "labels.csv"
    with labels_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    counts = Counter((r["split"], r["class"]) for r in rows)
    seen_hashes: dict[str, tuple[str, str]] = {}
    cross_split_dups = 0
    decode_errors = 0
    x_train, y_train, x_test, y_test = [], [], [], []
    class_to_id = {name: i for i, name in enumerate(CLASSES)}

    for r in rows:
        img_path = pack_dir / r["file"]
        raw = img_path.read_bytes()
        digest = sha256(raw).hexdigest()
        prev = seen_hashes.get(digest)
        if prev and prev[0] != r["split"]:
            cross_split_dups += 1
        seen_hashes.setdefault(digest, (r["split"], r["file"]))
        try:
            feats = extract_features(img_path)
        except Exception:
            decode_errors += 1
            continue
        cid = class_to_id[r["class"]]
        if r["split"] == "train":
            x_train.append(feats)
            y_train.append(cid)
        elif r["split"] == "test":
            x_test.append(feats)
            y_test.append(cid)

    X_tr, y_tr = np.vstack(x_train), np.array(y_train, dtype=np.int64)
    X_te, y_te = np.vstack(x_test), np.array(y_test, dtype=np.int64)

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros((len(y_tr), len(CLASSES)), dtype=np.float64)
    for tr_idx, va_idx in cv.split(X_tr, y_tr):
        clf.fit(X_tr[tr_idx], y_tr[tr_idx])
        oof[va_idx] = clf.predict_proba(X_tr[va_idx])

    cv_auc = float(roc_auc_score(y_tr, oof, multi_class="ovr", average="macro"))
    clf.fit(X_tr, y_tr)
    test_probs = clf.predict_proba(X_te)
    test_preds = test_probs.argmax(axis=1)
    test_auc = float(roc_auc_score(y_te, test_probs, multi_class="ovr", average="macro"))
    test_f1 = float(f1_score(y_te, test_preds, average="macro"))
    cm = confusion_matrix(y_te, test_preds).tolist()

    return {
        "source": "p197_xray_like_images.zip (synthetic seeded pack)",
        "real_clinical_data": False,
        "total_images": len(rows),
        "decode_errors": decode_errors,
        "cross_split_sha256_duplicates": cross_split_dups,
        "counts": {
            f"{split}/{cls}": counts[(split, cls)]
            for split in ("train", "test")
            for cls in CLASSES
        },
        "cv_macro_ovr_auc": round(cv_auc, 4),
        "test_macro_ovr_auc": round(test_auc, 4),
        "test_macro_f1": round(test_f1, 4),
        "test_confusion_matrix": cm,
        "classes": list(CLASSES),
        "covid_fnr": None,
        "covid_fnr_status": "unavailable (synthetic pack uses normal / pattern_a / pattern_b, not COVID-19)",
    }


def main() -> None:
    report = audit_and_evaluate()
    out = HERE / "artifacts" / "pack report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
