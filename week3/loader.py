"""Manifest loading, leakage guards and image array preparation for Week 3."""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

WEEK1_DIR = Path(__file__).resolve().parents[1] / "week1"
if str(WEEK1_DIR) not in sys.path:
    sys.path.insert(0, str(WEEK1_DIR))

from data_pipeline import CLASS_IDS, SPLITS, prepare_image

REQUIRED_COLUMNS = ("path", "split", "label", "class_id", "sha256")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_PNEUMONIA_ID_RE = re.compile(r"^(person\d+)_", re.IGNORECASE)
_NORMAL_ID_RE = re.compile(r"(IM-\d+)-\d+", re.IGNORECASE)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def infer_patient_id(rel_path: str) -> str | None:
    """Extract a Kaggle-style patient identifier from a radiograph filename."""
    stem = Path(rel_path).name
    match = _PNEUMONIA_ID_RE.match(stem)
    if match:
        return match.group(1).lower()
    match = _NORMAL_ID_RE.search(stem)
    if match:
        return match.group(1).upper()
    return None


def resolve_safe_path(root: Path, rel_path: str) -> Path:
    """Resolve a manifest entry strictly inside root to block path traversal."""
    candidate = Path(rel_path)
    if candidate.is_absolute():
        raise ValueError(f"Absolute path not allowed in manifest: {rel_path}")
    base = root.resolve()
    resolved = (base / candidate).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"Manifest path escapes dataset root: {rel_path}")
    return resolved


def load_manifest(manifest_path: Path) -> list[dict]:
    """Read and validate a Week 1 CSV manifest."""
    rows: list[dict] = []
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or ())
        missing = [col for col in REQUIRED_COLUMNS if col not in headers]
        if missing:
            raise ValueError(f"Missing manifest column(s): {', '.join(missing)}")

        for raw in reader:
            if any(raw.get(col) is None for col in REQUIRED_COLUMNS):
                raise ValueError("Manifest contains a truncated row")
            rel_path = raw["path"].strip()
            split = raw["split"].strip()
            label = raw["label"].strip()
            if split not in SPLITS:
                raise ValueError(f"Unexpected split value: {split}")
            if label not in CLASS_IDS:
                raise ValueError(f"Unexpected label value: {label}")
            class_id = int(raw["class_id"])
            if class_id != CLASS_IDS[label]:
                raise ValueError(f"Class ID mismatch for {rel_path}: {label} vs {class_id}")
            digest = raw["sha256"].strip().lower()
            if not _HEX64_RE.match(digest):
                raise ValueError(f"Invalid SHA-256 hash for {rel_path}")
            explicit_pid = (raw.get("patient_id") or "").strip()
            pid = explicit_pid.lower() if explicit_pid else infer_patient_id(rel_path)
            rows.append(
                {
                    "path": rel_path,
                    "split": split,
                    "label": label,
                    "class_id": class_id,
                    "sha256": digest,
                    "patient_id": pid,
                }
            )

    if not rows:
        raise ValueError("Manifest contains no image rows")
    return rows


def check_no_leakage(rows: list[dict], check_patients: bool = True) -> dict:
    """Reject cross-split duplicates, label conflicts or inconsistent hash owners."""
    by_hash: dict[str, dict] = {}
    by_patient: dict[str, str] = {}
    patient_present = 0

    for row in rows:
        digest = row["sha256"]
        split = row["split"]
        pid = row.get("patient_id")
        prev = by_hash.get(digest)
        if prev is not None:
            if prev["split"] != split:
                raise ValueError(f"Hash across splits: {prev['path']} and {row['path']}")
            if prev["class_id"] != row["class_id"]:
                raise ValueError(f"Conflicting labels for hash: {prev['path']} and {row['path']}")
            if prev.get("patient_id") and pid and prev["patient_id"] != pid:
                raise ValueError(
                    f"Duplicate hash assigned to different patients: {prev['path']} and {row['path']}"
                )
        else:
            by_hash[digest] = row

        if pid:
            patient_present += 1
            if check_patients:
                prev_split = by_patient.get(pid)
                if prev_split is not None and prev_split != split:
                    raise ValueError(f"Patient ID across splits: {pid} ({prev_split} vs {split})")
                by_patient[pid] = split

    if rows and patient_present == len(rows):
        group_mode = "patient"
    elif patient_present > 0:
        group_mode = "mixed"
    else:
        group_mode = "image"

    return {
        "rows": len(rows),
        "unique_hashes": len(by_hash),
        "patient_ids_present": patient_present,
        "group_mode": group_mode,
    }


def make_internal_folds(
    train_rows: list[dict], n_splits: int = 5, seed: int = 42
) -> list[tuple[list[int], list[int]]]:
    """Create seeded, stratified grouped folds preserving patient IDs per row."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if not train_rows:
        raise ValueError("train_rows cannot be empty")

    labels = np.array([int(r["class_id"]) for r in train_rows], dtype=np.int64)
    groups = np.array([
        f"patient:{r['patient_id']}" if r.get("patient_id") else f"sha:{r['sha256']}"
        for r in train_rows
    ])
    if len(np.unique(labels)) < 2:
        raise ValueError("Internal folds require both NORMAL and PNEUMONIA rows")
    if len(np.unique(groups)) < n_splits:
        raise ValueError(f"Not enough groups ({len(np.unique(groups))}) for {n_splits} folds")

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    indices = np.arange(len(train_rows))
    return [
        (train_idx.tolist(), val_idx.tolist())
        for train_idx, val_idx in splitter.split(indices, labels, groups=groups)
    ]


def prepare_array(image_path: Path) -> np.ndarray:
    """Reuse Week 1 image preparation and apply ImageNet channel normalization."""
    image = prepare_image(image_path)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    normalized = (arr - mean) / std
    return np.transpose(normalized, (2, 0, 1)).astype(np.float32, copy=False)


def class_weights_from_labels(labels: list[int]) -> dict[int, float]:
    """Compute balanced inverse-frequency weights from training-fold labels only."""
    if not labels:
        raise ValueError("labels cannot be empty")
    counts = Counter(int(v) for v in labels)
    total = len(labels)
    num_classes = len(counts)
    return {
        cls_id: total / (num_classes * count)
        for cls_id, count in sorted(counts.items())
    }
