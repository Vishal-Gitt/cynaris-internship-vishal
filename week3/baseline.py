"""Baseline trainer (ResNet-18 frozen backbone) and synthetic pipeline dry-run."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
WEEK1_DIR = HERE.parent / "week1"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(WEEK1_DIR) not in sys.path:
    sys.path.insert(0, str(WEEK1_DIR))

from data_pipeline import CLASS_IDS, SPLITS, audit_dataset, write_manifest
from loader import (
    check_no_leakage,
    class_weights_from_labels,
    load_manifest,
    make_internal_folds,
    prepare_array,
    resolve_safe_path,
)
from metrics import binary_metrics, bootstrap_auc_ci, select_threshold


def _build_synthetic_dataset(root: Path, seed: int = 42) -> None:
    """Create tiny non-clinical synthetic PNGs only for verifying code wiring."""
    rng = np.random.default_rng(seed)
    counts = {"train": 16, "val": 4, "test": 4}
    person_counter = 1
    for split in SPLITS:
        per_class = counts[split] // 2
        for label in CLASS_IDS:
            out_dir = root / split / label
            out_dir.mkdir(parents=True, exist_ok=True)
            base_tone = 105 if label == "NORMAL" else 145
            for idx in range(per_class):
                pixels = np.clip(
                    rng.normal(base_tone, 18, size=(160, 200)), 0, 255
                ).astype(np.uint8)
                if label == "NORMAL":
                    filename = f"IM-{person_counter:04d}-0001.png"
                else:
                    filename = f"person{person_counter}_bacteria_{idx + 1}.png"
                Image.fromarray(pixels, mode="L").save(out_dir / filename)
                person_counter += 1


def _simple_stats(arr: np.ndarray) -> np.ndarray:
    """Lightweight feature vector for the synthetic dry-run smoke check only."""
    return np.array([arr.mean(), arr.std(), np.percentile(arr, 10), np.percentile(arr, 90)], dtype=np.float32)


def run_dry_run(seed: int = 42, output_dir: Path | None = None) -> dict:
    """Exercise manifest -> leakage check -> folds -> normalization -> metrics on synthetic files."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dataset_root = tmp_path / "synthetic_chest_xray"
        _build_synthetic_dataset(dataset_root, seed=seed)

        samples = audit_dataset(dataset_root)
        manifest_path = tmp_path / "manifest.csv"
        write_manifest(manifest_path, samples)
        rows = load_manifest(manifest_path)
        leakage = check_no_leakage(rows, check_patients=True)

        train_rows = [r for r in rows if r["split"] == "train"]
        folds = make_internal_folds(train_rows, n_splits=2, seed=seed)

        x_train = np.stack([_simple_stats(prepare_array(resolve_safe_path(dataset_root, r["path"]))) for r in train_rows])
        y_train = np.array([r["class_id"] for r in train_rows], dtype=np.int64)
        oof = np.zeros(len(train_rows), dtype=np.float64)
        fold_summaries = []
        for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
            clf = LogisticRegression(random_state=seed, max_iter=500)
            clf.fit(x_train[tr_idx], y_train[tr_idx])
            probs = clf.predict_proba(x_train[va_idx])[:, 1]
            oof[va_idx] = probs
            fold_metrics = binary_metrics(y_train[va_idx], probs, threshold=0.5)
            fold_summaries.append({
                "fold": fold_idx,
                "train_size": len(tr_idx),
                "val_size": len(va_idx),
                "roc_auc": fold_metrics["roc_auc"],
            })

        threshold = select_threshold(y_train, oof, grid_steps=101)
        oof_metrics = binary_metrics(y_train, oof, threshold=threshold)
        all_pids = [r.get("patient_id") for r in train_rows]
        groups = all_pids if all(all_pids) else None
        ci = bootstrap_auc_ci(
            y_train,
            oof,
            groups=groups,
            n_resamples=100,
            seed=seed,
        )
        counts = Counter(r["split"] for r in rows)
        weights = class_weights_from_labels(y_train.tolist())

    summary = {
        "synthetic_smoke_test": True,
        "real_dataset_evaluated": False,
        "mentor_confirmation_status": "pending",
        "target_087_verified": False,
        "seed": seed,
        "counts": {split: counts[split] for split in SPLITS},
        "leakage_check": leakage,
        "train_class_weights": {str(k): round(v, 4) for k, v in weights.items()},
        "folds": fold_summaries,
        "synthetic_oof_metrics": oof_metrics,
        "synthetic_auc_ci": ci,
        "covid_fnr": None,
        "covid_fnr_status": "unavailable (binary dataset)",
        "note": "Synthetic smoke test only. Do not cite these numbers as MedScan performance.",
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / "dry run summary.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_resnet18_baseline(
    dataset_root: Path,
    manifest_path: Path,
    epochs: int = 5,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
    output_dir: Path | None = None,
) -> dict:
    """Train a frozen-backbone ImageNet ResNet-18 baseline on an approved dataset."""
    if not importlib.util.find_spec("torch") or not importlib.util.find_spec("torchvision"):
        raise RuntimeError(
            "PyTorch and torchvision are required for real ResNet-18 training. "
            "Install them in your training environment and rerun with --dataset."
        )
    if epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("epochs >= 1, batch_size >= 1 and lr > 0 are required.")
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models import ResNet18_Weights, resnet18

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not manifest_path.is_file():
        samples = audit_dataset(dataset_root)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        write_manifest(manifest_path, samples)
    rows = load_manifest(manifest_path)
    leakage = check_no_leakage(rows, check_patients=True)
    train_rows = [r for r in rows if r["split"] == "train"]
    folds = make_internal_folds(train_rows, n_splits=5, seed=seed)

    class _XrayDataset(Dataset):
        def __init__(self, subset: list[dict]):
            self.subset = subset

        def __len__(self) -> int:
            return len(self.subset)

        def __getitem__(self, idx: int):
            row = self.subset[idx]
            arr = prepare_array(resolve_safe_path(dataset_root, row["path"]))
            return torch.from_numpy(arr), int(row["class_id"])

    # Run fold 1 baseline cleanly and keep test split untouched until final milestone.
    tr_idx, va_idx = folds[0]
    tr_subset = [train_rows[i] for i in tr_idx]
    va_subset = [train_rows[i] for i in va_idx]
    weights = class_weights_from_labels([r["class_id"] for r in tr_subset])
    if 0 not in weights or 1 not in weights:
        raise ValueError("Training fold must contain both NORMAL and PNEUMONIA rows.")
    weight_tensor = torch.tensor([weights[0], weights[1]], dtype=torch.float32, device=device)

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)
    # Keep frozen BatchNorm2d running stats fixed while training only the linear head.
    model.eval()
    model.fc.train()

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=lr)

    tr_loader = DataLoader(_XrayDataset(tr_subset), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(_XrayDataset(va_subset), batch_size=batch_size, shuffle=False)

    for _ in range(epochs):
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    val_labels, val_probs = [], []
    with torch.no_grad():
        for xb, yb in va_loader:
            logits = model(xb.to(device))
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            val_probs.extend(probs.tolist())
            val_labels.extend(yb.tolist())

    val_metrics = binary_metrics(val_labels, val_probs, threshold=0.5)
    target_dir = output_dir or (HERE / "artifacts")
    target_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = target_dir / "resnet18 baseline.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": ("NORMAL", "PNEUMONIA"),
            "threshold": 0.5,
            "model_version": "resnet18-baseline-v1",
            "preprocessing": "exif+gray+rgb+pad224+imagenet",
            "seed": seed,
        },
        ckpt_path,
    )
    summary = {
        "synthetic_smoke_test": False,
        "real_dataset_evaluated": True,
        "target_087_verified": False,
        "device": str(device),
        "fold_used": 1,
        "leakage_check": leakage,
        "validation_metrics": val_metrics,
        "checkpoint": str(ckpt_path.name),
        "note": "Test split remains held out; 0.87 test target stays unverified until final evaluation.",
    }
    (target_dir / "baseline summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic smoke check only")
    parser.add_argument("--dataset", type=Path, help="Approved local chest_xray folder")
    parser.add_argument("--manifest", type=Path, default=HERE / "artifacts" / "manifest.csv")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=HERE / "artifacts")
    args = parser.parse_args()

    if args.dry_run:
        summary = run_dry_run(seed=args.seed, output_dir=args.out)
        print("Synthetic dry-run complete (NOT real MedScan scores).")
        print(f"Counts: {summary['counts']} | Group mode: {summary['leakage_check']['group_mode']}")
        print(f"Real dataset evaluated: {summary['real_dataset_evaluated']}")
        print(f"COVID-19 FNR status: {summary['covid_fnr_status']}")
        return

    if not args.dataset:
        parser.error("Supply --dry-run for synthetic checks or --dataset <path> for real training.")

    summary = train_resnet18_baseline(
        dataset_root=args.dataset,
        manifest_path=args.manifest,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        output_dir=args.out,
    )
    print(f"Saved checkpoint: {summary['checkpoint']}")
    print(f"Validation ROC-AUC (fold 1): {summary['validation_metrics']['roc_auc']}")


if __name__ == "__main__":
    main()
