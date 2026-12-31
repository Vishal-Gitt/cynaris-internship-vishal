# Approach and risk register

## Decision status

**Mentor confirmation pending.** Do not treat Week 1 notes or draft plans as approval. No real chest X-ray dataset is currently stored locally, and no baseline or test ROC-AUC has been measured.

## Planned approach by acceptance criterion

| Acceptance criterion | Planned approach | Main risk | Mitigation |
| --- | --- | --- | --- |
| **Test ROC-AUC ≥ 0.87** | Keep the official `train` / `val` / `test` split from Week 1. Run seeded internal cross-validation inside `train` only, starting with a frozen ImageNet ResNet-18 backbone and `Linear(512, 2)` head. Freeze the threshold from out-of-fold predictions before touching `test`. | Overfitting to 5,216 training images, duplicate patients leaking across splits, or tuning on the 624-image test set. | Run SHA-256 and duplicate checks before training, group folds by patient ID where filenames provide reliable IDs, log every config and seed, and evaluate `test` once after selection. |
| **Grad-CAM heatmaps for 3 classes** | Hook `layer4[-1]` gradients and activations to overlay coarse heatmaps for each supported class logit (`NORMAL`, `PNEUMONIA`). Inspect correct hits, false negatives and false positives side by side. | Heatmap highlights borders, padding or hospital text markers instead of lung fields; unsupported third class (`COVID-19`) if using the Kaggle binary dataset. | Measure border-band activation energy to flag shortcut risk, document coarse spatial limits, and never fabricate a heatmap for a class missing from the training labels. |
| **Local Gradio / web demo** | Serve predictions through FastAPI (`week4/app.py`) sharing the exact `prepare_image` function from Week 1 so upload preprocessing matches training preprocessing byte-for-byte. Pair with a clean local web interface. | Train/serve skew (wrong resizing, missing EXIF transpose or channel order), broken uploads, or slow CPU inference. | Share one deterministic preprocessing module, validate JPEG/PNG magic bytes and size limits (5 MB), keep model loading isolated in startup lifespan, and run automated service tests. |
| **COVID-19 false-negative rate < 15%** | Requires verified COVID-19 ground-truth labels and a frozen decision rule. On the binary Normal/Pneumonia dataset, report **Pneumonia FNR** and explicitly mark **COVID-19 FNR unavailable**. | Substituting Pneumonia errors for COVID-19 errors would produce a false safety claim. | Enforce separate keys in evaluation output (`pneumonia_fnr` vs. `covid_fnr = None`), and wait for mentor confirmation before locking final dataset scope. |
| **Model card** | Maintain a single honest [model card](model%20card.md) from Week 2 onward covering provenance, exact counts, metric definitions, subgroup limits, failure examples and non-clinical disclaimer. | Missing provenance, hiding pediatric single-site bias, or leaving stale numbers after a retrain. | Keep unmeasured values explicitly marked `PENDING` and attach model version + preprocessing version + SHA-256 digest when a checkpoint is frozen. |

## Stack and environment notes

- **Core:** Python 3.12+ (matches Week 1), Pillow, NumPy, scikit-learn, Matplotlib.
- **Training (later milestone, when dataset is ready):** PyTorch + torchvision ResNet-18. Current laptop GPU is Intel Iris Xe (no CUDA), so real training should either run CPU overnight or on a cloud GPU notebook while keeping data local/private as allowed by the dataset license.
- **Serving and UI:** FastAPI, Uvicorn, Pydantic v2 and a lightweight local web interface (Gradio optional once `torch` and weights are installed).
- **Tracking:** Structured JSON run summaries in Week 3; MLflow experiment logging scheduled for Week 6.

## Open questions for mentor sign-off

1. Is the two-class Kaggle Chest X-Ray Images (Pneumonia) dataset (`NORMAL` vs. `PNEUMONIA`) accepted for this project, or do we need a verified three-class dataset that includes `COVID-19`?
2. For ROC-AUC, confirm **Pneumonia as positive class** (binary) or specify the multi-class averaging rule (macro vs. one-vs-rest weighted) if three classes are required.
3. Should the **COVID-19 FNR < 15%** item be evaluated only if a COVID-19 dataset is approved, or replaced by **Pneumonia FNR < 15%** for binary scope?
