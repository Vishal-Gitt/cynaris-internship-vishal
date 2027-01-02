# MedScan Diagnostics · Model card (draft)

**Card status:** Draft (Week 2). No trained checkpoint or real-dataset evaluation exists yet. Every unmeasured field stays marked `PENDING`.

## Overview

- **Project:** MedScan Diagnostics (research and internship demo prototype)
- **Intended use:** Explore chest X-ray classification and coarse Grad-CAM visual explanations in a local demo.
- **Out-of-scope use:** Clinical diagnosis, triage, screening patients or replacing a radiologist.
- **Architecture:** ImageNet-initialized ResNet-18 with a replacement linear head (`Linear(512, 2)` for binary scope; revised if three classes are approved).
- **Preprocessing:** EXIF orientation, grayscale converted to 3-channel RGB, aspect-preserving zero-padding to `224 × 224` (`week1/data_pipeline.py:prepare_image`), then ImageNet normalization (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).
- **Checkpoint SHA-256:** `PENDING (no trained checkpoint yet)`

## Dataset provenance

- **Candidate source:** Kaggle Chest X-Ray Images (Pneumonia), pediatric cohort (Kermany et al., Cell 2018).
- **Labels:** `NORMAL` (`0`) and `PNEUMONIA` (`1`). Does **not** contain verified `COVID-19` labels.
- **Published reference counts:** `train` 1,341 Normal / 3,875 Pneumonia · `val` 8 / 8 · `test` 234 / 390.
- **Local audit counts:** `PENDING (dataset not yet downloaded locally)`
- **Patient-level overlap check:** `PENDING` (exact SHA-256 duplicates are rejected by Week 1; near-duplicates and repeat patients require filename ID inspection during Week 3 audit).

## Evaluation metrics

| Metric | Target | Validation (internal CV) | Held-out test |
| --- | --- | --- | --- |
| ROC-AUC (Pneumonia positive) | ≥ 0.87 (test) | `PENDING` | `PENDING` |
| Pneumonia F1 | Documented | `PENDING` | `PENDING` |
| Macro-F1 | Documented | `PENDING` | `PENDING` |
| Sensitivity / Specificity | Documented | `PENDING` | `PENDING` |
| Pneumonia FNR | Documented | `PENDING` | `PENDING` |
| COVID-19 FNR | < 15% (if 3-class) | `UNAVAILABLE (no COVID-19 labels)` | `UNAVAILABLE (no COVID-19 labels)` |
| 95% bootstrap CI for AUC | Documented | `PENDING` | `PENDING` |

- **Frozen decision threshold:** `PENDING` (will be selected on pooled out-of-fold validation predictions maximizing Pneumonia F1, favoring sensitivity on ties).

## Limitations, bias and risks

- **Pediatric single-source data:** Images come from one pediatric cohort; performance on adult patients, portable X-rays, other hospitals or different scanners is unknown.
- **Tiny official validation split:** Only 16 images appear in the published `val` split, so model selection must use internal cross-validation inside `train`.
- **Shortcut learning:** Padding bars, rotation angles, radiograph markers (`L`/`R`) or exposure differences can drive predictions instead of pathology. Inspect Grad-CAM overlays on errors before drawing conclusions.
- **Class imbalance:** Pneumonia is roughly 3× more frequent than Normal in `train`; consider training-fold class weights and report both F1 and FNR rather than accuracy alone.
- **No external validation or regulatory approval:** Keep all outputs strictly inside local research demos.
