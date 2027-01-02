# Week 3 baseline report

**Status:** Unit checks, synthetic dry-run and the provided Cynaris offline smoke pack (`p197_xray_like_images.zip`) all passed. **No real clinical chest X-ray training run or clinical held-out ROC-AUC has been measured yet.**

## Provided Cynaris pack audit (`p197_xray_like_images.zip`)

Source: synthetic seeded generator provided on the Cynaris client-project page (`p197_data_dictionary.md`). Stored locally under `week3/data/pack/` (gitignored).

- Total images: **150** grayscale `224 × 224` PNGs (`0` decode errors, `0` cross-split SHA-256 duplicates)
- Split counts: `train` **40 `normal` / 40 `pattern_a` / 40 `pattern_b`** · `test` **10 / 10 / 10**
- Smoke baseline (`pack check.py`, 5-fold `StandardScaler + LogisticRegression` on intensity/edge stats):
  - 5-fold CV macro OvR ROC-AUC: **`1.0000`**
  - Test macro OvR ROC-AUC: **`1.0000`** · macro-F1: **`1.0000`** (confusion matrix `diag(10, 10, 10)`)
- **Important caveat:** These perfect scores come from synthetic geometric patterns (`normal`, `pattern_a`, `pattern_b`). They verify ingestion, splitting and evaluation code only — **they are not real clinical chest X-ray metrics and do not provide COVID-19 ground truth.**

## Unit & dry-run checks

- `py -3.12 "test week3.py" -v`: covers manifest schema, path traversal blocking, Kaggle patient-ID parsing, per-row grouped folds, leakage checks, ImageNet normalization, class weighting, metric edge cases, threshold tie-breaking, bootstrap CI reproducibility, and synthetic dry-run wiring.
- `py -3.12 baseline.py --dry-run`: confirms `real_dataset_evaluated: False`, `target_087_verified: False`, and `covid_fnr_status: unavailable (binary dataset)`.

## Real-dataset checklist (pending)

| Check | Status | Blocker |
| --- | --- | --- |
| Mentor scope sign-off (2-class vs 3-class COVID-19) | Pending | Awaiting mentor reply |
| Real Kaggle `chest_xray` / approved dataset download | Pending | Only synthetic pack downloaded so far |
| Frozen-backbone ResNet-18 training (`baseline.py --dataset`) | Pending | Needs approved real dataset + PyTorch/torchvision |
| Real held-out test ROC-AUC (`≥ 0.87`) | Pending | Reserved for real dataset evaluation |
| COVID-19 FNR (`< 15%`) | Unavailable | Neither binary Kaggle nor synthetic pack has COVID-19 labels |
