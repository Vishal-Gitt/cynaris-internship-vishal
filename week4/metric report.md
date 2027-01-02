# MedScan Diagnostics · Week 4 Metric Table & Error Analysis

> **Honesty notice:** No real clinical chest X-ray dataset (`NORMAL` / `PNEUMONIA` / `COVID-19`) has been downloaded yet, and mentor scope confirmation (2-class vs 3-class) is still pending. All numeric model metrics below come strictly from the Cynaris-provided synthetic pack **`p197_xray_like_images.zip`** (`150` grayscale `224×224` PNGs; `labels.csv` SHA-256: `e743ed2050e195d00ccefd02a8465a6d3852134e3d0ed6db7d6183d670badedf`). They verify the validation pipeline, saved artifact workflow, and Gradio demo — they do **not** represent clinical chest X-ray AUC or COVID-19 FNR.

## 1. Acceptance Criteria Check

| Criterion | Target | Current Result | Status | Evidence |
| --- | --- | --- | --- | --- |
| Held-out test AUC (provided synthetic pack) | Smoke check | `1.0000` (95% bootstrap CI `[1.0000, 1.0000]`) | Met (synthetic only) | `validate pack.py` → `artifacts/pack metrics.json` |
| Held-out test AUC (real chest X-ray) | `≥ 0.87` | Not measured yet | **Not met / Pending** | Real dataset & `torch`/`torchvision` pending |
| COVID-19 false-negative rate | `< 15%` | Unavailable (`None`) | **Not met / Pending** | `p197` pack has `normal / pattern_a / pattern_b`; mentor scope confirmation pending |
| Gradio interactive demo | Working local UI | `gradio app.py` (`gradio==6.34.0`) | Met | Loads saved pack model (`pack baseline.joblib`) or ResNet-18 checkpoint |
| Serving & safety checks | Safe failure, validation | FastAPI + Grad-CAM + `6/6` tests + live `uvicorn` | Met | `app.py`, `gradcam.py`, `test app.py` |
| Error analysis & limitations | Failure modes documented | Stress tests show sharp collapse under noise/shift/crop | Met | Section 4 below |

## 2. Synthetic Pack Data Audit (`p197_xray_like_images.zip`)

| Check | Result |
| --- | --- |
| Total images | `150` (`224×224` grayscale PNG) |
| Train split | `40` `normal` / `40` `pattern_a` / `40` `pattern_b` (`120` total) |
| Held-out test split | `10` `normal` / `10` `pattern_a` / `10` `pattern_b` (`30` total) |
| Decode errors | `0` |
| Cross-split SHA-256 duplicates | `0` |
| Real clinical data? | `False` |

## 3. Model Comparison (5-Fold Stratified CV) & Held-Out Test Result

Selected by highest CV macro OvR AUC, tie-broken by lowest out-of-fold multi-class Brier score: **`logreg_alpha0.1`** (`StandardScaler` + `LogisticRegression(alpha=0.1)`, saved locally to `week4/artifacts/pack baseline.joblib`).

| Candidate Model | 5-Fold CV Macro OvR AUC | 5-Fold CV Macro-F1 | OOF Brier Score |
| --- | ---: | ---: | ---: |
| `logreg_alpha10` | `1.0000` | `1.0000` | `0.0067` |
| `logreg_alpha1` | `1.0000` | `1.0000` | `0.0003` |
| **`logreg_alpha0.1` (selected)** | **`1.0000`** | **`1.0000`** | **`0.0000`** |
| `svc_rbf_c1.0` | `1.0000` | `1.0000` | `0.0022` |
| `rf_100_d6` | `1.0000` | `1.0000` | `0.0012` |

**Held-out test summary (`n = 30`, clean):**
- Macro OvR ROC-AUC: **`1.0000`** (bootstrap 95% CI: `[1.0000, 1.0000]`)
- Per-class OvR AUC: `normal = 1.0000`, `pattern_a = 1.0000`, `pattern_b = 1.0000`
- Macro-F1: **`1.0000`**, Accuracy: **`1.0000`**, Multi-class Brier: **`0.0000`**
- Confusion matrix (`rows = true`, `cols = pred`, order `normal, pattern_a, pattern_b`): `[[10, 0, 0], [0, 10, 0], [0, 0, 10]]`

## 4. Stress-Test Error Analysis (Where the Baseline Fails)

Even though the compact intensity/edge baseline separates clean synthetic images cleanly, applying simple image shifts causes immediate failure:

| Test Perturbation | Macro OvR AUC | Macro-F1 | Errors | Observation |
| --- | ---: | ---: | ---: | --- |
| `clean` | `1.0000` | `1.0000` | `0/30` | Linearly separable on clean synthetic images |
| `horizontal_flip` | `1.0000` | `1.0000` | `0/30` | Symmetric summary statistics tolerate flipping |
| `contrast_half` | `0.8333` | `0.5556` | `10/30` | One class collapses once contrast narrows |
| `noise_mild` (`σ = 0.05`) | `0.8333` | `0.1667` | `20/30` | Gradient magnitude explodes under pixel noise |
| `center_crop_80` | `0.6667` | `0.1667` | `20/30` | Spatial 4×4 grid features depend on fixed framing |
| `noise_heavy` (`σ = 0.15`) | `0.5000` | `0.1667` | `20/30` | Random-chance ranking |
| `brightness_plus_15` | `0.5000` | `0.1667` | `20/30` | Unnormalized raw intensity percentiles fail on exposure shift |

## 5. Next Steps for Real Clinical Evaluation

1. Confirm 2-class (`NORMAL` vs. `PNEUMONIA`) vs. 3-class (including `COVID-19`) scope with the mentor.
2. Download the approved real chest X-ray dataset into `week1/data/chest_xray` and audit patient IDs/splits with `week1/data_pipeline.py`.
3. Install `torch`/`torchvision` (or train on a GPU notebook) and run `week3/baseline.py` with brightness, contrast, noise, and crop augmentations plus per-image normalization so the model does not fail like the pixel-statistics baseline above.
4. Load the real checkpoint (`week3/artifacts/resnet18 baseline.pt`) into both `app.py` (FastAPI) and `gradio app.py` (Gradio), replace these synthetic metrics with real held-out test AUC (`≥ 0.87`) and Grad-CAM error review, and report COVID-19 FNR if included in scope.
