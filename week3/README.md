# MedScan Diagnostics · Week 3

Week 3 builds the split-safe loader, ImageNet preprocessing adapter, evaluation protocol metrics and ResNet-18 frozen-backbone baseline trainer reusing [week1/data_pipeline.py](../week1/data_pipeline.py).

**Status:** Code and synthetic unit checks are ready. **Real-dataset training and test ROC-AUC (`≥ 0.87`) remain pending** until the mentor confirms label scope and the approved chest X-ray dataset is placed locally.

| File | Purpose |
| --- | --- |
| [loader.py](loader.py) | Manifest validation, Kaggle patient-ID parsing, cross-split leakage checks, stratified grouped folds, balanced class weights and ImageNet-normalized `(3, 224, 224)` arrays. |
| [metrics.py](metrics.py) | ROC-AUC, Pneumonia F1, macro-F1, confusion counts, sensitivity, specificity, Pneumonia FNR, threshold sweep favoring sensitivity on ties, bootstrap 95% CI, and non-substituted `covid_fnr = None`. |
| [baseline.py](baseline.py) | Frozen-backbone ResNet-18 trainer (`--dataset`) plus deterministic synthetic pipeline smoke test (`--dry-run`). |
| [pack check.py](pack%20check.py) | Audits and runs a 5-fold smoke check on the provided Cynaris pack (`p197_xray_like_images.zip`). |
| [test week3.py](test%20week3.py) | Unit and dry-run integration checks. |
| [baseline report.md](baseline%20report.md) | Honest baseline report separating synthetic verification from pending real metrics. |

## Run checks

From `week3` in PowerShell:

```powershell
py -3.12 "test week3.py" -v
py -3.12 baseline.py --dry-run
```

Once mentor confirmation, the local dataset (`week1/data/chest_xray`) and `torch` / `torchvision` are in place:

```powershell
py -3.12 baseline.py --dataset ..\week1\data\chest_xray --epochs 5 --seed 42
```

Notice `dry run summary.json` is written inside `artifacts/` (gitignored via `week1` conventions — do not commit real manifests, images or trained weights).
