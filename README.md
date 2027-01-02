# MedScan Diagnostics · Cynaris client project

Research and internship prototype for chest radiograph classification (**Normal** vs. **Pneumonia**, with open mentor confirmation on whether three-class **COVID-19** labels are required). Kept strictly out of clinical decision-making.

| Week | Folder | Status | Deliverables |
| --- | --- | --- | --- |
| **1** | [week1](week1/README.md) | Complete (`f93ae10`) | Research review, architecture and evaluation plan, milestone roadmap, split-aware data pipeline and 6 synthetic tests. |
| **2** | [week2](week2/README.md) | Complete (awaiting mentor decision) | Approach and risk register, draft model card, Week 2–4 scope-gate diagram and ready-to-send review notes. |
| **3** | [week3](week3/README.md) | Code & tests complete (real training pending) | Manifest loader, patient/hash leakage checks, grouped folds, ImageNet preprocessing, evaluation metrics, ResNet-18 trainer, dry-run smoke test and baseline report. |
| **4** | [week4](week4/README.md) | Service & tests complete (checkpoint pending) | FastAPI endpoint (`/` web demo, `/health`, `/predict?gradcam=true`), Grad-CAM overlay + border-shortcut check, upload validation tests and readiness audit. |

## Honest blockers still open

- **Mentor decision:** confirm 2-class Normal/Pneumonia vs. 3-class COVID-19 dataset scope and ROC-AUC definition.
- **Dataset and weights:** no real `chest_xray` dataset, `torch`/`torchvision` installation or trained `.pt` checkpoint is present locally yet, so real test ROC-AUC (`≥ 0.87`) and COVID-19 FNR (`< 15%`) remain unmeasured.
- **Cynaris portal:** connect Chrome remote debugging to check or update the portal directly.
