# MedScan Diagnostics · Readiness audit (Week 4)

Readiness audit: **64/100, risky — not ready for real inference or clinical use**, because mentor scope confirmation, the real chest X-ray dataset, and a trained ResNet-18 checkpoint are still missing. Synthetic-pack validation (`p197_xray_like_images.zip`), perturbation error analysis, the saved pack model bundle, and the Gradio demo are now complete locally.

## Blockers

- **Unconfirmed dataset scope:** Mentor confirmation on two-class (`NORMAL` vs. `PNEUMONIA`) versus three-class (`COVID-19` included) has not arrived yet.
- **No trained checkpoint:** `week3/artifacts/resnet18 baseline.pt` does not exist, so `GET /health` and `POST /predict` intentionally return HTTP `503` instead of fabricating predictions.
- **No real-dataset metrics:** Neither internal validation ROC-AUC nor held-out test ROC-AUC (`≥ 0.87`) has been measured, and COVID-19 FNR (`< 15%`) is unavailable under binary labels.
- **Training dependencies missing:** `torch` and `torchvision` are not installed locally (laptop GPU is Intel Iris Xe, CPU only).

## High-value fixes

- Obtain mentor confirmation and log the exact wording in `week2/approach and risks.md`.
- Download the approved dataset into `week1/data/chest_xray`, run `week1/data_pipeline.py` to generate the local manifest, and verify real split counts and patient IDs.
- Train the frozen-backbone ResNet-18 baseline via `week3/baseline.py --dataset` (then tune and lock the threshold in Week 6).
- After a real checkpoint exists, run a 50-concurrent-request load test (scheduled for Week 9) and visually review Grad-CAM overlays on errors for border/marker shortcuts.
- Add rate limiting and authentication before exposing the API beyond `127.0.0.1`.

## Evidence checked

- `week1/` tests: `6/6` passed (`0.694s`).
- `week2/flow plan.html`: automated SVG and geometry checks passed (`0` findings).
- `week3/` tests: `14/14` passed (`4.547s`), plus `baseline.py --dry-run` and `pack check.py` (`150` synthetic images, `0` decode errors, `0` cross-split duplicates).
- `week4/validate pack.py`: compared 5 candidate models via 5-fold stratified CV on the provided synthetic pack (`p197_xray_like_images.zip`, `120` train / `30` test, `0` decode errors, `0` cross-split duplicates), saved `artifacts/pack baseline.joblib` and `artifacts/pack metrics.json`, and ran 7 perturbation stress tests exposing collapse under noise, brightness shift, contrast reduction, and framing crop (`metric report.md`).
- `week4/gradio app.py`: interactive Gradio demo supporting both local ResNet-18 checkpoints and the clearly labeled synthetic pack bundle, with a second tab showing the CV comparison and perturbation error-analysis tables.
- `week4/app.py`: enforces MIME/magic-byte match (`415`), 5 MB upload cap (`413`), dimension/pixel limits before decode (`413`), 8-bit image check (`400`), security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`), threadpool offloading, `weights_only=True` on `torch.load`, checkpoint class/threshold validation, and non-leaking `503` responses.
- `week4/test app.py`: tests Grad-CAM, FastAPI guards, UI delivery, mock inference contract, and Gradio demo behavior. Live local `uvicorn` returned `200` on `/` and `/docs`, and safe `503` on `/health` and `/predict` with no checkpoint loaded.

## Evidence missing

- Real dataset download, audit counts and duplicate/patient overlap check.
- Real trained ResNet-18 checkpoint and out-of-fold validation ROC-AUC / confusion matrix.
- Visual browser screenshot review of `week4/demo ui.html` and `week4/gradio app.py`.

## Next action

Check for mentor confirmation on 2-class vs 3-class scope, download the approved chest X-ray dataset, train the ResNet-18 baseline on GPU/PyTorch, and replace the synthetic-pack metrics in `metric report.md` with real held-out test AUC (`≥ 0.87`) and COVID-19 FNR (if in scope).
