# MedScan Diagnostics · Week 4

Week 4 provides the FastAPI serving endpoint, Grad-CAM overlay and border-shortcut detector, local research web interface, integration tests and honest readiness audit.

**Status:** Service, UI, Grad-CAM helper and tests are complete. **Real inference remains unavailable (`HTTP 503`)** until mentor scope confirmation, dataset download and a trained ResNet-18 checkpoint exist at `week3/artifacts/resnet18 baseline.pt` (or `MEDSCAN_CHECKPOINT`).

| Deliverable | Purpose |
| --- | --- |
| [app.py](app.py) | FastAPI service (`GET /`, `GET /health`, `POST /predict?gradcam=true`) with magic-byte validation, 5 MB limit, security headers and safe `503` behavior. |
| [gradcam.py](gradcam.py) | Heatmap normalization, overlay blending, `layer4[-1]` PyTorch hook and border-attention shortcut warning. |
| [demo ui.html](demo%20ui.html) | Local research interface for checking readiness, uploading a chest X-ray and viewing scores or Grad-CAM overlays. |
| [test app.py](test%20app.py) | Unit and integration checks covering `400`/`413`/`415`/`503`, security headers, UI delivery and mock inference contracts. |
| [readiness audit.md](readiness%20audit.md) | Evidence-based readiness audit listing current blockers and next fixes. |

## Run locally

From `week4` using the existing Python 3.14 environment (`E:\ai intern\cynaris-internship-vishal\.venv`):

```powershell
& "E:\ai intern\cynaris-internship-vishal\.venv\Scripts\python.exe" "test app.py" -v
& "E:\ai intern\cynaris-internship-vishal\.venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/` in your browser (or `/docs` for OpenAPI).

## Endpoints

| Method | Path | Response |
| --- | --- | --- |
| `GET` | `/` | Local research web interface (`demo ui.html`). |
| `GET` | `/health` | `200` when checkpoint loaded, `503` (`status: "unavailable"`) when no checkpoint is loaded. |
| `POST` | `/predict` | Accepts JPEG/PNG multipart upload (`file`) with optional `?gradcam=true`. Rejects bad MIME/signature (`415`), corrupt/16-bit bytes (`400`), files > 5 MB or oversized dimensions (`413`), and returns `503` when no checkpoint is loaded. |

## Verified checks

- `test app.py -v`: `6/6` passed (`1.170s`), covering Grad-CAM overlay size, uniform `7×7` vs border-heavy shortcut check, `NaN` rejection, `400`/`413`/`415`/`503` guards, security headers, web demo delivery and mock inference contract.
- Live local `uvicorn` smoke check returned HTTP `200` on `/` and `/docs`, and safe HTTP `503` on `/health` and `/predict` with no checkpoint loaded.
