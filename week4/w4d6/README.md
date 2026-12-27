# Week 4 · Day 6 · Deployment readiness

Final checks before shipping the Titanic survival API. Verifies the saved
model artifact exists, the Day 4 FastAPI app imports cleanly, and the
requirements file has pinned versions. Also adds a Dockerfile and
docker-compose.yml for containerized local deployment.

## Run locally

From `week4\w4d6`:

```powershell
# Run readiness checks and save w4d6.png
..\..\.venv\Scripts\python.exe w4d6.py

# Run the checks
..\..\.venv\Scripts\python.exe "test deploy.py" -v
```

## What's in this folder

| File | Purpose |
|------|---------|
| `w4d6.py` | Readiness checks: model artifact, app import, pinned requirements |
| `test deploy.py` | Unit checks for the readiness script |
| `Dockerfile` | Container image for the FastAPI service |
| `docker-compose.yml` | Local orchestration (API on port 8000) |
| `w4d6.png` | Readiness summary chart |

## Docker

Build and run the API in a container:

```powershell
docker build -t titanic-api:week4 -f w4d6\Dockerfile .
docker run -p 8000:8000 titanic-api:week4
```

Or with Compose:

```powershell
docker-compose -f w4d6\docker-compose.yml up --build
```

Then visit http://127.0.0.1:8000/docs for the interactive API docs.

## Verified results

- Model artifact `titanic_model.pkl` exists (~90 KB).
- `app.py` imports cleanly and exposes `create_app` and `API_VERSION`.
- `requirements.txt` has pinned versions for reproducible builds.
- `test deploy.py`: 4 checks passed.
- Docker build completes without errors (Python 3.14 slim base image).

## Limitations

- The Dockerfile copies only the model artifact and `app.py`; the shared
  `practice_project` module is expected to be mounted or copied at runtime.
- No secrets or environment-variable handling beyond `MODEL_PATH` override.
- Health check endpoint is included but not wired into a restart policy.
